"""Tests for sweepx.io.cuda_prefetch.stage_chunks."""

import threading
import time

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from sweepx.io.cuda_prefetch import stage_chunks  # noqa: E402

needs_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")


def _workers():
    return [t for t in threading.enumerate() if t.name == "stage_chunks"]


def _wait_no_workers(timeout=5.0):
    t0 = time.time()
    while _workers() and time.time() - t0 < timeout:
        time.sleep(0.01)
    return not _workers()


def _data(nshots=23, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(nshots, 50, 7, 1, generator=g)


def _chunks(nshots=23, size=5, seed=1):
    order = np.random.default_rng(seed).permutation(nshots)
    return [order[i:i + size] for i in range(0, nshots, size)]


# ------------------------------------------------------------------ fallback
def test_cpu_target_is_plain_indexing():
    data, chunks = _data(), _chunks()
    with stage_chunks(data, chunks, "cpu") as staged:
        out = list(staged)
    assert len(out) == len(chunks)
    for chunk, got in zip(chunks, out):
        assert got.device.type == "cpu"
        assert torch.equal(got, data[chunk])
    assert not _workers()


def test_no_chunks():
    with stage_chunks(_data(), [], "cpu") as staged:
        assert list(staged) == []


@needs_cuda
def test_data_already_on_device_starts_no_thread():
    data, chunks = _data().cuda(), _chunks()
    with stage_chunks(data, chunks, "cuda:0") as staged:
        assert not _workers()
        out = list(staged)
    for chunk, got in zip(chunks, out):
        assert got.device == data.device
        assert torch.equal(got, data[chunk])


# ---------------------------------------------------------------- read-ahead
@needs_cuda
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64, torch.int16])
def test_cuda_order_and_content_bit_identical(dtype):
    data = (_data() * 100).to(dtype)
    chunks = _chunks()
    with stage_chunks(data, chunks, "cuda:0") as staged:
        out = [next(staged) for _ in chunks]
        with pytest.raises(StopIteration):
            next(staged)
    for chunk, got in zip(chunks, out):
        ref = data[chunk].to("cuda:0")
        assert got.device == ref.device and got.dtype == ref.dtype and got.shape == ref.shape
        assert torch.equal(got, ref)
    assert _wait_no_workers()


@needs_cuda
def test_cuda_chunks_stay_valid_after_later_ones_are_staged():
    # Every chunk is checked only after all of them were produced: a pinned
    # buffer overwritten before its copy finished, or a recycled device block,
    # would show up here.
    data = torch.arange(64 * 4096, dtype=torch.float32).reshape(64, 4096, 1, 1)
    chunks = [np.arange(i, i + 4) for i in range(0, 64, 4)]
    with stage_chunks(data, chunks, "cuda") as staged:
        out = list(staged)
    torch.cuda.synchronize()
    for chunk, got in zip(chunks, out):
        assert torch.equal(got.cpu(), data[chunk])


@needs_cuda
@pytest.mark.parametrize("chunks", [
    [slice(0, 4), slice(4, 23)],
    [[3, 1, 2], [0]],
    [torch.tensor([5, 5, 7]), np.array([-1, 0])],
    [np.array([], dtype=np.int64), np.array([2])],
    [np.arange(23) % 2 == 0],
], ids=["slices", "lists", "repeat-negative", "empty", "bool-mask"])
def test_cuda_index_kinds_match_plain_indexing(chunks):
    data = _data()
    with stage_chunks(data, chunks, "cuda:0") as staged:
        out = list(staged)
    assert len(out) == len(chunks)
    for chunk, got in zip(chunks, out):
        ref = data[chunk]
        assert got.shape == ref.shape
        assert torch.equal(got.cpu(), ref)


@needs_cuda
def test_cuda_non_contiguous_data():
    data = _data().transpose(1, 2)
    chunks = _chunks()
    with stage_chunks(data, chunks, "cuda:0") as staged:
        for chunk, got in zip(chunks, staged):
            assert torch.equal(got.cpu(), data[chunk])


@needs_cuda
def test_cuda_never_more_than_one_chunk_ahead():
    data, chunks = _data(), _chunks()
    with stage_chunks(data, chunks, "cuda:0") as staged:
        time.sleep(0.3)                    # ample time to run ahead if it could
        assert staged._q.qsize() == 1
        next(staged)
        time.sleep(0.3)
        assert staged._q.qsize() == 1


@needs_cuda
def test_cuda_early_break_leaves_no_thread():
    data, chunks = _data(), _chunks()
    with stage_chunks(data, chunks, "cuda:0") as staged:
        first = next(staged)
        assert len(_workers()) == 1 or staged._q.qsize() == 1
    assert not _workers()                  # close() joins the worker
    assert torch.equal(first.cpu(), data[chunks[0]])
    with pytest.raises(StopIteration):
        next(staged)


@needs_cuda
def test_cuda_exception_in_loop_leaves_no_thread():
    data, chunks = _data(), _chunks()
    with pytest.raises(RuntimeError, match="boom"):
        with stage_chunks(data, chunks, "cuda:0") as staged:
            for _ in chunks:
                next(staged)
                raise RuntimeError("boom")
    assert not _workers()


@needs_cuda
def test_cuda_never_consumed_is_cleaned_up():
    staged = stage_chunks(_data(), _chunks(), "cuda:0")
    staged.close()
    staged.close()                         # idempotent
    assert not _workers()
    stage_chunks(_data(), _chunks(), "cuda:0")   # dropped without close()
    assert _wait_no_workers()


@needs_cuda
def test_cuda_bad_index_raises_at_next():
    data = _data()
    with stage_chunks(data, [np.array([0, 1]), np.array([999])], "cuda:0") as staged:
        next(staged)
        with pytest.raises(IndexError):
            next(staged)
    assert not _workers()


@needs_cuda
def test_cuda_repeated_calls_do_not_grow_device_memory():
    # An optimizer closure builds one stager per call; the side stream (and
    # with it the allocator pool) must be shared between them.
    data = torch.zeros(16, 1 << 18, 1, 1)
    chunks = [np.arange(i, i + 4) for i in range(0, 16, 4)]

    def one_pass():
        with stage_chunks(data, chunks, "cuda:0") as staged:
            for _ in chunks:
                obs_chunk = next(staged)
        del obs_chunk

    for _ in range(3):
        one_pass()
    torch.cuda.synchronize()
    reserved = torch.cuda.memory_reserved(0)
    for _ in range(20):
        one_pass()
    torch.cuda.synchronize()
    assert torch.cuda.memory_reserved(0) <= reserved
    assert not _workers()


@needs_cuda
def test_cuda_consumer_on_another_stream():
    data, chunks = _data(), _chunks()
    stream = torch.cuda.Stream(device="cuda:0")
    with torch.cuda.stream(stream):
        with stage_chunks(data, chunks, "cuda:0") as staged:
            sums = [next(staged).double().sum() for _ in chunks]
    for chunk, got in zip(chunks, sums):
        assert float(got) == float(data[chunk].double().cuda().sum())


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="needs two GPUs")
def test_cuda_second_device():
    data, chunks = _data(), _chunks()
    with stage_chunks(data, chunks, "cuda:1") as staged:
        out = list(staged)
    for chunk, got in zip(chunks, out):
        assert got.device == torch.device("cuda:1")
        assert torch.equal(got.cpu(), data[chunk])
    assert torch.cuda.current_device() == 0
