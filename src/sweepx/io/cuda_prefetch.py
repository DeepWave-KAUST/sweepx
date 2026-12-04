"""CUDA-aware prefetching with pinned host buffers and a side stream.

Sits on top of :mod:`sweepx.io.prefetch` and adds two GPU-specific tricks:

1. **Pinned host buffers.** Page-locked memory is required for true
   async H2D copies. Without it, ``tensor.to(device, non_blocking=True)``
   silently degrades to a synchronous copy.

2. **Side-stream H2D.** The copy is issued on a dedicated CUDA stream
   so it overlaps with whatever the compute (main) stream is doing.
   The consumer waits on a CUDA event the producer recorded — the wait
   happens GPU-side, not host-side, so the host stays free.

For shot-gather-sized payloads (10s of MB) the round-trip can drop from
~10 ms per shot to ~0 ms (perfectly overlapped). For multi-GB batches the
PCIe link itself becomes the bottleneck — the side stream still runs at
~50% of compute time, but compute and copy continue to overlap.

Optional dep: ``torch``.
"""

from __future__ import annotations

import queue
import threading
from typing import Any, Iterable, Iterator, Sequence

try:
    import torch
except ImportError as e:  # pragma: no cover
    raise ImportError(
        "sweepx.io.cuda_prefetch requires `torch`. "
        "Install with `pip install torch`."
    ) from e

import numpy as np

from .prefetch import Prefetcher, _Err


def _to_pinned_tensor(x: Any) -> torch.Tensor:
    """Cast ``x`` (ndarray / tensor / scalar) to a CPU tensor in pinned memory."""
    if isinstance(x, torch.Tensor):
        t = x.detach()
        if not t.is_pinned() and t.device.type == "cpu":
            t = t.pin_memory()
        return t
    return torch.from_numpy(np.ascontiguousarray(x)).pin_memory()


def _stage_to_device(item: Any, device: torch.device) -> Any:
    """Walk a nested item, moving tensors / arrays to ``device`` non-blockingly.

    Supports plain tensors / arrays, dicts, lists, tuples. Anything else
    is passed through.
    """
    if isinstance(item, (torch.Tensor, np.ndarray)) or np.isscalar(item):
        try:
            t = _to_pinned_tensor(item) if not isinstance(item, torch.Tensor) or item.device.type == "cpu" else item
        except TypeError:
            # numpy scalar or python scalar — small enough to skip pinning
            return torch.as_tensor(item, device=device)
        return t.to(device, non_blocking=True)
    if isinstance(item, dict):
        return {k: _stage_to_device(v, device) for k, v in item.items()}
    if isinstance(item, tuple):
        return tuple(_stage_to_device(v, device) for v in item)
    if isinstance(item, list):
        return [_stage_to_device(v, device) for v in item]
    return item


class CUDAPrefetcher:
    """Wrap an iterable so each yielded item lands on GPU before compute uses it.

    Parameters
    ----------
    source
        Any iterable. Items can be numpy arrays, torch tensors, or
        nested dict/list/tuple of those. Non-tensor leaves pass through.
    device
        Target CUDA device (``"cuda"``, ``"cuda:0"``, ``torch.device``).
    queue_depth
        How many items the background thread keeps ready. ``2`` for
        double buffering; ``3+`` if compute is very fast / bursty.
    stream
        CUDA stream to issue H2D on. Defaults to a fresh stream on
        ``device``.

    Notes
    -----
    - The consumer must use the returned tensors on the **current**
      stream. We insert a GPU-side wait so the current stream sees the
      copy as completed; the host returns immediately.
    - For maximum throughput, pair this with
      ``torch.cuda.set_per_process_memory_fraction`` or a persistent
      pool to avoid pinned-allocator pressure under high queue depth.

    Examples
    --------
    >>> import numpy as np  # doctest: +SKIP
    >>> def load(i): return np.random.randn(2048, 256).astype("float32")
    >>> pf = CUDAPrefetcher((load(i) for i in range(N)),
    ...                     device="cuda:0", queue_depth=2)   # doctest: +SKIP
    >>> for shot in pf:                                       # doctest: +SKIP
    ...     pred = solver(shot)                               # doctest: +SKIP
    """

    def __init__(
        self,
        source: Iterable[Any],
        *,
        device: str | torch.device = "cuda",
        queue_depth: int = 2,
        stream: "torch.cuda.Stream | None" = None,
    ) -> None:
        self.device = torch.device(device)
        if self.device.type != "cuda":
            raise ValueError(
                f"CUDAPrefetcher needs a CUDA device; got {self.device}"
            )
        if not torch.cuda.is_available():
            raise RuntimeError("CUDAPrefetcher needs CUDA, but torch.cuda is unavailable.")
        self._stream = stream or torch.cuda.Stream(device=self.device)
        # Inner prefetcher receives (item, event) tuples.
        self._inner = Prefetcher(
            self._stage_iter(source),
            queue_depth=queue_depth,
            name="CUDAPrefetcher",
        )

    def _stage_iter(self, source: Iterable[Any]):
        """Yield ``(staged_item, copy_done_event)`` per source item.

        The H2D copy is issued on the side stream and we record an event
        immediately after. The event is what the consumer waits on.
        """
        for item in source:
            with torch.cuda.stream(self._stream):
                staged = _stage_to_device(item, self.device)
                event = torch.cuda.Event(blocking=False)
                event.record(self._stream)
            yield (staged, event)

    def __iter__(self) -> "CUDAPrefetcher":
        return self

    def __next__(self) -> Any:
        staged, event = next(self._inner)
        # GPU-side wait: enqueue a wait on the *current* stream so the
        # next kernel sees the copied data as ready, without blocking
        # the host.
        torch.cuda.current_stream(self.device).wait_event(event)
        return staged

    def __enter__(self) -> "CUDAPrefetcher":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def close(self) -> None:
        self._inner.close()


# One side stream per CUDA device for the whole process. PyTorch's caching
# allocator keeps a separate pool per stream, so a fresh stream per call would
# strand every freed chunk in a pool nobody allocates from again.
_SIDE_STREAMS: dict[int, "torch.cuda.Stream"] = {}
_SIDE_STREAMS_LOCK = threading.Lock()


def _side_stream(device: torch.device) -> "torch.cuda.Stream":
    with _SIDE_STREAMS_LOCK:
        stream = _SIDE_STREAMS.get(device.index)
        if stream is None:
            stream = _SIDE_STREAMS[device.index] = torch.cuda.Stream(device=device)
        return stream


def _index_rows(chunk: Any, nrows: int) -> "torch.Tensor | None":
    """``chunk`` as a 1-D int64 index tensor, or None if it is anything else."""
    if isinstance(chunk, (slice, tuple)) or chunk is None:
        return None
    try:
        idx = torch.as_tensor(chunk)
    except Exception:
        return None
    if idx.ndim != 1 or idx.dtype == torch.bool or idx.is_floating_point() or idx.is_complex():
        return None
    idx = idx.to(torch.int64)
    if idx.numel() and (int(idx.min()) < 0 or int(idx.max()) >= nrows):
        return None        # let plain indexing wrap it or raise its own error
    return idx


def _gather_pinned(data: torch.Tensor, chunk: Any, buf: "torch.Tensor | None"):
    """Gather ``data[chunk]`` into page-locked memory, reusing ``buf``."""
    idx = _index_rows(chunk, data.shape[0]) if data.ndim else None
    rows = None if idx is not None else data[chunk]
    shape = (idx.numel(), *data.shape[1:]) if idx is not None else tuple(rows.shape)
    numel = 1
    for n in shape:
        numel *= n
    if buf is None or buf.numel() < numel:
        buf = None      # drop the small one before asking for a larger one
        buf = torch.empty(numel, dtype=data.dtype, pin_memory=True)
    host = buf[:numel].view(shape)
    if idx is not None:
        torch.index_select(data, 0, idx, out=host)
    else:
        host.copy_(rows)
    return host, buf


def _stage_worker(data, chunks, device, stream, permit, stop, q) -> None:
    """Thread body of :class:`_ChunkStager`: stage one chunk per permit."""
    buf = None
    try:
        for chunk in chunks:
            permit.acquire()
            if stop.is_set():
                return
            host, buf = _gather_pinned(data, chunk, buf)
            with torch.cuda.stream(stream):
                staged = host.to(device, non_blocking=True)
                event = torch.cuda.Event()
                event.record(stream)
            q.put((staged, event))
            del staged
            # The copy reads the pinned buffer until the event fires; the
            # next gather must not overwrite it earlier.
            event.synchronize()
    except BaseException as e:  # noqa: BLE001 - ferried to the consumer
        q.put(_Err(e))


class _ChunkStager:
    """Iterator behind :func:`stage_chunks` for CPU data and a CUDA target."""

    def __init__(self, data: torch.Tensor, chunks: Sequence[Any], device: torch.device) -> None:
        chunks = list(chunks)
        self._nchunks = len(chunks)
        self._device = device
        self._taken = 0
        self._closed = False
        self._stop = threading.Event()
        # One permit = the worker may stage one more chunk. It starts with one
        # and gets the next when the consumer takes a chunk, so it is never
        # more than one chunk ahead.
        self._permit = threading.Semaphore(1)
        self._q: queue.Queue = queue.Queue()
        # The worker gets the pieces, not ``self``: a stager dropped without
        # close() can then be collected, and ``__del__`` stops the thread.
        self._thread = threading.Thread(
            target=_stage_worker, name="stage_chunks", daemon=True,
            args=(data, chunks, device, _side_stream(device),
                  self._permit, self._stop, self._q))
        self._thread.start()

    # ---------------------------------------------------------------- consumer
    def __iter__(self) -> "_ChunkStager":
        return self

    def __next__(self) -> torch.Tensor:
        if self._closed or self._taken >= self._nchunks:
            raise StopIteration
        item = self._q.get()
        if isinstance(item, _Err):
            self.close()
            raise item.exc
        staged, event = item
        self._taken += 1
        # The chunk was allocated and filled on the side stream: make the
        # consumer's stream wait for the copy (on the GPU, not on the host) and
        # tell the allocator not to recycle the block while that stream uses it.
        current = torch.cuda.current_stream(self._device)
        current.wait_event(event)
        staged.record_stream(current)
        self._permit.release()
        return staged

    def __enter__(self) -> "_ChunkStager":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def close(self) -> None:
        """Stop the worker and drop the chunk staged ahead, if any."""
        if self._closed:
            return
        self._closed = True
        self._stop.set()
        self._permit.release()
        self._thread.join()
        try:
            while True:
                self._q.get_nowait()
        except queue.Empty:
            pass

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


class _ChunkMover:
    """:func:`stage_chunks` without read-ahead: ``data[chunk].to(device)``."""

    def __init__(self, data: Any, chunks: Sequence[Any], device: Any) -> None:
        self._data = data
        self._chunks = iter(list(chunks))
        self._device = device

    def __iter__(self) -> "_ChunkMover":
        return self

    def __next__(self) -> Any:
        chunk = next(self._chunks)
        return self._data[chunk].to(self._device)

    def __enter__(self) -> "_ChunkMover":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def close(self) -> None:
        self._chunks = iter(())


def stage_chunks(data: Any, chunks: Sequence[Any], device: Any) -> Iterator[Any]:
    """Yield ``data[chunk]`` on ``device`` for each chunk, reading one ahead.

    For a CPU tensor and a CUDA device, a background thread gathers the next
    chunk into page-locked memory and copies it on a side CUDA stream while the
    caller computes on the current one, so the gather and the host-to-device
    copy overlap the solver instead of stalling it. The first chunk is started
    when this function is called. The worker is never more than one chunk
    ahead: with the chunk the caller holds, two chunks are on the device.

    In every other case (data already on the device, CPU target, not a tensor)
    each ``next()`` returns ``data[chunk].to(device)``, as a plain loop would.

    The values are identical either way. Use it as a context manager, or call
    ``close()``, so the worker is stopped when the loop is left early::

        with stage_chunks(obs, chunks, device) as staged:
            for chunk in chunks:
                syn = solver(...)
                obs_chunk = next(staged)

    Parameters
    ----------
    data
        Indexable along its first axis; a ``torch.Tensor`` for read-ahead.
    chunks
        One index per chunk (integer arrays, slices, ...), in the order the
        caller will ask for them.
    device
        Target device.
    """
    if isinstance(data, torch.Tensor) and data.device.type == "cpu":
        try:
            dev = torch.device(device)
        except (TypeError, RuntimeError):
            dev = None
        if dev is not None and dev.type == "cuda" and torch.cuda.is_available():
            if dev.index is None:
                dev = torch.device("cuda", torch.cuda.current_device())
            return _ChunkStager(data, chunks, dev)
    return _ChunkMover(data, chunks, device)


__all__ = ["CUDAPrefetcher", "stage_chunks"]
