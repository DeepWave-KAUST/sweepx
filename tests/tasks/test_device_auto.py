"""``device: auto`` picks CUDA, then Apple's MPS (one process only), then the CPU."""
import pytest
import torch

from sweepx.tasks._helpers.util import _resolve_device
from sweepx.tasks.runtime.distributed import resolve_dist_device


@pytest.fixture
def no_cuda_mps(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)
    monkeypatch.delenv("WORLD_SIZE", raising=False)


def test_auto_picks_mps_without_cuda(no_cuda_mps):
    assert _resolve_device("auto").type == "mps"
    assert resolve_dist_device("auto", 0).type == "mps"


def test_auto_keeps_multi_rank_runs_off_mps(no_cuda_mps, monkeypatch):
    monkeypatch.setenv("WORLD_SIZE", "2")         # gloo cannot reduce MPS tensors
    assert _resolve_device("auto").type == "cpu"
    assert resolve_dist_device("auto", 1).type == "cpu"


def test_auto_prefers_cuda(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)
    assert _resolve_device("auto").type == "cuda"
    assert resolve_dist_device("auto", 3) == torch.device("cuda:3")


def test_auto_falls_back_to_cpu(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    assert _resolve_device("auto").type == "cpu"


def test_explicit_devices_are_honoured(no_cuda_mps):
    assert _resolve_device("cpu").type == "cpu"
    assert _resolve_device("mps").type == "mps"
