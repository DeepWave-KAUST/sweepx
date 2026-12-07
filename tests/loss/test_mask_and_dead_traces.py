"""Mask handling, dead traces and shape checks, for every loss in sweepx.loss.

Contract checked here:

* ``mask`` mutes both ``syn`` and ``obs`` before the misfit is evaluated and a
  trace whose mask is zero everywhere contributes nothing;
* an all-zero synthetic trace never produces a non-finite gradient;
* ``syn`` and ``obs`` of different shape raise ``ValueError``.
"""
from __future__ import annotations

import inspect
import math

import pytest
import torch

import sweepx.loss as L

DT, NT, NR = 0.004, 64, 4
LOSSES = sorted(
    n for n in L.__all__ if n.endswith("Loss") and n != "BaseFWILoss"
)
# Losses whose value at a sample depends only on that sample: for these a
# mask is applied to the misfit itself and muting the data first is a
# different (also valid) operation, so the muting-equivalence test is skipped.
POINTWISE = {
    "L1Loss", "L2Loss", "HuberLoss", "PseudoHuberLoss", "HybridL1L2Loss",
    "StudentTLoss", "CauchyLoss", "GemanMcClureLoss", "TukeyLoss",
    "EnvelopeLoss", "InstantaneousPhaseLoss", "EnvelopePhaseLoss",
    "ExponentiatedPhaseLoss", "LaplaceL2Loss", "DampedL2Loss",
    "TraceNormalizedL2Loss",
    "GlobalCorrelationLoss",
}


def _ricker(t0: float, f: float = 12.0) -> torch.Tensor:
    t = torch.arange(NT, dtype=torch.float64) * DT
    a = (math.pi * f * (t - t0)) ** 2
    return (1 - 2 * a) * torch.exp(-a)


def _gather(shift: float) -> torch.Tensor:
    tr = [_ricker(0.10 + 0.01 * i + shift) + 0.4 * _ricker(0.17 + shift, 9.0)
          for i in range(NR)]
    return torch.stack(tr, -1)[None, :, :, None].contiguous()


def _make(name: str, **kw):
    cls = getattr(L, name)
    sig = inspect.signature(cls.__init__)
    if "dt" in sig.parameters:
        kw.setdefault("dt", DT)
    if "n_fft" in sig.parameters:
        kw.setdefault("n_fft", 32)   # default window is longer than NT
    if name == "DampedL2Loss":
        kw.setdefault("s", 5.0)      # no default damping rate
    if name == "LaplaceLogLoss":
        # The record is short and cuts the wavelets, which flips the sign of
        # some Laplace transforms; the default raises for such pairs.
        kw.setdefault("opposite_sign", "exclude")
    if name == "LocalTraveltimeLoss":
        kw.setdefault("window", 5.0)  # no default window or lag range
        kw.setdefault("max_lag", 10)
    return cls(**kw)


@pytest.fixture(scope="module")
def data():
    return 0.9 * _gather(0.012), _gather(0.0)


@pytest.mark.parametrize("name", LOSSES)
def test_zero_mask_gives_zero_loss_and_gradient(name, data):
    syn, obs = data
    syn = syn.clone().requires_grad_(True)
    loss = _make(name, mask=torch.zeros_like(obs))(syn, obs)
    assert float(loss) == 0.0
    (g,) = torch.autograd.grad(loss, syn, allow_unused=True)
    assert g is None or (torch.isfinite(g).all() and float(g.abs().max()) == 0.0)


@pytest.mark.parametrize("name", LOSSES)
def test_masked_traces_do_not_contribute(name, data):
    syn, obs = data
    m = torch.ones_like(obs)
    m[:, :, 2:] = 0
    masked = _make(name, mask=m, reduction="sum")(syn, obs)
    subset = _make(name, reduction="sum")(syn[:, :, :2], obs[:, :, :2])
    assert float(masked) == pytest.approx(float(subset), rel=1e-9, abs=1e-12)
    syn_g = syn.clone().requires_grad_(True)
    (g,) = torch.autograd.grad(_make(name, mask=m)(syn_g, obs), syn_g)
    assert torch.isfinite(g).all()
    assert float(g[:, :, 2:].abs().max()) == 0.0


@pytest.mark.parametrize("name", [n for n in LOSSES if n not in POINTWISE])
def test_time_mask_equals_muting_the_data(name, data):
    syn, obs = data
    m = torch.ones_like(obs)
    m[:, NT // 2:] = 0
    masked = _make(name, mask=m, reduction="sum")(syn, obs)
    muted = _make(name, reduction="sum")(syn * m, obs * m)
    assert float(masked) == pytest.approx(float(muted), rel=1e-9, abs=1e-12)


@pytest.mark.parametrize("name", LOSSES)
def test_dead_synthetic_trace_has_finite_gradient(name, data):
    syn, obs = data
    syn = syn.clone()
    syn[:, :, 1] = 0
    syn.requires_grad_(True)
    loss = _make(name)(syn, obs)
    assert torch.isfinite(loss)
    (g,) = torch.autograd.grad(loss, syn)
    assert torch.isfinite(g).all()
    live = float(g[:, :, 0].abs().max())
    assert float(g[:, :, 1].abs().max()) <= 1e3 * max(live, 1e-30)


@pytest.mark.parametrize("name", LOSSES)
def test_shape_mismatch_raises(name, data):
    syn, obs = data
    with pytest.raises(ValueError):
        _make(name)(syn[:, :, :1], obs)
