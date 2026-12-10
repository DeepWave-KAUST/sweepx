"""Mask handling, dead traces and shape checks, for every loss in sweepx.loss.

Contract checked here:

* ``mask`` mutes both ``syn`` and ``obs`` before the misfit is evaluated and a
  trace whose mask is zero everywhere contributes nothing;
* a mask may be given in the inputs' own layout, full or broadcastable, or in
  the canonical layout, and ``"mean"`` divides by the sum of the mask after
  broadcasting;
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
# Losses solved iteratively over the whole gather: a masked trace keeps its
# place with zero residual, which changes the iterates, so the masked value
# equals the value on the remaining traces only at convergence (checked
# against the exact optimum in test_paper_eqs_ot.py).
WHOLE_GATHER_ITERATIVE = {"KantorovichRubinsteinLoss"}
# Losses that pool over neighbouring receivers (Mu et al. 2026, eq. 6): a muted
# trace still takes part in the maximum of its neighbour, so the masked value
# is not the value on the remaining traces.
RECEIVER_POOLING = {"MaxPoolEnvelopeLoss"}
# Losses that compare signals along the receiver axis (Zeng et al. 2025): a
# muted trace is a zero sample of that signal, so the masked value is not the
# value on the remaining traces.
RECEIVER_AXIS = {"FrequencyHVLoss"}
# Losses that stack the traces of a gather (Chen & Peter 2018, linear Radon
# transform): a muted trace adds zero to every stack, which is not the stack
# of the remaining traces at their offsets.
RECEIVER_STACK = {"SlicedWassersteinLoss"}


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
    # FrequencyDomainL2Loss takes dt only for its frequency weight (alpha).
    if "dt" in sig.parameters and name != "FrequencyDomainL2Loss":
        kw.setdefault("dt", DT)
    if "n_fft" in sig.parameters:
        kw.setdefault("n_fft", 32)   # default window is longer than NT
    if name == "DampedL2Loss":
        kw.setdefault("s", 5.0)      # no default damping rate
    if name == "LaplaceLogLoss":
        # The record is short and cuts the wavelets, which flips the sign of
        # some Laplace transforms; the default raises for such pairs.
        kw.setdefault("opposite_sign", "exclude")
    if name == "DampedDeconvolutionLoss":
        # 64 samples at 4 ms: bins every 3.9 Hz, above the default 3 Hz band.
        kw.setdefault("f_max", 40.0)
    if name == "LocalTraveltimeLoss":
        kw.setdefault("window", 5.0)  # no default window or lag range
        kw.setdefault("max_lag", 10)
    if name == "DynamicWarpingTraveltimeLoss":
        kw.setdefault("max_lag", 10)  # no default lag range
    if name == "SourceIndependentCorrelationLoss":
        kw.setdefault("ref_trace", 0)  # no default reference trace
    if name == "MaxPoolEnvelopeLoss":
        kw.setdefault("q", 2)         # the default q = 10 needs more than 10 receivers
    if name in ("HVLoss", "FrequencyHVLoss"):
        kw.setdefault("n_path", 10)   # no default number of path steps
    if name == "WeightedCorrelationLoss":
        kw.setdefault("t0", 0.05)     # no default width
    if name == "SourceIndependentL2Loss":
        kw.setdefault("ref_trace", 0)  # no default reference trace
    if name == "PhaseDerivativeLoss":
        kw.setdefault("freqs", (5.0, 12.0))   # no default frequencies
        kw.setdefault("damping", (0.0, 20.0))  # or damping factors
    if name == "SlicedWassersteinLoss":
        kw.setdefault("offsets", (0.0, 25.0, 50.0, 75.0))   # no default geometry
        kw.setdefault("slopes", (-4e-4, 0.0, 4e-4))
    return cls(**kw)


@pytest.fixture(scope="module")
def data():
    return 0.9 * _gather(0.012), _gather(0.0)


@pytest.mark.parametrize("name", LOSSES)
def test_zero_mask_gives_zero_loss_and_gradient(name, data):
    syn, obs = data
    syn = syn.clone().requires_grad_(True)
    loss = _make(name, mask=torch.zeros_like(obs))(syn, obs)
    assert float(loss.detach()) == 0.0
    (g,) = torch.autograd.grad(loss, syn, allow_unused=True)
    assert g is None or (torch.isfinite(g).all() and float(g.abs().max()) == 0.0)


@pytest.mark.parametrize("name", LOSSES)
def test_masked_traces_do_not_contribute(name, data):
    syn, obs = data
    m = torch.ones_like(obs)
    m[:, :, 2:] = 0
    if name not in WHOLE_GATHER_ITERATIVE | RECEIVER_POOLING | RECEIVER_AXIS | RECEIVER_STACK:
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


@pytest.mark.parametrize("name", LOSSES)
def test_mask_in_the_layout_of_2d_inputs(name, data):
    syn, obs = data
    m = torch.ones_like(obs)
    m[:, :, 2:] = 0
    s2, o2 = syn[0, :, :, 0], obs[0, :, :, 0]
    # full (nt, nrec) mask, (1, nrec) mask broadcast along time, canonical mask
    masks = (m[0, :, :, 0], m[0, :1, :, 0], m)
    for reduction in ("mean", "sum"):
        ref = _make(name, mask=m, reduction=reduction)(syn, obs)
        for mask in masks:
            val = _make(name, mask=mask, reduction=reduction)(s2, o2)
            assert float(val) == pytest.approx(float(ref), rel=1e-9, abs=1e-12)


@pytest.mark.parametrize("name", sorted(POINTWISE))
def test_mean_with_a_broadcast_mask_divides_by_the_broadcast_sum(name):
    syn = torch.cat([0.9 * _gather(0.012)] * 3)
    obs = torch.cat([_gather(0.0)] * 3)
    m = torch.ones(1, NT, 1, 1, dtype=obs.dtype)
    m[:, NT // 2:] = 0
    val = _make(name, mask=m)(syn, obs)
    ref = _make(name, mask=torch.broadcast_to(m, obs.shape).clone())(syn, obs)
    assert float(val) == pytest.approx(float(ref), rel=1e-12, abs=1e-15)
