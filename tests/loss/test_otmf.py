"""Tests for the Optimal Transport of the Matching Filter (OTMF) misfit
(Sun & Alkhalifah 2019)."""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from sweepx.loss import L2Loss, OTMFLoss, otmf_loss

# Default: filter divided by the observed spectrum (eq. 8, 10 % of the peak),
# W2^2 to the band-limited delta of eq. 13.
# Retained moment form: direction="syn", target="delta" (eq. 20).
RETAINED = {"direction": "syn", "target": "delta", "epsilon": 1e-8}
CONFIGS = {
    "default": {},
    "order1": {"order": 1},
    "gaussian": {"target": "gaussian", "sigma": 0.01},
    "delta": {"target": "delta"},
    "syn_bandlimited": {"direction": "syn"},
    "abs": {"positive": "abs"},
    "linear": {"positive": "linear"},
    "retained": {"direction": "syn", "target": "delta", "epsilon": 1e-4},
}


def _ricker(t, t0, fc=15.0):
    x = (math.pi * fc * (t - t0)) ** 2
    return (1.0 - 2.0 * x) * np.exp(-x)


def _shifted(nt=512, dt=1e-3, t0=0.15, dt_shift=0.0):
    t = np.arange(nt) * dt
    return (
        torch.tensor(_ricker(t, t0 + dt_shift), dtype=torch.float64).view(1, nt, 1, 1),
        torch.tensor(_ricker(t, t0), dtype=torch.float64).view(1, nt, 1, 1),
        dt,
    )


def test_default_is_zero_for_identical_signals():
    """With the band-limited target the filter of identical traces is the
    target itself (Sun & Alkhalifah 2019b, text after eq. 20)."""
    _, o, dt = _shifted(nt=1024, t0=0.5)
    assert abs(float(OTMFLoss(dt=dt, reduction="sum")(o, o))) < 1e-12
    assert abs(float(OTMFLoss(dt=dt, order=1, reduction="sum")(o, o))) < 1e-12


def test_delta_target_small_positive_for_identical_signals():
    """With an exact delta target (eq. 20) the band-limited filter of
    identical traces leaves a small positive value."""
    _, o, dt = _shifted(nt=1024, t0=0.5)
    for kw in ({"target": "delta"}, RETAINED):
        baseline = float(OTMFLoss(dt=dt, reduction="sum", **kw)(o, o))
        assert 0.0 < baseline < 1e-2


@pytest.mark.parametrize("cfg", ["default", "order1", "gaussian", "delta",
                                 "syn_bandlimited", "abs", "retained"])
def test_amplitude_invariance(cfg):
    """Invariant under positive scaling of either input."""
    s, o, dt = _shifted(nt=512, dt_shift=0.01)
    loss = OTMFLoss(dt=dt, reduction="sum", **CONFIGS[cfg])
    a = loss(s, o)
    assert torch.allclose(a, loss(0.5 * s, o), rtol=1e-9, atol=1e-15)
    assert torch.allclose(a, loss(s, 5.0 * o), rtol=1e-9, atol=1e-15)


@pytest.mark.parametrize("cfg", ["default", "order1", "gaussian", "delta",
                                 "syn_bandlimited", "retained"])
def test_otmf_monotone_across_l2_cycle_skipping(cfg):
    nt, dt = 1024, 1e-3
    t = np.arange(nt) * dt
    o = torch.tensor(_ricker(t, 0.5)).view(1, nt, 1, 1).double()
    shifts = [0.0, 0.003, 0.008, 0.020, 0.030, 0.040, 0.060, 0.080]
    l2_vals, m_vals = [], []
    loss = OTMFLoss(dt=dt, reduction="sum", **CONFIGS[cfg])
    for ms in shifts:
        s = torch.tensor(_ricker(t, 0.5 + ms)).view(1, nt, 1, 1).double()
        l2_vals.append(float(L2Loss(reduction="sum")(s, o)))
        m_vals.append(float(loss(s, o)))
    assert any(b < a for a, b in zip(l2_vals, l2_vals[1:])), l2_vals
    assert all(b > a for a, b in zip(m_vals, m_vals[1:])), m_vals


def test_default_is_shift_squared():
    """For a pure shift the filter distribution is the target moved by the
    shift, so W2^2 = shift^2 and W1 = |shift| (lag in seconds)."""
    nt, dt = 2048, 5e-4
    t = np.arange(nt) * dt
    o = torch.tensor(_ricker(t, 0.5)).view(1, nt, 1, 1).double()
    for shift in (0.005, 0.010, 0.020, 0.040):
        s = torch.tensor(_ricker(t, 0.5 + shift)).view(1, nt, 1, 1).double()
        w2 = float(OTMFLoss(dt=dt, reduction="sum")(s, o))
        w1 = float(OTMFLoss(dt=dt, order=1, reduction="sum")(s, o))
        assert w2 == pytest.approx(shift ** 2, rel=0.02)
        assert w1 == pytest.approx(shift, rel=0.02)


def test_delta_target_order_2_quadratic_in_shift():
    """Exact delta target (retained form): value for identical traces plus
    shift^2."""
    nt, dt = 2048, 5e-4
    t = np.arange(nt) * dt
    o = torch.tensor(_ricker(t, 0.5)).view(1, nt, 1, 1).double()
    loss = OTMFLoss(dt=dt, order=2, reduction="sum", **RETAINED)
    baseline = float(loss(o, o))
    for shift in (0.005, 0.010, 0.020, 0.040):
        s = torch.tensor(_ricker(t, 0.5 + shift)).view(1, nt, 1, 1).double()
        actual = float(loss(s, o)) - baseline
        assert abs(actual - shift ** 2) < 0.15 * shift ** 2 + 1e-7, (shift, actual)


@pytest.mark.parametrize("cfg", list(CONFIGS))
def test_directional_derivative(cfg):
    """Autograd gradient against central finite differences (float64)."""
    torch.manual_seed(1)
    nt, dt = 96, 0.004
    t = np.arange(nt) * dt
    obs = torch.tensor(np.stack([_ricker(t, 0.15, 12.0) + 0.5 * _ricker(t, 0.24, 9.0),
                                 _ricker(t, 0.18, 12.0)], -1))[None, :, :, None]
    syn = torch.tensor(np.stack([1.4 * _ricker(t, 0.16, 12.0) + 0.5 * _ricker(t, 0.22, 9.0),
                                 0.8 * _ricker(t, 0.20, 12.0)], -1))[None, :, :, None]
    syn = (syn + 0.01 * torch.randn_like(syn)).requires_grad_(True)
    loss = OTMFLoss(dt=dt, **CONFIGS[cfg])
    (g,) = torch.autograd.grad(loss(syn, obs), syn)
    v = torch.randn_like(syn)
    v /= v.norm()
    ad = float((g * v).sum())
    errs = []
    with torch.no_grad():
        for h in (1e-4, 1e-5, 1e-6):
            fd = float(loss(syn + h * v, obs) - loss(syn - h * v, obs)) / (2 * h)
            errs.append(abs(fd - ad) / max(abs(fd), abs(ad)))
    assert min(errs) < 1e-6, (ad, errs)


def test_quantile_map_thin_target_insensitive_to_round_off():
    """The running sum of a narrow Gaussian target reaches one up to round-off
    long before the end of the lag axis; a level within round-off of one must
    not be sent to a lag picked by the round-off."""
    from sweepx.loss.otmf import _quantile_map

    n, dt = 192, 0.004
    lag = (torch.arange(n, dtype=torch.float64) - n // 2) * dt
    tp = torch.exp(-0.5 * (lag / 0.01) ** 2)
    tp = (tp / tp.sum())[None]
    gen = torch.Generator().manual_seed(0)
    wp = torch.rand(n, generator=gen, dtype=torch.float64) + 0.1
    wp = wp / wp.sum()
    q0 = _quantile_map(wp[None], tp, lag, dt)
    for _ in range(20):
        w = wp * (1 + 1e-14 * torch.randn(n, generator=gen, dtype=torch.float64))
        q = _quantile_map((w / w.sum())[None], tp, lag, dt)
        assert float((q - q0).abs().max()) < 1e-9


@pytest.mark.parametrize("cfg", list(CONFIGS))
def test_mask_and_dead_trace(cfg):
    nt, dt = 96, 0.004
    t = np.arange(nt) * dt
    obs = torch.tensor(np.stack([_ricker(t, 0.15 + 0.01 * i, 12.0) for i in range(3)], -1))
    obs = obs[None, :, :, None]
    syn = torch.roll(obs, 3, dims=1).clone()
    m = torch.ones_like(obs)
    m[:, :, 2:] = 0
    if cfg != "linear":       # the automatic shift of "linear" is a batch quantity
        masked = OTMFLoss(dt=dt, mask=m, reduction="sum", **CONFIGS[cfg])(syn, obs)
        subset = OTMFLoss(dt=dt, reduction="sum", **CONFIGS[cfg])(syn[:, :, :2], obs[:, :, :2])
        assert float(masked) == pytest.approx(float(subset), rel=1e-9)
    syn[:, :, 1] = 0                               # dead synthetic trace
    syn.requires_grad_(True)
    val = OTMFLoss(dt=dt, **CONFIGS[cfg])(syn, obs)
    (g,) = torch.autograd.grad(val, syn)
    assert torch.isfinite(val) and torch.isfinite(g).all()
    obs0 = obs.clone()
    obs0[:, :, 0] = 0                              # dead observed trace
    val = OTMFLoss(dt=dt, **CONFIGS[cfg])(syn, obs0)
    (g,) = torch.autograd.grad(val, syn)
    assert torch.isfinite(val) and torch.isfinite(g).all()


def test_gradient_flow_single_precision():
    s, o, dt = _shifted(nt=512, dt_shift=0.005)
    s = s.float().clone().requires_grad_(True)
    o = o.float()
    OTMFLoss(dt=dt, reduction="sum")(s, o).backward()
    assert s.grad is not None and torch.isfinite(s.grad).all()
    assert s.grad.abs().sum() > 0


def test_invalid_params():
    with pytest.raises(ValueError):
        OTMFLoss(dt=0)
    with pytest.raises(ValueError):
        OTMFLoss(epsilon=-0.1)
    with pytest.raises(ValueError):
        OTMFLoss(positive="garbage")
    with pytest.raises(ValueError):
        OTMFLoss(order=3)
    with pytest.raises(ValueError):
        OTMFLoss(direction="reverse")
    with pytest.raises(ValueError):
        OTMFLoss(target="sinc")
    with pytest.raises(ValueError):
        OTMFLoss(target="gaussian")                 # needs sigma
    with pytest.raises(ValueError):
        OTMFLoss(target="gaussian", sigma=0.0)


def test_options_that_would_be_ignored_raise():
    with pytest.raises(ValueError):
        OTMFLoss(sigma=0.01)                        # only for target="gaussian"
    with pytest.raises(ValueError):
        OTMFLoss(c=1.0)                             # only for positive="linear"


def test_functional_alias():
    s, o, dt = _shifted(dt_shift=0.004)
    for kw in ({}, {"direction": "syn", "target": "delta", "epsilon": 1e-4},
               {"target": "gaussian", "sigma": 0.01, "order": 1}):
        a = OTMFLoss(dt=dt, **kw)(s, o)
        b = otmf_loss(s, o, dt=dt, **kw)
        assert torch.allclose(a, b, rtol=1e-12, atol=1e-15)
