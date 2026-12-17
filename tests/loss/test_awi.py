"""Tests for the Adaptive Waveform Inversion (AWI) misfit."""

from __future__ import annotations

import math
import warnings

import numpy as np
import pytest
import torch

from sweepx.loss import AWILoss, L2Loss, awi_loss

# Default: reverse AWI, time-domain least squares, mu = 0.01, T = |lag|.
# Retained spectral-division form: direction="syn", solver="spectral".
CONFIGS = {
    "default": {},
    "forward": {"direction": "syn"},
    "gaussian": {"weight": "gaussian"},
    "max_lag": {"max_lag": 0.1},
    "mu_0.1": {"mu": 0.1},
    "spectral_syn": {"direction": "syn", "solver": "spectral"},
    "spectral_obs": {"solver": "spectral", "epsilon": 1e-3},
    "spectral_gaussian": {"solver": "spectral", "weight": "gaussian", "sigma": 0.03},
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


@pytest.mark.parametrize("cfg", list(CONFIGS))
def test_amplitude_invariance(cfg):
    """The filter for syn = c * obs is c times the filter for syn = obs, and
    the ratio of eq. 6 does not depend on c.  Scaling the trace that is
    divided by leaves the filter shape unchanged because the stabiliser is
    relative."""
    s, o, dt = _shifted(nt=256, dt_shift=0.01)
    loss = AWILoss(dt=dt, reduction="sum", **CONFIGS[cfg])
    a = loss(s, o)
    assert torch.allclose(a, loss(0.5 * s, o), rtol=1e-7)
    assert torch.allclose(a, loss(s, 7.3 * o), rtol=1e-7)


@pytest.mark.parametrize("cfg", ["default", "forward", "mu_0.1", "spectral_syn"])
def test_awi_monotone_across_l2_cycle_skipping(cfg):
    """For a 15 Hz Ricker the L2 misfit decreases again beyond a shift of
    about 30 ms; the AWI value keeps growing."""
    nt, dt = 512, 1e-3
    t = np.arange(nt) * dt
    o = torch.tensor(_ricker(t, 0.25), dtype=torch.float64).view(1, nt, 1, 1)
    shifts = [0.0, 0.003, 0.008, 0.020, 0.030, 0.040, 0.060, 0.080]
    l2_vals, awi_vals = [], []
    loss = AWILoss(dt=dt, reduction="sum", **CONFIGS[cfg])
    for ms in shifts:
        s = torch.tensor(_ricker(t, 0.25 + ms), dtype=torch.float64).view(1, nt, 1, 1)
        l2_vals.append(float(L2Loss(reduction="sum")(s, o)))
        awi_vals.append(float(loss(s, o)))
    assert any(b < a for a, b in zip(l2_vals, l2_vals[1:])), l2_vals
    assert all(b > a for a, b in zip(awi_vals, awi_vals[1:])), awi_vals


def test_default_is_half_shift_squared_plus_value_for_identical_traces():
    """For a pure shift the filter is the band-limited spike moved to the
    lag of the shift, so J = shift^2 / 2 + J(identical)."""
    nt, dt = 512, 1e-3
    t = np.arange(nt) * dt
    o = torch.tensor(_ricker(t, 0.25), dtype=torch.float64).view(1, nt, 1, 1)
    loss = AWILoss(dt=dt)
    base = float(loss(o, o))
    assert base > 0
    for shift in (0.02, 0.05, 0.1):
        s = torch.tensor(_ricker(t, 0.25 + shift), dtype=torch.float64).view(1, nt, 1, 1)
        assert float(loss(s, o)) - base == pytest.approx(0.5 * shift ** 2, rel=0.02)


def test_gaussian_weight_saturates_at_one_half():
    """T^2 = 1 - G^2: shifts much larger than sigma all give about 1/2."""
    nt, dt = 512, 1e-3
    t = np.arange(nt) * dt
    o = torch.tensor(_ricker(t, 0.25), dtype=torch.float64).view(1, nt, 1, 1)
    loss = AWILoss(dt=dt, weight="gaussian", sigma=0.01)
    vals = [float(loss(torch.tensor(_ricker(t, 0.25 + sh)).view(1, nt, 1, 1), o))
            for sh in (0.0, 0.01, 0.05, 0.1)]
    assert all(b > a for a, b in zip(vals, vals[1:]))
    # a small part of the filter energy stays near zero lag
    assert vals[-1] == pytest.approx(0.5, abs=5e-3)
    assert vals[-2] == pytest.approx(0.5, abs=5e-3)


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
    loss = AWILoss(dt=dt, **CONFIGS[cfg])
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


@pytest.mark.parametrize("cfg", list(CONFIGS))
def test_mask_and_dead_trace(cfg):
    nt, dt = 96, 0.004
    t = np.arange(nt) * dt
    obs = torch.tensor(np.stack([_ricker(t, 0.15 + 0.01 * i, 12.0) for i in range(3)], -1))
    obs = obs[None, :, :, None]
    syn = torch.roll(obs, 3, dims=1).clone()
    m = torch.ones_like(obs)
    m[:, :, 2:] = 0
    masked = AWILoss(dt=dt, mask=m, reduction="sum", **CONFIGS[cfg])(syn, obs)
    subset = AWILoss(dt=dt, reduction="sum", **CONFIGS[cfg])(syn[:, :, :2], obs[:, :, :2])
    assert float(masked) == pytest.approx(float(subset), rel=1e-9)
    syn[:, :, 1] = 0                               # dead synthetic trace
    syn.requires_grad_(True)
    val = AWILoss(dt=dt, **CONFIGS[cfg])(syn, obs)
    (g,) = torch.autograd.grad(val, syn)
    assert torch.isfinite(val) and torch.isfinite(g).all()
    obs0 = obs.clone()
    obs0[:, :, 0] = 0                              # dead observed trace
    val = AWILoss(dt=dt, **CONFIGS[cfg])(syn, obs0)
    (g,) = torch.autograd.grad(val, syn)
    assert torch.isfinite(val) and torch.isfinite(g).all()



@pytest.mark.parametrize("cfg", list(CONFIGS))
def test_round_off_traces_are_dead_in_single_precision(cfg):
    # Far-offset synthetic traces with no arrival inside the record hold
    # finite-difference round-off of 1e-20-1e-30, not exact zeros.  In single
    # precision these gave NaN gradients; they must behave as zero traces.
    nt, nr, dt = 200, 6, 0.004
    t = np.arange(nt) * dt
    obs = torch.tensor(np.stack([_ricker(t, 0.2 + 0.05 * i, 10.0) for i in range(nr)], -1))
    obs = obs[None, :, :, None].float()
    syn = torch.roll(obs, 4, dims=1).clone()
    syn[:, :, 4] = 1e-20 * torch.randn(nt, 1)
    syn[:, :, 5] = 1e-30 * torch.randn(nt, 1)
    syn.requires_grad_(True)
    val = AWILoss(dt=dt, **CONFIGS[cfg])(syn, obs)
    (g,) = torch.autograd.grad(val, syn)
    assert torch.isfinite(val) and torch.isfinite(g).all()
    assert torch.equal(g[:, :, 4:], torch.zeros_like(g[:, :, 4:]))
    zeros = syn.detach().clone()
    zeros[:, :, 4:] = 0
    assert torch.equal(val, AWILoss(dt=dt, **CONFIGS[cfg])(zeros, obs))
    # Without dead traces the result does not depend on dead_tol.
    live = syn.detach()[:, :, :4]
    a = AWILoss(dt=dt, **CONFIGS[cfg])(live, obs[:, :, :4])
    b = AWILoss(dt=dt, dead_tol=0.0, **CONFIGS[cfg])(live, obs[:, :, :4])
    assert torch.equal(a, b)

def test_single_precision_gradient_is_finite_and_close_to_double():
    s, o, dt = _shifted(nt=256, dt_shift=0.005)
    s32 = s.float().clone().requires_grad_(True)
    AWILoss(dt=dt, reduction="sum")(s32, o.float()).backward()
    s64 = s.clone().requires_grad_(True)
    AWILoss(dt=dt, reduction="sum")(s64, o).backward()
    assert torch.isfinite(s32.grad).all() and s32.grad.abs().sum() > 0
    cos = torch.nn.functional.cosine_similarity(
        s32.grad.double().flatten(), s64.grad.flatten(), dim=0)
    assert float(cos) > 0.999


def test_warns_when_the_solve_does_not_converge():
    s, o, dt = _shifted(nt=256, dt_shift=0.02)
    with pytest.warns(RuntimeWarning, match="cg_tol"):
        AWILoss(dt=dt, mu=1e-8, cg_max_iter=2)(s, o)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        AWILoss(dt=dt)(s, o)


def test_invalid_params():
    with pytest.raises(ValueError):
        AWILoss(dt=0.0)
    with pytest.raises(ValueError):
        AWILoss(mu=-1.0)
    with pytest.raises(ValueError):
        AWILoss(direction="reverse")
    with pytest.raises(ValueError):
        AWILoss(weight="quadratic")
    with pytest.raises(ValueError):
        AWILoss(solver="levinson")
    with pytest.raises(ValueError):
        AWILoss(solver="spectral", epsilon=-1.0)
    with pytest.raises(ValueError):
        AWILoss(dead_tol=-1e-12)
    with pytest.raises(ValueError):
        AWILoss(dead_tol=1.0)


def test_options_that_would_be_ignored_raise():
    with pytest.raises(ValueError):
        AWILoss(epsilon=1e-4)                       # stabiliser of solver="spectral"
    with pytest.raises(ValueError):
        AWILoss(sigma=0.1)                          # only for weight="gaussian"
    for kw in ({"mu": 0.01}, {"max_lag": 0.1}, {"cg_tol": 1e-8}, {"cg_max_iter": 10}):
        with pytest.raises(ValueError):
            AWILoss(solver="spectral", **kw)


def test_functional_alias():
    s, o, dt = _shifted(nt=128, dt_shift=0.004)
    for kw in ({}, {"direction": "syn", "solver": "spectral", "epsilon": 1e-4},
               {"weight": "gaussian", "sigma": 0.02, "mu": 0.05, "max_lag": 0.06}):
        a = AWILoss(dt=dt, **kw)(s, o)
        b = awi_loss(s, o, dt=dt, **kw)
        assert torch.allclose(a, b, rtol=1e-12)
