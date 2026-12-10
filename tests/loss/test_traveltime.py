"""Tests for the cross-correlation travel-time misfit (Luo & Schuster 1991).

The comparison with the equations of the paper is in
``test_paper_eqs_corr.py``; this file checks the behaviour of the two picks
and the options.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from sweepx.loss import CrossCorrelationTraveltimeLoss, cross_correlation_traveltime_loss

PICKS = ("peak", "soft")


def _ricker(t, t0, fc=15.0):
    x = (math.pi * fc * (t - t0)) ** 2
    return (1.0 - 2.0 * x) * np.exp(-x)


def _shifted_pair(nt=512, dt=1e-3, t0=0.15, shift_samples=10, fc=15.0):
    """obs arrives ``shift_samples`` before syn: the lag is ``-shift_samples``."""
    t = np.arange(nt) * dt
    obs = _ricker(t, t0, fc)
    syn = _ricker(t, t0 + shift_samples * dt, fc)
    return (
        torch.tensor(syn, dtype=torch.float64).view(1, nt, 1, 1),
        torch.tensor(obs, dtype=torch.float64).view(1, nt, 1, 1),
        dt,
    )


def _lag_samples(syn, obs, **kw):
    """|lag| in samples from the per-trace misfit."""
    loss = CrossCorrelationTraveltimeLoss(dt=1.0, reduction="none", **kw)(syn, obs)
    return torch.sqrt(2.0 * loss).reshape(-1)


def test_default_is_peak_pick():
    assert CrossCorrelationTraveltimeLoss().pick == "peak"


@pytest.mark.parametrize("pick", PICKS)
def test_zero_for_identical_traces(pick):
    syn, obs, dt = _shifted_pair(shift_samples=0)
    loss = CrossCorrelationTraveltimeLoss(dt=dt, pick=pick, reduction="sum")(syn, obs)
    assert float(loss) < 1e-20


@pytest.mark.parametrize("pick", PICKS)
def test_recovers_integer_shift(pick):
    shift = 12
    syn, obs, dt = _shifted_pair(shift_samples=shift, nt=1024)
    loss = CrossCorrelationTraveltimeLoss(dt=dt, pick=pick, reduction="sum")(syn, obs)
    assert math.isclose(float(loss), 0.5 * (shift * dt) ** 2, rel_tol=1e-9)


def test_peak_pick_recovers_fractional_shift():
    """Parabolic refinement: error well below one sample for 15 Hz at 1 ms."""
    for shift in (-7.5, -0.3, 0.2, 3.7, 12.49, 12.51):
        syn, obs, _ = _shifted_pair(shift_samples=shift, nt=1024)
        assert abs(float(_lag_samples(syn, obs)[0]) - abs(shift)) < 2e-3, shift


def test_peak_pick_is_nearly_continuous_when_the_integer_lag_changes():
    """The jump of the parabolic pick at a half-sample shift is O((f dt)^2)."""
    lags = []
    for shift in np.linspace(4.0, 6.0, 81):
        syn, obs, _ = _shifted_pair(shift_samples=float(shift), nt=1024)
        lags.append(float(_lag_samples(syn, obs)[0]))
    step = np.abs(np.diff(lags))
    assert step.max() < 2.0 * 0.025 + 2e-3      # shift increment is 0.025


@pytest.mark.parametrize("pick", PICKS)
def test_monotone_in_shift_magnitude(pick):
    losses = []
    for k in [1, 4, 9, 16, 25]:
        syn, obs, dt = _shifted_pair(shift_samples=k, nt=1024)
        losses.append(float(
            CrossCorrelationTraveltimeLoss(dt=dt, pick=pick, reduction="sum")(syn, obs)))
    assert all(b > a for a, b in zip(losses, losses[1:])), losses


def test_peak_pick_does_not_depend_on_amplitude():
    syn, obs, dt = _shifted_pair(shift_samples=6.3)
    f = CrossCorrelationTraveltimeLoss(dt=dt, reduction="sum")
    assert math.isclose(float(f(3.0 * syn, obs)), float(f(syn, 0.2 * obs)), rel_tol=1e-9)


def _noisy_pair(noise, seed=1, nt=400, dt=0.004):
    t = np.arange(nt) * dt
    g = torch.Generator().manual_seed(seed)
    syn = torch.tensor(_ricker(t, 0.8 + 10 * dt, 8.0)) + noise * torch.randn(nt, generator=g, dtype=torch.float64)
    obs = torch.tensor(_ricker(t, 0.8, 8.0)) + noise * torch.randn(nt, generator=g, dtype=torch.float64)
    return syn.view(1, nt, 1, 1), obs.view(1, nt, 1, 1)


def test_noise_biases_the_soft_pick_towards_zero_lag_more_than_the_peak_pick():
    """True lag 10 samples, noise std 0.2 of the peak, mean over 20 draws."""
    peak, soft = [], []
    for seed in range(20):
        syn, obs = _noisy_pair(0.2, seed)
        peak.append(float(_lag_samples(syn, obs)[0]))
        soft.append(float(_lag_samples(syn, obs, pick="soft")[0]))
    assert abs(np.mean(peak) - 10.0) < 1.0
    assert abs(np.mean(peak) - 10.0) < abs(np.mean(soft) - 10.0)


def _two_events(nt=400, dt=0.004):
    """Events with lags -10 (8 Hz) and -30 samples (6 Hz, amplitude 0.7)."""
    t = np.arange(nt) * dt
    obs = _ricker(t, 0.5, 8.0) + 0.7 * _ricker(t, 1.1, 6.0)
    syn = _ricker(t, 0.5 + 10 * dt, 8.0) + 0.7 * _ricker(t, 1.1 + 30 * dt, 6.0)
    return (torch.tensor(syn).view(1, nt, 1, 1), torch.tensor(obs).view(1, nt, 1, 1))


def test_two_events_peak_pick_follows_one_event_inside_max_lag():
    syn, obs = _two_events()
    # Soft pick: a compromise between the two lags.
    assert 15.0 < float(_lag_samples(syn, obs, pick="soft")[0]) < 25.0
    # Peak pick inside a lag window: the stronger event, within one sample.
    assert abs(float(_lag_samples(syn, obs, max_lag=50)[0]) - 10.0) < 1.0
    # Peak pick over all lags: the cross term between the two events wins.
    assert float(_lag_samples(syn, obs)[0]) > 100.0


def test_max_lag_end_point_has_no_refinement_and_zero_gradient():
    syn, obs, dt = _shifted_pair(shift_samples=20)
    syn.requires_grad_(True)
    loss = CrossCorrelationTraveltimeLoss(dt=1.0, max_lag=8, reduction="sum")(syn, obs)
    assert float(loss) == 0.5 * 8.0 ** 2
    (g,) = torch.autograd.grad(loss, syn)
    assert float(g.abs().max()) == 0.0


def test_max_lag_larger_than_the_record_is_all_lags():
    syn, obs, dt = _shifted_pair(shift_samples=20.4)
    a = CrossCorrelationTraveltimeLoss(dt=dt, max_lag=10 ** 6)(syn, obs)
    b = CrossCorrelationTraveltimeLoss(dt=dt)(syn, obs)
    assert float(a) == float(b)


def _band_limited(seed, nt=300, nr=4):
    """Smooth random traces (Gaussian low-pass), obs = shifted + perturbed syn."""
    g = torch.Generator().manual_seed(seed)
    f = torch.fft.rfftfreq(nt)
    taper = torch.exp(-(f / 0.04) ** 2)
    win = torch.hann_window(nt, dtype=torch.float64)[:, None]

    def smooth(x):
        return torch.fft.irfft(torch.fft.rfft(x, dim=0) * taper[:, None], n=nt, dim=0)

    base = smooth(torch.randn(nt, nr, generator=g, dtype=torch.float64))
    shift = torch.tensor([3.3, -6.7, 0.4, 11.5])[:nr]
    phase = torch.exp(-2j * math.pi * f[:, None] * shift[None, :])
    obs = torch.fft.irfft(torch.fft.rfft(base, dim=0) * phase, n=nt, dim=0)
    syn = base + 0.1 * smooth(torch.randn(nt, nr, generator=g, dtype=torch.float64))
    return (win * syn)[None, :, :, None].contiguous(), (win * obs)[None, :, :, None].contiguous()


@pytest.mark.parametrize("pick", PICKS)
def test_directional_derivative_band_limited(pick):
    """Central finite difference of the misfit along a smooth direction.

    The perturbation moves the peak pick by a fraction of a sample without
    changing the integer lag, where the misfit is smooth.
    """
    syn, obs = _band_limited(0)
    v, _ = _band_limited(7)
    v = v / v.norm()
    loss = CrossCorrelationTraveltimeLoss(dt=0.004, pick=pick, reduction="sum")
    syn.requires_grad_(True)
    (g,) = torch.autograd.grad(loss(syn, obs), syn)
    ad = float((g * v).sum())
    with torch.no_grad():
        h = 1e-5 * float(syn.abs().max())
        fd = float(loss(syn + h * v, obs) - loss(syn - h * v, obs)) / (2 * h)
        # the pick moves with the perturbation
        big = 1e-2 * float(syn.abs().max())
        moved = (_lag_samples(syn + big * v, obs, pick=pick)
                 - _lag_samples(syn - big * v, obs, pick=pick)).abs()
    assert float(moved.max()) > 1e-4
    assert abs(ad) > 0
    assert math.isclose(ad, fd, rel_tol=1e-6), (ad, fd)


@pytest.mark.parametrize("pick", PICKS)
def test_gradient_finite_and_nontrivial_float32(pick):
    syn, obs, dt = _shifted_pair(shift_samples=5, nt=512)
    syn = syn.float().clone().requires_grad_(True)
    CrossCorrelationTraveltimeLoss(dt=dt, pick=pick, reduction="sum")(
        syn, obs.float()).backward()
    assert torch.isfinite(syn.grad).all()
    assert syn.grad.abs().sum() > 0


def test_dead_synthetic_trace_gives_zero_residual():
    syn, obs, dt = _shifted_pair(shift_samples=5)
    syn = torch.zeros_like(syn).requires_grad_(True)
    loss = CrossCorrelationTraveltimeLoss(dt=dt, reduction="sum")(syn, obs)
    (g,) = torch.autograd.grad(loss, syn)
    assert float(loss) == 0.0 and float(g.abs().max()) == 0.0


def test_functional_alias_matches_module():
    syn, obs, dt = _shifted_pair(shift_samples=3)
    for kw in ({}, {"max_lag": 40}, {"pick": "soft", "power": 2.0},
               {"pick": "soft", "power": 4.0, "sigma": 100.0}):
        a = CrossCorrelationTraveltimeLoss(dt=dt, reduction="sum", **kw)(syn, obs)
        b = cross_correlation_traveltime_loss(syn, obs, dt=dt, reduction="sum", **kw)
        assert float(a) == float(b)


def test_soft_pick_gate_and_power():
    """The retained centroid with its options: within half a sample of the shift."""
    shift = 12
    syn, obs, dt = _shifted_pair(shift_samples=shift, nt=1024)
    lag = _lag_samples(syn, obs, pick="soft", power=8.0, sigma=200.0)
    assert abs(float(lag[0]) - shift) < 0.5


def test_invalid_params():
    with pytest.raises(ValueError):
        CrossCorrelationTraveltimeLoss(dt=0.0)
    with pytest.raises(ValueError):
        CrossCorrelationTraveltimeLoss(pick="soft", power=-1)
    with pytest.raises(ValueError):
        CrossCorrelationTraveltimeLoss(pick="soft", sigma=0.0)
    with pytest.raises(ValueError):
        CrossCorrelationTraveltimeLoss(pick="argmax")
    with pytest.raises(ValueError):
        CrossCorrelationTraveltimeLoss(max_lag=0)
    with pytest.raises(ValueError):
        CrossCorrelationTraveltimeLoss(max_lag=2.5)


def test_soft_pick_options_are_rejected_by_the_peak_pick():
    with pytest.raises(ValueError):
        CrossCorrelationTraveltimeLoss(power=2.0)
    with pytest.raises(ValueError):
        CrossCorrelationTraveltimeLoss(pick="peak", sigma=50.0)
