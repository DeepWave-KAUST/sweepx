"""Tests for the frequency- and Laplace-domain FWI misfits."""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from sweepx.loss import (
    DampedL2Loss,
    FrequencyAmplitudeLoss,
    FrequencyDomainL2Loss,
    FrequencyPhaseLoss,
    LaplaceL2Loss,
    LaplaceLogLoss,
    LogarithmicShinMinLoss,
    L2Loss,
)


def _ricker(t, t0, fc=15.0):
    x = (math.pi * fc * (t - t0)) ** 2
    return (1.0 - 2.0 * x) * np.exp(-x)


def _shifted_pair(nt=512, dt=1e-3, t0=0.15, dt_shift=0.0, fc=15.0):
    t = np.arange(nt) * dt
    return (
        torch.tensor(_ricker(t, t0 + dt_shift, fc), dtype=torch.float64).view(1, nt, 1, 1),
        torch.tensor(_ricker(t, t0, fc), dtype=torch.float64).view(1, nt, 1, 1),
        dt,
    )


# -------------------------------------------------------------------------
# Frequency-domain L2  (Pratt-Shin-Hicks)
# -------------------------------------------------------------------------
def test_freqL2_matches_explicit_rfft_formula():
    """Direct numerical check against 0.5 * sum |rfft(s) - rfft(o)|^2."""
    s, o, _ = _shifted_pair(dt_shift=0.005)
    Ds = torch.fft.rfft(s, dim=-3)
    Do = torch.fft.rfft(o, dim=-3)
    manual = 0.5 * ((Ds - Do).real ** 2 + (Ds - Do).imag ** 2).sum()
    auto = FrequencyDomainL2Loss(reduction="sum")(s, o)
    assert torch.allclose(manual, auto, rtol=1e-5, atol=1e-7)


def test_freqL2_zero_for_identical():
    s = torch.randn(1, 256, 3, 1)
    assert float(FrequencyDomainL2Loss(reduction="sum")(s, s)) < 1e-10


def test_freqL2_band_restriction():
    s, o, _ = _shifted_pair(dt_shift=0.005)
    full = FrequencyDomainL2Loss(reduction="sum")(s, o)
    band = FrequencyDomainL2Loss(freq_band=(5, 30), reduction="sum")(s, o)
    assert 0 < float(band) < float(full)


def test_freqL2_invalid_band():
    import pytest
    with pytest.raises(ValueError):
        FrequencyDomainL2Loss(freq_band=(5, 4))(torch.randn(1, 8, 1, 1),
                                                 torch.randn(1, 8, 1, 1))


# -------------------------------------------------------------------------
# Phase-only / amplitude-only / Shin-Min log
# -------------------------------------------------------------------------
def test_phase_only_zero_for_identical():
    s, o, _ = _shifted_pair()
    assert float(FrequencyPhaseLoss(reduction="sum")(s, s)) < 1e-12


def test_amplitude_only_zero_for_identical():
    s, o, _ = _shifted_pair()
    assert float(FrequencyAmplitudeLoss(reduction="sum")(s, s)) < 1e-12


def test_shin_min_log_zero_for_identical():
    s = torch.randn(1, 256, 2, 1, dtype=torch.float64) + 0.5
    assert float(LogarithmicShinMinLoss(reduction="sum")(s, s)) < 1e-10


def test_shin_min_log_decomposes_amp_plus_phase():
    """|log Ds - log Do|^2 = (log|Ds|-log|Do|)^2 + wrap(arg Ds - arg Do)^2."""
    s, o, _ = _shifted_pair(dt_shift=0.005)
    Ds = torch.fft.rfft(s, dim=-3)
    Do = torch.fft.rfft(o, dim=-3)
    log_amp = torch.log(torch.sqrt(Ds.real ** 2 + Ds.imag ** 2 + 1e-8)) - \
              torch.log(torch.sqrt(Do.real ** 2 + Do.imag ** 2 + 1e-8))
    Phi_s = torch.atan2(Ds.imag, Ds.real)
    Phi_o = torch.atan2(Do.imag, Do.real)
    dphi = torch.atan2(torch.sin(Phi_s - Phi_o), torch.cos(Phi_s - Phi_o))
    manual = 0.5 * (log_amp ** 2 + dphi ** 2).sum()
    auto = LogarithmicShinMinLoss(reduction="sum")(s, o)
    assert torch.allclose(manual, auto, rtol=1e-5, atol=1e-7)


def test_amplitude_only_invariant_to_time_shift():
    """|D(omega)| is shift-invariant => amplitude misfit on a pure shift = 0."""
    s, o, _ = _shifted_pair(dt_shift=0.005, nt=1024)
    loss = FrequencyAmplitudeLoss(reduction="sum")(s, o)
    # very small but not exactly zero because the FFT of a finite shifted
    # window picks up boundary energy
    assert float(loss) < 1e-3


def test_phase_only_grows_with_shift():
    losses = []
    for dt_shift in [0.0, 0.001, 0.003, 0.007]:
        s, o, _ = _shifted_pair(dt_shift=dt_shift, nt=1024)
        losses.append(float(FrequencyPhaseLoss(amplitude_weight=True, reduction="sum")(s, o)))
    assert all(b >= a - 1e-9 for a, b in zip(losses, losses[1:])), losses


# -------------------------------------------------------------------------
# Damped L2 (time domain) and its deprecated alias LaplaceL2Loss
# -------------------------------------------------------------------------
def test_damped_l2_zero_for_identical():
    s = torch.randn(1, 256, 2, 1, dtype=torch.float64)
    loss = DampedL2Loss(s=2.0, dt=1e-3, reduction="sum")(s, s)
    assert float(loss) < 1e-12


def test_damped_l2_matches_manual_damped_l2():
    s, o, dt = _shifted_pair(dt_shift=0.003, nt=512)
    damp_s = 5.0
    t = torch.arange(s.shape[-3], dtype=s.dtype) * dt
    damp = torch.exp(-damp_s * t).view(1, -1, 1, 1)
    manual = 0.5 * ((damp * (s - o)) ** 2).sum()
    auto = DampedL2Loss(s=damp_s, dt=dt, reduction="sum")(s, o)
    assert torch.allclose(manual, auto, rtol=1e-5, atol=1e-7)


def test_damped_l2_invalid_params():
    with pytest.raises(ValueError):
        DampedL2Loss(s=0.0, dt=1e-3)
    with pytest.raises(ValueError):
        DampedL2Loss(s=1.0, dt=-1.0)
    with pytest.raises(TypeError):
        DampedL2Loss(s=1.0)          # dt is required


def test_laplace_l2_alias_warns_and_equals_damped_l2():
    s, o, dt = _shifted_pair(dt_shift=0.003, nt=512)
    with pytest.warns(DeprecationWarning, match="DampedL2Loss.*LaplaceLogLoss"):
        old = LaplaceL2Loss(s=5.0, dt=dt, reduction="sum")
    assert isinstance(old, DampedL2Loss)
    assert float(old(s, o)) == float(DampedL2Loss(s=5.0, dt=dt, reduction="sum")(s, o))
    with pytest.warns(DeprecationWarning):
        with pytest.raises(ValueError):
            LaplaceL2Loss(s=0.0)
    from sweepx.loss import laplace_l2_loss
    with pytest.warns(DeprecationWarning, match="damped_l2_loss|DampedL2Loss"):
        v = laplace_l2_loss(s, o, s=5.0, dt=dt, reduction="sum")
    assert float(v) == float(old(s, o))


# -------------------------------------------------------------------------
# Logarithmic Laplace-domain misfit (Shin & Cha 2008)
# -------------------------------------------------------------------------
def _late_pair(shift=0.0, amp=1.0, nt=1000, dt=0.004, t0=1.0, fc=7.0):
    """Ricker far from both ends of the record, so truncation is negligible."""
    t = np.arange(nt) * dt
    f = lambda x: torch.tensor(x, dtype=torch.float64).view(1, nt, 1, 1)
    return f(amp * _ricker(t, t0 + shift, fc)), f(_ricker(t, t0, fc)), dt


def test_laplace_log_zero_for_identical():
    s, o, dt = _late_pair()
    assert float(LaplaceLogLoss(dt=dt, reduction="sum")(s, o.clone())) == 0.0


def test_laplace_log_shift_and_scale_give_ln_a_minus_s_tau():
    """A delay tau and a gain a give u~ = a exp(-s tau) d~, so
    ln(u~/d~) = ln a - s tau for every damping constant."""
    tau, amp = 0.1, 1.3
    s, o, dt = _late_pair(shift=tau, amp=amp)
    damping = (2.0, 5.0, 10.0)
    got = LaplaceLogLoss(damping, dt=dt, reduction="none")(s, o).flatten()
    want = [(math.log(amp) - k * tau) ** 2 for k in damping]
    # Not exact: Ricker tails are cut at the ends of the record (1e-9 level).
    assert np.allclose(got.numpy(), want, rtol=1e-6)


def test_laplace_log_invariant_to_common_scaling():
    s, o, dt = _late_pair(shift=0.05, amp=0.7)
    loss = LaplaceLogLoss(dt=dt, reduction="sum")
    assert float(loss(1e3 * s, 1e3 * o)) == pytest.approx(float(loss(s, o)), rel=1e-12)
    # flipping the polarity of both data sets changes nothing either
    assert float(loss(-s, -o)) == pytest.approx(float(loss(s, o)), rel=1e-12)


def test_laplace_log_opposite_sign_raises_or_is_excluded():
    s, o, dt = _late_pair(shift=0.05)
    with pytest.raises(ValueError, match="opposite sign"):
        LaplaceLogLoss(dt=dt)(-s, o)
    val = LaplaceLogLoss(dt=dt, opposite_sign="exclude", reduction="sum")(-s, o)
    assert float(val) == 0.0
    # only the trace with the flipped polarity is left out
    s2 = torch.cat([s, -s], dim=2)
    o2 = torch.cat([o, o], dim=2)
    both = LaplaceLogLoss(dt=dt, opposite_sign="exclude", reduction="none")(s2, o2)
    one = LaplaceLogLoss(dt=dt, reduction="none")(s, o)
    assert torch.allclose(both[:, :, :1], one, rtol=1e-12, atol=0)
    assert float(both[:, :, 1:].abs().max()) == 0.0


def test_laplace_log_tolerance_excludes_small_wavefields():
    s, o, dt = _late_pair(shift=0.05)
    full = LaplaceLogLoss((2.0, 20.0), dt=dt, reduction="none")(s, o)
    assert float(full.min()) > 0
    # |d~(s=20)| ~ 1e-10 here, |d~(s=2)| ~ 1e-4: a tolerance in between
    # removes the strongly damped constant only.
    part = LaplaceLogLoss((2.0, 20.0), dt=dt, tolerance=1e-7, reduction="none")(s, o)
    assert float(part[0, 0]) == float(full[0, 0]) and float(part[0, 1]) == 0.0
    sg = s.clone().requires_grad_(True)
    LaplaceLogLoss((2.0, 20.0), dt=dt, tolerance=1e-7, reduction="sum")(sg, o).backward()
    assert torch.isfinite(sg.grad).all()


def test_laplace_log_float32_strong_damping_finite_gradient():
    """exp(-s t) reaches 1e-26 here; the squares would underflow in float32."""
    s, o, dt = _late_pair(shift=0.05, amp=1.2, nt=1200, t0=3.0)
    sg = s.float().requires_grad_(True)
    val = LaplaceLogLoss((20.0, 20.0 + 6.0j), dt=dt, reduction="sum")(sg, o.float())
    val.backward()
    assert torch.isfinite(val) and float(val) > 0
    assert torch.isfinite(sg.grad).all() and float(sg.grad.abs().max()) > 0


def test_laplace_log_invalid_params():
    with pytest.raises(TypeError):
        LaplaceLogLoss((2.0, 3.0))                 # dt is required
    for bad in ((0.0,), (-1.0,), (), (-1.0 + 2.0j,)):
        with pytest.raises(ValueError):
            LaplaceLogLoss(bad, dt=1e-3)
    with pytest.raises(ValueError):
        LaplaceLogLoss(dt=0.0)
    with pytest.raises(ValueError):
        LaplaceLogLoss(dt=1e-3, opposite_sign="clamp")
    with pytest.raises(ValueError):
        LaplaceLogLoss(dt=1e-3, quadrature="simpson")
    with pytest.raises(ValueError):
        LaplaceLogLoss(dt=1e-3, tolerance=-1.0)


# -------------------------------------------------------------------------
# Autograd
# -------------------------------------------------------------------------
def test_all_have_gradients():
    s = torch.randn(1, 64, 2, 1, requires_grad=True)
    o = torch.randn(1, 64, 2, 1)
    for cls in (FrequencyDomainL2Loss, FrequencyAmplitudeLoss, FrequencyPhaseLoss,
                LogarithmicShinMinLoss):
        s.grad = None
        cls(reduction="sum")(s, o).backward()
        assert s.grad is not None and torch.isfinite(s.grad).all(), cls.__name__
    s.grad = None
    DampedL2Loss(s=1.0, dt=1e-3, reduction="sum")(s, o).backward()
    assert s.grad is not None and torch.isfinite(s.grad).all()
    s.grad = None
    # random traces: about half of the (trace, s) pairs have opposite signs
    LaplaceLogLoss(dt=1e-3, opposite_sign="exclude", reduction="sum")(s, o).backward()
    assert s.grad is not None and torch.isfinite(s.grad).all()
