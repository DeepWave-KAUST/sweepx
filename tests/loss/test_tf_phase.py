"""Tests for the time-frequency envelope and phase misfit (Fichtner et al. 2008).

The comparison with the equations of the paper is in
``test_paper_eqs_phase.py``."""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from sweepx.loss import TimeFrequencyPhaseLoss, time_frequency_phase_loss


def _ricker(t, t0, fc=15.0):
    x = (math.pi * fc * (t - t0)) ** 2
    return (1.0 - 2.0 * x) * np.exp(-x)


def _shifted_pair(nt=512, dt=1e-3, t0=0.25, dt_shift=0.0, fc=15.0):
    t = np.arange(nt) * dt
    return (
        torch.tensor(_ricker(t, t0 + dt_shift, fc), dtype=torch.float64).view(1, nt, 1, 1),
        torch.tensor(_ricker(t, t0, fc), dtype=torch.float64).view(1, nt, 1, 1),
    )


def test_zero_for_identical_signals():
    s, o = _shifted_pair()
    for alpha in (0.0, 0.5, 1.0):
        loss = float(
            TimeFrequencyPhaseLoss(alpha=alpha, n_fft=64, reduction="sum")(o, o)
        )
        assert loss < 1e-10, alpha


def test_alpha_endpoints_decompose_loss():
    s, o = _shifted_pair(dt_shift=0.003)
    env = float(TimeFrequencyPhaseLoss(alpha=0.0, n_fft=128, reduction="sum")(s, o))
    phi = float(TimeFrequencyPhaseLoss(alpha=1.0, n_fft=128, reduction="sum")(s, o))
    mix = float(TimeFrequencyPhaseLoss(alpha=0.5, n_fft=128, reduction="sum")(s, o))
    # alpha=0.5: (1-0.5)*env + 0.5*phi
    expected = 0.5 * env + 0.5 * phi
    assert abs(mix - expected) < 1e-6 * max(abs(mix), abs(expected))


def test_envelope_part_zero_for_pure_polarity_flip():
    """|STFT(d)| = |STFT(-d)| ⇒ TF-envelope misfit is invariant to a global
    sign flip of either signal.  TF-phase, of course, is not."""
    s, _ = _shifted_pair()
    env = float(TimeFrequencyPhaseLoss(alpha=0.0, n_fft=64, reduction="sum")(s, -s))
    phi = float(TimeFrequencyPhaseLoss(alpha=1.0, n_fft=64, reduction="sum")(s, -s))
    assert env < 1e-10
    assert phi > 0.05


def test_grows_with_shift():
    losses = []
    for shift in (0.0, 0.001, 0.003, 0.007, 0.015):
        s, o = _shifted_pair(dt_shift=shift, nt=1024)
        losses.append(float(
            TimeFrequencyPhaseLoss(alpha=0.5, n_fft=128, reduction="sum")(s, o)
        ))
    assert all(b > a - 1e-9 for a, b in zip(losses, losses[1:])), losses


def test_phase_residual_bounded():
    """Per point: 1/2 (W dphi)^2 <= pi^2 / 2 with |dphi| <= pi, W <= 1 (default);
    1/2 w^2 |e^{i phi_s} - e^{i phi_o}|^2 <= 2 (cosine form)."""
    s = torch.randn(1, 1024, 2, 1, dtype=torch.float64)
    o = torch.randn(1, 1024, 2, 1, dtype=torch.float64)
    pw = TimeFrequencyPhaseLoss(alpha=1.0, n_fft=64, reduction="none")(s, o)
    assert pw.shape == (2, 33, 1024 // 16 + 1)
    assert float(pw.max()) <= math.pi ** 2 / 2 + 1e-9
    assert float(pw.max()) > 2.0
    pw = TimeFrequencyPhaseLoss(alpha=1.0, n_fft=64, reduction="none",
                                phase_measure="cosine")(s, o)
    assert float(pw.max()) <= 2.0 + 1e-6


def test_cosine_amplitude_option_is_the_unit_phasor_formula():
    """phase_measure="cosine", weight="amplitude", transform_scale="none":
    (1 - alpha) 1/2 (A_s - A_o)^2 + alpha 1/2 w^2 |G_s/A_s - G_o/A_o|^2 with
    A = sqrt(|G|^2 + eps), w = A_o / max A_o, on the plain windowed sum."""
    s, o = _shifted_pair(dt_shift=0.004)
    n_fft, hop, eps, alpha = 64, 16, 1e-12, 0.3
    win = torch.exp(-0.5 * (torch.arange(n_fft, dtype=torch.float64) - n_fft // 2) ** 2
                    / (n_fft / 6.0) ** 2)
    G = [torch.stft(x.reshape(1, -1), n_fft, hop, n_fft, win, center=True,
                    pad_mode="reflect", return_complex=True) for x in (s, o)]
    As, Ao = (torch.sqrt(g.abs() ** 2 + eps) for g in G)
    w = Ao / Ao.max()
    expected = ((1 - alpha) * 0.5 * (As - Ao) ** 2
                + alpha * 0.5 * w ** 2 * (G[0] / As - G[1] / Ao).abs() ** 2).sum()
    got = TimeFrequencyPhaseLoss(
        alpha=alpha, n_fft=n_fft, reduction="sum", phase_measure="cosine",
        weight="amplitude", transform_scale="none")(s, o)
    assert float(got) == pytest.approx(float(expected), rel=1e-12)


def test_half_period_shift_reaches_pi_in_the_default_and_2_in_the_cosine_form():
    """A polarity reversal has dphi = pi at every point: the two forms differ
    by pi^2 / 4 there."""
    s, _ = _shifted_pair()
    kw = dict(alpha=1.0, n_fft=64, reduction="sum", weight="amplitude")
    diff = float(TimeFrequencyPhaseLoss(**kw)(s, -s))
    cos = float(TimeFrequencyPhaseLoss(phase_measure="cosine", eps=0.0, **kw)(s, -s))
    assert diff / cos == pytest.approx(math.pi ** 2 / 4, rel=1e-9)


def test_silent_parts_do_not_contribute():
    """The phase of round-off level noise in the silent part of a trace is
    arbitrary; the weights of both kinds keep it out of loss and gradient."""
    torch.manual_seed(0)
    s, o = _shifted_pair(dt_shift=0.004)
    n1, n2 = (1e-9 * torch.randn_like(o) for _ in range(2))
    for weight in ("log", "amplitude"):
        f = TimeFrequencyPhaseLoss(alpha=1.0, n_fft=64, reduction="sum", weight=weight)
        sc = s.clone().requires_grad_(True)
        clean = f(sc, o)
        (gc,) = torch.autograd.grad(clean, sc)
        sn = (s + n2).requires_grad_(True)
        noisy = f(sn, o + n1)
        (gn,) = torch.autograd.grad(noisy, sn)
        assert float(noisy) == pytest.approx(float(clean), rel=1e-6)
        assert float((gn - gc).norm() / gc.norm()) < 1e-4


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_gradient_finite_where_the_transform_underflows(dtype):
    """Far from the wavelet the coefficients are subnormal or zero."""
    s, o = _shifted_pair(dt_shift=0.004, nt=2048)
    s = s.to(dtype).requires_grad_(True)
    loss = TimeFrequencyPhaseLoss(alpha=1.0, n_fft=64)(s, o.to(dtype))
    (g,) = torch.autograd.grad(loss, s)
    assert torch.isfinite(loss) and torch.isfinite(g).all() and g.abs().sum() > 0


def test_dead_and_masked_traces():
    s, o = _shifted_pair(dt_shift=0.004)
    s = torch.cat([s, torch.zeros_like(s), s], dim=2).requires_grad_(True)
    o = torch.cat([o, o, o], dim=2)
    for kw in ({}, {"phase_measure": "cosine"}, {"weight": "amplitude"}):
        f = TimeFrequencyPhaseLoss(n_fft=64, **kw)
        (g,) = torch.autograd.grad(f(s, o), s)
        assert torch.isfinite(g).all(), kw
        assert g[:, :, 0].abs().sum() > 0
    # a fully masked trace is left out of the mean
    mask = torch.ones(1, 512, 3, 1, dtype=torch.float64)
    mask[:, :, 1] = 0
    two = TimeFrequencyPhaseLoss(n_fft=64, mask=mask)(s, o)
    ref = TimeFrequencyPhaseLoss(n_fft=64)(s[:, :, [0, 2]], o[:, :, [0, 2]])
    assert float(two) == pytest.approx(float(ref), rel=1e-12)


def test_directional_derivative_of_the_phase_term():
    torch.manual_seed(1)
    s, o = _shifted_pair(dt_shift=0.004)
    s = (1.3 * s + 0.01 * torch.randn_like(s)).requires_grad_(True)
    o = o + 0.01 * torch.randn_like(o)
    v = torch.randn_like(s)
    v /= v.norm()
    for kw in ({}, {"weight": "amplitude"}, {"sigma": 0.02, "dt": 1e-3, "n_fft": 128}):
        f = TimeFrequencyPhaseLoss(alpha=1.0, reduction="sum", **{"n_fft": 64, **kw})
        (g,) = torch.autograd.grad(f(s, o), s)
        ad = float((g * v).sum())
        with torch.no_grad():
            errs = [abs(float(f(s + h * v, o) - f(s - h * v, o)) / (2 * h) - ad) / abs(ad)
                    for h in (1e-5, 1e-6, 1e-7)]
        assert min(errs) < 1e-6, (kw, ad, errs)


def test_gradient_flow():
    s, o = _shifted_pair(dt_shift=0.003)
    s = s.float().clone().requires_grad_(True)
    o = o.float()
    TimeFrequencyPhaseLoss(alpha=0.5, n_fft=64, reduction="sum")(s, o).backward()
    assert s.grad is not None and torch.isfinite(s.grad).all()
    assert s.grad.abs().sum() > 0


def test_invalid_params():
    with pytest.raises(ValueError):
        TimeFrequencyPhaseLoss(alpha=-0.1)
    with pytest.raises(ValueError):
        TimeFrequencyPhaseLoss(alpha=1.5)
    with pytest.raises(ValueError):
        TimeFrequencyPhaseLoss(n_fft=4)
    with pytest.raises(ValueError):
        TimeFrequencyPhaseLoss(phase_measure="unwrapped")
    with pytest.raises(ValueError):
        TimeFrequencyPhaseLoss(weight="none")
    with pytest.raises(ValueError):
        TimeFrequencyPhaseLoss(transform_scale="stft")
    with pytest.raises(ValueError, match="needs dt"):
        TimeFrequencyPhaseLoss(sigma=0.1)
    with pytest.raises(ValueError, match="not both"):
        TimeFrequencyPhaseLoss(sigma=0.1, dt=0.004, sigma_samples=25.0)
    with pytest.raises(ValueError, match="no effect"):
        TimeFrequencyPhaseLoss(dt=0.004, transform_scale="none")
    with pytest.raises(ValueError, match="two standard deviations"):
        TimeFrequencyPhaseLoss(sigma=0.2, dt=0.004, n_fft=128)
    with pytest.raises(ValueError):
        TimeFrequencyPhaseLoss(dt=0.0)


def test_sigma_in_seconds_equals_sigma_in_samples():
    s, o = _shifted_pair(dt_shift=0.004)
    # same window.  With weight="amplitude" the phase term does not depend on
    # the constants of eq. 1; with the weight of eq. 12 it does, through dt.
    a = TimeFrequencyPhaseLoss(alpha=1.0, n_fft=128, sigma=0.02, dt=1e-3,
                               weight="amplitude")(s, o)
    b = TimeFrequencyPhaseLoss(alpha=1.0, n_fft=128, sigma_samples=20.0,
                               weight="amplitude")(s, o)
    assert float(a) == pytest.approx(float(b), rel=1e-12)
    a = TimeFrequencyPhaseLoss(alpha=1.0, n_fft=128, sigma=0.02, dt=1e-3)(s, o)
    b = TimeFrequencyPhaseLoss(alpha=1.0, n_fft=128, sigma_samples=20.0)(s, o)
    assert abs(float(a) / float(b) - 1) > 0.01


def test_n_fft_larger_than_trace_raises():
    s = torch.randn(1, 32, 1, 1)
    o = torch.randn_like(s)
    with pytest.raises(ValueError):
        TimeFrequencyPhaseLoss(n_fft=128)(s, o)


def test_functional_alias():
    s, o = _shifted_pair()
    a = TimeFrequencyPhaseLoss(alpha=0.7, n_fft=64)(s, o)
    b = time_frequency_phase_loss(s, o, alpha=0.7, n_fft=64)
    assert torch.allclose(a, b, rtol=1e-6, atol=1e-9)
