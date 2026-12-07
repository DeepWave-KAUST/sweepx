"""Envelope and phase losses checked against the equations of the cited papers.

Each test evaluates the equation of the paper by hand (numpy / scipy) on a
small float64 gather and compares with the loss, using only the constant
factors and options listed under "Differences from the paper" in the
docstring of the loss.

The gather carries a weak tone under the Ricker wavelets so that no sample
has a vanishing envelope: the instantaneous phase and the logarithm of the
envelope are then well defined everywhere and the papers' formulas can be
evaluated with ``eps=0`` and without a window.
"""
from __future__ import annotations

import math

import numpy as np
import pytest
import scipy.signal
import torch

from sweepx.loss import (
    EnvelopeLoss,
    EnvelopePhaseLoss,
    ExponentiatedPhaseLoss,
    TimeFrequencyPhaseLoss,
)

DT, NT = 0.004, 128
RTOL = 1e-10


def _ricker(t0, f=10.0, nt=NT, dt=DT):
    t = np.arange(nt) * dt
    a = (math.pi * f * (t - t0)) ** 2
    return (1 - 2 * a) * np.exp(-a)


def _tone(cycles, phase, nt=NT):
    # Whole number of cycles in the trace, so the periodic Hilbert transform
    # of the tone is exact.
    return np.cos(2 * math.pi * cycles * np.arange(nt) / nt + phase)


def _pair(shift=0.0):
    """Three traces (nt, 3); syn differs from obs in time shift and amplitude."""
    obs = np.stack([
        _ricker(0.20) + 0.5 * _ricker(0.33, 7.0) + 0.30 * _tone(4, 0.3),
        _ricker(0.24) + 0.25 * _tone(5, 1.1),
        0.7 * _ricker(0.28, 8.0) + 0.35 * _tone(3, 2.0),
    ], -1)
    syn = np.stack([
        0.8 * _ricker(0.212 + shift) + 0.5 * _ricker(0.342 + shift, 7.0)
        + 0.33 * _tone(4, 0.5),
        1.3 * _ricker(0.232 + shift) + 0.22 * _tone(5, 0.9),
        0.9 * _ricker(0.270 + shift, 8.0) + 0.30 * _tone(3, 2.2),
    ], -1)
    return syn, obs


def _t(x):
    return torch.tensor(x)[None, :, :, None]


def _wrap(x):
    return np.arctan2(np.sin(x), np.cos(x))


def _analytic(x):
    # f_a = f + i H[f]  (Wu 2014, eq. 13; Bozdag 2011, eq. 15; Yuan 2020, eq. 7)
    return scipy.signal.hilbert(x, axis=0)


def _env(x):
    # E = sqrt(f^2 + H[f]^2)  (Wu 2014, eq. 14; Bozdag 2011, eq. 19)
    a = _analytic(x)
    return np.sqrt(a.real ** 2 + a.imag ** 2)


def _phase(x):
    # phi = arctan(Im f_a / Re f_a)  (Bozdag 2011, eq. 18)
    a = _analytic(x)
    return np.arctan2(a.imag, a.real)


def test_gather_has_no_vanishing_envelope():
    """The hand formulas below need a non-zero envelope and no phase jump."""
    syn, obs = _pair()
    assert min(_env(syn).min(), _env(obs).min()) > 5e-3
    # no sample sits on the +-pi branch cut of the wrapped phase difference
    assert np.abs(_wrap(_phase(syn) - _phase(obs))).max() < math.pi - 1e-2


# ---------------------------------------------------------------------------
# EnvelopeLoss
# ---------------------------------------------------------------------------
def test_envelope_p2_is_wu_eq6_with_power1():
    """Wu et al. (2014), eq. 6 with envelope power 1."""
    syn, obs = _pair()
    # sigma = 1/2 sum_sr int |E_syn^p - E_obs^p|^2 dt, p = 1
    sigma = 0.5 * np.sum((_env(syn) ** 1 - _env(obs) ** 1) ** 2) * DT
    got = EnvelopeLoss(p=2, eps=0.0, reduction="sum")(_t(syn), _t(obs))
    # the loss is the plain sum, without dt
    assert DT * float(got) == pytest.approx(sigma, rel=RTOL)
    # reduction="mean" divides the sum by the number of samples
    mean = EnvelopeLoss(p=2, eps=0.0)(_t(syn), _t(obs))
    assert float(mean) * syn.size == pytest.approx(float(got), rel=RTOL)


def test_envelope_squared_is_wu_eq6_with_power2():
    """Wu et al. (2014), eq. 6 with envelope power 2."""
    syn, obs = _pair()
    a_s, a_o = _analytic(syn), _analytic(obs)
    # second line of eq. 6 with p = 2: (y^2 + yH^2) - (u^2 + uH^2)
    resid = (a_s.real ** 2 + a_s.imag ** 2) - (a_o.real ** 2 + a_o.imag ** 2)
    sigma = 0.5 * np.sum(resid ** 2) * DT
    got = EnvelopeLoss(squared=True, eps=0.0, reduction="sum")(_t(syn), _t(obs))
    assert DT * float(got) == pytest.approx(sigma, rel=RTOL)


def test_envelope_log_is_bozdag_eq28():
    """Bozdag et al. (2011), eq. 28."""
    syn, obs = _pair()
    # chi = 1/2 sum_r int [ln(E_obs / E_syn)]^2 dt
    chi = 0.5 * np.sum(np.log(_env(obs) / _env(syn)) ** 2) * DT
    got = EnvelopeLoss(log=True, eps=0.0, reduction="sum")(_t(syn), _t(obs))
    assert DT * float(got) == pytest.approx(chi, rel=RTOL)


def test_envelope_p1_matches_docstring_formula():
    """sum |E_syn - E_obs| (not from the cited papers)."""
    syn, obs = _pair()
    expected = np.sum(np.abs(_env(syn) - _env(obs)))
    got = EnvelopeLoss(p=1, eps=0.0, reduction="sum")(_t(syn), _t(obs))
    assert float(got) == pytest.approx(expected, rel=RTOL)


def test_envelope_eps_matches_docstring_formula():
    """Envelope sqrt(d^2 + H[d]^2 + eps) with an absolute eps."""
    syn, obs = _pair()
    eps = 1e-3
    a_s, a_o = _analytic(syn), _analytic(obs)
    Es = np.sqrt(a_s.real ** 2 + a_s.imag ** 2 + eps)
    Eo = np.sqrt(a_o.real ** 2 + a_o.imag ** 2 + eps)
    got = EnvelopeLoss(eps=eps, reduction="sum")(_t(syn), _t(obs))
    assert float(got) == pytest.approx(0.5 * np.sum((Es - Eo) ** 2), rel=RTOL)
    got = EnvelopeLoss(log=True, eps=eps, reduction="sum")(_t(syn), _t(obs))
    assert float(got) == pytest.approx(
        0.5 * np.sum(np.log(Eo / Es) ** 2), rel=RTOL)
    # the default eps = 1e-12 is far below the amplitude of this gather
    default = EnvelopeLoss(reduction="sum")(_t(syn), _t(obs))
    exact = EnvelopeLoss(eps=0.0, reduction="sum")(_t(syn), _t(obs))
    assert float(default) == pytest.approx(float(exact), rel=1e-9)


# ---------------------------------------------------------------------------
# EnvelopePhaseLoss
# ---------------------------------------------------------------------------
def test_envelope_phase_alpha0_is_wu_eq6_with_power1():
    """Wu et al. (2014), eq. 6 with envelope power 1 (alpha = 0)."""
    syn, obs = _pair()
    sigma = 0.5 * np.sum((_env(syn) - _env(obs)) ** 2) * DT
    got = EnvelopePhaseLoss(alpha=0.0, eps=0.0, reduction="sum")(_t(syn), _t(obs))
    assert DT * float(got) == pytest.approx(sigma, rel=RTOL)


def test_envelope_phase_alpha0_log_is_bozdag_eq28():
    """Bozdag et al. (2011), eq. 28 (alpha = 0, envelope_log=True)."""
    syn, obs = _pair()
    chi = 0.5 * np.sum(np.log(_env(obs) / _env(syn)) ** 2) * DT
    got = EnvelopePhaseLoss(alpha=0.0, envelope_log=True, eps=0.0,
                            reduction="sum")(_t(syn), _t(obs))
    assert DT * float(got) == pytest.approx(chi, rel=RTOL)


def test_envelope_phase_alpha1_unweighted_is_bozdag_eq20():
    """Bozdag et al. (2011), eq. 20 (alpha = 1, no envelope weight)."""
    syn, obs = _pair()
    # chi = 1/2 sum_r int [phi_obs - phi_syn]^2 dt, difference between +-pi
    chi = 0.5 * np.sum(_wrap(_phase(obs) - _phase(syn)) ** 2) * DT
    got = EnvelopePhaseLoss(alpha=1.0, envelope_weight_phase=False, eps=0.0,
                            reduction="sum")(_t(syn), _t(obs))
    assert DT * float(got) == pytest.approx(chi, rel=RTOL)


@pytest.mark.parametrize("kind", ["p2", "p1", "log"])
def test_envelope_phase_matches_docstring_formula(kind):
    """J = (1 - alpha) J_E + alpha J_phi with the weight E_o / max_t E_o."""
    syn, obs = _pair()
    alpha = 0.3
    Es, Eo = _env(syn), _env(obs)
    if kind == "p2":
        J_E = 0.5 * np.sum((Es - Eo) ** 2)        # Wu 2014, eq. 6, power 1
    elif kind == "p1":
        J_E = np.sum(np.abs(Es - Eo))
    else:
        J_E = 0.5 * np.sum(np.log(Eo / Es) ** 2)  # Bozdag 2011, eq. 28
    # eq. 20 with the phase difference multiplied by E_o / max_t E_o per trace
    w = Eo / Eo.max(axis=0, keepdims=True)
    J_phi = 0.5 * np.sum((w * _wrap(_phase(syn) - _phase(obs))) ** 2)
    got = EnvelopePhaseLoss(
        alpha=alpha, envelope_p=1 if kind == "p1" else 2,
        envelope_log=(kind == "log"), eps=0.0, reduction="sum",
    )(_t(syn), _t(obs))
    assert float(got) == pytest.approx(
        (1 - alpha) * J_E + alpha * J_phi, rel=RTOL)


# ---------------------------------------------------------------------------
# ExponentiatedPhaseLoss
# ---------------------------------------------------------------------------
def test_exponentiated_phase_eps0_is_yuan_eq14():
    """Yuan et al. (2020), eq. 14 with eqs. 13 and 15."""
    syn, obs = _pair()
    s, Hs = syn, np.imag(_analytic(syn))
    d, Hd = obs, np.imag(_analytic(obs))
    Es, Ed = np.sqrt(s ** 2 + Hs ** 2), np.sqrt(d ** 2 + Hd ** 2)   # eq. 8
    dR = d / Ed - s / Es                                            # eq. 15
    dI = Hd / Ed - Hs / Es
    chi = 0.5 * np.sum(dR ** 2 + dI ** 2) * DT                      # eq. 14
    got = ExponentiatedPhaseLoss(eps=0.0, reduction="sum")(_t(syn), _t(obs))
    assert DT * float(got) == pytest.approx(chi, rel=RTOL)
    # first form of eq. 14: 1/2 |d~ - s~|^2 with d~ = exp(i phi_d) (eq. 13)
    chi13 = 0.5 * np.sum(
        np.abs(np.exp(1j * _phase(obs)) - np.exp(1j * _phase(syn))) ** 2) * DT
    assert DT * float(got) == pytest.approx(chi13, rel=RTOL)
    mean = ExponentiatedPhaseLoss(eps=0.0)(_t(syn), _t(obs))
    assert float(mean) * syn.size == pytest.approx(float(got), rel=RTOL)


def test_exponentiated_phase_integrand_is_one_minus_cos_dphi():
    """Integrand of Yuan et al. (2020), eq. 14 equals 1 - cos(phi_s - phi_d)."""
    syn, obs = _pair()
    expected = 1.0 - np.cos(_phase(syn) - _phase(obs))
    got = ExponentiatedPhaseLoss(eps=0.0, reduction="none")(_t(syn), _t(obs))
    np.testing.assert_allclose(
        got.numpy().reshape(expected.shape), expected, rtol=1e-9, atol=1e-13)
    assert float(got.max()) <= 2.0


def test_exponentiated_phase_eps_matches_docstring_formula():
    """Envelope sqrt(s^2 + H[s]^2 + eps) with an absolute eps."""
    syn, obs = _pair()
    eps = 1e-2
    a_s, a_o = _analytic(syn), _analytic(obs)
    Es = np.sqrt(a_s.real ** 2 + a_s.imag ** 2 + eps)
    Eo = np.sqrt(a_o.real ** 2 + a_o.imag ** 2 + eps)
    expected = 0.5 * np.sum(np.abs(a_s / Es - a_o / Eo) ** 2)
    got = ExponentiatedPhaseLoss(eps=eps, reduction="sum")(_t(syn), _t(obs))
    assert float(got) == pytest.approx(expected, rel=RTOL)


# ---------------------------------------------------------------------------
# TimeFrequencyPhaseLoss
# ---------------------------------------------------------------------------
N_FFT, HOP = 32, 8
SIGMA_SAMPLES = N_FFT / 6.0          # default of the loss


def _gabor(u, dt=DT, n_fft=N_FFT, hop=HOP, sigma_samples=SIGMA_SAMPLES):
    """Fichtner et al. (2008), eq. 1 with the Gaussian window, by quadrature.

    u~(t, w) = 1/sqrt(2 pi) int u(tau) h*(tau - t) exp(-i w tau) dtau,
    h(t) = (pi sigma^2)^(-1/4) exp(-t^2 / 2 sigma^2).

    The integral is a sum over the n_fft samples around each frame time
    t_m = m hop dt, the trace is continued by reflection at both ends, and
    w_k = 2 pi k / (n_fft dt), k = 0 .. n_fft/2.  Returns (n_freq, n_frames).
    """
    nt = u.shape[0]
    sigma = sigma_samples * dt
    half = n_fft // 2
    up = np.pad(u, half, mode="reflect")
    omega = 2 * math.pi * np.arange(half + 1) / (n_fft * dt)
    frames = np.arange(0, nt + 1, hop)
    out = np.empty((omega.size, frames.size), dtype=complex)
    for j, m in enumerate(frames):
        idx = m + np.arange(-half, half)           # sample index of tau
        tau = idx * dt
        h = (math.pi * sigma ** 2) ** -0.25 * np.exp(
            -0.5 * (tau - m * dt) ** 2 / sigma ** 2)
        out[:, j] = (up[idx + half][None, :] * h[None, :]
                     * np.exp(-1j * omega[:, None] * tau[None, :])).sum(-1)
    return out * dt / math.sqrt(2 * math.pi)


# u~ of eq. 1 = _C * (un-normalised discrete transform used by the loss)
_C = DT / math.sqrt(2 * math.pi) * (math.pi * (SIGMA_SAMPLES * DT) ** 2) ** -0.25
# area element dt dw of the time-frequency grid
_DTDW = (HOP * DT) * (2 * math.pi / (N_FFT * DT))


def _tf(syn, obs):
    Gs = np.stack([_gabor(syn[:, k]) for k in range(syn.shape[1])])
    Go = np.stack([_gabor(obs[:, k]) for k in range(obs.shape[1])])
    return Gs, Go


def _tf_loss(alpha, reduction="sum", **kw):
    return TimeFrequencyPhaseLoss(alpha=alpha, n_fft=N_FFT, hop_length=HOP,
                                  eps=0.0, reduction=reduction, **kw)


def _w_log(Go):
    # W_p = log(1 + |u~0|) / max_{w,t} log(1 + |u~0|)  (Fichtner 2008, eq. 12)
    lw = np.log1p(np.abs(Go))
    return lw / lw.max(axis=(1, 2), keepdims=True)


def _w_amp(Go):
    # |u~0| / max |u~0|: W_p = |u~| of Fichtner 2008, Section 2.2.2, over its
    # maximum; A_r / max A_r of Kristekova et al. (2009), eq. 14
    return np.abs(Go) / np.abs(Go).max(axis=(1, 2), keepdims=True)


def test_tf_envelope_term_is_fichtner_eq3a_n2():
    """Fichtner et al. (2008), eq. 3a with n = 2 and W_e = 1."""
    syn, obs = _pair()
    Gs, Go = _tf(syn, obs)
    # E_e^2 = int int (|u~| - |u~0|)^2 dt dw over the non-negative frequencies
    Ee2 = np.sum((np.abs(Gs) - np.abs(Go)) ** 2) * _DTDW
    got = _tf_loss(alpha=0.0, dt=DT)(_t(syn), _t(obs))
    # the loss is 1/2 sum over frames and frequencies, without dt dw
    assert float(got) * 2 * _DTDW == pytest.approx(Ee2, rel=RTOL)
    mean = _tf_loss(alpha=0.0, dt=DT, reduction="mean")(_t(syn), _t(obs))
    assert float(mean) * Gs.size == pytest.approx(float(got), rel=RTOL)
    # transform_scale="none" leaves out the constants of eq. 1
    plain = _tf_loss(alpha=0.0, transform_scale="none")(_t(syn), _t(obs))
    assert float(plain) * 2 * _C ** 2 * _DTDW == pytest.approx(Ee2, rel=RTOL)


def test_tf_phase_default_is_fichtner_eq3b_n2_with_eq12_weight():
    """Fichtner et al. (2008), eq. 3b with n = 2, dphi of eqs. 5-6, W_p of eq. 12."""
    syn, obs = _pair()
    Gs, Go = _tf(syn, obs)                                 # eq. 1
    dphi = np.angle(Gs * np.conj(Go))                      # eqs. 5-6
    Ep2 = np.sum(_w_log(Go) ** 2 * dphi ** 2) * _DTDW      # eq. 3b, n = 2
    got = _tf_loss(alpha=1.0, dt=DT)(_t(syn), _t(obs))
    # the loss is 1/2 sum over frames and frequencies, without dt dw
    assert float(got) * 2 * _DTDW == pytest.approx(Ep2, rel=RTOL)
    # dphi is the directly subtracted phase, wrapped to (-pi, pi]  (eq. 3b)
    direct = _wrap(np.angle(Gs) - np.angle(Go))
    assert np.sum(_w_log(Go) ** 2 * direct ** 2) * _DTDW == pytest.approx(Ep2, rel=RTOL)


def test_tf_phase_eq12_weight_depends_on_the_scale_of_the_transform():
    """Eq. 12 uses |u~0| of eq. 1 itself; the loss follows the data scale."""
    syn, obs = _pair()
    Gs, Go = _tf(syn, obs)
    dphi = np.angle(Gs * np.conj(Go))
    for amp in (1e-3, 1e3):
        expected = 0.5 * np.sum(_w_log(amp * Go) ** 2 * dphi ** 2)
        got = _tf_loss(alpha=1.0, dt=DT)(_t(amp * syn), _t(amp * obs))
        assert float(got) == pytest.approx(expected, rel=RTOL)
    # for |u~0| << 1 eq. 12 tends to |u~0| / max |u~0|
    small = _tf_loss(alpha=1.0, dt=DT)(_t(1e-6 * syn), _t(1e-6 * obs))
    amp_w = _tf_loss(alpha=1.0, dt=DT, weight="amplitude")(_t(syn), _t(obs))
    assert float(small) == pytest.approx(float(amp_w), rel=1e-5)


def test_tf_phase_amplitude_weight_is_fichtner_eq3b_with_wp_modulus():
    """Eq. 3b, n = 2, with W_p = |u~0| / max |u~0| (Section 2.2.2)."""
    syn, obs = _pair()
    Gs, Go = _tf(syn, obs)
    dphi = np.angle(Gs * np.conj(Go))
    expected = 0.5 * np.sum(_w_amp(Go) ** 2 * dphi ** 2)
    for kw in ({"dt": DT}, {}, {"transform_scale": "none"}):
        got = _tf_loss(alpha=1.0, weight="amplitude", **kw)(_t(syn), _t(obs))
        # this weight and dphi do not depend on the constants of eq. 1
        assert float(got) == pytest.approx(expected, rel=RTOL)


def test_tf_phase_sigma_in_seconds_is_the_window_of_fichtner_eq1():
    """h(t) = (pi sigma^2)^(-1/4) exp(-t^2 / 2 sigma^2) with sigma in seconds."""
    syn, obs = _pair()
    sigma = 0.02                                           # 5 samples
    Gs = np.stack([_gabor(syn[:, k], sigma_samples=sigma / DT) for k in range(3)])
    Go = np.stack([_gabor(obs[:, k], sigma_samples=sigma / DT) for k in range(3)])
    dphi = np.angle(Gs * np.conj(Go))
    expected = (0.7 * 0.5 * np.sum((np.abs(Gs) - np.abs(Go)) ** 2)
                + 0.3 * 0.5 * np.sum(_w_log(Go) ** 2 * dphi ** 2))
    got = _tf_loss(alpha=0.3, sigma=sigma, dt=DT)(_t(syn), _t(obs))
    assert float(got) == pytest.approx(expected, rel=RTOL)


def test_tf_phase_cosine_option_is_weighted_one_minus_cos_of_fichtner_eq6_phase():
    """phase_measure="cosine": sum w^2 (1 - cos dphi), dphi from eqs. 5-6."""
    syn, obs = _pair()
    Gs, Go = _tf(syn, obs)
    dphi = np.angle(Gs * np.conj(Go))                      # eqs. 5-6
    w = _w_amp(Go)
    expected = np.sum(w ** 2 * (1.0 - np.cos(dphi)))
    got = _tf_loss(alpha=1.0, phase_measure="cosine", weight="amplitude",
                   transform_scale="none")(_t(syn), _t(obs))
    assert float(got) == pytest.approx(expected, rel=RTOL)
    # same thing as 1/2 w^2 |exp(i phi_s) - exp(i phi_o)|^2 (Yuan 2020, eq. 14)
    unit = np.abs(Gs / np.abs(Gs) - Go / np.abs(Go)) ** 2
    assert float(got) == pytest.approx(0.5 * np.sum(w ** 2 * unit), rel=RTOL)
    # with the weight of eq. 12
    got = _tf_loss(alpha=1.0, phase_measure="cosine", dt=DT)(_t(syn), _t(obs))
    assert float(got) == pytest.approx(
        np.sum(_w_log(Go) ** 2 * (1.0 - np.cos(dphi))), rel=RTOL)


def test_tf_phase_cosine_option_tends_to_fichtner_eq3b_n2_for_small_dphi():
    """2 (1 - cos dphi) against the dphi^2 of eq. 3b, same weight."""
    obs = _pair()[1]
    # synthetic = observed trace advanced by a small fraction of a sample
    # (linear phase ramp in the frequency domain), so every dphi is small
    f = np.fft.rfftfreq(NT, DT)[:, None]
    syn = np.fft.irfft(np.fft.rfft(obs, axis=0) * np.exp(2j * math.pi * f * 0.1 * DT),
                       NT, axis=0)
    Gs, Go = _tf(syn, obs)
    dphi = np.angle(Gs * np.conj(Go))
    w = _w_amp(Go)
    Ep2 = np.sum(w ** 2 * dphi ** 2) * _DTDW               # eq. 3b, n = 2
    kw = dict(weight="amplitude", transform_scale="none")
    exact = float(_tf_loss(alpha=1.0, **kw)(_t(syn), _t(obs))) * 2 * _DTDW
    assert exact == pytest.approx(Ep2, rel=RTOL)
    got = float(_tf_loss(alpha=1.0, phase_measure="cosine", **kw)(
        _t(syn), _t(obs))) * 2 * _DTDW
    # x^2 - x^4/12 <= 2 (1 - cos x) <= x^2 for every x: the two misfits are
    # equal to second order only, so the tolerance is the fourth-order term.
    # (Bins without signal have an arbitrary dphi and a weight near zero.)
    fourth = np.sum(w ** 2 * dphi ** 4) / 12 * _DTDW
    assert fourth < 1e-3 * Ep2
    assert Ep2 - fourth <= got <= Ep2
    # the difference is the fourth-order term itself, to sixth order
    assert Ep2 - got == pytest.approx(fourth, rel=0.05)


def test_tf_phase_matches_docstring_formula():
    """J = (1 - alpha) J_env + alpha J_phase, default options."""
    syn, obs = _pair()
    alpha = 0.3
    Gs, Go = _tf(syn, obs)
    J_env = 0.5 * np.sum((np.abs(Gs) - np.abs(Go)) ** 2)
    J_phase = 0.5 * np.sum((_w_log(Go) * np.angle(Gs * np.conj(Go))) ** 2)
    got = _tf_loss(alpha=alpha, dt=DT)(_t(syn), _t(obs))
    assert float(got) == pytest.approx(
        (1 - alpha) * J_env + alpha * J_phase, rel=RTOL)
    # without dt the time unit is one sample: eq. 1 with dt = 1
    Gs1 = np.stack([_gabor(syn[:, k], dt=1.0) for k in range(3)])
    Go1 = np.stack([_gabor(obs[:, k], dt=1.0) for k in range(3)])
    J_env = 0.5 * np.sum((np.abs(Gs1) - np.abs(Go1)) ** 2)
    J_phase = 0.5 * np.sum((_w_log(Go1) * np.angle(Gs1 * np.conj(Go1))) ** 2)
    got = _tf_loss(alpha=alpha)(_t(syn), _t(obs))
    assert float(got) == pytest.approx(
        (1 - alpha) * J_env + alpha * J_phase, rel=RTOL)
