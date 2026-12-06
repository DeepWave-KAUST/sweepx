"""Frequency- and Laplace-domain losses checked against the cited equations.

Each test evaluates the equation of the cited paper (or, where the loss is
not a paper formula, the formula of the docstring) by hand in numpy and
compares with the loss.  The spectra are computed here with an explicit
discrete Fourier sum D(w_k) = sum_t d(t) exp(-i w_k t), k = 0 .. nt/2.
"""
from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from sweepx.loss import (
    FrequencyAmplitudeLoss,
    FrequencyDomainL2Loss,
    LaplaceL2Loss,
    LogarithmicShinMinLoss,
)

DT, NT = 0.004, 128
NF = NT // 2 + 1
# FFT indices where every trace of the test gather has signal (2 - 23 Hz).
BAND = (1, 12)
# eps = 0 gives eq. 10 exactly: the power in BAND is > 0.1.
EPS0 = 0.0


def _ricker(t0, f=10.0, nt=NT, dt=DT):
    t = np.arange(nt) * dt
    a = (math.pi * f * (t - t0)) ** 2
    return (1 - 2 * a) * np.exp(-a)


def _pair():
    """Three receivers; syn and obs differ in time shift and amplitude."""
    obs = np.stack([_ricker(0.20) + 0.5 * _ricker(0.33, 7.0),
                    _ricker(0.24),
                    0.7 * _ricker(0.18, 12.0)], -1)
    syn = np.stack([0.8 * _ricker(0.22) + 0.5 * _ricker(0.36, 7.0),
                    1.3 * _ricker(0.21),
                    0.9 * _ricker(0.20, 12.0)], -1)
    return syn, obs


def _t(x):
    return torch.tensor(x)[None, :, :, None]


def _spectrum(x):
    """D(w_k) = sum_n x(n) exp(-2 pi i k n / nt), k = 0 .. nt/2; (nf, nr)."""
    nt = x.shape[0]
    k = np.arange(nt // 2 + 1)[:, None]
    n = np.arange(nt)[None, :]
    return np.exp(-2j * np.pi * k * n / nt) @ x


def _wrap(x):
    return np.arctan2(np.sin(x), np.cos(x))


# --------------------------------------------------------------------------
# FrequencyDomainL2Loss: Pratt, Shin & Hicks (1998), eqs. 7-8
# --------------------------------------------------------------------------

def _pratt_eq8(u, d):
    """E = 1/2 dd^t dd*, dd_i = u_i - d_i, for one frequency."""
    dd = u - d                                   # eq. 7
    e = 0.5 * dd @ np.conj(dd)                   # eq. 8
    assert abs(e.imag) < 1e-12 * max(abs(e.real), 1.0)
    return e.real


def test_frequency_l2_single_frequency_is_pratt_eq8():
    """Pratt et al. (1998) eq. 8 at one frequency (freq_band=(k, k))."""
    syn, obs = _pair()
    Us, Uo = _spectrum(syn), _spectrum(obs)
    for k in (0, 3, 5, 9, NF - 1):
        got = FrequencyDomainL2Loss(freq_band=(k, k), reduction="sum")(
            _t(syn), _t(obs))
        assert float(got) == pytest.approx(_pratt_eq8(Us[k], Uo[k]), rel=1e-10), k


def test_frequency_l2_is_pratt_eq8_summed_over_frequency():
    """Pratt et al. (1998) eq. 8 summed over the band; mean = sum / (nf nr)."""
    syn, obs = _pair()
    Us, Uo = _spectrum(syn), _spectrum(obs)
    full = sum(_pratt_eq8(Us[k], Uo[k]) for k in range(NF))
    got = FrequencyDomainL2Loss(reduction="sum")(_t(syn), _t(obs))
    assert float(got) == pytest.approx(full, rel=1e-10)
    band = sum(_pratt_eq8(Us[k], Uo[k]) for k in range(BAND[0], BAND[1] + 1))
    got = FrequencyDomainL2Loss(freq_band=BAND, reduction="sum")(_t(syn), _t(obs))
    assert float(got) == pytest.approx(band, rel=1e-10)
    # The mean divides by all (nf, nr) elements, also those outside the band.
    got = FrequencyDomainL2Loss(freq_band=BAND)(_t(syn), _t(obs))
    assert float(got) == pytest.approx(band / (NF * syn.shape[1]), rel=1e-10)


# --------------------------------------------------------------------------
# FrequencyAmplitudeLoss: not a paper formula, docstring formula only
# --------------------------------------------------------------------------

@pytest.mark.parametrize("eps", [0.0, 1e-12, 0.5])
def test_frequency_amplitude_matches_docstring_formula(eps):
    """1/2 sum (|Ds| - |Do|)^2 with |D| = sqrt(Re^2 + Im^2 + eps)."""
    syn, obs = _pair()
    Us, Uo = _spectrum(syn), _spectrum(obs)
    a_s = np.sqrt(Us.real ** 2 + Us.imag ** 2 + eps)
    a_o = np.sqrt(Uo.real ** 2 + Uo.imag ** 2 + eps)
    pw = 0.5 * (a_s - a_o) ** 2
    got = FrequencyAmplitudeLoss(eps=eps, reduction="sum")(_t(syn), _t(obs))
    # atol: at the empty high frequencies both amplitudes are rounding noise.
    assert float(got) == pytest.approx(pw.sum(), rel=1e-10, abs=1e-20)
    got = FrequencyAmplitudeLoss(freq_band=BAND, eps=eps, reduction="sum")(
        _t(syn), _t(obs))
    assert float(got) == pytest.approx(pw[BAND[0]:BAND[1] + 1].sum(), rel=1e-10)


# --------------------------------------------------------------------------
# LogarithmicShinMinLoss: Shin & Min (2006), eqs. 9-10
# --------------------------------------------------------------------------

def test_shin_min_single_frequency_is_shin_min_eq10():
    """Shin & Min (2006) eq. 10 at one frequency, g_s = 1, theta_s = 0."""
    syn, obs = _pair()
    Us, Uo = _spectrum(syn), _spectrum(obs)
    for k in (2, 5, 8, 12):
        amp = np.log(np.abs(Us[k]) / np.abs(Uo[k]))          # ln(A^m / A^f)
        phase = _wrap(np.angle(Us[k]) - np.angle(Uo[k]))     # theta^m - theta^f
        expected = np.sum(0.5 * (amp ** 2 + phase ** 2))     # eq. 10 per trace
        got = LogarithmicShinMinLoss(freq_band=(k, k), eps=EPS0, reduction="sum")(
            _t(syn), _t(obs))
        assert float(got) == pytest.approx(expected, rel=1e-10), k


def test_shin_min_is_half_squared_modulus_of_shin_min_eq9():
    """1/2 |ln(u/d)|^2 of Shin & Min (2006) eq. 9, principal logarithm."""
    syn, obs = _pair()
    Us, Uo = _spectrum(syn), _spectrum(obs)
    sl = slice(BAND[0], BAND[1] + 1)
    r = np.log(Us[sl] / Uo[sl])                              # eq. 9, n terms = 0
    expected = 0.5 * np.sum(np.abs(r) ** 2)
    got = LogarithmicShinMinLoss(freq_band=BAND, eps=EPS0, reduction="sum")(
        _t(syn), _t(obs))
    assert float(got) == pytest.approx(expected, rel=1e-10)
    # Default eps=1e-8 is added to the power |D|^2, which is > 1e-2 in this
    # band, so the default differs from eq. 10 only at the 1e-6 level.
    got = LogarithmicShinMinLoss(freq_band=BAND, reduction="sum")(_t(syn), _t(obs))
    assert float(got) == pytest.approx(expected, rel=1e-5)


def test_shin_min_amplitude_term_of_eq10_ignores_common_scaling():
    """Eq. 10 of Shin & Min (2006) for syn = c obs is 1/2 (ln c)^2 per sample."""
    _, obs = _pair()
    c = 1.7
    n = (BAND[1] - BAND[0] + 1) * obs.shape[1]
    loss = LogarithmicShinMinLoss(freq_band=BAND, eps=EPS0, reduction="sum")
    for scale in (1.0, 1e3):
        got = loss(_t(c * scale * obs), _t(scale * obs))
        assert float(got) == pytest.approx(0.5 * n * math.log(c) ** 2, rel=1e-10)


def test_shin_min_zero_outside_band_does_not_reach_the_value():
    """With eps = 0, a zero power outside freq_band does not enter eq. 10."""
    syn, obs = _pair()
    Us, Uo = _spectrum(syn), _spectrum(obs)
    sl = slice(BAND[0], BAND[1] + 1)
    expected = 0.5 * np.sum(np.abs(np.log(Us[sl] / Uo[sl])) ** 2)
    # Eq. 10 does not change when both data sets are scaled.  At 1e-150 the
    # power above about 60 Hz, 1e-16 of the peak, underflows to exactly zero
    # in double precision; in BAND it is about 1e-300 and still normal.
    c = 1e-150
    s, o = _t(c * syn).requires_grad_(True), _t(c * obs)
    Do = torch.fft.rfft(o, dim=-3)
    power = Do.real ** 2 + Do.imag ** 2
    assert bool((power[:, BAND[1] + 1:] == 0).any())
    assert bool((power[:, sl] > 0).all())
    got = LogarithmicShinMinLoss(freq_band=BAND, eps=0.0, reduction="sum")(s, o)
    assert float(got) == pytest.approx(expected, rel=1e-10)
    got.backward()
    assert bool(torch.isfinite(s.grad).all())
    mean = LogarithmicShinMinLoss(freq_band=BAND, eps=0.0)(s.detach(), o)
    assert float(mean) == pytest.approx(expected / (NF * obs.shape[1]), rel=1e-10)


# --------------------------------------------------------------------------
# LaplaceL2Loss: not Shin & Cha (2008); docstring formula only
# --------------------------------------------------------------------------

@pytest.mark.parametrize("s, dt", [(1.0, 1.0), (4.0, DT), (12.0, DT)])
def test_laplace_l2_matches_docstring_formula(s, dt):
    """1/2 sum_t (exp(-s t) (d_s - d_o))^2 with t = n dt."""
    syn, obs = _pair()
    t = np.arange(NT)[:, None] * dt
    expected = 0.5 * np.sum(np.exp(-2.0 * s * t) * (syn - obs) ** 2)
    got = LaplaceL2Loss(s=s, dt=dt, reduction="sum")(_t(syn), _t(obs))
    assert float(got) == pytest.approx(expected, rel=1e-10)
    got = LaplaceL2Loss(s=s, dt=dt)(_t(syn), _t(obs))
    assert float(got) == pytest.approx(expected / syn.size, rel=1e-10)


def test_laplace_l2_is_not_shin_cha_eq9():
    """The value is not E = sum [ln(u~/d~)]^2 of Shin & Cha (2008), eqs. 1, 8, 9."""
    syn, obs = _pair()
    s = 4.0
    t = np.arange(NT)[:, None] * DT
    u = np.sum(syn * np.exp(-s * t), axis=0) * DT            # eq. 1, per trace
    d = np.sum(obs * np.exp(-s * t), axis=0) * DT
    assert np.all(u * d > 0)
    paper = np.sum(np.log(u / d) ** 2)                       # eqs. 8-9
    got = float(LaplaceL2Loss(s=s, dt=DT, reduction="sum")(_t(syn), _t(obs)))
    # The paper's objective does not change when both data sets are scaled;
    # the damped L2 misfit scales with the square of the amplitude.
    got4 = float(LaplaceL2Loss(s=s, dt=DT, reduction="sum")(
        _t(2 * syn), _t(2 * obs)))
    assert got4 == pytest.approx(4 * got, rel=1e-10)
    assert abs(got - paper) > 0.1 * paper
