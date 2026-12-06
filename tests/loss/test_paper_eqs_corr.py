"""Correlation-type losses checked against the equations of the cited papers.

Each test evaluates the equation of the paper by hand (numpy) on a small
float64 gather and compares with the loss, using only the constant factors
and options listed under "Differences from the paper(s)" in the docstring of
the loss.
"""
from __future__ import annotations

import math

import numpy as np
import torch

from sweepx.loss import (
    CrossCorrelationTraveltimeLoss,
    GlobalCorrelationLoss,
    LocalSimilarityLoss,
    NIMLoss,
    TraceNormalizedL2Loss,
)

DT, NT = 0.004, 128


def _ricker(t0, f=10.0, nt=NT, dt=DT):
    t = np.arange(nt) * dt
    a = (math.pi * f * (t - t0)) ** 2
    return (1 - 2 * a) * np.exp(-a)


def _pair():
    """Three traces (nt, 3); syn and obs differ in shift and amplitude."""
    obs = np.stack([_ricker(0.20) + 0.5 * _ricker(0.33, 7.0),
                    _ricker(0.24),
                    0.7 * _ricker(0.18, 12.0) - 0.4 * _ricker(0.30)], -1)
    syn = np.stack([0.8 * _ricker(0.22) + 0.5 * _ricker(0.36, 7.0),
                    1.3 * _ricker(0.21),
                    0.9 * _ricker(0.20, 12.0) - 0.3 * _ricker(0.33)], -1)
    return syn, obs


def _t(x):
    """(nt, nr) array -> (1, nt, nr, 1) tensor."""
    return torch.tensor(x)[None, :, :, None]


def _traces(x):
    return [x[:, i] for i in range(x.shape[1])]


# ---------------------------------------------------------------------------
# GlobalCorrelationLoss
# ---------------------------------------------------------------------------

def test_global_correlation_sum_is_gao_eq37():
    """Gao et al. (2023), eq. 37: chi = 1 - int d s dt / sqrt(int d^2 dt int s^2 dt)."""
    syn, obs = _pair()
    chi = []
    for s, d in zip(_traces(syn), _traces(obs)):
        num = np.sum(d * s) * DT
        den = math.sqrt(np.sum(d * d) * DT * np.sum(s * s) * DT)
        chi.append(1.0 - num / den)
    # The paper sums over traces: reduction="sum".  dt cancels in the ratio.
    got = GlobalCorrelationLoss(reduction="sum")(_t(syn), _t(obs)).item()
    np.testing.assert_allclose(got, sum(chi), rtol=1e-10)
    # The default reduction divides the sum by the number of traces.
    got = GlobalCorrelationLoss()(_t(syn), _t(obs)).item()
    np.testing.assert_allclose(got, sum(chi) / len(chi), rtol=1e-10)


def test_global_correlation_offset_false_is_minus_routh_eq1():
    """Routh et al. (2011), eq. 1: phi_k = (d_sim (x) d_meas) / (|d_sim| |d_meas|), summed over k."""
    syn, obs = _pair()
    phi = 0.0
    for s, d in zip(_traces(syn), _traces(obs)):
        zero_lag = np.correlate(s, d, mode="valid")[0]
        phi += zero_lag / (np.linalg.norm(s) * np.linalg.norm(d))
    # Routh et al. maximise sum_k phi_k; the loss returns -phi_k per trace.
    got = GlobalCorrelationLoss(offset_one=False, reduction="sum")(
        _t(syn), _t(obs)).item()
    np.testing.assert_allclose(got, -phi, rtol=1e-10)


# ---------------------------------------------------------------------------
# TraceNormalizedL2Loss (Choi & Alkhalifah 2012 is not in the library)
# ---------------------------------------------------------------------------

def test_trace_normalized_l2_matches_docstring_formula():
    """J = 1/2 sum_trace sum_t (s/|s| - d/|d|)^2, as written in the docstring."""
    syn, obs = _pair()
    j = 0.0
    for s, d in zip(_traces(syn), _traces(obs)):
        r = s / np.linalg.norm(s) - d / np.linalg.norm(d)
        j += 0.5 * np.sum(r * r)
    got = TraceNormalizedL2Loss(reduction="sum")(_t(syn), _t(obs)).item()
    np.testing.assert_allclose(got, j, rtol=1e-10)


def test_trace_normalized_l2_sum_is_gao_eq37():
    """Gao et al. (2023), eq. 37, summed over traces, equals the summed loss."""
    syn, obs = _pair()
    chi = 0.0
    for s, d in zip(_traces(syn), _traces(obs)):
        chi += 1.0 - np.sum(d * s) / math.sqrt(np.sum(d * d) * np.sum(s * s))
    got = TraceNormalizedL2Loss(reduction="sum")(_t(syn), _t(obs)).item()
    np.testing.assert_allclose(got, chi, rtol=1e-10)
    # The default mean is over samples: 1/nt times the trace mean of eq. 37.
    got = TraceNormalizedL2Loss()(_t(syn), _t(obs)).item()
    np.testing.assert_allclose(got, chi / syn.shape[1] / NT, rtol=1e-10)


# ---------------------------------------------------------------------------
# LocalSimilarityLoss
# ---------------------------------------------------------------------------

def _fomel_eq8_gaussian_window(a, b, sigma):
    """Fomel (2007), eq. 8 with the dot products taken in a Gaussian window.

    Returns gamma(t) and the two windowed energies <a,a>(t), <b,b>(t).  The
    window is cut at four standard deviations and the series is continued
    past its ends with the end value.
    """
    nt = a.size
    r = max(1, int(4.0 * sigma))
    j = np.arange(-r, r + 1)
    g = np.exp(-0.5 * (j / sigma) ** 2)
    g /= g.sum()
    gamma, eaa, ebb = np.empty(nt), np.empty(nt), np.empty(nt)
    for t in range(nt):
        idx = np.clip(t + j, 0, nt - 1)
        ab = np.sum(g * a[idx] * b[idx])
        aa = np.sum(g * a[idx] * a[idx])
        bb = np.sum(g * b[idx] * b[idx])
        gamma[t] = ab / math.sqrt(aa * bb)
        eaa[t], ebb[t] = aa, bb
    return gamma, eaa, ebb


def test_local_similarity_is_fomel_eq8_in_gaussian_window():
    """Fomel (2007), eq. 8 in a sliding Gaussian window; misfit 1/2 w (1-gamma)^2."""
    syn, obs = _pair()
    sigma = 6.0
    total = 0.0
    for i, (s, d) in enumerate(zip(_traces(syn), _traces(obs))):
        gamma, ess, edd = _fomel_eq8_gaussian_window(s, d, sigma)
        assert np.all(np.abs(gamma) <= 1.0 + 1e-12)
        w = ess * edd / np.max(ess * edd)
        want = 0.5 * w * (1.0 - gamma) ** 2
        # eps=0 removes the floor under the square root.
        got = LocalSimilarityLoss(sigma_samples=sigma, eps=0.0, reduction="none")(
            _t(syn[:, i:i + 1]), _t(obs[:, i:i + 1])).reshape(-1).numpy()
        np.testing.assert_allclose(got, want, rtol=1e-9, atol=1e-300)
        total += want.sum()
    got = LocalSimilarityLoss(sigma_samples=sigma, eps=0.0, reduction="sum")(
        _t(syn), _t(obs)).item()
    np.testing.assert_allclose(got, total, rtol=1e-10)


def test_local_similarity_keeps_sign_of_fomel_eq8():
    """Fomel (2007), eq. 8 gives gamma = -1 for a polarity reversal: value 2 w."""
    _, obs = _pair()
    d = obs[:, :1]
    sigma = 6.0
    _, edd, _ = _fomel_eq8_gaussian_window(d[:, 0], d[:, 0], sigma)
    w = (1.7 * edd) ** 2 / np.max((1.7 * edd) ** 2)
    got = LocalSimilarityLoss(sigma_samples=sigma, eps=0.0, reduction="none")(
        _t(-1.7 * d), _t(d)).reshape(-1).numpy()
    np.testing.assert_allclose(got, 2.0 * w, rtol=1e-9, atol=1e-300)


# ---------------------------------------------------------------------------
# CrossCorrelationTraveltimeLoss
# ---------------------------------------------------------------------------

def _luo_schuster_xcorr(cal, obs):
    """Luo & Schuster (1991), crosscorrelation function before eq. 2.

    f(tau) = sum_t obs(t + tau) cal(t) / A_obs for tau = -(nt-1) .. nt-1,
    with A_obs the peak amplitude of the observed trace.
    """
    nt = cal.size
    lags = np.arange(-(nt - 1), nt)
    f = np.empty(lags.size)
    for k, tau in enumerate(lags):
        t = np.arange(max(0, -tau), min(nt, nt - tau))
        f[k] = np.sum(obs[t + tau] * cal[t])
    return lags, f / np.max(np.abs(obs))


def test_traveltime_single_event_is_luo_schuster_eq2_eq4():
    """Luo & Schuster (1991), eqs 2 and 4: S = 1/2 sum (dtau)^2, dtau = argmax f."""
    shifts = (5, -3, 9)           # observed minus synthetic arrival, in samples
    t0 = (0.24, 0.26, 0.22)
    syn = np.stack([a * _ricker(t) for a, t in zip((1.0, 1.3, 0.6), t0)], -1)
    obs = np.stack([0.9 * _ricker(t + k * DT) for t, k in zip(t0, shifts)], -1)
    s_misfit, picked = 0.0, []
    for c, d in zip(_traces(syn), _traces(obs)):
        lags, f = _luo_schuster_xcorr(c, d)
        dtau = lags[np.argmax(f)] * DT                       # eq. 2
        picked.append(lags[np.argmax(f)])
        s_misfit += 0.5 * dtau ** 2                          # eq. 4
    assert tuple(picked) == shifts
    # The centroid equals the argmax for one event shifted in time; the
    # wavelet tails that leave the record are below round-off here.
    # dt=DT gives seconds; the paper sums over traces: reduction="sum".
    for power in (2.0, 4.0):
        got = CrossCorrelationTraveltimeLoss(dt=DT, power=power, reduction="sum")(
            _t(syn), _t(obs)).item()
        np.testing.assert_allclose(got, s_misfit, rtol=1e-10)
    # van Leeuwen & Mulder (2010), eq. 9: phi_max = (dt)^2, no factor 1/2.
    phi_max = sum((k * DT) ** 2 for k in shifts)
    np.testing.assert_allclose(2.0 * got, phi_max, rtol=1e-10)


def test_traveltime_centroid_uses_luo_schuster_crosscorrelation():
    """Centroid of the positive part of f(tau) of Luo & Schuster (1991, before eq. 2)."""
    syn, obs = _pair()
    for power, sigma in ((2.0, None), (1.0, None), (3.0, 12.0)):
        want = 0.0
        for c, d in zip(_traces(syn), _traces(obs)):
            lags, f = _luo_schuster_xcorr(c, d)
            wgt = np.maximum(f, 0.0) ** power
            if sigma is not None:
                wgt = wgt * np.exp(-lags ** 2 / (2.0 * sigma ** 2))
            # A ratio: the division by A_obs in f drops out.
            tau = np.sum(lags * wgt) / np.sum(wgt)
            want += 0.5 * (tau * DT) ** 2
        got = CrossCorrelationTraveltimeLoss(
            dt=DT, power=power, sigma=sigma, reduction="sum")(
            _t(syn), _t(obs)).item()
        np.testing.assert_allclose(got, want, rtol=1e-10)


# ---------------------------------------------------------------------------
# NIMLoss
# ---------------------------------------------------------------------------

def _donno_q(p, positive=np.square):
    """Donno et al. (2013), eq. 1.2: running integral of P^2 over its total."""
    e = positive(p)
    return np.cumsum(e) / np.sum(e)


def _trapz(y, dx):
    return dx * (np.sum(y) - 0.5 * (y[0] + y[-1]))


def test_nim_is_donno_eq1_1_eq1_2():
    """Donno et al. (2013), eqs 1.1-1.2: J = 1/2 sum_x int (Q(P) - Q(P_obs))^2 dt."""
    syn, obs = _pair()
    j = 0.0
    for p, pobs in zip(_traces(syn), _traces(obs)):
        q, qobs = _donno_q(p), _donno_q(pobs)
        assert abs(q[-1] - 1.0) < 1e-14 and abs(qobs[-1] - 1.0) < 1e-14
        j += 0.5 * _trapz((q - qobs) ** 2, DT)       # trapezoidal rule, times dt
    got = NIMLoss(dt=DT, reduction="sum")(_t(syn), _t(obs)).item()
    np.testing.assert_allclose(got, j, rtol=1e-10)
    # Defaults: dt=1 and the mean over traces.
    got = NIMLoss()(_t(syn), _t(obs)).item()
    np.testing.assert_allclose(got, j / DT / syn.shape[1], rtol=1e-10)


def test_nim_abs_is_donno_eq1_1_with_absolute_value():
    """Donno et al. (2013), eq. 1.1 with |P| in place of P^2 in eq. 1.2 (text after eq. 1.3)."""
    syn, obs = _pair()
    j = 0.0
    for p, pobs in zip(_traces(syn), _traces(obs)):
        q, qobs = _donno_q(p, np.abs), _donno_q(pobs, np.abs)
        j += 0.5 * _trapz((q - qobs) ** 2, DT)
    got = NIMLoss(positive="abs", dt=DT, reduction="sum")(_t(syn), _t(obs)).item()
    np.testing.assert_allclose(got, j, rtol=1e-10)
