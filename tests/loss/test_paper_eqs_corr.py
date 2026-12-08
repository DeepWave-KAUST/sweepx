"""Correlation-type losses checked against the equations of the cited papers.

Each test evaluates the equation of the paper by hand (numpy) on a small
float64 gather and compares with the loss, using only the constant factors
and options listed under "Differences from the paper(s)" in the docstring of
the loss.
"""
from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from sweepx.loss import (
    CrossCorrelationTraveltimeLoss,
    GlobalCorrelationLoss,
    LocalSimilarityLoss,
    ShapingLocalSimilarityLoss,
    LocalTraveltimeLoss,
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
# TraceNormalizedL2Loss (1/2 of Choi & Alkhalifah 2012, eq. 6)
# ---------------------------------------------------------------------------

def test_trace_normalized_l2_is_half_choi_alkhalifah_eq6():
    """Choi & Alkhalifah (2012), eq. 6: E = sum ||u/|u| - d/|d|||^2; the loss is E / 2."""
    syn, obs = _pair()
    j = 0.0
    for s, d in zip(_traces(syn), _traces(obs)):
        r = s / np.linalg.norm(s) - d / np.linalg.norm(d)
        j += 0.5 * np.sum(r * r)
    got = TraceNormalizedL2Loss(reduction="sum")(_t(syn), _t(obs)).item()
    np.testing.assert_allclose(got, j, rtol=1e-10)


def test_global_correlation_without_offset_is_choi_alkhalifah_eq4():
    """Choi & Alkhalifah (2012), eq. 4: E = sum_traces -(u/|u|) . (d/|d|)."""
    syn, obs = _pair()
    e = 0.0
    for s, d in zip(_traces(syn), _traces(obs)):
        e += -np.dot(s / np.linalg.norm(s), d / np.linalg.norm(d))
    got = GlobalCorrelationLoss(offset_one=False, reduction="sum")(_t(syn), _t(obs)).item()
    np.testing.assert_allclose(got, e, rtol=1e-10)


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
# ShapingLocalSimilarityLoss (Fomel 2007, eqs. 12-13)
# ---------------------------------------------------------------------------

def _triangle_matrix(nt, r):
    """Triangle smoother H of radius r: weights (r-|k|)/r^2, even reflection."""
    h = np.zeros((nt, nt))
    for t in range(nt):
        for k in range(-(r - 1), r):
            j = t + k
            while j < 0 or j >= nt:
                j = -1 - j if j < 0 else 2 * nt - 1 - j
            h[t, j] += (r - abs(k)) / r ** 2
    return h


def _fomel_eq12(a, b, s_op):
    """Fomel (2007), eq. 12: c = [lam^2 I + S(A^T A - lam^2 I)]^{-1} S A^T b,
    with lam^2 the mean of a^2."""
    nt = a.size
    lam2 = np.mean(a * a)
    lhs = lam2 * np.eye(nt) + s_op @ (np.diag(a * a) - lam2 * np.eye(nt))
    return np.linalg.solve(lhs, s_op @ (a * b))


@pytest.mark.parametrize("radius", [3, 8, 14])
def test_shaping_local_similarity_is_fomel_eq12_eq13(radius):
    """Fomel (2007), eqs. 12-13 with S = H^2: similarity c1 c2, misfit 1/2 w (1 - c1 c2)^2."""
    syn, obs = _pair()
    h = _triangle_matrix(NT, radius)
    s_op = h @ h
    loss = ShapingLocalSimilarityLoss(radius=radius, tol=1e-13, reduction="none")
    sim = loss.similarity(_t(syn), _t(obs)).numpy()
    got = loss(_t(syn), _t(obs)).reshape(-1, NT).numpy()   # one row per trace
    for i, (s, d) in enumerate(zip(_traces(syn), _traces(obs))):
        c1 = _fomel_eq12(s, d, s_op)          # eq. 12, A = diag(syn)
        c2 = _fomel_eq12(d, s, s_op)          # eq. 13, B = diag(obs)
        np.testing.assert_allclose(sim[i], c1 * c2, rtol=0, atol=1e-10)
        energy = (s_op @ (s * s)) * (s_op @ (d * d))
        want = 0.5 * energy / energy.max() * (1.0 - c1 * c2) ** 2
        np.testing.assert_allclose(got[i], want, rtol=0, atol=1e-10)


def test_shaping_local_similarity_is_one_for_scaled_copies():
    """With S 1 = 1, eq. 12 gives c1 = k for b = k a, so c1 c2 = 1 and the misfit is 0."""
    _, obs = _pair()
    loss = ShapingLocalSimilarityLoss(radius=8, tol=1e-13, reduction="none")
    np.testing.assert_allclose(
        loss.similarity(_t(0.3 * obs), _t(obs)).numpy(), 1.0, rtol=0, atol=1e-9)
    assert loss(_t(0.3 * obs), _t(obs)).abs().max().item() < 1e-18


def test_shaping_local_similarity_is_scale_invariant_and_ignores_polarity():
    """lambda^2 scales with the data, so c1 c2 does not change when either data
    set is scaled; c1 c2 is the analogue of gamma^2 and does not see a sign flip."""
    syn, obs = _pair()
    loss = ShapingLocalSimilarityLoss(radius=8, tol=1e-13, reduction="sum")
    ref = loss(_t(syn), _t(obs)).item()
    np.testing.assert_allclose(loss(_t(2.5 * syn), _t(0.1 * obs)).item(), ref, rtol=1e-9)
    np.testing.assert_allclose(loss(_t(-syn), _t(obs)).item(), ref, rtol=1e-9)


def test_shaping_local_similarity_warns_when_not_converged_and_checks_arguments():
    syn, obs = _pair()
    with pytest.warns(RuntimeWarning, match="conjugate gradients"):
        ShapingLocalSimilarityLoss(radius=8, max_iter=2)(_t(syn), _t(obs))
    for kw in ({"radius": 0}, {"radius": 2.5}, {"tol": 0.0}, {"max_iter": 0}):
        with pytest.raises(ValueError):
            ShapingLocalSimilarityLoss(**kw)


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


def test_traveltime_default_is_luo_schuster_eq2_eq4():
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
    # Integer shifts of one event: the correlation is symmetric about its
    # maximum, the parabolic correction is zero to round-off and the
    # centroid of the soft pick equals the argmax (the wavelet tails that
    # leave the record are below round-off here).
    # dt=DT gives seconds; the paper sums over traces: reduction="sum".
    for kw in ({}, {"pick": "soft"}, {"pick": "soft", "power": 4.0}):
        got = CrossCorrelationTraveltimeLoss(dt=DT, reduction="sum", **kw)(
            _t(syn), _t(obs)).item()
        np.testing.assert_allclose(got, s_misfit, rtol=1e-10)
    # van Leeuwen & Mulder (2010), eq. 9: phi_max = (dt)^2, no factor 1/2.
    phi_max = sum((k * DT) ** 2 for k in shifts)
    np.testing.assert_allclose(2.0 * got, phi_max, rtol=1e-10)


def _luo_schuster_pick(cal, obs, dt):
    """Luo & Schuster (1991), eq. 2 on the sample grid plus a 3-point parabola.

    Returns the integer lag k0, the fraction delta and dtau = (k0 + delta) dt.
    """
    lags, f = _luo_schuster_xcorr(cal, obs)
    i = int(np.argmax(f))
    delta = 0.5 * (f[i - 1] - f[i + 1]) / (f[i - 1] - 2.0 * f[i] + f[i + 1])
    return int(lags[i]), delta, (lags[i] + delta) * dt


def test_traveltime_gradient_is_luo_schuster_eq7b():
    """Luo & Schuster (1991), eqs 3, 7b: d(dtau)/d(cal) = obs_dot(t + dtau) / E.

    The adjoint source of S (eq. 4) is dtau obs_dot(t + dtau) / E with
    E = -int obs_ddot(t + dtau) cal(t) dt; the time derivatives are the
    finite differences stated in the docstring, so the comparison is exact.
    """
    syn, obs = _pair()
    x = _t(syn).requires_grad_(True)
    loss = CrossCorrelationTraveltimeLoss(dt=DT, reduction="sum")(x, _t(obs))
    (grad,) = torch.autograd.grad(loss, x)
    grad = grad[0, :, :, 0].numpy()
    want_s = 0.0
    for j, (c, d) in enumerate(zip(_traces(syn), _traces(obs))):
        k0, delta, dtau = _luo_schuster_pick(c, d, DT)
        assert abs(delta) <= 0.5 and delta != 0.0
        pad = np.concatenate([np.zeros(NT + 1), d, np.zeros(NT + 1)])
        at = lambda m: pad[np.arange(NT) + k0 + m + NT + 1]   # obs(t + k0 + m)
        d1 = (at(1) - at(-1)) / (2.0 * DT)                    # obs_dot at lag k0
        d2 = (at(1) - 2.0 * at(0) + at(-1)) / DT ** 2         # obs_ddot at lag k0
        obs_dot = d1 + delta * DT * d2                        # obs_dot(t + dtau)
        e = -np.sum(d2 * c) * DT                              # E of eq. 7b
        ddtau_dcal = obs_dot / e * DT                         # eq. 7b, per sample
        np.testing.assert_allclose(grad[:, j], dtau * ddtau_dcal,
                                   rtol=1e-9, atol=1e-12 * np.abs(grad[:, j]).max())
        want_s += 0.5 * dtau ** 2
    np.testing.assert_allclose(loss.item(), want_s, rtol=1e-12)


def test_traveltime_gradient_is_luo_schuster_eq7b_analytic_derivative():
    """Eq. 7b with the analytic time derivative of the observed wavelet.

    E is written in its second form, int obs_dot(t + dtau) cal_dot(t) dt.
    The parabola and the finite differences of the loss have errors of
    order (f dt)^2: 5 Hz at 2 ms agrees to 1e-3 of the peak.
    """
    nt, dt, f, t0, shift = 600, 0.002, 5.0, 0.5, 7.3 * 0.002
    t = np.arange(nt) * dt

    def ricker_dot(tc):
        u = math.pi * f * (t - tc)
        return math.pi * f * (-6.0 * u + 4.0 * u ** 3) * np.exp(-u ** 2)

    obs = _ricker(t0 + shift, f, nt, dt)                      # lag = +shift
    cal = 1.4 * _ricker(t0, f, nt, dt)
    x = torch.tensor(cal)[None, :, None, None].requires_grad_(True)
    loss = CrossCorrelationTraveltimeLoss(dt=dt, reduction="sum")(
        x, torch.tensor(obs)[None, :, None, None])
    (grad,) = torch.autograd.grad(loss, x)
    grad = grad.reshape(-1).numpy()
    np.testing.assert_allclose(math.sqrt(2.0 * loss.item()), shift, rtol=1e-4)
    obs_dot = ricker_dot(t0)                                  # obs_dot(t + shift)
    e = np.sum(obs_dot * 1.4 * ricker_dot(t0))                # E, second form
    want = shift * obs_dot / e
    np.testing.assert_allclose(grad, want, atol=1e-3 * np.abs(want).max())
    # Luo & Schuster (1991), eq. 8b: pseudo-residual = -(2/E) obs_dot dtau.
    np.testing.assert_allclose(-2.0 * grad, -(2.0 / e) * obs_dot * shift,
                               atol=2e-3 * np.abs(want).max())


def test_traveltime_soft_pick_uses_luo_schuster_crosscorrelation():
    """Centroid of the positive part of f(tau) of Luo & Schuster (1991, before eq. 2)."""
    syn, obs = _pair()
    for power, sigma, max_lag in ((2.0, None, None), (1.0, None, None),
                                  (3.0, 12.0, None), (2.0, None, 20)):
        want = 0.0
        for c, d in zip(_traces(syn), _traces(obs)):
            lags, f = _luo_schuster_xcorr(c, d)
            wgt = np.maximum(f, 0.0) ** power
            if sigma is not None:
                wgt = wgt * np.exp(-lags ** 2 / (2.0 * sigma ** 2))
            if max_lag is not None:
                wgt = wgt * (np.abs(lags) <= max_lag)         # tau in [-T, T]
            # A ratio: the division by A_obs in f drops out.
            tau = np.sum(lags * wgt) / np.sum(wgt)
            want += 0.5 * (tau * DT) ** 2
        got = CrossCorrelationTraveltimeLoss(
            dt=DT, pick="soft", power=power, sigma=sigma, max_lag=max_lag,
            reduction="sum")(_t(syn), _t(obs)).item()
        np.testing.assert_allclose(got, want, rtol=1e-10)


def test_traveltime_peak_pick_max_lag_is_luo_schuster_eq2_window():
    """Luo & Schuster (1991), eq. 2: the maximum is searched for tau in [-T, T]."""
    syn, obs = _pair()
    T = 4
    want = 0.0
    for c, d in zip(_traces(syn), _traces(obs)):
        lags, f = _luo_schuster_xcorr(c, d)
        keep = np.abs(lags) <= T
        lw, fw = lags[keep], f[keep]
        i = int(np.argmax(fw))
        if 0 < i < fw.size - 1:
            delta = 0.5 * (fw[i - 1] - fw[i + 1]) / (fw[i - 1] - 2 * fw[i] + fw[i + 1])
        else:
            delta = 0.0                                       # end point: no refinement
        want += 0.5 * ((lw[i] + delta) * DT) ** 2
    got = CrossCorrelationTraveltimeLoss(dt=DT, max_lag=T, reduction="sum")(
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


# ---------------------------------------------------------------------------
# LocalTraveltimeLoss (Hu et al. 2020)
# ---------------------------------------------------------------------------

LT_SIGMA, LT_T0, LT_HOP = 9.0, 14, 3


def _lt_window(sigma=LT_SIGMA, dt=DT, truncate=4.0):
    half = math.ceil(truncate * sigma)
    j = np.arange(-half, half + 1)
    g = np.exp(-0.5 * (j / sigma) ** 2)
    return g / np.sqrt((g * g).sum() * dt), half


def _lt_by_hand(u, d, weight):
    """Hu et al. (2020), eqs 1, 3, 4, 5 and W, for one trace, with loops.

    Returns the value of eq. 5 and the adjoint source of eq. 10.
    """
    h, half = _lt_window()
    L = 2 * half + 1
    up = np.pad(u, half)
    dp = np.pad(d, half)
    value, adj = 0.0, np.zeros(len(u) + 2 * half)
    for k in range(0, len(u), LT_HOP):
        U = up[k:k + L] * h                               # eq. 1
        D = dp[k:k + L] * h
        Dz = np.pad(D, LT_T0 + 1)                         # D(k, t + tau), zero outside

        def shifted(tau):
            return Dz[LT_T0 + 1 + tau: LT_T0 + 1 + tau + L]

        lags = np.arange(-LT_T0, LT_T0 + 1)
        c = np.array([np.sum(U * shifted(t)) for t in lags])   # eq. 3, numerator
        i0 = int(np.argmax(c))                                 # eq. 4
        if c[i0] <= 0:
            continue                                           # no pick
        k0 = lags[i0]
        at_end = i0 == 0 or i0 == len(c) - 1                   # unrefined, no gradient
        if at_end:
            delta = 0.0
        else:
            curv = c[i0 - 1] - 2 * c[i0] + c[i0 + 1]
            delta = 0.5 * (c[i0 - 1] - c[i0 + 1]) / curv
        tau = (k0 + delta) * DT
        if weight == "energy":
            dU = (np.pad(U, 1)[2:] - np.pad(U, 1)[:-2]) / (2 * DT)
            W = np.abs(D).max() / np.abs(U).max() * np.sum(dU * dU) * DT
        else:
            W = 1.0
        value += 0.5 * W * tau ** 2 * LT_HOP * DT              # eq. 5
        if at_end:
            continue
        # eq. 10 with the discrete operators of the docstring
        Dm, D0, Dp = shifted(k0 - 1), shifted(k0), shifted(k0 + 1)
        d_dot = (Dp - Dm) / (2 * DT) + delta * (Dp - 2 * D0 + Dm) / DT
        E = -np.sum(U * (Dp - 2 * D0 + Dm)) / DT ** 2          # = int Ddot Udot dt
        adj[k:k + L] += W * tau * d_dot / E * h * LT_HOP * DT
    return value, adj[half:half + len(u)]


def _lt_loss(weight):
    return LocalTraveltimeLoss(window=LT_SIGMA, max_lag=LT_T0, dt=DT, hop=LT_HOP,
                               weight=weight, reduction="sum")


def test_local_traveltime_value_is_hu_eq5():
    """Hu et al. (2020), eq. 5 with eqs 1, 3, 4; W = 1 and W of the text after eq. 14."""
    syn, obs = _pair()
    for weight in ("none", "energy"):
        ref = sum(_lt_by_hand(s, d, weight)[0] for s, d in zip(_traces(syn), _traces(obs)))
        assert ref > 0
        got = float(_lt_loss(weight)(_t(syn), _t(obs)))
        np.testing.assert_allclose(got, ref, rtol=1e-10)


def test_local_traveltime_gradient_is_hu_eq10():
    """Hu et al. (2020), eq. 10: adjoint source with W held constant (eq. 6)."""
    syn, obs = _pair()
    for weight in ("none", "energy"):
        s = _t(syn).clone().requires_grad_(True)
        (g,) = torch.autograd.grad(_lt_loss(weight)(s, _t(obs)), s)
        ref = np.stack([_lt_by_hand(a, b, weight)[1]
                        for a, b in zip(_traces(syn), _traces(obs))], -1)
        assert np.abs(ref).max() > 0
        np.testing.assert_allclose(g[0, :, :, 0].numpy(), ref,
                                   rtol=1e-8, atol=1e-10 * np.abs(ref).max())


def test_local_traveltime_window_is_hu_eq1_eq2():
    """Hu et al. (2020), eqs 1-2: ||h||_2 = 1 and the windows sum back to the trace."""
    loss = LocalTraveltimeLoss(window=LT_SIGMA, max_lag=LT_T0, dt=DT, hop=1)
    u = torch.tensor(_pair()[0][:, 0])[None]
    h = loss._gaussian(u)
    np.testing.assert_allclose(float((h * h).sum() * DT), 1.0, rtol=1e-12)
    U = loss._localise(u, h)                               # (1, nt, L), eq. 1
    # eq. 2: u(t) = int U(k, t) h(t - k) dk, dk = dt
    back = torch.zeros(u.shape[-1] + 2 * loss.half, dtype=u.dtype)
    for k in range(u.shape[-1]):
        back[k:k + h.numel()] += U[0, k] * h * DT
    # Window centres lie inside the record, so the sum is complete only for
    # samples at least one half-window away from both ends.
    inner = slice(loss.half, u.shape[-1] - loss.half)
    np.testing.assert_allclose(back[loss.half:-loss.half][inner].numpy(),
                               u[0][inner].numpy(), rtol=0, atol=1e-6)


def test_local_traveltime_recovers_a_different_shift_for_each_event():
    """Two events with different delays (Hu et al. 2020, Fig. 5): each window
    centred on an event returns the delay of that event."""
    nt, dt = 500, 0.004
    obs = _ricker(0.60, 10.0, nt, dt) + 0.8 * _ricker(1.40, 10.0, nt, dt)
    syn = _ricker(0.60 - 0.048, 10.0, nt, dt) + 0.8 * _ricker(1.40 + 0.032, 10.0, nt, dt)
    loss = LocalTraveltimeLoss(window=17.0, max_lag=25, dt=dt, hop=1)
    k, tau, _ = loss.local_shifts(torch.tensor(syn).view(1, nt, 1, 1),
                                  torch.tensor(obs).view(1, nt, 1, 1))
    tau = tau[0].numpy()
    # obs later than syn -> positive
    np.testing.assert_allclose(tau[round(0.58 / dt)], 0.048, atol=0.002)
    np.testing.assert_allclose(tau[round(1.42 / dt)], -0.032, atol=0.002)


def test_local_traveltime_zero_for_identical_and_scaled_data():
    syn, _ = _pair()
    for weight in ("none", "energy"):
        assert float(_lt_loss(weight)(_t(syn), _t(2.5 * syn))) < 1e-20
