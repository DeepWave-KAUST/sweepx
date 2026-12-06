"""Matching-filter losses checked against the equations of the cited papers.

Each test evaluates the equation of the paper by hand (numpy / scipy) and
compares with the loss, using only the constant factors and options listed
under "Differences from the paper" in the docstring of the loss.

The time-domain filters of Warner & Guasch (2016) are solved here as dense
least-squares problems with a circulant convolution matrix of period
``2 * nt``, which is the form the docstrings say the spectral division is
equal to.
"""
from __future__ import annotations

import math

import numpy as np
import pytest
import scipy.stats
import torch

from sweepx.loss import AWILoss, DeconvolutionLoss, OTMFLoss

DT, NT = 0.004, 64
N = 2 * NT                      # filter length / period of the division


def _ricker(t0, f=20.0, nt=NT, dt=DT):
    t = np.arange(nt) * dt
    a = (math.pi * f * (t - t0)) ** 2
    return (1 - 2 * a) * np.exp(-a)


def _pair():
    """(nt, 3) synthetic and observed gathers with different shifts and amplitudes."""
    obs = np.stack([_ricker(0.100) + 0.5 * _ricker(0.170, 14.0),
                    _ricker(0.120),
                    0.7 * _ricker(0.090, 25.0) - 0.4 * _ricker(0.160)], -1)
    syn = np.stack([0.8 * _ricker(0.110) + 0.5 * _ricker(0.185, 14.0),
                    1.3 * _ricker(0.105),
                    0.9 * _ricker(0.100, 25.0) - 0.3 * _ricker(0.150)], -1)
    return syn, obs


def _t(x):
    return torch.tensor(x)[None, :, :, None]


def _pad(x):
    return np.concatenate([x, np.zeros(N - x.size)])


def _conv_matrix(x):
    """Matrix X with X @ w = circular convolution (period N) of x and w."""
    xp = _pad(x)
    i, j = np.indices((N, N))
    return xp[(i - j) % N]


def _peak_power(x):
    return np.max(np.abs(np.fft.fft(_pad(x))) ** 2)


def _least_squares_filter(a, b, mu):
    """f = (A^T A + mu I)^-1 A^T b, the filter that turns a into b.

    Warner & Guasch (2016), eq. 3 (a = predicted, b = observed) or eq. 5
    (a = observed, b = predicted), with the constant mu on the diagonal.
    """
    A = _conv_matrix(a)
    return np.linalg.solve(A.T @ A + mu * np.eye(N), A.T @ _pad(b))


# Lag in seconds of filter coefficient j: 0 .. nt-1, then -nt .. -1.
_LAG_WRAPPED = np.where(np.arange(N) < NT, np.arange(N), np.arange(N) - N) * DT
# Lag in seconds with zero lag in the middle: -nt .. nt-1.
_LAG_CENTRED = (np.arange(N) - NT) * DT


def _spectral_filter(a, b, eps):
    """F^-1[conj(A) B / (|A|^2 + eps)], zero lag in the middle."""
    A, B = np.fft.fft(_pad(a)), np.fft.fft(_pad(b))
    return np.fft.fftshift(np.fft.ifft(np.conj(A) * B / (np.abs(A) ** 2 + eps)).real)


# --------------------------------------------------------------------- AWI

def test_awi_is_warner_guasch_eq3_eq4_with_circular_filter():
    """Warner & Guasch (2016), eqs. 3-4 with T = lag and a circulant P."""
    syn, obs = _pair()
    eps = 1e-4
    per_trace = []
    for k in range(syn.shape[1]):
        mu = eps * _peak_power(syn[:, k])
        w = _least_squares_filter(syn[:, k], obs[:, k], mu)           # eq. 3
        per_trace.append(0.5 * np.sum((_LAG_WRAPPED * w) ** 2) / np.sum(w ** 2))  # eq. 4
    # The dense solve has a condition number of about 1 / eps.
    got = AWILoss(dt=DT, epsilon=eps, reduction="sum")(_t(syn), _t(obs))
    assert float(got) == pytest.approx(np.sum(per_trace), rel=1e-8)
    got = AWILoss(dt=DT, epsilon=eps)(_t(syn), _t(obs))               # default "mean"
    assert float(got) == pytest.approx(np.mean(per_trace), rel=1e-8)


def test_awi_filter_minimises_warner_guasch_eq2():
    """Warner & Guasch (2016), eq. 2: the filter of eq. 3 gives the smallest ||P w - d||."""
    syn, obs = _pair()
    p, d = syn[:, 0], obs[:, 0]
    P = _conv_matrix(p)
    w = _least_squares_filter(p, d, 1e-4 * _peak_power(p))
    g0 = 0.5 * np.sum((P @ w - _pad(d)) ** 2) + 0.5 * 1e-4 * _peak_power(p) * np.sum(w ** 2)
    rng = np.random.default_rng(0)
    for _ in range(5):
        w1 = w + 1e-3 * rng.standard_normal(N)
        g1 = (0.5 * np.sum((P @ w1 - _pad(d)) ** 2)
              + 0.5 * 1e-4 * _peak_power(p) * np.sum(w1 ** 2))
        assert g1 > g0
    # and it is the filter the loss uses: same eq. 4 value for this trace
    got = AWILoss(dt=DT, reduction="sum")(_t(syn[:, :1]), _t(obs[:, :1]))
    f = 0.5 * np.sum((_LAG_WRAPPED * w) ** 2) / np.sum(w ** 2)
    assert float(got) == pytest.approx(f, rel=1e-8)


# ----------------------------------------------------------- Deconvolution

@pytest.mark.parametrize("max_lag", [None, 0.06])
def test_deconvolution_normalized_obs_is_warner_guasch_eq5_eq6(max_lag):
    """Warner & Guasch (2016), eqs. 5-6 (reverse AWI) with a circulant D."""
    syn, obs = _pair()
    eps = 1e-4
    T = _LAG_WRAPPED.copy()
    if max_lag is not None:
        # T weights the lags up to a maximum value; the norm in the
        # denominator of eq. 6 still runs over the whole filter.
        T[np.abs(T) > max_lag] = 0.0
    total = 0.0
    for k in range(syn.shape[1]):
        mu = eps * _peak_power(obs[:, k])
        v = _least_squares_filter(obs[:, k], syn[:, k], mu)           # eq. 5
        total += 0.5 * np.sum((T * v) ** 2) / np.sum(v ** 2)          # eq. 6
    got = DeconvolutionLoss(dt=DT, epsilon=eps, normalize=True, max_lag=max_lag,
                            reduction="sum")(_t(syn), _t(obs))
    assert float(got) == pytest.approx(total, rel=1e-8)


def test_deconvolution_default_is_warner_guasch_eqD2():
    """Warner & Guasch (2016), eq. D-2: f = 1/2 ||T v||^2, v = (D^T D)^-1 D^T p."""
    syn, obs = _pair()
    eps = 0.05
    total = 0.0
    for k in range(syn.shape[1]):
        v = _least_squares_filter(obs[:, k], syn[:, k], eps)
        total += 0.5 * np.sum((_LAG_WRAPPED * v) ** 2)
    got = DeconvolutionLoss(dt=DT, epsilon=eps, stabilizer="absolute",
                            reduction="sum")(_t(syn), _t(obs))
    assert float(got) == pytest.approx(total, rel=1e-8)


def test_deconvolution_normalized_syn_is_warner_guasch_eq3_eq4_and_equals_awi():
    """Warner & Guasch (2016), eqs. 3-4 (forward AWI); same value as AWILoss."""
    syn, obs = _pair()
    eps = 1e-3
    total = 0.0
    for k in range(syn.shape[1]):
        mu = eps * _peak_power(syn[:, k])
        w = _least_squares_filter(syn[:, k], obs[:, k], mu)
        total += 0.5 * np.sum((_LAG_WRAPPED * w) ** 2) / np.sum(w ** 2)
    dec = DeconvolutionLoss(dt=DT, epsilon=eps, direction="syn", normalize=True,
                            reduction="sum")(_t(syn), _t(obs))
    awi = AWILoss(dt=DT, epsilon=eps, reduction="sum")(_t(syn), _t(obs))
    assert float(dec) == pytest.approx(total, rel=1e-8)
    assert float(dec) == pytest.approx(float(awi), rel=1e-12)


def test_deconvolution_syn_direction_matches_docstring_formula():
    """direction="syn": d = F^-1[conj(Us) Uo / (|Us|^2 + eps^2)], J = 1/2 sum tau^2 d^2."""
    syn, obs = _pair()
    total_rel, total_abs = 0.0, 0.0
    for k in range(syn.shape[1]):
        d = _spectral_filter(syn[:, k], obs[:, k], 1e-4 * _peak_power(syn[:, k]))
        total_rel += 0.5 * np.sum((_LAG_CENTRED * d) ** 2)
        d = _spectral_filter(syn[:, k], obs[:, k], 0.2)
        total_abs += 0.5 * np.sum((_LAG_CENTRED * d) ** 2)
    got = DeconvolutionLoss(dt=DT, direction="syn", reduction="sum")(_t(syn), _t(obs))
    assert float(got) == pytest.approx(total_rel, rel=1e-10)
    got = DeconvolutionLoss(dt=DT, direction="syn", epsilon=0.2, stabilizer="absolute",
                            reduction="sum")(_t(syn), _t(obs))
    assert float(got) == pytest.approx(total_abs, rel=1e-10)


def test_deconvolution_is_four_over_n2_times_luo_sava_eq18_on_paper_lag_axis():
    """Luo & Sava (2011), eqs. 15, 18, 19 with the paper's exp(2 i omega tau) and plain sum."""
    syn, obs = _pair()
    eps2 = 0.05
    omega = 2 * np.pi * np.fft.fftfreq(N, DT)            # rad/s, all N frequencies
    tau = 0.5 * _LAG_CENTRED                             # paper tau = half the lag
    phase = np.exp(2j * omega[None, :] * tau[:, None])   # exp(2 i omega tau)
    tau0 = 0.03                                          # eq. 15 window on the paper axis
    H_all, H_win = 0.0, 0.0
    for k in range(syn.shape[1]):
        Us, Uo = np.fft.fft(_pad(syn[:, k])), np.fft.fft(_pad(obs[:, k]))
        d = phase @ (np.conj(Uo) * Us / (np.conj(Uo) * Uo + eps2))   # eq. 19
        assert np.abs(d.imag).max() < 1e-9 * np.abs(d.real).max()
        d = d.real
        H_all += 0.5 * np.sum((tau * d) ** 2)                         # eq. 18, P = tau
        P = np.where(np.abs(tau) <= tau0, tau, 0.0)                   # eq. 15
        H_win += 0.5 * np.sum((P * d) ** 2)
    # 4: the lag used by the loss is twice the paper's tau.
    # 1 / N^2: the inverse transform of the loss divides by N = 2 nt.
    factor = 4.0 / N ** 2
    got = DeconvolutionLoss(dt=DT, epsilon=eps2, stabilizer="absolute",
                            reduction="sum")(_t(syn), _t(obs))
    assert float(got) == pytest.approx(factor * H_all, rel=1e-10)
    # max_lag is given on the lag axis of the loss: 2 tau0.
    got = DeconvolutionLoss(dt=DT, epsilon=eps2, stabilizer="absolute",
                            max_lag=2 * tau0, reduction="sum")(_t(syn), _t(obs))
    assert float(got) == pytest.approx(factor * H_win, rel=1e-10)


# -------------------------------------------------------------------- OTMF

def _eq20(w):
    """Sun & Alkhalifah (2019b), eqs. 10 and 20 on the unit interval."""
    t = np.arange(N) / N                     # [-T, T] mapped to [0, 1], zero lag at 0.5
    w_tilde = w ** 2 / np.sum(w ** 2)        # eq. 10
    return np.sum((t - 0.5) ** 2 * w_tilde)  # eq. 20


def test_otmf_default_is_lag_span_squared_times_sun_alkhalifah_eq20():
    """Sun & Alkhalifah (2019b), eqs. 10 and 20, filter divided by the synthetic."""
    syn, obs = _pair()
    eps = 1e-4
    per_trace = [_eq20(_spectral_filter(syn[:, k], obs[:, k], eps * _peak_power(syn[:, k])))
                 for k in range(syn.shape[1])]
    span2 = (2 * NT * DT) ** 2               # lag in seconds instead of [0, 1]
    got = OTMFLoss(dt=DT, epsilon=eps, reduction="sum")(_t(syn), _t(obs))
    assert float(got) == pytest.approx(span2 * np.sum(per_trace), rel=1e-10)
    got = OTMFLoss(dt=DT, epsilon=eps)(_t(syn), _t(obs))
    assert float(got) == pytest.approx(span2 * np.mean(per_trace), rel=1e-10)


def test_otmf_with_swapped_arguments_is_sun_alkhalifah_eq8_eq10_eq20():
    """Sun & Alkhalifah (2019b), eq. 8 (divide by the measured data, 10 % of the peak)."""
    pred, meas = _pair()
    total = 0.0
    for k in range(pred.shape[1]):
        P, D = np.fft.fft(_pad(pred[:, k])), np.fft.fft(_pad(meas[:, k]))
        DD = (D * np.conj(D)).real
        w = np.fft.fftshift(np.fft.ifft(P * np.conj(D) / (DD + 0.1 * DD.max())).real)  # eq. 8
        total += _eq20(w)
    # The loss divides by its first argument, so the measured data goes first.
    got = OTMFLoss(dt=DT, epsilon=0.1, reduction="sum")(_t(meas), _t(pred))
    assert float(got) == pytest.approx((2 * NT * DT) ** 2 * total, rel=1e-10)


def test_otmf_default_is_twice_awi():
    """Sun & Alkhalifah (2019b), eqs. 19-20: eq. 20 is the AWI functional without the 1/2."""
    syn, obs = _pair()
    for eps in (1e-4, 1e-2):
        for red in ("sum", "mean"):
            otmf = OTMFLoss(dt=DT, epsilon=eps, reduction=red)(_t(syn), _t(obs))
            awi = AWILoss(dt=DT, epsilon=eps, reduction=red)(_t(syn), _t(obs))
            assert float(otmf) == pytest.approx(2 * float(awi), rel=1e-12)


def test_otmf_is_wasserstein_distance_to_delta_at_zero_lag():
    """Sun & Alkhalifah (2019b), eq. 11 with an exact delta target, computed from the CDFs."""
    syn, obs = _pair()
    w1_total, w2_total = 0.0, 0.0
    u = (np.arange(200000) + 0.5) / 200000
    for k in range(syn.shape[1]):
        w = _spectral_filter(syn[:, k], obs[:, k], 1e-4 * _peak_power(syn[:, k]))
        w_tilde = w ** 2 / np.sum(w ** 2)
        w1_total += scipy.stats.wasserstein_distance(
            _LAG_CENTRED, [0.0], u_weights=w_tilde)
        # W_2^2 = int_0^1 |F^-1(u) - G^-1(u)|^2 du; the quantile function of
        # the delta is 0 everywhere.  Midpoint rule in u.
        cdf = np.cumsum(w_tilde)
        quantile = _LAG_CENTRED[np.minimum(np.searchsorted(cdf, u), N - 1)]
        w2_total += np.mean(quantile ** 2)
    got = OTMFLoss(dt=DT, order=1, reduction="sum")(_t(syn), _t(obs))
    assert float(got) == pytest.approx(w1_total, rel=1e-10)
    # Looser: the integral over u is a quadrature of a step function.
    got = OTMFLoss(dt=DT, order=2, reduction="sum")(_t(syn), _t(obs))
    assert float(got) == pytest.approx(w2_total, rel=1e-3)


@pytest.mark.parametrize("positive", ["abs", "linear", "linear_auto", "exp"])
def test_otmf_positive_options_match_docstring_formula(positive):
    """J = sum tau^2 g(w) / sum g(w) with g = |w|, w + c or exp(w)."""
    syn, obs = _pair()
    w = np.stack([_spectral_filter(syn[:, k], obs[:, k], 1e-4 * _peak_power(syn[:, k]))
                  for k in range(syn.shape[1])])
    kwargs = {"positive": positive}
    if positive == "abs":
        g = np.abs(w)
    elif positive == "linear":
        c = 1.5 * np.abs(w).max()
        g, kwargs = w + c, {"positive": "linear", "c": c}
    elif positive == "linear_auto":
        # c=None: largest |w| of the whole batch plus 1e-6
        g, kwargs = w + np.abs(w).max() + 1e-6, {"positive": "linear"}
    else:
        g = np.exp(w)
    expected = np.sum(_LAG_CENTRED ** 2 * g, axis=1) / np.sum(g, axis=1)
    got = OTMFLoss(dt=DT, reduction="sum", **kwargs)(_t(syn), _t(obs))
    assert float(got) == pytest.approx(expected.sum(), rel=1e-10)
