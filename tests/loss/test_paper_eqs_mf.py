"""Matching-filter losses checked against the equations of the cited papers.

Each test evaluates the equation of the paper by hand (numpy / scipy) and
compares with the loss, using only the constant factors and options listed
under "Differences from the paper" in the docstring of the loss.

The time-domain filters of Warner & Guasch (2016) are solved here as dense
least-squares problems: with the Toeplitz matrix of the untruncated
convolution for ``AWILoss`` (default ``solver="lsq"``), and with a circulant
convolution matrix of period ``2 * nt`` for the spectral division of
``DeconvolutionLoss`` and ``AWILoss(solver="spectral")``.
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

def _toeplitz_filter(a, b, mu, L=NT - 1):
    """Least-squares filter x (lags -L..L) with a * x ~ b, untruncated convolution.

    Minimises ||A x - b||^2 + mu r_aa(0) ||x||^2 (Warner & Guasch 2016, eq. 2,
    with the stabiliser of Guasch et al. 2019, eq. 2), solved by an augmented
    dense least-squares problem.
    """
    nw = 2 * L + 1
    A = np.zeros((NT + 2 * L, nw))
    for j in range(nw):
        A[j:j + NT, j] = a                      # column j: a delayed by j - L
    rhs = np.zeros(NT + 2 * L)
    rhs[L:L + NT] = b
    A_aug = np.vstack([A, math.sqrt(mu * (a @ a)) * np.eye(nw)])
    rhs_aug = np.concatenate([rhs, np.zeros(nw)])
    x = np.linalg.lstsq(A_aug, rhs_aug, rcond=None)[0]
    return x, np.arange(-L, L + 1) * DT


# rtol 1e-8 for solver="lsq": the loss solves the system by conjugate
# gradients to a relative residual of 1e-12.

def test_awi_default_is_warner_guasch_eq5_eq6_with_guasch_eq2_stabiliser():
    """Warner & Guasch (2016), eqs. 5-6 (reverse AWI); Guasch et al. (2019), eqs. 2-3."""
    syn, obs = _pair()
    per_trace = []
    for k in range(syn.shape[1]):
        v, tau = _toeplitz_filter(obs[:, k], syn[:, k], 0.01)             # eq. 5
        per_trace.append(0.5 * np.sum((tau * v) ** 2) / np.sum(v ** 2))   # eq. 6
    got = AWILoss(dt=DT, reduction="sum")(_t(syn), _t(obs))
    assert float(got) == pytest.approx(np.sum(per_trace), rel=1e-8)
    got = AWILoss(dt=DT)(_t(syn), _t(obs))                                # default "mean"
    assert float(got) == pytest.approx(np.mean(per_trace), rel=1e-8)


@pytest.mark.parametrize("mu", [0.1, 1e-3])
def test_awi_direction_syn_is_warner_guasch_eq3_eq4(mu):
    """Warner & Guasch (2016), eqs. 3-4 (forward AWI) with mu on the diagonal."""
    syn, obs = _pair()
    total = 0.0
    for k in range(syn.shape[1]):
        w, tau = _toeplitz_filter(syn[:, k], obs[:, k], mu)               # eq. 3
        total += 0.5 * np.sum((tau * w) ** 2) / np.sum(w ** 2)            # eq. 4
    got = AWILoss(dt=DT, mu=mu, direction="syn", reduction="sum")(_t(syn), _t(obs))
    assert float(got) == pytest.approx(total, rel=1e-8)


@pytest.mark.parametrize("sigma", [None, 0.02])
def test_awi_gaussian_weight_is_half_minus_warner_guasch_appendixC_functional(sigma):
    """Warner & Guasch (2016), eq. 6 with the Gaussian T of Appendix C (maximised)."""
    syn, obs = _pair()
    total = 0.0
    for k in range(syn.shape[1]):
        v, tau = _toeplitz_filter(obs[:, k], syn[:, k], 0.01)
        sg = 0.05 * (NT - 1) * DT if sigma is None else sigma   # 5 % of the maximum lag
        G = np.exp(-tau ** 2 / (2 * sg ** 2))
        f_max = 0.5 * np.sum((G * v) ** 2) / np.sum(v ** 2)     # to be maximised
        total += 0.5 - f_max
    got = AWILoss(dt=DT, weight="gaussian", sigma=sigma, reduction="sum")(_t(syn), _t(obs))
    assert float(got) == pytest.approx(total, rel=1e-8)


def test_awi_max_lag_is_warner_guasch_eq5_eq6_with_a_shorter_filter():
    """Warner & Guasch (2016), eqs. 5-6 with 2 L + 1 filter coefficients."""
    syn, obs = _pair()
    L = 12
    total = 0.0
    for k in range(syn.shape[1]):
        v, tau = _toeplitz_filter(obs[:, k], syn[:, k], 0.01, L=L)
        total += 0.5 * np.sum((tau * v) ** 2) / np.sum(v ** 2)
    got = AWILoss(dt=DT, max_lag=L * DT, reduction="sum")(_t(syn), _t(obs))
    assert float(got) == pytest.approx(total, rel=1e-8)


def test_awi_identical_traces_give_the_second_moment_of_a_bandlimited_spike():
    """Warner & Guasch (2016), eq. 5 with p = d: v = (D^T D + mu r(0) I)^-1 D^T d."""
    _, obs = _pair()
    d = obs[:, 0]
    v, tau = _toeplitz_filter(d, d, 0.01)
    # not a single coefficient: less than 90 % of the energy at zero lag
    assert v[NT - 1] ** 2 < 0.9 * np.sum(v ** 2)
    expected = 0.5 * np.sum((tau * v) ** 2) / np.sum(v ** 2)
    got = AWILoss(dt=DT)(_t(obs[:, :1]), _t(obs[:, :1]))
    assert expected > 0
    assert float(got) == pytest.approx(expected, rel=1e-8)


def test_awi_spectral_syn_is_warner_guasch_eq3_eq4_with_circular_filter():
    """Warner & Guasch (2016), eqs. 3-4 with T = lag and a circulant P (retained form)."""
    syn, obs = _pair()
    eps = 1e-4
    per_trace = []
    for k in range(syn.shape[1]):
        mu = eps * _peak_power(syn[:, k])
        w = _least_squares_filter(syn[:, k], obs[:, k], mu)           # eq. 3
        per_trace.append(0.5 * np.sum((_LAG_WRAPPED * w) ** 2) / np.sum(w ** 2))  # eq. 4
    # The dense solve has a condition number of about 1 / eps.
    kw = dict(dt=DT, epsilon=eps, direction="syn", solver="spectral")
    got = AWILoss(reduction="sum", **kw)(_t(syn), _t(obs))
    assert float(got) == pytest.approx(np.sum(per_trace), rel=1e-8)
    got = AWILoss(**kw)(_t(syn), _t(obs))                             # default "mean"
    assert float(got) == pytest.approx(np.mean(per_trace), rel=1e-8)
    # the default epsilon of solver="spectral" is 1e-4
    got = AWILoss(dt=DT, direction="syn", solver="spectral")(_t(syn), _t(obs))
    assert float(got) == pytest.approx(np.mean(per_trace), rel=1e-8)


def test_awi_spectral_obs_is_warner_guasch_eq5_eq6_with_circular_filter():
    """Warner & Guasch (2016), eqs. 5-6 with a circulant D; equals DeconvolutionLoss."""
    syn, obs = _pair()
    eps = 1e-3
    total = 0.0
    for k in range(syn.shape[1]):
        v = _least_squares_filter(obs[:, k], syn[:, k], eps * _peak_power(obs[:, k]))
        total += 0.5 * np.sum((_LAG_WRAPPED * v) ** 2) / np.sum(v ** 2)
    got = AWILoss(dt=DT, epsilon=eps, solver="spectral", reduction="sum")(_t(syn), _t(obs))
    assert float(got) == pytest.approx(total, rel=1e-8)
    dec = DeconvolutionLoss(dt=DT, epsilon=eps, normalize=True,
                            reduction="sum")(_t(syn), _t(obs))
    assert float(got) == pytest.approx(float(dec), rel=1e-12)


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
    """Warner & Guasch (2016), eqs. 3-4 with a circulant P; same value as
    AWILoss(direction="syn", solver="spectral")."""
    syn, obs = _pair()
    eps = 1e-3
    total = 0.0
    for k in range(syn.shape[1]):
        mu = eps * _peak_power(syn[:, k])
        w = _least_squares_filter(syn[:, k], obs[:, k], mu)
        total += 0.5 * np.sum((_LAG_WRAPPED * w) ** 2) / np.sum(w ** 2)
    dec = DeconvolutionLoss(dt=DT, epsilon=eps, direction="syn", normalize=True,
                            reduction="sum")(_t(syn), _t(obs))
    awi = AWILoss(dt=DT, epsilon=eps, direction="syn", solver="spectral",
                  reduction="sum")(_t(syn), _t(obs))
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


def _eq8(pred, meas, eps=0.1):
    """Sun & Alkhalifah (2019b), eqs. 8 and 13: filter and band-limited delta."""
    P, D = np.fft.fft(_pad(pred)), np.fft.fft(_pad(meas))
    DD = (D * np.conj(D)).real
    e = eps * DD.max()                                                 # text after eq. 8
    w = np.fft.fftshift(np.fft.ifft(P * np.conj(D) / (DD + e)).real)   # eq. 8
    delta = np.fft.fftshift(np.fft.ifft(DD / (DD + e)).real)           # eq. 13
    return w, delta


def _eq11(w_tilde, target, order=2):
    """Sun & Alkhalifah (2019b), eqs. 11-12 on the unit interval.

    Sum over the samples of |t - Delta^-1(W(t))|^order w_tilde(t); Delta^-1 by
    linear interpolation between samples (text after eq. 3).
    """
    t = np.arange(N) / N
    Wc, Dc = np.cumsum(w_tilde), np.cumsum(target)                     # eq. 12
    total = 0.0
    for i in range(N):
        y = min(Wc[i], Dc[-1])               # both end at one up to round-off
        j = min(int(np.searchsorted(Dc, y, side="left")), N - 1)
        lo = Dc[j - 1] if j > 0 else 0.0
        frac = min(max((y - lo) / max(Dc[j] - lo, 1e-300), 0.0), 1.0)
        t_target = t[j] - (1.0 - frac) / N
        total += abs(t[i] - t_target) ** order * w_tilde[i]            # eq. 11
    return total


_SPAN = 2 * NT * DT                          # lag in seconds instead of [0, 1]


def test_otmf_default_is_sun_alkhalifah_eq8_eq10_eq11_eq13():
    """Sun & Alkhalifah (2019b), eqs. 8, 10, 11 with the band-limited target of eq. 13."""
    syn, obs = _pair()
    per_trace = []
    for k in range(syn.shape[1]):
        w, delta = _eq8(syn[:, k], obs[:, k])
        w_tilde = w ** 2 / np.sum(w ** 2)                              # eq. 10
        target = delta ** 2 / np.sum(delta ** 2)                       # same transform
        per_trace.append(_eq11(w_tilde, target))
    got = OTMFLoss(dt=DT, reduction="sum")(_t(syn), _t(obs))
    assert float(got) == pytest.approx(_SPAN ** 2 * np.sum(per_trace), rel=1e-10)
    got = OTMFLoss(dt=DT)(_t(syn), _t(obs))                            # default "mean"
    assert float(got) == pytest.approx(_SPAN ** 2 * np.mean(per_trace), rel=1e-10)


def test_otmf_default_agrees_with_quantile_form_of_wasserstein_distance():
    """Sun & Alkhalifah (2019b), eq. 11 as W_2^2 = int |F^-1(u) - G^-1(u)|^2 du and W_1."""
    syn, obs = _pair()
    w1_total, w2_total = 0.0, 0.0
    u = (np.arange(400000) + 0.5) / 400000
    for k in range(syn.shape[1]):
        w, delta = _eq8(syn[:, k], obs[:, k])
        w_tilde = w ** 2 / np.sum(w ** 2)
        target = delta ** 2 / np.sum(delta ** 2)
        w1_total += scipy.stats.wasserstein_distance(
            _LAG_CENTRED, _LAG_CENTRED, u_weights=w_tilde, v_weights=target)
        qf = _LAG_CENTRED[np.minimum(np.searchsorted(np.cumsum(w_tilde), u), N - 1)]
        qg = _LAG_CENTRED[np.minimum(np.searchsorted(np.cumsum(target), u), N - 1)]
        w2_total += np.mean((qf - qg) ** 2)
    # Looser: the quantile form treats both densities as point masses on the
    # samples, the loss interpolates the cumulative target between samples;
    # the two differ by terms of the order of one sample (4 ms).
    got = OTMFLoss(dt=DT, order=1, reduction="sum")(_t(syn), _t(obs))
    assert float(got) == pytest.approx(w1_total, rel=3e-2)
    got = OTMFLoss(dt=DT, order=2, reduction="sum")(_t(syn), _t(obs))
    assert float(got) == pytest.approx(w2_total, rel=3e-2)


def test_otmf_default_is_zero_for_identical_traces():
    """Sun & Alkhalifah (2019b), text after eq. 20: zero misfit when the data match."""
    _, obs = _pair()
    for order in (1, 2):
        got = OTMFLoss(dt=DT, order=order, reduction="sum")(_t(obs), _t(obs))
        assert abs(float(got)) < 1e-12
    # eq. 20 (exact delta) leaves a residual for the same traces
    got = OTMFLoss(dt=DT, target="delta", reduction="sum")(_t(obs), _t(obs))
    assert float(got) > 1e-5


def test_otmf_gaussian_target_is_sun_alkhalifah_eq11_with_a_gaussian():
    """Sun & Alkhalifah (2019b), eq. 11 with a Gaussian of small standard deviation."""
    syn, obs = _pair()
    sigma = 0.012
    g = np.exp(-0.5 * (_LAG_CENTRED / sigma) ** 2)
    g /= g.sum()
    total = 0.0
    for k in range(syn.shape[1]):
        w, _ = _eq8(syn[:, k], obs[:, k])
        total += _eq11(w ** 2 / np.sum(w ** 2), g)
    got = OTMFLoss(dt=DT, target="gaussian", sigma=sigma,
                   reduction="sum")(_t(syn), _t(obs))
    # Looser: beyond about 8 sigma the Gaussian is below the round-off of its
    # running sum, so the lag that the last filter samples (cumulative sum
    # equal to one) are sent to depends on the order of the additions.
    assert float(got) == pytest.approx(_SPAN ** 2 * total, rel=1e-5)


def test_otmf_delta_target_is_sun_alkhalifah_eq8_eq10_eq20():
    """Sun & Alkhalifah (2019b), eq. 20 with the filter of eq. 8 (10 % of the peak)."""
    syn, obs = _pair()
    total = sum(_eq20(_eq8(syn[:, k], obs[:, k])[0]) for k in range(syn.shape[1]))
    got = OTMFLoss(dt=DT, target="delta", reduction="sum")(_t(syn), _t(obs))
    assert float(got) == pytest.approx(_SPAN ** 2 * total, rel=1e-10)


_RETAINED = dict(direction="syn", target="delta")


def test_otmf_syn_delta_is_lag_span_squared_times_sun_alkhalifah_eq20():
    """Sun & Alkhalifah (2019b), eqs. 10 and 20, filter divided by the synthetic."""
    syn, obs = _pair()
    eps = 1e-4
    per_trace = [_eq20(_spectral_filter(syn[:, k], obs[:, k], eps * _peak_power(syn[:, k])))
                 for k in range(syn.shape[1])]
    got = OTMFLoss(dt=DT, epsilon=eps, reduction="sum", **_RETAINED)(_t(syn), _t(obs))
    assert float(got) == pytest.approx(_SPAN ** 2 * np.sum(per_trace), rel=1e-10)
    got = OTMFLoss(dt=DT, epsilon=eps, **_RETAINED)(_t(syn), _t(obs))
    assert float(got) == pytest.approx(_SPAN ** 2 * np.mean(per_trace), rel=1e-10)


def test_otmf_syn_delta_is_twice_awi_spectral_syn():
    """Sun & Alkhalifah (2019b), eqs. 19-20: eq. 20 is the AWI functional without the 1/2."""
    syn, obs = _pair()
    for eps in (1e-4, 1e-2):
        for red in ("sum", "mean"):
            otmf = OTMFLoss(dt=DT, epsilon=eps, reduction=red, **_RETAINED)(_t(syn), _t(obs))
            awi = AWILoss(dt=DT, epsilon=eps, direction="syn", solver="spectral",
                          reduction=red)(_t(syn), _t(obs))
            assert float(otmf) == pytest.approx(2 * float(awi), rel=1e-12)


def test_otmf_delta_target_is_wasserstein_distance_to_delta_at_zero_lag():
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
    kw = dict(dt=DT, epsilon=1e-4, reduction="sum", **_RETAINED)
    got = OTMFLoss(order=1, **kw)(_t(syn), _t(obs))
    assert float(got) == pytest.approx(w1_total, rel=1e-10)
    # Looser: the integral over u is a quadrature of a step function.
    got = OTMFLoss(order=2, **kw)(_t(syn), _t(obs))
    assert float(got) == pytest.approx(w2_total, rel=1e-3)


@pytest.mark.parametrize("positive", ["abs", "linear", "linear_auto", "exp"])
def test_otmf_positive_options_match_docstring_formula(positive):
    """J = sum tau^2 g(w) / sum g(w) with g = |w|, w + c or exp(w) (delta target)."""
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
    got = OTMFLoss(dt=DT, epsilon=1e-4, reduction="sum", **_RETAINED, **kwargs)(
        _t(syn), _t(obs))
    assert float(got) == pytest.approx(expected.sum(), rel=1e-10)


@pytest.mark.parametrize("positive", ["abs", "linear", "exp"])
def test_otmf_positive_options_with_bandlimited_target(positive):
    """Eq. 11 with g applied to the filter and to the target of eq. 13; zero when equal."""
    syn, obs = _pair()
    filt = [_eq8(syn[:, k], obs[:, k]) for k in range(syn.shape[1])]
    c = max(np.abs(w).max() for w, _ in filt) + 1e-6          # batch constant
    g = {"abs": np.abs, "linear": lambda x: x + c, "exp": np.exp}[positive]
    total = 0.0
    for w, delta in filt:
        total += _eq11(g(w) / g(w).sum(), g(delta) / g(delta).sum())
    got = OTMFLoss(dt=DT, positive=positive, reduction="sum")(_t(syn), _t(obs))
    assert float(got) == pytest.approx(_SPAN ** 2 * total, rel=1e-9)
    got = OTMFLoss(dt=DT, positive=positive, reduction="sum")(_t(obs), _t(obs))
    assert abs(float(got)) < 1e-12
