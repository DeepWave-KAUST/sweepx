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

import bisect
import math
from fractions import Fraction

import numpy as np
import pytest
import scipy.stats
import torch

from sweepx.loss import AMFLoss, AWILoss, DampedDeconvolutionLoss, DeconvolutionLoss, OTMFLoss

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


# ------------------------------------------------- Damped deconvolution

def _choi_eq1_to_5(s, o, dt, alpha, f_max, eps):
    """Choi & Alkhalifah (2018), eqs. 1-5, with w(t) = |t|; returns (E, f, keep, D, m)."""
    nt = s.size
    t = np.arange(nt) * dt
    damp = np.exp(-alpha * t)                                     # eq. 1
    m = min(int(np.floor(f_max * nt * dt + 1e-9)), nt // 2)
    U = np.fft.rfft(s * damp)[: m + 1]                            # eq. 2
    D = np.fft.rfft(o * damp)[: m + 1]
    keep = np.abs(D) >= eps * np.abs(D).max()
    F = np.where(keep, U / np.where(keep, D, 1.0), 1.0)           # eq. 3
    f = np.fft.irfft(F, 2 * m)                                    # eq. 4
    step = nt * dt / (2 * m)
    j = np.arange(2 * m)
    lag = np.where(j < m, j, j - 2 * m) * step
    return 0.5 * np.sum((f * np.abs(lag)) ** 2), f, keep, D, m, lag   # eq. 5


@pytest.mark.parametrize("alpha, f_max, eps", [(4.0, 40.0, 0.1), (0.0, 60.0, 0.01), (8.0, 25.0, 0.3)])
def test_damped_deconvolution_is_choi_alkhalifah_eq1_to_eq5(alpha, f_max, eps):
    syn, obs = _pair()
    expected = [_choi_eq1_to_5(syn[:, k], obs[:, k], DT, alpha, f_max, eps)[0]
                for k in range(syn.shape[1])]
    got = DampedDeconvolutionLoss(dt=DT, alpha=alpha, f_max=f_max, epsilon=eps,
                                  reduction="none")(_t(syn), _t(obs))
    np.testing.assert_allclose(got.numpy().ravel(), expected, rtol=1e-10)


def test_damped_deconvolution_filter_is_choi_alkhalifah_eq4():
    syn, obs = _pair()
    f_got, lag_got = DampedDeconvolutionLoss(dt=DT, f_max=40.0).filter(_t(syn), _t(obs))
    for k in range(syn.shape[1]):
        _, f, _, _, _, lag = _choi_eq1_to_5(syn[:, k], obs[:, k], DT, 4.0, 40.0, 0.1)
        np.testing.assert_allclose(f_got[k].numpy(), f, rtol=0, atol=1e-12 * np.abs(f).max())
    np.testing.assert_allclose(lag_got.numpy(), lag, rtol=1e-12)


def test_damped_deconvolution_is_zero_for_identical_traces():
    """eq. 3 gives 1 at every frequency, f is an impulse at t = 0, and w(0) = 0."""
    _, obs = _pair()
    got = DampedDeconvolutionLoss(dt=DT, f_max=40.0, reduction="sum")(_t(obs), _t(obs))
    assert abs(float(got)) < 1e-25


@pytest.mark.parametrize("f_max", [40.0, 55.0])
def test_damped_deconvolution_gradient_is_choi_alkhalifah_eq7(f_max):
    """Adjoint source of eq. 7, zero-padded to the Nyquist frequency, with the
    bins below the threshold set to zero and the bin at omega_M counted once;
    the gradient is nt / (2M) times it."""
    syn, obs = _pair()
    alpha, eps = 4.0, 0.1
    x = _t(syn).requires_grad_(True)
    DampedDeconvolutionLoss(dt=DT, alpha=alpha, f_max=f_max, epsilon=eps,
                            reduction="sum")(x, _t(obs)).backward()
    t = np.arange(NT) * DT
    for k in range(syn.shape[1]):
        _, f, keep, D, m, lag = _choi_eq1_to_5(syn[:, k], obs[:, k], DT, alpha, f_max, eps)
        G = np.fft.rfft(lag ** 2 * f)                             # FFT[w^2 f]
        R = np.zeros(NT // 2 + 1, complex)
        R[: m + 1] = np.where(keep, G / np.conj(np.where(keep, D, 1.0)), 0.0)
        if m < NT // 2:
            R[m] *= 0.5
        r = np.fft.irfft(R, NT) * np.exp(-alpha * t)              # eq. 7
        np.testing.assert_allclose(x.grad[0, :, k, 0].numpy(), NT / (2 * m) * r,
                                   rtol=1e-9, atol=1e-12 * np.abs(r).max())


def test_damped_deconvolution_rejects_a_band_without_bins():
    syn, obs = _pair()
    with pytest.raises(ValueError, match="keeps no bin"):
        DampedDeconvolutionLoss(dt=DT, f_max=1.0)(_t(syn), _t(obs))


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
    linear interpolation between samples (text after eq. 3).  The cumulative
    sums of eq. 12 are formed in exact rational arithmetic on the normalised
    densities, so that both end at exactly one: in floating point the running
    sum of a narrow Gaussian reaches one up to round-off about 8 sigma from
    its centre, and the lag that a level of one is sent to would depend on
    the order of the additions.
    """
    t = np.arange(N) / N

    def cdf(p):
        p = [Fraction(float(x)) for x in p]
        total, acc, out = sum(p), Fraction(0), []
        for x in p:
            acc += x / total
            out.append(acc)
        return out

    Wc, Dc = cdf(w_tilde), cdf(target)                                 # eq. 12
    total = 0.0
    for i in range(N):
        y = Wc[i]
        j = bisect.bisect_left(Dc, y)        # first j with Dc[j] >= y; j < N
        lo = Dc[j - 1] if j > 0 else Fraction(0)
        frac = float((y - lo) / (Dc[j] - lo)) if Dc[j] > lo else 0.0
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
    assert float(got) == pytest.approx(_SPAN ** 2 * total, rel=1e-10)


def test_otmf_delta_target_is_sun_alkhalifah_eq8_eq10_eq20():
    """Sun & Alkhalifah (2019b), eq. 20 with the filter of eq. 8 (10 % of the peak)."""
    syn, obs = _pair()
    total = sum(_eq20(_eq8(syn[:, k], obs[:, k])[0]) for k in range(syn.shape[1]))
    got = OTMFLoss(dt=DT, target="delta", reduction="sum")(_t(syn), _t(obs))
    assert float(got) == pytest.approx(_SPAN ** 2 * total, rel=1e-10)


def _gaussian_target(sigma):
    g = np.exp(-0.5 * (_LAG_CENTRED / sigma) ** 2)
    return g / g.sum()


def _sotmf_eq7(syn, obs, l, sigma):
    """Sun & Alkhalifah (2019c), eq. 7 on the unit interval for (nt, nr) gathers:
    sum_i W2^2(w_i, delta) + l W2^2(w_i, w_{i+1}), delta a narrow Gaussian."""
    wt = []
    for k in range(syn.shape[1]):
        w, _ = _eq8(syn[:, k], obs[:, k])
        wt.append(w ** 2 / np.sum(w ** 2))                            # eq. 2 (2019b eq. 10)
    g = _gaussian_target(sigma)
    focus = sum(_eq11(w, g) for w in wt)                              # eq. 3
    coherence = sum(_eq11(wt[k], wt[k + 1]) for k in range(len(wt) - 1))   # eq. 6
    return focus + l * coherence


def test_stereo_otmf_is_sun_alkhalifah_2019c_eq7():
    """Sun & Alkhalifah (2019c), eq. 7, with the Gaussian approximation of the delta."""
    syn, obs = _pair()
    sigma, l = 0.012, 0.7
    got = OTMFLoss(dt=DT, target="gaussian", sigma=sigma, stereo=l,
                   reduction="sum")(_t(syn), _t(obs))
    assert float(got) == pytest.approx(_SPAN ** 2 * _sotmf_eq7(syn, obs, l, sigma), rel=1e-10)
    plain = OTMFLoss(dt=DT, target="gaussian", sigma=sigma, reduction="sum")(_t(syn), _t(obs))
    assert float(got) > float(plain)


def test_stereo_otmf_pairs_receivers_of_one_shot_and_component_and_skips_masked_traces():
    """The neighbours x_{i+1} of eq. 6 are the next receivers of the same shot and component."""
    syn, obs = _pair()
    sigma, l = 0.012, 0.5
    s4 = np.stack([syn, syn[:, ::-1]], 0)[..., None].repeat(2, axis=-1)   # (2, nt, 3, 2)
    o4 = np.stack([obs, obs[:, ::-1]], 0)[..., None].repeat(2, axis=-1)
    s4[..., 1] *= 1.5                                                     # second component
    want = 0.0
    for shot in range(2):
        for comp in range(2):
            want += _sotmf_eq7(s4[shot, :, :, comp], o4[shot, :, :, comp], l, sigma)
    loss = OTMFLoss(dt=DT, target="gaussian", sigma=sigma, stereo=l, reduction="sum")
    got = loss(torch.tensor(s4), torch.tensor(o4))
    assert float(got) == pytest.approx(_SPAN ** 2 * want, rel=1e-10)
    # Masking the middle receiver of every line removes it and both of its pairs.
    mask = torch.ones(1, 1, 3, 1, dtype=torch.float64)
    mask[0, 0, 1, 0] = 0.0
    loss = OTMFLoss(dt=DT, target="gaussian", sigma=sigma, stereo=l, reduction="sum", mask=mask)
    got = loss(torch.tensor(s4), torch.tensor(o4))
    g = _gaussian_target(sigma)
    want = 0.0
    for shot in range(2):
        for comp in range(2):
            for k in (0, 2):
                w, _ = _eq8(s4[shot, :, k, comp], o4[shot, :, k, comp])
                want += _eq11(w ** 2 / np.sum(w ** 2), g)
    assert float(got) == pytest.approx(_SPAN ** 2 * want, rel=1e-10)


def test_stereo_otmf_rejects_a_negative_weight():
    with pytest.raises(ValueError):
        OTMFLoss(dt=DT, stereo=-1.0)


# --------------------------------------------------------------------- AMF

def _triangle_matrix(n, r):
    """Triangle smoother of radius r (weights (r-|k|)/r^2), even reflection."""
    h = np.zeros((n, n))
    for i in range(n):
        for k in range(-(r - 1), r):
            j = i + k
            while j < 0 or j >= n:
                j = -1 - j if j < 0 else 2 * n - 1 - j
            h[i, j] += (r - abs(k)) / r ** 2
    return h


def _amf_system(pred, meas, gamma, radius, radius_gamma):
    """Zhu & Fomel (2016), eq. 4 with dense matrices, as the authors' program sets it up.

    D is made of the measured trace at t / gamma (linear interpolation, zero
    after the last sample); H is triangle smoothing along t and gamma;
    lambda^2 is the mean of d(t / gamma)^2.  Returns D, H and
    M = H^T (D^T D - lambda^2 I) H + lambda^2 I, so that f = H M^{-1} H^T D^T p.
    """
    nt, m = pred.size, gamma.size
    t = np.arange(nt + 1.0)
    padded = np.concatenate([meas, [0.0]])
    stretched = np.stack([np.interp(t[:-1] / g, t, padded, right=0.0) for g in gamma])
    dmat = np.hstack([np.diag(row) for row in stretched])            # (D f)(t) = sum_g d(t/g) f(g, t)
    h = np.kron(_triangle_matrix(m, radius_gamma), _triangle_matrix(nt, radius))
    lam2 = np.mean(stretched ** 2)
    eye = np.eye(m * nt)
    return dmat, h, h.T @ (dmat.T @ dmat - lam2 * eye) @ h + lam2 * eye


def _krylov(mmat, b, k):
    """Minimiser of x^T M x / 2 - b^T x over span{b, Mb, ..., M^(k-1) b}: the
    k-th conjugate-gradient iterate from x = 0 (Fletcher & Reeves 1964)."""
    basis = np.zeros((b.size, k))
    q = b / np.linalg.norm(b)
    for i in range(k):
        for _ in range(2):                                           # reorthogonalise
            q = q - basis[:, :i] @ (basis[:, :i].T @ q)
        basis[:, i] = q / np.linalg.norm(q)
        q = mmat @ basis[:, i]
    return basis @ np.linalg.solve(basis.T @ mmat @ basis, basis.T @ b)


def _sflpf_iterations(mmat, b, n_iter, tol):
    """Iterations after which the stopping rule of the authors' program ends:
    the first k with |r_k|^2 < tol |r_0|^2 or |r_k|^2 < tol |r_(k-1)|^2."""
    r = [b @ b]
    for k in range(1, n_iter + 1):
        res = b - mmat @ _krylov(mmat, b, k)
        r.append(res @ res)
        if r[k] < tol * r[0] or r[k] < tol * r[k - 1]:
            return k
    return n_iter


def _eq6(f, gamma):
    w = np.repeat(gamma - 1.0, f.size // gamma.size)
    return 0.5 * np.sum((w * f) ** 2) / np.sum(f ** 2), w


_AMF_NT = 40
_AMF_GAMMA = dict(gamma_min=0.85, gamma_max=1.15)


def _amf_pair():
    syn, obs = _pair()
    return syn[:_AMF_NT], obs[:_AMF_NT]


@pytest.mark.parametrize("radius,radius_gamma,n_gamma,n_iter",
                         [(1, 1, 7, 1), (1, 1, 7, 6), (3, 1, 7, 1), (3, 1, 7, 4), (4, 2, 5, 9)])
def test_amf_is_zhu_fomel_eq4_after_n_iter_conjugate_gradient_steps(
        radius, radius_gamma, n_gamma, n_iter):
    """Eq. 4 by n_iter conjugate-gradient steps from zero, and eq. 6.  Without
    smoothing (radius 1) the iterations run on traces of nt samples."""
    syn, obs = _amf_pair()
    loss = AMFLoss(dt=DT, n_gamma=n_gamma, radius=radius, radius_gamma=radius_gamma,
                   n_iter=n_iter, tol=0.0, reduction="none", **_AMF_GAMMA)
    gamma = loss.gamma(dtype=torch.float64).numpy()
    f_got = loss.filter(_t(syn), _t(obs)).numpy()
    j_got = loss(_t(syn), _t(obs)).numpy()
    for k in range(syn.shape[1]):
        dmat, h, mmat = _amf_system(syn[:, k], obs[:, k], gamma, radius, radius_gamma)
        f = h @ _krylov(mmat, h.T @ dmat.T @ syn[:, k], n_iter)
        np.testing.assert_allclose(f_got[k].reshape(-1), f, rtol=0, atol=1e-9 * np.abs(f).max())
        assert j_got[k] == pytest.approx(_eq6(f, gamma)[0], rel=1e-9)


@pytest.mark.parametrize("radius", [1, 3])
def test_amf_stops_with_the_rule_of_the_authors_program(radius):
    """A trace stops after the first step whose squared residual is below tol times
    the first one or tol times the previous one."""
    syn, obs = _amf_pair()
    loss = AMFLoss(dt=DT, n_gamma=7, radius=radius, n_iter=30, tol=4e-5, **_AMF_GAMMA)
    gamma = loss.gamma(dtype=torch.float64).numpy()
    f_got = loss.filter(_t(syn), _t(obs)).numpy()
    steps = []
    for k in range(syn.shape[1]):
        dmat, h, mmat = _amf_system(syn[:, k], obs[:, k], gamma, radius, 1)
        b = h.T @ dmat.T @ syn[:, k]
        steps.append(_sflpf_iterations(mmat, b, 30, 4e-5))
        # Looser than above: after about ten steps the rounding of the
        # iteration and of the dense projection differ by about 1e-8.
        err = [np.abs(f_got[k].reshape(-1) - h @ _krylov(mmat, b, steps[-1] + i)).max()
               for i in (-1, 0, 1)]
        scale = np.abs(f_got[k]).max()
        assert err[1] < 1e-6 * scale and min(err[0], err[2]) > 1e-4 * scale, err
    assert max(steps) < 30 and len(set(steps)) > 1, steps


@pytest.mark.parametrize("radius,radius_gamma,n_gamma", [(3, 1, 7), (4, 2, 5)])
def test_amf_converged_is_zhu_fomel_eq3(radius, radius_gamma, n_gamma):
    """Many iterations and a small tol: the solution of eq. 3 itself."""
    syn, obs = _amf_pair()
    loss = AMFLoss(dt=DT, n_gamma=n_gamma, radius=radius, radius_gamma=radius_gamma,
                   n_iter=2000, tol=1e-26, reduction="none", **_AMF_GAMMA)
    gamma = loss.gamma(dtype=torch.float64).numpy()
    f_got = loss.filter(_t(syn), _t(obs)).numpy()
    for k in range(syn.shape[1]):
        dmat, h, _ = _amf_system(syn[:, k], obs[:, k], gamma, radius, radius_gamma)
        s = h @ h.T
        lam2 = np.sum(dmat ** 2) / dmat.shape[1]                     # mean of d(t/g)^2
        eye = np.eye(s.shape[0])
        f = np.linalg.solve(s @ (dmat.T @ dmat - lam2 * eye) + lam2 * eye,
                            s @ dmat.T @ syn[:, k])                  # eq. 3, S = H H^T
        np.testing.assert_allclose(f_got[k].reshape(-1), f, rtol=0, atol=1e-9 * np.abs(f).max())


@pytest.mark.parametrize("n_iter,tol", [(2000, 1e-26), (3, 0.0)])
def test_amf_paper_gradient_is_zhu_fomel_eq7_eq8(n_iter, tol):
    """Eqs. 7-8: dJ/dp = D H M^{-1} H^T (w^T w f - 2 J f) / f^T f, with M^{-1}
    applied by the same conjugate-gradient iterations as the filter."""
    syn, obs = _amf_pair()
    loss = AMFLoss(dt=DT, n_gamma=7, radius=3, radius_gamma=2, n_iter=n_iter, tol=tol,
                   gradient="paper", reduction="sum", **_AMF_GAMMA)
    gamma = loss.gamma(dtype=torch.float64).numpy()
    s = _t(syn).requires_grad_(True)
    (grad,) = torch.autograd.grad(loss(s, _t(obs)), s)
    for k in range(syn.shape[1]):
        dmat, h, mmat = _amf_system(syn[:, k], obs[:, k], gamma, 3, 2)
        if tol == 0.0:
            def solve(b):
                return _krylov(mmat, b, n_iter)
        else:
            def solve(b):
                return np.linalg.solve(mmat, b)
        f = h @ solve(h.T @ dmat.T @ syn[:, k])
        j, w = _eq6(f, gamma)
        want = dmat @ h @ solve(h.T @ ((w * w * f - 2.0 * j * f) / (f @ f)))   # eqs. 7-8
        np.testing.assert_allclose(grad[0, :, k, 0].numpy(), want, rtol=0,
                                   atol=1e-9 * np.abs(want).max())


def test_amf_paper_gradient_is_not_the_derivative_of_the_early_stopped_value():
    """The early-stopped filter is not linear in p, so eqs. 7-8 differ from the
    derivative of the returned value; gradient="exact" is that derivative."""
    syn, obs = _amf_pair()
    kw = dict(dt=DT, n_gamma=7, radius=3, n_iter=3, tol=0.0, reduction="sum", **_AMF_GAMMA)
    grads = {}
    for kind in ("paper", "exact"):
        s = _t(syn).requires_grad_(True)
        (grads[kind],) = torch.autograd.grad(AMFLoss(gradient=kind, **kw)(s, _t(obs)), s)
    v = torch.randn(_t(syn).shape, dtype=torch.float64, generator=torch.Generator().manual_seed(1))
    loss = AMFLoss(**kw)
    h = 1e-6
    with torch.no_grad():
        fd = float(loss(_t(syn) + h * v, _t(obs)) - loss(_t(syn) - h * v, _t(obs))) / (2 * h)
    assert float((grads["exact"] * v).sum()) == pytest.approx(fd, rel=1e-6)
    assert float((grads["paper"] * v).sum()) != pytest.approx(fd, rel=1e-2)


def test_amf_default_gradient_is_the_derivative_of_the_value():
    """Default settings (no smoothing, stopping rule of the authors' program,
    gradient="exact") on 300-sample traces: the traces stop after 7 to 22
    iterations and the gradient matches central differences.  Larger steps
    can move the stop of a trace by one iteration, where J jumps (by about
    1e-4 of J here)."""
    t = np.arange(300) * 0.004

    def ricker(t0):
        a = (np.pi * 15.0 * (t - t0)) ** 2
        return (1 - 2 * a) * np.exp(-a)

    obs = np.stack([ricker(0.5) + 0.5 * ricker(0.8) for _ in range(12)], -1)
    syn = np.stack([ricker(0.5 + 0.004 * k) + 0.5 * ricker(0.8 + 0.006 * k)
                    for k in range(12)], -1)
    loss = AMFLoss(dt=0.004, reduction="sum")
    s = _t(syn).requires_grad_(True)
    (grad,) = torch.autograd.grad(loss(s, _t(obs)), s)
    v = torch.randn(s.shape, dtype=torch.float64, generator=torch.Generator().manual_seed(0))
    ad = float((grad * v).sum())
    errs = []
    with torch.no_grad():
        for h in (1e-6, 1e-7, 1e-8):
            fd = float(loss(_t(syn) + h * v, _t(obs)) - loss(_t(syn) - h * v, _t(obs))) / (2 * h)
            errs.append(abs(fd - ad) / abs(ad))
    assert min(errs) < 1e-5, errs


def test_amf_matches_the_authors_program_on_the_paper_figure_4():
    """Zhu & Fomel (2016), Fig. 4 at dA = 0: values of J from Madagascar sflpf
    (niter=500, no smoothing, gamma 0.7-1.3 in 101 values, data stretched with
    sfiwarp) and eq. 6, single precision."""
    dts = [-0.9, -0.6, -0.3, 0.0, 0.3, 0.6, 0.9]
    sflpf = [0.03498792, 0.02520033, 0.01225352, 0.00912583, 0.01202002, 0.01854955,
             0.02615914]
    t = np.arange(700) * 0.01

    def signal(shift):                                               # eq. 9, f0 = 3 Hz
        return np.exp(-2 * (t - 3.5 - shift) ** 2) * np.cos(2 * 3.14 * 3 * (t - 3.5 - shift))

    syn = np.stack([signal(d) for d in dts], -1)
    obs = np.repeat(signal(0.0)[:, None], len(dts), 1)
    loss = AMFLoss(dt=0.01, gamma_min=0.7, gamma_max=1.3, n_gamma=101, radius=1,
                   n_iter=500, tol=1e-6, gradient="exact", reduction="none")
    got = loss(_t(syn), _t(obs)).numpy()
    np.testing.assert_allclose(got, sflpf, rtol=0, atol=1e-4 * max(sflpf))


def test_amf_is_invariant_to_the_amplitude_of_either_trace():
    """f scales with p and with 1/d and the stopping rule uses ratios, so J (eq. 5)
    does not change.  Powers of two scale the arithmetic exactly; other factors
    change the rounding, which can move the stop of a trace by one iteration and
    J by about 1e-3 here."""
    syn, obs = _amf_pair()
    for kw in ({}, {"radius": 3, "radius_gamma": 2}):
        loss = AMFLoss(dt=DT, n_gamma=11, reduction="sum", **kw)
        ref = float(loss(_t(syn), _t(obs)))
        assert float(loss(_t(4.0 * syn), _t(0.125 * obs))) == pytest.approx(ref, rel=1e-12)


def test_amf_checks_its_arguments():
    for kw in ({"gamma_min": 1.2}, {"gamma_min": 0.0}, {"n_gamma": 1}, {"radius": 0},
               {"radius_gamma": 1.5}, {"tol": -1e-6}, {"tol": 1.0}, {"n_iter": 0},
               {"dt": 0.0}, {"gradient": "adjoint"}, {"gradient": "paper"}):
        with pytest.raises(ValueError):
            AMFLoss(**kw)
    AMFLoss(radius=3, gradient="paper")
    AMFLoss(radius_gamma=2, gradient="paper")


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
