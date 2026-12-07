"""Optimal-transport and alignment losses checked against the cited equations.

Each test evaluates the equation of the cited paper by hand (numpy / scipy)
on a small float64 gather and compares with the loss, applying only the
constant factors and options listed under "Differences from the paper" in
the docstring of the loss.
"""
from __future__ import annotations

import math

import numpy as np
import pytest
import scipy.optimize
import scipy.stats
import torch

from sweepx.loss import (
    GSOTLoss,
    JensenShannonLoss,
    SinkhornLoss,
    SoftDTWLoss,
    Wasserstein1Loss,
    Wasserstein2Loss,
)

DT = 0.004


def _ricker(t0, f, nt, dt=DT):
    t = np.arange(nt) * dt
    a = (math.pi * f * (t - t0)) ** 2
    return (1 - 2 * a) * np.exp(-a)


def _pair(nt, dt=DT):
    """Two traces, shape (nt, 2); syn and obs differ in shift and amplitude."""
    T = (nt - 1) * dt
    f = 2.5 / T
    obs = np.stack([_ricker(0.40 * T, f, nt, dt) + 0.5 * _ricker(0.70 * T, 0.7 * f, nt, dt),
                    _ricker(0.50 * T, f, nt, dt)], -1)
    syn = np.stack([0.8 * _ricker(0.45 * T, f, nt, dt) + 0.5 * _ricker(0.75 * T, 0.7 * f, nt, dt),
                    1.3 * _ricker(0.42 * T, f, nt, dt)], -1)
    return syn, obs


def _t(x):
    return torch.tensor(x)[None, :, :, None]


def _yang_eq27(d, c):
    # Yang et al. 2018, eq. 27: P(d) = (d + c) / <d + c>
    return (d + c) / np.sum(d + c)


# --------------------------------------------------------------------------
# Wasserstein-1
# --------------------------------------------------------------------------

def test_w1_is_trapezoid_of_cdf_difference_on_yang_eq27_densities():
    """int |F - G| dt (trapezoid) on the densities of Yang et al. 2018, eq. 27."""
    nt, c = 64, 1.5
    syn, obs = _pair(nt)
    expected = []
    for k in range(syn.shape[1]):
        F = np.cumsum(_yang_eq27(syn[:, k], c))
        G = np.cumsum(_yang_eq27(obs[:, k], c))
        a = np.abs(F - G)
        expected.append(DT * (a.sum() - 0.5 * a[0] - 0.5 * a[-1]))
    got = Wasserstein1Loss(positive="linear", c=c, dt=DT, reduction="none")(_t(syn), _t(obs))
    np.testing.assert_allclose(got.numpy().ravel(), expected, rtol=1e-10)


def test_w1_is_exact_discrete_w1_minus_half_dt_first_sample():
    """Exact W1 between the two discrete distributions (scipy) minus
    dt/2 |p_0 - q_0|, the end correction stated in the docstring."""
    nt, c = 64, 1.5
    syn, obs = _pair(nt)
    t = np.arange(nt) * DT
    expected = []
    for k in range(syn.shape[1]):
        p, q = _yang_eq27(syn[:, k], c), _yang_eq27(obs[:, k], c)
        w1 = scipy.stats.wasserstein_distance(t, t, p, q)
        expected.append(w1 - 0.5 * DT * abs(p[0] - q[0]))
    got = Wasserstein1Loss(positive="linear", c=c, dt=DT, reduction="none")(_t(syn), _t(obs))
    np.testing.assert_allclose(got.numpy().ravel(), expected, rtol=1e-10)


def test_w1_plus_end_correction_is_metivier2016_eq5_dual_in_1d():
    """Métivier et al. 2016, eqs. 5-6, in 1-D: max of phi.(p - q) over the
    1-Lipschitz phi, solved as a linear programme."""
    nt, c = 32, 1.5
    syn, obs = _pair(nt)
    p, q = _yang_eq27(syn[:, 0], c), _yang_eq27(obs[:, 0], c)
    # On a 1-D grid the Lipschitz condition of eq. 6 only needs neighbours:
    # |phi_{i+1} - phi_i| <= dt.
    D = np.zeros((nt - 1, nt))
    D[np.arange(nt - 1), np.arange(nt - 1)] = -1.0
    D[np.arange(nt - 1), np.arange(1, nt)] = 1.0
    res = scipy.optimize.linprog(
        -(p - q), A_ub=np.vstack([D, -D]), b_ub=np.full(2 * (nt - 1), DT),
        A_eq=np.eye(1, nt), b_eq=[0.0], bounds=(None, None), method="highs")
    assert res.status == 0
    dual = -res.fun
    got = Wasserstein1Loss(positive="linear", c=c, dt=DT, reduction="none")(
        _t(syn), _t(obs)).numpy().ravel()[0]
    # The LP solver is accurate to about 1e-9 relative.
    assert got + 0.5 * DT * abs(p[0] - q[0]) == pytest.approx(dual, rel=1e-7)


# --------------------------------------------------------------------------
# Wasserstein-2
# --------------------------------------------------------------------------

def _quantile(F, dt, z):
    """F^{-1}(z) for F given at t_k = k dt and zero at t_0 - dt, linear
    between samples (docstring of the loss; Yang et al. 2018, section 3.2.1)."""
    F = np.concatenate([[0.0], F])
    k = np.clip(np.searchsorted(F, z, side="right"), 1, len(F) - 1)
    return (k - 2) * dt + (z - F[k - 1]) / (F[k] - F[k - 1]) * dt


def test_w2_is_half_engquist2016_eq13_by_midpoint_rule():
    """1/2 of int_0^1 |F^-1(z) - G^-1(z)|^2 dz (Engquist et al. 2016, eq. 13)
    by the midpoint rule, on the densities of Yang et al. 2018, eq. 27."""
    nt, c, M = 64, 1.5, 200
    syn, obs = _pair(nt)
    z = (np.arange(M) + 0.5) / M
    expected = []
    for k in range(syn.shape[1]):
        F = np.cumsum(_yang_eq27(syn[:, k], c))
        G = np.cumsum(_yang_eq27(obs[:, k], c))
        eq13 = np.mean((_quantile(F, DT, z) - _quantile(G, DT, z)) ** 2)
        expected.append(0.5 * eq13)
    got = Wasserstein2Loss(positive="linear", c=c, dt=DT, n_quantiles=M,
                           reduction="none")(_t(syn), _t(obs))
    np.testing.assert_allclose(got.numpy().ravel(), expected, rtol=1e-10)


def test_w2_of_shifted_density_is_half_shift_squared():
    """Engquist & Froese 2014, eq. 1.1 / Yang et al. 2018, eq. 7: for
    g(t) = f(t - s) the optimal map is the shift, so W2^2 = s^2."""
    nt, dt = 128, DT
    t = np.arange(nt) * dt
    shift = 20 * dt

    def gauss(t0):
        return np.exp(-0.5 * ((t - t0) / (6 * dt)) ** 2)

    syn, obs = gauss(40 * dt)[:, None], gauss(40 * dt + shift)[:, None]
    got = Wasserstein2Loss(positive="linear", c=0.0, dt=dt, n_quantiles=4096,
                           reduction="sum")(_t(syn), _t(obs))
    # The two traces are the same samples moved by a whole number of samples,
    # so the interpolated quantile functions differ by the shift except in
    # the far tails, where the density is below 1e-9 of its peak.
    assert float(got) == pytest.approx(0.5 * shift ** 2, rel=1e-6)


def test_w2_is_finite_and_exact_when_samples_next_to_the_first_are_zero():
    """A trace whose first sample has mass and whose second is zero: every
    quantile stays inside the record.  Two unit boxes four samples apart on
    non-negative traces give 1/2 * 4^2."""
    syn = np.array([1.0, 0, 0, 0, 0, 0, 0, 0])[:, None]
    obs = np.array([0, 0, 0, 0, 1.0, 0, 0, 0])[:, None]
    got = Wasserstein2Loss(positive="abs", dt=1.0, n_quantiles=64,
                           reduction="sum")(_t(syn), _t(obs))
    assert float(got) == pytest.approx(8.0, rel=1e-12)


# --------------------------------------------------------------------------
# Sinkhorn
# --------------------------------------------------------------------------

def _cuturi_plan(p, q, C, eps, n_iter=20000):
    """Cuturi 2013, algorithm 1: scaling iterations on K = exp(-lambda M),
    lambda = 1/eps; returns the plan diag(u) K diag(v)."""
    K = np.exp(-C / eps)
    u = np.ones_like(p)
    for _ in range(n_iter):
        v = q / (K.T @ u)
        u_new = p / (K @ v)
        if np.max(np.abs(u_new - u) / u_new) < 1e-15:
            u = u_new
            break
        u = u_new
    v = q / (K.T @ u)
    return u[:, None] * K * v[None, :]


def _feydy_eq1(p, q, C, eps):
    # Feydy et al. 2019, eq. 1: <C, pi> + eps KL(pi | p x q)
    P = _cuturi_plan(p, q, C, eps)
    return np.sum(P * C) + eps * np.sum(P * np.log(P / np.outer(p, q)))


def _sinkhorn_setup(nt=32, c=1.5):
    syn, obs = _pair(nt)
    t = np.arange(nt) / (nt - 1)
    C = (t[:, None] - t[None, :]) ** 2
    duration2 = ((nt - 1) * DT) ** 2
    return syn, obs, C, duration2, c


def test_sinkhorn_not_debiased_is_entropic_ot_with_cuturi_eq2_plan():
    """<C, P> + eps sum P (log P - 1) at the plan of Cuturi 2013, eq. 2,
    which is Feydy et al. 2019, eq. 1, minus eps (1 + H(p) + H(q))."""
    eps = 0.05
    syn, obs, C, duration2, c = _sinkhorn_setup()
    primal, feydy = [], []
    for k in range(syn.shape[1]):
        p, q = _yang_eq27(syn[:, k], c), _yang_eq27(obs[:, k], c)
        P = _cuturi_plan(p, q, C, eps)
        np.testing.assert_allclose(P.sum(1), p, rtol=1e-12)
        np.testing.assert_allclose(P.sum(0), q, rtol=1e-12)
        primal.append(np.sum(P * C) + eps * np.sum(P * (np.log(P) - 1.0)))
        Hp, Hq = -np.sum(p * np.log(p)), -np.sum(q * np.log(q))
        feydy.append(_feydy_eq1(p, q, C, eps) - eps * (1.0 + Hp + Hq))
    got = SinkhornLoss(epsilon=eps, tol=1e-13, max_iter=20000, positive="linear",
                       c=c, dt=DT, debiased=False, reduction="none")(_t(syn), _t(obs))
    got = got.numpy().ravel() / duration2
    # Both sides are iterated to round-off; the dual and primal values agree
    # to the convergence of the potentials.
    np.testing.assert_allclose(got, primal, rtol=1e-9)
    np.testing.assert_allclose(got, feydy, rtol=1e-9)


def test_sinkhorn_default_is_feydy_eq3_divergence_times_duration_squared():
    """S_eps = OT_eps(p, q) - OT_eps(p, p)/2 - OT_eps(q, q)/2 (Feydy et al.
    2019, eq. 3), with OT_eps of eq. 1, times ((nt - 1) dt)^2."""
    eps = 0.05
    syn, obs, C, duration2, c = _sinkhorn_setup()
    expected = []
    for k in range(syn.shape[1]):
        p, q = _yang_eq27(syn[:, k], c), _yang_eq27(obs[:, k], c)
        s_eps = (_feydy_eq1(p, q, C, eps) - 0.5 * _feydy_eq1(p, p, C, eps)
                 - 0.5 * _feydy_eq1(q, q, C, eps))
        expected.append(duration2 * s_eps)
    got = SinkhornLoss(epsilon=eps, tol=1e-13, max_iter=20000, positive="linear",
                       c=c, dt=DT, reduction="none")(_t(syn), _t(obs))
    # S_eps is a small difference of three O(eps) terms, hence 1e-7.
    np.testing.assert_allclose(got.numpy().ravel(), expected, rtol=1e-7)


def _discrete_w2_squared(p, q, t):
    """Exact W2^2 between two discrete distributions on the points t
    (Engquist et al. 2016, eq. 13, with the step quantile functions)."""
    F, G = np.cumsum(p), np.cumsum(q)
    F[-1] = G[-1] = 1.0
    z = np.unique(np.concatenate([[0.0], F, G]))
    mid = 0.5 * (z[1:] + z[:-1])
    i = np.searchsorted(F, mid, side="left")
    j = np.searchsorted(G, mid, side="left")
    return np.sum(np.diff(z) * (t[i] - t[j]) ** 2)


def test_sinkhorn_small_epsilon_tends_to_w2_squared_feydy_eq4():
    """Feydy et al. 2019, eq. 4: S_eps -> OT_0 as eps -> 0; OT_0 = W2^2 is
    evaluated exactly from the step quantile functions."""
    nt = 48
    t = np.arange(nt) * DT

    def bump(k0, a):
        return a * np.exp(-0.5 * ((np.arange(nt) - k0) / 3.0) ** 2)

    # Positive traces (c = 0) whose mass moves by several samples, so that
    # the transport distance is well above the grid step and the blur.
    # Trace 0 is a pure shift by 12 samples; trace 1 changes shape.
    syn = np.stack([bump(14, 1.0), bump(30, 0.6) + bump(12, 0.3)], -1)
    obs = np.stack([bump(26, 2.0), bump(22, 0.6) + bump(20, 0.3)], -1)
    w2 = np.array([_discrete_w2_squared(syn[:, k] / syn[:, k].sum(),
                                        obs[:, k] / obs[:, k].sum(), t)
                   for k in range(2)])
    # The bumps are cut by the ends of the trace at 1e-5 of their peak.
    assert w2[0] == pytest.approx((12 * DT) ** 2, rel=1e-5)
    err = {}
    for eps in (5e-2, 2e-3):
        got = SinkhornLoss(epsilon=eps, tol=1e-10, max_iter=20000, positive="linear",
                           c=0.0, dt=DT, reduction="none")(_t(syn), _t(obs))
        err[eps] = np.abs(got.numpy().ravel() / w2 - 1.0)
    # Entropic bias of the changed-shape trace: about 17 % at eps = 5e-2 and
    # 0.6 % at eps = 2e-3 (the blur sqrt(eps) is then two grid steps).
    assert err[2e-3][1] < 1e-2 < err[5e-2][1]
    # For a pure shift the debiased value has no entropic bias.
    assert err[2e-3][0] < 1e-6 and err[5e-2][0] < 1e-6


# --------------------------------------------------------------------------
# Graph-space OT
# --------------------------------------------------------------------------

def _metivier2019_eq89(dcal, dobs, dt, eta):
    """Métivier et al. 2019, eqs. 89-90, p = 2, with the assignment of eq. 16
    solved exactly.  Returns (value, permutation)."""
    t = np.arange(len(dcal)) * dt
    cost = (np.abs(t[:, None] - t[None, :]) ** 2
            + np.abs(eta * (dcal[:, None] - dobs[None, :])) ** 2)      # eq. 90
    row, sigma = scipy.optimize.linear_sum_assignment(cost)
    return cost[row, sigma].sum(), sigma                               # eq. 89


def test_gsot_is_eta_times_metivier2019_eq89_with_eta_paper_inverse_sqrt():
    """eta_c x (Métivier et al. 2019, eq. 89) with eta = eta_c^(-1/2) in eq. 90."""
    nt, eta_c = 48, 30.0
    syn, obs = _pair(nt)
    expected = [eta_c * _metivier2019_eq89(syn[:, k], obs[:, k], DT, eta_c ** -0.5)[0]
                for k in range(syn.shape[1])]
    got = GSOTLoss(eta=eta_c, dt=DT, reduction="none")(_t(syn), _t(obs))
    np.testing.assert_allclose(got.numpy().ravel(), expected, rtol=1e-10)


def test_gsot_default_eta_is_metivier2019_eq92_with_peak_obs_and_quarter_trace():
    """eta = Delta_T / A (Métivier et al. 2019, eq. 92) with A = max|d_obs|
    and Delta_T = nt dt / 4, as stated in the docstring."""
    nt = 48
    syn, obs = _pair(nt)
    expected = []
    for k in range(syn.shape[1]):
        eta = (nt * DT / 4.0) / np.abs(obs[:, k]).max()                # eq. 92
        h = _metivier2019_eq89(syn[:, k], obs[:, k], DT, eta)[0]
        expected.append(h / eta ** 2)
    got = GSOTLoss(dt=DT, reduction="none")(_t(syn), _t(obs))
    np.testing.assert_allclose(got.numpy().ravel(), expected, rtol=1e-10)


def test_gsot_gradient_is_eta_times_metivier2019_eq91():
    """Adjoint source eta_c x eq. 91 (p = 2):
    eta_c * 2 eta^2 (d_cal,k - d_obs,sigma(k)) = 2 (d_cal,k - d_obs,sigma(k))."""
    nt, eta_c = 48, 30.0
    syn, obs = _pair(nt)
    eta = eta_c ** -0.5
    expected = np.zeros_like(syn)
    for k in range(syn.shape[1]):
        sigma = _metivier2019_eq89(syn[:, k], obs[:, k], DT, eta)[1]
        expected[:, k] = eta_c * 2 * eta ** 2 * (syn[:, k] - obs[sigma, k])
    s = _t(syn).requires_grad_(True)
    GSOTLoss(eta=eta_c, dt=DT, reduction="sum")(s, _t(obs)).backward()
    np.testing.assert_allclose(s.grad.numpy()[0, :, :, 0], expected,
                               rtol=1e-10, atol=1e-14)


# --------------------------------------------------------------------------
# Jensen-Shannon
# --------------------------------------------------------------------------

def _endres_eq1(p, q):
    # Endres & Schindelin 2003, eq. 1
    return np.sum(p * np.log(2 * p / (p + q)) + q * np.log(2 * q / (p + q)))


def test_jsd_is_half_endres_schindelin_eq1():
    """1/2 of D^2_PQ (Endres & Schindelin 2003, eq. 1) on squared, unit-sum traces."""
    nt = 64
    syn, obs = _pair(nt)
    expected = []
    for k in range(syn.shape[1]):
        p = syn[:, k] ** 2 / np.sum(syn[:, k] ** 2)
        q = obs[:, k] ** 2 / np.sum(obs[:, k] ** 2)
        expected.append(0.5 * _endres_eq1(p, q))
    got = JensenShannonLoss(positive="square", reduction="none")(_t(syn), _t(obs))
    np.testing.assert_allclose(got.numpy().ravel(), expected, rtol=1e-10)
    got = JensenShannonLoss(positive="square", normalize_by_log2=True,
                            reduction="none")(_t(syn), _t(obs))
    np.testing.assert_allclose(got.numpy().ravel(), np.array(expected) / math.log(2.0),
                               rtol=1e-10)


def test_jsd_is_half_endres_schindelin_eq1_entropy_form():
    """1/2 of D^2_PQ = 2 H(R) - H(P) - H(Q), R = (P + Q)/2 (Endres &
    Schindelin 2003, eq. 1, first form), on the densities of Yang eq. 27."""
    nt, c = 64, 1.5
    syn, obs = _pair(nt)

    def H(x):
        return -np.sum(x * np.log(x))

    expected = []
    for k in range(syn.shape[1]):
        p, q = _yang_eq27(syn[:, k], c), _yang_eq27(obs[:, k], c)
        expected.append(0.5 * (2 * H(0.5 * (p + q)) - H(p) - H(q)))
    got = JensenShannonLoss(positive="linear", c=c, reduction="none")(_t(syn), _t(obs))
    # The entropy form subtracts numbers of order log(nt); 1e-9 allows for
    # the cancellation.
    np.testing.assert_allclose(got.numpy().ravel(), expected, rtol=1e-9)


def test_jsd_maximum_is_half_of_two_log_two():
    """Endres & Schindelin 2003, section III: D^2_PQ reaches 2 log 2 for two
    distinct deterministic distributions, so the loss reaches log 2."""
    nt = 16
    syn, obs = np.zeros((nt, 1)), np.zeros((nt, 1))
    syn[3, 0], obs[11, 0] = 2.0, -0.7
    got = JensenShannonLoss(positive="square", reduction="sum")(_t(syn), _t(obs))
    assert float(got) == pytest.approx(math.log(2.0), rel=1e-12)


# --------------------------------------------------------------------------
# Soft-DTW
# --------------------------------------------------------------------------

def _min_gamma(values, gamma):
    # Cuturi & Blondel 2017, section 2.1: -gamma log sum exp(-a_i / gamma)
    a = -np.asarray(values, dtype=float) / gamma
    m = a.max()
    return -gamma * (m + np.log(np.sum(np.exp(a - m))))


def _cuturi_blondel_alg1(x, y, gamma):
    """Cuturi & Blondel 2017, algorithm 1, with delta(a, b) = (a - b)^2."""
    n, m = len(x), len(y)
    r = np.full((n + 1, m + 1), np.inf)
    r[0, 0] = 0.0                                                      # line 2
    for j in range(1, m + 1):
        for i in range(1, n + 1):
            r[i, j] = (x[i - 1] - y[j - 1]) ** 2 + _min_gamma(
                [r[i - 1, j - 1], r[i - 1, j], r[i, j - 1]], gamma)    # line 5
    return r[n, m]


def _alignment_costs(delta):
    """<A, Delta> for every alignment matrix A in A_{n,m}: all paths from
    (1, 1) to (n, m) with the steps (0, 1), (1, 0), (1, 1)."""
    n, m = delta.shape
    costs = []

    def walk(i, j, acc):
        acc += delta[i, j]
        if i == n - 1 and j == m - 1:
            costs.append(acc)
            return
        if i + 1 < n:
            walk(i + 1, j, acc)
        if j + 1 < m:
            walk(i, j + 1, acc)
        if i + 1 < n and j + 1 < m:
            walk(i + 1, j + 1, acc)

    walk(0, 0, 0.0)
    return costs


@pytest.mark.parametrize("gamma", [0.05, 1.0])
def test_soft_dtw_is_cuturi_blondel_algorithm1(gamma):
    """dtw_gamma from the forward recursion of Cuturi & Blondel 2017,
    algorithm 1 (Chen et al. 2022, eq. 5)."""
    nt = 24
    syn, obs = _pair(nt)
    expected = [_cuturi_blondel_alg1(syn[:, k], obs[:, k], gamma)
                for k in range(syn.shape[1])]
    got = SoftDTWLoss(gamma=gamma, divergence=False, normalize_by_length=False,
                      reduction="none")(_t(syn), _t(obs))
    np.testing.assert_allclose(got.numpy().ravel(), expected, rtol=1e-10)


def test_soft_dtw_is_soft_min_over_all_alignments_cuturi_blondel_sec2_1():
    """dtw_gamma = min^gamma {<A, Delta>, A in A_{n,m}} (Cuturi & Blondel
    2017, section 2.1; Chen et al. 2022, eq. 2), by listing every alignment."""
    nt, gamma = 6, 0.3
    syn, obs = _pair(nt)
    expected = []
    for k in range(syn.shape[1]):
        delta = (syn[:, k][:, None] - obs[:, k][None, :]) ** 2
        costs = _alignment_costs(delta)
        assert len(costs) == 1683           # Delannoy number D(5, 5)
        expected.append(_min_gamma(costs, gamma))
    got = SoftDTWLoss(gamma=gamma, divergence=False, normalize_by_length=False,
                      reduction="none")(_t(syn), _t(obs))
    np.testing.assert_allclose(got.numpy().ravel(), expected, rtol=1e-10)


def test_soft_dtw_small_gamma_tends_to_dtw_cuturi_blondel_eq1():
    """gamma -> 0 recovers dtw_0, the minimum over the alignments (Cuturi &
    Blondel 2017, section 2.1)."""
    nt, gamma = 6, 1e-4
    syn, obs = _pair(nt)
    expected = [min(_alignment_costs((syn[:, k][:, None] - obs[:, k][None, :]) ** 2))
                for k in range(syn.shape[1])]
    got = SoftDTWLoss(gamma=gamma, divergence=False, normalize_by_length=False,
                      reduction="none")(_t(syn), _t(obs))
    # |dtw_gamma - dtw_0| <= gamma log(number of alignments).
    np.testing.assert_allclose(got.numpy().ravel(), expected,
                               atol=gamma * math.log(1683), rtol=0)


def test_soft_dtw_default_matches_docstring_formula():
    """Default value: [dtw(x, y) - (dtw(x, x) + dtw(y, y)) / 2] / nt, with
    dtw_gamma of Cuturi & Blondel 2017, algorithm 1, and gamma = 1."""
    nt = 24
    syn, obs = _pair(nt)
    expected = []
    for k in range(syn.shape[1]):
        x, y = syn[:, k], obs[:, k]
        d = (_cuturi_blondel_alg1(x, y, 1.0)
             - 0.5 * (_cuturi_blondel_alg1(x, x, 1.0) + _cuturi_blondel_alg1(y, y, 1.0)))
        expected.append(d / nt)
    got = SoftDTWLoss(reduction="none")(_t(syn), _t(obs))
    # The divergence is a small difference of three values of order
    # -gamma log(number of alignments), hence 1e-8.
    np.testing.assert_allclose(got.numpy().ravel(), expected, rtol=1e-8)
