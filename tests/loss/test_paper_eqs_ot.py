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
import scipy.sparse
import scipy.stats
import torch

from sweepx.loss import (
    GSOTLoss,
    JensenShannonLoss,
    KantorovichRubinsteinLoss,
    SinkhornLoss,
    SoftDTWLoss,
    Wasserstein1Loss,
    Wasserstein2Loss,
)
from sweepx.loss.kr import _SolveQ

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
# Bounded Kantorovich-Rubinstein norm
# --------------------------------------------------------------------------

KR_DT, KR_DX = 0.5, 2.0   # unequal, so that exchanging them is detected


def _kr_lp(r, dt, dx, c):
    """Métivier et al. 2016, eq. 17, for one gather ``r`` of shape (nt, nr),
    by the dual simplex method.  Returns (maximum, maximiser)."""
    nt, nr = r.shape
    n = nt * nr
    idx = np.arange(n).reshape(nt, nr)

    def diff(a, b):
        m = a.size
        rows = np.r_[np.arange(m), np.arange(m)]
        vals = np.r_[np.ones(m), -np.ones(m)]
        return scipy.sparse.csr_matrix(
            (vals, (rows, np.r_[a.ravel(), b.ravel()])), shape=(m, n))

    d_t = diff(idx[1:, :], idx[:-1, :])        # |phi_i,j+1 - phi_ij| <= dt
    d_x = diff(idx[:, 1:], idx[:, :-1])        # |phi_i+1,j - phi_ij| <= dx
    a_ub = scipy.sparse.vstack([d_t, -d_t, d_x, -d_x]).tocsr()
    b_ub = np.r_[np.full(2 * d_t.shape[0], dt), np.full(2 * d_x.shape[0], dx)]
    res = scipy.optimize.linprog(-(r.ravel() * dt * dx), A_ub=a_ub, b_ub=b_ub,
                                 bounds=(-c, c), method="highs-ds")
    assert res.status == 0, res.message
    return -res.fun, res.x.reshape(nt, nr)


def _kr_gather(nt, nr, shift, amp, noise, seed):
    """Ricker wavelets with a linear moveout across nr receivers."""
    T = (nt - 1) * KR_DT
    f = 4.0 / T
    g = np.stack([amp * _ricker((0.3 + 0.02 * j + shift) * T, f, nt, KR_DT)
                  for j in range(nr)], -1)
    return g + noise * np.random.default_rng(seed).standard_normal(g.shape)


def _kr_pair(ns=1, nc=1, nt=40, nr=5):
    """Canonical syn and obs; the noise on syn makes the residual nonzero
    everywhere, so that the maximiser of eq. 17 is unique."""
    syn = np.empty((ns, nt, nr, nc))
    obs = np.empty_like(syn)
    for k in range(ns * nc):
        s, c = divmod(k, nc)
        obs[s, :, :, c] = _kr_gather(nt, nr, 0.0, 1.0, 0.0, 0)
        syn[s, :, :, c] = _kr_gather(nt, nr, 0.06 + 0.02 * k, 1.3, 0.05, 20 + k)
    return torch.tensor(syn), torch.tensor(obs)


def test_kr_is_the_maximum_of_metivier2016_eq17_per_gather():
    """Eq. 17 for each (shot, component) gather; their sum is eq. 12."""
    syn, obs = _kr_pair(ns=2, nc=2)
    loss = KantorovichRubinsteinLoss(dt=KR_DT, dx=KR_DX, n_iter=1000, reduction="none")
    got = loss(syn, obs)
    assert got.shape == syn.shape
    r = (syn - obs).numpy()
    for s in range(2):
        for c in range(2):
            ref, _ = _kr_lp(r[s, :, :, c], KR_DT, KR_DX, 1.0)
            assert float(got[s, :, :, c].sum()) == pytest.approx(ref, rel=1e-5)


def test_kr_gradient_is_the_maximiser_metivier2016_eq32():
    """The adjoint source is the maximiser times dt dx (eq. 32); it is the
    derivative of the exact maximum (checked by differencing the simplex
    solution, which is exact while the optimal vertex does not change)."""
    syn, obs = _kr_pair()
    loss = KantorovichRubinsteinLoss(dt=KR_DT, dx=KR_DX, reduction="sum")
    s = syn.clone().requires_grad_(True)
    (g,) = torch.autograd.grad(loss(s, obs), s)
    torch.testing.assert_close(g, loss.potential(syn, obs) * KR_DT * KR_DX, rtol=1e-15, atol=0)

    phi = KantorovichRubinsteinLoss(dt=KR_DT, dx=KR_DX, n_iter=1000).potential(syn, obs)
    r = (syn - obs).numpy()[0, :, :, 0]
    _, phi_star = _kr_lp(r, KR_DT, KR_DX, 1.0)
    v = np.random.default_rng(3).standard_normal(r.shape)
    h = 1e-4
    fd = (_kr_lp(r + h * v, KR_DT, KR_DX, 1.0)[0]
          - _kr_lp(r - h * v, KR_DT, KR_DX, 1.0)[0]) / (2 * h)
    assert fd == pytest.approx(float((phi_star * v).sum()) * KR_DT * KR_DX, rel=1e-9)
    np.testing.assert_allclose(phi.numpy()[0, :, :, 0], phi_star, rtol=0, atol=1e-6)


def test_kr_without_the_lipschitz_constraint_is_metivier2016_eq33():
    """Neighbour bounds much larger than 2c never bind: phi = c sign(r)
    (eq. 33) and the misfit is c sum |r| dt dx."""
    syn, obs = _kr_pair()
    c, d = 0.7, 1e3
    loss = KantorovichRubinsteinLoss(dt=d, dx=d, c=c, n_iter=300, reduction="sum")
    r = syn - obs
    torch.testing.assert_close(loss.potential(syn, obs), c * torch.sign(r), rtol=0, atol=1e-12)
    assert float(loss(syn, obs)) == pytest.approx(c * float(r.abs().sum()) * d * d, rel=1e-12)


def test_kr_of_one_balanced_trace_is_w1_metivier2016_eq5():
    """One trace, zero-sum residual and a bound c that cannot bind: eq. 10
    is eq. 5, the Wasserstein-1 distance, which on a line is the integral of
    the absolute running sum of the residual."""
    nt, dx = 60, 3.0
    t = np.arange(nt) * KR_DT
    r = np.exp(-((t - 10) / 2.0) ** 2) - (2.0 / 3.0) * np.exp(-((t - 16) / 3.0) ** 2)
    r -= r.mean()
    syn = torch.tensor(r).view(1, nt, 1, 1)
    obs = torch.zeros_like(syn)
    loss = KantorovichRubinsteinLoss(dt=KR_DT, dx=dx, c=KR_DT * nt, n_iter=2000, reduction="sum")
    w1 = KR_DT * np.abs(np.cumsum(r) * KR_DT).sum() * dx
    assert float(loss(syn, obs)) == pytest.approx(w1, rel=1e-5)


def test_kr_is_positively_homogeneous_and_symmetric():
    """Eq. 10 is positively homogeneous and even in the residual.  The SDMM
    step scales with 1/max|r|, so this holds after any number of iterations."""
    syn, obs = _kr_pair()
    loss = KantorovichRubinsteinLoss(dt=KR_DT, dx=KR_DX)
    ref = float(loss(syn, obs))
    assert float(loss(3.0 * syn, 3.0 * obs)) == pytest.approx(3.0 * ref, rel=1e-10)
    assert float(loss(obs, syn)) == ref


def test_kr_reductions_and_one_gather_per_shot_and_component():
    syn, obs = _kr_pair(ns=2, nc=2)
    kw = dict(dt=KR_DT, dx=KR_DX)
    each = KantorovichRubinsteinLoss(reduction="none", **kw)(syn, obs)
    total = KantorovichRubinsteinLoss(reduction="sum", **kw)(syn, obs)
    mean = KantorovichRubinsteinLoss(**kw)(syn, obs)
    assert float(total) == pytest.approx(float(each.sum()), rel=1e-14)
    assert float(mean) == pytest.approx(float(total) / syn.numel(), rel=1e-14)
    for s in range(2):
        for c in range(2):
            one = KantorovichRubinsteinLoss(reduction="sum", **kw)(
                syn[s:s + 1, :, :, c:c + 1], obs[s:s + 1, :, :, c:c + 1])
            assert float(one) == pytest.approx(float(each[s, :, :, c].sum()), rel=1e-10)


def test_kr_masked_traces_keep_their_place_in_the_gather():
    """A trace masked everywhere stays in the gather with zero residual.  At
    the end of the spread this leaves the maximum of eq. 17 unchanged (the
    potential can be continued flat); inside the spread the two neighbours
    stay 2 dx apart."""
    syn, obs = _kr_pair(nr=6)
    r = (syn - obs).numpy()[0, :, :, 0]
    kw = dict(dt=KR_DT, dx=KR_DX, n_iter=1000, reduction="sum")

    end = torch.ones_like(obs)
    end[:, :, 4:] = 0
    r_end = r.copy()
    r_end[:, 4:] = 0
    lp_rest = _kr_lp(r[:, :4], KR_DT, KR_DX, 1.0)[0]
    assert _kr_lp(r_end, KR_DT, KR_DX, 1.0)[0] == pytest.approx(lp_rest, rel=1e-12)
    got = KantorovichRubinsteinLoss(mask=end, **kw)(syn, obs)
    assert float(got) == pytest.approx(lp_rest, rel=1e-5)

    gap = torch.ones_like(obs)
    gap[:, :, 2] = 0
    r_gap = r.copy()
    r_gap[:, 2] = 0
    got = KantorovichRubinsteinLoss(mask=gap, **kw)(syn, obs)
    assert float(got) == pytest.approx(_kr_lp(r_gap, KR_DT, KR_DX, 1.0)[0], rel=1e-5)


@pytest.mark.parametrize("nt,nr", [(9, 6), (8, 7), (1, 5), (6, 1)])
def test_kr_linear_systems_are_metivier2016_eq_c6(nt, nr):
    """(I + L_t / dt^2 + L_x / dx^2) x = b, with L the Neumann Laplacian,
    solved exactly by the DCT."""
    dt, dx = 0.3, 1.7

    def lap(n, h):
        d = np.diff(np.eye(n), axis=0)          # forward differences
        return d.T @ d / h ** 2

    q = (np.eye(nt * nr) + np.kron(lap(nt, dt), np.eye(nr))
         + np.kron(np.eye(nt), lap(nr, dx)))
    b = np.random.default_rng(0).standard_normal((2, nt, nr))
    bt = torch.tensor(b)
    x = _SolveQ(nt, nr, dt, dx, bt)(bt).numpy()
    ref = np.linalg.solve(q, b.reshape(2, -1).T).T
    np.testing.assert_allclose(x.reshape(2, -1), ref, rtol=0, atol=1e-12)


@pytest.mark.parametrize("kw", [dict(dt=0.0), dict(dx=-1.0), dict(c=0.0),
                                dict(step=0.0), dict(n_iter=0), dict(n_iter=2.5)])
def test_kr_rejects_bad_arguments(kw):
    with pytest.raises(ValueError):
        KantorovichRubinsteinLoss(**kw)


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


def _yan_eq4(s, shift=1.1):
    # Yan et al. 2024, eq. 4 (JSD row): (s / max|s| + 1.1) / <s / max|s| + 1.1>
    u = s / np.max(np.abs(s)) + shift
    return u / np.sum(u)


def _yan_eq3(p, d):
    # Yan et al. 2024, eq. 3: 1/2 <P ln(2P / (P + D)) + D ln(2D / (P + D))>
    return 0.5 * np.sum(p * np.log(2 * p / (p + d)) + d * np.log(2 * d / (p + d)))


@pytest.mark.parametrize("shift", [None, 1.0, 3.0])
def test_jsd_peak_linear_is_yan_eq3_on_yan_eq4_distributions(shift):
    """Yan et al. (2024), eqs. 3 and 4, with each trace scaled by its own peak.
    The traces are scaled differently so that a common constant would differ."""
    nt = 64
    syn, obs = _pair(nt)
    syn = syn * np.linspace(0.2, 5.0, syn.shape[1])[None, :]
    expected = [_yan_eq3(_yan_eq4(syn[:, k], 1.1 if shift is None else shift),
                         _yan_eq4(obs[:, k], 1.1 if shift is None else shift))
                for k in range(syn.shape[1])]
    got = JensenShannonLoss(positive="peak_linear", c=shift,
                            reduction="none")(_t(syn), _t(obs))
    np.testing.assert_allclose(got.numpy().ravel(), expected, rtol=1e-10)


def test_jsd_peak_linear_ignores_the_amplitude_of_each_trace():
    """After the per-trace peak scaling of Yan et al. (2024, eq. 4) the loss
    does not change when a trace is multiplied by a positive factor."""
    syn, obs = _pair(64)
    loss = JensenShannonLoss(positive="peak_linear", reduction="none")
    a = loss(_t(syn), _t(obs)).numpy()
    b = loss(_t(syn * np.array([0.01, 7.0, 300.0])[None, :syn.shape[1]]),
             _t(obs)).numpy()
    np.testing.assert_allclose(a, b, rtol=1e-12)


def test_jsd_rejects_c_that_is_not_used_and_c_below_one_for_peak_linear():
    with pytest.raises(ValueError, match="only by"):
        JensenShannonLoss(positive="square", c=1.5)
    with pytest.raises(ValueError, match="c >= 1"):
        JensenShannonLoss(positive="peak_linear", c=0.5)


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
    algorithm 1 (Chen et al. 2022, eq. 6)."""
    nt = 24
    syn, obs = _pair(nt)
    expected = [_cuturi_blondel_alg1(syn[:, k], obs[:, k], gamma)
                for k in range(syn.shape[1])]
    got = SoftDTWLoss(gamma=gamma, divergence=False, normalize_by_length=False,
                      reduction="none")(_t(syn), _t(obs))
    np.testing.assert_allclose(got.numpy().ravel(), expected, rtol=1e-10)


def test_soft_dtw_is_soft_min_over_all_alignments_cuturi_blondel_sec2_1():
    """dtw_gamma = min^gamma {<A, Delta>, A in A_{n,m}} (Cuturi & Blondel
    2017, section 2.1; Chen et al. 2022, eq. 3), by listing every alignment."""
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


@pytest.mark.parametrize("gamma", [0.1, 1.0])
def test_soft_dtw_divergence_is_zero_and_stationary_at_x_equal_y_blondel_prop4(gamma):
    """Blondel, Mensch & Vert (2021), section 3 and Proposition 4: D(x, x) = 0,
    and x = y is a stationary point under the squared Euclidean cost."""
    syn, _ = _pair(24)
    x = _t(syn).requires_grad_(True)
    val = SoftDTWLoss(gamma=gamma, reduction="sum")(x, _t(syn))
    val.backward()
    assert abs(val.item()) < 1e-10
    np.testing.assert_allclose(x.grad.numpy(), 0.0, atol=1e-10)
