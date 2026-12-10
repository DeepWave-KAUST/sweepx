"""Dynamic time warping misfits against the equations of their papers.

* :class:`SoftDTWLoss` ``band``: soft-DTW recursion (Cuturi & Blondel 2017,
  algorithm 1) restricted to the adjustment window of Sakoe & Chiba (1978,
  eq. 21).
* :class:`SoftDTWLoss` ``penalty``: penalised distance of Chen et al. (2022,
  eq. 8) with the prior :math:`I_{ij} = (i - j)^2/n_t^2`.
* :class:`SoftDTWLoss` ``sharp``: sharp soft-DTW and sharp divergence of
  Blondel, Mensch & Vert (2021, eqs. 14 and 15, Propositions 4 and 5).
* :class:`DTWLoss`: DP-equations of the symmetric form of Sakoe & Chiba
  (1978, table I and eqs. 19-22).
* :class:`DynamicWarpingTraveltimeLoss`: shifts of Hale (2013, eqs. 1, 6-10)
  and the adjoint source of Ma & Hale (2013, eqs. A-6 and A-7).

The references are written out loop by loop in numpy, independently of the
anti-diagonal implementation.
"""
from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from sweepx.loss import DTWLoss, DynamicWarpingTraveltimeLoss, SoftDTWLoss

INF = math.inf


def _ricker(t: np.ndarray, f0: float) -> np.ndarray:
    a = (math.pi * f0 * t) ** 2
    return (1 - 2 * a) * np.exp(-a)


def _pair(nt: int = 40, ntr: int = 3, seed: int = 0):
    """Gaussian pulses at different times, with a little noise on syn."""
    rng = np.random.default_rng(seed)
    t = np.arange(nt)
    syn = np.stack([np.exp(-0.5 * ((t - c) / 3.0) ** 2) for c in (19, 17, 25)][:ntr], -1)
    obs = np.stack([np.exp(-0.5 * ((t - c) / 2.5) ** 2) for c in (15, 22, 18)][:ntr], -1)
    syn = syn + 0.01 * rng.standard_normal(syn.shape)
    return syn, obs


# --------------------------------------------------------------------------
# soft-DTW: window and penalty
# --------------------------------------------------------------------------
def _soft_dtw_ref(x, y, gamma, band=None):
    """Cuturi & Blondel (2017), algorithm 1, with r = inf outside |i-j| <= band."""
    n, m = len(x), len(y)
    r = np.full((n + 1, m + 1), INF)
    r[0, 0] = 0.0
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            if band is not None and abs(i - j) > band:
                continue
            z = -np.array([r[i - 1, j - 1], r[i - 1, j], r[i, j - 1]]) / gamma
            zmax = z.max()
            smin = -gamma * (zmax + np.log(np.exp(z - zmax).sum())) if np.isfinite(zmax) else INF
            r[i, j] = (x[i - 1] - y[j - 1]) ** 2 + smin
    return r[n, m]


def _soft(**kw):
    return SoftDTWLoss(divergence=False, normalize_by_length=False, reduction="none", **kw)


@pytest.mark.parametrize("band", [0, 1, 3, 7])
def test_soft_dtw_band_matches_algorithm_1_in_the_window(band):
    syn, obs = _pair()
    got = _soft(gamma=0.1, band=band)(torch.tensor(syn), torch.tensor(obs)).flatten().numpy()
    want = [_soft_dtw_ref(syn[:, k], obs[:, k], 0.1, band) for k in range(syn.shape[1])]
    np.testing.assert_allclose(got, want, rtol=1e-12)


@pytest.mark.parametrize("divergence", [True, False])
def test_soft_dtw_window_covering_the_matrix_and_zero_penalty_change_nothing(divergence):
    syn, obs = (torch.tensor(a) for a in _pair())
    ref = SoftDTWLoss(gamma=0.1, divergence=divergence)(syn, obs)
    assert torch.equal(SoftDTWLoss(gamma=0.1, divergence=divergence, band=syn.shape[0] - 1)(syn, obs), ref)
    assert torch.equal(SoftDTWLoss(gamma=0.1, divergence=divergence, penalty=0.0)(syn, obs), ref)


@pytest.mark.parametrize("band", [None, 5])
@pytest.mark.parametrize("gamma", [0.01, 0.1, 1.0])
def test_soft_dtw_penalty_is_directional_derivative_along_the_prior(gamma, band):
    """Chen et al. (2022), eq. 8 and the text after eq. 13: phi = <E, I> is
    the derivative of dtw_gamma(Delta + h I) at h = 0, here by central
    differences of algorithm 1 on Delta + h I."""
    syn, obs = _pair()
    nt = syn.shape[0]
    lam = 9.0
    i = np.arange(nt)
    prior = (i[:, None] - i[None, :]) ** 2 / nt ** 2                  # Le Guen & Thome 2019
    pen = _soft(gamma=gamma, band=band, penalty=lam)(torch.tensor(syn), torch.tensor(obs)).flatten().numpy()
    base = _soft(gamma=gamma, band=band)(torch.tensor(syn), torch.tensor(obs)).flatten().numpy()
    for k in range(syn.shape[1]):
        delta = (syn[:, k][:, None] - obs[:, k][None, :]) ** 2

        def dtw(D):
            # algorithm 1 on a given cost matrix
            r = np.full((nt + 1, nt + 1), INF)
            r[0, 0] = 0.0
            for a in range(1, nt + 1):
                for b in range(1, nt + 1):
                    if band is not None and abs(a - b) > band:
                        continue
                    z = -np.array([r[a - 1, b - 1], r[a - 1, b], r[a, b - 1]]) / gamma
                    zmax = z.max()
                    r[a, b] = D[a - 1, b - 1] - gamma * (zmax + np.log(np.exp(z - zmax).sum()))
            return r[nt, nt]

        def central(h):
            return (dtw(delta + h * prior) - dtw(delta - h * prior)) / (2 * h)

        # Richardson extrapolation; smaller steps are dominated by round-off.
        phi = (4 * central(5e-5) - central(1e-4)) / 3
        assert base[k] == pytest.approx(dtw(delta), rel=1e-12)
        assert (pen[k] - base[k]) / lam == pytest.approx(phi, rel=1e-8)


def test_soft_dtw_penalty_needs_dtw_gamma():
    with pytest.raises(ValueError, match="divergence=False"):
        SoftDTWLoss(penalty=1.0)
    with pytest.raises(ValueError):
        SoftDTWLoss(penalty=-1.0, divergence=False)
    with pytest.raises(ValueError):
        SoftDTWLoss(band=-1)
    with pytest.raises(ValueError):
        SoftDTWLoss(band=2.5)


# --------------------------------------------------------------------------
# Sharp soft-DTW and sharp divergence (Blondel, Mensch & Vert 2021)
# --------------------------------------------------------------------------
def _sharp_torch(x, y, gamma, band=None):
    """Blondel et al. (2021), eq. 14: <E, C> with E = d dtw_gamma / d C from
    autograd through algorithm 1 of Cuturi & Blondel (2017) written cell by
    cell.  C depends on x, so autograd through <E(C), C> gives the gradient
    E + Hess C of eq. 15 (times dC/dx)."""
    C = (x[:, None] - y[None, :]) ** 2
    n, m = C.shape
    inf = torch.tensor(INF, dtype=torch.float64)
    r = [[inf] * (m + 1) for _ in range(n + 1)]
    r[0][0] = torch.tensor(0.0, dtype=torch.float64)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            if band is not None and abs(i - j) > band:
                continue
            z = torch.stack([r[i - 1][j - 1], r[i - 1][j], r[i][j - 1]])
            r[i][j] = C[i - 1, j - 1] - gamma * torch.logsumexp(-z / gamma, 0)
    (E,) = torch.autograd.grad(r[n][m], C, create_graph=True)
    return (E * C).sum()


def _sharp(**kw):
    return SoftDTWLoss(sharp=True, normalize_by_length=False, reduction="none", **kw)


@pytest.mark.parametrize("band", [None, 3])
@pytest.mark.parametrize("gamma", [0.05, 1.0])
def test_sharp_value_and_gradient_are_blondel_eq14_eq15(gamma, band):
    """Value <E, C> (eq. 14) and its gradient E + Hess C (eq. 15), both from
    autograd through algorithm 1 written cell by cell."""
    syn, obs = _pair(nt=10, ntr=2)
    s = torch.tensor(syn, requires_grad=True)
    got = _sharp(gamma=gamma, band=band, divergence=False)(s[None, :, :, None], torch.tensor(obs)[None, :, :, None])
    (g,) = torch.autograd.grad(got.sum(), s)
    for k in range(syn.shape[1]):
        x = torch.tensor(syn[:, k], requires_grad=True)
        want = _sharp_torch(x, torch.tensor(obs[:, k]), gamma, band)
        (gw,) = torch.autograd.grad(want, x)
        assert float(got.detach().flatten()[k]) == pytest.approx(float(want.detach()), rel=1e-12)
        np.testing.assert_allclose(g[:, k].numpy(), gw.numpy(), rtol=1e-10, atol=1e-13)


def test_sharp_divergence_is_zero_and_stationary_at_equal_series():
    """Proposition 4 of Blondel et al. (2021): x = y is a stationary point of
    the sharp divergence with the squared Euclidean cost."""
    syn, _ = _pair()
    x = torch.tensor(syn, requires_grad=True)
    val = SoftDTWLoss(sharp=True, gamma=0.5, reduction="sum")(x[None, :, :, None], torch.tensor(syn)[None, :, :, None])
    (g,) = torch.autograd.grad(val, x)
    assert float(val.detach()) == 0.0
    assert float(g.abs().max()) < 1e-12


def _path_counts(n, m):
    """Number of monotone alignments through each cell, divided by the total:
    the expected alignment under the uniform distribution."""
    f = np.zeros((n + 2, m + 2))
    f[0, 0] = 1.0
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            f[i, j] = f[i - 1, j - 1] + f[i - 1, j] + f[i, j - 1]
    b = np.zeros((n + 2, m + 2))
    b[n + 1, m + 1] = 1.0
    for i in range(n, 0, -1):
        for j in range(m, 0, -1):
            b[i, j] = b[i + 1, j + 1] + b[i + 1, j] + b[i, j + 1]
    return f[1:n + 1, 1:m + 1] * b[1:n + 1, 1:m + 1] / f[n, m]


def _hard_dtw(C):
    n, m = C.shape
    r = np.full((n + 1, m + 1), INF)
    r[0, 0] = 0.0
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            r[i, j] = C[i - 1, j - 1] + min(r[i - 1, j - 1], r[i - 1, j], r[i, j - 1])
    return r[n, m]


def test_sharp_divergence_limits_are_blondel_proposition_5():
    """S_gamma tends to the DTW divergence as gamma -> 0 and to the mean-cost
    divergence (cost of the uniform expected alignment) as gamma -> inf.
    The flat tails of the pulses give alignments whose costs differ by less
    than 1e-5, so the small gamma must lie well below that; the large-gamma
    error falls as 1/gamma."""
    syn, obs = _pair(nt=12, ntr=2)
    s, o = (torch.tensor(a)[None, :, :, None] for a in (syn, obs))

    def div(f):
        return [f(syn[:, k], obs[:, k]) - 0.5 * (f(syn[:, k], syn[:, k]) + f(obs[:, k], obs[:, k]))
                for k in range(syn.shape[1])]

    cost = lambda a, b: (a[:, None] - b[None, :]) ** 2  # noqa: E731
    E_uniform = _path_counts(12, 12)
    dtw_div = div(lambda a, b: _hard_dtw(cost(a, b)))
    mean_div = div(lambda a, b: float((E_uniform * cost(a, b)).sum()))
    small = _sharp(gamma=1e-8)(s, o).flatten().numpy()
    large = _sharp(gamma=1e7)(s, o).flatten().numpy()
    np.testing.assert_allclose(small, dtw_div, rtol=1e-6)
    np.testing.assert_allclose(large, mean_div, rtol=1e-7)


@pytest.mark.parametrize("sharp", [False, True])
def test_divergence_combines_three_values_as_blondel_section_3(sharp):
    """D(x, y) = f(x, y) - (f(x, x) + f(y, y)) / 2 with f = dtw_gamma or
    sharp_gamma, each term evaluated on its own."""
    syn, obs = (torch.tensor(a)[None, :, :, None] for a in _pair())
    f = SoftDTWLoss(gamma=0.3, sharp=sharp, divergence=False, reduction="none")
    want = f(syn, obs) - 0.5 * (f(syn, syn) + f(obs, obs))
    got = SoftDTWLoss(gamma=0.3, sharp=sharp, reduction="none")(syn, obs)
    torch.testing.assert_close(got, want, rtol=1e-12, atol=1e-15)


def test_sharp_rejects_penalty():
    with pytest.raises(ValueError, match="sharp"):
        SoftDTWLoss(sharp=True, divergence=False, penalty=1.0)


# --------------------------------------------------------------------------
# DTW of Sakoe & Chiba (1978)
# --------------------------------------------------------------------------
def _table_I(a, b, P, band=None, cost=abs):
    """Symmetric DP-equations of Sakoe & Chiba (1978), table I, cell by cell;
    g(1,1) = 2 d(1,1) (eq. 19), window |i - j| <= band (eq. 21),
    D = g(I,J)/(I+J) (eq. 22)."""
    I, J = len(a), len(b)

    def d(i, j):
        return cost(a[i - 1] - b[j - 1]) if 1 <= i <= I and 1 <= j <= J else INF

    g = np.full((I + 1, J + 1), INF)

    def G(i, j):
        return g[i, j] if i >= 1 and j >= 1 else INF

    for i in range(1, I + 1):
        for j in range(1, J + 1):
            if band is not None and abs(i - j) > band:
                continue
            if i == 1 and j == 1:
                g[1, 1] = 2 * d(1, 1)
                continue
            if P == 0:
                c = [G(i, j - 1) + d(i, j), G(i - 1, j - 1) + 2 * d(i, j), G(i - 1, j) + d(i, j)]
            elif P == 0.5:
                c = [G(i - 1, j - 3) + 2 * d(i, j - 2) + d(i, j - 1) + d(i, j),
                     G(i - 1, j - 2) + 2 * d(i, j - 1) + d(i, j),
                     G(i - 1, j - 1) + 2 * d(i, j),
                     G(i - 2, j - 1) + 2 * d(i - 1, j) + d(i, j),
                     G(i - 3, j - 1) + 2 * d(i - 2, j) + d(i - 1, j) + d(i, j)]
            elif P == 1:
                c = [G(i - 1, j - 2) + 2 * d(i, j - 1) + d(i, j),
                     G(i - 1, j - 1) + 2 * d(i, j),
                     G(i - 2, j - 1) + 2 * d(i - 1, j) + d(i, j)]
            else:
                c = [G(i - 2, j - 3) + 2 * d(i - 1, j - 2) + 2 * d(i, j - 1) + d(i, j),
                     G(i - 1, j - 1) + 2 * d(i, j),
                     G(i - 3, j - 2) + 2 * d(i - 2, j - 1) + 2 * d(i - 1, j) + d(i, j)]
            g[i, j] = min(c)
    return g[I, J] / (I + J)


def _all_paths(a, b):
    """min over all monotone continuous paths (1,1) -> (I,J) of
    sum (di + dj) |a_i - b_j| / (I + J), with 2 d(1,1) first (eqs. 4-7, 12)."""
    I, J = len(a), len(b)
    best = INF

    def walk(i, j, acc):
        nonlocal best
        if (i, j) == (I, J):
            best = min(best, acc)
            return
        for di, dj in ((0, 1), (1, 1), (1, 0)):
            if i + di <= I and j + dj <= J:
                walk(i + di, j + dj, acc + (di + dj) * abs(a[i + di - 1] - b[j + dj - 1]))

    walk(1, 1, 2 * abs(a[0] - b[0]))
    return best / (I + J)


@pytest.mark.parametrize("n", [4, 6])
def test_dtw_without_slope_constraint_is_the_minimum_over_all_paths(n):
    rng = np.random.default_rng(n)
    for _ in range(4):
        a, b = rng.standard_normal(n), rng.standard_normal(n)
        got = float(DTWLoss(slope=0, reduction="sum")(torch.tensor(a), torch.tensor(b)))
        assert got == pytest.approx(_all_paths(a, b), rel=1e-12)


@pytest.mark.parametrize("cost", ["abs", "squared"])
@pytest.mark.parametrize("band", [None, 3, 8])
@pytest.mark.parametrize("P", [0, 0.5, 1, 2])
def test_dtw_matches_table_I(P, band, cost):
    syn, obs = _pair(nt=36)
    f = abs if cost == "abs" else (lambda x: x * x)
    got = DTWLoss(slope=P, band=band, cost=cost, reduction="none")(
        torch.tensor(syn), torch.tensor(obs)).flatten().numpy()
    want = [_table_I(syn[:, k], obs[:, k], P, band, f) for k in range(syn.shape[1])]
    np.testing.assert_allclose(got, want, rtol=1e-12)


def test_dtw_slope_constraint_only_removes_paths():
    """With symmetric weights a path allowed under P is allowed under every
    smaller P with the same cost, so D does not decrease with P."""
    syn, obs = (torch.tensor(a) for a in _pair(nt=36))
    vals = [DTWLoss(slope=P, reduction="none")(syn, obs) for P in (0, 0.5, 1, 2)]
    for lo, hi in zip(vals, vals[1:]):
        assert bool((lo <= hi + 1e-15).all())
    assert float(DTWLoss()(obs, obs)) == 0.0


def test_dtw_rejects_unknown_options():
    with pytest.raises(ValueError):
        DTWLoss(slope=3)
    with pytest.raises(ValueError):
        DTWLoss(band=-2)
    with pytest.raises(ValueError):
        DTWLoss(cost="l2")


# --------------------------------------------------------------------------
# Dynamic warping traveltime (Hale 2013; Ma & Hale 2013)
# --------------------------------------------------------------------------
def _hale_shifts(f, g, L, b):
    """Hale (2013): errors eq. 1 extrapolated as constants in i, accumulation
    eq. 6 (b = 1, and i < b) or eq. 10 (strain 1/b), backtracking eqs. 7-8.
    Ties: unchanged shift, then l - 1, then l + 1."""
    n, nl = len(f), 2 * L + 1
    e = np.zeros((n, nl))
    for il, l in enumerate(range(-L, L + 1)):
        for i in range(n):
            ii = min(max(i, -l), n - 1 - l)
            e[i, il] = (f[ii] - g[ii + l]) ** 2
    d = np.zeros((n, nl))
    ch = np.zeros((n, nl), dtype=int)
    d[0] = e[0]

    def D(i, il):
        return d[i, il] if 0 <= il < nl else INF

    def E(i, il):
        return e[i, il] if 0 <= il < nl else INF

    for i in range(1, n):
        for il in range(nl):
            if i < b:
                c = [D(i - 1, il), D(i - 1, il - 1), D(i - 1, il + 1)]
            else:
                c = [D(i - 1, il),
                     D(i - b, il - 1) + sum(E(i - k, il - 1) for k in range(1, b)),
                     D(i - b, il + 1) + sum(E(i - k, il + 1) for k in range(1, b))]
            ch[i, il] = int(np.argmin(c))
            d[i, il] = e[i, il] + min(c)
    u = np.zeros(n, dtype=int)
    il, i = int(np.argmin(d[n - 1])), n - 1
    u[i] = il
    while i > 0:
        c = ch[i, il]
        new = il - (c == 1) + (c == 2)
        step = b if (c != 0 and i >= b) else 1
        u[i - step:i] = new
        i, il = i - step, new
    return u - L


def _reflectivity_pair(n=300, dt=0.004, amp=6.0, seed=3):
    """Hale (2013), fig. 1: a trace and a copy warped by a sinusoidal shift."""
    rng = np.random.default_rng(seed)
    refl = rng.standard_normal(n) * (rng.random(n) < 0.08)
    f = np.convolve(refl, _ricker(np.arange(-40, 41) * dt, 25.0), "same")
    s = amp * np.sin(2 * np.pi * np.arange(n) / n)
    g = np.array([np.interp(i - s[i], np.arange(n), f) for i in range(n)])
    return f, g, s


@pytest.mark.parametrize("b", [1, 2, 3])
def test_dynamic_warping_shifts_match_hale_2013(b):
    f, g, _ = _reflectivity_pair()
    loss = DynamicWarpingTraveltimeLoss(max_lag=10, dt=0.004, max_strain=1.0 / b)
    u = np.rint(loss.shifts(torch.tensor(f), torch.tensor(g)).numpy()[0] / 0.004).astype(int)
    np.testing.assert_array_equal(u, _hale_shifts(f, g, 10, b))


@pytest.mark.parametrize("b", [1, 2, 3])
def test_dynamic_warping_obeys_the_strain_limit_and_recovers_the_shift(b):
    f, g, s = _reflectivity_pair()
    loss = DynamicWarpingTraveltimeLoss(max_lag=10, max_strain=1.0 / b)
    u = loss.shifts(torch.tensor(f), torch.tensor(g)).numpy()[0]
    du = np.diff(u)
    assert np.abs(du).max() <= 1
    changes = np.flatnonzero(du)
    assert np.diff(changes).min() >= b                       # |du/dt| <= 1/b
    assert np.sqrt(np.mean((u - s) ** 2)) < 0.6               # true shift within a sample


def test_dynamic_warping_sign_and_value():
    """Obs later than syn gives a positive shift (Ma & Hale 2013, eq. 7), and
    the value is E_T = 1/2 sum tau^2 dt (eq. 8)."""
    f, _, _ = _reflectivity_pair()
    dt = 0.004
    g = np.concatenate([np.zeros(5), f[:-5]])
    loss = DynamicWarpingTraveltimeLoss(max_lag=10, dt=dt, reduction="sum")
    tau = loss.shifts(torch.tensor(f), torch.tensor(g)).numpy()[0]
    assert np.all(np.rint(tau[20:-20] / dt) == 5)
    assert float(loss(torch.tensor(f), torch.tensor(g))) == pytest.approx(0.5 * np.sum(tau ** 2) * dt, rel=1e-14)


def test_dynamic_warping_adjoint_source_is_eq_A7():
    f, g, _ = _reflectivity_pair()
    dt = 0.004
    loss = DynamicWarpingTraveltimeLoss(max_lag=10, dt=dt, reduction="sum")
    x = torch.tensor(f, requires_grad=True)
    (adj,) = torch.autograd.grad(loss(x, torch.tensor(g)), x)
    u = np.rint(loss.shifts(torch.tensor(f), torch.tensor(g)).numpy()[0] / dt).astype(int)
    n = len(f)
    gd = np.gradient(g, dt)
    gdd = np.zeros(n)
    gdd[1:-1] = (g[2:] - 2 * g[1:-1] + g[:-2]) / dt ** 2
    gdd[0], gdd[-1] = gdd[1], gdd[-2]
    j = np.clip(np.arange(n) + u, 0, n - 1)
    c = gd[j] ** 2 - gdd[j] * (f - g[j])                                   # eq. A-6
    want = np.where(c == 0, 0.0, u * dt * gd[j] / np.where(c == 0, 1.0, c)) * dt   # eq. A-7
    np.testing.assert_allclose(adj.numpy(), want, rtol=1e-12, atol=1e-14 * np.abs(want).max())


def test_dynamic_warping_adjoint_is_the_implicit_derivative_of_the_shift():
    """Ma & Hale (2013), eqs. A-1 to A-3: with p_c(t) = p_o(t + tau0), the
    derivative of tau at t_i with respect to p_c(t_i) follows from
    d/dtau [ (p_c(t) - p_o(t + tau))^2 ] = 0.  Here it is found by solving
    that condition with Newton's method on the analytic p_o and differencing;
    the adjoint source divided by dt should be tau0 * dtau/dp_c."""
    dt, n, tau0 = 0.001, 1200, 0.004

    def po(t):
        return _ricker(t - 0.6, 15.0)

    def pod(t, h=1e-7):
        return (po(t + h) - po(t - h)) / (2 * h)

    t = np.arange(n) * dt
    pc, obs = po(t + tau0), po(t)
    loss = DynamicWarpingTraveltimeLoss(max_lag=10, dt=dt, reduction="sum")
    x = torch.tensor(pc, requires_grad=True)
    (adj,) = torch.autograd.grad(loss(x, torch.tensor(obs)), x)
    tau = loss.shifts(torch.tensor(pc), torch.tensor(obs)).numpy()[0]
    i = int(np.argmax(np.abs(pod(t + tau0)) * (np.abs(t - 0.6) < 0.05)))
    assert tau[i] == pytest.approx(tau0)

    def solve(value):
        s = tau0
        for _ in range(50):
            def r(z):
                return pod(t[i] + z) * (po(t[i] + z) - value)
            s -= r(s) / ((r(s + 1e-7) - r(s - 1e-7)) / 2e-7)
        return s

    h = 1e-6
    dtau = (solve(pc[i] + h) - solve(pc[i] - h)) / (2 * h)
    assert float(adj[i]) / dt == pytest.approx(tau0 * dtau, rel=1e-2)


def test_dynamic_warping_rejects_bad_options():
    with pytest.raises(ValueError):
        DynamicWarpingTraveltimeLoss(max_lag=0)
    with pytest.raises(ValueError):
        DynamicWarpingTraveltimeLoss(max_lag=5, max_strain=0.4)
    with pytest.raises(ValueError):
        DynamicWarpingTraveltimeLoss(max_lag=5, max_strain=2.0)
    with pytest.raises(ValueError):
        DynamicWarpingTraveltimeLoss(max_lag=5, dt=0.0)
