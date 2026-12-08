"""Sample-wise (robust) losses checked against the equations of the cited papers.

Each test evaluates the equation of the paper by hand in numpy / scipy on a
small float64 gather and compares it with the loss, applying only the
constant factors and options listed under "Differences from the paper" in
the docstring of the loss.
"""
from __future__ import annotations

import math

import numpy as np
import pytest
import scipy.stats
import torch

from sweepx.loss import (
    CauchyLoss,
    GemanMcClureLoss,
    HuberLoss,
    HybridL1L2Loss,
    L1Loss,
    L2Loss,
    PseudoHuberLoss,
    StudentTLoss,
    TukeyLoss,
)

DT, NT = 0.004, 128
RTOL = 1e-10
# Thresholds below, inside and above the range of |residual| (max about 1.2).
SCALES = [0.05, 0.3, 2.5]


def _ricker(t0, f=10.0, nt=NT, dt=DT):
    t = np.arange(nt) * dt
    a = (math.pi * f * (t - t0)) ** 2
    return (1 - 2 * a) * np.exp(-a)


def _pair():
    """Four traces; syn and obs differ in arrival time and amplitude."""
    obs = np.stack([_ricker(0.20) + 0.5 * _ricker(0.33, 7.0),
                    _ricker(0.24),
                    0.7 * _ricker(0.28, 14.0),
                    1.1 * _ricker(0.18, 8.0)], -1)
    syn = np.stack([0.8 * _ricker(0.22) + 0.5 * _ricker(0.36, 7.0),
                    1.3 * _ricker(0.21),
                    0.9 * _ricker(0.30, 12.0),
                    0.6 * _ricker(0.21, 8.0)], -1)
    return syn, obs


def _t(x):
    return torch.tensor(x)[None, :, :, None]


def _value(loss, syn, obs):
    return float(loss(_t(syn), _t(obs)))


def _grad(loss, syn, obs):
    """Derivative of the loss with respect to the synthetic samples."""
    s = _t(syn).clone().requires_grad_(True)
    loss(s, _t(obs)).backward()
    return s.grad[0, :, :, 0].numpy()


# --------------------------------------------------------------------------
# L2
# --------------------------------------------------------------------------
def test_l2_sum_is_tarantola_eq10_data_term():
    """Tarantola (1984, eq. 10): 2S = [p0 - f(m)]* Cp^-1 [p0 - f(m)], Cp = I."""
    syn, obs = _pair()
    p0, f = obs.ravel(), syn.ravel()
    two_s = (p0 - f) @ np.linalg.solve(np.eye(p0.size), p0 - f)
    assert _value(L2Loss(reduction="sum"), syn, obs) == pytest.approx(
        0.5 * two_s, rel=RTOL)
    # half=False returns 2S
    assert _value(L2Loss(reduction="sum", half=False), syn, obs) == pytest.approx(
        two_s, rel=RTOL)
    # the default divides S by the number of samples
    assert _value(L2Loss(), syn, obs) == pytest.approx(
        0.5 * two_s / p0.size, rel=RTOL)


def test_l2_sum_is_crase_eq1_eq2():
    """Crase et al. (1990, eqs. 1-2): S = sum_i 1/2 [(d_i - f_i(m)) / sigma]^2, sigma = 1."""
    syn, obs = _pair()
    sigma = 1.0
    expected = np.sum(0.5 * ((obs - syn) / sigma) ** 2)
    assert _value(L2Loss(reduction="sum"), syn, obs) == pytest.approx(
        expected, rel=RTOL)


# --------------------------------------------------------------------------
# L1
# --------------------------------------------------------------------------
def test_l1_sum_is_crase_eq3_and_brossier_eq4():
    """Crase et al. (1990, eq. 3) and Brossier et al. (2010, eq. 4), sigma = 1, S_d = I."""
    syn, obs = _pair()
    sigma = 1.0
    crase = np.sum(np.abs((obs - syn) / sigma))
    # Brossier eq. 4 with real data: |x| = (x x*)^(1/2), s_d = 1
    dd = (obs - syn).astype(complex)
    brossier = np.sum(np.sqrt((dd * dd.conj()).real))
    got = _value(L1Loss(reduction="sum"), syn, obs)
    assert got == pytest.approx(crase, rel=RTOL)
    assert got == pytest.approx(brossier, rel=RTOL)
    assert _value(L1Loss(), syn, obs) == pytest.approx(crase / syn.size, rel=RTOL)


def test_l1_gradient_is_sign_crase_eq13_brossier_eq5():
    """Crase et al. (1990, eq. 13); Brossier et al. (2010, eq. 5): r_i = dd_i* / |dd_i|."""
    syn, obs = _pair()
    dd = syn - obs
    assert np.all(dd != 0.0)
    expected = dd / np.abs(dd)
    np.testing.assert_allclose(
        _grad(L1Loss(reduction="sum"), syn, obs), expected, rtol=0, atol=1e-14)
    # sgn(0) = 0 where the residual vanishes
    np.testing.assert_array_equal(_grad(L1Loss(reduction="sum"), obs, obs), 0.0)


# --------------------------------------------------------------------------
# Huber
# --------------------------------------------------------------------------
def _huber_geophysics(r, eps):
    # Guitton & Symes 2003, eq. 1; Ha et al. 2009, eq. 1; Brossier et al.
    # 2010, eq. 6 (real data, s_d = 1).
    a = np.abs(r)
    return np.where(a <= eps, a ** 2 / (2 * eps), a - eps / 2)


@pytest.mark.parametrize("delta", SCALES)
def test_huber_is_delta_times_guitton_symes_eq1(delta):
    """Guitton & Symes (2003, eq. 1) = Ha et al. (2009, eq. 1) = Brossier et al. (2010, eq. 6)."""
    syn, obs = _pair()
    r = syn - obs
    if delta == 0.3:
        # both branches of the function are used
        assert 0.1 < np.mean(np.abs(r) > delta) < 0.9
    expected = delta * np.sum(_huber_geophysics(r, delta))
    assert _value(HuberLoss(delta=delta, reduction="sum"), syn, obs) == pytest.approx(
        expected, rel=RTOL)


@pytest.mark.parametrize("delta", SCALES)
def test_huber_is_aravkin2011_eq4(delta):
    """Aravkin et al. (2011, eq. 4): H_k = e^2/2 for |e| <= k, k|e| - k^2/2 otherwise; k = delta."""
    syn, obs = _pair()
    e, k = syn - obs, delta
    h = np.where(np.abs(e) <= k, 0.5 * e ** 2, k * np.abs(e) - 0.5 * k ** 2)
    assert _value(HuberLoss(delta=delta, reduction="sum"), syn, obs) == pytest.approx(
        h.sum(), rel=RTOL)
    assert _value(HuberLoss(delta=delta), syn, obs) == pytest.approx(
        h.mean(), rel=RTOL)


def test_huber_is_l2_when_all_residuals_below_delta():
    """Below the threshold delta x Guitton & Symes (2003, eq. 1) is r^2 / 2."""
    syn, obs = _pair()
    delta = 1.01 * np.abs(syn - obs).max()
    assert _value(HuberLoss(delta=delta, reduction="sum"), syn, obs) == pytest.approx(
        0.5 * np.sum((syn - obs) ** 2), rel=RTOL)


# --------------------------------------------------------------------------
# Pseudo-Huber and hybrid l1/l2
# --------------------------------------------------------------------------
@pytest.mark.parametrize("delta", SCALES)
def test_pseudo_huber_is_half_delta2_times_charbonnier_table1_phi_hs(delta):
    """Charbonnier et al. (1997, Table I): phi_HS(t) = 2 sqrt(1 + t^2) - 2."""
    syn, obs = _pair()
    t = (syn - obs) / delta
    phi_hs = 2 * np.sqrt(1 + t ** 2) - 2
    assert _value(PseudoHuberLoss(delta=delta, reduction="sum"), syn, obs) == pytest.approx(
        0.5 * delta ** 2 * phi_hs.sum(), rel=RTOL)


@pytest.mark.parametrize("delta", SCALES)
def test_hybrid_l1l2_is_delta2_times_bube_langan_eq15(delta):
    """Bube & Langan (1997, eqs. 8 and 15): J_f = sum_i f(r_i), f(r) = sqrt(1 + (r/sigma)^2) - 1."""
    syn, obs = _pair()
    r, sigma = syn - obs, delta
    j_f = np.sum(np.sqrt(1 + (r / sigma) ** 2) - 1)
    assert _value(HybridL1L2Loss(delta=delta, reduction="sum"), syn, obs) == pytest.approx(
        delta ** 2 * j_f, rel=RTOL)
    assert _value(HybridL1L2Loss(delta=delta), syn, obs) == pytest.approx(
        delta ** 2 * j_f / r.size, rel=RTOL)


@pytest.mark.parametrize("delta", SCALES)
def test_hybrid_l1l2_is_delta2_times_brossier_eq8_and_aravkin2011_eq3(delta):
    """Brossier et al. (2010, eq. 8): c_i = (1 + |s_d dd_i|^2 / eps^2)^(1/2) - 1; Aravkin et al. (2011, eq. 3)."""
    syn, obs = _pair()
    dd, eps = (obs - syn).astype(complex), delta
    c = (1 + np.abs(dd) ** 2 / eps ** 2) ** 0.5 - 1
    h_sigma = np.sqrt(1 + ((syn - obs) / delta) ** 2) - 1
    got = _value(HybridL1L2Loss(delta=delta, reduction="sum"), syn, obs)
    assert got == pytest.approx(delta ** 2 * c.sum(), rel=RTOL)
    assert got == pytest.approx(delta ** 2 * h_sigma.sum(), rel=RTOL)


@pytest.mark.parametrize("delta", SCALES)
def test_hybrid_l1l2_gradient_is_delta2_times_brossier_eq10(delta):
    """Brossier et al. (2010, eq. 10): r_i = dd_i* / (eps^2 (1 + |s_d dd_i|^2 / eps^2)^(1/2))."""
    syn, obs = _pair()
    dd, eps = syn - obs, delta
    source = dd / (eps ** 2 * (1 + np.abs(dd) ** 2 / eps ** 2) ** 0.5)
    np.testing.assert_allclose(
        _grad(HybridL1L2Loss(delta=delta, reduction="sum"), syn, obs),
        delta ** 2 * source, rtol=1e-12, atol=1e-15)


@pytest.mark.parametrize("delta", SCALES)
def test_hybrid_l1l2_limits_are_delta2_times_bube_langan_eq16(delta):
    """Bube & Langan (1997, eq. 16): f ~ (r/sigma)^2 / 2 for small r, f ~ |r|/sigma for large r."""
    obs = np.zeros((NT, 1))
    small = np.full((NT, 1), 1e-4 * delta)
    large = np.full((NT, 1), 1e6 * delta)
    loss = HybridL1L2Loss(delta=delta, reduction="sum")
    # The next terms of the two expansions are of relative size (r/sigma)^2 / 4
    # and sigma/|r|, hence the tolerances.
    assert _value(loss, small, obs) == pytest.approx(
        delta ** 2 * np.sum(0.5 * (small / delta) ** 2), rel=1e-7)
    assert _value(loss, large, obs) == pytest.approx(
        delta ** 2 * np.sum(np.abs(large) / delta), rel=2e-6)


# --------------------------------------------------------------------------
# Student's t
# --------------------------------------------------------------------------
@pytest.mark.parametrize("nu", [1.0, 2.0, 3.0])
def test_student_t_is_aravkin2011_eq7_minus_constant(nu):
    """Aravkin et al. (2011, eq. 7): phi_T = (s + l)/2 sum_i log(s + r_i^2), l = 1."""
    syn, obs = _pair()
    s, ell = nu, 1.0
    r = obs - syn
    phi_t = 0.5 * (s + ell) * np.sum(np.log(s + r ** 2))
    const = 0.5 * (nu + 1) * r.size * math.log(nu)
    assert _value(StudentTLoss(nu=nu, sigma=1.0, reduction="sum"), syn, obs) == pytest.approx(
        phi_t - const, rel=RTOL, abs=1e-12)
    assert _value(StudentTLoss(nu=nu, sigma=1.0), syn, obs) == pytest.approx(
        (phi_t - const) / r.size, rel=RTOL, abs=1e-14)


@pytest.mark.parametrize("nu", [1.0, 2.0, 3.0])
def test_student_t_gradient_is_derivative_of_aravkin2011_eq7(nu):
    """Derivative of Aravkin et al. (2011, eq. 7): (s + l) r_i / (s + r_i^2); twice the printed eq. 9."""
    syn, obs = _pair()
    s, ell = nu, 1.0
    r = syn - obs
    d_eq7 = (s + ell) * r / (s + r ** 2)
    printed_eq9 = 0.5 * (s + ell) * r / (s + r ** 2)
    got = _grad(StudentTLoss(nu=nu, sigma=1.0, reduction="sum"), syn, obs)
    np.testing.assert_allclose(got, d_eq7, rtol=1e-12, atol=1e-15)
    np.testing.assert_allclose(got, 2.0 * printed_eq9, rtol=1e-12, atol=1e-15)
    # central differences of eq. 7 itself give the same factor
    h = 1e-6
    fd = 0.5 * (s + ell) * (np.log(s + (r + h) ** 2) - np.log(s + (r - h) ** 2)) / (2 * h)
    np.testing.assert_allclose(got, fd, rtol=1e-6, atol=1e-8)


@pytest.mark.parametrize("nu", [1.0, 2.0, 3.0])
def test_student_t_is_half_nu_plus_1_times_aravkin2013_eq7_1(nu):
    """Aravkin et al. (2013, eq. 7.1): rho_s(x) = log(1 + x^2 / nu)."""
    syn, obs = _pair()
    x = syn - obs
    rho_s = np.log(1 + x ** 2 / nu)
    assert _value(StudentTLoss(nu=nu, sigma=1.0, reduction="sum"), syn, obs) == pytest.approx(
        0.5 * (nu + 1) * rho_s.sum(), rel=RTOL)


@pytest.mark.parametrize("nu,sigma", [(1.0, 0.3), (2.0, 1.0), (3.0, 2.5)])
def test_student_t_full_nll_is_minus_log_density(nu, sigma):
    """full_nll=True is minus the log of the Student's t density with scale sigma."""
    syn, obs = _pair()
    nll = -scipy.stats.t.logpdf(syn - obs, df=nu, loc=0.0, scale=sigma)
    assert _value(StudentTLoss(nu=nu, sigma=sigma, full_nll=True, reduction="sum"),
                  syn, obs) == pytest.approx(nll.sum(), rel=RTOL)


@pytest.mark.parametrize("sigma", SCALES)
def test_student_t_nu1_is_2_over_sigma2_times_cauchy(sigma):
    """nu = 1: log(1 + (r/sigma)^2) = (2 / sigma^2) x c^2 x Crase et al. (1990, eq. 4), c = sigma."""
    syn, obs = _pair()
    w_cauchy = 0.5 * np.log(1 + ((obs - syn) / sigma) ** 2)
    assert _value(StudentTLoss(nu=1.0, sigma=sigma, reduction="sum"), syn, obs) == pytest.approx(
        2.0 * w_cauchy.sum(), rel=RTOL)


# --------------------------------------------------------------------------
# Cauchy, Geman-McClure, Tukey
# --------------------------------------------------------------------------
@pytest.mark.parametrize("c", SCALES)
def test_cauchy_is_c2_times_crase_eq4(c):
    """Crase et al. (1990, eqs. 1 and 4): W = 1/2 ln{1 + [(d - f(m)) / sigma]^2}, sigma = c."""
    syn, obs = _pair()
    sigma = c
    s_m = np.sum(0.5 * np.log(1 + ((obs - syn) / sigma) ** 2))
    assert _value(CauchyLoss(c=c, reduction="sum"), syn, obs) == pytest.approx(
        c ** 2 * s_m, rel=RTOL)
    assert _value(CauchyLoss(c=c), syn, obs) == pytest.approx(
        c ** 2 * s_m / syn.size, rel=RTOL)


@pytest.mark.parametrize("c", SCALES)
def test_cauchy_gradient_is_c2_times_crase_eq14(c):
    """Crase et al. (1990, eq. 14): weighted residual (1/sigma) (r/sigma) / [1 + (r/sigma)^2]."""
    syn, obs = _pair()
    r, sigma = syn - obs, c
    weighted = (1 / sigma) * (r / sigma) / (1 + (r / sigma) ** 2)
    np.testing.assert_allclose(
        _grad(CauchyLoss(c=c, reduction="sum"), syn, obs),
        c ** 2 * weighted, rtol=1e-12, atol=1e-15)


@pytest.mark.parametrize("c", SCALES)
def test_geman_mcclure_is_c2_times_charbonnier_table1_phi_gm(c):
    """Charbonnier et al. (1997, Table I): phi_GM(t) = t^2 / (1 + t^2)."""
    syn, obs = _pair()
    t = (syn - obs) / c
    phi_gm = t ** 2 / (1 + t ** 2)
    assert _value(GemanMcClureLoss(c=c, reduction="sum"), syn, obs) == pytest.approx(
        c ** 2 * phi_gm.sum(), rel=RTOL)


@pytest.mark.parametrize("c", SCALES)
def test_geman_mcclure_is_c2_times_geman_mcclure_eq43_plus_one(c):
    """Geman & McClure (1985, eq. 4.3): Phi(xi) = -1 / (1 + (xi/delta)^2), delta = c."""
    syn, obs = _pair()
    big_phi = -1.0 / (1 + ((syn - obs) / c) ** 2)
    assert _value(GemanMcClureLoss(c=c, reduction="sum"), syn, obs) == pytest.approx(
        c ** 2 * (big_phi + 1).sum(), rel=RTOL)


@pytest.mark.parametrize("c", SCALES)
def test_tukey_matches_docstring_formula(c):
    """Docstring formula: c^2/6 (1 - [1 - (r/c)^2]^3) for |r| <= c, c^2/6 beyond."""
    syn, obs = _pair()
    r = syn - obs
    rho = np.where(np.abs(r) <= c,
                   c ** 2 / 6 * (1 - (1 - (r / c) ** 2) ** 3),
                   c ** 2 / 6)
    assert _value(TukeyLoss(c=c, reduction="sum"), syn, obs) == pytest.approx(
        rho.sum(), rel=RTOL)
    # derivative: r [1 - (r/c)^2]^2 inside the cut-off, zero beyond
    psi = np.where(np.abs(r) <= c, r * (1 - (r / c) ** 2) ** 2, 0.0)
    np.testing.assert_allclose(
        _grad(TukeyLoss(c=c, reduction="sum"), syn, obs), psi, rtol=1e-12, atol=1e-15)


@pytest.mark.parametrize("c", SCALES)
def test_tukey_gradient_is_c_times_beaton_tukey_psi(c):
    """Beaton & Tukey (1974, p. 151): psi(u) = u w(u), w(u) = (1 - u^2)^2 for |u| <= 1, 0 else."""
    syn, obs = _pair()
    u = (syn - obs) / c
    w = np.where(np.abs(u) <= 1, (1 - u ** 2) ** 2, 0.0)
    np.testing.assert_allclose(
        _grad(TukeyLoss(c=c, reduction="sum"), syn, obs), c * u * w,
        rtol=1e-12, atol=1e-15)
