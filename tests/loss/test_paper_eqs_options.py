"""Options of existing losses against the equations of their papers.

* ``positive="softplus"`` (W1, W2, Sinkhorn): Qiu (2021), eqs. 43-44.
* ``Wasserstein2Loss(positive="split")``: positive and negative parts compared
  separately (Engquist & Froese 2014, section 2.1).
* ``Wasserstein1Loss(positive="mainini")``: W1(f+ + g-, f- + g+) (Engquist &
  Yang 2019, eqs. 16-20).
* ``FrequencyDomainL2Loss(alpha=...)``: |omega|^alpha weight (Izzatullah &
  Alkhalifah 2022, eqs. 2 and 5).
* ``AWILoss(normalize=False)``: MSWI objective (Symes 2024, eqs. 6-7).

The references are written in numpy (or scipy) independently of the
implementation.
"""
from __future__ import annotations

import math

import numpy as np
import pytest
import torch
from scipy.stats import wasserstein_distance

from sweepx.loss import (
    AWILoss,
    FrequencyDomainL2Loss,
    SinkhornLoss,
    Wasserstein1Loss,
    Wasserstein2Loss,
)
from sweepx.loss._utils import positive_transform


def _ricker(t, t0, f0):
    a = (math.pi * f0 * (t - t0)) ** 2
    return (1 - 2 * a) * np.exp(-a)


def _as(x):
    return torch.as_tensor(np.ascontiguousarray(x), dtype=torch.float64)


# --------------------------------------------------------------- softplus
@pytest.mark.parametrize("beta", [0.5, 1.0, 2.0, -3.0])
def test_softplus_is_eq43(beta):
    x = np.linspace(-4, 4, 101)
    ref = np.log1p(np.exp(beta * x)) / abs(beta)                     # Qiu 2021, eq. 43
    out = positive_transform(_as(x), "softplus", beta=beta).numpy()
    np.testing.assert_allclose(out, ref, rtol=1e-13, atol=1e-15)


def test_softplus_limits_eq44_and_no_overflow():
    x = _as(np.linspace(-3, 3, 61))
    for beta in (50.0, 500.0):
        # eq. 44: beta -> +inf gives u+, beta -> -inf gives u-; the error is
        # at most log(2) / |beta| (attained at u = 0).
        up = positive_transform(x, "softplus", beta=beta)
        un = positive_transform(x, "softplus", beta=-beta)
        assert float((up - x.clamp_min(0)).abs().max()) <= math.log(2) / beta + 1e-15
        assert float((un - (-x).clamp_min(0)).abs().max()) <= math.log(2) / beta + 1e-15
    big = positive_transform(_as([1e3, -1e3]), "softplus", beta=10.0)
    assert torch.isfinite(big).all() and float(big[0]) == pytest.approx(1e3)


@pytest.mark.parametrize("cls", [Wasserstein1Loss, Wasserstein2Loss, SinkhornLoss])
def test_beta_only_with_softplus(cls):
    with pytest.raises(ValueError):
        cls(beta=2.0)
    with pytest.raises(ValueError):
        cls(positive="softplus", beta=0.0)


def test_softplus_option_equals_encoding_then_square():
    """Softplus differs from the square option only in the encoding."""
    t = np.arange(200) * 4e-3
    s, o = _as(_ricker(t, 0.3, 8.0)), _as(_ricker(t, 0.36, 8.0))
    beta = 2.0
    es = positive_transform(s, "softplus", beta=beta)
    eo = positive_transform(o, "softplus", beta=beta)
    w = Wasserstein2Loss(positive="softplus", beta=beta, dt=4e-3, n_quantiles=512)(s, o)
    ref = Wasserstein2Loss(positive="square", dt=4e-3, n_quantiles=512)(es.sqrt(), eo.sqrt())
    assert float(w) == pytest.approx(float(ref), rel=1e-12)


# ------------------------------------------------------------------ split
def test_split_of_a_shifted_wavelet_is_the_squared_shift():
    """W2^2 of a translated density is the squared shift, for each part."""
    dt = 1e-3
    t = np.arange(2000) * dt
    tau = 0.137
    f, g = _ricker(t, 1.0 + tau, 6.0), _ricker(t, 1.0, 6.0)
    val = Wasserstein2Loss(positive="split", dt=dt, n_quantiles=8192)(_as(f), _as(g))
    # 1/2 (W2^2(f+, g+) + W2^2(f-, g-)) with unit-mass parts.
    assert float(val) == pytest.approx(tau ** 2, rel=2e-3)


def test_split_is_the_sum_of_the_parts():
    rng = np.random.default_rng(0)
    t = np.arange(300) * 2e-3
    f = _ricker(t, 0.25, 15.0) + 0.05 * rng.standard_normal(t.size)
    g = 0.7 * _ricker(t, 0.31, 12.0)
    w = lambda a, b: float(Wasserstein2Loss(positive="abs", dt=2e-3, n_quantiles=1024)(_as(a), _as(b)))
    ref = w(np.maximum(f, 0), np.maximum(g, 0)) + w(np.maximum(-f, 0), np.maximum(-g, 0))
    val = float(Wasserstein2Loss(positive="split", dt=2e-3, n_quantiles=1024)(_as(f), _as(g)))
    assert val == pytest.approx(ref, rel=1e-12)


# ---------------------------------------------------------------- Mainini
def test_mainini_is_w1_of_the_cross_sums():
    """W1(f+ + g-, f- + g+) (Engquist & Yang 2019, eq. 16), checked with scipy."""
    dt = 2e-3
    t = np.arange(400) * dt
    f = _ricker(t, 0.30, 10.0) + 0.3 * _ricker(t, 0.55, 7.0)
    g = 1.2 * _ricker(t, 0.36, 10.0)
    # Make the two cross sums balanced: equal integrals of f and g.
    g = g - (g.sum() - f.sum()) / t.size
    mu = np.maximum(f, 0) + np.maximum(-g, 0)
    nu = np.maximum(-f, 0) + np.maximum(g, 0)
    assert mu.sum() == pytest.approx(nu.sum(), rel=1e-12)
    ref = wasserstein_distance(t, t, mu, nu) * mu.sum() * dt          # unnormalised W1
    val = float(Wasserstein1Loss(positive="mainini", dt=dt)(_as(f), _as(g)))
    assert val == pytest.approx(ref, rel=2e-3)


def test_mainini_of_shifted_positive_pulses_is_mass_times_shift():
    dt = 1e-3
    t = np.arange(1000) * dt
    f, g = 2.0 * np.exp(-0.5 * ((t - 0.62) / 0.03) ** 2), 2.0 * np.exp(-0.5 * ((t - 0.5) / 0.03) ** 2)
    mass = f.sum() * dt
    val = float(Wasserstein1Loss(positive="mainini", dt=dt)(_as(f), _as(g)))
    assert val == pytest.approx(mass * 0.12, rel=1e-6)


def test_mainini_and_split_are_option_specific():
    with pytest.raises(ValueError):
        Wasserstein2Loss(positive="mainini")
    with pytest.raises(ValueError):
        Wasserstein1Loss(positive="split")


# ------------------------------------------------------------------ omega
@pytest.mark.parametrize("alpha", [-2.0, -1.0, 1.0, 2.0])
def test_omega_weight_is_eq2(alpha):
    rng = np.random.default_rng(1)
    nt, dt = 64, 4e-3
    s, o = rng.standard_normal((nt, 3)), rng.standard_normal((nt, 3))
    R = np.fft.rfft(s - o, axis=0)
    omega = 2 * np.pi * np.arange(R.shape[0]) / (nt * dt)
    w = np.zeros_like(omega)
    w[1:] = omega[1:] ** alpha                       # Izzatullah & Alkhalifah 2022, eq. 2
    ref = 0.5 * (w[:, None] * np.abs(R) ** 2).sum()  # eq. 5 on the one-sided spectrum
    val = FrequencyDomainL2Loss(alpha=alpha, dt=dt, reduction="sum")(_as(s), _as(o))
    assert float(val) == pytest.approx(ref, rel=1e-12)


def test_omega_alpha_zero_is_the_default_bit_for_bit():
    rng = np.random.default_rng(2)
    s, o = _as(rng.standard_normal((50, 4))), _as(rng.standard_normal((50, 4)))
    assert torch.equal(FrequencyDomainL2Loss(alpha=0.0)(s, o), FrequencyDomainL2Loss()(s, o))


def test_omega_dt_only_with_alpha():
    with pytest.raises(ValueError):
        FrequencyDomainL2Loss(dt=4e-3)
    with pytest.raises(ValueError):
        FrequencyDomainL2Loss(alpha=-2.0, dt=0.0)


# ------------------------------------------------------------------- MSWI
def _awi_reference(a, b, dt, mu, normalize):
    """Dense normal equations of the filter v with a * v ~ b (lags -L..L)."""
    nt = a.size
    L = nt - 1
    r = np.array([np.dot(a[: nt - k], a[k:]) for k in range(nt)])
    lags = np.arange(-L, L + 1)
    R = np.array([[r[abs(i - j)] if abs(i - j) < nt else 0.0 for j in lags] for i in lags])
    R += mu * r[0] * np.eye(lags.size)
    c = np.array([np.dot(a[max(0, -l): nt - max(0, l)], b[max(0, l): nt - max(0, -l)]) for l in lags])
    v = np.linalg.solve(R, c)                        # Symes 2024, eq. 6
    T2 = (lags * dt) ** 2
    num = (T2 * v * v).sum()
    return 0.5 * num / (v * v).sum() if normalize else 0.5 * num


@pytest.mark.parametrize("normalize", [False, True])
def test_mswi_is_eq7(normalize):
    dt = 4e-3
    t = np.arange(40) * dt
    syn = np.stack([_ricker(t, 0.06, 15.0), _ricker(t, 0.08, 12.0)], -1)
    obs = np.stack([_ricker(t, 0.09, 15.0), 0.6 * _ricker(t, 0.07, 12.0)], -1)
    ref = sum(_awi_reference(syn[:, i], obs[:, i], dt, 0.01, normalize) for i in range(2))
    val = AWILoss(dt=dt, direction="syn", normalize=normalize, reduction="sum")(_as(syn), _as(obs))
    assert float(val) == pytest.approx(ref, rel=1e-8)


def test_mswi_scales_with_the_squared_amplitude_ratio():
    dt = 4e-3
    t = np.arange(60) * dt
    s, o = _as(_ricker(t, 0.1, 12.0)), _as(_ricker(t, 0.13, 12.0))
    # With direction="syn" the stabiliser depends on the synthetic only, so the
    # filter is linear in the observed trace.
    m = AWILoss(dt=dt, direction="syn", normalize=False)
    assert float(m(s, 3.0 * o)) == pytest.approx(9.0 * float(m(s, o)), rel=1e-9)
