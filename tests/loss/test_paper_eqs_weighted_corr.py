"""Weighted norm of the correlation against van Leeuwen & Mulder (2010).

* Value: eq. 6 (correlation) and eq. 12 (weighted norm) with the weights of
  eqs. 14 and 15, written out sample by sample in numpy.
* Eq. 13 (A4): the misfit of one event shifted by Delta T is the integral of
  B(t + Delta T) chi(t) with B = W^2 and chi = F^2.
* Eq. 16 (A7): with the linear weight and an even chi, the misfit is
  Delta T^2 ||F||^2 + ||W F||^2.
* Appendix A: zero shift is the minimum (linear weight) or maximum
  (Gaussian weight) for identical spectra and for spectra rotated by pi/2.
* Eq. B3: the adjoint source, with the factor 2 of the derivative of the
  square.
"""
from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from sweepx.loss import WeightedCorrelationLoss, weighted_correlation_loss

DT, NT = 1e-3, 600
C0 = 300                              # centre of the source signatures (sample)


def _signatures(theta: float, half: int = 120):
    """10 Hz Ricker wavelet w centred on sample C0 and the same wavelet with
    its spectrum multiplied by exp(i theta sign(omega)) (eq. 4), both cut to
    |t - C0| <= half samples.  For theta = 0 or pi/2 the cut keeps w even and
    the rotated one even or odd about C0, so chi = F^2 is exactly even."""
    n = 4096
    tau = (np.arange(n) - n // 2) * DT
    a = (math.pi * 10.0 * tau) ** 2
    ricker = (1 - 2 * a) * np.exp(-a)
    spec = np.fft.fft(np.fft.ifftshift(ricker))
    rot = np.fft.fftshift(np.fft.ifft(spec * np.exp(1j * theta * np.sign(np.fft.fftfreq(n)))).real)
    w, g = np.zeros(NT), np.zeros(NT)
    k = np.arange(-half, half + 1)
    w[C0 + k] = ricker[n // 2 + k]
    g[C0 + k] = rot[n // 2 + k]
    if theta in (0.0, math.pi / 2):
        sym = 1.0 if theta == 0.0 else -1.0
        g[C0 + k] = 0.5 * (g[C0 + k] + sym * g[C0 - k])
    return w, g


def _corr(syn, obs):
    """Eq. 6, C(tau_k) = sum_t syn(t) obs(t + k) dt, k = -(nt-1) .. nt-1."""
    nt = len(syn)
    c = np.zeros(2 * nt - 1)
    for k in range(-(nt - 1), nt):
        lo, hi = max(0, -k), min(nt, nt - k)
        c[k + nt - 1] = np.dot(syn[lo:hi], obs[lo + k:hi + k]) * DT
    return c


def _w2(weight, t0, nt=NT):
    tau = np.arange(-(nt - 1), nt) * DT
    if weight == "linear":
        return np.where(np.abs(tau) <= t0, tau, 0.0) ** 2           # eq. 14
    return np.exp(-(tau / t0) ** 2) ** 2                            # eq. 15


def _data(a):
    return torch.as_tensor(np.atleast_2d(a).T.copy())[None, :, :, None]


def _loss(weight, t0, **kw):
    return WeightedCorrelationLoss(t0=t0, weight=weight, dt=DT, reduction="none", **kw)


@pytest.mark.parametrize("weight,t0", [("linear", 0.08), ("linear", 1.0), ("gaussian", 0.02), ("gaussian", 0.3)])
def test_value_is_van_leeuwen_eq12(weight, t0):
    rng = np.random.default_rng(0)
    syn, obs = rng.standard_normal((2, 3, NT // 4))
    got = WeightedCorrelationLoss(t0=t0, weight=weight, dt=DT, reduction="none")(
        _data(syn), _data(obs)).flatten().numpy()
    nt = NT // 4
    want = [(_w2(weight, t0, nt) * _corr(s, o) ** 2).sum() * DT for s, o in zip(syn, obs)]
    sign = 1.0 if weight == "linear" else -1.0
    np.testing.assert_allclose(got, sign * np.array(want), rtol=1e-12)


@pytest.mark.parametrize("theta", [0.0, math.pi / 2, math.pi / 3])
@pytest.mark.parametrize("weight,t0", [("linear", 0.1), ("gaussian", 0.05)])
def test_shifted_event_is_van_leeuwen_eq13(weight, t0, theta):
    """phi_W(Delta T) = sum_t B(t + Delta T) chi(t) dt with chi = F^2, F the
    correlation of the two signatures (eqs. 13 and A4)."""
    w, g = _signatures(theta)
    F = _corr(w, g)
    loss = _loss(weight, t0)
    sign = 1.0 if weight == "linear" else -1.0
    for k in (-40, 0, 25, 90):
        obs = np.roll(g, k)
        got = sign * float(loss(_data(w), _data(obs)))
        B = np.roll(_w2(weight, t0), -k)                            # B(t + k dt)
        assert got == pytest.approx((B * F ** 2).sum() * DT, rel=1e-10)


@pytest.mark.parametrize("theta", [0.0, math.pi / 2])
def test_linear_weight_is_van_leeuwen_eq16(theta):
    """phi_W1(Delta T) = Delta T^2 ||F||^2 + ||W F||^2 for an even chi, with t0
    beyond every lag (eqs. 16 and A7)."""
    w, g = _signatures(theta)
    F = _corr(w, g)
    lag = np.arange(-(NT - 1), NT) * DT
    loss = _loss("linear", NT * DT)
    nF2 = (F ** 2).sum() * DT
    nWF2 = (lag ** 2 * F ** 2).sum() * DT
    for k in (-60, -7, 0, 33, 100):
        got = float(loss(_data(w), _data(np.roll(g, k))))
        assert got == pytest.approx((k * DT) ** 2 * nF2 + nWF2, rel=1e-10)


def _scan(weight, t0, theta, shifts):
    w, g = _signatures(theta)
    obs = np.stack([np.roll(g, k) for k in shifts])
    return _loss(weight, t0)(_data(np.repeat(w[None], len(shifts), 0)), _data(obs)).flatten().numpy()


@pytest.mark.parametrize("weight,t0,theta", [
    ("linear", 0.6, 0.0), ("linear", 0.6, math.pi / 2),
    ("gaussian", 1.0, 0.0), ("gaussian", 1.0, math.pi / 2),
    ("gaussian", 0.1, 0.0), ("gaussian", 0.1, math.pi / 2),
    ("gaussian", 0.01, 0.0),
])
def test_zero_shift_is_the_extremum_of_appendix_a(weight, t0, theta):
    """For even chi, Delta T = 0 is the minimum of the linear weight and the
    maximum of the Gaussian weight (the minimum of the returned -phi)."""
    shifts = np.arange(-120, 121, 2)
    assert shifts[np.argmin(_scan(weight, t0, theta, shifts))] == 0


def test_narrow_gaussian_weight_has_side_maxima_as_in_figure_2c():
    """Figure 2(c), t0 = 0.01 s with the spectra rotated by pi/2: the norm
    has two maxima near +-0.02 s and a local minimum at zero shift ("local
    maxima, indicating that t0 is too small"), so the statement of
    Appendix A that zero is the only stationary point needs a wide enough
    weight."""
    shifts = np.arange(-60, 61)
    phi = -_scan("gaussian", 0.01, math.pi / 2, shifts)
    peaks = shifts[1:-1][(phi[1:-1] > phi[:-2]) & (phi[1:-1] > phi[2:])]
    assert phi[60] < phi[59] and phi[60] < phi[61]                  # zero shift
    assert len(peaks) == 2 and peaks[0] == -peaks[1] and 15 <= peaks[1] <= 25


@pytest.mark.parametrize("weight,t0", [("linear", 0.05), ("gaussian", 0.03)])
def test_adjoint_source_is_twice_van_leeuwen_eqB3(weight, t0):
    """d phi_W / d syn(t) = 2 sum_tau W(tau)^2 C(tau) obs(t + tau) dt dt; eq. B3
    writes it without the factor 2."""
    rng = np.random.default_rng(1)
    nt = 80
    syn, obs = rng.standard_normal((2, nt))
    x = _data(syn).requires_grad_(True)
    (g,) = torch.autograd.grad(_loss(weight, t0)(x, _data(obs)).sum(), x)
    c = _corr(syn, obs)
    w2 = _w2(weight, t0, nt)
    want = np.zeros(nt)
    for t in range(nt):
        for k in range(-(nt - 1), nt):
            if 0 <= t + k < nt:
                want[t] += 2 * w2[k + nt - 1] * c[k + nt - 1] * obs[t + k] * DT * DT
    sign = 1.0 if weight == "linear" else -1.0
    np.testing.assert_allclose(g.flatten().numpy(), sign * want, rtol=1e-10, atol=1e-18)


def test_value_scales_with_both_amplitudes_squared():
    rng = np.random.default_rng(2)
    syn, obs = rng.standard_normal((2, 2, 50))
    for weight in ("linear", "gaussian"):
        loss = _loss(weight, 0.01)
        base = loss(_data(syn), _data(obs))
        assert torch.allclose(loss(_data(3 * syn), _data(0.5 * obs)), 2.25 * base, rtol=1e-12)


def test_functional_and_arguments():
    rng = np.random.default_rng(3)
    syn, obs = (_data(a) for a in rng.standard_normal((2, 2, 40)))
    a = weighted_correlation_loss(syn, obs, t0=0.01, weight="gaussian", dt=DT)
    b = WeightedCorrelationLoss(t0=0.01, weight="gaussian", dt=DT)(syn, obs)
    assert torch.equal(a, b)
    with pytest.raises(ValueError):
        WeightedCorrelationLoss(t0=0.1, weight="box")
    with pytest.raises(ValueError):
        WeightedCorrelationLoss(t0=0.0)
    with pytest.raises(ValueError):
        WeightedCorrelationLoss(t0=0.1, dt=-1.0)
    with pytest.raises(TypeError):
        WeightedCorrelationLoss()
