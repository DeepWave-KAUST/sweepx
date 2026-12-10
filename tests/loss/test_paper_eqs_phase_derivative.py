"""Phase-derivative misfit against the equations of Choi & Alkhalifah (2013).

* eqs. 2, 9 and 12: DPAF equals Im[(dU/dw) / U] with dU/dw from central
  differences of the damped transform in w, and does not depend on the sign
  convention of the Fourier transform;
* eq. 10: for an impulse at tau, DPAF = tau for every frequency and damping;
  with strong damping, a later arrival hardly moves it;
* eq. 13: the value is 1/2 sum (DPAF_u - DPAF_d)^2 over traces and pairs;
* double precision inside: single-precision data with a damping that
  underflows in single precision still give the arrival time.
"""
from __future__ import annotations

import numpy as np
import pytest
import torch

from sweepx.loss import PhaseDerivativeLoss

DT = 0.004


def _damped_transform(u, f, alpha, sign=1.0):
    t = np.arange(u.shape[0]) * DT
    return np.sum(u * np.exp(-alpha * t) * np.exp(sign * 2j * np.pi * f * t))


def _as_data(*traces):
    return torch.tensor(np.stack(traces, -1))[None, :, :, None]


def _trace(seed=0, nt=120):
    rng = np.random.default_rng(seed)
    u = np.zeros(nt)
    u[20:] = rng.standard_normal(nt - 20) * np.exp(-np.arange(nt - 20) / 25.0)
    return u


@pytest.mark.parametrize("f,alpha", [(2.0, 0.0), (5.0, 10.0), (12.5, 30.0)])
def test_dpaf_is_eq9_with_eq12(f, alpha):
    u = _trace()
    h = 1e-4                                     # step in Hz
    dU = (_damped_transform(u, f + h, alpha) - _damped_transform(u, f - h, alpha)) / (2 * h)
    dU /= 2 * np.pi                              # d/dw = d/df / (2 pi)
    ref = np.imag(dU / _damped_transform(u, f, alpha))              # eq. 9
    # the opposite sign convention gives the same value
    dUm = (_damped_transform(u, f + h, alpha, -1) - _damped_transform(u, f - h, alpha, -1)) / (4 * np.pi * h)
    assert np.imag(dUm / _damped_transform(u, f, alpha, -1)) == pytest.approx(-ref, rel=1e-6)
    t = np.arange(u.size) * DT
    re_ratio = np.real(_damped_transform(u * t, f, alpha, -1) / _damped_transform(u, f, alpha, -1))
    assert re_ratio == pytest.approx(ref, rel=1e-6)
    val = PhaseDerivativeLoss(f, alpha, dt=DT).phase_derivative(_as_data(u))
    assert float(val[0, 0, 0, 0]) == pytest.approx(ref, rel=1e-6)


def test_impulse_gives_its_time_eq10():
    nt, n0 = 200, 63
    u = np.zeros(nt)
    u[n0] = -2.5
    loss = PhaseDerivativeLoss([0.5, 3.0, 17.0], [0.0, 2.0, 40.0], dt=DT)
    tau = loss.phase_derivative(_as_data(u))
    np.testing.assert_allclose(tau.numpy(), n0 * DT, rtol=1e-12)


def test_strong_damping_keeps_the_first_arrival():
    nt = 250
    u = np.zeros(nt)
    u[50], u[125] = 1.0, 3.0                      # 0.2 s, and a larger event at 0.5 s
    f, alpha = 5.0, 40.0
    s = -alpha + 2j * np.pi * f
    ref = np.real((0.2 * np.exp(s * 0.2) + 3 * 0.5 * np.exp(s * 0.5))
                  / (np.exp(s * 0.2) + 3 * np.exp(s * 0.5)))
    tau = float(PhaseDerivativeLoss(f, alpha, dt=DT).phase_derivative(_as_data(u))[0, 0, 0, 0])
    assert tau == pytest.approx(ref, rel=1e-12)
    assert abs(tau - 0.2) < 2e-5
    tau0 = float(PhaseDerivativeLoss(f, 0.0, dt=DT).phase_derivative(_as_data(u))[0, 0, 0, 0])
    assert abs(tau0 - 0.2) > 0.1                  # without damping the later event dominates


def test_shift_moves_dpaf_by_the_shift():
    u = _trace(1, nt=200)
    u[150:] = 0.0
    k = 9
    v = np.roll(u, k)
    loss = PhaseDerivativeLoss([1.0, 4.0, 9.0], [0.0, 5.0, 20.0], dt=DT)
    d = loss.phase_derivative(_as_data(v)) - loss.phase_derivative(_as_data(u))
    np.testing.assert_allclose(d.numpy(), k * DT, rtol=1e-10)


def test_value_is_eq13_summed_over_pairs():
    u = np.stack([_trace(2), _trace(3), _trace(4)], -1)
    d = np.stack([_trace(5), _trace(6), _trace(7)], -1)
    freqs, damping = [2.0, 6.0], [0.0, 8.0, 25.0]
    ref = 0.0
    t = np.arange(u.shape[0]) * DT
    for a in damping:
        for f in freqs:
            for j in range(3):
                tu = np.real(_damped_transform(u[:, j] * t, f, a) / _damped_transform(u[:, j], f, a))
                td = np.real(_damped_transform(d[:, j] * t, f, a) / _damped_transform(d[:, j], f, a))
                ref += 0.5 * (tu - td) ** 2                         # eq. 13
    U, D = torch.tensor(u)[None, ..., None], torch.tensor(d)[None, ..., None]
    total = PhaseDerivativeLoss(freqs, damping, dt=DT, reduction="sum")(U, D)
    assert float(total) == pytest.approx(ref, rel=1e-10)
    mean = PhaseDerivativeLoss(freqs, damping, dt=DT)(U, D)
    assert float(mean) == pytest.approx(ref / (3 * 6), rel=1e-10)
    none = PhaseDerivativeLoss(freqs, damping, dt=DT, reduction="none")(U, D)
    assert tuple(none.shape) == (1, 6, 3, 1)


def test_single_precision_data_with_strong_damping():
    nt, n0 = 1000, 750                            # arrival at 3 s
    u = np.zeros(nt)
    u[n0] = 1.0
    x = _as_data(u).float()
    assert float(torch.exp(torch.tensor(-40.0 * 3.0, dtype=torch.float32))) == 0.0
    loss = PhaseDerivativeLoss(5.0, 40.0, dt=DT)
    tau = float(loss.phase_derivative(x)[0, 0, 0, 0])
    assert tau == pytest.approx(n0 * DT, rel=1e-12)
    y = _as_data(np.roll(u, 5)).float().requires_grad_(True)
    val = loss(y, x)
    assert val.dtype == torch.float32 and float(val.detach()) > 0
    # Before the arrival the derivative grows like exp(40 (3 s - t)) and leaves
    # the single-precision range; a mute before the first arrival zeroes it.
    (g,) = torch.autograd.grad(val, y)
    assert not torch.isfinite(g[0, 0, 0, 0])
    mask = torch.zeros_like(x)
    mask[:, n0 - 50:] = 1.0
    masked = PhaseDerivativeLoss(5.0, 40.0, dt=DT, mask=mask)
    (g,) = torch.autograd.grad(masked(y, x), y)
    assert torch.isfinite(g).all()
    assert float(g[0, : n0 - 50].abs().max()) == 0.0
    assert float(g[0, n0:].abs().max()) > 0.0


def test_rejects_bad_arguments():
    with pytest.raises(ValueError):
        PhaseDerivativeLoss([], 10.0, dt=DT)
    with pytest.raises(ValueError):
        PhaseDerivativeLoss(5.0, -1.0, dt=DT)
    with pytest.raises(ValueError):
        PhaseDerivativeLoss(5.0, 1.0, dt=0.0)
