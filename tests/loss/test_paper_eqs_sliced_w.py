"""Sliced Wasserstein misfit against the equations of Chen & Peter (2018).

* the linear Radon transform is the slant stack sum_r d(x_r, tau + p x_r),
  with linear interpolation and zero outside the record;
* eqs. 1 and 2: each slope slice is exp(c Rd) normalised to unit sum and the
  slices are compared with the 1-D quadratic Wasserstein distance, written
  out here with numpy quantile functions;
* with one receiver at zero offset and slope 0 the misfit is the trace W2 of
  exp(c d), i.e. Wasserstein2Loss(positive="exp") of c d;
* a common time shift s of a gather gives 1/2 s^2 for every slope once c is
  large enough that the events carry the mass.
"""
from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from sweepx.loss import SlicedWassersteinLoss, Wasserstein2Loss

DT = 0.004


def _gather(nt=150, nr=5, seed=0):
    rng = np.random.default_rng(seed)
    x = np.zeros((nt, nr))
    x[20:120] = rng.standard_normal((100, nr))
    return x


def _radon_np(d, offsets, slopes):
    nt, nr = d.shape
    grid = np.arange(-1, nt + 1)
    out = np.zeros((len(slopes), nt))
    for i, p in enumerate(slopes):
        for r in range(nr):
            pos = np.arange(nt) + p * offsets[r] / DT
            out[i] += np.interp(pos, grid, np.r_[0.0, d[:, r], 0.0], left=0.0, right=0.0)
    return out


def test_radon_is_the_slant_stack():
    d = _gather()
    offsets = np.array([0.0, 30.0, 55.0, 100.0, 140.0])
    slopes = np.array([-3e-4, -1e-4, 0.0, 0.8e-4, 4e-4])
    loss = SlicedWassersteinLoss(offsets, slopes, dt=DT)
    R = loss.radon(torch.tensor(d)).numpy()[0, :, :, 0]
    np.testing.assert_allclose(R, _radon_np(d, offsets, slopes), rtol=1e-12, atol=1e-12)
    # integer moveouts: plain shifted sums
    k = np.array([0, 2, -3, 5, 1])
    p = 1e-4
    off = k * DT / p
    R1 = SlicedWassersteinLoss(off, [p], dt=DT).radon(torch.tensor(d)).numpy()[0, 0, :, 0]
    ref = np.zeros(d.shape[0])
    for r in range(5):
        for n in range(d.shape[0]):
            if 0 <= n + k[r] < d.shape[0]:
                ref[n] += d[n + k[r], r]
    np.testing.assert_allclose(R1, ref, rtol=1e-12, atol=1e-12)


def _half_w2_np(a, b, n_q):
    t = (np.arange(a.size + 1) - 1) * DT
    z = (np.arange(n_q) + 0.5) / n_q
    qa = np.interp(z, np.r_[0.0, np.cumsum(a)], t)
    qb = np.interp(z, np.r_[0.0, np.cumsum(b)], t)
    return 0.5 * np.mean((qa - qb) ** 2)


@pytest.mark.parametrize("c", [1.0, 4.0])
def test_value_is_eq1_and_eq2(c):
    u, d = _gather(seed=1), _gather(seed=2)
    offsets = np.linspace(0.0, 200.0, 5)
    slopes = np.linspace(-4e-4, 4e-4, 7)
    total = 0.0
    for Ru, Rd in zip(_radon_np(u, offsets, slopes), _radon_np(d, offsets, slopes)):
        a = np.exp(c * Ru - (c * Ru).max()); a /= a.sum()                        # eq. 1
        b = np.exp(c * Rd - (c * Rd).max()); b /= b.sum()
        total += _half_w2_np(a, b, 256)                                         # eq. 2
    U, D = torch.tensor(u), torch.tensor(d)
    val = SlicedWassersteinLoss(offsets, slopes, dt=DT, c=c, reduction="sum")(U, D)
    assert float(val) == pytest.approx(total, rel=1e-10)
    mean = SlicedWassersteinLoss(offsets, slopes, dt=DT, c=c)(U, D)
    assert float(mean) == pytest.approx(total / 7, rel=1e-10)
    none = SlicedWassersteinLoss(offsets, slopes, dt=DT, c=c, reduction="none")(U, D)
    assert none.shape == (7,)


def test_one_trace_one_slope_is_the_trace_w2_of_exp():
    u, d = _gather(nr=1, seed=3), _gather(nr=1, seed=4)
    c = 2.5
    U, D = torch.tensor(u), torch.tensor(d)
    sw = SlicedWassersteinLoss([0.0], [0.0], dt=DT, c=c)(U, D)
    w2 = Wasserstein2Loss(positive="exp", dt=DT)(c * U, c * D)
    assert float(sw) == pytest.approx(float(w2), rel=1e-12)


def test_common_shift_gives_half_shift_squared():
    nt, nr = 300, 8
    t = np.arange(nt) * DT
    offsets = 25.0 * np.arange(nr)
    gather = np.zeros((nt, nr))
    for r in range(nr):
        for t0, v, a in ((0.25, 2000.0, 1.0), (0.6, 2500.0, -0.7)):
            tt = np.sqrt(t0 ** 2 + (offsets[r] / v) ** 2)
            gather[:, r] += a * np.exp(-((t - tt) / 0.01) ** 2)
    k = 6
    shifted = np.roll(gather, k, axis=0)
    loss = SlicedWassersteinLoss(offsets, np.linspace(-2e-4, 2e-4, 5), dt=DT, c=60.0,
                                 reduction="none")
    val = loss(torch.tensor(shifted), torch.tensor(gather))
    np.testing.assert_allclose(val.numpy(), 0.5 * (k * DT) ** 2, rtol=1e-4)


def test_offsets_per_shot_and_checks():
    u = np.stack([_gather(seed=5), _gather(seed=6)])[..., None]
    d = np.stack([_gather(seed=7), _gather(seed=8)])[..., None]
    off = np.array([[0.0, 25.0, 50.0, 75.0, 100.0], [-50.0, -25.0, 0.0, 25.0, 50.0]])
    slopes = [-2e-4, 0.0, 3e-4]
    both = SlicedWassersteinLoss(off, slopes, dt=DT, reduction="none")(torch.tensor(u), torch.tensor(d))
    for s in range(2):
        one = SlicedWassersteinLoss(off[s], slopes, dt=DT, reduction="none")(
            torch.tensor(u[s:s + 1]), torch.tensor(d[s:s + 1]))
        np.testing.assert_allclose(both.numpy()[3 * s:3 * s + 3], one.numpy(), rtol=1e-12)
    with pytest.raises(ValueError):
        SlicedWassersteinLoss(off[0, :4], slopes, dt=DT)(torch.tensor(u), torch.tensor(d))
    with pytest.raises(ValueError):
        SlicedWassersteinLoss(off[0], [], dt=DT)
    with pytest.raises(ValueError):
        SlicedWassersteinLoss(off[0], slopes, dt=DT, c=0.0)
    with pytest.raises(ValueError):
        SlicedWassersteinLoss(off[0], slopes, dt=-1.0)


def test_masked_shot_is_left_out():
    u = np.stack([_gather(seed=9), _gather(seed=10)])[..., None]
    d = np.stack([_gather(seed=11), _gather(seed=12)])[..., None]
    m = np.ones_like(u)
    m[1] = 0.0
    off, slopes = np.linspace(0, 100, 5), [-1e-4, 1e-4]
    val = SlicedWassersteinLoss(off, slopes, dt=DT, mask=torch.tensor(m))(torch.tensor(u), torch.tensor(d))
    first = SlicedWassersteinLoss(off, slopes, dt=DT)(torch.tensor(u[:1]), torch.tensor(d[:1]))
    assert float(val) == pytest.approx(float(first), rel=1e-12)
    assert math.isfinite(float(val))
