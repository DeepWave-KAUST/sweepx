"""Source-independent and max-pooling envelope misfits against the equations
of their papers.

* :class:`SourceIndependentL2Loss`: Choi & Alkhalifah (2011), eqs. 3 and 5
  with ``np.convolve``, the source independence of eq. 4, and the gradient as
  the correlated residuals of eqs. 13 and 14.
* :class:`SourceIndependentCorrelationLoss`: Song et al. (2025), eq. 4, with
  ``np.convolve`` and the source independence that motivates it.
* :class:`MaxPoolEnvelopeLoss`: Mu et al. (2026), eqs. 2, 5, 6, 7 and 9, and
  shot patching (section 2.3), with the pooling written out in numpy.
"""
from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from sweepx.loss import (
    L2Loss,
    MaxPoolEnvelopeLoss,
    SourceIndependentCorrelationLoss,
    SourceIndependentL2Loss,
)
from sweepx.loss.max_pool_envelope import max_pool_envelope


def _gathers(ns=2, nt=50, nr=5, seed=0):
    rng = np.random.default_rng(seed)
    return rng.standard_normal((ns, nt, nr, 1)), rng.standard_normal((ns, nt, nr, 1))


# ------------------------------------------------- Choi & Alkhalifah 2011
@pytest.mark.parametrize("ref", [0, [3, 1], "mean"])
def test_si_l2_is_eq3_and_eq5(ref):
    u, d = _gathers()
    ns, nt, nr, _ = u.shape
    total = 0.0
    for s in range(ns):
        if ref == "mean":
            uk, dk = u[s, :, :, 0].mean(axis=1), d[s, :, :, 0].mean(axis=1)
        else:
            k = ref if isinstance(ref, int) else ref[s]
            uk, dk = u[s, :, k, 0], d[s, :, k, 0]
        for j in range(nr):
            r = np.convolve(u[s, :, j, 0], dk) - np.convolve(d[s, :, j, 0], uk)   # eq. 3
            r = r[:nt]                                         # lags of the record
            total += 0.5 * np.dot(r, r)                                           # eq. 5
    U, D = torch.tensor(u), torch.tensor(d)
    val = SourceIndependentL2Loss(ref_trace=ref, reduction="sum")(U, D)
    assert float(val) == pytest.approx(total, rel=1e-12)
    mean = SourceIndependentL2Loss(ref_trace=ref)(U, D)
    assert float(mean) == pytest.approx(total / (ns * nr), rel=1e-12)


@pytest.mark.parametrize("ref", [2, "mean"])
def test_si_l2_does_not_depend_on_the_wavelet_eq4(ref):
    """At the true model the two products are equal whatever the wavelets."""
    rng = np.random.default_rng(4)
    nt, nr = 120, 6
    green = np.zeros((nt, nr))
    for r in range(nr):
        for i in rng.choice(40, size=3, replace=False):
            green[10 + i, r] += rng.standard_normal()
    t = np.arange(25) * 4e-3
    w_true = (1 - 2 * (math.pi * 15 * (t - 0.05)) ** 2) * np.exp(-(math.pi * 15 * (t - 0.05)) ** 2)
    w_wrong = 3.0 * np.gradient(np.exp(-0.5 * ((t - 0.04) / 0.01) ** 2))
    conv = lambda w: np.stack([np.convolve(green[:, r], w)[:nt] for r in range(nr)], -1)
    obs, syn = torch.tensor(conv(w_true)), torch.tensor(conv(w_wrong))
    val = SourceIndependentL2Loss(ref_trace=ref, reduction="none")(syn, obs)
    # A uniform delay is a change of wavelet and cancels too; a moveout does not.
    moved = obs.clone()
    moved[:, 4] = torch.roll(obs[:, 4], 7)
    scale = float(SourceIndependentL2Loss(ref_trace=ref)(syn, moved))
    assert float(SourceIndependentL2Loss(ref_trace=ref)(syn, torch.roll(obs, 7, 0))) < 1e-12 * scale
    assert float(val.abs().max()) < 1e-12 * scale


@pytest.mark.parametrize("ref", [1, "mean"])
def test_si_l2_wavelet_cancels_for_events_cut_by_the_record_end(ref):
    """Events at the end of the record are cut differently by the two
    wavelets; the products still agree at the lags of the record."""
    rng = np.random.default_rng(7)
    nt, nr = 80, 4
    green = np.zeros((nt, nr))
    for r in range(nr):
        green[60 + 4 * r, r] = 1.0 + rng.random()
        green[20 + 3 * r, r] = -0.5
    t = np.arange(30) * 4e-3
    w_true = (1 - 2 * (math.pi * 15 * (t - 0.05)) ** 2) * np.exp(-(math.pi * 15 * (t - 0.05)) ** 2)
    w_wrong = 2.0 * np.gradient(np.exp(-0.5 * ((t - 0.06) / 0.012) ** 2))
    conv = lambda w: np.stack([np.convolve(green[:, r], w)[:nt] for r in range(nr)], -1)
    obs, syn = torch.tensor(conv(w_true))[None, :, :, None], torch.tensor(conv(w_wrong))[None, :, :, None]
    # The full products of the cut records differ beyond the record.
    full = np.convolve(syn[0, :, 0, 0], obs[0, :, 1, 0]) - np.convolve(obs[0, :, 0, 0], syn[0, :, 1, 0])
    assert np.abs(full[nt:]).max() > 0.05 * np.abs(full).max()
    moved = obs.clone()
    moved[0, :, 2] = torch.roll(obs[0, :, 2], 5, 0)
    scale = float(SourceIndependentL2Loss(ref_trace=ref)(syn, moved))
    assert float(SourceIndependentL2Loss(ref_trace=ref)(syn, obs)) < 1e-20 * scale


def test_si_l2_gradient_is_the_correlated_residuals_eq13_eq14():
    u, d = _gathers(ns=1, nt=40, nr=4, seed=5)
    k = 1
    U = torch.tensor(u, requires_grad=True)
    (g,) = torch.autograd.grad(
        SourceIndependentL2Loss(ref_trace=k, reduction="sum")(U, torch.tensor(d)), U)
    g = g.numpy()[0, :, :, 0]
    u, d = u[0, :, :, 0], d[0, :, :, 0]
    nt = u.shape[0]
    # residual of eq. 3 at the lags of the record, zero beyond
    res = [np.convolve(u[:, j], d[:, k]) - np.convolve(d[:, j], u[:, k]) for j in range(4)]
    res = [np.r_[r[:nt], np.zeros(nt - 1)] for r in res]
    for j in range(4):
        first = np.correlate(res[j], d[:, k], mode="valid")                    # eq. 13
        if j != k:
            np.testing.assert_allclose(g[:, j], first, rtol=1e-10, atol=1e-12)
    second = sum(-np.correlate(res[j], d[:, j], mode="valid") for j in range(4))   # eq. 14
    np.testing.assert_allclose(g[:, k], second, rtol=1e-10, atol=1e-12)
    assert np.abs(res[k]).max() < 1e-12            # the reference trace adds nothing


def test_si_l2_reference_checks():
    u, d = _gathers()
    with pytest.raises(ValueError):
        SourceIndependentL2Loss(ref_trace="median")
    with pytest.raises(ValueError):
        SourceIndependentL2Loss(ref_trace=-1)
    with pytest.raises(ValueError):
        SourceIndependentL2Loss(ref_trace=[0])(torch.tensor(u), torch.tensor(d))
    with pytest.raises(ValueError):
        SourceIndependentL2Loss(ref_trace=5)(torch.tensor(u), torch.tensor(d))


def test_si_l2_mean_reference_uses_the_live_traces():
    u, d = _gathers(ns=1, nr=5)
    m = torch.ones(1, u.shape[1], 5, 1, dtype=torch.float64)
    m[:, :, 3:] = 0
    masked = SourceIndependentL2Loss(ref_trace="mean", mask=m, reduction="sum")(
        torch.tensor(u), torch.tensor(d))
    subset = SourceIndependentL2Loss(ref_trace="mean", reduction="sum")(
        torch.tensor(u[:, :, :3]), torch.tensor(d[:, :, :3]))
    assert float(masked) == pytest.approx(float(subset), rel=1e-12)


# ---------------------------------------------------------- Song et al. 2025
@pytest.mark.parametrize("ref", [0, [3, 1]])
def test_si_correlation_is_eq4(ref):
    u, d = _gathers()
    ns, nt, nr, _ = u.shape
    ks = [ref] * ns if isinstance(ref, int) else ref
    vals = []
    for s in range(ns):
        k = ks[s]
        for r in range(nr):
            a = np.convolve(u[s, :, r, 0], d[s, :, k, 0])[:nt]     # u(x_r) * d(x_k)
            b = np.convolve(d[s, :, r, 0], u[s, :, k, 0])[:nt]     # d(x_r) * u(x_k)
            vals.append(-np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))
    val = SourceIndependentCorrelationLoss(ref_trace=ref, reduction="sum")(torch.tensor(u), torch.tensor(d))
    assert float(val) == pytest.approx(sum(vals), rel=1e-12)
    mean = SourceIndependentCorrelationLoss(ref_trace=ref, offset_one=True)(torch.tensor(u), torch.tensor(d))
    assert float(mean) == pytest.approx(1 + np.mean(vals), rel=1e-12)


def test_si_correlation_does_not_depend_on_the_wavelet():
    """At the true model every trace correlates perfectly whatever the wavelet."""
    rng = np.random.default_rng(3)
    nt, nr = 120, 6
    green = np.zeros((nt, nr))
    for r in range(nr):                     # spikes early enough that nothing is cut
        for i in rng.choice(40, size=3, replace=False):
            green[10 + i, r] += rng.standard_normal()
    t = np.arange(25) * 4e-3
    w_true = (1 - 2 * (math.pi * 15 * (t - 0.05)) ** 2) * np.exp(-(math.pi * 15 * (t - 0.05)) ** 2)
    w_wrong = np.gradient(np.exp(-0.5 * ((t - 0.04) / 0.01) ** 2))      # another shape and delay
    conv = lambda w: np.stack([np.convolve(green[:, r], w)[:nt] for r in range(nr)], -1)
    obs, syn = conv(w_true), conv(w_wrong)
    loss = SourceIndependentCorrelationLoss(ref_trace=0, reduction="none")
    vals = loss(torch.tensor(syn), torch.tensor(obs))
    np.testing.assert_allclose(vals.numpy(), -1.0, atol=1e-12)


def test_si_correlation_wavelet_cancels_for_events_cut_by_the_record_end():
    """Events at the end of the record are cut differently by the two
    wavelets; the products still agree at the lags of the record."""
    rng = np.random.default_rng(8)
    nt, nr = 80, 4
    green = np.zeros((nt, nr))
    for r in range(nr):
        green[60 + 4 * r, r] = 1.0 + rng.random()
        green[20 + 3 * r, r] = -0.5
    t = np.arange(30) * 4e-3
    w_true = (1 - 2 * (math.pi * 15 * (t - 0.05)) ** 2) * np.exp(-(math.pi * 15 * (t - 0.05)) ** 2)
    w_wrong = 2.0 * np.gradient(np.exp(-0.5 * ((t - 0.06) / 0.012) ** 2))
    conv = lambda w: np.stack([np.convolve(green[:, r], w)[:nt] for r in range(nr)], -1)
    obs, syn = conv(w_true), conv(w_wrong)
    # Over all 2 nt - 1 lags the last trace would correlate clearly below 1.
    a = np.convolve(syn[:, 3], obs[:, 0])
    b = np.convolve(obs[:, 3], syn[:, 0])
    assert np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)) < 0.99
    vals = SourceIndependentCorrelationLoss(ref_trace=0, reduction="none")(
        torch.tensor(syn), torch.tensor(obs))
    np.testing.assert_allclose(vals.numpy(), -1.0, atol=1e-12)


def test_si_reference_trace_checks():
    u, d = _gathers()
    with pytest.raises(ValueError):
        SourceIndependentCorrelationLoss(ref_trace=9)(torch.tensor(u), torch.tensor(d))
    with pytest.raises(ValueError):
        SourceIndependentCorrelationLoss(ref_trace=[0])(torch.tensor(u), torch.tensor(d))
    with pytest.raises(ValueError):
        SourceIndependentCorrelationLoss(ref_trace=-1)


def test_si_masked_reference_trace_drops_the_shot():
    u, d = _gathers()
    m = torch.ones(u.shape, dtype=torch.float64)
    m[0, :, 2] = 0                                   # reference trace of shot 0
    val = SourceIndependentCorrelationLoss(ref_trace=2, mask=m, reduction="sum")(torch.tensor(u), torch.tensor(d))
    only = SourceIndependentCorrelationLoss(ref_trace=2, reduction="sum")(torch.tensor(u[1:]), torch.tensor(d[1:]))
    assert float(val) == pytest.approx(float(only), rel=1e-12)


# ------------------------------------------------------------- Mu et al. 2026
def _pool(x, q, kh, kw):
    """q max-pooling operations with stride 1 (eq. 6) on a (nt, nr) array."""
    for _ in range(q):
        nt, nr = x.shape
        y = np.full((nt - kh + 1, nr - kw + 1), -np.inf)
        for a in range(kh):
            for b in range(kw):
                y = np.maximum(y, x[a: a + nt - kh + 1, b: b + nr - kw + 1])
        x = y
    return x


@pytest.mark.parametrize("normalize", [False, True])
def test_mpbae_is_eq5_and_eq9(normalize):
    u, d = _gathers(ns=2, nt=40, nr=7)
    q = 4
    res = []
    for s in range(2):
        us, ds = u[s, :, :, 0], d[s, :, :, 0]
        if normalize:                                # eq. 7, per shot gather
            us, ds = us / np.linalg.norm(us), ds / np.linalg.norm(ds)
        res.append(_pool(us, q, 2, 2) - _pool(ds, q, 2, 2))
    ref = np.sqrt(sum((r ** 2).sum() for r in res))  # eqs. 5 and 9: one Euclidean distance
    val = MaxPoolEnvelopeLoss(q=q, normalize=normalize)(torch.tensor(u), torch.tensor(d))
    assert float(val) == pytest.approx(ref, rel=1e-12)


def test_mpbaep_patches():
    u, d = _gathers(ns=1, nt=45, nr=9)
    q, pt, pr = 3, 10, 4
    zu = _pool(u[0, :, :, 0] / np.linalg.norm(u[0]), q, 2, 2)
    zd = _pool(d[0, :, :, 0] / np.linalg.norm(d[0]), q, 2, 2)
    r = zu - zd                                       # (42, 6)
    ref = [np.linalg.norm(r[i: i + pt, j: j + pr]) for i in range(0, r.shape[0], pt)
           for j in range(0, r.shape[1], pr)]
    loss = MaxPoolEnvelopeLoss(q=q, patch=(pt, pr), reduction="sum")
    assert float(loss(torch.tensor(u), torch.tensor(d))) == pytest.approx(sum(ref), rel=1e-12)
    per = MaxPoolEnvelopeLoss(q=q, patch=(pt, pr), reduction="none")(torch.tensor(u), torch.tensor(d))
    assert per.shape == (1, 1, 5, 2)


def test_q0_is_the_euclidean_loss_eq2():
    u, d = _gathers()
    l2 = L2Loss(reduction="sum")(torch.tensor(u), torch.tensor(d))     # 1/2 sum r^2
    val = MaxPoolEnvelopeLoss(q=0, normalize=False)(torch.tensor(u), torch.tensor(d))
    assert float(val) == pytest.approx(math.sqrt(2 * float(l2)), rel=1e-12)


def test_pooling_shape_and_time_only_kernel():
    x = torch.randn(2, 30, 6, 3, dtype=torch.float64)
    assert max_pool_envelope(x, 5, (2, 2)).shape == (2, 25, 1, 3)
    y = max_pool_envelope(x, 5, (2, 1))
    assert y.shape == (2, 25, 6, 3)
    ref = _pool(x[1, :, 4, 2].numpy()[:, None], 5, 2, 1)[:, 0]          # running max of 6 samples
    np.testing.assert_array_equal(y[1, :, 4, 2].numpy(), ref)
    with pytest.raises(ValueError):
        MaxPoolEnvelopeLoss(q=6)(x, x)                # needs more than 6 receivers
