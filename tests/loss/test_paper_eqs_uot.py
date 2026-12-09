"""Unbalanced OT, Wasserstein-Fisher-Rao and mixed L1/Wasserstein misfits
against the equations of their papers.

* :class:`UnbalancedSinkhornLoss` (``cost="quadratic"``): scaling algorithm of
  Li et al. (2022), algorithm 2, run here in numpy without the translation
  step, and its gradient :math:`\\varepsilon_u(1 - u^{-\\varepsilon/\\varepsilon_u})`.
* ``cost="wfr"``: cost of Zhou et al. (2023), eq. 3.4, and their regularised
  dual, eq. 3.8.
* :class:`MixedL1WassersteinLoss`: Li et al. (2022), eqs. 20-22, with the
  transport cost of the balanced Sinkhorn algorithm (their algorithm 1), and
  the gradient of eq. 24.
"""
from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from sweepx.loss import MixedL1WassersteinLoss, UnbalancedSinkhornLoss

NT = 30
DT = 1.0 / (NT - 1)          # trace duration 1, so no rescaling of the value


def _signals():
    t = np.arange(NT) * DT
    s = 1.2 * np.exp(-0.5 * ((t - 0.35) / 0.08) ** 2) - 0.5 * np.exp(-0.5 * ((t - 0.6) / 0.05) ** 2)
    o = np.exp(-0.5 * ((t - 0.5) / 0.07) ** 2) - 0.3 * np.exp(-0.5 * ((t - 0.75) / 0.06) ** 2)
    return s, o


def _scaling(a, b, K, kappa, n_iter):
    """Li et al. (2022), algorithm 2 (kappa = eps_u / (eps_u + eps)); kappa = 1 is algorithm 1."""
    u, v = np.ones_like(a), np.ones_like(b)
    for _ in range(n_iter):
        u = (a / (K @ v)) ** kappa
        v = (b / (K.T @ u)) ** kappa
    return u, v


def _kl(x, y):
    return float(np.sum(x * np.log(x / y) - x + y))


@pytest.mark.parametrize("eps,rho", [(0.05, 1.0), (0.02, 0.2)])
def test_uot_matches_algorithm_2(eps, rho):
    s, o = _signals()
    c = 0.8
    a, b = s + c, o + c
    t = np.linspace(0, 1, NT)
    C = (t[:, None] - t[None, :]) ** 2
    K = np.exp(-C / eps)
    u, v = _scaling(a, b, K, rho / (rho + eps), 20000)
    P = u[:, None] * K * v[None, :]
    # Regularised primal at the plan of algorithm 2 (equals the dual at the optimum).
    primal = (float((P * C).sum()) + eps * float((P * (np.log(P) - 1)).sum())
              + rho * _kl(P.sum(1), a) + rho * _kl(P.sum(0), b))
    syn = torch.tensor(s, requires_grad=True)
    loss = UnbalancedSinkhornLoss(epsilon=eps, rho=rho, positive="linear", c=c, dt=DT,
                                  tol=1e-13, max_iter=20000, reduction="sum")
    val = loss(syn, torch.tensor(o))
    assert float(val.detach()) == pytest.approx(primal, rel=1e-9)
    # Gradient of algorithm 2: eps_u (1 - u^(-eps / eps_u)); da/ds = 1 for d + c.
    (grad,) = torch.autograd.grad(val, syn)
    np.testing.assert_allclose(grad.numpy(), rho * (1 - u ** (-eps / rho)), rtol=1e-8, atol=1e-12)


def test_uot_value_scales_with_the_squared_duration():
    s, o = _signals()
    kw = dict(epsilon=0.05, rho=1.0, positive="linear", c=0.8, tol=1e-13, max_iter=20000)
    v1 = UnbalancedSinkhornLoss(dt=DT, **kw)(torch.tensor(s), torch.tensor(o))
    v2 = UnbalancedSinkhornLoss(dt=3 * DT, **kw)(torch.tensor(s), torch.tensor(o))
    assert float(v2) == pytest.approx(9 * float(v1), rel=1e-12)


def test_wfr_cost_and_dual_eq38():
    s, o = _signals()
    gamma, eps, dt = 0.1, 0.05, 0.01
    a, b = s ** 2, o ** 2                             # Zhou et al. 2023, eq. 3.10
    t = np.arange(NT) * dt
    z = np.abs(t[:, None] - t[None, :]) / (2 * gamma)
    C = np.where(z < math.pi / 2, -np.log(np.cos(np.minimum(z, 1.0)) ** 2), np.inf)   # eq. 3.4
    K = np.where(np.isfinite(C), np.exp(-np.where(np.isfinite(C), C, 0) / eps), 0.0)
    u, v = _scaling(a, b, K, 1.0 / (1.0 + eps), 20000)
    phi, psi = eps * np.log(u), eps * np.log(v)
    plan = u[:, None] * K * v[None, :]
    # eq. 3.8 at the optimum: 2 gamma^2 [sum (1 - e^-phi) mu + sum (1 - e^-psi) nu
    #                                    + eps sum_ij (1 - e^{(phi+psi-c)/eps})]
    eq38 = 2 * gamma ** 2 * (((1 - np.exp(-phi)) * a).sum() + ((1 - np.exp(-psi)) * b).sum()
                             + eps * (NT * NT - plan.sum()))
    loss = UnbalancedSinkhornLoss(cost="wfr", gamma=gamma, epsilon=eps, positive="square", dt=dt,
                                  tol=1e-13, max_iter=20000)
    val = float(loss(torch.tensor(s), torch.tensor(o)))
    # The constant eps * n^2 (times 2 gamma^2) of eq. 3.8 is left out.
    assert val + 2 * gamma ** 2 * eps * NT * NT == pytest.approx(eq38, rel=1e-9)


def test_wfr_forbids_transport_beyond_pi_gamma():
    t = np.arange(60) * 0.01
    s, o = np.exp(-0.5 * ((t - 0.10) / 0.01) ** 2), np.exp(-0.5 * ((t - 0.30) / 0.01) ** 2)
    # pi * gamma = 0.0942 < 0.2: no transport, all mass is destroyed and created,
    # so moving the observed pulse further away does not change the value.
    loss = UnbalancedSinkhornLoss(cost="wfr", gamma=0.03, epsilon=0.01, positive="square", dt=0.01,
                                  tol=1e-12, max_iter=20000)
    v_far = float(loss(torch.tensor(s), torch.tensor(o)))
    o2 = np.exp(-0.5 * ((t - 0.40) / 0.01) ** 2)
    assert float(loss(torch.tensor(s), torch.tensor(o2))) == pytest.approx(v_far, rel=1e-6)


@pytest.mark.parametrize("pos,c", [("linear", 0.8), ("exp", 1.5)])
def test_mixed_matches_eq22_and_eq24(pos, c):
    s, o = _signals()
    lam, eps = 1e-2, 0.05
    a = s + c if pos == "linear" else np.exp(c * s)  # eqs. 26-27
    b = o + c if pos == "linear" else np.exp(c * o)
    ma, mb = a.sum(), b.sum()
    t = np.linspace(0, 1, NT)
    C = (t[:, None] - t[None, :]) ** 2
    K = np.exp(-C / eps)
    u, v = _scaling(a / ma, b / mb, K, 1.0, 20000)   # algorithm 1 on the normalised measures (eq. 20)
    P = u[:, None] * K * v[None, :]
    w2 = float((P * C).sum())                        # algorithm 1: <P_eps, C>
    ref = w2 + lam * (ma - mb) ** 2                  # eq. 22
    syn = torch.tensor(s, requires_grad=True)
    loss = MixedL1WassersteinLoss(lam=lam, epsilon=eps, positive=pos, c=c, dt=DT,
                                  tol=1e-13, max_iter=20000, reduction="sum")
    val = loss(syn, torch.tensor(o))
    assert float(val) == pytest.approx(ref, rel=1e-9)
    # Algorithm 1: grad W2^2 = eps log u - mean(eps log u); eq. 24 with the
    # transposed Jacobian of eq. 25, then the chain rule of the encoding.
    gw = eps * np.log(u) - eps * np.log(u).mean()
    Da = np.eye(NT) / ma - a[:, None] / ma ** 2      # eq. 25, (D)_ij = d a_hat_i / d a_j
    dEda = Da.T @ gw + 2 * lam * (ma - mb)           # eq. 24
    dads = np.ones_like(a) if pos == "linear" else c * a
    (grad,) = torch.autograd.grad(val, syn)
    np.testing.assert_allclose(grad.numpy(), dEda * dads, rtol=1e-7, atol=1e-12)


def test_option_validation():
    with pytest.raises(ValueError):
        UnbalancedSinkhornLoss(gamma=0.1)                      # gamma only for wfr
    with pytest.raises(ValueError):
        UnbalancedSinkhornLoss(cost="wfr")                     # wfr needs gamma
    with pytest.raises(ValueError):
        UnbalancedSinkhornLoss(cost="wfr", gamma=0.1, rho=2.0)  # WFR has KL weight one
    with pytest.raises(ValueError):
        UnbalancedSinkhornLoss(positive="square", c=1.0)       # c only for linear / exp
    with pytest.raises(ValueError):
        MixedL1WassersteinLoss(lam=-1.0)
    with pytest.raises(ValueError):
        MixedL1WassersteinLoss(positive="abs", beta=1.0)
