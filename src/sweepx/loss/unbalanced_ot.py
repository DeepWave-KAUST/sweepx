"""Unbalanced optimal transport misfits: KL-relaxed Sinkhorn, Wasserstein-Fisher-Rao
and the mixed L1/Wasserstein distance.

Each trace is made non-negative (``positive``) but is not scaled to unit
mass, so the two traces may have different masses.  With
:math:`a = (a_i)` and :math:`b = (b_j)` the transformed synthetic and
observed samples at times :math:`t_i = i\\,\\Delta t`, Li et al. (2022)
relax the marginal constraints of the transport problem by Kullback-Leibler
penalties,

.. math::

    W_{2,\\varepsilon_u}^2(\\alpha, \\beta) = \\min_{P \\ge 0}
        \\langle P, C\\rangle + \\varepsilon_u\\,\\mathrm{KL}(P\\mathbf 1_m \\,|\\, a)
        + \\varepsilon_u\\,\\mathrm{KL}(P^T\\mathbf 1_n \\,|\\, b),
    \\qquad C_{ij} = |t_i - t_j|^2
    \\quad\\text{(eqs. 17-19)},

with :math:`\\mathrm{KL}(x | a) = \\sum_i x_i \\log(x_i/a_i) - x_i + a_i`
(eq. 10), and solve the entropy-regularised problem by the scaling
iteration

.. math::

    u_i = \\bigl(a_i / (K v)_i\\bigr)^{\\varepsilon_u/(\\varepsilon_u + \\varepsilon)},
    \\qquad
    v_j = \\bigl(b_j / (K^T u)_j\\bigr)^{\\varepsilon_u/(\\varepsilon_u + \\varepsilon)},
    \\qquad K_{ij} = e^{-C_{ij}/\\varepsilon}
    \\quad\\text{(algorithm 2)},

whose gradient with respect to :math:`a` is
:math:`\\varepsilon_u (1 - u_i^{-\\varepsilon/\\varepsilon_u})` (algorithm 2).
Zhou et al. (2023) define the Wasserstein-Fisher-Rao metric by the same
problem with KL weight one and the cost

.. math::

    c(x, y) = -\\log \\cos_+^2\\!\\Bigl(\\frac{|x - y|}{2\\gamma}\\Bigr),
    \\qquad \\cos_+(z) = \\cos z \\text{ for } z < \\tfrac{\\pi}{2},\\ 0 \\text{ otherwise}
    \\quad\\text{(eqs. 3.3-3.4)},

multiplied by :math:`2\\gamma^2` (eqs. 3.7-3.8), and solve it by the same
iteration.

The mixed L1/Wasserstein misfit of Li et al. (2022) compares the shapes of
the normalised traces :math:`\\hat a = a/\\|a\\|_1`, :math:`\\hat b = b/\\|b\\|_1`
(eq. 20) and their masses separately,

.. math::

    E_m(\\alpha, \\beta) = W_2^2(\\hat\\alpha, \\hat\\beta)
        + \\lambda_m (\\|a\\|_1 - \\|b\\|_1)^2
    \\quad\\text{(eq. 22)},

with :math:`W_2^2` evaluated by the balanced Sinkhorn algorithm (their
algorithm 1) as the transport cost :math:`\\langle P_\\varepsilon, C\\rangle`
of the regularised plan :math:`P_\\varepsilon`, and the gradient

.. math::

    \\nabla E_m = D_{\\hat a}^T \\nabla W_2^2(\\hat a, \\hat b)
        + 2\\lambda_m (\\|a\\|_1 - \\|b\\|_1)\\mathbf 1
    \\quad\\text{(eq. 24)},
    \\qquad (D_{\\hat a})_{ij} = \\partial \\hat a_i / \\partial a_j
    \\quad\\text{(eq. 25)},

with :math:`\\nabla W_2^2 = \\varepsilon \\log u` the potential of
algorithm 1 (its mean, which algorithm 1 subtracts, drops out after
:math:`D_{\\hat a}^T`); :class:`MixedL1WassersteinLoss` returns them.

:class:`UnbalancedSinkhornLoss` evaluates, per trace, the entropy-regularised problem with the
entropy of the plan relative to the counting measure,

.. math::

    \\mathrm{UOT}_{\\varepsilon,\\rho}(a, b) = \\min_{P \\ge 0}
        \\langle P, C\\rangle + \\varepsilon \\sum_{ij} P_{ij}(\\log P_{ij} - 1)
        + \\rho\\,\\mathrm{KL}(P\\mathbf 1 \\,|\\, a)
        + \\rho\\,\\mathrm{KL}(P^T\\mathbf 1 \\,|\\, b),

through its dual

.. math::

    \\max_{f, g}\\ \\rho \\langle a, 1 - e^{-f/\\rho}\\rangle
        + \\rho \\langle b, 1 - e^{-g/\\rho}\\rangle
        - \\varepsilon \\sum_{ij} e^{(f_i + g_j - C_{ij})/\\varepsilon},

whose maximiser satisfies
:math:`f_i = \\tfrac{\\rho}{\\rho + \\varepsilon}\\bigl(\\varepsilon \\log a_i
- \\varepsilon\\,\\mathrm{LSE}_j((g_j - C_{ij})/\\varepsilon)\\bigr)` and the
same for :math:`g`: the log-domain form of algorithm 2 with
:math:`u = e^{f/\\varepsilon}`, :math:`v = e^{g/\\varepsilon}` and
:math:`\\rho = \\varepsilon_u`.  ``cost="quadratic"`` returns
:math:`T^2\\,\\mathrm{UOT}_{\\varepsilon,\\rho}` with :math:`C_{ij} = (t_i - t_j)^2`
on the time axis mapped to :math:`[0, 1]` and :math:`T = (n_t - 1)\\,\\Delta t`
the trace duration (Li et al. 2022), so ``epsilon`` and ``rho`` are
dimensionless, as for :class:`~sweepx.loss.SinkhornLoss`; ``cost="wfr"`` returns
:math:`2\\gamma^2\\,\\mathrm{UOT}_{\\varepsilon,1}` with the cost of eq. 3.4
(Zhou et al. 2023).

Gradient.  The potentials are computed without building a graph and held
fixed in the backward pass; the derivative of the dual value with respect to
:math:`a_i` is then :math:`\\rho(1 - e^{-f_i/\\rho})`, which is the gradient
of algorithm 2 of Li et al. (2022).

Differences from the papers
---------------------------
* Value.  Algorithm 2 of Li et al. (2022) returns the transport cost plus the
  two KL terms at the regularised plan, without the entropy term, while its
  gradient is that of the regularised dual.  Here the value is the
  regularised dual, so value and gradient agree; it exceeds the value of
  algorithm 2 by :math:`\\varepsilon \\sum_{ij} P_{ij}(\\log P_{ij} - 1)` at the
  optimal plan.  Eq. 3.8 of Zhou et al. (2023) also adds the constant
  :math:`\\varepsilon n_t^2` (times :math:`2\\gamma^2`), which is left out.
* Masses.  :math:`a` and :math:`b` are the transformed samples without
  :math:`\\Delta t`, as in the discrete measures of Li et al. (2022), eq. 16.
  Zhou et al. (2023) integrate over time (the function :math:`F` after
  eq. 3.10); multiply the data by :math:`\\sqrt{\\Delta t}` before squaring to
  get their scaling.
* Times.  For ``cost="quadratic"`` the cost is built on :math:`[0, 1]` and
  the value multiplied by :math:`T^2`; this equals the problem on physical
  times with :math:`T^2\\varepsilon` and :math:`T^2\\rho`.  The defaults
  ``epsilon=1e-3`` and ``rho=1`` are those of the 1-s traces of Li et al.
  (2022, section 4.1).  For ``cost="wfr"``, :math:`t_i = i\\,\\Delta t` and
  ``gamma`` is in time units.
* Positivity.  Li et al. (2022) use :math:`d + k` (eq. 26, ``"linear"``
  with ``c=k``) and :math:`e^{k d}` (eq. 27, ``"exp"`` with ``c=k``,
  default 1); Zhou et al. (2023) square the data (``"square"``).  With
  ``c=None`` the linear constant is
  :math:`\\max(|d_\\mathrm{syn}|, |d_\\mathrm{obs}|) + 10^{-6}` over all live
  traces of the call and stays in the autograd graph.
* Stopping.  The loop stops when the largest change of a potential over one
  sweep is below ``tol`` (units of the cost) or after ``max_iter`` sweeps,
  with a warning; Li et al. (2022) stop on the relative change of the
  transport cost.  Zhou et al. (2023) decrease :math:`\\varepsilon` during
  the iteration (:math:`\\varepsilon`-scaling); this is not done.
* Translation step.  After each sweep both potentials are moved by the
  optimal common translation :math:`(f + \\lambda, g - \\lambda)`,
  :math:`\\lambda = \\tfrac{\\rho}{2}\\log(\\langle a, e^{-f/\\rho}\\rangle /
  \\langle b, e^{-g/\\rho}\\rangle)` (Séjourné et al. 2022, eq. 8,
  "G-Sinkhorn").  The fixed point is that of algorithm 2, where
  :math:`\\lambda = 0`; without the step the iteration contracts only by
  :math:`\\rho/(\\rho + \\varepsilon)` per sweep, which needs of the order of
  :math:`10^4` sweeps for the settings of Li et al. (2022).
* Samples with zero mass enter the iteration with :math:`\\log 10^{-30}`.
* Trace by trace.  Sections 4.2 and 5 of Li et al. (2022) treat a whole
  shot gather as one measure in (time, receiver) with a separable kernel
  (their appendix C); here each trace is a separate 1-D measure.
* ``MixedL1WassersteinLoss``: as in the paper, the value is the transport
  cost :math:`\\langle P_\\varepsilon, C\\rangle` and the gradient that of
  the regularised dual (the potential), which is not the derivative of the
  value: the two differ by the derivative of the entropy of the plan, so
  the gradient does not pass a finite-difference check against the value
  and a line search sees a slightly different function.  Eq. 24 writes
  :math:`(D_{\\hat a})\\nabla W_2^2`; the chain rule needs the transpose,
  used here.  The masses
  are sums of samples without :math:`\\Delta t`, so ``lam`` depends on the
  number of samples and on the amplitude; the examples of the paper use
  :math:`\\lambda_m` from :math:`10^{-10}` to :math:`10^{-20}`.
* The mask is applied as a mute and fully masked traces are skipped.
  ``reduction="mean"`` averages over the live traces.

Equation numbers follow the arXiv versions (Li et al.: arXiv:2004.05237;
Zhou et al.: arXiv:1812.00304).

References
----------
* Li, D., Lamoureux, M. P. & Liao, W. (2022). *Application of an
  unbalanced optimal transport distance and a mixed L1/Wasserstein distance
  to full waveform inversion.*  **Geophys. J. Int.** 230 (2), 1338-1357.
  doi:10.1093/gji/ggac119
* Séjourné, T., Vialard, F.-X. & Peyré, G. (2022). *Faster unbalanced
  optimal transport: translation invariant Sinkhorn and 1-D Frank-Wolfe.*
  **AISTATS 2022**, PMLR 151, 4995-5021.  arXiv:2201.00730
* Zhou, D., Chen, J., Wu, H., Yang, D. & Qiu, L. (2023). *The
  Wasserstein-Fisher-Rao metric for waveform based earthquake location.*
  **J. Comput. Math.** 41 (3), 437-457.  doi:10.4208/jcm.2109-m2021-0045
"""

from __future__ import annotations

import math
import warnings

import torch

from ._utils import positive_transform
from .base import BaseFWILoss
from .sinkhorn import _log_sum_exp, _sinkhorn_potentials


def _unbalanced_potentials(
    a: torch.Tensor, b: torch.Tensor, C: torch.Tensor,
    epsilon: float, rho: float, max_iter: int, tol: float,
) -> "tuple[torch.Tensor, torch.Tensor, bool]":
    """Log-domain scaling iteration of Li et al. (2022), algorithm 2, with the
    translation step of Sejourne et al. (2022), G-Sinkhorn.

    ``a`` and ``b`` are ``(N, nt)`` non-negative tensors, ``C`` is
    ``(nt, nt)`` (``+inf`` allowed off the diagonal).  Returns the dual
    potentials :math:`f = \\varepsilon \\log u`, :math:`g = \\varepsilon \\log v`
    and whether the largest change of a potential fell below ``tol``.
    """
    log_a = torch.log(a.clamp_min(1e-30))
    log_b = torch.log(b.clamp_min(1e-30))
    K = -C / epsilon
    kappa = rho / (rho + epsilon)
    f = torch.zeros_like(log_a)
    g = torch.zeros_like(log_b)
    converged = False
    for _ in range(max_iter):
        # u = (a / K v)^(rho / (rho + eps)), in the log domain.
        f_new = kappa * epsilon * (
            log_a - _log_sum_exp(K.unsqueeze(0) + (g / epsilon).unsqueeze(-2), dim=-1))
        # v = (b / K^T u)^(rho / (rho + eps)).
        g_new = kappa * epsilon * (
            log_b - _log_sum_exp(K.unsqueeze(0) + (f_new / epsilon).unsqueeze(-1), dim=-2))
        # Optimal common translation (f + lam, g - lam) of the dual
        # (Sejourne et al. 2022, eq. 8 with rho_1 = rho_2); zero at the optimum.
        lam = 0.5 * rho * (_log_sum_exp(log_a - f_new / rho, dim=-1)
                           - _log_sum_exp(log_b - g_new / rho, dim=-1)).unsqueeze(-1)
        f_new = f_new + lam
        g_new = g_new - lam
        change = max(float((f_new - f).abs().max()), float((g_new - g).abs().max()))
        f, g = f_new, g_new
        if change < tol:
            converged = True
            break
    return f, g, converged


def _unbalanced_ot(
    a: torch.Tensor, b: torch.Tensor, C: torch.Tensor,
    epsilon: float, rho: float, max_iter: int, tol: float,
) -> "tuple[torch.Tensor, bool]":
    """Regularised unbalanced OT value per row (the dual at the optimum)."""
    with torch.no_grad():
        f, g, converged = _unbalanced_potentials(a, b, C, epsilon, rho, max_iter, tol)
        # Mass of the plan, sum_ij exp((f_i + g_j - C_ij) / eps); independent
        # of a and b for fixed potentials.
        z = (f.unsqueeze(-1) + g.unsqueeze(-2) - C.unsqueeze(0)) / epsilon
        plan_mass = torch.exp(_log_sum_exp(z.flatten(-2), dim=-1))
    value = (rho * (a * (-torch.expm1(-f / rho))).sum(dim=-1)
             + rho * (b * (-torch.expm1(-g / rho))).sum(dim=-1)
             - epsilon * plan_mass)
    return value, converged


class UnbalancedSinkhornLoss(BaseFWILoss):
    """Entropy-regularised unbalanced OT between positive, unnormalised traces.

    ``cost="quadratic"``: KL-relaxed quadratic transport of Li et al. (2022),
    eqs. 17-19 and algorithm 2.  ``cost="wfr"``: Wasserstein-Fisher-Rao
    metric of Zhou et al. (2023), eqs. 3.3-3.8.  See the module docstring
    for the formulas and the differences from the papers.

    Parameters
    ----------
    epsilon
        Entropic regularisation, dimensionless (relative to the squared
        trace duration for ``"quadratic"``).  Default ``1e-3``.
    rho
        Weight :math:`\\varepsilon_u` of the KL penalties, relative to the
        squared trace duration.  Default 1.  Only for ``cost="quadratic"``; the WFR metric has
        weight one.
    cost
        ``"quadratic"`` (default) or ``"wfr"``.
    gamma
        Length scale of the WFR cost, in time units; required for and only
        used with ``cost="wfr"``.  Transport beyond :math:`\\pi\\gamma` is
        not allowed.
    positive
        Positive transform of each signed trace: ``"linear"`` (default,
        :math:`d + c`, Li et al. 2022, eq. 26), ``"exp"`` (:math:`e^{c d}`,
        eq. 27), ``"square"`` (Zhou et al. 2023, eq. 3.10), ``"abs"`` or
        ``"softplus"``.  No scaling to unit mass.
    c
        :math:`k` of eq. 26 (``"linear"``) or eq. 27 (``"exp"``, default 1).
        For ``"linear"``, ``None`` takes the largest absolute amplitude of
        the live traces of the call plus ``1e-6``, kept in the autograd
        graph.
    beta
        Parameter of the ``"softplus"`` encoding; only with that transform.
    dt
        Sampling interval; sets the units of ``gamma`` and of the value.
    max_iter, tol
        Maximum number of sweeps (default 10000) and threshold on the change
        of the potentials per sweep (units of the cost, default ``1e-9``).
        A warning is issued when ``max_iter`` is reached first.
    reduction, mask
        See :class:`BaseFWILoss`.  The mask is applied as a mute; traces
        that are masked everywhere are skipped.
    """

    def __init__(
        self,
        epsilon: float = 1e-3,
        rho: "float | None" = None,
        cost: str = "quadratic",
        gamma: "float | None" = None,
        positive: str = "linear",
        c: "float | None" = None,
        beta: "float | None" = None,
        dt: float = 1.0,
        max_iter: int = 10000,
        tol: float = 1e-9,
        reduction: str = "mean",
        mask: "torch.Tensor | None" = None,
    ) -> None:
        super().__init__(reduction=reduction, mask=mask)
        if epsilon <= 0:
            raise ValueError(f"epsilon must be > 0, got {epsilon}")
        if cost not in ("quadratic", "wfr"):
            raise ValueError(f"cost must be 'quadratic' or 'wfr', got {cost!r}")
        if cost == "quadratic":
            if gamma is not None:
                raise ValueError("gamma is only used with cost='wfr'")
            rho = 1.0 if rho is None else rho
            if rho <= 0:
                raise ValueError(f"rho must be > 0, got {rho}")
        else:
            if rho is not None:
                raise ValueError("rho is only used with cost='quadratic'; the WFR metric has KL weight one")
            if gamma is None or gamma <= 0:
                raise ValueError("cost='wfr' needs gamma > 0")
            rho = 1.0
        _check_common(positive, c, beta, dt, max_iter, tol)
        self.epsilon = float(epsilon)
        self.rho = float(rho)
        self.cost = cost
        self.gamma = float(gamma) if gamma is not None else None
        self.positive = positive
        self.c = float(c) if c is not None else None
        self.beta = float(beta) if beta is not None else None
        self.dt = float(dt)
        self.max_iter = int(max_iter)
        self.tol = float(tol)

    def _cost(self, nt: int, like: torch.Tensor) -> torch.Tensor:
        if self.cost == "quadratic":
            t = torch.linspace(0.0, 1.0, nt, device=like.device, dtype=like.dtype)
            return (t.unsqueeze(0) - t.unsqueeze(1)) ** 2     # Li et al. 2022, C_ij
        # Zhou et al. 2023, eq. 3.4: -log cos_+^2(|x - y| / (2 gamma)).
        t = torch.arange(nt, device=like.device, dtype=like.dtype) * self.dt
        dist = (t.unsqueeze(0) - t.unsqueeze(1)).abs()
        z = dist / (2.0 * self.gamma)
        C = torch.full_like(z, math.inf)
        inside = z < 0.5 * math.pi
        C[inside] = -2.0 * torch.log(torch.cos(z[inside]))
        return C

    def forward(self, syn: torch.Tensor, obs: torch.Tensor) -> torch.Tensor:
        s, o, _index, _ntr = self._live_traces(syn, obs)
        if s.shape[0] == 0:
            return self._reduce_traces(s.sum(dim=-1), _index, _ntr)
        nt = s.shape[-1]
        a, b = _make_positive(s, o, self.positive, self.c, self.beta)
        C = self._cost(nt, s)
        per_trace, ok = _unbalanced_ot(a, b, C, self.epsilon, self.rho, self.max_iter, self.tol)
        if not ok:
            warnings.warn(
                f"UnbalancedSinkhornLoss: not converged to tol={self.tol:g} in "
                f"max_iter={self.max_iter} sweeps; the value and gradient are "
                f"approximate. Raise max_iter or epsilon.",
                RuntimeWarning,
                stacklevel=2,
            )
        if self.cost == "wfr":
            per_trace = 2.0 * self.gamma ** 2 * per_trace    # Zhou et al. 2023, eq. 3.7
        else:
            duration = (nt - 1) * self.dt
            per_trace = per_trace * duration * duration
        return self._reduce_traces(per_trace, _index, _ntr)


class MixedL1WassersteinLoss(BaseFWILoss):
    """Mixed L1/Wasserstein misfit of Li et al. (2022), eq. 22.

    :math:`W_2^2` between the traces scaled to unit mass plus
    :math:`\\lambda_m` times the squared difference of their masses.
    :math:`W_2^2` is the transport cost of the regularised plan
    (algorithm 1) and the gradient that of eq. 24, which is not the
    derivative of the value.  See the module docstring for the differences
    from the paper.

    Parameters
    ----------
    lam
        Mass weight :math:`\\lambda_m`.  Default ``1e-10`` (Li et al. 2022,
        section 4.1); it scales with the inverse squared mass.
    epsilon
        Entropic regularisation of the Sinkhorn solve, relative to the squared
        trace duration.  Default ``1e-3``.
    positive, c, beta
        Positive transform, as in :class:`UnbalancedSinkhornLoss`.
    dt
        Sampling interval.  The cost is built on the time axis mapped to
        :math:`[0, 1]` and :math:`W_2^2` is multiplied by the squared
        duration :math:`((n_t - 1)\\Delta t)^2`.
    max_iter, tol
        Sinkhorn iteration limit (default 10000; ``epsilon=1e-3`` needs more
        sweeps than the default of :class:`SinkhornLoss`) and tolerance.
    reduction, mask
        See :class:`BaseFWILoss`.
    """

    def __init__(
        self,
        lam: float = 1e-10,
        epsilon: float = 1e-3,
        positive: str = "linear",
        c: "float | None" = None,
        beta: "float | None" = None,
        dt: float = 1.0,
        max_iter: int = 10000,
        tol: float = 1e-9,
        reduction: str = "mean",
        mask: "torch.Tensor | None" = None,
    ) -> None:
        super().__init__(reduction=reduction, mask=mask)
        if lam < 0:
            raise ValueError(f"lam must be >= 0, got {lam}")
        if epsilon <= 0:
            raise ValueError(f"epsilon must be > 0, got {epsilon}")
        _check_common(positive, c, beta, dt, max_iter, tol)
        self.lam = float(lam)
        self.epsilon = float(epsilon)
        self.positive = positive
        self.c = float(c) if c is not None else None
        self.beta = float(beta) if beta is not None else None
        self.dt = float(dt)
        self.max_iter = int(max_iter)
        self.tol = float(tol)

    def forward(self, syn: torch.Tensor, obs: torch.Tensor) -> torch.Tensor:
        s, o, _index, _ntr = self._live_traces(syn, obs)
        if s.shape[0] == 0:
            return self._reduce_traces(s.sum(dim=-1), _index, _ntr)
        nt = s.shape[-1]
        a, b = _make_positive(s, o, self.positive, self.c, self.beta)
        ma = a.sum(dim=-1, keepdim=True)
        mb = b.sum(dim=-1, keepdim=True)
        t = torch.linspace(0.0, 1.0, nt, device=s.device, dtype=s.dtype)
        C = (t.unsqueeze(0) - t.unsqueeze(1)) ** 2
        w2, ok = _transport_cost(a / ma.clamp_min(1e-30), b / mb.clamp_min(1e-30), C,
                                 self.epsilon, self.max_iter, self.tol)  # eq. 20, algorithm 1
        if not ok:
            warnings.warn(
                f"MixedL1WassersteinLoss: Sinkhorn not converged to tol={self.tol:g} "
                f"in max_iter={self.max_iter} sweeps; the value and gradient are "
                f"approximate. Raise max_iter or epsilon.",
                RuntimeWarning,
                stacklevel=2,
            )
        duration = (nt - 1) * self.dt
        per_trace = (w2 * duration * duration
                     + self.lam * (ma - mb).squeeze(-1) ** 2)       # eq. 22
        return self._reduce_traces(per_trace, _index, _ntr)


def _transport_cost(p, q, C, epsilon, max_iter, tol):
    """Transport cost of the regularised plan, with the gradient of the potentials.

    Li et al. (2022), algorithm 1: the value is
    :math:`\\langle P_\\varepsilon, C\\rangle` with
    :math:`P_\\varepsilon = \\exp((f_i + g_j - C_{ij})/\\varepsilon)`, and the
    derivative with respect to ``p`` is the potential ``f`` (``g`` for ``q``),
    the gradient of the algorithm.  It is not the derivative of the value.
    """
    with torch.no_grad():
        f, g, converged = _sinkhorn_potentials(p, q, C, epsilon, max_iter, tol)
        plan = torch.exp((f.unsqueeze(-1) + g.unsqueeze(-2) - C) / epsilon)
        cost = (plan * C).sum(dim=(-2, -1))
    dual = (f * p).sum(dim=-1) + (g * q).sum(dim=-1)
    # dual - dual.detach() is exactly zero and carries the derivative f, g.
    return cost + (dual - dual.detach()), converged


def _check_common(positive, c, beta, dt, max_iter, tol) -> None:
    """Validate the arguments shared by the two classes."""
    if positive not in ("linear", "exp", "square", "abs", "softplus"):
        raise ValueError(f"unknown positive='{positive}'")
    if c is not None and positive not in ("linear", "exp"):
        raise ValueError("c is only used with positive='linear' or 'exp'")
    if beta is not None and positive != "softplus":
        raise ValueError("beta is only used with positive='softplus'")
    if beta is not None and beta == 0:
        raise ValueError("beta must be non-zero")
    if dt <= 0:
        raise ValueError(f"dt must be > 0, got {dt}")
    if max_iter <= 0:
        raise ValueError(f"max_iter must be > 0, got {max_iter}")
    if tol <= 0:
        raise ValueError(f"tol must be > 0, got {tol}")


def _make_positive(s, o, positive, c, beta):
    """Apply the positive transform of Li et al. (2022), eqs. 26-27, or another one."""
    if positive == "exp":
        k = 1.0 if c is None else c
        return torch.exp(k * s), torch.exp(k * o)            # eq. 27
    if positive == "linear" and c is None:
        # Kept in the graph: the constant depends on the synthetic.
        c = torch.max(s.abs().max(), o.abs().max()) + 1e-6
    beta = 1.0 if beta is None else beta
    return (positive_transform(s, method=positive, c=c, beta=beta),
            positive_transform(o, method=positive, c=c, beta=beta))


def unbalanced_sinkhorn_loss(syn, obs, **kw) -> torch.Tensor:
    """Functional form of :class:`UnbalancedSinkhornLoss`."""
    return UnbalancedSinkhornLoss(**kw)(syn, obs)


def mixed_l1_wasserstein_loss(syn, obs, **kw) -> torch.Tensor:
    """Functional form of :class:`MixedL1WassersteinLoss`."""
    return MixedL1WassersteinLoss(**kw)(syn, obs)


__all__ = ["UnbalancedSinkhornLoss", "MixedL1WassersteinLoss",
           "unbalanced_sinkhorn_loss", "mixed_l1_wasserstein_loss"]
