"""Sinkhorn divergence (entropy-regularised optimal transport) misfit.

Each trace is turned into a discrete probability distribution :math:`p`
(synthetic) or :math:`q` (observed) on the time grid, and the grid is mapped
to :math:`[0, 1]`, so the cost matrix is :math:`C_{ij} = (t_i - t_j)^2` with
:math:`t_i = i/(n_t - 1)`.

Entropy-regularised transport.  Cuturi (2013, eq. 2) defines the plan

.. math::

    P^\\lambda = \\operatorname*{argmin}_{P \\in U(r, c)}
        \\langle P, M \\rangle - \\tfrac{1}{\\lambda} h(P),
    \\qquad h(P) = -\\sum_{ij} P_{ij} \\log P_{ij} ,

and Feydy et al. (2019, eq. 1) the cost

.. math::

    \\mathrm{OT}_\\varepsilon(\\alpha, \\beta) =
        \\min_{\\pi_1 = \\alpha,\\ \\pi_2 = \\beta}
        \\int C\\,\\mathrm d\\pi
        + \\varepsilon\\,\\mathrm{KL}(\\pi\\,|\\,\\alpha \\otimes \\beta).

This module evaluates, with :math:`\\varepsilon = 1/\\lambda`,

.. math::

    \\mathrm{OT}^{\\#}_\\varepsilon(p, q) =
        \\min_{\\Pi \\in \\Pi(p, q)} \\sum_{ij} C_{ij}\\,\\Pi_{ij}
        + \\varepsilon \\sum_{ij} \\Pi_{ij}\\bigl(\\log \\Pi_{ij} - 1\\bigr),

which has the minimiser of Cuturi (2013), eq. 2, and equals Feydy et al.
(2019), eq. 1, minus :math:`\\varepsilon\\,(1 + H(p) + H(q))`, where
:math:`H(p) = -\\sum_i p_i \\log p_i`.

Dual potentials.  The optimal plan is
:math:`\\Pi_{ij} = \\exp((f_i + g_j - C_{ij})/\\varepsilon)`
(Feydy et al. 2019, eq. 9, with the potentials shifted by
:math:`\\varepsilon \\log p_i` and :math:`\\varepsilon \\log q_j`).  The
potentials are found by alternating the two optimality conditions

.. math::

    g_j = \\varepsilon \\log q_j
        - \\varepsilon\\,\\mathrm{LSE}_i\\bigl((f_i - C_{ij})/\\varepsilon\\bigr),
    \\qquad
    f_i = \\varepsilon \\log p_i
        - \\varepsilon\\,\\mathrm{LSE}_j\\bigl((g_j - C_{ij})/\\varepsilon\\bigr)

(Feydy et al. 2019, eqs. 20-22, in the shifted potentials), until the largest
change of a potential over one sweep is below ``tol``.  The log-sum-exp is
taken after subtracting the maximum, as in the dual-variable iteration quoted
by Schmitzer (2019, eq. 3.1).  At the optimum

.. math::

    \\mathrm{OT}^{\\#}_\\varepsilon(p, q) =
        \\langle f, p \\rangle + \\langle g, q \\rangle - \\varepsilon ,

the counterpart of :math:`\\mathrm{OT}_\\varepsilon = \\langle \\alpha, f \\rangle
+ \\langle \\beta, g \\rangle` (Feydy et al. 2019, eqs. 13 and 23).

Sinkhorn divergence.  With ``debiased=True`` (default) the value is

.. math::

    S_\\varepsilon(p, q) = \\mathrm{OT}_\\varepsilon(p, q)
        - \\tfrac12 \\mathrm{OT}_\\varepsilon(p, p)
        - \\tfrac12 \\mathrm{OT}_\\varepsilon(q, q)
    \\quad\\text{(Feydy et al. 2019, eq. 3)},

which is non-negative and zero only for :math:`p = q` (Feydy et al. 2019,
eqs. 5-6) and tends to the unregularised transport cost as
:math:`\\varepsilon \\to 0` (eq. 4).  The entropy terms that separate
:math:`\\mathrm{OT}^{\\#}_\\varepsilon` from :math:`\\mathrm{OT}_\\varepsilon`
cancel in this combination, so the value is that of eq. 3.  The value is
multiplied by the squared trace duration :math:`((n_t - 1)\\Delta t)^2`.

Gradient.  The potentials are computed without building a graph and are held
fixed in the backward pass, as recommended in Feydy et al. (2019),
section 3.2.  The derivative with respect to the distributions is then the
potential itself (Feydy et al. 2019, eq. 15), and for the divergence

.. math::

    \\partial_{\\alpha_i} S_\\varepsilon = f_i - p_i
    \\quad\\text{(Feydy et al. 2019, eq. 26)},

where :math:`p_i` in eq. 26 denotes the potential of the symmetric problem
:math:`\\mathrm{OT}_\\varepsilon(\\alpha, \\alpha)`.  The shifted potentials
used here give the same derivative up to a constant, which the unit-mass
normalisation removes.

Differences from the paper
--------------------------
* The regulariser is the entropy of the plan relative to the counting
  measure (the form of Cuturi 2013, eq. 2), not relative to
  :math:`\\alpha \\otimes \\beta` (Feydy et al. 2019, eq. 1).  The divergence
  :math:`S_\\varepsilon` is not affected.
* ``debiased=False`` returns :math:`\\mathrm{OT}^{\\#}_\\varepsilon(p, q)`
  times the squared duration.  This is neither the Sinkhorn distance
  :math:`\\langle P^\\lambda, M \\rangle` of Cuturi (2013), eq. 2 (transport
  cost only), nor :math:`\\mathrm{OT}_\\varepsilon` of Feydy et al. (2019),
  eq. 1; it differs from the latter by
  :math:`-\\varepsilon\\,(1 + H(p) + H(q))`, which depends on the synthetic
  data, and it can be negative.
* The symmetric terms :math:`\\mathrm{OT}(p, p)` and :math:`\\mathrm{OT}(q, q)`
  are solved with the same alternating loop, not with the symmetric update of
  Feydy et al. (2019), eq. 25.  The fixed point is the same.
* The loop stops on the largest absolute change of a potential (``tol``,
  default ``1e-9``) or after ``max_iter`` sweeps (default 2000), with a
  warning in the second case.  Feydy et al. (2019) monitor the L1 norm of the
  updates; Cuturi (2013), algorithm 1, iterates the scaling vectors of
  :math:`K = e^{-\\lambda M}` until they stop changing.  There is no
  :math:`\\varepsilon`-scaling (Schmitzer 2019, Algorithm 3).  When a
  distribution has separated events with near-zero mass between them, the
  share of mass between the events converges slowly: for two Gaussians 0.4
  trace lengths apart, ``epsilon=1e-2`` leaves a relative error of
  :math:`3 \\times 10^{-4}` after 2000 sweeps, with the warning.
* The time axis is normalised to :math:`[0, 1]`, so ``epsilon`` is
  dimensionless (relative to the squared trace duration) and does not depend
  on ``dt`` or on the trace length.  The result is rescaled to squared time
  units and tends to :math:`W_2^2` for small ``epsilon``, without the factor
  :math:`\\tfrac12` of :class:`sweepx.loss.Wasserstein2Loss`.
* The papers compare probability measures.  Traces are made positive and
  scaled to unit mass as in Yang et al. (2018), eq. 27 (``"linear"``), or by
  ``"square"``, ``"abs"``, ``"exp"``, or the softplus encoding of Qiu
  (2021), eq. 43 (``"softplus"``, divided by its sum instead of its mean).
  With ``c=None`` the constant of the linear transform is taken from the
  data of the call and stays in the autograd graph.
* The mask is applied as a mute and fully masked traces are skipped.
  ``reduction="mean"`` averages over the live traces.

Equation numbers follow the arXiv versions (Cuturi: arXiv:1306.0895; Feydy
et al.: arXiv:1810.08278; Schmitzer: arXiv:1610.06519; Yang et al.:
arXiv:1612.05075).

References
----------
* Cuturi, M. (2013). *Sinkhorn distances: lightspeed computation of
  optimal transport.*  **Advances in Neural Information Processing Systems**
  26.  arXiv:1306.0895
* Feydy, J., Séjourné, T., Vialard, F.-X., Amari, S., Trouvé, A. &
  Peyré, G. (2019). *Interpolating between optimal transport and MMD
  using Sinkhorn divergences.*  **AISTATS**, PMLR 89, 2681-2690.
  arXiv:1810.08278
* Qiu, L. (2021). *Analysis of seismic inversion with optimal
  transportation and softplus encoding.*  **Inverse Problems** 37 (9),
  095004.  doi:10.1088/1361-6420/ac1511
* Schmitzer, B. (2019). *Stabilized sparse scaling algorithms for entropy
  regularized transport problems.*  **SIAM J. Sci. Comput.** 41 (3),
  A1443-A1481.  doi:10.1137/16M1106018
* Yang, Y., Engquist, B., Sun, J. & Hamfeldt, B. F. (2018). *Application
  of optimal transport and the quadratic Wasserstein metric to
  full-waveform inversion.*  **Geophysics** 83 (1), R43-R62.
  doi:10.1190/geo2016-0663.1
"""

from __future__ import annotations

import warnings

import torch

from ._utils import normalize_density, positive_transform
from .base import BaseFWILoss


def _log_sum_exp(a: torch.Tensor, dim: int) -> torch.Tensor:
    # Feydy et al. 2019, eq. 22, with the maximum subtracted first
    # (Schmitzer 2019, eq. 3.1).
    m, _ = a.max(dim=dim, keepdim=True)
    return (m.squeeze(dim) + torch.log((a - m).exp().sum(dim=dim) + 1e-30))


def _sinkhorn_potentials(
    p: torch.Tensor, q: torch.Tensor, C: torch.Tensor,
    epsilon: float, max_iter: int, tol: float,
) -> "tuple[torch.Tensor, torch.Tensor, bool]":
    """Log-domain Sinkhorn for batched 1-D problems.

    Parameters
    ----------
    p, q
        ``(N, nt)`` non-negative tensors summing to 1 along the last axis.
    C
        ``(nt, nt)`` cost matrix.
    epsilon
        Entropic regularisation, in the units of ``C``.
    max_iter, tol
        Stop when the largest change of a dual potential over one sweep is
        below ``tol`` (units of ``C``), or after ``max_iter`` sweeps.

    Returns
    -------
    ``(f, g, converged)``: the dual potentials, ``(N, nt)`` each, of the
    plan :math:`\\Pi_{ij} = \\exp((f_i + g_j - C_{ij})/\\varepsilon)`
    (Feydy et al. 2019, eq. 9; these potentials are those of the paper plus
    :math:`\\varepsilon \\log p` and :math:`\\varepsilon \\log q`).  Each
    sweep applies Feydy et al. (2019), eqs. 21 and 20, in that order.
    """
    log_p = torch.log(p.clamp_min(1e-30))
    log_q = torch.log(q.clamp_min(1e-30))
    K = -C / epsilon                              # (nt, nt)
    f = torch.zeros_like(log_p)                   # (N, nt)
    g = torch.zeros_like(log_q)                   # (N, nt)
    converged = False
    for _ in range(max_iter):
        a = K.unsqueeze(0) + (f / epsilon).unsqueeze(-1)        # (N, nt, nt)
        # Feydy et al. 2019, eq. 21 (g includes eps * log q).
        g_new = epsilon * (log_q - _log_sum_exp(a, dim=-2))
        b = K.unsqueeze(0) + (g_new / epsilon).unsqueeze(-2)    # (N, nt, nt)
        # Feydy et al. 2019, eq. 20 (f includes eps * log p).
        f_new = epsilon * (log_p - _log_sum_exp(b, dim=-1))
        change = max(float((f_new - f).abs().max()), float((g_new - g).abs().max()))
        f, g = f_new, g_new
        if change < tol:
            converged = True
            break
    return f, g, converged


def _entropic_ot(
    p: torch.Tensor, q: torch.Tensor, C: torch.Tensor,
    epsilon: float, max_iter: int, tol: float,
) -> "tuple[torch.Tensor, bool]":
    """Entropic OT value per row, differentiable with respect to ``p``, ``q``.

    The value is the dual objective at the converged potentials,
    :math:`\\langle f, p\\rangle + \\langle g, q\\rangle - \\varepsilon`
    (the counterpart of Feydy et al. 2019, eqs. 13 and 23, for the shifted
    potentials), which equals the primal
    :math:`\\sum_{ij}\\Pi_{ij}C_{ij} + \\varepsilon\\sum_{ij}\\Pi_{ij}(\\log\\Pi_{ij}-1)`.
    It is Feydy et al. (2019), eq. 1, minus
    :math:`\\varepsilon\\,(1 + H(p) + H(q))`.
    The potentials are held fixed in the backward pass: at the optimum the
    derivative with respect to ``p`` is ``f`` and that with respect to ``q``
    is ``g`` (Feydy et al. 2019, eq. 15), which gives eq. 26 for the debiased
    combination, so nothing is back-propagated through the iterations
    (Feydy et al. 2019, section 3.2).
    """
    with torch.no_grad():
        f, g, converged = _sinkhorn_potentials(p, q, C, epsilon, max_iter, tol)
    # Feydy et al. 2019, eq. 23, for the shifted potentials (hence - epsilon).
    return (f * p).sum(dim=-1) + (g * q).sum(dim=-1) - epsilon, converged


class SinkhornLoss(BaseFWILoss):
    """Sinkhorn divergence :math:`S_\\varepsilon` between positive, normalised
    traces (Feydy et al. 2019, eq. 3), with the gradient of eq. 26.

    The time axis is mapped to :math:`[0, 1]` before the cost matrix
    :math:`C_{ij} = (t_i - t_j)^2` is built, so ``epsilon`` is dimensionless
    and does not depend on ``dt`` or on the trace length.  The result is
    multiplied by the squared trace duration, so it is in squared time units
    and tends to :math:`W_2^2` as ``epsilon`` goes to zero.

    Parameters
    ----------
    epsilon
        Entropic regularisation relative to the squared trace duration.
        ``sqrt(epsilon)`` is the blur, as a fraction of the trace length:
        differences in the shape of the distributions below it are smoothed
        out.  With ``positive="square"`` or ``"abs"``, the divergence of a
        shifted isolated event is the squared shift for any ``epsilon``.
        With ``"linear"`` or ``"exp"``, whose transformed traces keep a
        constant background, shifts smaller than the blur give values well
        below :math:`W_2^2`.
    max_iter
        Maximum number of Sinkhorn sweeps.
    tol
        Convergence threshold on the change of the dual potentials per
        sweep, in the units of the normalised cost.  A warning is issued
        when ``max_iter`` is reached first.
    positive
        Positive transform applied to each signed trace before it is scaled
        to unit mass (``"linear"``: Yang et al. 2018, eq. 27; ``"softplus"``:
        Qiu 2021, eq. 43).
    c
        Constant of the ``"linear"`` transform.  ``None`` takes the largest
        absolute amplitude of the synthetic and observed live traces of the
        call, plus ``1e-6``; this value stays in the autograd graph.
    dt
        Sampling interval, used for the units of the result.
    debiased
        If ``True`` (default) return the Sinkhorn divergence
        :math:`S_\\varepsilon` (Feydy et al. 2019, eq. 3); otherwise the
        entropic OT value :math:`\\mathrm{OT}^{\\#}_\\varepsilon` defined in
        the module docstring, which is not Feydy et al. (2019), eq. 1, and
        not the Sinkhorn distance of Cuturi (2013), eq. 2.
    reduction, mask
        See :class:`BaseFWILoss`.  The mask is applied as a mute; traces that
        are masked everywhere are skipped.
    beta
        Parameter of the ``"softplus"`` encoding, in inverse data units;
        non-zero, default 1.  Only for ``positive="softplus"``.
    """

    def __init__(
        self,
        epsilon: float = 1e-2,
        max_iter: int = 2000,
        tol: float = 1e-9,
        positive: str = "linear",
        c: "float | None" = None,
        dt: float = 1.0,
        debiased: bool = True,
        reduction: str = "mean",
        mask: "torch.Tensor | None" = None,
        beta: "float | None" = None,
    ) -> None:
        super().__init__(reduction=reduction, mask=mask)
        if epsilon <= 0:
            raise ValueError(f"epsilon must be > 0, got {epsilon}")
        if max_iter <= 0:
            raise ValueError(f"max_iter must be > 0, got {max_iter}")
        if tol <= 0:
            raise ValueError(f"tol must be > 0, got {tol}")
        if positive not in ("square", "abs", "linear", "exp", "softplus"):
            raise ValueError(f"unknown positive='{positive}'")
        if dt <= 0:
            raise ValueError(f"dt must be > 0, got {dt}")
        if beta is not None and positive != "softplus":
            raise ValueError("beta is only used with positive='softplus'")
        if beta is not None and beta == 0:
            raise ValueError("beta must be non-zero")
        self.beta = float(beta) if beta is not None else None
        self.epsilon = float(epsilon)
        self.max_iter = int(max_iter)
        self.tol = float(tol)
        self.positive = positive
        self.c = float(c) if c is not None else None
        self.dt = float(dt)
        self.debiased = bool(debiased)

    def forward(self, syn: torch.Tensor, obs: torch.Tensor) -> torch.Tensor:
        s, o, _index, _ntr = self._live_traces(syn, obs)
        if s.shape[0] == 0:
            return self._reduce_traces(s.sum(dim=-1), _index, _ntr)
        N, nt = s.shape

        c_param = self.c
        if self.positive == "linear" and c_param is None:
            # Kept in the graph: the constant depends on the synthetic.
            c_param = torch.max(s.abs().max(), o.abs().max()) + 1e-6
        beta = 1.0 if self.beta is None else self.beta
        fs = positive_transform(s, method=self.positive, c=c_param, beta=beta)
        fo = positive_transform(o, method=self.positive, c=c_param, beta=beta)
        p = normalize_density(fs, dim=-1)
        q = normalize_density(fo, dim=-1)

        # Cost matrix on the unit interval (built once per call).
        t = torch.linspace(0.0, 1.0, nt, device=s.device, dtype=s.dtype)
        C = (t.unsqueeze(0) - t.unsqueeze(1)) ** 2
        args = (C, self.epsilon, self.max_iter, self.tol)

        per_trace, ok = _entropic_ot(p, q, *args)
        if self.debiased:
            OTpp, ok_p = _entropic_ot(p, p, *args)
            OTqq, ok_q = _entropic_ot(q, q, *args)
            # Feydy et al. 2019, eq. 3.
            per_trace = per_trace - 0.5 * (OTpp + OTqq)
            ok = ok and ok_p and ok_q
        if not ok:
            warnings.warn(
                f"SinkhornLoss: not converged to tol={self.tol:g} in "
                f"max_iter={self.max_iter} sweeps; the value and gradient are "
                f"approximate. Raise max_iter or epsilon.",
                RuntimeWarning,
                stacklevel=2,
            )
        duration = (nt - 1) * self.dt
        per_trace = per_trace * duration * duration

        return self._reduce_traces(per_trace, _index, _ntr)


def sinkhorn_loss(
    syn,
    obs,
    epsilon: float = 1e-2,
    max_iter: int = 2000,
    tol: float = 1e-9,
    positive: str = "linear",
    c: "float | None" = None,
    dt: float = 1.0,
    debiased: bool = True,
    reduction: str = "mean",
    beta: "float | None" = None,
) -> torch.Tensor:
    """Functional form of :class:`SinkhornLoss`."""
    return SinkhornLoss(
        epsilon=epsilon,
        max_iter=max_iter,
        tol=tol,
        positive=positive,
        c=c,
        dt=dt,
        debiased=debiased,
        reduction=reduction,
        beta=beta,
    )(syn, obs)


__all__ = ["SinkhornLoss", "sinkhorn_loss"]
