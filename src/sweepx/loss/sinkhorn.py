"""Sinkhorn / entropic-OT FWI misfit (Cuturi 2013; Feydy et al. 2019).

For two discrete probability measures :math:`p, q` on the time grid
:math:`\\{t_i\\}_{i=0}^{n_t-1}` and a cost matrix :math:`C_{ij} = (t_i -
t_j)^2`, the entropy-regularised optimal transport ("Sinkhorn") problem
is

.. math::

    \\mathrm{OT}_\\varepsilon(p, q) \\;=\\;
        \\min_{\\Pi \\in \\Pi(p, q)} \\sum_{ij} C_{ij}\\,\\Pi_{ij}
        + \\varepsilon\\sum_{ij} \\Pi_{ij}\\bigl(\\log \\Pi_{ij} - 1\\bigr),

solved by Sinkhorn iterations (matrix-scaling on
:math:`K_{ij} = e^{-C_{ij}/\\varepsilon}`) in the log domain, run until the
dual potentials stop changing.  The time grid is mapped to :math:`[0, 1]`,
so :math:`\\varepsilon` is relative to the squared trace duration.

The *Sinkhorn divergence* (Feydy et al. 2019)

.. math::

    S_\\varepsilon(p, q) = \\mathrm{OT}_\\varepsilon(p, q) - \\tfrac{1}{2}\\mathrm{OT}_\\varepsilon(p, p) - \\tfrac{1}{2}\\mathrm{OT}_\\varepsilon(q, q)

is a *true* divergence (non-negative, zero iff :math:`p=q`) and is what
we return by default (``debiased=True``).  Setting ``debiased=False``
returns the raw :math:`\\mathrm{OT}_\\varepsilon`.

References
----------
* Cuturi, M. (2013). *Sinkhorn distances: lightspeed computation of
  optimal transport.*  NeurIPS 26.  arXiv:1306.0895.
* Feydy, J., Séjourné, T., Vialard, F.-X., Amari, S., Trouvé, A. &
  Peyré, G. (2019). *Interpolating between optimal transport and MMD
  using Sinkhorn divergences.*  AISTATS 22, 2681-2690.
  arXiv:1810.08278.
* Schmitzer, B. (2019). *Stabilised sparse scaling algorithms for entropy
  regularised transport problems.*  SIAM J. Sci. Comput. 41 (3),
  A1443-A1481.  doi:10.1137/16M1106018
"""

from __future__ import annotations

import warnings

import torch

from ._utils import normalize_density, positive_transform
from .base import BaseFWILoss


def _log_sum_exp(a: torch.Tensor, dim: int) -> torch.Tensor:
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
    plan :math:`\\Pi_{ij} = \\exp((f_i + g_j - C_{ij})/\\varepsilon)`.
    """
    log_p = torch.log(p.clamp_min(1e-30))
    log_q = torch.log(q.clamp_min(1e-30))
    K = -C / epsilon                              # (nt, nt)
    f = torch.zeros_like(log_p)                   # (N, nt)
    g = torch.zeros_like(log_q)                   # (N, nt)
    converged = False
    for _ in range(max_iter):
        a = K.unsqueeze(0) + (f / epsilon).unsqueeze(-1)        # (N, nt, nt)
        g_new = epsilon * (log_q - _log_sum_exp(a, dim=-2))
        b = K.unsqueeze(0) + (g_new / epsilon).unsqueeze(-2)    # (N, nt, nt)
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
    :math:`\\langle f, p\\rangle + \\langle g, q\\rangle - \\varepsilon`,
    which equals the primal
    :math:`\\sum_{ij}\\Pi_{ij}C_{ij} + \\varepsilon\\sum_{ij}\\Pi_{ij}(\\log\\Pi_{ij}-1)`.
    The potentials are held fixed in the backward pass: at the optimum the
    derivative with respect to ``p`` is ``f`` (Feydy et al. 2019, eq. 26),
    so nothing is back-propagated through the iterations.
    """
    with torch.no_grad():
        f, g, converged = _sinkhorn_potentials(p, q, C, epsilon, max_iter, tol)
    return (f * p).sum(dim=-1) + (g * q).sum(dim=-1) - epsilon, converged


class SinkhornLoss(BaseFWILoss):
    """Sinkhorn / entropic-OT FWI misfit.

    The time axis is mapped to :math:`[0, 1]` before the cost matrix
    :math:`C_{ij} = (t_i - t_j)^2` is built, so ``epsilon`` is dimensionless
    and does not depend on ``dt`` or on the trace length.  The result is
    multiplied by the squared trace duration, so it is in squared time units
    and tends to :math:`W_2^2` as ``epsilon`` goes to zero.

    Parameters
    ----------
    epsilon
        Entropic regularisation relative to the squared trace duration.
        ``sqrt(epsilon)`` is the blur, as a fraction of the trace length,
        below which time shifts are not resolved.
    max_iter
        Maximum number of Sinkhorn sweeps.
    tol
        Convergence threshold on the change of the dual potentials per
        sweep, in the units of the normalised cost.  A warning is issued
        when ``max_iter`` is reached first.
    positive
        Positive transform applied to each signed trace.
    dt
        Sampling interval, used for the units of the result.
    debiased
        If ``True`` (default) return the Sinkhorn divergence
        :math:`S_\\varepsilon`; otherwise the entropic OT value
        :math:`\\mathrm{OT}_\\varepsilon` defined in the module docstring.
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
    ) -> None:
        super().__init__(reduction=reduction, mask=mask)
        if epsilon <= 0:
            raise ValueError(f"epsilon must be > 0, got {epsilon}")
        if max_iter <= 0:
            raise ValueError(f"max_iter must be > 0, got {max_iter}")
        if tol <= 0:
            raise ValueError(f"tol must be > 0, got {tol}")
        if positive not in ("square", "abs", "linear", "exp"):
            raise ValueError(f"unknown positive='{positive}'")
        if dt <= 0:
            raise ValueError(f"dt must be > 0, got {dt}")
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
        fs = positive_transform(s, method=self.positive, c=c_param)
        fo = positive_transform(o, method=self.positive, c=c_param)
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
) -> torch.Tensor:
    return SinkhornLoss(
        epsilon=epsilon,
        max_iter=max_iter,
        tol=tol,
        positive=positive,
        c=c,
        dt=dt,
        debiased=debiased,
        reduction=reduction,
    )(syn, obs)


__all__ = ["SinkhornLoss", "sinkhorn_loss"]
