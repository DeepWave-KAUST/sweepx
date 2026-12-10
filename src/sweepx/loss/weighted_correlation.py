"""Weighted norm of the cross-correlation (van Leeuwen & Mulder 2010).

The correlation of the observed and the modelled trace,

.. math::

    C(\\tau) = \\int d_\\mathrm{obs}(t + \\tau)\\,d_\\mathrm{syn}(t)\\,dt
    \\quad\\text{(van Leeuwen \\& Mulder 2010, eq. 6)},

is multiplied by a weight :math:`W(\\tau)` and its squared norm is the misfit,

.. math::

    \\phi_W = \\lVert W\\cdot C\\rVert_2^2 = \\int W(\\tau)^2\\,C(\\tau)^2\\,d\\tau
    \\quad\\text{(eq. 12)}.

Two weights are given in the paper:

* ``weight="linear"``: :math:`W^{(1)}_{t_0}(\\tau) = \\Pi_{t_0}(\\tau)\\,\\tau`
  with :math:`\\Pi_{t_0}(\\tau) = 1` for :math:`|\\tau/t_0| \\le 1` and 0
  otherwise (eq. 14).  It penalises correlation energy away from zero lag
  and is minimised; for one event shifted by :math:`\\Delta T` and an even
  :math:`\\chi = F^2`, :math:`\\phi_W = \\Delta T^2\\lVert F\\rVert_2^2 +
  \\lVert W F\\rVert_2^2` (eqs. 16 and A7), with :math:`F` the correlation
  of the two source signatures.
* ``weight="gaussian"``: :math:`W^{(2)}_{t_0}(\\tau) = e^{-(\\tau/t_0)^2}`
  (eq. 15).  :math:`\\phi_W` has its maximum at zero shift (Appendix A);
  the loss returns :math:`-\\phi_W` so that it is minimised.

:math:`t_0` controls the width of the weight, that is, the largest lag
over which events interact.  The adjoint source is
:math:`\\partial\\phi_W/\\partial d_\\mathrm{syn}(t) = 2\\int W(\\tau)^2
C(\\tau)\\,d_\\mathrm{obs}(t + \\tau)\\,d\\tau` (eq. B3, there without the
factor 2), obtained here by autograd.

Discretisation: :math:`C(\\tau_k) = \\sum_t d_\\mathrm{syn}(t)\\,
d_\\mathrm{obs}(t + \\tau_k)\\,dt` for the lags
:math:`\\tau_k = k\\,dt`, :math:`k = -(n_t - 1), \\dots, n_t - 1`, by
zero-padded FFTs (no wrap-around), and :math:`\\phi_W = \\sum_k W(\\tau_k)^2
C(\\tau_k)^2\\,dt`.

Differences from the paper
--------------------------
* ``weight="gaussian"`` returns :math:`-\\phi_W`; the paper maximises
  :math:`\\phi_W`.
* Neither the correlation nor the misfit is normalised, as in the paper:
  :math:`\\phi_W` scales with the fourth power of the amplitude.  With the
  Gaussian weight a larger synthetic amplitude always lowers the loss, so
  the misfit measures traveltime, not amplitude.
* The integrals are sums over the samples times ``dt``; with the default
  ``dt = 1`` the lags and :math:`t_0` are in samples.
* Eq. B3 gives the adjoint source without the factor 2 of the derivative of
  the square; the gradient here is the derivative of the returned value.
* The mask is applied as a mute and fully masked traces are skipped.
  ``reduction="mean"`` averages over the live traces.

References
----------
* van Leeuwen, T. & Mulder, W. A. (2010). *A correlation-based misfit
  criterion for wave-equation traveltime tomography.*  **Geophys. J. Int.**
  182 (3), 1383-1394.  doi:10.1111/j.1365-246X.2010.04681.x
"""

from __future__ import annotations

import torch

from .base import BaseFWILoss
from .traveltime import _cross_correlation

_WEIGHTS = ("linear", "gaussian")


class WeightedCorrelationLoss(BaseFWILoss):
    """Weighted norm of the cross-correlation (van Leeuwen & Mulder 2010,
    eq. 12) with the linear (eq. 14) or Gaussian (eq. 15) weight.

    Parameters
    ----------
    t0
        Width :math:`t_0` of the weight, in the units of ``dt`` (required;
        the paper uses 1 s, 0.1 s and 0.01 s in its figures).
    weight
        ``"linear"`` (default): :math:`\\Pi_{t_0}(\\tau)\\,\\tau`, minimised.
        ``"gaussian"``: :math:`e^{-(\\tau/t_0)^2}`; the loss is
        :math:`-\\lVert W\\cdot C\\rVert^2` because the paper maximises the
        norm.
    dt
        Sampling interval.  Default 1 (lags and ``t0`` in samples).
    reduction, mask
        See :class:`BaseFWILoss`.  The mask is applied as a mute; traces that
        are masked everywhere are left out.
    """

    def __init__(
        self,
        t0: float,
        weight: str = "linear",
        dt: float = 1.0,
        reduction: str = "mean",
        mask: "torch.Tensor | None" = None,
    ) -> None:
        super().__init__(reduction=reduction, mask=mask)
        if weight not in _WEIGHTS:
            raise ValueError(f"weight must be one of {_WEIGHTS}, got {weight!r}")
        if t0 <= 0:
            raise ValueError(f"t0 must be > 0, got {t0}")
        if dt <= 0:
            raise ValueError(f"dt must be > 0, got {dt}")
        self.t0 = float(t0)
        self.weight = weight
        self.dt = float(dt)

    def weight_squared(self, nt: int, device=None, dtype=torch.float64) -> torch.Tensor:
        """:math:`W(\\tau_k)^2` on the lags :math:`k = -(n_t-1), \\dots, n_t-1`
        (eqs. 14 and 15)."""
        tau = torch.arange(-(nt - 1), nt, device=device, dtype=dtype) * self.dt
        if self.weight == "linear":
            w = torch.where(tau.abs() <= self.t0, tau, torch.zeros_like(tau))
        else:
            w = torch.exp(-(tau / self.t0) ** 2)
        return w ** 2

    def forward(self, syn: torch.Tensor, obs: torch.Tensor) -> torch.Tensor:
        s, o, index, ntr = self._live_traces(syn, obs)
        if s.shape[0] == 0:
            return self._reduce_traces(s.sum(dim=-1), index, ntr)
        nt = s.shape[-1]
        # eq. 6: C(tau) = int d_obs(t + tau) d_syn(t) dt.
        c = _cross_correlation(s, o) * self.dt                 # (N, 2 nt - 1)
        w2 = self.weight_squared(nt, device=s.device, dtype=s.dtype)
        # eq. 12: ||W C||_2^2.
        phi = (w2 * c ** 2).sum(dim=-1) * self.dt
        per_trace = phi if self.weight == "linear" else -phi
        return self._reduce_traces(per_trace, index, ntr)


def weighted_correlation_loss(
    syn,
    obs,
    t0: float,
    weight: str = "linear",
    dt: float = 1.0,
    reduction: str = "mean",
) -> torch.Tensor:
    """Functional form of :class:`WeightedCorrelationLoss`."""
    return WeightedCorrelationLoss(t0, weight=weight, dt=dt, reduction=reduction)(syn, obs)


__all__ = ["WeightedCorrelationLoss", "weighted_correlation_loss"]
