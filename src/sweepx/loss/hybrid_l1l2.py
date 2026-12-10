"""Hybrid l1/l2 misfit of Bube & Langan (1997).

For each residual sample :math:`r = d_{\\mathrm{syn}} - d_{\\mathrm{obs}}`,

.. math::

    \\rho_{\\delta}(r) = \\delta^2 \\Bigl(\\sqrt{1 + (r/\\delta)^2} - 1\\Bigr)
                     = \\delta^2 f(r), \\qquad
    f(r) = \\sqrt{1 + (r/\\sigma)^2} - 1
    \\quad\\text{(Bube and Langan 1997, eq. 15)}

with :math:`\\sigma = \\delta`.  The objective of the paper is
:math:`J_f(x) = \\sum_i f(r_i)` (eq. 8).  The same function is
:math:`c_i = (1 + |s_{d_i}\\Delta d_i|^2/\\epsilon^2)^{1/2} - 1` of Brossier
et al. (2010, eq. 8) and :math:`H_\\sigma` of Aravkin et al. (2011, eq. 3).

* For :math:`|r| \\ll \\delta`, :math:`\\rho_\\delta \\approx \\tfrac{1}{2} r^2`.
* For :math:`|r| \\gg \\delta`, :math:`\\rho_\\delta \\approx \\delta|r| - \\delta^2`.

These are :math:`\\delta^2` times the limits :math:`\\tfrac{1}{2}(r/\\sigma)^2`
and :math:`|r|/\\sigma` of Bube & Langan (1997, eq. 16).

The class evaluates the same expression as
:class:`sweepx.loss.huber.PseudoHuberLoss`; it is kept under the name used in
the seismic literature.

Differences from the paper
--------------------------
* The value is :math:`\\delta^2` times Bube & Langan (1997, eq. 15), so that
  the small-residual limit is :math:`r^2/2` for every ``delta``.  The
  derivative with respect to the residual is :math:`\\delta^2` times the
  source term of Brossier et al. (2010, eq. 10).
* ``delta`` is one constant for all samples (default 1.0).  The paper
  allows one :math:`\\sigma_i` per datum (eqs. 17-18) and relates it to the
  standard deviation of the data errors; Brossier et al. (2010, p. R41) use
  :math:`\\epsilon = 0.2\\,\\mathrm{mean}(|d_{\\mathrm{obs}}|)`.  When all
  residuals are much smaller than ``delta`` the loss equals the L2 misfit.
* The default ``reduction="mean"`` divides the sum by the number of samples
  (by the sum of the mask when a mask is given); eq. 8 is a sum.
* Bube & Langan (1997) minimise the function for linear systems
  (tomography) with iteratively reweighted least squares.  Here it is a data
  misfit differentiated by automatic differentiation.
* The expression is evaluated as written.  In single precision the value
  loses digits when :math:`(r/\\delta)^2` is below about :math:`10^{-7}`; the
  gradient is not affected.

Equation numbers of Aravkin et al. (2011) follow the SLIM author version.

References
----------
* Bube, K. P. & Langan, R. T. (1997). *Hybrid l1/l2 minimization with
  applications to tomography.* **Geophysics** 62 (4), 1183-1195.
  doi:10.1190/1.1444219
* Brossier, R., Operto, S. & Virieux, J. (2010). *Which data residual norm
  for robust elastic frequency-domain full waveform inversion?* **Geophysics**
  75 (3), R37-R46. doi:10.1190/1.3379323
* Aravkin, A., van Leeuwen, T. & Herrmann, F. (2011). *Robust full-waveform
  inversion using the Student's t-distribution.* SEG Technical Program
  Expanded Abstracts, 2669-2673. doi:10.1190/1.3627747
"""

from __future__ import annotations

import torch

from .base import BaseFWILoss
from .huber import PseudoHuberLoss


class HybridL1L2Loss(BaseFWILoss):
    """Hybrid l1/l2 misfit, :math:`\\delta^2` times Bube & Langan (1997, eq. 15).

    Parameters
    ----------
    delta : float
        The constant :math:`\\sigma` of eq. 15, in data units.  It is not
        estimated from the data.
    reduction, mask
        See :class:`BaseFWILoss`.
    """

    def __init__(
        self,
        delta: float = 1.0,
        reduction: str = "mean",
        mask: "torch.Tensor | None" = None,
    ) -> None:
        super().__init__(reduction=reduction, mask=mask)
        if delta <= 0:
            raise ValueError(f"delta must be > 0, got {delta}")
        self.delta = float(delta)
        self._impl = PseudoHuberLoss(delta=delta, reduction="none")

    def _pointwise(self, syn: torch.Tensor, obs: torch.Tensor) -> torch.Tensor:
        # The formula is evaluated here; ``_impl`` is not called, so the
        # reduction and the mask are those of this instance.
        d = self.delta
        r = syn - obs
        # delta^2 * f(r), Bube & Langan 1997, eq. 15 (sigma = delta)
        return d * d * (torch.sqrt(1.0 + (r / d) ** 2) - 1.0)


def hybrid_l1l2_loss(
    syn: torch.Tensor,
    obs: torch.Tensor,
    delta: float = 1.0,
    reduction: str = "mean",
) -> torch.Tensor:
    return HybridL1L2Loss(delta=delta, reduction=reduction)(syn, obs)


__all__ = ["HybridL1L2Loss", "hybrid_l1l2_loss"]
