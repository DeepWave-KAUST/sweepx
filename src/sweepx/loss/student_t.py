"""Student's t misfit of Aravkin, van Leeuwen & Herrmann (2011).

For the residual :math:`r = d_{\\mathrm{syn}} - d_{\\mathrm{obs}}`, degrees of
freedom :math:`\\nu` and scale :math:`\\sigma` the sample misfit is

.. math::

    \\rho^{\\nu,\\sigma}(r) \\;=\\; \\tfrac{\\nu+1}{2}\\,
        \\log\\!\\Bigl(1 + \\tfrac{1}{\\nu}(r/\\sigma)^2\\Bigr).

The objective of the paper is

.. math::

    \\phi_T(m) = \\frac{s + l}{2} \\sum_i \\log\\bigl(s + r_i^2\\bigr)
    \\quad\\text{(Aravkin et al. 2011, eq. 7)}

with :math:`l = 1` and :math:`s` the degrees of freedom.  For
:math:`\\sigma = 1` and :math:`\\nu = s`,
:math:`\\sum_i \\rho^{\\nu,1}(r_i) = \\phi_T - \\tfrac{\\nu+1}{2} N \\log\\nu`
for :math:`N` samples, so the two have the same gradient.  Aravkin et al.
(2013, eq. 7.1) write the penalty as :math:`\\log(1 + x^2/\\nu)`;
:math:`\\rho^{\\nu,1}` is :math:`(\\nu+1)/2` times that.

The derivative with respect to the residual is
:math:`(\\nu+1)\\,r / (\\nu\\sigma^2 + r^2)`.  It tends to zero for
:math:`|r| \\to \\infty`.

Limits:

* :math:`\\nu = 1`: :math:`\\rho = \\log(1 + (r/\\sigma)^2)`, which is
  :math:`2/\\sigma^2` times ``CauchyLoss(c=sigma)``.
* :math:`\\nu \\to \\infty`: :math:`\\rho \\to r^2 / (2\\sigma^2)`, which is
  ``L2Loss(half=True)`` divided by :math:`\\sigma^2`.

Differences from the paper
--------------------------
* The value differs from Aravkin et al. (2011, eq. 7) by the constant
  :math:`\\tfrac{\\nu+1}{2}\\log\\nu` per sample (:math:`\\sigma = 1`).  The
  gradient is that of eq. 7.
* The scale ``sigma`` is not part of eq. 7, which has unit scale.  It is the
  scale of the standard Student's t density; ``sigma = 1`` gives eq. 7.
  ``sigma`` is a constant and is not estimated from the data.  When all
  residuals are much smaller than :math:`\\sqrt{\\nu}\\,\\sigma` the loss is
  :math:`(\\nu+1)/(2\\nu\\sigma^2)\\, r^2`, a scaled L2 misfit.
* The default is ``nu = 1``.  Aravkin et al. (2011, p. 2) take the degrees of
  freedom small, "for example 2 or 3".
* The gradient printed as eq. 9 of Aravkin et al. (2011) has the factor
  :math:`(s+l)/2`.  The derivative of eq. 7, which automatic differentiation
  returns here, has the factor :math:`s + l`.
* The default ``reduction="mean"`` divides the sum by the number of samples
  (by the sum of the mask when a mask is given); eq. 7 is a sum.
* ``full_nll=True`` adds the normalisation constant of the Student's t
  density, :math:`\\log\\Gamma(\\nu/2) - \\log\\Gamma((\\nu+1)/2)
  + \\tfrac{1}{2}\\log(\\nu\\pi) + \\log\\sigma`, to every sample.  This
  constant is not in eq. 7.

Equation numbers of Aravkin et al. (2011) follow the SLIM author version;
those of Aravkin et al. (2013) follow the arXiv version (arXiv:1211.3724).

References
----------
* Aravkin, A., van Leeuwen, T. & Herrmann, F. (2011). *Robust full-waveform
  inversion using the Student's t-distribution.* SEG Technical Program
  Expanded Abstracts, 2669-2673. doi:10.1190/1.3627747
* Aravkin, A. Y., Burke, J. V. & Friedlander, M. P. (2013). *Variational
  properties of value functions.* **SIAM J. Optim.** 23 (3), 1689-1717.
  doi:10.1137/120899157
"""

from __future__ import annotations

import math

import torch

from .base import BaseFWILoss


class StudentTLoss(BaseFWILoss):
    """Student's t misfit (Aravkin et al. 2011, eq. 7, up to an additive constant).

    Parameters
    ----------
    nu
        Degrees of freedom :math:`s` of eq. 7 (``nu > 0``).  ``nu = 1`` gives
        the Cauchy misfit times :math:`2/\\sigma^2`; ``nu -> infinity`` gives
        the L2 misfit divided by :math:`\\sigma^2`.
    sigma
        Scale (``sigma > 0``), in data units.  Eq. 7 corresponds to
        ``sigma = 1``.
    full_nll
        If ``True`` add the normalisation constant of the Student's t
        density to every sample.  Default ``False``; the constant does not
        change the gradient.
    reduction, mask
        See :class:`BaseFWILoss`.
    """

    def __init__(
        self,
        nu: float = 1.0,
        sigma: float = 1.0,
        full_nll: bool = False,
        reduction: str = "mean",
        mask: "torch.Tensor | None" = None,
    ) -> None:
        super().__init__(reduction=reduction, mask=mask)
        if nu <= 0:
            raise ValueError(f"nu must be > 0, got {nu}")
        if sigma <= 0:
            raise ValueError(f"sigma must be > 0, got {sigma}")
        self.nu = float(nu)
        self.sigma = float(sigma)
        self.full_nll = bool(full_nll)

    def _pointwise(self, syn: torch.Tensor, obs: torch.Tensor) -> torch.Tensor:
        r = syn - obs
        nu, sigma = self.nu, self.sigma
        u = (r / sigma) ** 2
        # Aravkin 2011, eq. 7 minus (nu + 1)/2 * log(nu), with scale sigma
        rho = 0.5 * (nu + 1.0) * torch.log1p(u / nu)
        if self.full_nll:
            # -log p(r) = rho(r) + const, where the constant is
            #   log Gamma(nu/2) - log Gamma((nu+1)/2) + 1/2 log(nu pi) + log sigma.
            const = (
                math.lgamma(nu / 2.0)
                - math.lgamma((nu + 1.0) / 2.0)
                + 0.5 * math.log(nu * math.pi)
                + math.log(sigma)
            )
            rho = rho + const
        return rho


def student_t_loss(
    syn: torch.Tensor,
    obs: torch.Tensor,
    nu: float = 1.0,
    sigma: float = 1.0,
    full_nll: bool = False,
    reduction: str = "mean",
) -> torch.Tensor:
    return StudentTLoss(
        nu=nu, sigma=sigma, full_nll=full_nll, reduction=reduction
    )(syn, obs)


__all__ = ["StudentTLoss", "student_t_loss"]
