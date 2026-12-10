"""Huber and pseudo-Huber misfits.

For a residual :math:`r = d_{\\mathrm{syn}} - d_{\\mathrm{obs}}` and a
threshold :math:`\\delta > 0`, :class:`HuberLoss` evaluates

.. math::

    h_{\\delta}(r) =
        \\begin{cases}
            \\tfrac{1}{2} r^2 & |r| \\le \\delta \\\\
            \\delta |r| - \\tfrac{1}{2}\\delta^2 & |r| > \\delta
        \\end{cases}

which is the form given by Aravkin et al. (2011, eq. 4) and by Aravkin et al.
(2013, section 6.2.1, unnumbered).  The geophysical papers write the Huber
function as

.. math::

    M_{\\epsilon}(r) =
        \\begin{cases}
            r^2 / (2\\epsilon) & |r| \\le \\epsilon \\\\
            |r| - \\epsilon/2 & |r| > \\epsilon
        \\end{cases}

(Guitton & Symes 2003, eq. 1; Ha et al. 2009, eq. 1; Brossier et al. 2010,
eq. 6), so that :math:`h_{\\delta} = \\delta\\, M_{\\delta}`.

:class:`PseudoHuberLoss` evaluates

.. math::

    \\tilde h_{\\delta}(r) = \\delta^2
        \\Bigl(\\sqrt{1 + (r/\\delta)^2} - 1\\Bigr)
      = \\tfrac{1}{2}\\delta^2\\, \\varphi_{HS}(r/\\delta),

where :math:`\\varphi_{HS}(t) = 2\\sqrt{1 + t^2} - 2` is the potential
function of Charbonnier et al. (1997, Table I).  It behaves like
:math:`\\tfrac{1}{2}r^2` for :math:`|r| \\ll \\delta` and like
:math:`\\delta |r| - \\delta^2` for :math:`|r| \\gg \\delta`.

Differences from the paper
--------------------------
``HuberLoss``

* The value is :math:`\\delta` times the Huber function of Guitton & Symes
  (2003, eq. 1), Ha et al. (2009, eq. 1) and Brossier et al. (2010, eq. 6):
  the quadratic part is :math:`r^2/2` and the linear part has slope
  :math:`\\delta`, instead of :math:`r^2/(2\\epsilon)` and slope 1.  It is
  equal to Aravkin et al. (2011, eq. 4) with :math:`k = \\delta`.
* ``delta`` is a constant given by the user (default 1.0).  The papers
  set the threshold from the data: :math:`\\epsilon = \\max|d|/100`
  (Guitton & Symes 2003, eq. A-15) or
  :math:`\\epsilon = 0.2\\,\\mathrm{mean}(|d_{\\mathrm{obs}}|)` (Brossier et
  al. 2010, p. R41).  When all residuals are smaller than ``delta`` the loss
  equals the L2 misfit.
* The default ``reduction="mean"`` divides the sum by the number of samples
  (by the sum of the mask when a mask is given); the papers sum.
* Guitton & Symes (2003) apply the norm to a linear velocity-analysis
  problem.  Ha et al. (2009, eqs. 2-3) and Brossier et al. (2010) define it
  for complex frequency-domain data; here the data are real time samples.
* Not checked against Huber (1964); that paper is not in the reference
  library.

``PseudoHuberLoss``

* The value is :math:`\\delta^2/2` times :math:`\\varphi_{HS}(r/\\delta)` of
  Charbonnier et al. (1997, Table I).
* Charbonnier et al. (1997) use :math:`\\varphi_{HS}` as a potential on image
  gradients in a regularisation term.  Here it is applied to data residuals.
  The name "pseudo-Huber" does not appear in that paper.
* ``delta`` is a constant (default 1.0) and the default reduction is the
  mean, as for ``HuberLoss``.
* The expression is evaluated as written.  In single precision the value
  loses digits when :math:`(r/\\delta)^2` is below about :math:`10^{-7}`; the
  gradient is not affected.

Equation numbers of Aravkin et al. (2011) follow the SLIM author version;
those of Aravkin et al. (2013) follow the arXiv version (arXiv:1211.3724).

References
----------
* Huber, P. J. (1964). *Robust estimation of a location parameter.* Ann.
  Math. Stat. 35 (1), 73-101. doi:10.1214/aoms/1177703732
* Guitton, A. & Symes, W. W. (2003). *Robust inversion of seismic data using
  the Huber norm.* **Geophysics** 68 (4), 1310-1319. doi:10.1190/1.1598124
* Ha, T., Chung, W. & Shin, C. (2009). *Waveform inversion using a
  back-propagation algorithm and a Huber function norm.* **Geophysics**
  74 (3), R15-R24. doi:10.1190/1.3112572
* Brossier, R., Operto, S. & Virieux, J. (2010). *Which data residual norm
  for robust elastic frequency-domain full waveform inversion?* **Geophysics**
  75 (3), R37-R46. doi:10.1190/1.3379323
* Aravkin, A., van Leeuwen, T. & Herrmann, F. (2011). *Robust full-waveform
  inversion using the Student's t-distribution.* SEG Technical Program
  Expanded Abstracts, 2669-2673. doi:10.1190/1.3627747
* Aravkin, A. Y., Burke, J. V. & Friedlander, M. P. (2013). *Variational
  properties of value functions.* **SIAM J. Optim.** 23 (3), 1689-1717.
  doi:10.1137/120899157
* Charbonnier, P., Blanc-Feraud, L., Aubert, G. & Barlaud, M. (1997).
  *Deterministic edge-preserving regularization in computed imaging.*
  **IEEE Trans. Image Process.** 6 (2), 298-311. doi:10.1109/83.551699
"""

from __future__ import annotations

import torch

from .base import BaseFWILoss


class HuberLoss(BaseFWILoss):
    """Huber misfit, :math:`\\delta` times Guitton & Symes (2003, eq. 1).

    Parameters
    ----------
    delta : float
        Threshold between the quadratic and the linear part, in data units.
        It is not estimated from the data.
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

    def _pointwise(self, syn: torch.Tensor, obs: torch.Tensor) -> torch.Tensor:
        r = syn - obs
        a = r.abs()
        d = self.delta
        # Aravkin 2011, eq. 4 (k = delta); delta times Guitton & Symes 2003, eq. 1
        quad = 0.5 * r * r
        lin = d * (a - 0.5 * d)
        return torch.where(a <= d, quad, lin)


class PseudoHuberLoss(BaseFWILoss):
    """Pseudo-Huber misfit, :math:`\\delta^2/2` times :math:`\\varphi_{HS}(r/\\delta)` of Charbonnier et al. (1997, Table I).

    Parameters
    ----------
    delta : float
        Scale of the transition from quadratic to linear growth, in data
        units.  It is not estimated from the data.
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

    def _pointwise(self, syn: torch.Tensor, obs: torch.Tensor) -> torch.Tensor:
        r = syn - obs
        d = self.delta
        # (delta^2 / 2) * phi_HS(r / delta), Charbonnier 1997, Table I
        return d * d * (torch.sqrt(1.0 + (r / d) ** 2) - 1.0)


def huber_loss(
    syn: torch.Tensor,
    obs: torch.Tensor,
    delta: float = 1.0,
    reduction: str = "mean",
) -> torch.Tensor:
    return HuberLoss(delta=delta, reduction=reduction)(syn, obs)


def pseudo_huber_loss(
    syn: torch.Tensor,
    obs: torch.Tensor,
    delta: float = 1.0,
    reduction: str = "mean",
) -> torch.Tensor:
    return PseudoHuberLoss(delta=delta, reduction=reduction)(syn, obs)


__all__ = [
    "HuberLoss",
    "PseudoHuberLoss",
    "huber_loss",
    "pseudo_huber_loss",
]
