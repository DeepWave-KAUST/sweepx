"""Least-absolute-value (L1) misfit.

For the residual :math:`r = d_{\\mathrm{syn}} - d_{\\mathrm{obs}}`,

.. math::

    \\mathcal{J}_{L_1}(m) = \\sum_{s,t,r,c} \\bigl| r[s,t,r,c] \\bigr| .

This is the criterion :math:`W_{L_1} = |(d - f(m))/\\sigma|` of Crase et al.
(1990, eq. 3), summed as in their eq. 1, with :math:`\\sigma = 1`, and
:math:`C_{\\ell_1} = \\sum_i |s_{d_i} \\Delta d_i|` of Brossier et al. (2010,
eq. 4) for real data with :math:`S_d = I`.  The derivative with respect to
the synthetic data is :math:`\\operatorname{sgn}(r)` (Brossier et al. 2010,
eq. 5, for real data) with :math:`\\operatorname{sgn}(0) = 0` (Crase et al.
1990, eq. 13; Brossier et al. assume :math:`|\\Delta d_i| > 0`).

Differences from the paper
--------------------------
* The default ``reduction="mean"`` divides the sum by the number of samples
  (by the sum of the mask when a mask is given).  ``reduction="sum"`` gives
  the sum of the equations above.
* There is no error deviation :math:`\\sigma` (Crase et al. 1990) and no data
  weighting :math:`S_d` (Brossier et al. 2010).
* Brossier et al. (2010) define the norm for complex frequency-domain data;
  here the data are real time-domain samples.

References
----------
* Crase, E., Pica, A., Noble, M., McDonald, J. & Tarantola, A. (1990).
  *Robust elastic nonlinear waveform inversion: Application to real data.*
  **Geophysics** 55 (5), 527-538. doi:10.1190/1.1442864
* Brossier, R., Operto, S. & Virieux, J. (2010). *Which data residual norm
  for robust elastic frequency-domain full waveform inversion?* **Geophysics**
  75 (3), R37-R46. doi:10.1190/1.3379323
"""

from __future__ import annotations

import torch

from .base import BaseFWILoss


class L1Loss(BaseFWILoss):
    """Least-absolute-value misfit (Crase et al. 1990, eq. 3; Brossier et al. 2010, eq. 4)."""

    def _pointwise(self, syn: torch.Tensor, obs: torch.Tensor) -> torch.Tensor:
        # Crase 1990, eq. 3 (sigma = 1); Brossier 2010, eq. 4 (S_d = I)
        return (syn - obs).abs()


def l1_loss(
    syn: torch.Tensor, obs: torch.Tensor, reduction: str = "mean"
) -> torch.Tensor:
    """Functional form of :class:`L1Loss`."""
    return L1Loss(reduction=reduction)(syn, obs)


__all__ = ["L1Loss", "l1_loss"]
