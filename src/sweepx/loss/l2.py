"""Least-squares (L2) misfit.

For the residual :math:`r = d_{\\text{syn}} - d_{\\text{obs}}` (canonical
layout ``(nshots, nt, nreceivers, nchannel)``) the misfit is

.. math::

    \\mathcal{J}_{L_2}(m) = \\tfrac{1}{2} \\sum_{s,t,r,c} r[s,t,r,c]^2 .

This is the data term of the functional of Tarantola (1984, eq. 12),

.. math::

    2S(m) = [p_0 - f(m)]^{*} C_p^{-1} [p_0 - f(m)]
          + [m_0 - m]^{*} C_m^{-1} [m_0 - m],

with :math:`C_p = I`.  It is also the criterion
:math:`W_{L_2} = \\tfrac{1}{2}[(d - f(m))/\\sigma]^2` of Crase et al. (1990,
eq. 2), summed as in their eq. 1, with :math:`\\sigma = 1`.

Differences from the paper
--------------------------
* The default ``reduction="mean"`` divides the sum by the number of samples
  (by the sum of the mask when a mask is given).  ``reduction="sum"`` with
  ``half=True`` gives the data term of Tarantola (1984, eq. 12) with
  :math:`C_p = I`.
* There is no data covariance :math:`C_p` (no :math:`\\sigma` of Crase et al.
  1990, eq. 2) and no model term :math:`[m_0 - m]^{*} C_m^{-1} [m_0 - m]`.
* The sum runs over samples; it is not multiplied by the time step.
* ``half=False`` returns twice the value, i.e. :math:`2S` instead of
  :math:`S`.
* Not checked against Lailly (1983); that paper is not in the reference
  library.

References
----------
* Tarantola, A. (1984). *Inversion of seismic reflection data in the
  acoustic approximation.* **Geophysics** 49 (8), 1259-1266.
  doi:10.1190/1.1441754
* Crase, E., Pica, A., Noble, M., McDonald, J. & Tarantola, A. (1990).
  *Robust elastic nonlinear waveform inversion: Application to real data.*
  **Geophysics** 55 (5), 527-538. doi:10.1190/1.1442864
* Lailly, P. (1983). *The seismic inverse problem as a sequence of before
  stack migrations.* Conference on Inverse Scattering: Theory and
  Application, SIAM, 206-220.
* Virieux, J. & Operto, S. (2009). *An overview of full-waveform inversion
  in exploration geophysics.* **Geophysics** 74 (6), WCC1-WCC26.
  doi:10.1190/1.3238367
"""

from __future__ import annotations

import torch

from .base import BaseFWILoss


class L2Loss(BaseFWILoss):
    """Least-squares misfit (Tarantola 1984, eq. 12, data term with unit covariance).

    Parameters
    ----------
    reduction
        ``"mean"`` (default), ``"sum"`` or ``"none"``.  ``"sum"`` returns the
        data term of :math:`S` in eq. 12 with :math:`C_p = I` when
        ``half=True`` (default), and that of :math:`2S` when ``half=False``.
        ``"mean"`` divides the sum by the number of samples, or by the sum of
        the mask when a mask is given.
    half
        If ``True`` (default) the sample misfit is :math:`\\tfrac{1}{2} r^2`,
        so that the gradient with respect to :math:`d_{\\text{syn}}` is the
        residual (for ``reduction="sum"``).  If ``False`` it is :math:`r^2`.
    mask
        Optional mask broadcastable to the inputs.  Samples where it is zero
        are left out of the sum and of the mean.
    """

    def __init__(
        self,
        reduction: str = "mean",
        half: bool = True,
        mask: "torch.Tensor | None" = None,
    ) -> None:
        super().__init__(reduction=reduction, mask=mask)
        self.half = bool(half)

    def _pointwise(self, syn: torch.Tensor, obs: torch.Tensor) -> torch.Tensor:
        r = syn - obs
        # Tarantola 1984, eq. 12 (data term, C_p = I)
        m = r * r
        if self.half:
            # S rather than 2S
            m = 0.5 * m
        return m


def l2_loss(
    syn: torch.Tensor,
    obs: torch.Tensor,
    reduction: str = "mean",
    half: bool = True,
) -> torch.Tensor:
    """Functional form of :class:`L2Loss`."""
    return L2Loss(reduction=reduction, half=half)(syn, obs)


__all__ = ["L2Loss", "l2_loss"]
