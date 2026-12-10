"""Envelope misfits of Wu, Luo & Wu (2014) and Bozdağ, Trampert & Tromp (2011).

For a real trace :math:`d(t)` the analytic signal is
:math:`a(t) = d(t) + i\\,\\mathcal H[d](t)` (Wu et al. 2014, eq. 13) and the
envelope is

.. math::

    E(t) = \\sqrt{d^2(t) + \\mathcal H[d]^2(t)}
    \\qquad\\text{(Wu et al. 2014, eq. 14; Bozdağ et al. 2011, eq. 19)}.

:class:`EnvelopeLoss` evaluates one of four misfits.

* **Envelope difference** (``p=2``, default).  The power objective of
  Wu et al. is

  .. math::

      \\sigma = \\tfrac12 \\sum_{s,r} \\int_0^T
          \\bigl| E_{\\mathrm{syn}}^{\\,q}(t) - E_{\\mathrm{obs}}^{\\,q}(t) \\bigr|^2
          \\,\\mathrm dt
      \\qquad\\text{(Wu et al. 2014, eq. 6)},

  where :math:`q` is the power applied to the envelope (written :math:`p` in
  the paper).  ``p=2`` computes eq. 6 with :math:`q = 1`:
  :math:`\\tfrac12 \\sum (E_{\\mathrm{syn}} - E_{\\mathrm{obs}})^2`.

* **Squared-envelope difference** (``squared=True``):
  :math:`\\tfrac12 \\sum (E_{\\mathrm{syn}}^2 - E_{\\mathrm{obs}}^2)^2`, which is
  Wu et al. (2014), eq. 6 with :math:`q = 2`.  The same misfit is attributed
  to Chi, Dong & Liu (2014).  Not checked against the original paper.

* **Logarithmic envelope ratio** (``log=True``):

  .. math::

      \\chi = \\tfrac12 \\sum_r \\int_0^T
          \\Bigl[ \\ln \\frac{E_{\\mathrm{obs}}(t)}{E_{\\mathrm{syn}}(t)} \\Bigr]^2
          \\,\\mathrm dt
      \\qquad\\text{(Bozdağ et al. 2011, eq. 28)}.

* **Absolute envelope difference** (``p=1``):
  :math:`\\sum |E_{\\mathrm{syn}} - E_{\\mathrm{obs}}|`.  This L1 form is not
  taken from the cited papers.

Differences from the paper
--------------------------
* The argument ``p`` of this class is the order of the norm of the envelope
  difference.  It is not the envelope power of Wu et al. (2014), eq. 6:
  ``p=2`` is their power 1 and ``squared=True`` is their power 2.  Their
  power 3 is not available.
* The integrals are evaluated as plain sums over samples without the factor
  :math:`\\mathrm dt`, and the default ``reduction="mean"`` divides by the
  number of samples.  Use ``reduction="sum"`` for the sum of eq. 6 or eq. 28
  (up to :math:`\\mathrm dt`).
* The envelope is :math:`\\sqrt{d^2 + \\mathcal H[d]^2 + \\epsilon}` with an
  absolute ``eps`` (default ``1e-12``, an amplitude floor of ``1e-6``).  The
  papers have no such term.  For data whose amplitude is of the order of
  ``sqrt(eps)`` or smaller the floor changes the misfit and its gradient; for
  ``log=True`` it acts as a water level on the low-amplitude samples at any
  data amplitude.  With ``eps=0`` the logarithm of a zero envelope is
  infinite.
* The Hilbert transform is an FFT over the whole trace
  (:func:`sweepx.loss._utils.hilbert`), which is periodic in time.  No taper
  or window is applied.  Bozdağ et al. (2011) window and filter the traces
  before the measurement (text after eq. 20); Wu et al. (2014) use the
  envelope of the whole trace.
* ``mask`` removes samples from the reduction.  The envelope is computed from
  the unmasked traces.

References
----------
* Wu, R.-S., Luo, J. & Wu, B. (2014). *Seismic envelope inversion and
  modulation signal model.* **Geophysics** 79 (3), WA13-WA24.
  doi:10.1190/geo2013-0294.1
* Bozdağ, E., Trampert, J. & Tromp, J. (2011). *Misfit functions for full
  waveform inversion based on instantaneous phase and envelope
  measurements.* **Geophys. J. Int.** 185 (2), 845-870.
  doi:10.1111/j.1365-246X.2011.04970.x
* Chi, B., Dong, L. & Liu, Y. (2014). *Full waveform inversion method using
  envelope objective function without low frequency data.*
  **J. Appl. Geophys.** 109, 36-46. doi:10.1016/j.jappgeo.2014.07.010
"""

from __future__ import annotations

import torch

from ._utils import envelope
from .base import BaseFWILoss


class EnvelopeLoss(BaseFWILoss):
    """Envelope misfit (Wu et al. 2014, eq. 6; Bozdağ et al. 2011, eq. 28).

    Parameters
    ----------
    p : {2, 1}
        Norm of the envelope difference when ``log`` and ``squared`` are
        ``False``.  ``2`` gives :math:`\\tfrac12 (E_s - E_o)^2`, which is
        Wu et al. (2014), eq. 6 with envelope power 1.  ``1`` gives
        :math:`|E_s - E_o|`, which is not from the cited papers.
    log : bool
        Use :math:`\\tfrac12 (\\ln E_s - \\ln E_o)^2` (Bozdağ et al. 2011,
        eq. 28).
    squared : bool
        Use :math:`\\tfrac12 (E_s^2 - E_o^2)^2` (Wu et al. 2014, eq. 6 with
        envelope power 2).
    eps : float
        Absolute term added under the square root of the envelope.
    reduction, mask
        See :class:`BaseFWILoss`.  The mask removes samples from the
        reduction; the envelope is computed from the unmasked traces.
    """

    def __init__(
        self,
        p: int = 2,
        log: bool = False,
        squared: bool = False,
        eps: float = 1e-12,
        reduction: str = "mean",
        mask: "torch.Tensor | None" = None,
    ) -> None:
        super().__init__(reduction=reduction, mask=mask)
        if log and squared:
            raise ValueError("`log` and `squared` cannot both be True")
        if p not in (1, 2):
            raise ValueError(f"p must be 1 or 2, got {p}")
        self.p = int(p)
        self.log = bool(log)
        self.squared = bool(squared)
        self.eps = float(eps)

    def _pointwise(self, syn: torch.Tensor, obs: torch.Tensor) -> torch.Tensor:
        # Envelope along the time axis (-3 in canonical layout);
        # Wu 2014, eq. 14.
        Es = envelope(syn, dim=-3, eps=self.eps)
        Eo = envelope(obs, dim=-3, eps=self.eps)
        if self.log:
            # Bozdağ 2011, eq. 28
            r = torch.log(Es.clamp_min(self.eps)) - torch.log(Eo.clamp_min(self.eps))
            return 0.5 * r * r
        if self.squared:
            # Wu 2014, eq. 6 with envelope power 2
            r = Es * Es - Eo * Eo
            return 0.5 * r * r
        # Wu 2014, eq. 6 with envelope power 1
        r = Es - Eo
        if self.p == 2:
            return 0.5 * r * r
        # L1 envelope difference; not from the cited papers
        return r.abs()


def envelope_loss(
    syn: torch.Tensor,
    obs: torch.Tensor,
    p: int = 2,
    log: bool = False,
    squared: bool = False,
    eps: float = 1e-12,
    reduction: str = "mean",
) -> torch.Tensor:
    return EnvelopeLoss(
        p=p, log=log, squared=squared, eps=eps, reduction=reduction
    )(syn, obs)


__all__ = ["EnvelopeLoss", "envelope_loss"]
