"""Exponentiated-phase misfit of Yuan, Bozdağ, Ciardelli, Gao & Simons (2020).

For a real trace :math:`s(t)` with analytic signal
:math:`s_a(t) = s(t) + i\\,\\mathcal H\\{s(t)\\} = E_s(t)\\,e^{i\\phi_s(t)}`
(Yuan et al. 2020, eq. 7) and envelope
:math:`E_s(t) = \\sqrt{s^2(t) + \\mathcal H^2\\{s(t)\\}}` (eq. 8), the
exponentiated phase is the analytic signal divided by its envelope,

.. math::

    \\tilde s(t) = \\frac{s(t)}{E_s(t)} + i\\,\\frac{\\mathcal H\\{s(t)\\}}{E_s(t)}
        = e^{i\\phi_s(t)}
    \\qquad\\text{(Yuan et al. 2020, eq. 13)},

and the misfit is

.. math::

    \\chi_{\\mathrm{EP}} = \\tfrac12 \\sum_{s,r} \\int_0^T
        \\bigl\\| \\tilde d(t) - \\tilde s(t) \\bigr\\|^2 \\,\\mathrm dt
      = \\tfrac12 \\sum_{s,r} \\int_0^T
        \\bigl[ \\Delta R(t)^2 + \\Delta I(t)^2 \\bigr] \\,\\mathrm dt
    \\qquad\\text{(Yuan et al. 2020, eq. 14)},

.. math::

    \\Delta R(t) = \\frac{d(t)}{E_d(t)} - \\frac{s(t)}{E_s(t)}, \\qquad
    \\Delta I(t) = \\frac{\\mathcal H\\{d(t)\\}}{E_d(t)}
                 - \\frac{\\mathcal H\\{s(t)\\}}{E_s(t)}
    \\qquad\\text{(eq. 15)}.

The same definition is given by Gao, Tilmann & Rietbrock (2023),
eqs. 27-30.  Per sample the integrand equals
:math:`1 - \\cos(\\phi_s - \\phi_d)`.  It is close to
:math:`\\tfrac12 \\Delta\\phi^2` for small phase differences and is bounded by
2; Yuan et al. (2020, Section 4.2) note that the misfit is not convex for
large phase differences.

Differences from the paper
--------------------------
* The integral is a plain sum over samples without :math:`\\mathrm dt`; the
  default ``reduction="mean"`` divides by the number of samples.
* The envelope is :math:`\\sqrt{s^2 + \\mathcal H^2\\{s\\} + \\epsilon}` with an
  absolute ``eps`` (default ``1e-8``, an amplitude floor of ``1e-4``).
  Yuan et al. (2020) define the misfit without such a term and recommend a
  water level in the denominator of the adjoint source, set to a fraction of
  the peak amplitude (0.1-5 per cent, text after eq. 11).  With the absolute
  ``eps`` the misfit and its gradient decrease when the data amplitude is of
  the order of ``sqrt(eps)`` or smaller.  ``eps=0`` gives eq. 14 exactly and
  is not differentiable where an envelope is zero.
* The Hilbert transform is an FFT over the whole trace and is periodic in
  time.  No measurement window is applied.
* ``mask`` removes samples from the reduction; the exponentiated phase is
  computed from the unmasked traces.

References
----------
* Yuan, Y. O., Bozdağ, E., Ciardelli, C., Gao, F. & Simons, F. J. (2020).
  *The exponentiated phase measurement, and objective-function
  hybridization for adjoint waveform tomography.* **Geophys. J. Int.**
  221 (2), 1145-1164. doi:10.1093/gji/ggaa063
* Gao, Y., Tilmann, F. & Rietbrock, A. (2023). *A review of misfit functions
  for adjoint full waveform inversion in seismology.* **Geophys. J. Int.**
  235 (3), 2794-2827. doi:10.1093/gji/ggad372
"""

from __future__ import annotations

import torch

from ._utils import hilbert
from .base import BaseFWILoss


class ExponentiatedPhaseLoss(BaseFWILoss):
    """Exponentiated-phase misfit (Yuan et al. 2020, eqs. 13-15).

    Parameters
    ----------
    eps : float
        Absolute term added under the square root of the envelope,
        :math:`\\sqrt{s^2 + H[s]^2 + \\epsilon}`.  It keeps the gradient
        finite where the envelope is zero.  ``0`` gives eq. 14 exactly.
    reduction, mask
        See :class:`BaseFWILoss`.  The mask removes samples from the
        reduction.
    """

    def __init__(
        self,
        eps: float = 1e-8,
        reduction: str = "mean",
        mask: "torch.Tensor | None" = None,
    ) -> None:
        super().__init__(reduction=reduction, mask=mask)
        if eps < 0:
            raise ValueError(f"eps must be >= 0, got {eps}")
        self.eps = float(eps)

    def _pointwise(self, syn: torch.Tensor, obs: torch.Tensor) -> torch.Tensor:
        as_ = hilbert(syn, dim=-3)
        ao_ = hilbert(obs, dim=-3)
        # Envelope, Yuan 2020, eq. 8, plus eps
        Es = torch.sqrt(as_.real * as_.real + as_.imag * as_.imag + self.eps)
        Eo = torch.sqrt(ao_.real * ao_.real + ao_.imag * ao_.imag + self.eps)
        # eq. 15 (eq. 13 for each trace); the sign of the difference does not
        # enter eq. 14
        dR = as_.real / Es - ao_.real / Eo
        dI = as_.imag / Es - ao_.imag / Eo
        # eq. 14 (integrand)
        return 0.5 * (dR * dR + dI * dI)


def exponentiated_phase_loss(
    syn: torch.Tensor,
    obs: torch.Tensor,
    eps: float = 1e-8,
    reduction: str = "mean",
) -> torch.Tensor:
    return ExponentiatedPhaseLoss(eps=eps, reduction=reduction)(syn, obs)


__all__ = ["ExponentiatedPhaseLoss", "exponentiated_phase_loss"]
