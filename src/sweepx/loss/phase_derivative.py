"""Misfit of the phase derivative of exponentially damped traces.

Choi & Alkhalifah (2013) damp each trace by :math:`e^{-\\alpha t}`,

.. math::

    \\bar u(t) = u(t)\\,e^{-\\alpha t}
    \\quad\\text{(Choi \\& Alkhalifah 2013, eq. 1)},

transform it at the angular frequency :math:`\\omega`,

.. math::

    \\hat u(\\omega) = \\int_0^\\infty \\bar u(t)\\,e^{i\\omega t}\\,dt
    \\quad\\text{(eq. 2)},

and take the derivative of the phase with respect to :math:`\\omega`,

.. math::

    \\mathrm{DPAF}(\\omega) = \\mathrm{Im}\\left[
        \\frac{\\partial\\hat u(\\omega)/\\partial\\omega}{\\hat u(\\omega)}\\right]
    \\quad\\text{(eq. 9)},
    \\qquad
    \\frac{\\partial\\hat u}{\\partial\\omega} = \\mathcal F\\bigl[i t\\,\\bar u(t)\\bigr]
    \\quad\\text{(eq. 12)}.

For a strong damping only the first arrival :math:`\\xi e^{-\\alpha\\tau}
\\delta(t-\\tau)` is left and DPAF is its traveltime :math:`\\tau` (eqs. 3,
4 and 10); unlike the phase, it does not wrap.  The misfit for one shot and
one frequency is

.. math::

    E = \\frac12\\sum_{j=1}^{n_r}\\Bigl[\\mathrm{DPAF}(\\hat u_j)
        - \\mathrm{DPAF}(\\hat d_j)\\Bigr]^2
    \\quad\\text{(eq. 13)}.

With :math:`T(\\omega) = \\int t\\,\\bar u(t)\\,e^{i\\omega t}dt`,
:math:`\\partial\\hat u/\\partial\\omega = iT` and
:math:`\\mathrm{DPAF} = \\mathrm{Re}(T/\\hat u)`, a weighted mean time of the
damped trace.  For a real trace the transform with :math:`e^{-i\\omega t}`
gives the complex conjugates of :math:`T` and :math:`\\hat u`, so
:math:`\\mathrm{Re}(T/\\hat u)` is the same; :math:`\\mathrm{Im}[(\\partial
\\hat u/\\partial\\omega)/\\hat u]` changes sign with that convention, and the
:math:`e^{+i\\omega t}` of eq. 2 makes DPAF a positive time.

Differences from the paper
--------------------------
* The paper computes the modelled :math:`\\hat u` with a frequency-domain
  solver at the complex frequency :math:`\\omega + i\\alpha` and
  :math:`\\partial\\hat u/\\partial\\omega` with a second solve (eq. 11).
  Here both data sets are time-domain traces and both are transformed with
  eq. 12, as the paper does for the observed data.  The integrals are sums
  over the samples :math:`t_n = n\\,\\mathrm{dt}`,
  :math:`n = 0, \\dots, n_t - 1`, and stop at the end of the record; the
  factor :math:`\\mathrm{dt}` cancels in the ratio.
* Eq. 13 is for one frequency and one damping factor.  Here it is summed over
  every pair of ``freqs`` and ``damping``; for a band of frequencies the
  paper sums the gradients of the single frequencies, which is the gradient
  of this sum.
* The paper may replace the observed DPAF by picked first-arrival times when
  the damping is strong and the data are noisy; that is not offered here.
* The transforms are computed in double precision whatever the input dtype:
  :math:`e^{-\\alpha t}` for :math:`\\alpha` = 40 s\\ :sup:`-1` and
  :math:`t` = 3 s is :math:`10^{-52}`, below the range of single precision.
  The paper notes the same need for a higher precision.  A pair whose
  :math:`|\\hat u|` or :math:`|\\hat d|` does not exceed ``tolerance``
  (default: the smallest normal double, which covers dead traces) contributes
  zero value and zero gradient.  The mask is applied in double precision
  too, and the value is returned in the input dtype.
* The gradient is that of the returned value, from automatic
  differentiation, not the back-propagated residuals of eqs. 18-19.  Its
  value at a sample :math:`t` before the first arrival :math:`\\tau` grows
  like :math:`e^{\\alpha(\\tau - t)}`; for single-precision data it
  overflows when :math:`\\alpha(\\tau - t)` exceeds about 80.  A ``mask``
  that mutes the samples before the first arrival makes it zero there.
* ``reduction="mean"`` divides the sum by (number of live traces) x (number
  of frequency and damping pairs); the paper sums.  ``reduction="none"``
  returns ``(ns, len(damping) * len(freqs), nr, nc)``, the damping factor
  varying slowest.
* ``mask`` is applied as a mute to both data sets before the transform; a
  trace masked at every sample is left out.  The paper mutes the observed
  data before the first arrival when they are noisy.

References
----------
* Choi, Y. & Alkhalifah, T. (2013). *Frequency-domain waveform inversion
  using the phase derivative.*  **Geophys. J. Int.** 195 (3), 1904-1916.
  doi:10.1093/gji/ggt351
"""

from __future__ import annotations

import math
import sys
from typing import Optional, Sequence, Union

import torch

from .base import BaseFWILoss, to_canonical
from .frequency import _reduce_spectral


def _as_tuple(x: Union[float, Sequence[float]], name: str) -> tuple:
    vals = (float(x),) if isinstance(x, (int, float)) else tuple(float(v) for v in x)
    if not vals:
        raise ValueError(f"{name} must hold at least one value")
    if not all(math.isfinite(v) for v in vals):
        raise ValueError(f"{name} must be finite, got {vals}")
    return vals


class PhaseDerivativeLoss(BaseFWILoss):
    """Misfit of the phase derivative of damped traces (Choi & Alkhalifah
    2013, eqs. 9, 12 and 13).

    See the module docstring for the formulas and the differences from the
    paper.

    Parameters
    ----------
    freqs : float or sequence of float
        Frequencies :math:`f`, in cycles per unit of ``dt``
        (:math:`\\omega = 2\\pi f`).  Required.
    damping : float or sequence of float
        Damping factors :math:`\\alpha \\ge 0`, in 1/(unit of ``dt``).
        Required.  The paper uses 10 and 30 s\\ :sup:`-1` in its inversions;
        40 s\\ :sup:`-1` leaves almost only the first arrivals of its
        Marmousi data.
    dt : float
        Sampling interval.  Required; DPAF is in its units.
    tolerance : float, optional
        Pairs with :math:`|\\hat u|` or :math:`|\\hat d|` not above this value
        are left out.  Default: the smallest normal double.
    reduction, mask
        See :class:`BaseFWILoss`.
    """

    def __init__(
        self,
        freqs: Union[float, Sequence[float]],
        damping: Union[float, Sequence[float]],
        *,
        dt: float,
        tolerance: Optional[float] = None,
        reduction: str = "mean",
        mask: "torch.Tensor | None" = None,
    ) -> None:
        super().__init__(reduction=reduction, mask=mask)
        self.freqs = _as_tuple(freqs, "freqs")
        self.damping = _as_tuple(damping, "damping")
        if min(self.damping) < 0:
            raise ValueError(f"damping factors must be >= 0, got {self.damping}")
        if not dt > 0:
            raise ValueError(f"dt must be > 0, got {dt}")
        if tolerance is not None and not tolerance >= 0:
            raise ValueError(f"tolerance must be >= 0, got {tolerance}")
        self.dt = float(dt)
        self.tolerance = sys.float_info.min if tolerance is None else float(tolerance)

    def _kernel(self, nt: int, device) -> tuple:
        """``(e^{(-alpha + i omega) t}, t)`` for every pair, in double precision."""
        t = torch.arange(nt, device=device, dtype=torch.float64) * self.dt
        alpha = torch.tensor(self.damping, device=device, dtype=torch.float64)
        omega = 2 * math.pi * torch.tensor(self.freqs, device=device, dtype=torch.float64)
        s = -alpha[:, None] + 1j * omega[None, :]                  # (n_alpha, n_freq)
        k = torch.exp(s.reshape(-1, 1) * t)                          # (n_pairs, nt)
        return k, t

    def _transforms(self, x: torch.Tensor):
        """``(u_hat, T)`` of canonical data, each ``(ns, n_pairs, nr, nc)``."""
        k, t = self._kernel(x.shape[-3], x.device)
        xc = x.to(torch.complex128)
        u_hat = torch.einsum("kt,itrc->ikrc", k, xc)                 # eq. 2
        T = torch.einsum("kt,itrc->ikrc", k * t, xc)                 # eq. 12 / i
        return u_hat, T

    def phase_derivative(self, x: torch.Tensor) -> torch.Tensor:
        """DPAF (eq. 9) of data in any accepted layout, in double precision.

        Returns ``(ns, len(damping) * len(freqs), nr, nc)``, the damping
        factor varying slowest; ``nan`` where :math:`|\\hat u|` does not
        exceed ``tolerance``.
        """
        x_c, _ = to_canonical(x)
        u_hat, T = self._transforms(x_c.to(torch.float64))
        ok = u_hat.abs() > self.tolerance
        one = torch.ones_like(u_hat)
        tau = (T / torch.where(ok, u_hat, one)).real
        return torch.where(ok, tau, torch.full_like(tau, float("nan")))

    def forward(self, syn: torch.Tensor, obs: torch.Tensor) -> torch.Tensor:
        # Muted in double precision: before the first arrival the derivative
        # grows like exp(alpha (tau - t)) and may exceed the single-precision
        # range, and a mask must turn it into an exact zero, not inf * 0.
        syn_c, obs_c, keep = self._mute(syn.to(torch.float64), obs.to(torch.float64))
        u_hat, u_T = self._transforms(syn_c)
        d_hat, d_T = self._transforms(obs_c)
        with torch.no_grad():
            valid = (u_hat.abs() > self.tolerance) & (d_hat.abs() > self.tolerance)
        one = torch.ones_like(u_hat)
        tau_u = (u_T / torch.where(valid, u_hat, one)).real          # eq. 9 = Re(T / u_hat)
        tau_d = (d_T / torch.where(valid, d_hat, one)).real
        r = torch.where(valid, tau_u - tau_d, torch.zeros_like(tau_u))
        pw = 0.5 * r * r                                             # eq. 13
        return _reduce_spectral(pw, keep, self.reduction).to(syn.dtype)


def phase_derivative_loss(syn, obs, **kw) -> torch.Tensor:
    """Functional form of :class:`PhaseDerivativeLoss`."""
    return PhaseDerivativeLoss(**kw)(syn, obs)


__all__ = ["PhaseDerivativeLoss", "phase_derivative_loss"]
