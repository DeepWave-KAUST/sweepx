"""Cross-correlation travel-time misfit (Luo & Schuster 1991).

For each trace the cross-correlation of synthetic and observed data is

.. math::

    c(\\tau) = \\sum_t d_{\\mathrm{syn}}(t)\\,d_{\\mathrm{obs}}(t+\\tau),

which is the crosscorrelation function :math:`f(x_r,\\tau;x_s)` of Luo &
Schuster (1991, unnumbered equation before eq. 2) without the division by
the peak observed amplitude, and :math:`C[\\bar d, d](t)` of van Leeuwen &
Mulder (2010, eq. 6).  The observed trace is the one that is shifted, so an
observed arrival that is later than the synthetic one gives a positive lag.

Luo & Schuster define the traveltime residual as the lag of the maximum,

.. math::

    f(x_r,\\Delta\\tau;x_s) = \\max\\{f(x_r,\\tau;x_s)\\,|\\,\\tau\\in[-T,T]\\}
    \\quad\\text{(Luo \\& Schuster 1991, eq. 2)},

restated as :math:`\\Delta t = \\arg\\max_t C[\\bar d,d](t)` by van Leeuwen &
Mulder (2010, eq. 8), and the misfit as

.. math::

    S = \\tfrac{1}{2}\\sum_s\\sum_r \\Delta\\tau(x_r,x_s)^2
    \\quad\\text{(Luo \\& Schuster 1991, eq. 4)}.

Gao et al. (2023, eq. 8) write the same per-trace misfit,
:math:`\\chi = \\tfrac12\\Delta\\tau^2`.

This module keeps eq. 4 and replaces the maximum of eq. 2 by a centroid of
the positive part of the correlation,

.. math::

    \\tau^* =
        \\frac{\\sum_{\\tau} \\tau\\,[c(\\tau)]_+^{\\,p}\\,w(\\tau)}
             {\\max\\bigl(\\sum_{\\tau} [c(\\tau)]_+^{\\,p}\\,w(\\tau),\\ 10^{-12}\\bigr)},
    \\qquad [c]_+ = \\max(c, 0),

where :math:`p` is the exponent ``power`` and
:math:`w(\\tau) = \\exp(-\\tau^2/2\\sigma^2)` an optional Gaussian gate around
zero lag (``sigma``, in samples; :math:`w = 1` when ``sigma=None``).  The
per-trace value is :math:`\\tfrac12(\\tau^*\\,dt)^2`.  The centroid is a smooth
function of the data and is differentiated by autograd.

Differences from the papers
---------------------------
* :math:`\\tau^*` is a centroid, not the argmax of Luo & Schuster (1991,
  eq. 2).  The centroid formula appears neither in Luo & Schuster (1991) nor
  in van Leeuwen & Mulder (2010).  It equals the argmax when
  :math:`[c]_+^p w` is symmetric about its peak, as for one noise-free event
  shifted in time.  All lags contribute to it, so noise and several events
  with different shifts move :math:`\\tau^*` away from the argmax; a larger
  ``power`` or a gate ``sigma`` reduces this.
* Luo & Schuster search :math:`\\tau\\in[-T,T]` on windowed transmitted
  arrivals.  By default all lags :math:`-(n_t-1),\\dots,n_t-1` are used;
  ``sigma`` applies a Gaussian taper, not a hard limit.
* The correlation is not divided by the peak observed amplitude
  :math:`A_{\\mathrm{obs}}`.  The centroid is a ratio and does not depend on
  the scale of either trace.
* The gradient is that of the centroid.  It is not the gradient of Luo &
  Schuster, who differentiate the connective function (eq. 3) and
  back-propagate the pseudo-residual of eq. 8b.
* The weighted-norm criterion :math:`\\phi_W = \\|W\\cdot C\\|_2^2` proposed by
  van Leeuwen & Mulder (2010, eq. 12, weights of eqs. 14-15) is not
  implemented.  Their picking misfit :math:`\\phi_{\\max} = (\\Delta t)^2`
  (eq. 9) has no factor 1/2.
* Gao et al. (2023, eq. 10) shift the synthetic trace, which changes the
  sign of the lag and not the misfit.
* ``dt`` defaults to 1, which gives the misfit in samples squared.
  ``reduction="mean"`` (default) divides the sum of eq. 4 by the number of
  traces.
* A trace pair whose correlation has no positive value gives
  :math:`\\tau^* = 0`.
* The mask is applied as a mute to both data sets before the correlation;
  traces that are masked everywhere are left out.

Related work, not checked against the original papers: Wang et al. (2024)
use a softmax of :math:`c(\\tau)` as weights of a similar centroid, and
Marquering et al. (1999) treat cross-correlation traveltimes at finite
frequency.  Neither is implemented here.

For exact-recovery checks see ``tests/loss/test_traveltime.py``.

References
----------
* Luo, Y. & Schuster, G. T. (1991). *Wave-equation traveltime inversion.*
  **Geophysics** 56 (5), 645-653.  doi:10.1190/1.1443081
* van Leeuwen, T. & Mulder, W. A. (2010). *A correlation-based misfit
  criterion for wave-equation traveltime tomography.*
  **Geophys. J. Int.** 182 (3), 1383-1394.
  doi:10.1111/j.1365-246X.2010.04681.x
* Gao, Y., Tilmann, F. & Rietbrock, A. (2023). *A review of misfit functions
  for adjoint full waveform inversion in seismology.* **Geophys. J. Int.**
  235 (3), 2794-2827. doi:10.1093/gji/ggad372
* Marquering, H., Dahlen, F. A. & Nolet, G. (1999). *Three-dimensional
  sensitivity kernels for finite-frequency traveltimes.*
  Geophys. J. Int. 137 (3), 805-815.
  doi:10.1046/j.1365-246x.1999.00837.x
* Wang, S., Song, P., Tan, J., Xia, D., Zhao, B. & Mao, S. (2024).
  *Differentiable Traveltime Misfit for Wave-Equation Tomography.*
  85th EAGE Annual Conference & Exhibition, Oslo, Norway, Expanded
  Abstracts, 1-5.  doi:10.3997/2214-4609.202410170
"""

from __future__ import annotations

from typing import Optional

import torch

from .base import BaseFWILoss


def _cross_correlation(syn: torch.Tensor, obs: torch.Tensor) -> torch.Tensor:
    """Full cross-correlation :math:`c(\\tau)=\\sum_t syn(t) obs(t+\\tau)`.

    Same convention as Luo & Schuster (1991, crosscorrelation function before
    eq. 2) and van Leeuwen & Mulder (2010, eq. 6): the observed trace is
    shifted.  Zero padding avoids wrap-around.

    Inputs are 2D ``(N, nt)``; output is ``(N, 2 nt - 1)`` arranged as
    :math:`\\tau\\in[-(nt-1), \\,nt-1]`.

    Implemented via FFT for O(nt log nt).
    """
    N, nt = syn.shape
    n_pad = 2 * nt - 1
    n_fft = 1 << (n_pad - 1).bit_length()
    S = torch.fft.rfft(syn, n=n_fft)
    O = torch.fft.rfft(obs, n=n_fft)
    # Cross-correlation = ifft(conj(S) * O) when we want
    # c(tau) = sum_t syn(t) obs(t+tau).
    C = torch.fft.irfft(torch.conj(S) * O, n=n_fft)
    # rearrange so tau = -(nt-1) .. nt-1
    return torch.cat([C[:, -(nt - 1):], C[:, :nt]], dim=-1)


class CrossCorrelationTraveltimeLoss(BaseFWILoss):
    """Travel-time misfit :math:`\\tfrac12\\Delta\\tau^2` (Luo & Schuster 1991, eq. 4).

    The lag :math:`\\Delta\\tau` is the centroid of the positive part of the
    cross-correlation raised to ``power``, not the argmax of Luo & Schuster
    (1991, eq. 2).  See the module docstring for the differences.

    Parameters
    ----------
    dt
        Sampling interval.  The returned misfit is in time-units squared
        (``[s^2]`` if ``dt`` is in seconds).  Default 1 (samples squared).
    power
        Exponent applied to the positive part of the correlation before the
        centroid is taken.  Larger values weight the main peak more and
        bring the centroid closer to the argmax.
    sigma
        Optional Gaussian gate (standard deviation in samples) around
        :math:`\\tau=0` that tapers the weights of large lags.  ``None``
        disables gating.
    reduction, mask
        See :class:`BaseFWILoss`.  ``"mean"`` averages over traces.  The
        mask is applied as a mute to both data sets; traces that are masked
        everywhere are left out.
    """

    def __init__(
        self,
        dt: float = 1.0,
        power: float = 2.0,
        sigma: Optional[float] = None,
        reduction: str = "mean",
        mask: "torch.Tensor | None" = None,
    ) -> None:
        super().__init__(reduction=reduction, mask=mask)
        if dt <= 0:
            raise ValueError(f"dt must be > 0, got {dt}")
        if power <= 0:
            raise ValueError(f"power must be > 0, got {power}")
        self.dt = float(dt)
        self.power = float(power)
        self.sigma = float(sigma) if sigma is not None else None

    def forward(self, syn: torch.Tensor, obs: torch.Tensor) -> torch.Tensor:
        syn_f, obs_f, _index, _ntr = self._live_traces(syn, obs)
        if syn_f.shape[0] == 0:
            return self._reduce_traces(syn_f.sum(dim=-1), _index, _ntr)
        N, nt = syn_f.shape

        # Luo & Schuster 1991, crosscorrelation before eq. 2 (no 1/A_obs);
        # van Leeuwen & Mulder 2010, eq. 6.
        c = _cross_correlation(syn_f, obs_f)             # (N, 2nt-1)
        tau = torch.arange(
            -(nt - 1), nt, device=syn_f.device, dtype=syn_f.dtype
        )                                                # (2nt-1,)

        # Centroid of max(c, 0)**power in place of the argmax of
        # Luo & Schuster 1991, eq. 2.  Non-negative weights:
        weights = c.clamp(min=0.0) ** self.power
        if self.sigma is not None:
            gate = torch.exp(-(tau / self.sigma) ** 2 / 2.0)
            weights = weights * gate
        Z = weights.sum(dim=-1).clamp_min(1e-12)
        tau_star = (weights * tau).sum(dim=-1) / Z       # (N,)  in samples

        # Luo & Schuster 1991, eq. 4 (per trace)
        per_trace = 0.5 * (tau_star * self.dt) ** 2      # (N,)

        return self._reduce_traces(per_trace, _index, _ntr)


def cross_correlation_traveltime_loss(
    syn: torch.Tensor,
    obs: torch.Tensor,
    dt: float = 1.0,
    power: float = 2.0,
    sigma: Optional[float] = None,
    reduction: str = "mean",
) -> torch.Tensor:
    return CrossCorrelationTraveltimeLoss(
        dt=dt, power=power, sigma=sigma, reduction=reduction
    )(syn, obs)


__all__ = [
    "CrossCorrelationTraveltimeLoss",
    "cross_correlation_traveltime_loss",
]
