r"""Cross-correlation travel-time misfit (Luo & Schuster 1991).

For each trace the cross-correlation of synthetic and observed data is

.. math::

    c(\tau) = \sum_t d_{\mathrm{syn}}(t)\,d_{\mathrm{obs}}(t+\tau),

which is the crosscorrelation function :math:`f(x_r,\tau;x_s)` of Luo &
Schuster (1991, unnumbered equation before eq. 2) without the division by
the peak observed amplitude, and :math:`C[\bar d, d](t)` of van Leeuwen &
Mulder (2010, eq. 6).  The observed trace is the one that is shifted, so an
observed arrival that is later than the synthetic one gives a positive lag.

Peak pick (``pick="peak"``, default)
------------------------------------
The traveltime residual is the lag of the maximum,

.. math::

    f(x_r,\Delta\tau;x_s) = \max\{f(x_r,\tau;x_s)\,|\,\tau\in[-T,T]\}
    \quad\text{(Luo \& Schuster 1991, eq. 2)},

restated as :math:`\Delta t = \arg\max_t C[\bar d,d](t)` by van Leeuwen &
Mulder (2010, eq. 8), and the misfit is

.. math::

    S = \tfrac{1}{2}\sum_s\sum_r \Delta\tau(x_r,x_s)^2
    \quad\text{(Luo \& Schuster 1991, eq. 4)}.

Gao et al. (2023, eq. 8) write the same per-trace misfit,
:math:`\chi = \tfrac12\Delta\tau^2`.

The gradient is the one of the connective function,

.. math::

    \dot f_{\Delta\tau} = \int \dot d_{\mathrm{obs}}(t+\Delta\tau)\,
        d_{\mathrm{syn}}(t)\,dt = 0
    \quad\text{(Luo \& Schuster 1991, eq. 3)},

differentiated as an implicit function (eqs 7a-7b), which gives

.. math::

    \frac{\partial\Delta\tau}{\partial d_{\mathrm{syn}}(t)} =
        \frac{\dot d_{\mathrm{obs}}(t+\Delta\tau)}{E},
    \qquad
    E = -\int \ddot d_{\mathrm{obs}}(t+\Delta\tau)\,d_{\mathrm{syn}}(t)\,dt
    \quad\text{(Luo \& Schuster 1991, eq. 7b)},

    \frac{\partial S}{\partial d_{\mathrm{syn}}(t)} =
        \frac{\Delta\tau\,\dot d_{\mathrm{obs}}(t+\Delta\tau)}{E}.

The pseudo-traveltime residual of Luo & Schuster (1991, eq. 8b),
:math:`\delta\tau = -(2/E)\,\dot d_{\mathrm{obs}}(t+\Delta\tau)\,\Delta\tau`,
is :math:`-2` times this adjoint source: the factor 2 belongs to the
velocity derivative of the wavefield (eq. 7c) and the sign to the descent
direction :math:`\gamma = -\partial S/\partial c` (eq. 6).

Discretisation.  The maximum is searched on the sample grid, lag
:math:`k_0`, and refined by the parabola through
:math:`c(k_0-1), c(k_0), c(k_0+1)`:

.. math::

    \Delta\tau = (k_0 + \delta)\,dt,\qquad
    \delta = \frac{c(k_0-1) - c(k_0+1)}
                  {2\,[c(k_0-1) - 2c(k_0) + c(k_0+1)]}.

:math:`k_0` is held fixed in the derivative and autograd differentiates
:math:`\delta`.  This is eq. 7b with the discrete operators

.. math::

    \dot d_{\mathrm{obs}}(t+\Delta\tau) \to
      \frac{d_{t+k_0+1}-d_{t+k_0-1}}{2\,dt}
      + \delta\,\frac{d_{t+k_0+1}-2d_{t+k_0}+d_{t+k_0-1}}{dt},
    \qquad
    E \to -\sum_t d_{\mathrm{syn},t}\,
      \frac{d_{t+k_0+1}-2d_{t+k_0}+d_{t+k_0-1}}{dt^2},

(:math:`d = d_{\mathrm{obs}}`, zero outside the record), so the gradient
returned for a sample of the synthetic trace is
:math:`\Delta\tau\,\dot d_{\mathrm{obs}}(t+\Delta\tau)/E` with these
operators, and it is the exact derivative of the discrete misfit as long as
:math:`k_0` does not change.

Soft pick (``pick="soft"``)
---------------------------
The maximum of eq. 2 is replaced by a centroid of the positive part of the
correlation,

.. math::

    \tau^* =
        \frac{\sum_{\tau} \tau\,[c(\tau)]_+^{\,p}\,w(\tau)}
             {\max\bigl(\sum_{\tau} [c(\tau)]_+^{\,p}\,w(\tau),\ 10^{-12}\bigr)},
    \qquad [c]_+ = \max(c, 0),

where :math:`p` is the exponent ``power`` (default 2) and
:math:`w(\tau) = \exp(-\tau^2/2\sigma^2)` an optional Gaussian gate around
zero lag (``sigma``, in samples; :math:`w = 1` when ``sigma=None``).  The
per-trace value is :math:`\tfrac12(\tau^*\,dt)^2` and the gradient is that
of the centroid.  This formula is in neither Luo & Schuster (1991) nor van
Leeuwen & Mulder (2010).  It equals the peak pick when :math:`[c]_+^p w` is
symmetric about its peak, as for one noise-free event shifted in time.  All
lags contribute to it, so noise pulls :math:`\tau^*` towards zero lag and
several events with different shifts are averaged.

Differences from the papers
---------------------------
* Peak pick: the argmax is taken on the sample grid and refined with a
  three-point parabola; Luo & Schuster (1991) do not say how the maximum is
  located.  The time derivatives in eq. 7b are the finite differences
  written above.
* Peak pick: the misfit is piecewise smooth.  When the maximum switches from
  one lobe of the correlation to another, :math:`\Delta\tau` jumps (by about
  one period for cycle skipping, by the separation of two events when a
  cross term takes over) and the gradient is not defined at the switch.
  When :math:`k_0` moves to the neighbouring sample the parabola changes
  and :math:`\Delta\tau` has a small jump, which vanishes as
  :math:`(f\,dt)^2` for band-limited data.
* Peak pick: when the maximum is at an end of the lag window, eq. 3 does
  not hold (Luo & Schuster 1991, text before eq. 3).  The end lag is
  returned without refinement and the gradient of that trace is zero.  The
  same holds for a flat maximum (zero curvature).
* Luo & Schuster search :math:`\tau\in[-T,T]` on windowed transmitted
  arrivals.  ``max_lag`` is :math:`T` in samples and restricts both picks
  to the lags :math:`-T,\dots,T`; by default all lags
  :math:`-(n_t-1),\dots,n_t-1` are used.  ``sigma`` (soft pick only)
  applies a Gaussian taper, not a hard limit.  The windowing of the
  transmitted arrival is left to ``mask``.
* The correlation is not divided by the peak observed amplitude
  :math:`A_{\mathrm{obs}}`.  Neither pick depends on the scale of either
  trace, and :math:`A_{\mathrm{obs}}` cancels in eq. 7b.
* ``dt`` defaults to 1, which gives the misfit in samples squared.  With
  ``dt`` in seconds the misfit is in seconds squared.  The gradient is with
  respect to the samples of the synthetic trace: the integrals of eq. 7b
  are sums over samples in the numerator and in :math:`E`, and their
  ``dt`` cancel.
* ``reduction="mean"`` (default) divides the sum of eq. 4 by the number of
  traces.
* A trace pair whose correlation has no positive value (for example an
  all-zero synthetic trace) gives a zero residual and a zero gradient.
* The mask is applied as a mute to both data sets before the correlation;
  traces that are masked everywhere are left out.
* van Leeuwen & Mulder (2010): eq. 6 (correlation) and eq. 8 (picked
  shift) are implemented by the peak pick.  Their picking misfit
  :math:`\phi_{\max} = (\Delta t)^2` (eq. 9) is twice the per-trace value
  returned here.  The criterion that the paper proposes, the weighted norm
  :math:`\phi_W = \|W\cdot C\|_2^2` (eq. 12) with the weights of eqs 14-15,
  is a different misfit and is not implemented by this class.
* Gao et al. (2023, eq. 10) shift the synthetic trace, which changes the
  sign of the lag and not the misfit.

Related work, not checked against the original papers: Wang et al. (2024)
use a softmax of :math:`c(\tau)` as weights of a similar centroid, and
Marquering et al. (1999) treat cross-correlation traveltimes at finite
frequency.  Neither is implemented here.

Tests: ``tests/loss/test_traveltime.py`` and
``tests/loss/test_paper_eqs_corr.py``.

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
  sensitivity kernels for finite-frequency traveltimes: the banana-doughnut
  paradox.*  Geophys. J. Int. 137 (3), 805-815.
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
    r"""Full cross-correlation :math:`c(\tau)=\sum_t syn(t) obs(t+\tau)`.

    Same convention as Luo & Schuster (1991, crosscorrelation function before
    eq. 2) and van Leeuwen & Mulder (2010, eq. 6): the observed trace is
    shifted.  Zero padding avoids wrap-around.

    Inputs are 2D ``(N, nt)``; output is ``(N, 2 nt - 1)`` arranged as
    :math:`\tau\in[-(nt-1), \,nt-1]`.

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
    r"""Travel-time misfit :math:`\tfrac12\Delta\tau^2` (Luo & Schuster 1991, eq. 4).

    By default :math:`\Delta\tau` is the lag of the maximum of the
    cross-correlation (Luo & Schuster 1991, eq. 2), refined by a three-point
    parabola, and the gradient is the one of the connective function
    (eqs 3 and 7b).  ``pick="soft"`` uses a centroid of the positive part of
    the correlation, which is not in the paper.  See the module docstring
    for the formulas and the differences from the papers.

    Parameters
    ----------
    dt
        Sampling interval.  The returned misfit is in time-units squared
        (``[s^2]`` if ``dt`` is in seconds).  Default 1 (samples squared).
    power
        Soft pick only: exponent applied to the positive part of the
        correlation before the centroid is taken (default 2).  Larger values
        weight the main peak more.  Raises ``ValueError`` with
        ``pick="peak"``.
    sigma
        Soft pick only: optional Gaussian gate (standard deviation in
        samples) around :math:`\tau=0` that tapers the weights of large
        lags.  ``None`` disables gating.  Raises ``ValueError`` with
        ``pick="peak"``.
    reduction, mask
        See :class:`BaseFWILoss`.  ``"mean"`` averages over traces.  The
        mask is applied as a mute to both data sets; traces that are masked
        everywhere are left out.
    pick
        ``"peak"`` (default): argmax of the correlation with parabolic
        refinement (Luo & Schuster 1991, eq. 2).  ``"soft"``: centroid of
        ``max(c, 0)**power``.
    max_lag
        Largest lag searched, in samples: :math:`T` of Luo & Schuster
        (1991, eq. 2).  ``None`` (default) uses all lags.
    """

    def __init__(
        self,
        dt: float = 1.0,
        power: Optional[float] = None,
        sigma: Optional[float] = None,
        reduction: str = "mean",
        mask: "torch.Tensor | None" = None,
        pick: str = "peak",
        max_lag: Optional[int] = None,
    ) -> None:
        super().__init__(reduction=reduction, mask=mask)
        if dt <= 0:
            raise ValueError(f"dt must be > 0, got {dt}")
        if pick not in ("peak", "soft"):
            raise ValueError(f"pick must be 'peak' or 'soft', got {pick!r}")
        if pick == "peak" and (power is not None or sigma is not None):
            raise ValueError(
                "power and sigma belong to pick='soft'; pick='peak' does not "
                "use them"
            )
        if power is not None and power <= 0:
            raise ValueError(f"power must be > 0, got {power}")
        if sigma is not None and sigma <= 0:
            raise ValueError(f"sigma must be > 0, got {sigma}")
        if max_lag is not None and (int(max_lag) != max_lag or max_lag < 1):
            raise ValueError(f"max_lag must be an integer >= 1, got {max_lag}")
        self.dt = float(dt)
        self.pick = pick
        self.power = float(power) if power is not None else 2.0
        self.sigma = float(sigma) if sigma is not None else None
        self.max_lag = int(max_lag) if max_lag is not None else None

    def forward(self, syn: torch.Tensor, obs: torch.Tensor) -> torch.Tensor:
        syn_f, obs_f, _index, _ntr = self._live_traces(syn, obs)
        if syn_f.shape[0] == 0:
            return self._reduce_traces(syn_f.sum(dim=-1), _index, _ntr)
        N, nt = syn_f.shape

        # Luo & Schuster 1991, crosscorrelation before eq. 2 (no 1/A_obs);
        # van Leeuwen & Mulder 2010, eq. 6.
        c = _cross_correlation(syn_f, obs_f)             # (N, 2nt-1)
        # Lag window tau in [-T, T] of Luo & Schuster 1991, eq. 2.
        T = nt - 1 if self.max_lag is None else min(self.max_lag, nt - 1)
        c = c[:, nt - 1 - T: nt + T]                     # (N, 2T+1)

        if self.pick == "peak":
            tau = self._peak_lag(c, T)                   # (N,)  in samples
        else:
            tau = self._soft_lag(c, T)

        # Luo & Schuster 1991, eq. 4 (per trace)
        per_trace = 0.5 * (tau * self.dt) ** 2           # (N,)

        return self._reduce_traces(per_trace, _index, _ntr)

    @staticmethod
    def _peak_lag(c: torch.Tensor, T: int) -> torch.Tensor:
        """Lag of the maximum of ``c`` (lags ``-T..T``), in samples.

        The integer lag is constant in the derivative; the parabolic
        correction carries the gradient of Luo & Schuster (1991, eq. 7b).
        """
        n_lag = c.shape[-1]
        c_max, k0 = c.detach().max(dim=-1)               # eq. 2 on the grid
        positive = c_max > 0
        interior = (k0 > 0) & (k0 < n_lag - 1)
        km = (k0 - 1).clamp(min=0).unsqueeze(-1)
        kp = (k0 + 1).clamp(max=n_lag - 1).unsqueeze(-1)
        c_m = c.gather(-1, km).squeeze(-1)
        c_0 = c.gather(-1, k0.unsqueeze(-1)).squeeze(-1)
        c_p = c.gather(-1, kp).squeeze(-1)
        # Second difference of c at the pick: -E dt^2 of eq. 7b.
        curvature = c_m - 2.0 * c_0 + c_p
        refine = positive & interior & (curvature.detach() < 0)
        safe = torch.where(refine, curvature, -torch.ones_like(curvature))
        # Vertex of the parabola: zero of the discrete eq. 3.
        delta = torch.where(
            refine, 0.5 * (c_m - c_p) / safe, torch.zeros_like(c_0)
        )
        lag = (k0 - T).to(c.dtype) + delta
        return torch.where(positive, lag, torch.zeros_like(lag))

    def _soft_lag(self, c: torch.Tensor, T: int) -> torch.Tensor:
        """Centroid of ``max(c, 0)**power`` over the lags ``-T..T``, in samples."""
        tau = torch.arange(-T, T + 1, device=c.device, dtype=c.dtype)
        weights = c.clamp(min=0.0) ** self.power
        if self.sigma is not None:
            gate = torch.exp(-(tau / self.sigma) ** 2 / 2.0)
            weights = weights * gate
        Z = weights.sum(dim=-1).clamp_min(1e-12)
        return (weights * tau).sum(dim=-1) / Z


def cross_correlation_traveltime_loss(
    syn: torch.Tensor,
    obs: torch.Tensor,
    dt: float = 1.0,
    power: Optional[float] = None,
    sigma: Optional[float] = None,
    reduction: str = "mean",
    pick: str = "peak",
    max_lag: Optional[int] = None,
) -> torch.Tensor:
    """Functional form of :class:`CrossCorrelationTraveltimeLoss`."""
    return CrossCorrelationTraveltimeLoss(
        dt=dt, power=power, sigma=sigma, reduction=reduction, pick=pick,
        max_lag=max_lag,
    )(syn, obs)


__all__ = [
    "CrossCorrelationTraveltimeLoss",
    "cross_correlation_traveltime_loss",
]
