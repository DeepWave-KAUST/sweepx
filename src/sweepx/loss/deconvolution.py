"""Deconvolution-based misfit of Luo & Sava (2011).

For each trace the synthetic :math:`u_s` is deconvolved by the observed data
:math:`u_o`,

.. math::

    d(\\tau) = \\sum_\\omega
        \\frac{\\overline{u_o(\\omega)}\\,u_s(\\omega)\\,e^{2i\\omega\\tau}}
             {\\overline{u_o(\\omega)}\\,u_o(\\omega) + \\epsilon^2}
        \\quad\\text{(Luo \\& Sava 2011, eq. 19)},

with :math:`\\epsilon` a constant.  The result is a band-limited impulse at
zero lag when the two traces agree.  The objective penalises it away from
zero lag,

.. math::

    H_{\\mathrm{DEC}} = \\frac12 \\sum_{e,x,\\tau}
        \\bigl\\| K(e,x)\\,P(\\tau)\\,d(e,x,\\tau) \\bigr\\|^2
        \\quad\\text{(Luo \\& Sava 2011, eq. 18)},
    \\qquad
    P(\\tau) = \\begin{cases} \\tau, & |\\tau| \\le \\tau_0 \\\\
                              0, & \\text{otherwise} \\end{cases}
        \\quad\\text{(eq. 15)},

where :math:`e` is the shot, :math:`x` the receiver and :math:`K` restricts
the wavefield to the receiver positions.  Warner & Guasch (2016, eq. D-2)
write the same functional as :math:`f = \\tfrac12\\|T v\\|^2`,
:math:`v = (D^T D)^{-1} D^T p`.

With the defaults (``direction="obs"``, ``normalize=False``) this module
evaluates, per trace,

.. math::

    J = \\frac12 \\sum_{|\\tau| \\le \\tau_0} \\tau^2\\, d(\\tau)^2, \\qquad
    d = \\mathcal F^{-1}\\!\\left[
        \\frac{\\overline{U_o}\\,U_s}{|U_o|^2 + \\epsilon^2} \\right].

Differences from the paper
--------------------------
* Lag axis.  :math:`\\tau` is the cross-correlation lag in seconds.  The
  paper's :math:`e^{2i\\omega\\tau}` convention makes its :math:`\\tau` half of
  that lag, so with all lags kept the value is four times that of eq. 18 for
  the same :math:`d`.  ``max_lag`` is given on the lag axis used here.
* The division is circular, on traces zero-padded to ``2 * nt`` samples.
  Lags run over ``-nt, ..., nt - 1`` samples.  The inverse transform carries
  the ``1 / (2 * nt)`` factor of ``irfft``; eq. 19 is a plain sum over
  frequencies.
* Stabiliser.  With ``stabilizer="relative"`` (default) :math:`\\epsilon^2` is
  ``epsilon`` times the peak of :math:`|U_o|^2` of each trace, default
  ``epsilon = 1e-4``.  It is constant with respect to the model, as in the
  paper, but differs from trace to trace.  With ``stabilizer="absolute"``
  :math:`\\epsilon^2` is ``epsilon`` itself, the same for all traces.
* Window.  ``max_lag=None`` (default) keeps all lags; the paper uses a finite
  :math:`\\tau_0` chosen from the expected traveltime error.
* :math:`K` is not needed because the data are already at the receivers.
  ``mask`` is applied as a mute to both traces before the deconvolution;
  traces that are masked everywhere are left out.
* ``reduction="mean"`` (default) averages the per-trace values; eq. 18 sums
  over shots and receivers (``reduction="sum"``).
* Options that are not in Luo & Sava (2011):

  - ``direction="syn"`` divides by the synthetic spectrum,
    :math:`\\overline{U_s} U_o / (|U_s|^2 + \\epsilon^2)`, the filter that turns
    the synthetic into the observed trace.  The relative stabiliser then
    depends on the synthetic and is differentiated.
  - ``normalize=True`` divides the penalty by :math:`\\sum_\\tau d(\\tau)^2`
    (clamped at ``1e-30``; the sum runs over all lags).  With
    ``direction="obs"`` this is the reverse AWI functional of Warner & Guasch
    (2016, eq. 6); with ``direction="syn"`` it is their forward functional
    (eq. 4) and, for ``max_lag=None`` and the relative stabiliser, equals
    ``AWILoss(direction="syn", solver="spectral")``.  In both cases the filter comes from the
    spectral division above, not from the time-domain eqs. 5 and 3.

References
----------
* Luo, S. & Sava, P. (2011). *A deconvolution-based objective function for
  wave-equation inversion.* SEG Tech. Progr. Expanded Abstracts,
  pp. 2788-2792. doi:10.1190/1.3627773
* van Leeuwen, T. & Mulder, W. A. (2010). *A correlation-based misfit
  criterion for wave-equation traveltime tomography.* **Geophys. J. Int.**
  182 (3), 1383-1394. doi:10.1111/j.1365-246X.2010.04681.x
* Warner, M. & Guasch, L. (2016). *Adaptive waveform inversion: Theory.*
  **Geophysics** 81 (6), R429-R445. doi:10.1190/geo2015-0387.1
"""

from __future__ import annotations

import torch

from .base import BaseFWILoss


class DeconvolutionLoss(BaseFWILoss):
    """Deconvolution-based misfit (Luo & Sava 2011, eqs. 18-19).

    Parameters
    ----------
    dt
        Sampling interval in seconds.
    epsilon
        Stabiliser of the spectral division; see ``stabilizer``.
        Default 1e-4.
    direction
        ``"obs"`` (default): divide by the observed spectrum, Luo & Sava
        (2011) eq. 19.  ``"syn"``: divide by the synthetic spectrum.
    stabilizer
        ``"relative"`` (default): :math:`\\epsilon^2` of eq. 19 is
        ``epsilon`` times the peak power spectrum of the trace in the
        denominator.  ``"absolute"``: :math:`\\epsilon^2` is ``epsilon``.
    max_lag
        Largest penalised cross-correlation lag in seconds; lags beyond it
        are not penalised.  It equals :math:`2\\tau_0` in the convention of
        eqs. 15 and 19 (see the lag axis below).  ``None`` (default) keeps all
        lags.
    normalize
        If True, divide the penalty by :math:`\\sum_\\tau d(\\tau)^2`, which
        makes the loss independent of amplitude.  Not part of Luo & Sava
        (2011); see the module docstring.
    reduction, mask
        See :class:`BaseFWILoss`.  The mask is applied as a mute to both
        data sets; traces that are masked everywhere are left out.
    """

    def __init__(
        self,
        dt: float = 1.0,
        epsilon: float = 1e-4,
        direction: str = "obs",
        stabilizer: str = "relative",
        max_lag: "float | None" = None,
        normalize: bool = False,
        reduction: str = "mean",
        mask: "torch.Tensor | None" = None,
    ) -> None:
        super().__init__(reduction=reduction, mask=mask)
        if dt <= 0:
            raise ValueError(f"dt must be > 0, got {dt}")
        if epsilon < 0:
            raise ValueError(f"epsilon must be >= 0, got {epsilon}")
        if direction not in ("obs", "syn"):
            raise ValueError(f"direction must be 'obs' or 'syn', got {direction!r}")
        if stabilizer not in ("relative", "absolute"):
            raise ValueError(
                f"stabilizer must be 'relative' or 'absolute', got {stabilizer!r}"
            )
        if max_lag is not None and max_lag <= 0:
            raise ValueError(f"max_lag must be > 0, got {max_lag}")
        self.dt = float(dt)
        self.epsilon = float(epsilon)
        self.direction = direction
        self.stabilizer = stabilizer
        self.max_lag = float(max_lag) if max_lag is not None else None
        self.normalize = bool(normalize)

    def forward(self, syn: torch.Tensor, obs: torch.Tensor) -> torch.Tensor:
        s, o, _index, _ntr = self._live_traces(syn, obs)
        if s.shape[0] == 0:
            return self._reduce_traces(s.sum(dim=-1), _index, _ntr)
        N, nt = s.shape

        n_pad = 2 * nt
        S = torch.fft.rfft(s, n=n_pad)
        O = torch.fft.rfft(o, n=n_pad)
        # Numerator / denominator traces: d = conj(B) A / (|B|^2 + eps^2);
        # direction="obs" gives Luo & Sava 2011, eq. 19.
        A, B = (S, O) if self.direction == "obs" else (O, S)
        Ba = B.abs() ** 2
        if self.stabilizer == "relative":
            eps_floor = self.epsilon * Ba.amax(dim=-1, keepdim=True).clamp_min(1e-30)
        else:
            eps_floor = self.epsilon
        Psi_omega = torch.conj(B) * A / (Ba + eps_floor)   # eq. 19
        psi = torch.fft.irfft(Psi_omega, n=n_pad)
        psi = torch.fft.fftshift(psi, dim=-1)              # zero-lag in centre

        lag = (torch.arange(n_pad, device=s.device, dtype=s.dtype) - n_pad // 2) * self.dt
        P = lag * lag                                       # eq. 15: P(tau)^2 = tau^2
        if self.max_lag is not None:
            # eq. 15: no penalty beyond tau_0
            P = torch.where(lag.abs() <= self.max_lag, P, torch.zeros_like(P))
        num = (P * psi * psi).sum(dim=-1)
        if self.normalize:
            den = (psi * psi).sum(dim=-1).clamp_min(1e-30)
            # Warner & Guasch 2016, eq. 6 (direction="obs") or eq. 4 ("syn")
            per_trace = 0.5 * num / den
        else:
            per_trace = 0.5 * num                           # eq. 18

        return self._reduce_traces(per_trace, _index, _ntr)


def deconvolution_loss(
    syn, obs, dt=1.0, epsilon=1e-4, direction="obs", stabilizer="relative",
    max_lag=None, normalize=False, reduction="mean",
) -> torch.Tensor:
    return DeconvolutionLoss(
        dt=dt, epsilon=epsilon, direction=direction, stabilizer=stabilizer,
        max_lag=max_lag, normalize=normalize, reduction=reduction,
    )(syn, obs)


__all__ = ["DeconvolutionLoss", "deconvolution_loss"]
