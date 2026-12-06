"""Deconvolution-based FWI misfit (Luo & Sava 2011).

For each trace the synthetic is deconvolved by the observed data,

.. math::

    d(\\tau) \\;=\\; \\mathcal F^{-1}\\!\\Bigl(
        \\frac{\\overline{U_o(\\omega)}\\,U_s(\\omega)}
             {|U_o(\\omega)|^2 + \\epsilon^2}\\Bigr),

(Luo & Sava 2011, eq. 19) and the result, which is a band-limited impulse
at zero lag when the two traces agree, is penalised away from zero lag,

.. math::

    \\mathcal J_{\\mathrm{Decon}}(m) \\;=\\;
        \\tfrac{1}{2}\\sum_{\\text{trace}}\\sum_{|\\tau|\\le\\tau_0}
        \\bigl(\\tau\\,d(\\tau)\\bigr)^2

(their eq. 18 with the penalty :math:`P(\\tau)=\\tau` of eq. 15).  The
stabiliser :math:`\\epsilon^2` is a constant: with ``stabilizer="relative"``
it is ``epsilon`` times the peak of :math:`|U_o|^2` of each trace, which
does not depend on the model; with ``stabilizer="absolute"`` it is
``epsilon`` itself.

Differences from the paper: the lag axis is the plain cross-correlation
lag (the paper's :math:`e^{2i\\omega\\tau}` convention halves it), the
division is a circular one on a trace padded to twice its length, and the
cross-correlation over receivers of an extended image is not used.

``direction="syn"`` divides by the synthetic spectrum instead (the filter
that turns the synthetic into the observed trace, as in
:mod:`sweepx.loss.awi`); with ``normalize=True`` that is the AWI functional
of Warner & Guasch (2016).  This was the behaviour of this class before the
direction was made explicit.

References
----------
* Luo, S. & Sava, P. (2011). *A deconvolution-based objective function for
  wave-equation inversion.* SEG Tech. Progr. Expanded Abstracts,
  pp. 2788-2792.  doi:10.1190/1.3627773
* van Leeuwen, T. & Mulder, W. A. (2010). *A correlation-based misfit
  criterion for wave-equation traveltime tomography.* Geophys. J. Int.
  182 (3), 1383-1394.  doi:10.1111/j.1365-246X.2010.04681.x
"""

from __future__ import annotations

import torch

from .base import BaseFWILoss


class DeconvolutionLoss(BaseFWILoss):
    """Luo-Sava (2011) deconvolution-based misfit.

    Parameters
    ----------
    dt
        Sampling interval in seconds.
    epsilon
        Stabiliser of the spectral division; see ``stabilizer``.
    direction
        ``"obs"`` (default): divide by the observed spectrum, Luo & Sava
        (2011) eq. 19.  ``"syn"``: divide by the synthetic spectrum.
    stabilizer
        ``"relative"`` (default): ``epsilon`` times the peak power spectrum
        of the trace in the denominator.  ``"absolute"``: ``epsilon`` is
        added as is (the paper's :math:`\\epsilon^2`).
    max_lag
        :math:`\\tau_0` in seconds; lags beyond it are not penalised.
        ``None`` keeps all lags.
    normalize
        If True, divide the penalty by :math:`\\sum_\\tau d(\\tau)^2`, which
        makes the loss independent of amplitude.  Not part of Luo & Sava
        (2011).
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
        # Numerator / denominator traces: d = conj(B) A / (|B|^2 + eps^2).
        A, B = (S, O) if self.direction == "obs" else (O, S)
        Ba = B.abs() ** 2
        if self.stabilizer == "relative":
            eps_floor = self.epsilon * Ba.amax(dim=-1, keepdim=True).clamp_min(1e-30)
        else:
            eps_floor = self.epsilon
        Psi_omega = torch.conj(B) * A / (Ba + eps_floor)
        psi = torch.fft.irfft(Psi_omega, n=n_pad)
        psi = torch.fft.fftshift(psi, dim=-1)              # zero-lag in centre

        lag = (torch.arange(n_pad, device=s.device, dtype=s.dtype) - n_pad // 2) * self.dt
        P = lag * lag                                       # P(tau)^2 = tau^2
        if self.max_lag is not None:
            P = torch.where(lag.abs() <= self.max_lag, P, torch.zeros_like(P))
        num = (P * psi * psi).sum(dim=-1)
        if self.normalize:
            den = (psi * psi).sum(dim=-1).clamp_min(1e-30)
            per_trace = 0.5 * num / den
        else:
            per_trace = 0.5 * num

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
