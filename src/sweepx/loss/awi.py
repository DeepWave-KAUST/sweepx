"""Adaptive waveform inversion (AWI) misfit of Warner & Guasch (2016).

For one trace, the matching filter :math:`w` is the least-squares filter that
turns the predicted trace :math:`p` into the observed trace :math:`d`,

.. math::

    w = \\arg\\min_w \\tfrac12 \\|P w - d\\|^2
        \\quad\\text{(Warner \\& Guasch 2016, eq. 2)}, \\qquad
    w = (P^T P)^{-1} P^T d \\quad\\text{(eq. 3)},

where :math:`P` is the convolution matrix of :math:`p`.  The misfit is the
normalised, lag-weighted energy of the filter,

.. math::

    f = \\frac12\\,\\frac{\\|T w\\|^2}{\\|w\\|^2}
        \\quad\\text{(Warner \\& Guasch 2016, eq. 4)},

with :math:`T` a diagonal weight that grows with the magnitude of the lag.
Equations 3 and 4 are the "forward AWI" of the paper.  This module evaluates

.. math::

    W(\\omega) = \\frac{\\overline{S(\\omega)}\\,O(\\omega)}
                     {|S(\\omega)|^2 + \\epsilon\\,\\max_\\omega |S(\\omega)|^2},
    \\qquad
    J = \\frac12\\,\\frac{\\sum_\\tau \\tau^2\\, w(\\tau)^2}{\\sum_\\tau w(\\tau)^2},

where :math:`S` and :math:`O` are the spectra of the synthetic and observed
traces and :math:`w = \\mathcal F^{-1} W`.  :math:`J` is eq. 4 with
:math:`T(\\tau) = \\tau`; the spectral division replaces eq. 3 (see below).

Differences from the paper
--------------------------
* Filter solution.  Eq. 3 is a time-domain least-squares problem with a
  Toeplitz matrix.  Here the filter is obtained by a spectral division on
  traces zero-padded to ``2 * nt`` samples, which is the circular
  (period ``2 * nt``) version of eq. 3.  The paper gives no frequency-domain
  formula.  The filter has ``2 * nt`` coefficients, at lags
  ``-nt, ..., nt - 1`` samples.  The two solutions are not identical.
* Direction.  The filter maps the synthetic onto the observed trace
  (forward AWI, eqs. 3-4).  The examples of Warner & Guasch (2016,
  Appendix C) and the definition of Guasch et al. (2019, eqs. 2-3) use the
  reverse filter :math:`v = (D^T D)^{-1} D^T p` (Warner & Guasch 2016,
  eqs. 5-6), which is divided by the observed data.  The reverse form is
  ``DeconvolutionLoss(direction="obs", normalize=True)``.
* Stabilisation.  The paper adds a small positive number to the diagonal of
  :math:`P^T P` (text after eq. 3); Guasch et al. (2019, eq. 2) write it as
  :math:`\\mu I` and use 1 % of the zero-lag autocorrelation, and the examples
  of Warner & Guasch (2016, Appendix C) use "10 % noise stabilization".
  Here the constant added to :math:`|S|^2` is ``epsilon`` times the peak of
  :math:`|S|^2` of each trace, with default ``epsilon = 1e-4``.  It depends on
  the synthetic trace and is differentiated.
* Weight.  :math:`T(\\tau) = \\tau` in seconds over all ``2 * nt`` lags.
  There is no maximum lag and no Gaussian weight (the paper's examples use a
  Gaussian with a standard deviation of 5 % of the maximum lag and maximise
  the functional).
* Eq. 4 is written for one trace.  ``reduction="mean"`` (default) averages
  the per-trace values; ``"sum"`` adds them.
* The denominator :math:`\\sum w^2` is clamped at ``1e-30``.
* ``mask`` is applied as a mute to both traces before the filter is
  computed; traces that are masked everywhere are left out.
* Because of the stabiliser and the finite bandwidth, identical traces give
  a small positive value, not zero.

References
----------
* Warner, M. & Guasch, L. (2016). *Adaptive waveform inversion: Theory.*
  **Geophysics** 81 (6), R429-R445. doi:10.1190/geo2015-0387.1
* Guasch, L., Warner, M. & Ravaut, C. (2019). *Adaptive waveform inversion:
  Practice.* **Geophysics** 84 (3), R447-R461. doi:10.1190/geo2018-0377.1
* Warner, M. & Guasch, L. (2014). *Adaptive waveform inversion: Theory.*
  SEG Tech. Progr. Expanded Abstracts, pp. 1089-1093.
  doi:10.1190/segam2014-0371.1  (Not in the reference library; not checked.)
"""

from __future__ import annotations

import torch

from .base import BaseFWILoss


class AWILoss(BaseFWILoss):
    """Forward AWI misfit (Warner & Guasch 2016, eq. 4) with a spectral-division filter.

    Parameters
    ----------
    dt
        Sampling interval in seconds.  The lag weight is
        ``T(tau) = tau * dt``.
    epsilon
        Stabiliser of the spectral division, relative to the peak of the
        power spectrum of each synthetic trace.  Default 1e-4.
    reduction, mask
        See :class:`BaseFWILoss`.  The mask is applied as a mute to both
        data sets; traces that are masked everywhere are left out.
    """

    def __init__(
        self,
        dt: float = 1.0,
        epsilon: float = 1e-4,
        reduction: str = "mean",
        mask: "torch.Tensor | None" = None,
    ) -> None:
        super().__init__(reduction=reduction, mask=mask)
        if dt <= 0:
            raise ValueError(f"dt must be > 0, got {dt}")
        if epsilon < 0:
            raise ValueError(f"epsilon must be >= 0, got {epsilon}")
        self.dt = float(dt)
        self.epsilon = float(epsilon)

    def forward(self, syn: torch.Tensor, obs: torch.Tensor) -> torch.Tensor:
        s, o, _index, _ntr = self._live_traces(syn, obs)
        if s.shape[0] == 0:
            return self._reduce_traces(s.sum(dim=-1), _index, _ntr)
        N, nt = s.shape

        # Spectra of the traces zero-padded to 2 nt; the division below is
        # circular with period 2 nt.
        n_pad = 2 * nt
        S = torch.fft.rfft(s, n=n_pad)
        O = torch.fft.rfft(o, n=n_pad)
        Sa = S.abs() ** 2
        # Stabiliser: epsilon times the peak of |S|^2 of each trace, so that
        # bins outside the band of the synthetic are damped.  It takes the
        # place of the constant added to the diagonal of P^T P (text after
        # eq. 3).
        eps_floor = self.epsilon * Sa.amax(dim=-1, keepdim=True).clamp_min(1e-30)
        # Circular form of eq. 3, w = (P^T P)^-1 P^T d (synthetic -> observed).
        W = torch.conj(S) * O / (Sa + eps_floor)
        w = torch.fft.irfft(W, n=n_pad)          # (N, n_pad), zero-lag at index 0

        # Re-centre so zero lag is in the middle, and use *all* n_pad lags.
        w_full = torch.fft.fftshift(w, dim=-1)
        lag_idx = torch.arange(n_pad, device=s.device, dtype=s.dtype) - n_pad // 2
        T = lag_idx * self.dt                    # (n_pad,)
        T = T.view(1, n_pad)

        num = ((T * w_full) ** 2).sum(dim=-1)
        den = (w_full ** 2).sum(dim=-1).clamp_min(1e-30)
        per_trace = 0.5 * num / den              # (N,)  eq. 4 with T = tau

        return self._reduce_traces(per_trace, _index, _ntr)


def awi_loss(
    syn: torch.Tensor,
    obs: torch.Tensor,
    dt: float = 1.0,
    epsilon: float = 1e-4,
    reduction: str = "mean",
) -> torch.Tensor:
    return AWILoss(dt=dt, epsilon=epsilon, reduction=reduction)(syn, obs)


__all__ = ["AWILoss", "awi_loss"]
