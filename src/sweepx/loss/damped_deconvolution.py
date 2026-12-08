"""Deconvolution misfit of exponentially damped data (Choi & Alkhalifah 2018).

Both traces are damped along time,

.. math::

    \\hat d(t) = d(t)\\,e^{-\\alpha t}
    \\quad\\text{(Choi \\& Alkhalifah 2018, eq. 1)},

and transformed, :math:`\\tilde d = \\mathrm{FFT}[\\hat d]`,
:math:`\\tilde u = \\mathrm{FFT}[\\hat u]` (eq. 2).  In the band
:math:`0 \\le \\omega \\le \\omega_M` the synthetic spectrum is divided by the
observed one wherever the observed amplitude reaches a threshold,

.. math::

    \\tilde f(\\omega) =
    \\begin{cases}
        \\tilde u(\\omega) / \\tilde d(\\omega), & |\\tilde d(\\omega)| \\ge \\varepsilon \\\\
        1, & |\\tilde d(\\omega)| < \\varepsilon
    \\end{cases}
    \\quad\\text{(eq. 3)},

and the filter :math:`f(t) = \\mathrm{FFT}^{-1}[\\tilde f]` (eq. 4) is sampled at
:math:`1/(2\\omega_M)`.  The objective is

.. math::

    E = \\sum_{\\text{shot, receiver}} \\tfrac12 \\int_0^T \\{f(t)\\,w(t)\\}^2\\,dt
    \\quad\\text{(eq. 5)},

with :math:`w` increasing linearly away from :math:`t = 0`.  The filter is
an impulse at zero lag when the damped traces agree.  The gradient is
obtained by automatic differentiation.  It equals :math:`n_t/(2M)` times the
adjoint source

.. math::

    r(t) = \\mathrm{FFT}^{-1}\\!\\left[
        \\frac{\\mathrm{FFT}[w^2(t) f(t)]}{\\tilde d^*(\\omega)} \\right] e^{-\\alpha t}
    \\quad\\text{(eq. 7)},

zero-padded from :math:`\\omega_M` to the Nyquist frequency, with the bins
below the threshold set to zero and the bin at :math:`\\omega_M` (the Nyquist
bin of the :math:`2M`-sample filter) counted once; :math:`n_t/(2M)` comes
from the normalisation of the transforms.

Behaviour for a time shift
--------------------------
If the synthetic trace is the observed one delayed by :math:`s`, the filter is
:math:`e^{-\\alpha s}` times an impulse at lag :math:`s` (up to the band limit
and the threshold), and eq. 5 does not divide by the filter energy.  For
early synthetic arrivals (:math:`s < 0`) :math:`E` follows
:math:`s^2 e^{-2\\alpha s}` and grows quickly; for late ones the factor
:math:`e^{-2\\alpha s}` keeps :math:`E` small and nearly constant.

Differences from the paper
--------------------------
* :math:`\\omega_M` is given as the frequency ``f_max`` in Hz.  The kept bins
  are those of the ``rfft`` of the undamped trace length with frequency
  :math:`\\le` ``f_max``; with :math:`M` such bins above zero the filter has
  :math:`2M` samples at :math:`T/(2M) \\approx 1/(2 f_{\\max})` seconds, as in
  the paper.  If ``f_max`` reaches the Nyquist frequency all bins are kept.
* The transforms are circular and the traces are not padded, as in the
  paper.  Lags :math:`0, \\dots, M-1` of the filter are positive and lags
  :math:`M, \\dots, 2M-1` are negative.
* :math:`w(t) = |t|` in seconds.  The paper says only that :math:`w`
  increases linearly away from :math:`t = 0`.
* The integral of eq. 5 is the sum over the filter samples, without the
  sampling interval.
* ``epsilon`` is relative: :math:`\\varepsilon` is ``epsilon`` times the
  largest :math:`|\\tilde d|` in the band of each trace.  The paper chooses
  20 to 30 % of that maximum early in the inversion and lowers it to 10, 5
  and 1 % (Discussion); the default is 10 %.  The threshold depends on the
  observed data only and is not differentiated.
* Defaults :math:`\\alpha = 4\\ \\mathrm{s}^{-1}` and ``f_max = 3`` Hz are the
  first stage of the paper's Marmousi example; the paper lowers
  :math:`\\alpha` and raises :math:`\\omega_M` in later stages.
* ``mask`` is applied as a mute to both traces before damping; traces that
  are masked everywhere are left out.  ``reduction="mean"`` (default)
  averages over traces; eq. 5 sums over shots and receivers
  (``reduction="sum"``).
* :class:`DeconvolutionLoss` uses the stabilised division
  :math:`\\overline{U_o}U_s/(|U_o|^2 + \\epsilon^2)` without damping; the paper's
  Discussion explains why it prefers the threshold of eq. 3.

References
----------
* Choi, Y. & Alkhalifah, T. (2018). *Time-domain full-waveform inversion of
  exponentially damped wavefield using the deconvolution-based objective
  function.* **Geophysics** 83 (2), R77-R88. doi:10.1190/geo2017-0057.1
"""

from __future__ import annotations

import math

import torch

from .base import BaseFWILoss


class DampedDeconvolutionLoss(BaseFWILoss):
    """Deconvolution misfit of exponentially damped data (Choi & Alkhalifah 2018, eqs. 1-5).

    Parameters
    ----------
    dt
        Sampling interval in seconds.
    alpha
        Damping factor :math:`\\alpha` in 1/s (eq. 1).  Default 4.
    f_max
        Upper end :math:`\\omega_M` of the band, in Hz.  Default 3.
    epsilon
        Threshold of eq. 3 as a fraction of the largest observed amplitude
        in the band of each trace.  Default 0.1.
    reduction, mask
        See :class:`BaseFWILoss`.  The mask is applied as a mute to both
        data sets; traces that are masked everywhere are left out.
    """

    def __init__(
        self,
        dt: float = 1.0,
        alpha: float = 4.0,
        f_max: float = 3.0,
        epsilon: float = 0.1,
        reduction: str = "mean",
        mask: "torch.Tensor | None" = None,
    ) -> None:
        super().__init__(reduction=reduction, mask=mask)
        if dt <= 0:
            raise ValueError(f"dt must be > 0, got {dt}")
        if alpha < 0:
            raise ValueError(f"alpha must be >= 0, got {alpha}")
        if f_max <= 0:
            raise ValueError(f"f_max must be > 0, got {f_max}")
        if not 0 <= epsilon < 1:
            raise ValueError(f"epsilon must be in [0, 1), got {epsilon}")
        self.dt = float(dt)
        self.alpha = float(alpha)
        self.f_max = float(f_max)
        self.epsilon = float(epsilon)

    def _n_bins(self, nt: int) -> int:
        """Number M of positive-frequency bins kept (bins 1..M, plus zero)."""
        df = 1.0 / (nt * self.dt)
        m = int(math.floor(self.f_max / df + 1e-9))
        m = min(m, nt // 2)
        if m < 1:
            raise ValueError(
                f"f_max = {self.f_max} Hz keeps no bin above zero frequency for "
                f"nt = {nt} and dt = {self.dt} (bin spacing {df:g} Hz)")
        return m

    def _filter(self, s: torch.Tensor, o: torch.Tensor):
        """f(t) of eq. 4 for (N, nt) rows, shape (N, 2M), and its lags in seconds."""
        nt = s.shape[-1]
        m = self._n_bins(nt)
        t = torch.arange(nt, device=s.device, dtype=s.dtype) * self.dt
        damp = torch.exp(-self.alpha * t)                       # eq. 1
        U = torch.fft.rfft(s * damp)[..., : m + 1]              # eq. 2, 0 .. omega_M
        D = torch.fft.rfft(o * damp)[..., : m + 1]
        Da = D.abs()
        thr = self.epsilon * Da.amax(dim=-1, keepdim=True)
        keep = (Da >= thr) & (Da > 0)
        D_safe = torch.where(keep, D, torch.ones_like(D))
        F = torch.where(keep, U / D_safe, torch.ones_like(U))   # eq. 3
        f = torch.fft.irfft(F, n=2 * m)                         # eq. 4, step T/(2M)
        step = nt * self.dt / (2 * m)
        j = torch.arange(2 * m, device=s.device, dtype=s.dtype)
        lag = torch.where(j < m, j, j - 2 * m) * step
        return f, lag

    def filter(self, syn: torch.Tensor, obs: torch.Tensor):
        """The filter :math:`f(t)` of eq. 4 and its lags.

        Returns ``(f, lag)``: ``f`` of shape ``(n_traces, 2M)``, zero for
        traces masked everywhere, and ``lag`` of shape ``(2M,)`` in seconds
        (samples ``0 .. M-1`` at positive lags, ``M .. 2M-1`` at negative
        lags, as in the circular transform).
        """
        s, o, index, ntr = self._live_traces(syn, obs)
        f, lag = self._filter(s, o)
        if index is not None:
            f = f.new_zeros((ntr, f.shape[-1])).index_copy(0, index, f)
        return f, lag

    def forward(self, syn: torch.Tensor, obs: torch.Tensor) -> torch.Tensor:
        s, o, _index, _ntr = self._live_traces(syn, obs)
        if s.shape[0] == 0:
            return self._reduce_traces(s.sum(dim=-1), _index, _ntr)
        f, lag = self._filter(s, o)
        per_trace = 0.5 * ((f * lag.abs()) ** 2).sum(dim=-1)    # eq. 5, w(t) = |t|
        return self._reduce_traces(per_trace, _index, _ntr)

def damped_deconvolution_loss(
    syn, obs, dt=1.0, alpha=4.0, f_max=3.0, epsilon=0.1, reduction="mean",
) -> torch.Tensor:
    """Functional form of :class:`DampedDeconvolutionLoss`."""
    return DampedDeconvolutionLoss(
        dt=dt, alpha=alpha, f_max=f_max, epsilon=epsilon, reduction=reduction,
    )(syn, obs)


__all__ = ["DampedDeconvolutionLoss", "damped_deconvolution_loss"]
