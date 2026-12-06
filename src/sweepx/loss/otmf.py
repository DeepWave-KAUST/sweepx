"""Matching-filter moment misfit after the OTMF of Sun & Alkhalifah (2019).

Sun & Alkhalifah (2019b) define a matching filter :math:`w` between the
measured data :math:`d` and the predicted data :math:`p`,

.. math::

    d * w = p \\quad\\text{(Sun \\& Alkhalifah 2019b, eq. 7)}, \\qquad
    w = \\mathcal F^{-1}\\!\\left[
        \\frac{\\mathcal F[p]\\,\\overline{\\mathcal F[d]}}
             {\\mathcal F[d]\\,\\overline{\\mathcal F[d]} + \\epsilon}\\right]
        \\quad\\text{(eq. 8)},

turn it into a probability distribution,

.. math::

    \\tilde w = w^2 / \\|w\\|_2^2 \\quad\\text{(eq. 10)},

and, with the lag interval :math:`[-T, T]` mapped to :math:`[0, 1]`, measure
its Wasserstein distance to a delta function at zero lag,

.. math::

    J_{\\mathrm{OTMF}} = W_2^2(\\tilde w, \\delta)
        = \\frac{\\int_0^1 |t - \\Delta^{-1}(\\tilde W(t))|^2\\, w^2(t)\\,dt}
               {\\|w\\|_2^2}
        \\quad\\text{(eq. 11)},

where :math:`\\Delta` and :math:`\\tilde W` are the cumulative distributions of
the target and of :math:`\\tilde w` (eq. 12).  In practice the target is a
narrow Gaussian or the band-limited delta
:math:`\\delta_{\\mathrm{appro}} = \\mathcal F^{-1}[|\\mathcal F[d]|^2 /
(|\\mathcal F[d]|^2 + \\epsilon)]` (eq. 13).  When
:math:`\\Delta^{-1}(\\tilde W(t))` is the constant 0.5, i.e. the target is an
exact delta, eq. 11 becomes

.. math::

    J_{\\mathrm{AWI}} = \\int_0^1 (t - 0.5)^2\\, \\tilde w(t)\\,dt
        \\quad\\text{(eq. 20)},

which the paper identifies with the AWI functional (eqs. 19-20 and the text
after eq. 20).

This module evaluates, per trace,

.. math::

    W(\\omega) = \\frac{\\overline{S}\\,O}{|S|^2 + \\epsilon \\max_\\omega |S|^2},
    \\qquad \\hat w = \\frac{g(w)}{\\sum_\\tau g(w)}, \\qquad
    J = \\sum_\\tau \\tau^2\\, \\hat w(\\tau) \\;\\;(\\texttt{order=2}),
    \\quad J = \\sum_\\tau |\\tau|\\, \\hat w(\\tau) \\;\\;(\\texttt{order=1}),

with :math:`S`, :math:`O` the spectra of the synthetic and observed traces and
:math:`g` the ``positive`` transform (default :math:`g(w) = w^2`, eq. 10).
These are :math:`W_2^2` and :math:`W_1` between :math:`\\hat w` and an exact
delta at zero lag.

Differences from the paper
--------------------------
* Target.  The target is the exact delta, so the distance is a moment of
  :math:`\\hat w` and no cumulative distribution or quantile function is
  computed.  With ``order=2`` and ``positive="square"`` this is eq. 20, not
  eq. 11 with the Gaussian or band-limited target of eq. 13, and the value is
  twice that of :class:`sweepx.loss.AWILoss` with the same ``dt`` and
  ``epsilon``.  Identical traces give a small positive value; eq. 11 with the
  target of eq. 13 gives zero.
* Direction.  The filter maps the synthetic onto the observed trace (divided
  by the synthetic spectrum).  Eqs. 7-8 map the measured onto the predicted
  data (divided by the measured spectrum).
* Stabiliser.  ``epsilon`` times the peak of :math:`|S|^2` of each trace,
  default ``epsilon = 1e-4``; it depends on the synthetic and is
  differentiated.  The paper uses 10 % of the peak of
  :math:`|\\mathcal F[d]|^2` (text after eq. 8).
* Lag axis.  :math:`\\tau` is in seconds over ``-nt, ..., nt - 1`` samples and
  is not mapped to :math:`[0, 1]`; the value is :math:`(2\\,nt\\,dt)^2` times
  that on the unit interval (``order=2``).  The spectral division is circular
  on traces zero-padded to ``2 * nt`` samples.
* ``order=1`` (first absolute moment) is not in the paper.  Adaptive
  traveltime inversion (Sun & Alkhalifah 2019a, eq. 12) uses the square of
  the mean lag :math:`\\int t\\,w^2 dt / \\|w\\|_2^2` instead; it is not
  implemented here.
* ``positive``.  The paper squares the filter (eq. 10) and mentions the
  envelope and exponential encoding as alternatives.  ``"abs"`` and
  ``"linear"`` are not in the paper; the envelope is not available.  For
  ``"linear"`` with ``c=None`` the shift is the largest :math:`|w|` of the
  whole batch plus ``1e-6`` and is differentiated.  ``"exp"`` is applied to
  the unscaled filter, so the result depends on the filter amplitude.
* ``reduction="mean"`` (default) averages the per-trace values.
* ``mask`` is applied as a mute to both traces before the filter is
  computed; traces that are masked everywhere are left out.
* The stereo regulariser of Sun & Alkhalifah (2019c) is not implemented.

Equation numbers follow the KAUST repository post-prints of Sun & Alkhalifah
(2019a, 2019b).

References
----------
* Sun, B. & Alkhalifah, T. (2019a). *Adaptive traveltime inversion.*
  **Geophysics** 84 (4), U13-U29. doi:10.1190/geo2018-0595.1
* Sun, B. & Alkhalifah, T. (2019b). *The application of an optimal transport
  to a preconditioned data matching function for robust waveform inversion.*
  **Geophysics** 84 (6), R923-R945. doi:10.1190/geo2018-0413.1
* Sun, B. & Alkhalifah, T. (2019c). *Stereo optimal transport of the matching
  filter.* SEG Tech. Progr. Expanded Abstracts, pp. 1505-1509.
  doi:10.1190/segam2019-3199662.1
* Warner, M. & Guasch, L. (2016). *Adaptive waveform inversion: Theory.*
  **Geophysics** 81 (6), R429-R445. doi:10.1190/geo2015-0387.1
"""

from __future__ import annotations

import torch

from ._utils import normalize_density, positive_transform
from .base import BaseFWILoss


class OTMFLoss(BaseFWILoss):
    """Moment of the matching-filter distribution about zero lag.

    With the defaults this is Sun & Alkhalifah (2019b), eq. 20 (exact delta
    target), not their eq. 11 with a band-limited target; see the module
    docstring.

    Parameters
    ----------
    dt
        Sampling interval in seconds.
    epsilon
        Stabiliser of the spectral division, relative to the peak of the
        power spectrum of each synthetic trace.  Default 1e-4.
    positive
        Transform that maps the filter :math:`w` to a non-negative signal:
        ``"square"`` (default; eq. 10), ``"abs"``, ``"linear"`` or ``"exp"``.
    c
        Shift for ``positive="linear"``.  ``None`` uses the largest
        :math:`|w|` of the batch plus ``1e-6``.
    order
        ``2`` (default) for :math:`\\sum_\\tau \\tau^2 \\hat w(\\tau)`,
        ``1`` for :math:`\\sum_\\tau |\\tau| \\hat w(\\tau)`.
    reduction, mask
        See :class:`BaseFWILoss`.  The mask is applied as a mute to both
        data sets; traces that are masked everywhere are left out.
    """

    def __init__(
        self,
        dt: float = 1.0,
        epsilon: float = 1e-4,
        positive: str = "square",
        c: "float | None" = None,
        order: int = 2,
        reduction: str = "mean",
        mask: "torch.Tensor | None" = None,
    ) -> None:
        super().__init__(reduction=reduction, mask=mask)
        if dt <= 0:
            raise ValueError(f"dt must be > 0, got {dt}")
        if epsilon < 0:
            raise ValueError(f"epsilon must be >= 0, got {epsilon}")
        if positive not in ("square", "abs", "linear", "exp"):
            raise ValueError(f"unknown positive='{positive}'")
        if order not in (1, 2):
            raise ValueError(f"order must be 1 or 2, got {order}")
        self.dt = float(dt)
        self.epsilon = float(epsilon)
        self.positive = positive
        self.c = float(c) if c is not None else None
        self.order = int(order)

    def forward(self, syn: torch.Tensor, obs: torch.Tensor) -> torch.Tensor:
        s, o, _index, _ntr = self._live_traces(syn, obs)
        if s.shape[0] == 0:
            return self._reduce_traces(s.sum(dim=-1), _index, _ntr)
        N, nt = s.shape

        # ---- matching filter, synthetic -> observed (same as AWILoss) -----
        # Eq. 8 has the opposite direction (divided by the measured data).
        n_pad = 2 * nt
        S = torch.fft.rfft(s, n=n_pad)
        O = torch.fft.rfft(o, n=n_pad)
        Sa = S.abs() ** 2
        eps_floor = self.epsilon * Sa.amax(dim=-1, keepdim=True).clamp_min(1e-30)
        W = torch.conj(S) * O / (Sa + eps_floor)
        w = torch.fft.irfft(W, n=n_pad)
        w = torch.fft.fftshift(w, dim=-1)                     # zero lag at centre

        # ---- preprocess to a non-negative density on lag axis ------------
        c_param = self.c
        if self.positive == "linear" and c_param is None:
            # Kept in the graph: the constant depends on the synthetic.
            c_param = w.abs().max() + 1e-6
        wp = positive_transform(w, method=self.positive, c=c_param)
        wp = normalize_density(wp, dim=-1)                    # eq. 10

        # ---- moment-of-density wrt delta_0 -------------------------------
        lag = (torch.arange(n_pad, device=s.device, dtype=s.dtype) - n_pad // 2) * self.dt
        if self.order == 2:
            per_trace = (lag * lag * wp).sum(dim=-1)          # eq. 20, lag in s
        else:
            per_trace = (lag.abs() * wp).sum(dim=-1)          # not in the paper

        return self._reduce_traces(per_trace, _index, _ntr)


def otmf_loss(
    syn: torch.Tensor,
    obs: torch.Tensor,
    dt: float = 1.0,
    epsilon: float = 1e-4,
    positive: str = "square",
    c: "float | None" = None,
    order: int = 2,
    reduction: str = "mean",
) -> torch.Tensor:
    return OTMFLoss(
        dt=dt, epsilon=epsilon, positive=positive, c=c, order=order, reduction=reduction
    )(syn, obs)


__all__ = ["OTMFLoss", "otmf_loss"]
