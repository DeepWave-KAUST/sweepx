r"""Local traveltime misfit of Hu et al. (2020).

Each trace is localised with a sliding Gaussian window,

.. math::

    U(k,t) = u(t)\,h(t-k),\qquad D(k,t) = d(t)\,h(t-k)
    \quad\text{(Hu et al. 2020, eq. 1)},

with :math:`\|h\|_2 = 1`, :math:`u` the synthetic and :math:`d` the observed
trace.  In each window the two are cross-correlated,

.. math::

    C(k,\tau) \propto \int U(k,t)\,D(k,t+\tau)\,dt
    \quad\text{(Hu et al. 2020, eq. 3)},

and the local traveltime difference is the lag of the maximum,

.. math::

    C(k,\Delta\tau) = \max\{C(k,\tau)\,|\,\tau\in[-T_0,T_0]\}
    \quad\text{(Hu et al. 2020, eq. 4)}.

The misfit is

.. math::

    \sigma = \tfrac12\sum_{s}\sum_{r}\int W(k)\,[\Delta\tau(k)]^2\,dk
    \quad\text{(Hu et al. 2020, eq. 5)},

with the weight (``weight="energy"``, default)

.. math::

    W(k) = \varepsilon(k)\int[\dot U(k,t)]^2\,dt,\qquad
    \varepsilon(k) = \frac{\max_t D(k,t)}{\max_t U(k,t)}
    \quad\text{(Hu et al. 2020, text after eq. 14 and after eq. 12)}.

The gradient treats :math:`W` as a constant (eq. 6) and differentiates
:math:`\Delta\tau` through the connective function (eqs 7-8), which gives
the adjoint source

.. math::

    f_s(t) = \int \frac{W(k)\,\Delta\tau(k)\,\dot D(k,t+\Delta\tau)}
                      {\int \dot D(k,t+\Delta\tau)\,\dot U(k,t)\,dt}\,
             h(t-k)\,dk
    \quad\text{(Hu et al. 2020, eq. 10)}.

The observed window is the one that is shifted, so an observed arrival later
than the synthetic one gives a positive :math:`\Delta\tau`.

Discretisation
--------------
* Window centres are :math:`k = 0, \mathrm{hop}, 2\,\mathrm{hop},\dots`
  (samples) and :math:`\int\cdot\,dk` is the sum over centres times
  :math:`\mathrm{hop}\,dt`.
* :math:`h_j \propto \exp(-j^2/2\sigma_w^2)` for
  :math:`|j|\le \mathrm{truncate}\cdot\sigma_w`, zero outside, scaled so that
  :math:`\sum_j h_j^2\,dt = 1`.  ``window`` is :math:`\sigma_w` in samples.
* In each window the maximum is searched on the sample grid (lag
  :math:`k_0`) and refined with the parabola through
  :math:`c(k_0-1), c(k_0), c(k_0+1)`, exactly as in
  :class:`~sweepx.loss.CrossCorrelationTraveltimeLoss`.  :math:`k_0` is held
  fixed in the derivative and autograd differentiates the refinement, which
  is eq. 8 with central differences for :math:`\dot D` and the denominator
  written as :math:`-\int\ddot D(k,t+\Delta\tau)\,U(k,t)\,dt` (equal to
  :math:`\int\dot D\,\dot U\,dt` after integration by parts).
* :math:`\dot U` is the central difference of :math:`U(k,t)` in :math:`t`
  divided by :math:`dt`.

Differences from the paper
--------------------------
* Hu et al. (2020) give window lengths (0.2 to 1.7 s) without stating how
  the length relates to the Gaussian.  Here the window is set by its
  standard deviation ``window`` (samples) and cut at
  ``truncate * window`` samples on each side.
* The paper does not say how often the window is moved.  ``hop=None``
  (default) moves it by ``max(1, round(window / 4))`` samples; ``hop=1`` is
  the integral over :math:`k` sampled at every time sample.
* Eq. 3 as printed divides by :math:`\int U^2dt\int D^2dt` (no square
  root).  The normalisation does not change the lag of the maximum and is
  left out.
* :math:`\varepsilon(k)` uses :math:`\max_t|\cdot|` instead of
  :math:`\max_t`, so that it is non-negative.  A window in which the
  synthetic trace is zero gets :math:`W = 0`.
* :math:`W` is detached, as in eq. 6.  With ``weight="energy"`` the
  gradient is therefore the adjoint source of eq. 10 and not the derivative
  of the returned value with respect to the synthetic data; with
  ``weight="none"`` (:math:`W = 1`) the two are the same.
* A window whose maximum is at an end of the lag range, is not positive or
  is flat gets the unrefined lag (zero when not positive) and zero gradient.
* The misfit is piecewise smooth: :math:`\Delta\tau(k)` jumps when the
  maximum moves to another lobe of the correlation.
* Window centres lie inside the record, so the reconstruction of eq. 2 is
  complete only for samples at least one half-window from both ends.
* :math:`W` is the energy of the synthetic window scaled by the amplitude
  ratio, so a window that holds a synthetic event and no observed event has
  a small weight.  When an event is shifted by more than about the window,
  the misfit with ``weight="energy"`` decreases with the shift.
* The multi-window strategy of the paper (window length depending on
  offset) is not implemented; one ``window`` is used for all traces.
* ``mask`` is applied as a mute to both traces before windowing; traces
  that are masked everywhere are left out of the reduction.

References
----------
* Hu, Y., Han, L. G., Liu, Y. S. & Jin, Z. Y. (2020). Wave equation-based
  local traveltime inversion.  Earth and Space Science, 7, e2020EA001193.
  https://doi.org/10.1029/2020EA001193
* Luo, Y. & Schuster, G. T. (1991). Wave-equation traveltime inversion.
  Geophysics, 56(5), 645-653.
"""
from __future__ import annotations

import math
from typing import Optional, Tuple

import torch
import torch.nn.functional as F

from .base import BaseFWILoss
from .traveltime import CrossCorrelationTraveltimeLoss

_WEIGHTS = ("energy", "none")


class LocalTraveltimeLoss(BaseFWILoss):
    r"""Local traveltime misfit :math:`\tfrac12\int W\,\Delta\tau^2\,dk` (Hu et al. 2020, eq. 5).

    The traces are localised with a sliding Gaussian window (eq. 1), the
    traveltime difference of each window is the lag of the maximum of the
    cross-correlation of the two windows (eqs 3-4), and the gradient is the
    adjoint source of eq. 10.  See the module docstring for the formulas,
    the discretisation and the differences from the paper.

    Parameters
    ----------
    window
        Standard deviation of the Gaussian window, in samples.
    max_lag
        Largest lag searched, in samples: :math:`T_0` of eq. 4.
    dt
        Sampling interval.  Default 1 (lags in samples).
    hop
        Step between window centres, in samples.  ``None`` (default) uses
        ``max(1, round(window / 4))``.
    weight
        ``"energy"`` (default): :math:`W = \varepsilon\int\dot U^2dt` of the
        paper, detached.  ``"none"``: :math:`W = 1`.
    truncate
        The window is cut at ``truncate * window`` samples on each side
        (default 4).
    reduction, mask
        See :class:`BaseFWILoss`.  ``"mean"`` averages over traces.
    """

    def __init__(
        self,
        window: float,
        max_lag: int,
        dt: float = 1.0,
        hop: Optional[int] = None,
        weight: str = "energy",
        truncate: float = 4.0,
        reduction: str = "mean",
        mask: "torch.Tensor | None" = None,
    ) -> None:
        super().__init__(reduction=reduction, mask=mask)
        if window <= 0:
            raise ValueError(f"window must be > 0, got {window}")
        if int(max_lag) != max_lag or max_lag < 1:
            raise ValueError(f"max_lag must be an integer >= 1, got {max_lag}")
        if dt <= 0:
            raise ValueError(f"dt must be > 0, got {dt}")
        if hop is not None and (int(hop) != hop or hop < 1):
            raise ValueError(f"hop must be an integer >= 1, got {hop}")
        if weight not in _WEIGHTS:
            raise ValueError(f"weight must be one of {_WEIGHTS}, got {weight!r}")
        if truncate <= 0:
            raise ValueError(f"truncate must be > 0, got {truncate}")
        self.window = float(window)
        self.max_lag = int(max_lag)
        self.dt = float(dt)
        self.hop = int(hop) if hop is not None else max(1, round(self.window / 4))
        self.weight = weight
        self.truncate = float(truncate)
        self.half = max(1, math.ceil(self.truncate * self.window))

    # ------------------------------------------------------------------
    def _gaussian(self, ref: torch.Tensor) -> torch.Tensor:
        """Window ``h`` on ``-half..half`` with ``sum(h**2) * dt = 1``."""
        j = torch.arange(-self.half, self.half + 1, device=ref.device, dtype=ref.dtype)
        g = torch.exp(-0.5 * (j / self.window) ** 2)
        return g / torch.sqrt((g * g).sum() * self.dt)

    def _localise(self, x: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
        """Eq. 1: ``(N, nt)`` -> ``(N, nk, 2*half+1)``, centres ``0, hop, ...``."""
        return F.pad(x, (self.half, self.half)).unfold(-1, 2 * self.half + 1, self.hop) * h

    def _shifts(
        self, syn_f: torch.Tensor, obs_f: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Local lags (samples) and weights, both ``(N, nk)``."""
        h = self._gaussian(syn_f)
        U = self._localise(syn_f, h)                     # eq. 1
        D = self._localise(obs_f, h)
        N, nk, L = U.shape
        T = min(self.max_lag, L - 1)

        # Numerator of eq. 3 for the lags -T..T (zero-padded FFT).
        n_fft = 1 << (L + T - 1).bit_length()
        c = torch.fft.irfft(
            torch.conj(torch.fft.rfft(U, n=n_fft)) * torch.fft.rfft(D, n=n_fft),
            n=n_fft,
        )
        c = torch.cat([c[..., n_fft - T:], c[..., : T + 1]], dim=-1)

        # eq. 4; the parabolic refinement carries the gradient of eq. 8
        tau = CrossCorrelationTraveltimeLoss._peak_lag(
            c.reshape(N * nk, 2 * T + 1), T
        ).reshape(N, nk)

        if self.weight == "none":
            return tau, torch.ones_like(tau)
        with torch.no_grad():
            Ud = U.detach()
            dU = F.pad(Ud, (1, 1))
            dU = (dU[..., 2:] - dU[..., :-2]) / (2.0 * self.dt)
            max_u = Ud.abs().amax(dim=-1)
            max_d = D.detach().abs().amax(dim=-1)
            live = max_u > 0
            eps_k = torch.where(
                live, max_d / torch.where(live, max_u, torch.ones_like(max_u)),
                torch.zeros_like(max_u),
            )
            # W of Hu et al. 2020, text after eq. 14
            W = eps_k * (dU * dU).sum(dim=-1) * self.dt
        return tau, W

    def forward(self, syn: torch.Tensor, obs: torch.Tensor) -> torch.Tensor:
        syn_f, obs_f, index, ntr = self._live_traces(syn, obs)
        if syn_f.shape[0] == 0:
            return self._reduce_traces(syn_f.sum(dim=-1), index, ntr)
        tau, W = self._shifts(syn_f, obs_f)
        # eq. 5 for one trace; dk = hop * dt
        per_trace = 0.5 * (W * (tau * self.dt) ** 2).sum(dim=-1) * (self.hop * self.dt)
        return self._reduce_traces(per_trace, index, ntr)

    @torch.no_grad()
    def local_shifts(
        self, syn: torch.Tensor, obs: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        r"""Local traveltime differences for quality control.

        Returns ``(centres, shifts, weights)``: the window centres in time
        units ``(nk,)``, :math:`\Delta\tau(k)` in time units and
        :math:`W(k)`, both ``(n_traces, nk)`` with the traces flattened in
        the order of :func:`sweepx.loss.base.flatten_traces`.  The mask is
        applied; fully masked traces are kept (zero shift).
        """
        from .base import flatten_traces

        syn_c, obs_c, _ = self._mute(syn, obs)
        s, _ = flatten_traces(syn_c)
        o, _ = flatten_traces(obs_c)
        tau, W = self._shifts(s, o)
        centres = torch.arange(tau.shape[-1], device=tau.device, dtype=tau.dtype)
        return centres * (self.hop * self.dt), tau * self.dt, W

    def extra_repr(self) -> str:  # pragma: no cover - cosmetic
        return (
            f"window={self.window}, max_lag={self.max_lag}, dt={self.dt}, "
            f"hop={self.hop}, weight={self.weight!r}, truncate={self.truncate}, "
            f"reduction={self.reduction!r}"
        )


def local_traveltime_loss(
    syn: torch.Tensor,
    obs: torch.Tensor,
    window: float,
    max_lag: int,
    dt: float = 1.0,
    hop: Optional[int] = None,
    weight: str = "energy",
    truncate: float = 4.0,
    reduction: str = "mean",
) -> torch.Tensor:
    """Functional form of :class:`LocalTraveltimeLoss`."""
    return LocalTraveltimeLoss(
        window=window, max_lag=max_lag, dt=dt, hop=hop, weight=weight,
        truncate=truncate, reduction=reduction,
    )(syn, obs)


__all__ = ["LocalTraveltimeLoss", "local_traveltime_loss"]
