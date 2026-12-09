r"""Traveltime misfit from dynamic warping (Ma & Hale 2013; Hale 2013).

The time shift :math:`\tau(t)` between the synthetic trace :math:`p_c` and
the observed trace :math:`p_o` minimises

.. math::

    D(l) = \tfrac12\int \bigl(p_c(t) - p_o(t + l(t))\bigr)^2\,dt,
    \qquad \Bigl|\frac{\partial\tau}{\partial t}\Bigr| \le \sigma_t
    \quad\text{(Ma \& Hale 2013, eqs. 5-7)},

and is found by dynamic time warping (Hale 2013).  With integer lags
:math:`l = -L,\dots,L` the alignment errors are

.. math::

    e[i, l] = \bigl(f[i] - g[i + l]\bigr)^2
    \quad\text{(Hale 2013, eq. 1)},

:math:`f = p_c`, :math:`g = p_o`, and the distances are accumulated as

.. math::

    d[i, l] = e[i, l] + \min\begin{cases} d[i-1, l-1]\\ d[i-1, l]\\
                                          d[i-1, l+1]\end{cases}
    \quad\text{(eq. 6)}

for the strain limit :math:`\sigma_t = 1`, or, for :math:`\sigma_t = 1/b`,

.. math::

    d[i, l] = e[i, l] + \min\begin{cases}
        d[i-b, l-1] + \sum_{k=1}^{b-1} e[i-k, l-1]\\ d[i-1, l]\\
        d[i-b, l+1] + \sum_{k=1}^{b-1} e[i-k, l+1]\end{cases},
    \quad i \ge b
    \quad\text{(eq. 10 for } b = 2\text{)},

so that a change of shift is preceded by :math:`b - 1` samples without
change.  The shifts :math:`u[i]` are found by backtracking from
:math:`u[N-1] = \arg\min_l d[N-1, l]` (eqs. 7-8) and
:math:`\tau = u\,\Delta t`.  The misfit is

.. math::

    E_T = \tfrac12\int \tau^2(t)\,dt
    \quad\text{(Ma \& Hale 2013, eq. 8)}.

The gradient is the adjoint source of Ma & Hale (2013, appendix A), which
differentiates :math:`\tau` through the stationarity of :math:`D` at
:math:`\tau` (eq. A-1),

.. math::

    A(t) = \frac{\tau(t)}{c(t)}\,\dot p_o(t + \tau),\qquad
    c(t) = \dot p_o(t + \tau)^2 - \ddot p_o(t + \tau)\bigl(p_c(t) - p_o(t + \tau)\bigr)
    \quad\text{(eqs. A-3, A-6 and A-7)}.

An observed arrival later than the synthetic one gives a positive
:math:`\tau`.

Differences from the paper
--------------------------
* Only the constraint in time is applied; shifts are estimated trace by
  trace (:math:`\sigma_r = \sigma_s = \infty`).  Ma & Hale (2013) also bound
  the change of shift between receivers, :math:`\sigma_r = 0.1\,\Delta t/\Delta x_r`.
* Lags are integers, so :math:`E_T` is piecewise constant in the synthetic
  trace and its derivative is zero almost everywhere.  The gradient is the
  adjoint source above, as in the paper, and not the derivative of the
  returned value.
* :math:`\dot p_o` and :math:`\ddot p_o` are central differences divided by
  :math:`\Delta t` and :math:`\Delta t^2`, one-sided at the first and last
  samples, evaluated at sample :math:`i + u[i]`.  Where :math:`c = 0` the
  adjoint source is set to zero; the paper does not say what to do there.
  :math:`c` can also be small or negative, which makes the adjoint source
  large.
* Alignment errors for :math:`i + l` outside the trace are extrapolated as
  constants in :math:`i` for each lag (Hale 2013, text after eq. 1).
* Where branches of the accumulation have the same value the unchanged
  shift is taken, and :math:`u[N-1]` is the first minimising lag; Hale
  (2013) does not specify ties.
* For :math:`i < b` the accumulation uses eq. 6 (Hale 2013: the constraint
  holds "for all samples (except those near the beginning)").
* The two-sided smoothing of the alignment errors (Hale 2013, eqs. 11-13)
  is not applied; Hale (2013) reports that it does not change the shifts of
  one-dimensional sequences.
* ``mask`` is applied as a mute to both traces; traces that are masked
  everywhere are left out of the reduction.

References
----------
* Ma, Y. & Hale, D. (2013). Wave-equation reflection traveltime inversion
  with dynamic warping and full-waveform inversion.  Geophysics, 78(6),
  R223-R233.  doi:10.1190/geo2013-0004.1
* Hale, D. (2013). Dynamic warping of seismic images.  Geophysics, 78(2),
  S105-S115.  doi:10.1190/geo2012-0327.1
"""
from __future__ import annotations

import torch

from .base import BaseFWILoss

# Branches of the accumulation, in the order used to break ties.
_SAME, _FROM_BELOW, _FROM_ABOVE = 0, 1, 2      # lag l, l - 1, l + 1 at i - 1 (or i - b)


def _lag_shift(x: torch.Tensor, s: int) -> torch.Tensor:
    """``y[..., l] = x[..., l - s]`` for ``s = +-1``, ``+inf`` past the ends."""
    inf = x.new_full(x.shape[:-1] + (1,), float("inf"))
    if s == 1:
        return torch.cat([inf, x[..., :-1]], dim=-1)
    return torch.cat([x[..., 1:], inf], dim=-1)


def _alignment_errors(f: torch.Tensor, g: torch.Tensor, L: int) -> torch.Tensor:
    """``e[i, l] = (f[i] - g[i + l])**2`` (Hale 2013, eq. 1), ``(N, n, 2L+1)``,
    extrapolated as constants in ``i`` where ``i + l`` is outside the trace."""
    N, n = f.shape
    i = torch.arange(n, device=f.device)
    lags = torch.arange(-L, L + 1, device=f.device)
    j = i[:, None] + lags[None, :]
    e = (f[:, :, None] - g[:, j.clamp(0, n - 1)]) ** 2
    src = i[:, None].expand(n, 2 * L + 1)
    src = torch.where(j < 0, (-lags).expand_as(src), src)
    src = torch.where(j >= n, (n - 1 - lags).expand_as(src), src)
    return e.gather(1, src.unsqueeze(0).expand(N, n, 2 * L + 1))


def _warp(f: torch.Tensor, g: torch.Tensor, L: int, b: int) -> torch.Tensor:
    """Integer shifts ``u`` ``(N, n)`` by accumulation (Hale 2013, eqs. 6
    and 10) and backtracking (eqs. 7-8)."""
    e = _alignment_errors(f, g, L)
    N, n, nl = e.shape
    d = torch.empty_like(e)
    choice = torch.zeros(N, n, nl, dtype=torch.int8, device=f.device)
    d[:, 0] = e[:, 0]
    for i in range(1, n):
        if i < b:
            prev = d[:, i - 1]
            below, above = _lag_shift(prev, 1), _lag_shift(prev, -1)      # eq. 6
        else:
            below, above = _lag_shift(d[:, i - b], 1), _lag_shift(d[:, i - b], -1)
            for k in range(1, b):                                         # eq. 10
                below = below + _lag_shift(e[:, i - k], 1)
                above = above + _lag_shift(e[:, i - k], -1)
        val, idx = torch.stack([d[:, i - 1], below, above], dim=-1).min(dim=-1)
        d[:, i] = e[:, i] + val
        choice[:, i] = idx.to(torch.int8)

    rows = torch.arange(N, device=f.device)
    u = torch.zeros(N, n, dtype=torch.long, device=f.device)
    lag = d[:, n - 1].argmin(dim=-1)                                      # eq. 8
    i = torch.full((N,), n - 1, dtype=torch.long, device=f.device)
    u[:, n - 1] = lag
    while bool((i > 0).any()):
        live = i > 0
        c = choice[rows, i.clamp(min=0), lag].long()
        new = lag - (c == _FROM_BELOW).long() + (c == _FROM_ABOVE).long()
        step = torch.where((c != _SAME) & (i >= b), b, 1)
        step = torch.where(live, step, torch.zeros_like(step))
        for k in range(1, b + 1):
            put = live & (k <= step)
            u[rows[put], (i - k)[put]] = new[put]
        i = i - step
        lag = torch.where(live, new, lag)
    return u - L


class _DWTraveltimeFunction(torch.autograd.Function):
    """Per-trace :math:`\\tfrac12\\int\\tau^2 dt` with the adjoint source of
    Ma & Hale (2013, eq. A-7) as gradient."""

    @staticmethod
    def forward(ctx, f, g, L, b, dt):
        u = _warp(f.detach(), g.detach(), L, b)
        tau = u.to(f.dtype) * dt
        ctx.save_for_backward(f, g, u)
        ctx.dt = dt
        return 0.5 * (tau * tau).sum(dim=-1) * dt                         # eq. 8

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad_out):
        f, g, u = ctx.saved_tensors
        dt = ctx.dt
        n = f.shape[-1]
        gd = torch.gradient(g, spacing=dt, dim=-1)[0]                     # p_o dot
        gdd = torch.empty_like(g)
        gdd[:, 1:-1] = (g[:, 2:] - 2.0 * g[:, 1:-1] + g[:, :-2]) / dt ** 2
        gdd[:, 0], gdd[:, -1] = gdd[:, 1], gdd[:, -2]
        j = (torch.arange(n, device=f.device) + u).clamp(0, n - 1)        # t + tau
        gdj, gddj, gj = gd.gather(1, j), gdd.gather(1, j), g.gather(1, j)
        c = gdj * gdj - gddj * (f - gj)                                   # eq. A-6
        tau = u.to(f.dtype) * dt
        safe = torch.where(c == 0, torch.ones_like(c), c)
        A = torch.where(c == 0, torch.zeros_like(c), tau / safe * gdj)    # eqs. A-3, A-7
        return grad_out.unsqueeze(-1) * A * dt, None, None, None, None


class DynamicWarpingTraveltimeLoss(BaseFWILoss):
    r"""Traveltime misfit :math:`\tfrac12\int\tau^2dt` with :math:`\tau`
    from dynamic warping (Ma & Hale 2013, eq. 8; Hale 2013).

    See the module docstring for the formulas, the adjoint source and the
    differences from the paper.

    Parameters
    ----------
    max_lag
        Largest shift searched, in samples: :math:`L`.
    dt
        Sampling interval.  Default 1 (shifts in samples).
    max_strain
        Bound :math:`\sigma_t` on :math:`|\partial\tau/\partial t|`, of the
        form :math:`1/b` with :math:`b` a positive integer (Hale 2013).
        Default 0.5, the value of Ma & Hale (2013).
    reduction, mask
        See :class:`BaseFWILoss`.  ``"mean"`` averages over traces.
    """

    def __init__(
        self,
        max_lag: int,
        dt: float = 1.0,
        max_strain: float = 0.5,
        reduction: str = "mean",
        mask: "torch.Tensor | None" = None,
    ) -> None:
        super().__init__(reduction=reduction, mask=mask)
        if int(max_lag) != max_lag or max_lag < 1:
            raise ValueError(f"max_lag must be an integer >= 1, got {max_lag}")
        if dt <= 0:
            raise ValueError(f"dt must be > 0, got {dt}")
        b = round(1.0 / max_strain) if max_strain > 0 else 0
        if max_strain <= 0 or max_strain > 1 or abs(b * max_strain - 1.0) > 1e-12:
            raise ValueError(
                f"max_strain must be 1/b with b a positive integer, got {max_strain}"
            )
        self.max_lag = int(max_lag)
        self.dt = float(dt)
        self.max_strain = float(max_strain)
        self.b = int(b)

    def forward(self, syn: torch.Tensor, obs: torch.Tensor) -> torch.Tensor:
        s, o, index, ntr = self._live_traces(syn, obs)
        if s.shape[0] == 0:
            return self._reduce_traces(s.sum(dim=-1), index, ntr)
        L = min(self.max_lag, s.shape[-1] - 1)
        per_trace = _DWTraveltimeFunction.apply(s, o, L, self.b, self.dt)
        return self._reduce_traces(per_trace, index, ntr)

    @torch.no_grad()
    def shifts(self, syn: torch.Tensor, obs: torch.Tensor) -> torch.Tensor:
        r"""Time shifts :math:`\tau` in time units, ``(n_traces, nt)``, with
        the traces flattened in the order of
        :func:`sweepx.loss.base.flatten_traces`.  The mask is applied; fully
        masked traces are kept."""
        from .base import flatten_traces

        syn_c, obs_c, _ = self._mute(syn, obs)
        s, _ = flatten_traces(syn_c)
        o, _ = flatten_traces(obs_c)
        L = min(self.max_lag, s.shape[-1] - 1)
        return _warp(s, o, L, self.b).to(s.dtype) * self.dt

    def extra_repr(self) -> str:  # pragma: no cover - cosmetic
        return (f"max_lag={self.max_lag}, dt={self.dt}, max_strain={self.max_strain}, "
                f"reduction={self.reduction!r}")


def dynamic_warping_traveltime_loss(
    syn: torch.Tensor,
    obs: torch.Tensor,
    max_lag: int,
    dt: float = 1.0,
    max_strain: float = 0.5,
    reduction: str = "mean",
) -> torch.Tensor:
    """Functional form of :class:`DynamicWarpingTraveltimeLoss`."""
    return DynamicWarpingTraveltimeLoss(
        max_lag=max_lag, dt=dt, max_strain=max_strain, reduction=reduction
    )(syn, obs)


__all__ = ["DynamicWarpingTraveltimeLoss", "dynamic_warping_traveltime_loss"]
