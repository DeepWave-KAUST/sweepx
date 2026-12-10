"""Sliced Wasserstein misfit of shot gathers in the Radon domain.

Chen & Peter (2018) transform each gather :math:`d(x, t)` with a linear Radon
transform :math:`R` (slant stack), make each slope slice of the transform a
density by exponential scaling,

.. math::

    \\alpha(x, t) = \\frac{e^{cRd(x, t)}}{\\int_0^{T_0} e^{cRd(x, t)}\\,dt}
    \\quad\\text{(Chen \\& Peter 2018, eq. 1)},

scale the observed gather :math:`d_0` in the same way (:math:`\\alpha_0`), and
compare the slices with the one-dimensional quadratic Wasserstein distance,

.. math::

    SW(\\alpha, \\alpha_0) := \\int\\!\\!\\int \\bigl(t - T_x(t)\\bigr)^2
        \\alpha(t, x)\\,dt\\,dx,
    \\qquad
    \\frac{dT_x(t)}{dt}\\,\\alpha_0(x, t) = \\alpha(x, t)
    \\quad\\text{(eqs. 2 and 3)}.

After the transform, :math:`x` is the slope (ray parameter) :math:`p` and
:math:`t` the intercept time :math:`\\tau`.  The linear Radon transform used
here sums along straight lines,

.. math::

    Rd(p, \\tau) = \\sum_r d(x_r, \\tau + p\\,x_r),

with linear interpolation between the time samples and zero outside the
record; :math:`x_r` are the receiver offsets given to the loss.  For each
slope the distance of eq. 2 is evaluated with the quantile formula of
:class:`~sweepx.loss.Wasserstein2Loss`,
:math:`W_2^2 = \\int_0^1 |F^{-1}(z) - G^{-1}(z)|^2 dz` (Engquist et al. 2016,
eq. 13), which equals the integral over :math:`t` of eq. 2 for the monotone
map :math:`T = G^{-1}\\circ F` of eq. 3.

Differences from the paper
--------------------------
* The paper does not specify the Radon transform beyond "the discrete radon
  transform with the linear summation paths", nor the slopes or the
  constant :math:`c`.  The slopes and the offsets are arguments; the time
  axis of each slice is that of the data, :math:`\\tau_n = n\\,\\mathrm{dt}`.
* The value per slope is :math:`\\tfrac12 W_2^2`, as in
  :class:`~sweepx.loss.Wasserstein2Loss`; eq. 2 has no factor
  :math:`\\tfrac12`.  The integral over the slope in eq. 2 is a sum over the
  given slopes, without the slope interval; ``reduction="sum"`` returns it
  and ``"mean"`` divides it by the number of slices (live shots x slopes x
  components).  ``"none"`` returns one value per slice in the order of the
  flattened ``(ns, len(slopes), nc)`` slices.
* The integral of eq. 1 is the sum over the samples, so each slice sums to
  one (a softmax of :math:`cRd` along :math:`\\tau`); this changes only the
  time units of the density, as for the normalisation of
  :class:`~sweepx.loss.Wasserstein2Loss`.
* The quantile integral is evaluated by the midpoint rule at ``n_quantiles``
  points, as in :class:`~sweepx.loss.Wasserstein2Loss`.
* The gradient comes from automatic differentiation through the transform,
  the scaling and the quantile functions, not from the adjoint source of
  eq. 9.
* The mask is applied as a mute before the transform: a muted trace adds
  nothing to the sums of the transform.  A shot whose traces are all masked
  everywhere is left out.  Because every slice mixes all the traces of a
  gather, the value with a masked trace is not the value of the gather
  without that trace.

References
----------
* Chen, F. & Peter, D. (2018). *Constructing misfit function for full
  waveform inversion based on sliced Wasserstein distance.*  80th EAGE
  Conference and Exhibition, We A12 03.  doi:10.3997/2214-4609.201801030
* Engquist, B., Froese, B. D. & Yang, Y. (2016). *Optimal transport for
  seismic full waveform inversion.*  **Commun. Math. Sci.** 14 (8),
  2309-2330.  doi:10.4310/CMS.2016.v14.n8.a9
"""

from __future__ import annotations

import math
from typing import Sequence

import torch

from .base import BaseFWILoss, to_canonical
from .w2 import _inverse_cdf


class SlicedWassersteinLoss(BaseFWILoss):
    """Sliced Wasserstein misfit of linear Radon transforms (Chen & Peter
    2018, eqs. 1-3).

    See the module docstring for the formulas and the differences from the
    paper.

    Parameters
    ----------
    offsets : sequence of float, or array of shape (ns, nr)
        Receiver offsets :math:`x_r`, one per receiver, shared by all shots,
        or one row per shot.  Required.
    slopes : sequence of float
        Slopes :math:`p` of the Radon transform, in units of ``dt`` per unit
        of ``offsets``.  Required.  They should cover the moveouts of the
        events of both gathers; an event whose moveout lies outside them is
        not stacked coherently.
    dt : float
        Sampling interval.  Required; the result is in squared time units.
    c : float
        Constant of the exponential scaling of eq. 1, in inverse data units
        (default 1).
    n_quantiles : int
        Number of midpoints in :math:`z` for the quantile integral.
    reduction, mask
        See :class:`BaseFWILoss` and the module docstring.
    """

    def __init__(
        self,
        offsets,
        slopes: Sequence[float],
        *,
        dt: float,
        c: float = 1.0,
        n_quantiles: int = 256,
        reduction: str = "mean",
        mask: "torch.Tensor | None" = None,
    ) -> None:
        super().__init__(reduction=reduction, mask=mask)
        off = torch.as_tensor(offsets, dtype=torch.float64)
        if off.dim() not in (1, 2) or off.numel() == 0:
            raise ValueError("offsets must be a non-empty 1-D sequence or an (ns, nr) array")
        p = torch.as_tensor(slopes, dtype=torch.float64).reshape(-1)
        if p.numel() == 0:
            raise ValueError("slopes must hold at least one value")
        if not (bool(torch.isfinite(off).all()) and bool(torch.isfinite(p).all())):
            raise ValueError("offsets and slopes must be finite")
        if not dt > 0:
            raise ValueError(f"dt must be > 0, got {dt}")
        if not (math.isfinite(c) and c != 0):
            raise ValueError(f"c must be finite and non-zero, got {c}")
        if n_quantiles < 4:
            raise ValueError(f"n_quantiles must be >= 4, got {n_quantiles}")
        self.register_buffer("offsets", off, persistent=False)
        self.register_buffer("slopes", p, persistent=False)
        self.dt = float(dt)
        self.c = float(c)
        self.n_quantiles = int(n_quantiles)

    def _offsets_for(self, ns: int, nr: int, device) -> torch.Tensor:
        off = self.offsets.to(device)
        if off.dim() == 1:
            if off.shape[0] != nr:
                raise ValueError(f"offsets has {off.shape[0]} entries for {nr} receivers")
            return off.expand(ns, nr)
        if tuple(off.shape) != (ns, nr):
            raise ValueError(f"offsets has shape {tuple(off.shape)} for {ns} shots "
                             f"and {nr} receivers")
        return off

    def radon(self, x: torch.Tensor) -> torch.Tensor:
        """Linear Radon transform :math:`Rd(p, \\tau)` of data in any accepted
        layout.

        Returns ``(ns, len(slopes), nt, nc)``.
        """
        x_c, _ = to_canonical(x)
        return self._radon(x_c)

    def _radon(self, x: torch.Tensor) -> torch.Tensor:
        ns, nt, nr, nc = x.shape
        off = self._offsets_for(ns, nr, x.device)
        n = torch.arange(nt, device=x.device, dtype=torch.float64)
        # One zero sample at index nt stands for every time outside the record.
        xp = torch.cat([x, x.new_zeros(ns, 1, nr, nc)], dim=1)
        out = []
        for p in self.slopes.tolist():
            pos = n[None, :, None] + (p / self.dt) * off[:, None, :]        # (ns, nt, nr)
            i0 = torch.floor(pos)
            w = (pos - i0).to(x.dtype)[..., None]
            i0 = i0.long()
            i1 = i0 + 1
            i0 = i0.masked_fill((i0 < 0) | (i0 >= nt), nt)
            i1 = i1.masked_fill((i1 < 0) | (i1 >= nt), nt)
            g0 = torch.gather(xp, 1, i0[..., None].expand(ns, nt, nr, nc))
            g1 = torch.gather(xp, 1, i1[..., None].expand(ns, nt, nr, nc))
            out.append(((1 - w) * g0 + w * g1).sum(dim=2))                   # (ns, nt, nc)
        return torch.stack(out, dim=1)                                       # (ns, np, nt, nc)

    def _half_w2_squared(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        """:math:`\\tfrac12 W_2^2` per row of two ``(M, nt)`` densities summing to one."""
        z = (torch.arange(self.n_quantiles, device=a.device, dtype=a.dtype) + 0.5) \
            / self.n_quantiles
        ta = _inverse_cdf(torch.cumsum(a, dim=-1), self.dt, z)
        tb = _inverse_cdf(torch.cumsum(b, dim=-1), self.dt, z)
        return 0.5 * ((ta - tb) ** 2).mean(dim=-1)

    def forward(self, syn: torch.Tensor, obs: torch.Tensor) -> torch.Tensor:
        syn_c, obs_c, keep = self._mute(syn, obs)
        ns, nt, nr, nc = syn_c.shape
        n_p = self.slopes.shape[0]
        # eq. 1: exponential scaling of each slope slice, normalised to unit sum.
        a = torch.softmax(self.c * self._radon(syn_c), dim=2)
        b = torch.softmax(self.c * self._radon(obs_c), dim=2)
        rows_a = a.permute(0, 1, 3, 2).reshape(-1, nt)
        rows_b = b.permute(0, 1, 3, 2).reshape(-1, nt)
        per_slice = self._half_w2_squared(rows_a, rows_b).reshape(ns, n_p, nc)   # eq. 2

        if keep is not None:
            live = keep.any(dim=1)[:, None, :].expand(ns, n_p, nc)
            per_slice = torch.where(live, per_slice, torch.zeros_like(per_slice))
            if self.reduction == "mean":
                return per_slice.sum() / live.sum().clamp_min(1)
        if self.reduction == "mean":
            return per_slice.mean()
        if self.reduction == "sum":
            return per_slice.sum()
        return per_slice.reshape(-1)


def sliced_wasserstein_loss(syn, obs, **kw) -> torch.Tensor:
    """Functional form of :class:`SlicedWassersteinLoss`."""
    return SlicedWassersteinLoss(**kw)(syn, obs)


__all__ = ["SlicedWassersteinLoss", "sliced_wasserstein_loss"]
