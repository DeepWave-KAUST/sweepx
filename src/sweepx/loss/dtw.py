r"""Dynamic time warping misfit of Sakoe & Chiba (1978).

The time-normalised distance between two sequences :math:`a_1,\dots,a_I` and
:math:`b_1,\dots,b_J` is

.. math::

    D(a, b) = \frac{1}{N}\min_F \sum_{k=1}^{K} d(c(k))\,w(k),
    \qquad N = I + J
    \quad\text{(Sakoe \& Chiba 1978, eqs. 5, 11 and 13)},

where the warping function :math:`F = c(1),\dots,c(K)`,
:math:`c(k) = (i(k), j(k))`, is monotonic and continuous (eq. 6), starts at
:math:`(1, 1)` and ends at :math:`(I, J)` (eq. 7),
:math:`d(i, j) = \|a_i - b_j\|` (eq. 3) and the weights are those of the
symmetric form,

.. math::

    w(k) = \bigl(i(k) - i(k-1)\bigr) + \bigl(j(k) - j(k-1)\bigr)
    \quad\text{(eq. 12)}.

:math:`D` is computed with the DP-equation of the symmetric form for the
slope constraint :math:`P` (table I).  For :math:`P = 0`

.. math::

    g(1,1) = 2d(1,1),\qquad
    g(i,j) = \min\begin{bmatrix} g(i,j-1) + d(i,j)\\
                                 g(i-1,j-1) + 2d(i,j)\\
                                 g(i-1,j) + d(i,j)\end{bmatrix}
    \quad\text{(eqs. 19 and 20)},

and :math:`D = g(I, J)/N` (eq. 22).  For :math:`P = 1`, the condition the
paper finds optimal (section IV-B),

.. math::

    g(i,j) = \min\begin{bmatrix} g(i-1,j-2) + 2d(i,j-1) + d(i,j)\\
                                 g(i-1,j-1) + 2d(i,j)\\
                                 g(i-2,j-1) + 2d(i-1,j) + d(i,j)\end{bmatrix}
    \quad\text{(table I)},

so that the path cannot step twice in a row along one axis.  The adjustment
window restricts :math:`g` to :math:`j - r \le i \le j + r` (eqs. 8 and 21).

The minimising path is fixed between changes of path, where :math:`D` is
linear in :math:`d`.  The gradient is therefore that of
:math:`\frac1N\sum_k w(k)\,d(c(k))` along the minimising path:
:math:`\partial D/\partial a_i = \frac1N\sum_{k:\,i(k)=i} w(k)\,
\partial d(i, j(k))/\partial a_i`.  :math:`D` is continuous but not
differentiable where two paths have the same cost, and with ``cost="abs"``
where :math:`a_i = b_j`; there the gradient is that of one of the paths.

Differences from the paper
--------------------------
* The traces are sequences of scalars, so the norm of eq. 3 is the absolute
  value (``cost="abs"``, default).  ``cost="squared"`` uses
  :math:`(a_i - b_j)^2`, the cost of Hale (2013, eq. 1) and of
  :class:`~sweepx.loss.SoftDTWLoss`.
* Only the symmetric form is implemented; the paper finds it better than
  the asymmetric form (section IV-B).
* The two traces have the same length, :math:`I = J = n_t` and
  :math:`N = 2n_t`.
* Where two branches of the DP-equation have the same value, the first one
  listed in table I is taken.
* ``mask`` is applied as a mute; traces that are masked everywhere are left
  out of the reduction.

References
----------
* Sakoe, H. & Chiba, S. (1978). Dynamic programming algorithm optimization
  for spoken word recognition.  IEEE Transactions on Acoustics, Speech, and
  Signal Processing, 26(1), 43-49.  doi:10.1109/TASSP.1978.1163055
* Hale, D. (2013). Dynamic warping of seismic images.  Geophysics, 78(2),
  S105-S115.  doi:10.1190/geo2012-0327.1
"""
from __future__ import annotations

from typing import Dict, List, Tuple

import torch

from .base import BaseFWILoss

# Symmetric DP-equations of Sakoe & Chiba (1978), table I.  Each branch is
# ((di, dj), [((a, b), w), ...]): g(i - di, j - dj) + sum of w * d(i - a, j - b).
_Branch = Tuple[Tuple[int, int], List[Tuple[Tuple[int, int], int]]]
_SYMMETRIC: Dict[float, List[_Branch]] = {
    0.0: [((0, 1), [((0, 0), 1)]),
          ((1, 1), [((0, 0), 2)]),
          ((1, 0), [((0, 0), 1)])],
    0.5: [((1, 3), [((0, 2), 2), ((0, 1), 1), ((0, 0), 1)]),
          ((1, 2), [((0, 1), 2), ((0, 0), 1)]),
          ((1, 1), [((0, 0), 2)]),
          ((2, 1), [((1, 0), 2), ((0, 0), 1)]),
          ((3, 1), [((2, 0), 2), ((1, 0), 1), ((0, 0), 1)])],
    1.0: [((1, 2), [((0, 1), 2), ((0, 0), 1)]),
          ((1, 1), [((0, 0), 2)]),
          ((2, 1), [((1, 0), 2), ((0, 0), 1)])],
    2.0: [((2, 3), [((1, 2), 2), ((0, 1), 2), ((0, 0), 1)]),
          ((1, 1), [((0, 0), 2)]),
          ((3, 2), [((2, 1), 2), ((1, 0), 2), ((0, 0), 1)])],
}
_COSTS = ("abs", "squared")


def _shift(x: torch.Tensor, a: int, fill: float) -> torch.Tensor:
    """``y[..., i] = x[..., i - a]``, filled with ``fill`` where ``i < a``."""
    if a == 0:
        return x
    pad = x.new_full(x.shape[:-1] + (a,), fill)
    return torch.cat([pad, x[..., :-a]], dim=-1)


def _unshift(x: torch.Tensor, a: int) -> torch.Tensor:
    """``y[..., i] = x[..., i + a]``, zero where ``i + a`` is past the end."""
    if a == 0:
        return x
    pad = x.new_zeros(x.shape[:-1] + (a,))
    return torch.cat([x[..., a:], pad], dim=-1)


def _cells(k: int, n: int, m: int, device: torch.device):
    """Positions ``i = 0..n`` on the anti-diagonal ``i + j = k`` and the mask
    of those inside the ``n x m`` matrix (1-based)."""
    i = torch.arange(n + 1, device=device)
    j = k - i
    return i, j, (i >= 1) & (j >= 1) & (j <= m)


def _dtw_table(d: torch.Tensor, branches: List[_Branch], band: "int | None"):
    """Forward DP over the anti-diagonals ``k = i + j``.

    Returns ``g(I, J)`` ``(N,)`` and the index of the branch taken in each
    cell, one ``(N, n + 1)`` int8 tensor per anti-diagonal (position ``i``).
    """
    N, n, m = d.shape
    inf = float("inf")
    span = max(di + dj for (di, dj), _ in branches)
    G: Dict[int, torch.Tensor] = {}
    C: Dict[int, torch.Tensor] = {}
    choice: Dict[int, torch.Tensor] = {}
    empty = d.new_full((N, n + 1), inf)
    for k in range(2, n + m + 1):
        i, j, inside = _cells(k, n, m, d.device)
        c = d.new_full((N, n + 1), inf)
        c[:, inside] = d[:, i[inside] - 1, j[inside] - 1]
        C[k] = c
        live = inside if band is None else inside & ((i - j).abs() <= band)
        if k == 2:
            g = empty.clone()
            g[:, 1] = 2.0 * c[:, 1]                       # eq. 19
            G[k] = g
            choice[k] = torch.zeros(N, n + 1, dtype=torch.int8, device=d.device)
        else:
            cands = []
            for (di, dj), terms in branches:
                val = _shift(G.get(k - di - dj, empty), di, inf)
                for (a, b), w in terms:
                    val = val + w * _shift(C.get(k - a - b, empty), a, inf)
                cands.append(val)
            val, idx = torch.stack(cands, dim=-1).min(dim=-1)
            G[k] = torch.where(live, val, empty)
            choice[k] = idx.to(torch.int8)
        for old in [key for key in G if key < k - span]:
            del G[old], C[old]
    return G[n + m][:, n], choice


def _dtw_weights(
    choice: Dict[int, torch.Tensor], branches: List[_Branch], N: int, n: int, m: int,
    device: torch.device, dtype: torch.dtype,
) -> torch.Tensor:
    """Weight of each ``d(i, j)`` in ``g(I, J)`` along the minimising path,
    ``(N, n, m)``, by following the branches taken back from ``(I, J)``."""
    W = torch.zeros(N, n, m, device=device, dtype=dtype)
    occ: Dict[int, torch.Tensor] = {n + m: torch.zeros(N, n + 1, device=device, dtype=dtype)}
    occ[n + m][:, n] = 1.0
    acc: Dict[int, torch.Tensor] = {}

    def add(store, k, val):
        store[k] = store[k] + val if k in store else val

    def flush(k):
        if k in acc:
            i, j, inside = _cells(k, n, m, device)
            W[:, i[inside] - 1, j[inside] - 1] += acc.pop(k)[:, inside]

    for k in range(n + m, 1, -1):
        o = occ.pop(k, None)
        if o is not None:
            if k == 2:
                add(acc, 2, 2.0 * o * (torch.arange(n + 1, device=device) == 1))   # eq. 19
            else:
                for p, ((di, dj), terms) in enumerate(branches):
                    sel = o * (choice[k] == p)
                    add(occ, k - di - dj, _unshift(sel, di))
                    for (a, b), w in terms:
                        add(acc, k - a - b, w * _unshift(sel, a))
        flush(k + 4)
    for k in list(acc):
        flush(k)
    return W


class _DTWFunction(torch.autograd.Function):
    """``g(I, J)`` with the gradient along the minimising path."""

    @staticmethod
    def forward(ctx, d, branches, band):
        g, choice = _dtw_table(d, branches, band)
        ctx.choice, ctx.branches, ctx.shape = choice, branches, d.shape
        ctx.device, ctx.dtype = d.device, d.dtype
        return g

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad_out):
        N, n, m = ctx.shape
        W = _dtw_weights(ctx.choice, ctx.branches, N, n, m, ctx.device, ctx.dtype)
        return grad_out.reshape(-1, 1, 1) * W, None, None


class DTWLoss(BaseFWILoss):
    r"""Time-normalised DTW distance of Sakoe & Chiba (1978), symmetric form.

    :math:`D = g(I, J)/(I + J)` with the DP-equation of table I for the slope
    constraint ``slope``.  See the module docstring for the formulas and the
    differences from the paper.

    Parameters
    ----------
    slope
        Slope constraint :math:`P` of table I: 0, 0.5, 1 or 2.  Default 1,
        the condition the paper finds optimal.  With :math:`P = 0` there is
        no slope constraint (eqs. 19-22).
    band
        Window length :math:`r` of the adjustment window (eq. 21), in
        samples.  ``None`` (default): no window.
    cost
        ``"abs"`` (default): :math:`d(i,j) = |a_i - b_j|` (eq. 3).
        ``"squared"``: :math:`(a_i - b_j)^2`.
    reduction, mask
        See :class:`BaseFWILoss`.  ``"mean"`` averages over traces.
    """

    def __init__(
        self,
        slope: float = 1.0,
        band: "int | None" = None,
        cost: str = "abs",
        reduction: str = "mean",
        mask: "torch.Tensor | None" = None,
    ) -> None:
        super().__init__(reduction=reduction, mask=mask)
        if float(slope) not in _SYMMETRIC:
            raise ValueError(f"slope must be one of {sorted(_SYMMETRIC)}, got {slope}")
        if band is not None and (int(band) != band or band < 0):
            raise ValueError(f"band must be an integer >= 0 or None, got {band}")
        if cost not in _COSTS:
            raise ValueError(f"cost must be one of {_COSTS}, got {cost!r}")
        self.slope = float(slope)
        self.band = int(band) if band is not None else None
        self.cost = cost

    def forward(self, syn: torch.Tensor, obs: torch.Tensor) -> torch.Tensor:
        s, o, index, ntr = self._live_traces(syn, obs)
        if s.shape[0] == 0:
            return self._reduce_traces(s.sum(dim=-1), index, ntr)
        nt = s.shape[-1]
        diff = s.unsqueeze(-1) - o.unsqueeze(-2)                 # a_i - b_j
        d = diff.abs() if self.cost == "abs" else diff * diff    # eq. 3
        g = _DTWFunction.apply(d, _SYMMETRIC[self.slope], self.band)
        per_trace = g / (2 * nt)                                 # eq. 22, N = I + J
        return self._reduce_traces(per_trace, index, ntr)

    def extra_repr(self) -> str:  # pragma: no cover - cosmetic
        return (f"slope={self.slope}, band={self.band}, cost={self.cost!r}, "
                f"reduction={self.reduction!r}")


def dtw_loss(
    syn: torch.Tensor,
    obs: torch.Tensor,
    slope: float = 1.0,
    band: "int | None" = None,
    cost: str = "abs",
    reduction: str = "mean",
) -> torch.Tensor:
    """Functional form of :class:`DTWLoss`."""
    return DTWLoss(slope=slope, band=band, cost=cost, reduction=reduction)(syn, obs)


__all__ = ["DTWLoss", "dtw_loss"]
