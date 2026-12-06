"""Trace-by-trace quadratic Wasserstein (W2) misfit from the 1-D quantile formula.

The quadratic Wasserstein distance between two densities :math:`f, g` is

.. math::

    W_2^2(f, g) = \\inf_{T \\in \\mathcal M} \\int |x - T(x)|^2 f(x)\\,\\mathrm dx
    \\quad\\text{(Engquist \\& Froese 2014, eq. 1.1; Yang et al. 2018, eq. 7)}.

In one dimension, with cumulative distribution functions :math:`F, G`,

.. math::

    W_2^2(f, g) = \\int_0^1 \\bigl|F^{-1}(z) - G^{-1}(z)\\bigr|^2\\,\\mathrm dz
    \\quad\\text{(Engquist et al. 2016, eq. 13)},

which Yang et al. (2018) write on the time axis as

.. math::

    W_2^2(f, g) = \\int_0^{T_0} \\bigl|t - G^{-1}(F(t))\\bigr|^2 f(t)\\,\\mathrm dt
    \\quad\\text{(eq. 29)}.

Signed traces are made positive and scaled to unit mass,

.. math::

    P(f) = \\frac{f + c}{\\langle f + c \\rangle}
    \\quad\\text{(Yang et al. 2018, eq. 27)},

and the misfit is accumulated trace by trace,
:math:`d(f, g) = \\sum_r W_2^2(f(x_r, \\cdot), g(x_r, \\cdot))`
(Yang et al. 2018, eq. 28).

Differences from the paper
--------------------------
* The value per trace is :math:`\\tfrac12 W_2^2`.  The three papers have no
  factor :math:`\\tfrac12`.
* The integral of Engquist et al. (2016), eq. 13, is evaluated by the
  midpoint rule at ``n_quantiles`` points :math:`z_m = (m + \\tfrac12)/M`
  (default 256, independent of the trace length).  Yang et al. (2018),
  eq. 30, instead sum eq. 29 over the time samples with weights :math:`f`.
  The two are discretisations of the same integral and differ at finite
  :math:`n_t`.
* :math:`F` is the cumulative sum of the normalised trace, so
  :math:`F(t_0) = p_0`.  The quantile function is found by a sorted search
  and linear interpolation between neighbouring samples, as described in
  Yang et al. (2018), section 3.2.1.  For :math:`z < F(t_0)` the first
  interval is extrapolated, which gives times before :math:`t_0`.
* Yang et al. (2018) choose :math:`c \\approx 1.1\\,|g_{\\min}|` and keep it
  fixed during the inversion.  With ``c=None`` the constant is
  :math:`\\max(|d_\\mathrm{syn}|, |d_\\mathrm{obs}|) + 10^{-6}` over all live
  traces of the call; it depends on the synthetic data and stays in the
  autograd graph.  Pass ``c`` to keep it fixed.
* ``positive="square"``, ``"abs"`` and ``"exp"`` are further options.  Yang
  et al. (2018), section 3.1, discuss squaring and note that the linear
  normalisation of eq. 27 is not convex with respect to time shifts.  The
  separate comparison of positive and negative parts of Engquist & Froese
  (2014), section 2.1, is not implemented.
* The gradient comes from automatic differentiation through the
  interpolated quantile functions, not from the adjoint source of Yang et al.
  (2018), eq. 33.
* The mask is applied as a mute and fully masked traces are skipped.
  ``reduction="mean"`` averages over the live traces; eq. 28 is a sum.

Equation numbers follow the arXiv versions (arXiv:1311.4581, arXiv:1602.01540,
arXiv:1612.05075).

References
----------
* Engquist, B. & Froese, B. D. (2014). *Application of the Wasserstein
  metric to seismic signals.*  **Commun. Math. Sci.** 12 (5), 979-988.
  doi:10.4310/CMS.2014.v12.n5.a7
* Engquist, B., Froese, B. D. & Yang, Y. (2016). *Optimal transport for
  seismic full waveform inversion.*  **Commun. Math. Sci.** 14 (8), 2309-2330.
  doi:10.4310/CMS.2016.v14.n8.a9
* Yang, Y., Engquist, B., Sun, J. & Hamfeldt, B. F. (2018). *Application
  of optimal transport and the quadratic Wasserstein metric to
  full-waveform inversion.*  **Geophysics** 83 (1), R43-R62.
  doi:10.1190/geo2016-0663.1
"""

from __future__ import annotations

import torch

from ._utils import normalize_density, positive_transform
from .base import BaseFWILoss


def _inverse_cdf(F: torch.Tensor, dt: float, z: torch.Tensor) -> torch.Tensor:
    """Inverse CDF (quantile function) by linear interpolation.

    F has shape ``(N, nt)`` and is monotonically non-decreasing along the
    last axis with :math:`F[:, 0]=p_0 \\ge 0` and :math:`F[:, -1] \\le 1`
    (in practice =1 after normalisation).  ``z`` has shape ``(M,)``.

    Returns ``(N, M)`` with the times :math:`t(z)` at which
    :math:`F(t) = z`.
    """
    N, nt = F.shape
    M = z.shape[0]
    # times associated with each F-sample
    t = torch.arange(nt, device=F.device, dtype=F.dtype) * dt  # (nt,)

    # For each (n, m), find the index k such that F[n, k] <= z[m] < F[n, k+1]
    # then linearly interpolate t between t[k] and t[k+1].
    # We use torch.searchsorted on each row.  searchsorted returns the
    # first index where z could be inserted while keeping F sorted, which
    # is what we want (right-most index k+1 such that F[k] <= z).
    idx = torch.searchsorted(F.contiguous(), z.expand(N, M).contiguous(), right=True)
    idx = idx.clamp(min=1, max=nt - 1)
    idx_low = idx - 1
    idx_high = idx

    # Gather F and t along the time axis.
    F_low = torch.gather(F, 1, idx_low)
    F_high = torch.gather(F, 1, idx_high)
    t_low = t[idx_low]
    t_high = t[idx_high]
    # Avoid divide-by-zero where the CDF is flat.
    denom = (F_high - F_low).clamp_min(1e-30)
    frac = (z.expand(N, M) - F_low) / denom
    return t_low + frac * (t_high - t_low)


class Wasserstein2Loss(BaseFWILoss):
    """Trace-by-trace :math:`\\tfrac12 W_2^2` from the quantile formula
    (Engquist et al. 2016, eq. 13) on positive, normalised traces
    (Yang et al. 2018, eq. 27).

    Parameters
    ----------
    positive : {"linear", "square", "abs", "exp"}
        Positive transform applied to each trace before normalisation.
    c : float, optional
        Constant of the ``"linear"`` transform.  ``None`` takes the largest
        absolute amplitude of the synthetic and observed live traces of the
        call, plus ``1e-6``; this value stays in the autograd graph.
    dt : float
        Sampling interval; the result is in squared time units.
    n_quantiles : int
        Number of midpoints in :math:`z` used for the integral of eq. 13.
    reduction, mask
        See :class:`BaseFWILoss`.  The mask is applied as a mute; traces that
        are masked everywhere are skipped.
    """

    def __init__(
        self,
        positive: str = "linear",
        c: "float | None" = None,
        dt: float = 1.0,
        n_quantiles: int = 256,
        reduction: str = "mean",
        mask: "torch.Tensor | None" = None,
    ) -> None:
        super().__init__(reduction=reduction, mask=mask)
        if positive not in ("square", "abs", "linear", "exp"):
            raise ValueError(f"unknown positive='{positive}'")
        if dt <= 0:
            raise ValueError(f"dt must be > 0, got {dt}")
        if n_quantiles < 4:
            raise ValueError(f"n_quantiles must be >= 4, got {n_quantiles}")
        self.positive = positive
        self.c = float(c) if c is not None else None
        self.dt = float(dt)
        self.n_quantiles = int(n_quantiles)

    def forward(self, syn: torch.Tensor, obs: torch.Tensor) -> torch.Tensor:
        s, o, _index, _ntr = self._live_traces(syn, obs)
        if s.shape[0] == 0:
            return self._reduce_traces(s.sum(dim=-1), _index, _ntr)

        c_param = self.c
        if self.positive == "linear" and c_param is None:
            # Kept in the graph: the constant depends on the synthetic.
            c_param = torch.max(s.abs().max(), o.abs().max()) + 1e-6
        # Yang et al. 2018, eq. 27 when positive="linear": (f + c) / <f + c>.
        fs = positive_transform(s, method=self.positive, c=c_param)
        fo = positive_transform(o, method=self.positive, c=c_param)
        ps = normalize_density(fs, dim=-1)
        po = normalize_density(fo, dim=-1)

        Fs = torch.cumsum(ps, dim=-1)
        Fo = torch.cumsum(po, dim=-1)
        # Engquist et al. 2016, eq. 13: integral over z in (0, 1) by the
        # midpoint rule at z_m = (m + 1/2) / M.
        z = (torch.arange(self.n_quantiles, device=s.device, dtype=s.dtype) + 0.5) / self.n_quantiles
        ts = _inverse_cdf(Fs, self.dt, z)
        to_ = _inverse_cdf(Fo, self.dt, z)
        d2 = (ts - to_) ** 2                         # (N, M), integrand of eq. 13
        per_trace = d2.mean(dim=-1)                  # midpoint rule over z
        per_trace = 0.5 * per_trace                  # 1/2 W2^2 (the papers have no 1/2)

        return self._reduce_traces(per_trace, _index, _ntr)


def w2_loss(
    syn: torch.Tensor,
    obs: torch.Tensor,
    positive: str = "linear",
    c: "float | None" = None,
    dt: float = 1.0,
    n_quantiles: int = 256,
    reduction: str = "mean",
) -> torch.Tensor:
    """Functional form of :class:`Wasserstein2Loss`."""
    return Wasserstein2Loss(
        positive=positive, c=c, dt=dt, n_quantiles=n_quantiles, reduction=reduction
    )(syn, obs)


__all__ = ["Wasserstein2Loss", "w2_loss"]
