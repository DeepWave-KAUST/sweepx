r"""Adaptive matching filter (AMF) misfit, Zhu & Fomel (2016).

For a predicted trace :math:`p(t)` and an observed trace :math:`d(t)` the
non-stationary matching filter :math:`f(\gamma, t)` over the stretching
variable :math:`\gamma` solves

.. math::

    \min_f \Bigl\|\sum_\gamma d_\gamma(t)\,f(\gamma, t) - p(t)\Bigr\|^2
    \quad\text{(Zhu \& Fomel 2016, eq. 2)},

where :math:`d_\gamma` is the observed trace stretched by :math:`\gamma`,
with shaping regularisation,

.. math::

    f = \bigl[S(D^TD - \lambda^2 I) + \lambda^2 I\bigr]^{-1} S D^T p
      = H\bigl[H^T(D^TD - \lambda^2 I)H + \lambda^2 I\bigr]^{-1} H^T D^T p
    \quad\text{(eqs. 3-4)},

where :math:`D` is the data matrix made of :math:`d_\gamma`, i.e.
:math:`(Df)(t) = \sum_\gamma d_\gamma(t) f(\gamma, t)`, and :math:`S = HH^T`
is triangle smoothing.  Equation 4 is solved by conjugate gradients.  The
misfit penalises the energy of the filter away from :math:`\gamma = 1`,

.. math::

    J = \frac12\,\frac{\iint [f(\gamma, t)(\gamma - 1)]^2\,d\gamma\,dt}
                      {\iint f(\gamma, t)^2\,d\gamma\,dt}
      = \frac12\,\frac{\|w f\|^2}{\|f\|^2}, \quad w = \gamma - 1
    \quad\text{(eqs. 5-6)},

and its adjoint source is

.. math::

    \frac{\partial J}{\partial p} = \Bigl(\frac{\partial f}{\partial p}\Bigr)^T
        \frac{w^T w f - 2 J f}{f^T f}, \qquad
    \Bigl(\frac{\partial f}{\partial p}\Bigr)^T
        = DH\bigl[H^T(D^TD - \lambda^2 I)H + \lambda^2 I\bigr]^{-1}H^T
    \quad\text{(eqs. 7-8)}.

Implementation
--------------
The filter is computed the way the program used for the paper's figures
computes it (Madagascar ``sflpf``, called from the authors' scripts in
``book/tccs/amf``):

* :math:`\gamma` takes ``n_gamma`` equally spaced values from ``gamma_min``
  to ``gamma_max``, and :math:`d_\gamma(t) = d(t/\gamma)`, the observed trace
  at time :math:`t/\gamma` (``t`` measured from time zero, the first sample
  at ``t0``), by linear interpolation, zero after the end of the trace.
* :math:`H` is triangle smoothing of radius ``radius`` samples along
  :math:`t` and ``radius_gamma`` samples along :math:`\gamma` (even
  reflection at the ends, so :math:`H` is symmetric).  The default is no
  smoothing, :math:`H = I`, as in the authors' script for the paper's
  Figure 4.
* :math:`\lambda^2` is the mean of :math:`d_\gamma(t)^2` over the samples
  of :math:`(\gamma, t)`.
* With :math:`M = \lambda^2(I - H^2) + HD^TDH`, eq. 4 is
  :math:`f = Hx` with :math:`Mx = HD^Tp`.  :math:`x` is the conjugate-gradient
  iterate started from zero after at most ``n_iter`` iterations; the
  iterations of a trace stop earlier when the squared norm of the residual
  :math:`\|HD^Tp - Mx_k\|^2` falls below ``tol`` times its value at
  :math:`x_0 = 0` or below ``tol`` times its value at the previous iterate.
  This early stopping is part of the misfit: :math:`J` of the converged
  solution of eq. 4 has a different shape (see below).
* Without smoothing, :math:`M = D^TD` and every conjugate-gradient vector is
  :math:`D^T` applied to a trace, so the iterations run on traces of ``nt``
  samples with the diagonal :math:`a(t) = \sum_\gamma d_\gamma(t)^2`; the
  filter is :math:`f(\gamma, t) = d_\gamma(t)\,\xi(t)` and is not formed to
  evaluate eq. 6.  The iterates are those of the full system.
* The sums in eq. 6 run over the samples of :math:`(\gamma, t)`.
* ``gradient="exact"`` (default) differentiates through the iterations, so
  it is the derivative of the returned value.  It keeps every iterate for
  the backward pass: a few traces per iteration without smoothing, about
  six arrays of the filter's size per iteration with smoothing.
  ``gradient="paper"`` is eqs. 7-8 with :math:`M^{-1}` applied by the same
  early-stopped conjugate gradients, i.e. the derivative of the converged
  filter.  It needs smoothing (without it, :math:`M = D^TD` is singular) and
  is not the derivative of the returned value, because the early-stopped
  filter is not linear in :math:`p`.

Accuracy
--------
* :math:`J` is piecewise smooth in the prediction: where a perturbation
  moves the stop of a trace by one iteration, :math:`J` jumps (by about
  :math:`10^{-4} J` in the tests).
* Once the iterations approach the number of time samples that carry
  signal, the iterates are dominated by rounding and so are :math:`J` and its
  gradient.  The stopping rule reaches this on short traces (19 iterations on
  traces of 48 samples).  On the 700-sample traces of the paper's Figure 4
  with its :math:`\gamma` from 0.7 to 1.3 it stops after 6 to 177 iterations
  and single and double precision agree to :math:`4 \times 10^{-7}`; with
  :math:`\gamma` from 0.9 to 1.1, where the larger shifts of the figure are
  out of reach and the iterations run to ``n_iter``, to
  :math:`3 \times 10^{-4}`.
* With smoothing, :math:`M` is ill conditioned and the rounding errors grow
  much faster: on the Figure 4 traces single and double precision differ by
  up to 5 % (radius 5 along time) and 10 % (radius 5 in both directions),
  and eqs. 7-8 are almost orthogonal to the derivative of the value
  (cosine 0.03 to 0.35 with radius 5 along time).

Differences from the paper
--------------------------
* Stretch: eq. 2 is written with :math:`d(\gamma t)`; the authors' scripts
  stretch with ``sfiwarp warp=gamma*t``, which returns :math:`d(t/\gamma)`.
  The latter is used.  The weight in eq. 6 is :math:`\gamma - 1` in both.
* :math:`\lambda`: the paper takes :math:`\lambda = \|d\|_2` (after eq. 3).
  ``sflpf`` divides the stretched data and the prediction by the root mean
  square of the stretched data and runs the shaping solver with
  :math:`\lambda = 1`, which gives the same iterates as :math:`\lambda^2`
  equal to the mean of :math:`d_\gamma(t)^2` without the division.  The
  latter is used.  Without smoothing :math:`\lambda` drops out.
* Iterations: the paper says only that conjugate gradients converge in a
  small number of iterations.  ``sflpf`` runs at most ``niter`` iterations
  (default 100; the authors' scripts use 100 to 500) and stops with the
  rule above with ``tol = 1e-6``; the defaults follow.  Solved to
  convergence instead, eq. 4 does not reproduce the paper's Figure 4: the
  exact solution continues the filter smoothly into the times and
  :math:`\gamma` where the observed data are weak and spreads its energy over
  all :math:`\gamma`.  Early stopping leaves these parts small.
* Smoothing: the paper uses triangle smoothing "in both directions" with a
  length of five grid points in its inversion example, but its Figure 4 is
  computed without smoothing, and ``sflpf`` smooths the filter of one trace
  along time only.  The default is no smoothing, which reproduces Figure 4
  and keeps :math:`J` stable (see Accuracy); with five points in both
  directions the misfit curve of Figure 4 has its minimum away from zero
  shift.
* Gradient: the default is the derivative of the returned value, not
  eqs. 7-8 (see above).
* :math:`\gamma`: the paper does not give the number of values; the default
  51 has the spacing 0.004 of the paper's Figure 2, and the range 0.9 to 1.1
  is that of the inversion example.
* The stretch is interpolated linearly; the paper does not say how.
* :math:`J` is set to 0 for a trace whose filter is zero (eq. 5 is
  :math:`0/0`), e.g. a synthetic trace of zeros; its gradient is zero.
* No gradient is returned for the observed data.
* ``reduction="mean"`` (default) averages the per-trace values; ``mask`` is
  applied as a mute to both traces before the filter is computed; traces
  that are masked everywhere are left out.

Cost: stretching the observed data and the sums over :math:`\gamma` in eq. 6
touch ``n_gamma`` times as many samples as the data, once.  Without
smoothing each iteration costs a few operations per data sample; with
smoothing each iteration applies the triangle smoother three times to arrays
of the filter's size.

References
----------
* Zhu, H. & Fomel, S. (2016). *Building good starting models for
  full-waveform inversion using adaptive matching filtering misfit.*
  **Geophysics** 81 (5), U61-U72.  doi:10.1190/geo2015-0596.1
* Fomel, S. (2007). *Shaping regularization in geophysical-estimation
  problems.*  **Geophysics** 72 (2), R29-R36.  doi:10.1190/1.2433716
* Fletcher, R. & Reeves, C. M. (1964). *Function minimization by conjugate
  gradients.*  **The Computer Journal** 7 (2), 149-154.
  doi:10.1093/comjnl/7.2.149
"""

from __future__ import annotations

import torch
from torch.autograd.function import once_differentiable

from ._utils import triangle_smooth
from .base import BaseFWILoss


def _stretch(o: torch.Tensor, gamma: torch.Tensor, i0: float) -> torch.Tensor:
    """``D[n, k, i] = o[n](t_i / gamma_k)`` by linear interpolation.

    ``t_i = (i0 + i) dt`` with the first sample at ``i0 * dt``; values after
    the last sample are zero.  Returns shape ``(N, n_gamma, nt)``.
    """
    nt = o.shape[-1]
    i = torch.arange(nt, device=o.device, dtype=o.dtype)
    pos = (i0 + i)[None, :] / gamma[:, None] - i0          # fractional sample
    lo = pos.floor()
    frac = pos - lo
    lo = lo.long()
    out = torch.zeros(o.shape[0], gamma.numel(), nt, device=o.device, dtype=o.dtype)
    for k, w in ((lo, 1.0 - frac), (lo + 1, frac)):
        ok = (k >= 0) & (k <= nt - 1)
        out = out + o[:, k.clamp(0, nt - 1)] * (w * ok)
    return out


class _Shaping:
    """H and M of eq. 4 for stretched data D of shape (N, m, nt)."""

    def __init__(self, D, lam2, radius, radius_gamma):
        self.D, self.lam2 = D, lam2
        self.rt, self.rg = radius, radius_gamma

    def h(self, v):
        N, m, nt = v.shape
        if self.rt > 1:
            v = triangle_smooth(v.reshape(N * m, nt), self.rt).reshape(N, m, nt)
        if self.rg > 1:
            v = v.transpose(1, 2).reshape(N * nt, m)
            v = triangle_smooth(v, self.rg).reshape(N, nt, m).transpose(1, 2)
        return v

    def m(self, v):
        hv = self.h(v)
        dtdh = self.D * (self.D * hv).sum(dim=1, keepdim=True)   # D^T D H v
        return self.lam2 * (v - self.h(hv)) + self.h(dtdh)


def _early_stopped_cg(apply_m, rhs: torch.Tensor, n_iter: int, tol: float,
                      dot=None) -> torch.Tensor:
    """Conjugate gradients for ``M x = rhs`` from ``x = 0``, one system per
    index of the first axis, at most ``n_iter`` iterations.

    A system stops when the squared norm of its residual falls below ``tol``
    times its value at ``x = 0`` or below ``tol`` times its value at the
    previous iterate, or when the residual or the curvature along the search
    direction is zero.  ``dot(u, v)`` is the inner product, summed over all
    axes but the first (default: the Euclidean one).  Written without
    in-place operations, so autograd can differentiate through the
    iterations.
    """
    if dot is None:
        dims = tuple(range(1, rhs.ndim))

        def dot(u, v):
            return (u * v).sum(dim=dims, keepdim=True)

    x = torch.zeros_like(rhs)
    res = rhs
    p = rhs
    rs = dot(res, res)
    rs0 = rs.detach()
    active = rs0 > 0
    one = torch.ones_like(rs)
    for _ in range(n_iter):
        if not bool(active.any()):
            break
        ap = apply_m(p)
        pap = dot(p, ap)
        active = active & (pap.detach() > 0)
        alpha = torch.where(active, rs / torch.where(active, pap, one), torch.zeros_like(rs))
        x = x + alpha * p
        res = res - alpha * ap
        rs_new = dot(res, res)
        r = rs_new.detach()
        active = active & (r > 0) & (r >= tol * rs0) & (r >= tol * rs.detach())
        beta = torch.where(active, rs_new / torch.where(active, rs, one), torch.zeros_like(rs))
        p = res + beta * p
        rs = rs_new
    return x


def _unsmoothed_cg(p: torch.Tensor, a: torch.Tensor, n_iter: int, tol: float) -> torch.Tensor:
    """The iterations of :func:`_early_stopped_cg` for eq. 4 without
    smoothing, on traces of ``nt`` samples.

    With :math:`H = I`, :math:`M = D^TD` and the right-hand side is
    :math:`D^Tp`.  Every iterate, residual and search direction is then
    :math:`D^T` applied to a trace, :math:`DD^T` is the diagonal
    :math:`a(t) = \\sum_\\gamma d_\\gamma(t)^2` and
    :math:`\\langle D^Tu, D^Tv\\rangle = \\sum_t a\\,u\\,v`.  Returns
    :math:`\\xi` of shape ``(N, nt)`` with :math:`f(\\gamma, t) =
    d_\\gamma(t)\\,\\xi(t)`.
    """
    return _early_stopped_cg(lambda v: a * v, p, n_iter, tol,
                             dot=lambda u, v: (a * u * v).sum(dim=-1, keepdim=True))


class _AMFSolve(torch.autograd.Function):
    """x = M^{-1} rhs by early-stopped conjugate gradients; the backward pass
    applies M^{-1} the same way (eq. 8).  M depends on the observed data only."""

    @staticmethod
    def forward(ctx, rhs, shaping, n_iter, tol):
        ctx.shaping, ctx.n_iter, ctx.tol = shaping, n_iter, tol
        return _early_stopped_cg(shaping.m, rhs, n_iter, tol)

    @staticmethod
    @once_differentiable
    def backward(ctx, gx):
        # M is symmetric: the derivative of M^{-1} rhs with respect to rhs,
        # transposed, is M^{-1}.
        y = _early_stopped_cg(ctx.shaping.m, gx, ctx.n_iter, ctx.tol)
        return y, None, None, None


class AMFLoss(BaseFWILoss):
    r"""Adaptive matching filter misfit of Zhu & Fomel (2016), eqs. 2-8.

    The filter is computed as in the authors' program: observed data
    stretched as :math:`d(t/\gamma)` and conjugate gradients stopped early,
    by default without smoothing.  See the module docstring for the
    formulas, the accuracy and the differences from the paper.

    Parameters
    ----------
    dt
        Sampling interval in seconds.
    t0
        Time of the first sample in seconds; the stretch :math:`d(t/\gamma)`
        is about :math:`t = 0`.  Default 0.
    gamma_min, gamma_max, n_gamma
        Range and number of values of the stretching variable.  Default 0.9,
        1.1 and 51.
    radius, radius_gamma
        Radii in samples of the triangle smoother :math:`H` along time and
        along :math:`\gamma`; ``1`` means no smoothing.  Default 1 and 1.
    n_iter, tol
        Largest number of conjugate-gradient iterations (default 100) and
        the stopping ratio (default 1e-6): the iterations of a trace stop when
        the squared residual norm falls below ``tol`` times its first value or
        below ``tol`` times its previous value.  ``tol=0`` runs ``n_iter``
        iterations.
    gradient
        ``"exact"`` (default): the derivative of the returned value, by
        differentiating through the iterations (memory grows with the
        number of iterations).  ``"paper"``: eqs. 7-8 with :math:`M^{-1}`
        applied by the same early-stopped conjugate gradients; needs
        ``radius > 1`` or ``radius_gamma > 1``.
    reduction, mask
        See :class:`BaseFWILoss`.  The mask is applied as a mute to both
        data sets; traces that are masked everywhere are left out.
    """

    def __init__(
        self,
        dt: float = 1.0,
        t0: float = 0.0,
        gamma_min: float = 0.9,
        gamma_max: float = 1.1,
        n_gamma: int = 51,
        radius: int = 1,
        radius_gamma: int = 1,
        n_iter: int = 100,
        tol: float = 1e-6,
        gradient: str = "exact",
        reduction: str = "mean",
        mask: "torch.Tensor | None" = None,
    ) -> None:
        super().__init__(reduction=reduction, mask=mask)
        if dt <= 0:
            raise ValueError(f"dt must be > 0, got {dt}")
        if not 0 < gamma_min < gamma_max:
            raise ValueError(
                f"need 0 < gamma_min < gamma_max, got {gamma_min}, {gamma_max}")
        if int(n_gamma) != n_gamma or n_gamma < 2:
            raise ValueError(f"n_gamma must be an integer >= 2, got {n_gamma}")
        for name, r in (("radius", radius), ("radius_gamma", radius_gamma)):
            if int(r) != r or r < 1:
                raise ValueError(f"{name} must be a positive integer, got {r}")
        if int(n_iter) != n_iter or n_iter < 1:
            raise ValueError(f"n_iter must be a positive integer, got {n_iter}")
        if not 0 <= tol < 1:
            raise ValueError(f"tol must be in [0, 1), got {tol}")
        if gradient not in ("paper", "exact"):
            raise ValueError(f"gradient must be 'paper' or 'exact', got {gradient!r}")
        if gradient == "paper" and radius == 1 and radius_gamma == 1:
            raise ValueError(
                "gradient='paper' needs smoothing (radius > 1 or radius_gamma > 1): "
                "without it M = D^T D of eq. 8 is singular; use gradient='exact'")
        self.dt = float(dt)
        self.t0 = float(t0)
        self.gamma_min = float(gamma_min)
        self.gamma_max = float(gamma_max)
        self.n_gamma = int(n_gamma)
        self.radius = int(radius)
        self.radius_gamma = int(radius_gamma)
        self.n_iter = int(n_iter)
        self.tol = float(tol)
        self.gradient = gradient

    def gamma(self, device=None, dtype=None) -> torch.Tensor:
        """The values of the stretching variable."""
        return torch.linspace(self.gamma_min, self.gamma_max, self.n_gamma,
                              device=device, dtype=dtype)

    @property
    def smoothed(self) -> bool:
        """Whether :math:`H` smooths (``radius > 1`` or ``radius_gamma > 1``)."""
        return self.radius > 1 or self.radius_gamma > 1

    def _stretched(self, s: torch.Tensor, o: torch.Tensor):
        """gamma and D[n, k, i] = o[n](t_i / gamma_k), shape (N, n_gamma, nt)."""
        gamma = self.gamma(s.device, s.dtype)
        return gamma, _stretch(o.detach(), gamma, self.t0 / self.dt)

    def _smoothed_filter(self, s: torch.Tensor, D: torch.Tensor) -> torch.Tensor:
        """f(gamma, t) of eq. 4 with smoothing; shape (N, n_gamma, nt)."""
        lam2 = (D * D).mean(dim=(1, 2), keepdim=True)
        shaping = _Shaping(D, lam2, self.radius, self.radius_gamma)
        rhs = shaping.h(D * s[:, None, :])                        # H D^T p
        if self.gradient == "paper":
            x = _AMFSolve.apply(rhs, shaping, self.n_iter, self.tol)
        else:
            x = _early_stopped_cg(shaping.m, rhs, self.n_iter, self.tol)
        return shaping.h(x)                                       # eq. 4

    def filter(self, syn: torch.Tensor, obs: torch.Tensor) -> torch.Tensor:
        """The matching filter :math:`f(\\gamma, t)`, shape
        ``(n_traces, n_gamma, nt)``; zero for traces masked everywhere."""
        s, o, index, ntr = self._live_traces(syn, obs)
        _gamma, D = self._stretched(s, o)
        if self.smoothed:
            f = self._smoothed_filter(s, D)
        else:
            f = D * _unsmoothed_cg(s, (D * D).sum(dim=1), self.n_iter, self.tol)[:, None, :]
        if index is None:
            return f
        return f.new_zeros((ntr,) + tuple(f.shape[1:])).index_copy(0, index, f)

    def forward(self, syn: torch.Tensor, obs: torch.Tensor) -> torch.Tensor:
        s, o, _index, _ntr = self._live_traces(syn, obs)
        if s.shape[0] == 0:
            return self._reduce_traces(s.sum(dim=-1), _index, _ntr)
        gamma, D = self._stretched(s, o)
        w2 = ((gamma - 1.0) ** 2)[None, :, None]
        if self.smoothed:
            f2 = self._smoothed_filter(s, D) ** 2
            num = (w2 * f2).sum(dim=(1, 2))
            den = f2.sum(dim=(1, 2))
        else:
            # f = d_gamma(t) xi(t): the sums over gamma in eq. 6 only involve
            # the observed data, so the filter is never formed.
            d2 = D * D
            a = d2.sum(dim=1)
            xi2 = _unsmoothed_cg(s, a, self.n_iter, self.tol) ** 2
            num = ((w2 * d2).sum(dim=1) * xi2).sum(dim=-1)
            den = (a * xi2).sum(dim=-1)
        per_trace = 0.5 * num / den.clamp_min(torch.finfo(s.dtype).tiny)   # eq. 6
        return self._reduce_traces(per_trace, _index, _ntr)

    def extra_repr(self) -> str:  # pragma: no cover - cosmetic
        return (f"dt={self.dt}, gamma=[{self.gamma_min}, {self.gamma_max}] x "
                f"{self.n_gamma}, radius={self.radius}, "
                f"radius_gamma={self.radius_gamma}, n_iter={self.n_iter}, "
                f"tol={self.tol:g}, gradient={self.gradient!r}, "
                f"reduction={self.reduction!r}")


def amf_loss(
    syn: torch.Tensor,
    obs: torch.Tensor,
    dt: float = 1.0,
    t0: float = 0.0,
    gamma_min: float = 0.9,
    gamma_max: float = 1.1,
    n_gamma: int = 51,
    radius: int = 1,
    radius_gamma: int = 1,
    n_iter: int = 100,
    tol: float = 1e-6,
    gradient: str = "exact",
    reduction: str = "mean",
) -> torch.Tensor:
    """Functional form of :class:`AMFLoss`."""
    return AMFLoss(
        dt=dt, t0=t0, gamma_min=gamma_min, gamma_max=gamma_max, n_gamma=n_gamma,
        radius=radius, radius_gamma=radius_gamma, n_iter=n_iter, tol=tol,
        gradient=gradient, reduction=reduction,
    )(syn, obs)


__all__ = ["AMFLoss", "amf_loss"]
