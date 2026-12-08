"""Local similarity misfits: local normalised cross-correlation (Gaussian
sliding window) and the shaping-regularised local similarity of Fomel (2007).

For a synthetic trace :math:`s(t)` and an observed trace :math:`o(t)` the
loss evaluates the correlation coefficient

.. math::

    \\gamma = \\frac{\\langle a, b\\rangle}
                  {\\sqrt{\\langle a, a\\rangle\\,\\langle b, b\\rangle}}
    \\quad\\text{(Fomel 2007, eq. 8)}

in a sliding Gaussian window.  With :math:`S` the convolution with a
unit-sum Gaussian of standard deviation ``sigma_samples``,

.. math::

    \\gamma(t) = \\frac{S[s\\,o](t)}
                     {\\sqrt{\\max\\bigl(S[s^2](t)\\,S[o^2](t),\\ \\epsilon\\bigr)}},
    \\qquad \\gamma(t) \\in [-1, 1],

and the value returned per sample is

.. math::

    \\tfrac{1}{2}\\,w(t)\\,\\bigl(1-\\gamma(t)\\bigr)^2, \\qquad
    w(t) = \\frac{S[s^2](t)\\,S[o^2](t)}{\\max_t S[s^2](t)\\,S[o^2](t)} .

The energy weight :math:`w` removes the contribution of windows in which
either trace is silent (there :math:`\\gamma = 0` and
:math:`(1-\\gamma)^2 = 1`).  It depends on the synthetic data and is
differentiated with the rest of the loss.

Differences from the paper
--------------------------
* Fomel (2007) defines the local similarity as the component-wise product
  :math:`c_1 c_2` of two shaping-regularised inversions,

  .. math::

      c_1 = [\\lambda^2 I + S(A^TA - \\lambda^2 I)]^{-1} S A^T b
      \\quad\\text{(eq. 12)}, \\qquad
      c_2 = [\\lambda^2 I + S(B^TB - \\lambda^2 I)]^{-1} S B^T a
      \\quad\\text{(eq. 13)},

  the local form of :math:`\\gamma^2 = \\gamma_1\\gamma_2` (eqs. 9-11).
  :class:`LocalSimilarityLoss` does not solve eqs. 12 and 13
  (:class:`ShapingLocalSimilarityLoss` below does); it uses the
  sliding-window form of eq. 8, which is a different quantity in general.  Its numerator
  :math:`S[s\\,o]` is the smoothed product :math:`S A^T b` that the paper
  identifies as the first conjugate-gradient iterate of eqs. 12-13 (text
  after eq. 13).
* :math:`\\gamma(t)` keeps its sign, so a polarity reversal gives
  :math:`\\gamma = -1`; :math:`c_1 c_2` is the analogue of :math:`\\gamma^2`.
* :math:`S` is a Gaussian truncated at four standard deviations, applied
  with replicate padding of the product series.  The shaping operator in the
  paper's example (after eq. 7) is a triangle smoother.
* The paper defines an attribute and no misfit function.  The misfit
  :math:`\\tfrac12 w (1-\\gamma)^2` and the energy weight :math:`w` are not
  taken from it.
* ``eps`` (default ``1e-12``) is a floor on :math:`S[s^2]\\,S[o^2]`, a fourth
  power of the amplitude.  For data with amplitudes of about ``1e-3`` or
  less the floor is active, :math:`\\gamma` is reduced and the loss is no
  longer independent of the amplitude; scale the data or lower ``eps``.
* ``reduction="mean"`` (default) averages over all samples of the traces
  that are not fully masked.
* The mask is applied as a mute to both data sets before the windows are
  formed; traces that are masked everywhere are left out.

Shaping-regularised local similarity
------------------------------------
:class:`ShapingLocalSimilarityLoss` solves eqs. 12 and 13.  The shaping
operator is written as :math:`S = H^2`, where :math:`H` is triangle smoothing
of radius :math:`r` (weights :math:`(r-|k|)/r^2` for :math:`|k| < r`, the
trace continued by even reflection about its end samples), which is
symmetric with eigenvalues in :math:`[0, 1]`.  Because
:math:`[\\lambda^2 I + H^2(A^TA - \\lambda^2 I)]\\,H = H M`, eq. 12 becomes

.. math::

    c_1 = H\\,M^{-1} H A^T b, \\qquad
    M = \\lambda^2 (I - H^2) + H A^TA\\,H,

with :math:`M` symmetric and positive definite for :math:`a \\neq 0`; it is
solved by conjugate gradients.  :math:`\\lambda^2` is the mean of
:math:`a^2` over the trace.  :math:`c_2` (eq. 13) follows with :math:`a` and
:math:`b` exchanged.  The local similarity is the component-wise product
:math:`c_1 c_2` (text after eq. 13), and the value returned per sample is

.. math::

    \\tfrac12\\,w(t)\\,\\bigl(1 - c_1(t)\\,c_2(t)\\bigr)^2,

with :math:`w` the energy weight above formed with :math:`S`.

Differences from the paper (:class:`ShapingLocalSimilarityLoss`)

* The paper takes :math:`\\lambda` as "the least-squares norm of
  :math:`D`" (after eq. 7) and gives no normalisation.  Here
  :math:`\\lambda^2 = \\overline{a^2} = \\|A\\|_F^2/n_t`, which is what the
  author's program ``sfsimilarity`` in Madagascar does (``user/fomels/
  Msimilarity.c`` with ``api/c/divn.c``): it scales numerator and
  denominator so that the mean square of the denominator is one and runs
  the shaping solver with :math:`\\lambda = 1`.  :math:`\\lambda` depends
  on the data and is differentiated.
* The paper calls :math:`S` a triangle smoother.  As in ``sfsimilarity``
  the triangle smoother is :math:`H` and :math:`S = H^2`, a bell of
  standard deviation :math:`\\sqrt{(r^2-1)/3}` samples; the even
  reflection at the trace ends is also that of the Madagascar triangle
  smoother.
* ``sfsimilarity`` stops the conjugate gradients after ``niter``
  iterations (default 20) or once the squared norm of the gradient has
  fallen by a factor :math:`10^6`, and writes :math:`((p+1)/2)^4` with
  :math:`p = \\pm\\sqrt{|c_1 c_2|}` instead of :math:`c_1 c_2`.  Here the
  systems are solved to the relative residual ``tol`` and the product of
  the paper is used.
* :math:`c_1 c_2` is the local analogue of :math:`\\gamma^2` and does not see
  the polarity: for a trace and its negative :math:`c_1 \\approx c_2 \\approx
  -1` and the misfit is close to zero.  :class:`LocalSimilarityLoss` keeps
  the sign.
* The gradient is that of the exact solution of eqs. 12-13 (implicit
  differentiation, one more conjugate-gradient solve per system in the
  backward pass).  Second derivatives are not available.
* The misfit and the energy weight are not taken from the paper, as above.

Equation numbers follow the Madagascar reproducible version of the paper.

References
----------
* Fomel, S. (2007). *Local seismic attributes.*  **Geophysics** 72 (3),
  A29-A33.  doi:10.1190/1.2437573
"""

from __future__ import annotations

import torch
from torch.autograd.function import once_differentiable

from ._utils import batched_cg, triangle_smooth
from .base import BaseFWILoss


def _gaussian_kernel(sigma_samples: float, device, dtype) -> torch.Tensor:
    """1-D Gaussian convolution kernel with standard deviation ``sigma_samples``.

    The kernel is truncated at +/- 4 sigma and normalised to unit sum.
    """
    r = max(1, int(4.0 * sigma_samples))
    x = torch.arange(-r, r + 1, device=device, dtype=dtype)
    k = torch.exp(-0.5 * (x / sigma_samples) ** 2)
    return (k / k.sum()).view(1, 1, -1)


def _smooth(x: torch.Tensor, kernel: torch.Tensor) -> torch.Tensor:
    """Conv1d over the last axis with a single Gaussian kernel, replicate pad."""
    nt = x.shape[-1]
    r = kernel.shape[-1] // 2
    xp = torch.nn.functional.pad(x.unsqueeze(1), (r, r), mode="replicate")
    y = torch.nn.functional.conv1d(xp, kernel).squeeze(1)
    return y.view(*x.shape[:-1], nt)


class LocalSimilarityLoss(BaseFWILoss):
    """Local normalised cross-correlation misfit, energy weighted.

    The correlation coefficient of Fomel (2007, eq. 8) is evaluated in a
    sliding Gaussian window; this is not the local similarity of Fomel
    (2007, eqs. 12-13).  See the module docstring.

    Parameters
    ----------
    sigma_samples
        Standard deviation of the Gaussian sliding window, in samples.
        Smaller values are more local; larger values approach the
        whole-trace correlation of :class:`GlobalCorrelationLoss`.
    eps
        Floor on the product of the two windowed energies (under the square
        root) and on the peak of the energy weight.
    reduction, mask
        See :class:`BaseFWILoss`.  The mask is applied as a mute to both
        data sets; traces that are masked everywhere are left out.
    """

    def __init__(
        self,
        sigma_samples: float = 8.0,
        eps: float = 1e-12,
        reduction: str = "mean",
        mask: "torch.Tensor | None" = None,
    ) -> None:
        super().__init__(reduction=reduction, mask=mask)
        if sigma_samples <= 0:
            raise ValueError(f"sigma_samples must be > 0, got {sigma_samples}")
        self.sigma_samples = float(sigma_samples)
        self.eps = float(eps)

    def forward(self, syn: torch.Tensor, obs: torch.Tensor) -> torch.Tensor:
        s, o, _index, _ntr = self._live_traces(syn, obs)
        if s.shape[0] == 0:
            return self._reduce_traces(s.sum(dim=-1), _index, _ntr)
        k = _gaussian_kernel(self.sigma_samples, s.device, s.dtype)

        # Fomel 2007, eq. 8 with the dot products taken in a Gaussian window
        # (not eqs. 12-13).
        sx = _smooth(s * o, k)              # numerator
        ss = _smooth(s * s, k)
        oo = _smooth(o * o, k)
        denom = torch.sqrt((ss * oo).clamp_min(self.eps))
        gamma = sx / denom                  # shape (N, nt) in [-1, 1] approx

        # Energy weight (not in Fomel 2007), kept in the graph:
        # only count samples where BOTH signals carry energy.
        # Without this, silent-trace boundaries contribute spurious (1-0)^2 =
        # 1 to the loss because gamma = 0/sqrt(eps) -> 0 there.
        energy = ss * oo
        peak = energy.amax(dim=-1, keepdim=True).clamp_min(self.eps)
        w = energy / peak                   # in [0, 1] per sample

        # Misfit of this package; Fomel 2007 defines no misfit function.
        pw = 0.5 * w * (1.0 - gamma) ** 2
        return self._reduce_traces(pw, _index, _ntr)


_triangle = triangle_smooth


def _apply_m(v, d, lam2, r):
    """M v with M = lam2 (I - H^2) + H diag(d) H."""
    hv = _triangle(v, r)
    return lam2 * (v - _triangle(hv, r)) + _triangle(d * hv, r)


def _cg(d, lam2, rhs, r, tol, max_iter):
    return batched_cg(lambda v: _apply_m(v, d, lam2, r), rhs, tol, max_iter,
                      "ShapingLocalSimilarityLoss")


class _ShapingSolve(torch.autograd.Function):
    """x = M(d, lam2)^{-1} rhs with implicit differentiation."""

    @staticmethod
    def forward(ctx, d, lam2, rhs, r, tol, max_iter):
        x = _cg(d, lam2, rhs, r, tol, max_iter)
        ctx.save_for_backward(d, lam2, x)
        ctx.r, ctx.tol, ctx.max_iter = r, tol, max_iter
        return x

    @staticmethod
    @once_differentiable
    def backward(ctx, gx):
        d, lam2, x = ctx.saved_tensors
        r = ctx.r
        y = _cg(d, lam2, gx, r, ctx.tol, ctx.max_iter)   # M is symmetric
        hx = _triangle(x, r)
        hy = _triangle(y, r)
        g_d = -hy * hx                                    # dM/dd_i = H e_i e_i^T H
        g_lam2 = -((y * x).sum(-1, keepdim=True) - (hy * hx).sum(-1, keepdim=True))
        return g_d, g_lam2, y, None, None, None


class ShapingLocalSimilarityLoss(BaseFWILoss):
    """Local similarity of Fomel (2007, eqs. 12-13) by shaping regularisation,
    energy weighted.  See the module docstring.

    Parameters
    ----------
    radius
        Radius :math:`r` of the triangle smoother :math:`H`, in samples
        (``rect1`` of Madagascar's ``sfsimilarity``); :math:`S = H^2`.
        Default 14, which gives :math:`S` a standard deviation of 8 samples,
        the default window of :class:`LocalSimilarityLoss`.  The paper gives
        no value.
    tol
        Relative residual at which the conjugate gradients stop.  Default
        1e-5; in single precision do not go below about 1e-6.
    max_iter
        Largest number of conjugate-gradient iterations; a warning is issued
        if a system has not reached ``tol``.  Default 1000.
    eps
        Floor on the peak of the energy weight.
    reduction, mask
        See :class:`BaseFWILoss`.  The mask is applied as a mute to both
        data sets; traces that are masked everywhere are left out.
    """

    def __init__(
        self,
        radius: int = 14,
        tol: float = 1e-5,
        max_iter: int = 1000,
        eps: float = 1e-12,
        reduction: str = "mean",
        mask: "torch.Tensor | None" = None,
    ) -> None:
        super().__init__(reduction=reduction, mask=mask)
        if int(radius) != radius or radius < 1:
            raise ValueError(f"radius must be a positive integer, got {radius}")
        if not tol > 0:
            raise ValueError(f"tol must be > 0, got {tol}")
        if int(max_iter) != max_iter or max_iter < 1:
            raise ValueError(f"max_iter must be a positive integer, got {max_iter}")
        self.radius = int(radius)
        self.tol = float(tol)
        self.max_iter = int(max_iter)
        self.eps = float(eps)

    def _ratio(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        """c of Fomel (2007, eq. 12) for rows a (operator A) and b."""
        r = self.radius
        d = a * a                                         # diagonal of A^T A
        lam2 = d.mean(-1, keepdim=True)                   # lambda^2 = mean(a^2)
        rhs = _triangle(a * b, r)                         # H A^T b
        x = _ShapingSolve.apply(d, lam2, rhs, r, self.tol, self.max_iter)
        return _triangle(x, r)                            # c = H M^{-1} H A^T b

    def similarity(self, syn: torch.Tensor, obs: torch.Tensor) -> torch.Tensor:
        """Local similarity :math:`c_1 c_2` as ``(n_traces, nt)`` rows.

        Rows of traces that are masked everywhere are zero.
        """
        s, o, index, ntr = self._live_traces(syn, obs)
        sim = self._ratio(s, o) * self._ratio(o, s)       # eqs. 12-13
        if index is None:
            return sim
        return sim.new_zeros((ntr, sim.shape[-1])).index_copy(0, index, sim)

    def forward(self, syn: torch.Tensor, obs: torch.Tensor) -> torch.Tensor:
        s, o, _index, _ntr = self._live_traces(syn, obs)
        if s.shape[0] == 0:
            return self._reduce_traces(s.sum(dim=-1), _index, _ntr)
        r = self.radius
        sim = self._ratio(s, o) * self._ratio(o, s)       # eqs. 12-13

        def smooth(x):                                    # S = H^2
            return _triangle(_triangle(x, r), r)

        energy = smooth(s * s) * smooth(o * o)
        w = energy / energy.amax(dim=-1, keepdim=True).clamp_min(self.eps)
        # Misfit of this package; Fomel 2007 defines no misfit function.
        return self._reduce_traces(0.5 * w * (1.0 - sim) ** 2, _index, _ntr)


def shaping_local_similarity_loss(
    syn, obs, radius: int = 14, tol: float = 1e-5, max_iter: int = 1000,
    eps: float = 1e-12, reduction: str = "mean",
) -> torch.Tensor:
    """Functional form of :class:`ShapingLocalSimilarityLoss`."""
    return ShapingLocalSimilarityLoss(
        radius=radius, tol=tol, max_iter=max_iter, eps=eps, reduction=reduction,
    )(syn, obs)


def local_similarity_loss(
    syn,
    obs,
    sigma_samples: float = 8.0,
    eps: float = 1e-12,
    reduction: str = "mean",
) -> torch.Tensor:
    return LocalSimilarityLoss(
        sigma_samples=sigma_samples, eps=eps, reduction=reduction
    )(syn, obs)


__all__ = [
    "LocalSimilarityLoss",
    "ShapingLocalSimilarityLoss",
    "local_similarity_loss",
    "shaping_local_similarity_loss",
]
