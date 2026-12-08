r"""Bounded Kantorovich-Rubinstein (KR) norm of Métivier et al. (2016).

Each shot gather is a function of receiver position and time.  With the
residual :math:`r = d_\mathrm{cal} - d_\mathrm{obs}`, the misfit of one gather
is

.. math::

    \widetilde W^1 = \max_{\varphi \in \mathrm{BLip}_1}
        \iint \varphi(x_r, t)\, r(x_r, t)\, dx_r\, dt
    \quad\text{(Métivier et al. 2016, eqs. 10, 13)},

where :math:`\mathrm{BLip}_1` holds the functions that are 1-Lipschitz for
the :math:`\ell_1` distance, :math:`|\varphi(x) - \varphi(y)| \le
\|x - y\|_1` (eq. 6), and bounded, :math:`|\varphi| \le c` (eq. 9).  The
bound makes the problem well posed when the two gathers do not carry the same
total amplitude.  Discretised (eq. 17),

.. math::

    \widetilde W^1 = \max_\varphi \sum_{i,j} \varphi_{ij}\, r_{ij}\,
        \Delta t\, \Delta x_r
    \quad\text{s.t.}\quad |\varphi_{ij}| \le c,\;
    |\varphi_{i+1,j} - \varphi_{ij}| \le \Delta x_r,\;
    |\varphi_{i,j+1} - \varphi_{ij}| \le \Delta t,

which is equivalent to imposing eq. 6 between all pairs of samples (eq. 15
and appendix A).  The misfit sums this over the gathers (eq. 12) and its
adjoint source is the maximising :math:`\varphi` (eq. 32).

Implementation
--------------
The linear programme is solved with the simultaneous-direction method of
multipliers (SDMM, Algorithm 1 of the paper) for ``n_iter`` iterations,
starting from zero.  The splitting is :math:`f_1(\varphi) = -h(\varphi) +
\iota_{|\varphi| \le c}(\varphi)` with :math:`L_1 = I` and :math:`f_2 =
\iota_K` (the unit box) with :math:`L_2 = A'`, the two difference blocks of
eq. 23 divided by :math:`\Delta x_r` and :math:`\Delta t`.  The matrix of
the linear systems is then :math:`I + A'^TA' = I + L_x/\Delta x_r^2 +
L_t/\Delta t^2` (eq. C.6), with :math:`L` the 1-D Laplacian with Neumann
ends; it is diagonalised by the DCT-II along each axis, so each solve is
exact and costs :math:`O(N \log N)`.  The proximity operator of
:math:`-\gamma h` adds :math:`\gamma r`, with :math:`\gamma =
\mathrm{step}\cdot c / \max|r|` per gather.  The returned value is
:math:`\sum \varphi\, r\, \Delta t\, \Delta x_r` for the last iterate
:math:`\varphi`, and the gradient with respect to :math:`d_\mathrm{cal}` is
:math:`\varphi\,\Delta t\,\Delta x_r` (eq. 32), which is the exact gradient
of the converged maximum (Danskin's theorem).  Receivers are taken to be in
spatial order with spacing ``dx``; one gather is formed per shot and
component.

Differences from the paper
--------------------------
* The bound :math:`|\varphi| \le c` is applied in the proximity operator of
  the linear term rather than as a block of :math:`A` (eq. 23).  This makes
  the matrix of the linear systems the one of eq. C.6; with the bound in
  :math:`A` the matrix would have :math:`1 + 1/c^2` on its diagonal, which
  eq. C.6 does not have.  Both splittings converge to the same maximum.
* Eq. B.3 is the proximity operator of :math:`+h`; for the maximisation the
  residual is added, not subtracted.
* The linear systems are solved with the DCT instead of the block cyclic
  reduction of appendix C (same matrix, exact in both cases).
* The paper uses :math:`c = 1` with "a scaling of the residuals" whose factor
  it does not give.  After a finite number of iterations the result depends
  on that factor (the converged maximum does not).  Here the residual of each
  gather is scaled so that the SDMM step is :math:`\gamma = 10\,c/\max|r|`
  (``step=10``).  On the cross-well example of the paper's Fig. 6 (time in
  s, depth in km), the value after the paper's 50 iterations is 96-98 % of
  the maximum of the linear programme with ``step=10``, 61-83 % with
  ``step=1`` and 81-100 % with ``step=100``, unevenly across models.
* :math:`\Delta x_r` and :math:`\Delta t` enter the constraints as they are,
  so their units fix the relative weight of receiver offset and time in the
  :math:`\ell_1` distance.  The paper does not state the units it uses.
* Where the residual vanishes over a region (e.g. before the first arrival)
  the maximiser is not unique; SDMM started from zero returns one of the
  maximisers.
* ``reduction="none"`` returns :math:`\varphi\, r\, \Delta t\, \Delta x_r`
  per sample in the canonical layout (its sum over a gather is
  :math:`\widetilde W^1`); ``"sum"`` is eq. 12 summed over shots and
  components; ``"mean"`` (default) divides that by the number of samples of
  the live traces.  ``mask`` is applied as a mute to both data sets; traces
  masked everywhere stay in the gather with zero residual, so that receiver
  distances are kept, and are left out of the mean.
* The value is piecewise linear in the residual; second derivatives are not
  provided (double backward returns zero).

Cost: about ten arrays of the gather size; each iteration applies two
forward and two inverse DCTs (complex FFTs of the gather size).

References
----------
* Métivier, L., Brossier, R., Mérigot, Q., Oudet, E. & Virieux, J. (2016).
  *Measuring the misfit between seismograms using an optimal transport
  distance: application to full waveform inversion.*  **Geophys. J. Int.**
  205 (1), 345-377.  doi:10.1093/gji/ggw014
* Combettes, P. L. & Pesquet, J.-C. (2011).  *Proximal splitting methods in
  signal processing.*  In Fixed-Point Algorithms for Inverse Problems in
  Science and Engineering, Springer, 185-212.  doi:10.1007/978-1-4419-9569-8_10
* Makhoul, J. (1980).  *A fast cosine transform in one and two dimensions.*
  **IEEE Trans. Acoust. Speech Signal Process.** 28 (1), 27-34.
  doi:10.1109/TASSP.1980.1163351
"""

from __future__ import annotations

import math

import torch

from .base import BaseFWILoss


class _DCT:
    """Unnormalised DCT-II, ``X_k = sum_n x_n cos(pi (2n + 1) k / 2N)``, and
    its inverse along axis ``dim`` (-1 or -2) of length ``n``, each by one
    complex FFT (Makhoul 1980); twiddles and permutations are precomputed."""

    def __init__(self, n: int, dim: int, like: torch.Tensor) -> None:
        k = torch.arange(n, device=like.device)
        self.dim = dim
        self.perm = torch.cat([k[0::2], k[1::2].flip(0)])
        self.iperm = torch.empty_like(self.perm)
        self.iperm[self.perm] = k
        self.rev = torch.cat([k[:1], k[1:].flip(0)])          # index of X_{N-k}
        shape = (n,) if dim == -1 else (n, 1)
        ang = (0.5 * math.pi / n) * k.to(like.dtype)
        self.w = torch.polar(torch.ones_like(ang), -ang).view(shape)
        self.iw = torch.polar(torch.ones_like(ang), ang).view(shape)
        keep = torch.ones_like(ang)
        keep[0] = 0.0                                           # X_N = 0
        self.keep = keep.view(shape)

    def fwd(self, x: torch.Tensor) -> torch.Tensor:
        v = x.index_select(self.dim, self.perm)
        return (torch.fft.fft(v, dim=self.dim) * self.w).real

    def inv(self, X: torch.Tensor) -> torch.Tensor:
        Xr = X.index_select(self.dim, self.rev) * self.keep
        v = torch.fft.ifft(self.iw * torch.complex(X, -Xr), dim=self.dim).real
        return v.index_select(self.dim, self.iperm)


def _neumann_eig(n: int, h: float, like: torch.Tensor) -> torch.Tensor:
    """Eigenvalues of the 1-D Neumann Laplacian of size n divided by h^2."""
    k = torch.arange(n, device=like.device, dtype=like.dtype)
    return (2.0 - 2.0 * torch.cos(math.pi * k / n)) / (h * h)


class _SolveQ:
    """``b -> (I + L_t/dt^2 + L_x/dx^2)^{-1} b`` over the last two axes
    ``(nt, nr)`` (eq. C.6), exactly, by the DCT-II along both axes."""

    def __init__(self, nt: int, nr: int, dt: float, dx: float, like: torch.Tensor) -> None:
        self.ct = _DCT(nt, -2, like)
        self.cx = _DCT(nr, -1, like)
        self.lam = 1.0 + _neumann_eig(nt, dt, like)[:, None] + _neumann_eig(nr, dx, like)[None, :]

    def __call__(self, b: torch.Tensor) -> torch.Tensor:
        return self.cx.inv(self.ct.inv(self.ct.fwd(self.cx.fwd(b)) / self.lam))


def _diff_x(p: torch.Tensor) -> torch.Tensor:
    return p[..., 1:] - p[..., :-1]


def _diff_t(p: torch.Tensor) -> torch.Tensor:
    return p[..., 1:, :] - p[..., :-1, :]


def _diff_x_adj(g: torch.Tensor) -> torch.Tensor:
    out = g.new_zeros(g.shape[:-1] + (g.shape[-1] + 1,))
    out[..., :-1] -= g
    out[..., 1:] += g
    return out


def _diff_t_adj(g: torch.Tensor) -> torch.Tensor:
    out = g.new_zeros(g.shape[:-2] + (g.shape[-2] + 1, g.shape[-1]))
    out[..., :-1, :] -= g
    out[..., 1:, :] += g
    return out


def _sdmm(r: torch.Tensor, c: float, dt: float, dx: float, n_iter: int,
          step: float) -> torch.Tensor:
    """Maximiser of eq. 17 for gathers ``r`` of shape ``(B, nt, nr)`` after
    ``n_iter`` SDMM iterations (Algorithm 1), started from zero."""
    rmax = r.abs().amax(dim=(-2, -1), keepdim=True)
    gamma = torch.where(rmax > 0, step * c / rmax.clamp_min(torch.finfo(r.dtype).tiny),
                        torch.zeros_like(rmax))
    gr = gamma * r
    solve = _SolveQ(r.shape[-2], r.shape[-1], dt, dx, r)
    y1 = torch.zeros_like(r)
    z1 = torch.zeros_like(r)
    yx = torch.zeros_like(_diff_x(r))
    zx = torch.zeros_like(yx)
    yt = torch.zeros_like(_diff_t(r))
    zt = torch.zeros_like(yt)
    phi = torch.zeros_like(r)
    for _ in range(n_iter):
        phi = solve((y1 - z1) + _diff_x_adj(yx - zx) / dx + _diff_t_adj(yt - zt) / dt)
        v = phi + z1
        y1 = (v + gr).clamp(-c, c)             # prox of -gamma h + bound
        z1 = v - y1
        v = _diff_x(phi) / dx + zx
        yx = v.clamp(-1.0, 1.0)                # projection on the unit box
        zx = v - yx
        v = _diff_t(phi) / dt + zt
        yt = v.clamp(-1.0, 1.0)
        zt = v - yt
    return phi


class KantorovichRubinsteinLoss(BaseFWILoss):
    r"""Bounded KR norm of Métivier et al. (2016), eqs. 12-17 and 32, on
    whole shot gathers.

    See the module docstring for the formulas and the differences from the
    paper.

    Parameters
    ----------
    dt, dx
        Time sampling and receiver spacing.  They are the Lipschitz bounds
        between neighbouring samples in time and across receivers, so their
        units set the relative weight of time and offset.  Default 1 and 1.
    c
        Bound on the potential (eq. 9).  Default 1, as in the paper.
    n_iter
        Number of SDMM iterations.  Default 50, as in the paper.
    step
        SDMM step in units of ``c / max|r|`` per gather.  Default 10.
    reduction, mask
        See :class:`BaseFWILoss` and the module docstring.
    """

    def __init__(
        self,
        dt: float = 1.0,
        dx: float = 1.0,
        c: float = 1.0,
        n_iter: int = 50,
        step: float = 10.0,
        reduction: str = "mean",
        mask: "torch.Tensor | None" = None,
    ) -> None:
        super().__init__(reduction=reduction, mask=mask)
        for name, v in (("dt", dt), ("dx", dx), ("c", c), ("step", step)):
            if not v > 0:
                raise ValueError(f"{name} must be > 0, got {v}")
        if int(n_iter) != n_iter or n_iter < 1:
            raise ValueError(f"n_iter must be a positive integer, got {n_iter}")
        self.dt = float(dt)
        self.dx = float(dx)
        self.c = float(c)
        self.n_iter = int(n_iter)
        self.step = float(step)

    def _potential(self, r: torch.Tensor) -> torch.Tensor:
        """Maximiser for a canonical residual ``(ns, nt, nr, nc)``."""
        ns, nt, nr, nc = r.shape
        with torch.no_grad():
            rp = r.detach().permute(0, 3, 1, 2).reshape(ns * nc, nt, nr)
            phi = _sdmm(rp, self.c, self.dt, self.dx, self.n_iter, self.step)
        return phi.view(ns, nc, nt, nr).permute(0, 2, 3, 1)

    def potential(self, syn: torch.Tensor, obs: torch.Tensor) -> torch.Tensor:
        """The maximising potential :math:`\\varphi` (the adjoint source of
        eq. 32 up to the factor :math:`\\Delta t\\,\\Delta x_r`), canonical
        layout."""
        syn_c, obs_c, _ = self._mute(syn, obs)
        return self._potential(syn_c - obs_c)

    def forward(self, syn: torch.Tensor, obs: torch.Tensor) -> torch.Tensor:
        syn_c, obs_c, keep = self._mute(syn, obs)
        r = syn_c - obs_c
        pw = self._potential(r) * r * (self.dt * self.dx)
        nt = r.shape[-3]
        if keep is not None:
            k = keep.unsqueeze(-3)
            pw = torch.where(k, pw, torch.zeros_like(pw))
            if self.reduction == "mean":
                return pw.sum() / (k.sum() * nt).clamp(min=1)
        if self.reduction == "mean":
            return pw.mean()
        if self.reduction == "sum":
            return pw.sum()
        return pw

    def extra_repr(self) -> str:  # pragma: no cover - cosmetic
        return (f"dt={self.dt}, dx={self.dx}, c={self.c}, n_iter={self.n_iter}, "
                f"step={self.step}, reduction={self.reduction!r}")


def kantorovich_rubinstein_loss(
    syn: torch.Tensor,
    obs: torch.Tensor,
    dt: float = 1.0,
    dx: float = 1.0,
    c: float = 1.0,
    n_iter: int = 50,
    step: float = 10.0,
    reduction: str = "mean",
) -> torch.Tensor:
    """Functional form of :class:`KantorovichRubinsteinLoss`."""
    return KantorovichRubinsteinLoss(
        dt=dt, dx=dx, c=c, n_iter=n_iter, step=step, reduction=reduction,
    )(syn, obs)


__all__ = ["KantorovichRubinsteinLoss", "kantorovich_rubinstein_loss"]
