"""Small numerical helpers shared by several loss functions.

Keeping these in one place avoids subtle inconsistencies (e.g. two different
Hilbert transforms used by the envelope and instantaneous-phase losses).
"""

from __future__ import annotations

from typing import Optional

import torch


# ----------------------------------------------------------------------------
# Hilbert transform / analytic signal
# ----------------------------------------------------------------------------
def hilbert(x: torch.Tensor, dim: int = -1) -> torch.Tensor:
    """Analytic signal a = x + i * H(x) (Hilbert transform along ``dim``).

    Implements the standard FFT-based recipe of Marple (1999) - identical to
    :func:`scipy.signal.hilbert`.  Differentiable w.r.t. ``x``.
    """
    if not torch.is_floating_point(x):
        x = x.float()
    n = x.shape[dim]
    Xf = torch.fft.fft(x, dim=dim)
    h = torch.zeros(n, dtype=Xf.dtype, device=Xf.device)
    if n % 2 == 0:
        h[0] = 1
        h[n // 2] = 1
        h[1 : n // 2] = 2
    else:
        h[0] = 1
        h[1 : (n + 1) // 2] = 2

    # Broadcast h along ``dim``.
    shape = [1] * x.ndim
    shape[dim] = n
    h = h.view(shape)

    return torch.fft.ifft(Xf * h, dim=dim)


def envelope(x: torch.Tensor, dim: int = -1, eps: float = 1e-12) -> torch.Tensor:
    """Instantaneous amplitude E(t) = |a(t)| of the analytic signal."""
    a = hilbert(x, dim=dim)
    return torch.sqrt(a.real * a.real + a.imag * a.imag + eps)


def instantaneous_phase(x: torch.Tensor, dim: int = -1) -> torch.Tensor:
    """Instantaneous phase phi(t) = atan2( H(x), x )."""
    a = hilbert(x, dim=dim)
    return safe_angle(a.imag, a.real)


# ----------------------------------------------------------------------------
# Normalisation helpers
# ----------------------------------------------------------------------------
def l2_normalize(
    x: torch.Tensor, dim: int = -1, eps: float = 1e-12
) -> torch.Tensor:
    """Return ``x / ||x||_2`` along ``dim``.

    Where the norm does not exceed ``eps`` (a dead trace) the result is zero
    and carries no gradient, instead of ``x / eps``.
    """
    norm = torch.linalg.vector_norm(x, ord=2, dim=dim, keepdim=True)
    ok = norm > eps
    out = x / torch.where(ok, norm, torch.ones_like(norm))
    return torch.where(ok, out, torch.zeros_like(out))


def safe_angle(imag: torch.Tensor, real: torch.Tensor) -> torch.Tensor:
    """``atan2(imag, real)`` that returns 0 with zero gradient at the origin.

    ``torch.atan2`` has a NaN gradient at ``(0, 0)``, which is what an
    all-zero trace produces after a Hilbert or Fourier transform.
    """
    zero = (real == 0) & (imag == 0)
    real = torch.where(zero, torch.ones_like(real), real)
    imag = torch.where(zero, torch.zeros_like(imag), imag)
    return torch.atan2(imag, real)


def trace_energy(x: torch.Tensor, dim: int = -1, eps: float = 1e-12) -> torch.Tensor:
    """Return ``<x, x>`` along ``dim`` (squared L2 norm)."""
    return (x * x).sum(dim=dim, keepdim=True).clamp_min(eps)


# ----------------------------------------------------------------------------
# Positive-mass / probability transforms (used by Wasserstein-family losses)
# ----------------------------------------------------------------------------
def positive_transform(
    x: torch.Tensor, method: str = "square",
    c: "Optional[float | torch.Tensor]" = None,
    beta: float = 1.0,
) -> torch.Tensor:
    """Map a signed signal into a non-negative one.

    Common choices (Engquist & Froese 2014; Yang & Engquist 2018; Qiu 2021):
        * ``"square"``:    x ↦ x^2
        * ``"abs"``:       x ↦ |x|
        * ``"linear"``:    x ↦ x + c   (c >= max(|x|))
        * ``"exp"``:       x ↦ exp(x)
        * ``"softplus"``:  x ↦ log(1 + exp(beta x)) / |beta|
          (Qiu 2021, eq. 43; beta != 0)

    For ``"linear"``, Yang et al. (2018) use a constant ``c`` fixed for the
    whole inversion; pass it explicitly to get that.  When ``c`` is left to
    be derived from the data it is a function of the signal and stays in
    the autograd graph, so the gradient is that of the value returned.
    The softplus encoding tends to ``max(x, 0)`` as ``beta`` goes to
    ``+inf`` and to ``max(-x, 0)`` as ``beta`` goes to ``-inf``
    (Qiu 2021, eq. 44); ``beta`` is in inverse units of ``x``.
    """
    if method == "softplus":
        if beta == 0:
            raise ValueError("beta of the softplus encoding must be non-zero")
        z = beta * x
        # log(1 + e^z) = max(z, 0) + log(1 + e^{-|z|}), without overflow.
        return (z.clamp_min(0.0) + torch.log1p(torch.exp(-z.abs()))) / abs(beta)
    if method == "square":
        return x * x
    if method == "abs":
        return x.abs()
    if method == "linear":
        if c is None:
            c = x.abs().max() + 1e-6
        return x + c
    if method == "exp":
        return torch.exp(x)
    raise ValueError(f"unknown positive transform {method!r}")


def normalize_density(
    x: torch.Tensor, dim: int = -1, eps: float = 1e-12
) -> torch.Tensor:
    """Scale a non-negative signal so that it sums to one along ``dim``."""
    s = x.sum(dim=dim, keepdim=True).clamp_min(eps)
    return x / s


def triangle_smooth(x: torch.Tensor, r: int) -> torch.Tensor:
    """Triangle smoothing of radius ``r`` along the last axis of ``(N, n)`` rows.

    Weights ``(r - |k|) / r**2`` for ``|k| < r`` (unit sum).  The rows are
    continued by even reflection about their end samples, ``x[-1-j] = x[j]``
    and ``x[n+j] = x[n-1-j]`` (repeated if ``r > n``), so the operator is
    symmetric, maps a constant to itself and has eigenvalues in ``[0, 1]``.
    This is the triangle smoother of Madagascar (Fomel 2007).
    """
    if r == 1:
        return x
    n = x.shape[-1]
    j = torch.arange(-(r - 1), n + r - 1, device=x.device)
    j = torch.remainder(j, 2 * n)
    j = torch.where(j >= n, 2 * n - 1 - j, j)
    k = torch.arange(-(r - 1), r, device=x.device, dtype=x.dtype)
    k = ((r - k.abs()) / (r * r)).view(1, 1, -1)
    xp = x.index_select(-1, j).unsqueeze(1)
    return torch.nn.functional.conv1d(xp, k).squeeze(1)


def batched_cg(apply_m, rhs: torch.Tensor, tol: float, max_iter: int, name: str) -> torch.Tensor:
    """Conjugate gradients for ``M x = rhs`` with one symmetric positive
    definite system per index of the first axis.

    ``apply_m`` maps a tensor shaped like ``rhs`` to ``M`` times it.  A system
    stops when its residual has fallen to ``tol`` times that of ``x = 0``;
    a ``RuntimeWarning`` naming ``name`` is issued if any has not after
    ``max_iter`` iterations.
    """
    import warnings

    dims = tuple(range(1, rhs.ndim))

    def dot(a, b):
        return (a * b).sum(dim=dims, keepdim=True)

    x = torch.zeros_like(rhs)
    res = rhs.clone()
    p = res.clone()
    rs = dot(res, res)
    bnorm = rs.sqrt()
    done = bnorm == 0
    stuck = torch.zeros_like(done)
    for _ in range(max_iter):
        if bool(done.all()):
            break
        ap = apply_m(p)
        pap = dot(p, ap)
        stuck = stuck | (~done & (pap <= 0))
        done = done | stuck
        alpha = torch.where(done, torch.zeros_like(rs), rs / pap.clamp_min(1e-300))
        x = x + alpha * p
        res = res - alpha * ap
        rs_new = dot(res, res)
        done = done | (rs_new.sqrt() <= tol * bnorm)
        beta = torch.where(done, torch.zeros_like(rs), rs_new / rs.clamp_min(1e-300))
        p = res + beta * p
        rs = rs_new
    rel = rs.sqrt() / bnorm.clamp_min(1e-300)
    if bool((rel > tol).any()):
        warnings.warn(
            f"{name}: conjugate gradients stopped with relative residual "
            f"{float(rel.max()):.2e} > tol = {tol:g} (max_iter = {max_iter})",
            RuntimeWarning, stacklevel=4)
    return x


__all__ = [
    "hilbert",
    "envelope",
    "instantaneous_phase",
    "l2_normalize",
    "trace_energy",
    "positive_transform",
    "normalize_density",
    "triangle_smooth",
    "batched_cg",
]
