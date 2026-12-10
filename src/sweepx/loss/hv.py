"""HV metric: transport and amplitude change of signed signals.

Miller & Younes (2001) define a distance between signals by the cheapest
path :math:`f(x, t)`, :math:`t \\in [0, 1]`, from :math:`f_0` to
:math:`f_1` that moves the signal along :math:`x` with a velocity
:math:`v` and changes its value at a rate :math:`z`.  With :math:`x` the
time axis of a trace (or the receiver axis) mapped to :math:`[0, 1]`,
Han, Slepčev & Yang (2024) write

.. math::

    d_\\mathrm{HV}^2(f_0, f_1) = \\inf_{(f, v, z) \\in \\mathcal A}
        \\frac12 \\int_0^1\\!\\!\\int_0^1
        \\kappa v^2 + \\lambda v_x^2 + \\varepsilon v_{xx}^2 + z^2
        \\,\\mathrm dx\\,\\mathrm dt,
    \\qquad
    f_t + f_x v = z,\\ v(0, t) = v(1, t) = 0,\\
    f(\\cdot, 0) = f_0,\\ f(\\cdot, 1) = f_1

(Han et al. 2024, eqs. 50-51; Neumann & Yang 2026, eq. 7), with
:math:`\\kappa, \\varepsilon > 0` and :math:`\\lambda \\ge 0`.  Large
:math:`\\kappa` makes moving the signal expensive and the metric tends to
:math:`\\tfrac12\\|f_0 - f_1\\|_{L^2}^2`; small parameters make it
transport-like.  The derivative with respect to the first signal is

.. math::

    \\frac{\\partial d_\\mathrm{HV}^2(f_0, f_1)}{\\partial f_0} = -z(x, 0)

(Neumann & Yang 2026, eq. 13; Zeng et al. 2025, eq. 22).

Numerical scheme (Han et al. 2024, section 4).  The minimisation alternates
two sub-problems on a grid with :math:`n` samples in :math:`x`
(:math:`\\Delta x = 1/(n-1)`) and ``n_path`` steps in :math:`t`
(:math:`\\Delta t = 1/n_\\mathrm{path}`):

* :math:`G_1: v \\mapsto (f, z)`.  For fixed :math:`v` the optimal path
  follows the flow :math:`\\Phi_t = v(\\Phi, t)`, :math:`\\Phi(x, 0) = x`,
  with :math:`J = \\exp(-\\int_0^t v_x(\\Phi(x, s), s)\\,\\mathrm ds)`,

  .. math::

      z(\\Phi(x, t), t) = \\bigl(f_1(\\Phi(x, 1)) - f_0(x)\\bigr)
          \\frac{J(x, t)}{\\int_0^1 J(x, s)\\,\\mathrm ds},
      \\qquad
      f(\\Phi(x, t), t) = (1 - \\eta) f_0(x) + \\eta f_1(\\Phi(x, 1)),
      \\quad \\eta = \\frac{\\int_0^t J\\,\\mathrm ds}{\\int_0^1 J\\,\\mathrm ds}

  (eqs. 54-55); the flow and the integrals use forward Euler steps and
  left Riemann sums, and :math:`f` and :math:`z` are interpolated linearly
  from the points :math:`\\Phi(x_i, t_j)` back to the grid.
* :math:`G_2: f \\mapsto (v, z)`.  For fixed :math:`f`, :math:`v` solves
  :math:`\\varepsilon v_{xxxx} - \\lambda v_{xx} + (\\kappa + f_x^2) v =
  -f_t f_x` with :math:`v = v_{xx} = 0` at :math:`x = 0, 1` (eq. 57) at
  each :math:`t_j`, discretised as :math:`(A + \\mathrm{diag}(w_j \\odot
  w_j))\\,v_j = -\\tau_j \\odot w_j` with the pentadiagonal :math:`A` of
  section 4.2, :math:`w_j \\approx f_x` and the forward difference
  :math:`\\tau_j \\approx f_t`; then :math:`z = f_t + v f_x`.

Each iteration applies :math:`G_2` and then :math:`G_1`, each step damped
by back-tracking (halving, at most ten times) until the action does not
increase (their algorithms 2 and 3).  The iteration stops after ``n_iter``
iterations, when the action changes by less than ``tol``, or when no
damped step decreases it.  The initial path matches the :math:`k`
most prominent local maxima of :math:`f_0` and :math:`f_1` by a piecewise
linear map :math:`T` (section 4.3) and moves each point from :math:`x` to
:math:`T(x)` (see "Initial path" below; :math:`k = 0` is
:math:`v^{(0)} = 0`); the path is computed for :math:`k = 0, \\dots,`
``kmax`` and the one with the smallest action is kept (their algorithm 4).

:class:`HVLoss` returns :math:`d_\\mathrm{HV}^2` between each synthetic trace
and the observed one (time domain, Neumann & Yang 2026).
:class:`FrequencyHVLoss` compares, for each shot and frequency, the
spectra along the receiver axis, with the real and imaginary parts
compared separately:
:math:`d_\\mathrm{HVC}^2 = d_\\mathrm{HV}^2(\\Re f_0, \\Re f_1) +
d_\\mathrm{HV}^2(\\Im f_0, \\Im f_1)` (Zeng et al. 2025, section II-F).

Gradient.  The value is the action of the computed path; the gradient
with respect to the synthetic samples is :math:`-z(x_i, 0)\\,\\Delta x`, the
discrete form of eq. 13, which is the derivative of the minimum action.
:math:`G_1` and :math:`G_2` discretise :math:`z` differently (by
first-order terms), so the damped iteration stops when a half step no
longer lowers the action, before the discrete path is stationary.  The
gradient then differs from finite differences of the returned value, the
more so the more transport-like the metric: by 0.4 %, 3 % and 5 % (101
samples) for values 0.99, 0.95 and 0.43 times the L2 misfit, and by 33 %
(41 samples) for 0.10 times.  Where the iteration stops also depends on
comparisons of nearly equal actions, so rounding changes the value by
about :math:`10^{-4}` relative, and the choice among the initialisations
makes the value jump where two of them give the same action.

Differences from the papers
---------------------------
* Path time.  ``n_path`` has no default.  Han et al. (2024) use 290 steps
  for 300 samples and their code defaults to about :math:`2n/3`; Zeng et
  al. (2025) note that the number of steps is usually small compared with
  :math:`n` in applications; Neumann & Yang (2026) do not give it.  The
  value depends on it: :math:`z = f_t + v f_x` with a forward difference in
  :math:`t` has the error :math:`\\Delta t\\,v^2 f_{xx}/2`, which is smaller
  than the misfit itself only for
  :math:`n_\\mathrm{path} \\gg v^2/(2W^2)`, with :math:`v` the shift and
  :math:`W` the width of the features on :math:`[0, 1]`.  For the 20-Hz
  Ricker wavelet of Neumann & Yang (2026, Fig. 2d) on 1001 samples shifted
  by a tenth of the record, the value with 50 steps is 2.6 times the value
  with 667 steps.
* :math:`f_x`.  Section 4.2 of Han et al. (2024) writes forward
  differences for :math:`w_j`; central differences are used here, as in
  their code by default and as they recommend for smooth signals.  For a
  shifted smooth pulse the forward difference leaves a residual
  :math:`z \\approx v\\,\\Delta x\\,f_{xx}/2` that dominates the value; the
  central difference lowers the value by a factor of three to four for
  300 to 400 samples.  The scheme stays first order: the value of a pure
  shift decreases about linearly with :math:`\\Delta x` and
  :math:`\\Delta t` towards its much smaller limit.  In the rows
  next to the boundary, where :math:`v_{xx} = 0` gives the ghost value
  :math:`v_{-1} = -v_1`, the matrix of section 4.2 has
  :math:`5\\varepsilon/\\Delta x^4` on the diagonal, used here; their code
  subtracts :math:`1/\\Delta x^4` instead of :math:`\\varepsilon/\\Delta x^4`
  from :math:`6\\varepsilon/\\Delta x^4`.
* Grid in :math:`t`.  :math:`v` and :math:`z` are kept at
  :math:`t_0, \\dots, t_{n_\\mathrm{path}-1}` (left end points, where the
  forward differences :math:`\\tau_j` are defined) and the action is their
  Riemann sum; :math:`f(\\cdot, 1)` is set to :math:`f_1`.
* Initial path.  ``initial_path="displacement"`` (default) is the path
  of their code: each point moves along the straight line from :math:`x`
  to :math:`T(x)` with value :math:`(1 - t) f_0(x) + t f_1(T(x))`,
  interpolated back to the grid (with :math:`f_1(T(x))` interpolated
  linearly, where their code takes the grid value below, and :math:`z`
  from the differences of :math:`G_2`).  ``initial_path="flow"`` is
  :math:`(f, z) = G_1(v^{(0)})` with :math:`v^{(0)} = T(x) - x` constant in
  time, as written in section 4.3.  Followed for :math:`t \\in [0, 1]`,
  this velocity does not send the peaks to :math:`T` unless :math:`T(x) - x`
  is constant: a peak at 0.3 matched to 0.5 (one landmark) ends at 0.474.
  For the shifted Ricker pairs of Zeng et al. (2025, Fig. 3d) with 667
  path steps, ``"displacement"`` gives values that grow smoothly from 0.02
  to 0.32 times the L2 misfit between shifts of 0.15 and 0.3, as in the
  paper, ``"flow"`` values of half the L2 misfit for shifts of 0.15 and
  more.
* Peaks.  Local maxima and their prominences are those of
  :func:`scipy.signal.find_peaks` and :func:`scipy.signal.peak_prominences`;
  with fewer than :math:`k` maxima in one of the signals all common ones
  are matched.  ``match_minima=True`` also tries matching the minima
  (the maxima of :math:`-f_0`, :math:`-f_1`), an option of their code.
* Defaults.  :class:`HVLoss` uses the Marmousi settings of Neumann & Yang
  (2026, section 5.1): :math:`\\kappa = \\lambda = 10^{-4}`,
  :math:`\\varepsilon = 10^{-12}`, 15 iterations and up to six peaks.
  :class:`FrequencyHVLoss` uses :math:`\\kappa = \\lambda = 10^{-10}`,
  :math:`\\varepsilon = 10^{-7}` (Zeng et al. 2025, section II-G) and the
  same iteration settings, which Zeng et al. do not give.  The parameters
  scale with the squared amplitude of the data: Han et al. (2024, eq. 61)
  suggest :math:`\\kappa = 0.01H^2/L^2`, :math:`\\lambda = 0.02H^2`,
  :math:`\\varepsilon = 0.2H^2W^2` with :math:`H` the typical amplitude
  difference, :math:`W` the width of the features and :math:`L` the
  largest shift to be matched, all on :math:`[0, 1]`.
* Square root.  Eqs. 2-3 of Zeng et al. (2025) put the square root of the
  inner integral inside the time integral; their scheme, eq. 22 and the
  other papers use the action above, which is used here.
* Spectra.  :class:`FrequencyHVLoss` takes the unnormalised one-sided FFT
  of the traces along time (no ``dt``), as
  :class:`~sweepx.loss.FrequencyDomainL2Loss`; ``freq_band`` holds FFT
  indices.  Zeng et al. (2025) model each frequency directly.
* The mask is applied as a mute.  :class:`HVLoss` skips fully masked
  traces; in :class:`FrequencyHVLoss` they are zero samples of the
  receiver-axis signal.

References
----------
* Han, R., Slepčev, D. & Yang, Y. (2024). *HV geometry for signal
  comparison.*  **Q. Appl. Math.** 82 (2), 391-430.  arXiv:2304.11538
* Neumann, M. & Yang, Y. (2026). *HV metric for time-domain full-waveform
  inversion.*  **Res. Math. Sci.** 13, 73.  arXiv:2508.17122
* Zeng, Z., Neumann, M. & Yang, Y. (2025). *Robust frequency domain
  full-waveform inversion via HV-geometry.*  **IEEE Trans. Comput.
  Imaging** 11, 1271-1282.  arXiv:2505.01817
* Miller, M. I. & Younes, L. (2001). *Group actions, homeomorphisms, and
  matching: a general framework.*  **Int. J. Comput. Vis.** 41, 61-84.
"""
from __future__ import annotations

import numpy as np
import torch
from scipy.signal import find_peaks, peak_prominences

from .base import BaseFWILoss
from .frequency import _band_mask

__all__ = ["HVLoss", "FrequencyHVLoss", "hv_loss", "frequency_hv_loss", "hv_distance"]

_N_HALVING = 10          # back-tracking steps (Han et al. 2024, algorithm 3)


def _penta_solve(diag: np.ndarray, off1: float, off2: float, rhs: np.ndarray) -> np.ndarray:
    """Solve symmetric pentadiagonal systems by an LDL^T factorisation.

    ``diag`` and ``rhs`` are float64 arrays ``(m, M)``: column ``k`` holds the
    diagonal and right-hand side of system ``k``; the first and second
    off-diagonals are the constants ``off1`` and ``off2``.  The matrices are
    symmetric positive definite, so no pivoting is needed.  The recursions
    run row by row over all systems at once (numpy, CPU).
    """
    m = diag.shape[0]
    D = np.empty_like(diag)
    p = np.zeros_like(diag)           # L[i+1, i]
    q = np.zeros_like(diag)           # L[i+2, i]
    for i in range(m):
        d = diag[i].copy()
        if i >= 1:
            d -= p[i - 1] * p[i - 1] * D[i - 1]
        if i >= 2:
            d -= q[i - 2] * q[i - 2] * D[i - 2]
        D[i] = d
        if i + 1 < m:
            b = off1 - q[i - 1] * p[i - 1] * D[i - 1] if i >= 1 else off1
            p[i] = b / d
        if i + 2 < m:
            q[i] = off2 / d
    y = np.empty_like(rhs)
    for i in range(m):
        yi = rhs[i].copy()
        if i >= 1:
            yi -= p[i - 1] * y[i - 1]
        if i >= 2:
            yi -= q[i - 2] * y[i - 2]
        y[i] = yi
    y /= D
    v = np.empty_like(rhs)
    for i in range(m - 1, -1, -1):
        vi = y[i].copy()
        if i + 1 < m:
            vi -= p[i] * v[i + 1]
        if i + 2 < m:
            vi -= q[i] * v[i + 2]
        v[i] = vi
    return v


def _interp_uniform(values: torch.Tensor, pts: torch.Tensor, dx: float) -> torch.Tensor:
    """Linear interpolation of ``values`` (..., n) on the uniform grid of [0, 1]
    at the points ``pts`` (..., n), extended linearly beyond the end cells."""
    n = values.shape[-1]
    s = pts / dx
    # A diverging flow gives non-finite points: keep them out of the index
    # (the result is still non-finite, see _step).
    i = torch.floor(torch.nan_to_num(s, nan=0.0)).clamp(0, n - 2)
    w = s - i
    i = i.long()
    v0 = torch.gather(values, -1, i)
    v1 = torch.gather(values, -1, i + 1)
    return v0 + w * (v1 - v0)


def _interp_to_grid(pts: torch.Tensor, values: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """Linear interpolation from the points ``pts`` (..., n) with ``values``
    back to the grid ``x`` (n,), extended linearly beyond the end points."""
    pts, order = torch.sort(pts, dim=-1)
    values = torch.gather(values, -1, order)
    n = pts.shape[-1]
    xq = x.expand(pts.shape).contiguous()
    i = (torch.searchsorted(pts.contiguous(), xq, right=True) - 1).clamp(0, n - 2)
    p0 = torch.gather(pts, -1, i)
    p1 = torch.gather(pts, -1, i + 1)
    v0 = torch.gather(values, -1, i)
    v1 = torch.gather(values, -1, i + 1)
    h = p1 - p0
    w = torch.where(h > 0, (xq - p0) / torch.where(h > 0, h, torch.ones_like(h)),
                    torch.zeros_like(h))
    return v0 + w * (v1 - v0)


def _dx_forward_ghost(v: torch.Tensor, dx: float) -> torch.Tensor:
    """v_x by forward differences; at x = 1 the ghost value v_{n} = -v_{n-2}."""
    vx = torch.empty_like(v)
    vx[..., :-1] = (v[..., 1:] - v[..., :-1]) / dx
    vx[..., -1] = (-v[..., -2] - v[..., -1]) / dx
    return vx


def _d2x(v: torch.Tensor, dx: float) -> torch.Tensor:
    """v_xx by central differences at the interior points, 0 at x = 0, 1."""
    vxx = torch.zeros_like(v)
    vxx[..., 1:-1] = (v[..., 2:] - 2 * v[..., 1:-1] + v[..., :-2]) / (dx * dx)
    return vxx


def _action(v, z, kappa, lam, eps, dx, dt):
    """Riemann sum of the action (Han et al. 2024, eq. 50) per signal."""
    vx = _dx_forward_ghost(v, dx)
    vxx = _d2x(v, dx)
    dens = kappa * v * v + lam * vx * vx + eps * vxx * vxx + z * z
    return 0.5 * dx * dt * dens.sum(dim=(-2, -1))


def _action_along(v, dv, z, dz, kappa, lam, eps, dx, dt):
    """Coefficients of A(v + a dv, z + a dz) = c0 + c1 a + c2 a^2 per signal.

    The action is quadratic in (v, z), so the damped steps evaluate it for
    all step lengths from three sums.  ``dv=None`` keeps ``v`` fixed.
    """
    h = 0.5 * dx * dt
    vx, vxx = _dx_forward_ghost(v, dx), _d2x(v, dx)
    c0 = h * (kappa * v * v + lam * vx * vx + eps * vxx * vxx + z * z).sum(dim=(-2, -1))
    c1 = 2 * h * (z * dz).sum(dim=(-2, -1))
    c2 = h * (dz * dz).sum(dim=(-2, -1))
    if dv is not None:
        dvx, dvxx = _dx_forward_ghost(dv, dx), _d2x(dv, dx)
        c1 = c1 + 2 * h * (kappa * v * dv + lam * vx * dvx + eps * vxx * dvxx).sum(dim=(-2, -1))
        c2 = c2 + h * (kappa * dv * dv + lam * dvx * dvx + eps * dvxx * dvxx).sum(dim=(-2, -1))
    return c0, c1, c2


def _v_to_fz(v, f0, f1, x, dx, dt):
    """G_1 of Han et al. (2024), section 4.1.1: optimal (f, z) for fixed v."""
    B, N, n = v.shape
    vx = _dx_forward_ghost(v, dx)
    phi = x.expand(B, n)
    integral = torch.zeros_like(phi)
    phis, Js = [phi], [torch.ones_like(phi)]
    for j in range(N):                                   # forward Euler, eq. 17
        vj = _interp_uniform(v[:, j], phi, dx)
        integral = integral + dt * _interp_uniform(vx[:, j], phi, dx)
        phi = phi + dt * vj
        phis.append(phi)
        Js.append(torch.exp(-integral))
    Phi = torch.stack(phis, 1)                           # (B, N+1, n)
    J = torch.stack(Js, 1)
    nu = torch.cumsum(J[:, :N], 1) * dt                  # left Riemann sums
    de = nu[:, -1]                                       # int_0^1 J ds
    eta = torch.cat([torch.zeros_like(de)[:, None], nu / de[:, None]], 1)
    f1_phi = _interp_uniform(f1, Phi[:, N], dx)          # f_1(Phi(x, 1))
    z_flow = (f1_phi - f0)[:, None] * J[:, :N] / de[:, None]          # eq. 54
    f_flow = (1 - eta) * f0[:, None] + eta * f1_phi[:, None]          # eq. 55
    z = torch.empty_like(z_flow)
    z[:, 0] = z_flow[:, 0]                               # Phi(x, 0) = x
    f = torch.empty_like(f_flow)
    f[:, 0] = f0
    f[:, N] = f1
    if N > 1:
        z[:, 1:] = _interp_to_grid(Phi[:, 1:N], z_flow[:, 1:], x)
        f[:, 1:N] = _interp_to_grid(Phi[:, 1:N], f_flow[:, 1:N], x)
    return f, z


def _f_to_vz(f, kappa, lam, eps, dx, dt):
    """G_2 of Han et al. (2024), sections 4.1.2 and 4.2: optimal (v, z) for fixed f."""
    B, N1, n = f.shape
    N = N1 - 1
    w = torch.zeros(B, N, n, dtype=f.dtype, device=f.device)
    w[..., 1:-1] = (f[:, :N, 2:] - f[:, :N, :-2]) / (2 * dx)     # w_j ~ f_x, central
    ft = (f[:, 1:] - f[:, :N]) / dt                              # tau_j ~ f_t
    c4 = eps / dx ** 4
    c2 = lam / dx ** 2
    m = n - 2
    diag = np.full((m, 1), kappa + 2 * c2 + 6 * c4)
    diag[0] = diag[-1] = kappa + 2 * c2 + 5 * c4                 # ghost v_{-1} = -v_1
    wi = w[..., 1:-1].reshape(-1, m).T.cpu().numpy()             # (m, B*N)
    rhs = -(ft[..., 1:-1].reshape(-1, m).T.cpu().numpy()) * wi
    vi = _penta_solve(np.ascontiguousarray(diag + wi * wi), -c2 - 4 * c4, c4,
                      np.ascontiguousarray(rhs))
    v = torch.zeros_like(w)
    v[..., 1:-1] = torch.from_numpy(vi.T.reshape(B, N, m)).to(w.device)
    z = ft + v * w
    return v, z


def _step(cur: torch.Tensor, new: torch.Tensor, alpha: torch.Tensor) -> torch.Tensor:
    """(1 - alpha) cur + alpha new per signal; cur where alpha = 0, so that a
    rejected non-finite ``new`` does not enter."""
    a = alpha[:, None, None]
    return torch.where(a > 0, (1 - a) * cur + a * new, cur)


def _damped(coef, act, A_cur):
    """Back-tracking step (Han et al. 2024, algorithm 3), per signal.

    ``coef`` are the coefficients of the action along the step (see
    :func:`_action_along`).  The step ``alpha`` is the first of
    ``1, 1/2, ..., 2**-10`` whose action does not exceed ``A_cur``; returns
    ``alpha`` (0 where there is none), the new action and whether a step was
    found.
    """
    c0, c1, c2 = coef
    alpha = torch.zeros_like(A_cur)
    A_new = A_cur.clone()
    found = torch.zeros_like(act)
    a = 1.0
    for _ in range(_N_HALVING + 1):
        At = c0 + a * c1 + a * a * c2
        ok = act & ~found & (At <= A_cur)        # False for a non-finite action
        alpha = torch.where(ok, torch.full_like(alpha, a), alpha)
        A_new = torch.where(ok, At, A_new)
        found = found | ok
        a *= 0.5
    return alpha, A_new, found


def _displacement_path(v0, f0, f1, x, dx, N):
    """Initial path of the code of Han et al. (2024): displacement
    interpolation along x + t (T(x) - x).

    ``v0 = T(x) - x`` ``(M, n)``.  The particle starting at ``x`` moves along
    the straight line to ``T(x)`` with velocity ``v0`` and value
    ``(1 - t) f0(x) + t f1(T(x))``; both are interpolated back to the grid,
    and ``z = f_t + v f_x`` uses the differences of :func:`_f_to_vz`.
    """
    M, n = v0.shape
    dt = 1.0 / N
    T = x + v0
    f1T = _interp_uniform(f1, T, dx)
    v = torch.empty(M, N, n, dtype=v0.dtype, device=v0.device)
    f = torch.empty(M, N + 1, n, dtype=v0.dtype, device=v0.device)
    for j in range(N):
        t = j * dt
        xf = x + t * v0
        v[:, j] = _interp_to_grid(xf, v0, x)
        f[:, j] = _interp_to_grid(xf, (1 - t) * f0 + t * f1T, x)
    f[:, N] = f1
    w = torch.zeros_like(v)
    w[..., 1:-1] = (f[:, :N, 2:] - f[:, :N, :-2]) / (2 * dx)
    z = (f[:, 1:] - f[:, :N]) / dt + v * w
    return v, f, z


def _peak_map(f0: np.ndarray, f1: np.ndarray, k: int, x: np.ndarray) -> np.ndarray:
    """T(x) - x matching the k most prominent maxima (Han et al. 2024, section 4.3)."""
    if k == 0:
        return np.zeros_like(x)
    loc0, _ = find_peaks(f0)
    loc1, _ = find_peaks(f1)
    kk = min(k, len(loc0), len(loc1))
    if kk == 0:
        return np.zeros_like(x)
    p0 = peak_prominences(f0, loc0)[0]
    p1 = peak_prominences(f1, loc1)[0]
    sel0 = np.sort(loc0[np.argsort(-p0, kind="stable")[:kk]])
    sel1 = np.sort(loc1[np.argsort(-p1, kind="stable")[:kk]])
    l0 = np.concatenate([[0.0], x[sel0], [1.0]])
    l1 = np.concatenate([[0.0], x[sel1], [1.0]])
    return np.interp(x, l0, l1) - x


def hv_distance(
    f0: torch.Tensor, f1: torch.Tensor, kappa: float, lam: float, epsilon: float,
    n_path: int, n_iter: int = 15, kmax: int = 6, match_minima: bool = False,
    tol: "float | None" = None, initial_path: str = "displacement",
) -> "tuple[torch.Tensor, torch.Tensor]":
    """Squared HV distance between rows of ``f0`` and ``f1`` and :math:`z(x, 0)`.

    ``f0`` and ``f1`` are ``(M, n)`` samples of the signals on
    :math:`x_i = i/(n-1)`.  Returns the action of the computed path ``(M,)``
    and :math:`z(x_i, 0)` ``(M, n)``, so that the derivative of the action
    with respect to ``f0[:, i]`` is ``-z[:, i] / (n - 1)``.  No autograd
    graph is built.  See the module docstring for the scheme.
    """
    _check_params(kappa, lam, epsilon, n_path, n_iter, kmax, tol, initial_path)
    with torch.no_grad():
        f0 = f0.detach().to(torch.float64)
        f1 = f1.detach().to(torch.float64)
        M, n = f0.shape
        dx = 1.0 / (n - 1)
        dt = 1.0 / n_path
        tol = dx * dt if tol is None else tol
        x = torch.linspace(0.0, 1.0, n, dtype=torch.float64, device=f0.device)
        x_np = x.cpu().numpy()
        f0_np, f1_np = f0.cpu().numpy(), f1.cpu().numpy()

        inits = [(k, 1.0) for k in range(kmax + 1)]
        if match_minima:
            inits += [(k, -1.0) for k in range(1, kmax + 1)]
        best_A = torch.full((M,), float("inf"), dtype=torch.float64, device=f0.device)
        best_z0 = torch.zeros_like(f0)
        for k, sign in inits:                            # algorithm 4
            v0 = np.stack([_peak_map(sign * f0_np[i], sign * f1_np[i], k, x_np)
                           for i in range(M)])
            v0 = torch.as_tensor(v0, dtype=torch.float64, device=f0.device)
            if initial_path == "displacement" and k > 0:
                v, f, z = _displacement_path(v0, f0, f1, x, dx, n_path)
            else:
                v = v0[:, None, :].expand(M, n_path, n).contiguous()
                f, z = _v_to_fz(v, f0, f1, x, dx, dt)
            A = _action(v, z, kappa, lam, epsilon, dx, dt)
            act = torch.ones(M, dtype=torch.bool, device=f0.device)
            for _ in range(n_iter):                      # algorithm 2
                A_start = A
                # f -> (v, z), damped
                V, Z = _f_to_vz(f, kappa, lam, epsilon, dx, dt)
                a1, A1, ok1 = _damped(
                    _action_along(v, V - v, z, Z - z, kappa, lam, epsilon, dx, dt), act, A)
                v, z = _step(v, V, a1), _step(z, Z, a1)
                stop = ~ok1 | ((A1 - A).abs() < tol)
                A = torch.where(act & ok1, A1, A)
                # v -> (f, z), damped
                Fn, Zn = _v_to_fz(v, f0, f1, x, dx, dt)
                a2, A2, ok2 = _damped(
                    _action_along(v, None, z, Zn - z, kappa, lam, epsilon, dx, dt), act, A)
                z, f = _step(z, Zn, a2), _step(f, Fn, a2)
                A = torch.where(act & ok2, A2, A)
                stop = stop | ~ok2 | (A > A_start - tol)
                act = act & ~stop
                if not bool(act.any()):
                    break
            better = A < best_A
            best_A = torch.where(better, A, best_A)
            best_z0 = torch.where(better[:, None], z[:, 0], best_z0)
        return best_A, best_z0


_INITIAL_PATHS = ("flow", "displacement")


def _check_params(kappa, lam, epsilon, n_path, n_iter, kmax, tol, initial_path) -> None:
    if kappa <= 0:
        raise ValueError(f"kappa must be > 0, got {kappa}")
    if lam < 0:
        raise ValueError(f"lam must be >= 0, got {lam}")
    if epsilon <= 0:
        raise ValueError(f"epsilon must be > 0, got {epsilon}")
    if n_path < 1:
        raise ValueError(f"n_path must be >= 1, got {n_path}")
    if n_iter < 0:
        raise ValueError(f"n_iter must be >= 0, got {n_iter}")
    if kmax < 0:
        raise ValueError(f"kmax must be >= 0, got {kmax}")
    if tol is not None and tol < 0:
        raise ValueError(f"tol must be >= 0, got {tol}")
    if initial_path not in _INITIAL_PATHS:
        raise ValueError(f"initial_path must be one of {_INITIAL_PATHS}, got {initial_path!r}")


def _hv_with_gradient(s: torch.Tensor, o: torch.Tensor, opts: dict) -> torch.Tensor:
    """Action per row with the gradient -z(x, 0) dx (Neumann & Yang 2026, eq. 13)."""
    n = s.shape[-1]
    if n < 4:
        raise ValueError(f"the HV scheme needs at least 4 samples per signal, got {n}")
    action, z0 = hv_distance(s, o, **opts)
    action = action.to(s.dtype)
    g = (-z0 / (n - 1)).to(s.dtype)
    lin = (g * s).sum(dim=-1)
    # lin - lin.detach() is exactly zero and carries the gradient.
    return action + (lin - lin.detach())


class _HVBase(BaseFWILoss):
    def __init__(self, kappa, lam, epsilon, n_path, n_iter, kmax, match_minima,
                 tol, initial_path, reduction, mask):
        super().__init__(reduction=reduction, mask=mask)
        _check_params(kappa, lam, epsilon, n_path, n_iter, kmax, tol, initial_path)
        self.kappa = float(kappa)
        self.lam = float(lam)
        self.epsilon = float(epsilon)
        self.n_path = int(n_path)
        self.n_iter = int(n_iter)
        self.kmax = int(kmax)
        self.match_minima = bool(match_minima)
        self.tol = None if tol is None else float(tol)
        self.initial_path = initial_path

    def _opts(self) -> dict:
        return dict(kappa=self.kappa, lam=self.lam, epsilon=self.epsilon,
                    n_path=self.n_path, n_iter=self.n_iter, kmax=self.kmax,
                    match_minima=self.match_minima, tol=self.tol,
                    initial_path=self.initial_path)


class HVLoss(_HVBase):
    """Squared HV metric between synthetic and observed traces
    (Neumann & Yang 2026, eq. 7, with the scheme of Han et al. 2024).

    Each trace is a signal on :math:`[0, 1]`; the misfit of a trace is
    :math:`d_\\mathrm{HV}^2(d_\\mathrm{syn}, d_\\mathrm{obs})` and its gradient
    :math:`-z(x, 0)\\,\\Delta x` (eq. 13).  See the module docstring.

    Parameters
    ----------
    kappa, lam, epsilon
        Weights of :math:`v^2`, :math:`v_x^2` and :math:`v_{xx}^2` in the
        action.  Defaults ``1e-4``, ``1e-4``, ``1e-12`` (Neumann & Yang 2026,
        Marmousi example); they scale with the squared amplitude of the data.
    n_path
        Number of steps in the path time :math:`t` (required): at least a
        few times :math:`v^2/(2W^2)` for shifts :math:`v` and features of
        width :math:`W`, both as fractions of the record.  Cost and memory
        grow linearly with it.
    n_iter
        Iterations per initialisation (default 15, Neumann & Yang 2026).
    kmax
        Largest number of matched peaks in the initialisations
        (default 6, Neumann & Yang 2026).
    match_minima
        Also try matching the minima of the traces.
    tol
        Stop when the action changes by less than ``tol`` in one iteration
        (default :math:`\\Delta x\\,\\Delta t`, as in the code of Han et al.).
    initial_path
        Path built from the peak matching :math:`T` for :math:`k > 0`:
        ``"displacement"`` (default) moves each point along the straight
        line from :math:`x` to :math:`T(x)` (code of Han et al. 2024);
        ``"flow"`` is :math:`G_1(T(x) - x)` with the velocity constant in
        time (their section 4.3).  See the module docstring.
    reduction, mask
        See :class:`BaseFWILoss`.
    """

    def __init__(
        self,
        kappa: float = 1e-4,
        lam: float = 1e-4,
        epsilon: float = 1e-12,
        *,
        n_path: int,
        n_iter: int = 15,
        kmax: int = 6,
        match_minima: bool = False,
        tol: "float | None" = None,
        initial_path: str = "displacement",
        reduction: str = "mean",
        mask: "torch.Tensor | None" = None,
    ) -> None:
        super().__init__(kappa, lam, epsilon, n_path, n_iter, kmax, match_minima,
                         tol, initial_path, reduction, mask)

    def forward(self, syn: torch.Tensor, obs: torch.Tensor) -> torch.Tensor:
        s, o, index, ntr = self._live_traces(syn, obs)
        if s.shape[0] == 0:
            return self._reduce_traces(s.sum(dim=-1), index, ntr)
        return self._reduce_traces(_hv_with_gradient(s, o, self._opts()), index, ntr)


class FrequencyHVLoss(_HVBase):
    """Complex HV metric of the spectra along the receiver axis
    (Zeng et al. 2025, section II-F).

    For each shot, component and selected frequency the one-sided spectra
    of the synthetic and observed gathers are signals over the receivers,
    mapped to :math:`[0, 1]`; the misfit is
    :math:`d_\\mathrm{HV}^2(\\Re D_s, \\Re D_o) + d_\\mathrm{HV}^2(\\Im D_s, \\Im D_o)`.
    See the module docstring.

    Parameters
    ----------
    kappa, lam, epsilon
        Weights in the action.  Defaults ``1e-10``, ``1e-10``, ``1e-7``
        (Zeng et al. 2025, section II-G).
    freq_band
        Inclusive range of FFT indices ``(k0, k1)``; ``None`` uses all.
    n_path, n_iter, kmax, match_minima, tol, initial_path
        As in :class:`HVLoss`.
    reduction, mask
        ``"mean"`` averages over shots, components and selected frequencies;
        ``"none"`` returns ``(ns, n_freq, nc)``.  See :class:`BaseFWILoss`.
    """

    def __init__(
        self,
        kappa: float = 1e-10,
        lam: float = 1e-10,
        epsilon: float = 1e-7,
        freq_band: "tuple[int, int] | None" = None,
        *,
        n_path: int,
        n_iter: int = 15,
        kmax: int = 6,
        match_minima: bool = False,
        tol: "float | None" = None,
        initial_path: str = "displacement",
        reduction: str = "mean",
        mask: "torch.Tensor | None" = None,
    ) -> None:
        super().__init__(kappa, lam, epsilon, n_path, n_iter, kmax, match_minima,
                         tol, initial_path, reduction, mask)
        self.freq_band = tuple(int(k) for k in freq_band) if freq_band is not None else None

    def forward(self, syn: torch.Tensor, obs: torch.Tensor) -> torch.Tensor:
        syn_c, obs_c, _keep = self._mute(syn, obs)
        Ds = torch.fft.rfft(syn_c, dim=-3)                       # (ns, nf, nr, nc)
        Do = torch.fft.rfft(obs_c, dim=-3)
        idx = _band_mask(Ds.shape[-3], self.freq_band, device=Ds.device).nonzero(as_tuple=True)[0]
        Ds = Ds.index_select(-3, idx).transpose(-1, -2)          # (ns, nk, nc, nr)
        Do = Do.index_select(-3, idx).transpose(-1, -2)
        shape = Ds.shape[:-1]
        nr = Ds.shape[-1]
        s = torch.cat([Ds.real.reshape(-1, nr), Ds.imag.reshape(-1, nr)])
        o = torch.cat([Do.real.reshape(-1, nr), Do.imag.reshape(-1, nr)])
        per = _hv_with_gradient(s, o, self._opts()).reshape((2,) + tuple(shape)).sum(0)
        if self.reduction == "sum":
            return per.sum()
        if self.reduction == "mean":
            return per.mean()
        return per


def hv_loss(syn, obs, **kw) -> torch.Tensor:
    """Functional form of :class:`HVLoss`."""
    return HVLoss(**kw)(syn, obs)


def frequency_hv_loss(syn, obs, **kw) -> torch.Tensor:
    """Functional form of :class:`FrequencyHVLoss`."""
    return FrequencyHVLoss(**kw)(syn, obs)
