"""Soft-DTW (differentiable dynamic time warping) misfit.

With the generalised minimum

.. math::

    \\min{}^\\gamma\\{a_1, \\dots, a_n\\} = -\\gamma \\log \\sum_{i=1}^{n} e^{-a_i/\\gamma}
    \\quad\\text{(Cuturi \\& Blondel 2017, section 2.1; Chen et al. 2022, eq. 4)},

soft-DTW between two series is

.. math::

    \\mathrm{dtw}_\\gamma(x, y) = \\min{}^\\gamma\\{\\langle A, \\Delta(x, y)\\rangle,\\ A \\in \\mathcal A_{n,m}\\}
    \\quad\\text{(Cuturi \\& Blondel 2017, section 2.1; Chen et al. 2022, eq. 3)},

where :math:`\\mathcal A_{n,m}` is the set of monotone alignment matrices and
:math:`\\Delta_{ij} = (x_i - y_j)^2` is the squared difference of two samples.
The two definitions carry no equation number in Cuturi & Blondel (2017).
The value is computed by the forward recursion

.. math::

    r_{i,j} = \\Delta_{ij} + \\min{}^\\gamma\\{r_{i-1,j-1},\\ r_{i-1,j},\\ r_{i,j-1}\\},
    \\qquad r_{0,0} = 0,\\quad r_{i,0} = r_{0,j} = \\infty

(Cuturi & Blondel 2017, algorithm 1, lines 2 and 5; Chen et al. 2022,
eq. 6), with :math:`\\mathrm{dtw}_\\gamma = r_{n,m}`.  The gradient with
respect to :math:`\\Delta` is the expected alignment matrix
:math:`E = \\partial \\mathrm{dtw}_\\gamma / \\partial \\Delta`, computed by the
backward recursion

.. math::

    e_{i,j} = e_{i+1,j}\\,a_{i,j} + e_{i,j+1}\\,b_{i,j} + e_{i+1,j+1}\\,c_{i,j},
    \\qquad a_{i,j} = e^{(r_{i+1,j} - r_{i,j} - \\Delta_{i+1,j})/\\gamma},

with :math:`b` and :math:`c` defined in the same way for the cells
:math:`(i, j+1)` and :math:`(i+1, j+1)` (Cuturi & Blondel 2017, algorithm 2).
Forward and backward each take :math:`O(nm)` operations and memory.

With ``divergence=True`` (default) the value is

.. math::

    D_\\gamma(x, y) = \\mathrm{dtw}_\\gamma(x, y)
        - \\tfrac12\\bigl[\\mathrm{dtw}_\\gamma(x, x) + \\mathrm{dtw}_\\gamma(y, y)\\bigr],

the soft-DTW divergence :math:`D^C_\\gamma` of Blondel, Mensch & Vert (2021,
section 3; unnumbered).  It is zero for :math:`x = y` by construction.  The
paper proves that it is non-negative and zero only for :math:`x = y` for two
other costs (its eqs. 11 and 12, Proposition 3).  For the squared Euclidean
cost used here it proves only that :math:`x = y` is a stationary point
(Proposition 4) and conjectures non-negativity.

With ``penalty`` :math:`\\lambda > 0` the value is the penalised distance

.. math::

    \\varepsilon_{\\gamma,\\lambda} = \\mathrm{dtw}_\\gamma + \\lambda\\langle E, I\\rangle,
    \\qquad I_{ij} = \\frac{(i - j)^2}{n_t^2}
    \\quad\\text{(Chen et al. 2022, eq. 8; Le Guen \\& Thome 2019, eq. 3)},

where :math:`E` is the expected alignment matrix.
:math:`\\phi = \\langle E, I\\rangle` is the directional derivative of
:math:`\\mathrm{dtw}_\\gamma` along :math:`I`.  It is computed by the
directional forward recursion

.. math::

    v_{i,j} = I_{ij} + q^{(1)}_{i,j} v_{i-1,j} + q^{(2)}_{i,j} v_{i,j-1}
            + q^{(3)}_{i,j} v_{i-1,j-1},
    \\qquad \\phi = v_{n,m},

where :math:`q^{(\\cdot)}_{i,j}` are the weights
:math:`e^{(r_{i,j} - \\Delta_{ij} - r_{\\text{pred}})/\\gamma}` of the three
predecessors.  Its gradient :math:`\\partial\\phi/\\partial\\Delta`, the
Hessian of :math:`\\mathrm{dtw}_\\gamma` applied to :math:`I`, comes from
the directional backward recursion (Mensch & Blondel 2018, section 3.4
and algorithm 6; Chen et al. 2022, eqs. 16-18 and 26).  The adjoint source
is Chen et al. (2022), eq. 27.  Both recursions cost
:math:`O(nm)` like the value.

With ``sharp=True`` :math:`\\mathrm{dtw}_\\gamma` is replaced by the sharp
soft-DTW

.. math::

    \\mathrm{sharp}_\\gamma(\\Delta) = \\langle E_\\gamma(\\Delta), \\Delta\\rangle
    \\quad\\text{(Blondel, Mensch \\& Vert 2021, eq. 14)},

the cost of the expected alignment without the entropy term that soft-DTW
adds to it.  It is the directional derivative of
:math:`\\mathrm{dtw}_\\gamma` along :math:`\\Delta` itself, computed by the
directional forward recursion above with :math:`I = \\Delta`, and its
gradient is :math:`E + \\nabla^2\\mathrm{dtw}_\\gamma(\\Delta)\\,\\Delta`
(their eq. 15) from the directional backward recursion.  With
``divergence=True`` the value is the sharp divergence
:math:`S_\\gamma(x, y) = \\mathrm{sharp}_\\gamma(x, y) -
\\tfrac12[\\mathrm{sharp}_\\gamma(x, x) + \\mathrm{sharp}_\\gamma(y, y)]`
(section 3, unnumbered), for which :math:`x = y` is a stationary point
(Proposition 4) and which tends to the DTW divergence as :math:`\\gamma \\to
0` and to the mean-cost divergence as :math:`\\gamma \\to \\infty`
(Proposition 5).  It costs about 1.7 times the soft-DTW.

With ``band`` :math:`r`, cells with :math:`|i - j| > r` are left out of all
recursions (:math:`r_{i,j} = \\infty`): the adjustment window of Sakoe &
Chiba (1978, eq. 21), with the soft minimum in place of the minimum.

Differences from the paper
--------------------------
* The default output is the divergence :math:`D_\\gamma`, not
  :math:`\\mathrm{dtw}_\\gamma`.  Cuturi & Blondel (2017) and Chen et al. (2022)
  use :math:`\\mathrm{dtw}_\\gamma`, which can be negative.  ``divergence=False``
  gives :math:`\\mathrm{dtw}_\\gamma`.
* With ``normalize_by_length=True`` (default) the value is divided by
  :math:`n_t`.  Neither paper has this factor.
* Of the two priors that Chen et al. (2022) give for eq. 8, only
  :math:`I_{ij} = (i - j)^2/n_t^2` is implemented; :math:`I = C`
  (Blondel et al. 2021) is not.  Chen et al. (2022) do not say which prior
  their figures use.  ``penalty > 0`` requires ``divergence=False``: eq. 8
  is defined for :math:`\\mathrm{dtw}_\\gamma`, not for the divergence.
* ``band`` is not in Cuturi & Blondel (2017) or Chen et al. (2022).
* Blondel et al. (2021) use the cost :math:`\\tfrac12(x_i - y_j)^2` (their
  cost (1)).  Since :math:`\\mathrm{dtw}_{2\\gamma}(2C) = 2\\,\\mathrm{dtw}_\\gamma(C)`,
  and the same for the sharp soft-DTW and the divergences, their
  :math:`\\gamma` corresponds to ``gamma`` :math:`= 2\\gamma` here, with twice
  their value.
* Sharp soft-DTW: eq. 15 of Blondel et al. (2021) writes the gradient as
  :math:`E + \\tfrac1\\gamma\\nabla^2\\mathrm{dtw}_\\gamma\\,C`, with their
  :math:`\\nabla^2` defined without the factor :math:`1/\\gamma` (their
  appendix, algorithm 4 and eq. B.6, :math:`\\nabla^2 = -\\mathrm{Cov}`).
  The two are the same gradient; the directional backward recursion here
  returns the Hessian product with the :math:`1/\\gamma` included.
  ``sharp=True`` cannot be combined with ``penalty``.
* Both recursions run over the anti-diagonals :math:`i + j = k`, whose cells
  do not depend on each other, so each step updates a whole anti-diagonal.
  Cuturi & Blondel (2017) loop over :math:`i` and :math:`j`; the cells and
  their values are the same.
* :math:`\\gamma` has the units of the squared amplitude and the data are not
  normalised, so the effect of the default ``gamma=1`` depends on the
  amplitude scale of the data.
* The soft minimum is evaluated with ``logsumexp``, which serves the same
  purpose as the overflow-free form of Chen et al. (2022), eq. 5.
* The mask is applied as a mute and fully masked traces are skipped.
  ``reduction="mean"`` averages over the live traces.

Equation numbers follow the arXiv version of Cuturi & Blondel (arXiv:1703.01541)
and the published version of Chen et al. (2022).

References
----------
* Cuturi, M. & Blondel, M. (2017). *Soft-DTW: a differentiable loss
  function for time-series.*  **ICML**, PMLR 70, 894-903.  arXiv:1703.01541
* Chen, F., Peter, D. & Ravasi, M. (2022). *Cycle-skipping mitigation
  using misfit measurements based on differentiable dynamic time
  warping.*  **Geophysics** 87 (4), R325-R335.
  doi:10.1190/geo2021-0598.1  (arXiv:2109.04402)
* Blondel, M., Mensch, A. & Vert, J.-P. (2021). *Differentiable divergences
  between time series.*  **AISTATS**, PMLR 130.  arXiv:2010.08354
* Ma, Y. & Hale, D. (2013). *Wave-equation reflection traveltime
  inversion with dynamic warping and full-waveform inversion.*
  **Geophysics** 78 (6), R223-R233.  doi:10.1190/geo2013-0004.1
"""

from __future__ import annotations

import torch

from .base import BaseFWILoss


def _soft_min(a: torch.Tensor, b: torch.Tensor, c: torch.Tensor, gamma: float) -> torch.Tensor:
    """Soft-min of three tensors with temperature gamma.

    soft-min_gamma(a, b, c) = -gamma * log(exp(-a/gamma) + exp(-b/gamma) + exp(-c/gamma))
    (Cuturi & Blondel 2017, section 2.1; Chen et al. 2022, eq. 4).
    """
    # Stack to (N, 3) then logsumexp for numerical stability.
    stack = torch.stack([-a / gamma, -b / gamma, -c / gamma], dim=-1)
    return -gamma * torch.logsumexp(stack, dim=-1)


def _diagonal(
    k: int, n: int, m: int, device: torch.device, band: "int | None" = None
) -> "tuple[torch.Tensor, torch.Tensor]":
    """Row and column indices ``(i, j)``, 1-based, of the anti-diagonal
    ``i + j = k``, restricted to :math:`|i - j| \\le` ``band`` when given
    (adjustment window of Sakoe & Chiba 1978, eq. 8)."""
    i = torch.arange(max(1, k - m), min(n, k - 1) + 1, device=device)
    j = k - i
    if band is not None:
        keep = (i - j).abs() <= band
        i, j = i[keep], j[keep]
    return i, j


def _soft_dtw_table(D: torch.Tensor, gamma: float, band: "int | None" = None) -> torch.Tensor:
    """Padded table ``R`` of the forward recursion (Cuturi & Blondel 2017,
    algorithm 1), ``(N, n + 2, m + 2)``, with ``R[:, n, m]`` the soft-DTW value.

    Cells outside the band, row ``n + 1`` and column ``m + 1`` are left at
    ``+inf``.  No autograd graph is built.
    """
    N, n, m = D.shape
    # +inf on the boundary and R[0, 0] = 0 (algorithm 1, line 2).
    R = torch.full((N, n + 2, m + 2), float("inf"), device=D.device, dtype=D.dtype)
    R[:, 0, 0] = 0.0
    for k in range(2, n + m + 1):
        i, j = _diagonal(k, n, m, D.device, band)
        if i.numel() == 0:
            continue
        # Algorithm 1, line 5; Chen et al. 2022, eq. 6.
        R[:, i, j] = D[:, i - 1, j - 1] + _soft_min(
            R[:, i - 1, j], R[:, i, j - 1], R[:, i - 1, j - 1], gamma
        )
    return R


def _padded(D: torch.Tensor, R: torch.Tensor, band: "int | None"):
    """``D`` and ``R`` padded for the backward recursions.

    Algorithm 2, lines 2-4 of Cuturi & Blondel (2017): delta = 0 and
    r = -inf on row n + 1 and column m + 1, r_{n+1,m+1} = r_{n,m}.  Cells
    outside the band are treated like that border, so that they take no
    part in the recursions.
    """
    N, n, m = D.shape
    Dp = D.new_zeros(N, n + 2, m + 2)
    Dp[:, 1:n + 1, 1:m + 1] = D
    Rp = R.clone()
    if band is not None:
        idx = torch.arange(n + 2, device=D.device)
        jdx = torch.arange(m + 2, device=D.device)
        out = (idx[:, None] - jdx[None, :]).abs() > band
        out[0, 0] = False
        Rp[:, out] = -float("inf")
        Dp[:, out] = 0.0
    Rp[:, n + 1, :] = -float("inf")
    Rp[:, :, m + 1] = -float("inf")
    Rp[:, n + 1, m + 1] = R[:, n, m]
    return Dp, Rp


def _soft_dtw_directional(
    D: torch.Tensor, R: torch.Tensor, Z: torch.Tensor, gamma: float, band: "int | None"
) -> torch.Tensor:
    """Directional derivative of every subproblem along ``Z``,
    :math:`\\dot v_{i,j} = Z_{i,j} + \\sum_p q_{(i,j),p}\\,\\dot v_p`, by the
    forward recursion of Mensch & Blondel (2018, section 3; Chen et al. 2022,
    eq. 17).  :math:`q_{(i,j),p}` is the weight of parent ``p`` in the soft
    minimum of cell ``(i, j)``.  Returns the padded table, with
    :math:`\\dot v_{n,m} = \\langle E, Z\\rangle`.
    """
    N, n, m = D.shape
    V = D.new_zeros(N, n + 2, m + 2)
    for k in range(2, n + m + 1):
        i, j = _diagonal(k, n, m, D.device, band)
        if i.numel() == 0:
            continue
        smin = R[:, i, j] - D[:, i - 1, j - 1]          # soft minimum of the parents
        q1 = torch.exp((smin - R[:, i - 1, j]) / gamma)
        q2 = torch.exp((smin - R[:, i, j - 1]) / gamma)
        q3 = torch.exp((smin - R[:, i - 1, j - 1]) / gamma)
        V[:, i, j] = (Z[:, i - 1, j - 1] + q1 * V[:, i - 1, j]
                      + q2 * V[:, i, j - 1] + q3 * V[:, i - 1, j - 1])
    return V


def _soft_dtw_alignment(
    D: torch.Tensor,
    R: torch.Tensor,
    gamma: float,
    band: "int | None" = None,
    Z: "torch.Tensor | None" = None,
    V: "torch.Tensor | None" = None,
):
    """Expected alignment matrix ``E = d dtw_gamma / d D``, ``(N, n, m)``, by
    the backward recursion of Cuturi & Blondel (2017), algorithm 2.

    ``R`` is the table returned by :func:`_soft_dtw_table`.  With ``Z`` and
    the table ``V`` of :func:`_soft_dtw_directional`, also returns
    :math:`\\dot E = \\nabla^2_D \\mathrm{dtw}_\\gamma\\,Z`, the gradient of
    :math:`\\langle E, Z\\rangle`, from the derivative of the same recursion
    along ``Z`` (Mensch & Blondel 2018, section 3.4 and algorithm 6; Chen et al. 2022,
    eqs. 18-26):
    :math:`\\dot e_p = \\sum_c (\\dot q_{c,p} e_c + q_{c,p} \\dot e_c)` with
    :math:`\\dot q_{c,p} = -q_{c,p}(\\dot v_p - \\dot v_c + Z_c)/\\gamma`.
    """
    N, n, m = D.shape
    Dp, Rp = _padded(D, R, band)
    E = D.new_zeros(N, n + 2, m + 2)
    E[:, n + 1, m + 1] = 1.0
    hvp = Z is not None
    if hvp:
        Zp = D.new_zeros(N, n + 2, m + 2)
        Zp[:, 1:n + 1, 1:m + 1] = Z
        Vp = V.clone()
        Vp[:, n + 1, m + 1] = V[:, n, m]       # the end cell is the only parent
        Ed = D.new_zeros(N, n + 2, m + 2)
    for k in range(n + m, 1, -1):
        i, j = _diagonal(k, n, m, D.device, band)
        if i.numel() == 0:
            continue
        r = Rp[:, i, j]
        # Algorithm 2, lines 7-9.
        a = torch.exp((Rp[:, i + 1, j] - r - Dp[:, i + 1, j]) / gamma)
        b = torch.exp((Rp[:, i, j + 1] - r - Dp[:, i, j + 1]) / gamma)
        c = torch.exp((Rp[:, i + 1, j + 1] - r - Dp[:, i + 1, j + 1]) / gamma)
        E[:, i, j] = E[:, i + 1, j] * a + E[:, i, j + 1] * b + E[:, i + 1, j + 1] * c
        if hvp:
            v = Vp[:, i, j]
            da = -a * (v - Vp[:, i + 1, j] + Zp[:, i + 1, j]) / gamma
            db = -b * (v - Vp[:, i, j + 1] + Zp[:, i, j + 1]) / gamma
            dc = -c * (v - Vp[:, i + 1, j + 1] + Zp[:, i + 1, j + 1]) / gamma
            Ed[:, i, j] = (da * E[:, i + 1, j] + a * Ed[:, i + 1, j]
                           + db * E[:, i, j + 1] + b * Ed[:, i, j + 1]
                           + dc * E[:, i + 1, j + 1] + c * Ed[:, i + 1, j + 1])
    if hvp:
        return E[:, 1:n + 1, 1:m + 1], Ed[:, 1:n + 1, 1:m + 1]
    return E[:, 1:n + 1, 1:m + 1]


class _SoftDTWFunction(torch.autograd.Function):
    """Soft-DTW value, plus ``lam`` times its directional derivative along
    ``Z`` when ``Z`` is given (Chen et al. 2022, eq. 8), with the gradient of
    algorithm 2 (Cuturi & Blondel 2017) and of Mensch & Blondel (2018)."""

    @staticmethod
    def forward(ctx, D, gamma, band, Z, lam):
        R = _soft_dtw_table(D, gamma, band)
        n, m = D.shape[-2:]
        value = R[:, n, m].clone()
        V = None
        if Z is not None:
            V = _soft_dtw_directional(D, R, Z, gamma, band)
            value = value + lam * V[:, n, m]
        ctx.save_for_backward(D, R, Z, V)
        ctx.gamma, ctx.band, ctx.lam = gamma, band, lam
        return value

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        D, R, Z, V = ctx.saved_tensors
        if Z is None:
            G = _soft_dtw_alignment(D, R, ctx.gamma, ctx.band)
        else:
            E, Ed = _soft_dtw_alignment(D, R, ctx.gamma, ctx.band, Z, V)
            G = E + ctx.lam * Ed
        return grad_out.reshape(-1, 1, 1) * G, None, None, None, None


class _SharpFunction(torch.autograd.Function):
    """Sharp soft-DTW :math:`\\langle E_\\gamma(D), D\\rangle` (Blondel, Mensch &
    Vert 2021, eq. 14): the directional derivative of soft-DTW along ``D``
    itself, with the gradient :math:`E + \\nabla^2_D\\mathrm{dtw}_\\gamma\\,D`
    (their eq. 15)."""

    @staticmethod
    def forward(ctx, D, gamma, band):
        R = _soft_dtw_table(D, gamma, band)
        V = _soft_dtw_directional(D, R, D, gamma, band)
        n, m = D.shape[-2:]
        ctx.save_for_backward(D, R, V)
        ctx.gamma, ctx.band = gamma, band
        return V[:, n, m].clone()

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        D, R, V = ctx.saved_tensors
        E, Ed = _soft_dtw_alignment(D, R, ctx.gamma, ctx.band, D, V)
        return grad_out.reshape(-1, 1, 1) * (E + Ed), None, None


def _sharp_forward(D: torch.Tensor, gamma: float, band: "int | None" = None) -> torch.Tensor:
    """Sharp soft-DTW per batch entry (Blondel, Mensch & Vert 2021, eq. 14)."""
    return _SharpFunction.apply(D, gamma, band)


def _soft_dtw_forward(
    D: torch.Tensor,
    gamma: float,
    band: "int | None" = None,
    Z: "torch.Tensor | None" = None,
    lam: float = 0.0,
) -> torch.Tensor:
    """Soft-DTW value per batch entry (Cuturi & Blondel 2017, algorithm 1;
    Chen et al. 2022, eq. 6), differentiable with respect to ``D`` through
    the backward recursion of algorithm 2.

    Parameters
    ----------
    D
        Pointwise cost ``(N, nt_s, nt_o)``.
    gamma
        Soft-min temperature; ``gamma -> 0`` recovers classical DTW.
    band
        Adjustment window :math:`|i - j| \\le` ``band`` (Sakoe & Chiba 1978,
        eq. 8), or ``None`` for no window.
    Z, lam
        With ``Z`` ``(N, nt_s, nt_o)``, add ``lam`` times
        :math:`\\langle \\partial \\mathrm{dtw}_\\gamma/\\partial D, Z\\rangle`
        (Chen et al. 2022, eq. 8).

    Returns
    -------
    ``(N,)`` value per batch entry.
    """
    return _SoftDTWFunction.apply(D, gamma, band, Z, float(lam))


class SoftDTWLoss(BaseFWILoss):
    """Soft-DTW misfit (Cuturi & Blondel 2017, algorithm 1), by default in
    its divergence form and divided by the trace length.

    Parameters
    ----------
    gamma
        Soft-min temperature, in units of squared amplitude.  ``gamma -> 0``
        tends to classical DTW (not differentiable).  Default 1.
    normalize_by_length
        If True (default), divide the per-trace cost by ``nt`` so the
        loss does not scale with trace length.  Cuturi & Blondel (2017)
        define soft-DTW without this normalisation.
    divergence
        If True (default), return the soft-DTW divergence of Blondel,
        Mensch & Vert (2021, section 3),

        .. math::

            D_\\gamma(x, y) = \\mathrm{sDTW}_\\gamma(x, y)
                - \\tfrac{1}{2}\\bigl[\\mathrm{sDTW}_\\gamma(x, x)
                + \\mathrm{sDTW}_\\gamma(y, y)\\bigr].

        which is zero for :math:`x = y`.  Setting ``divergence=False``
        returns :math:`\\mathrm{dtw}_\\gamma` of Cuturi & Blondel (2017),
        which can be negative for ``gamma > 0`` because the soft minimum
        runs over all alignment paths.
    band
        Adjustment window of Sakoe & Chiba (1978, eq. 8): only cells with
        :math:`|i - j| \\le` ``band`` (samples) enter the recursion, so a
        sample is never aligned with one more than ``band`` samples away.
        ``None`` (default) allows every alignment.
    penalty
        Weight :math:`\\lambda` of the warping-path penalty of Chen et al.
        (2022, eq. 8),
        :math:`\\mathrm{dtw}_\\gamma + \\lambda\\langle W^*, I\\rangle` with
        :math:`W^* = \\partial\\mathrm{dtw}_\\gamma/\\partial\\Delta` and
        :math:`I_{ij} = (i - j)^2/n_t^2` (Le Guen & Thome 2019).  Default 0.
        Eq. 8 is written for :math:`\\mathrm{dtw}_\\gamma`, so a positive
        ``penalty`` needs ``divergence=False``.
    sharp
        If True, replace :math:`\\mathrm{dtw}_\\gamma` by the sharp soft-DTW
        :math:`\\mathrm{sharp}_\\gamma = \\langle E_\\gamma(\\Delta), \\Delta\\rangle`
        of Blondel, Mensch & Vert (2021, eq. 14), the cost of the expected
        alignment without the entropy term; with ``divergence=True`` the
        value is their sharp divergence :math:`S_\\gamma`.  It costs about
        1.7 times the soft-DTW.  Default False.  Not combined with ``penalty``.
    reduction, mask
        See :class:`BaseFWILoss`.  The mask is applied as a mute; traces that
        are masked everywhere are skipped.
    """

    def __init__(
        self,
        gamma: float = 1.0,
        normalize_by_length: bool = True,
        divergence: bool = True,
        band: "int | None" = None,
        penalty: float = 0.0,
        sharp: bool = False,
        reduction: str = "mean",
        mask: "torch.Tensor | None" = None,
    ) -> None:
        super().__init__(reduction=reduction, mask=mask)
        if gamma <= 0:
            raise ValueError(f"gamma must be > 0, got {gamma}")
        if band is not None and (int(band) != band or band < 0):
            raise ValueError(f"band must be an integer >= 0 or None, got {band}")
        if penalty < 0:
            raise ValueError(f"penalty must be >= 0, got {penalty}")
        if penalty > 0 and divergence:
            raise ValueError(
                "penalty (Chen et al. 2022, eq. 8) is defined for dtw_gamma; "
                "pass divergence=False"
            )
        if penalty > 0 and sharp:
            raise ValueError(
                "penalty (Chen et al. 2022, eq. 8) is defined for dtw_gamma, "
                "not for the sharp soft-DTW"
            )
        self.gamma = float(gamma)
        self.normalize_by_length = bool(normalize_by_length)
        self.divergence = bool(divergence)
        self.band = int(band) if band is not None else None
        self.penalty = float(penalty)
        self.sharp = bool(sharp)

    def forward(self, syn: torch.Tensor, obs: torch.Tensor) -> torch.Tensor:
        s, o, _index, _ntr = self._live_traces(syn, obs)
        if s.shape[0] == 0:
            return self._reduce_traces(s.sum(dim=-1), _index, _ntr)
        N, nt = s.shape

        # Pointwise cost matrix Delta[i, j] = (s[i] - o[j])^2 per trace
        # (squared Euclidean cost; Chen et al. 2022, text after eq. 1).
        D_so = (s.unsqueeze(-1) - o.unsqueeze(-2)) ** 2

        D = D_so
        if self.divergence:
            # The three terms of the divergence in one batched recursion.
            D_ss = (s.unsqueeze(-1) - s.unsqueeze(-2)) ** 2
            D_oo = (o.unsqueeze(-1) - o.unsqueeze(-2)) ** 2
            D = torch.cat([D_so, D_ss, D_oo], dim=0)
        if self.sharp:
            # Sharp soft-DTW (Blondel, Mensch & Vert 2021, eq. 14).
            value = _sharp_forward(D, self.gamma, self.band)
        else:
            Z = None
            if self.penalty > 0:
                # Prior of Chen et al. 2022, text after eq. 8 (Le Guen & Thome 2019).
                k = torch.arange(nt, device=s.device, dtype=s.dtype)
                Z = ((k[:, None] - k[None, :]) ** 2 / nt ** 2).expand(N, nt, nt)
            value = _soft_dtw_forward(D, self.gamma, self.band, Z, self.penalty)
        # Soft-DTW and sharp divergences (Blondel, Mensch & Vert 2021, section 3).
        if self.divergence:
            per_trace = value[:N] - 0.5 * (value[N:2 * N] + value[2 * N:])
        else:
            per_trace = value
        if self.normalize_by_length:
            per_trace = per_trace / nt

        return self._reduce_traces(per_trace, _index, _ntr)


def soft_dtw_loss(
    syn,
    obs,
    gamma: float = 1.0,
    normalize_by_length: bool = True,
    divergence: bool = True,
    band: "int | None" = None,
    penalty: float = 0.0,
    sharp: bool = False,
    reduction: str = "mean",
) -> torch.Tensor:
    """Functional form of :class:`SoftDTWLoss`."""
    return SoftDTWLoss(
        gamma=gamma,
        normalize_by_length=normalize_by_length,
        divergence=divergence,
        band=band,
        penalty=penalty,
        sharp=sharp,
        reduction=reduction,
    )(syn, obs)


__all__ = ["SoftDTWLoss", "soft_dtw_loss"]
