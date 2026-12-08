"""Cauchy, Tukey biweight and Geman-McClure misfits.

All three act on the residual sample
:math:`r = d_{\\mathrm{syn}} - d_{\\mathrm{obs}}` with a scale :math:`c > 0`.

**Cauchy** (:class:`CauchyLoss`)

.. math::

    \\rho^{\\text{Cauchy}}_{c}(r) = \\tfrac{c^2}{2}\\,\\log\\bigl(1 + (r/c)^2\\bigr)
        = c^2\\, W_{\\text{Cauchy}}, \\qquad
    W_{\\text{Cauchy}} = \\tfrac{1}{2}\\ln\\bigl\\{1 + [(d - f(m))/\\sigma]^2\\bigr\\}
    \\quad\\text{(Crase et al. 1990, eq. 4)}

with :math:`\\sigma = c`.  The derivative with respect to the residual is
:math:`r / (1 + (r/c)^2)`, which is :math:`c^2` times the weighted residual
of Crase et al. (1990, eq. 14).

**Tukey biweight** (:class:`TukeyLoss`)

.. math::

    \\rho^{\\text{Tukey}}_{c}(r) =
        \\begin{cases}
            \\tfrac{c^2}{6}\\Bigl(1 - \\bigl[1 - (r/c)^2\\bigr]^3\\Bigr) & |r| \\le c \\\\
            \\tfrac{c^2}{6} & |r| > c
        \\end{cases}

The derivative is :math:`r\\,[1 - (r/c)^2]^2` for :math:`|r| \\le c` and zero
beyond, i.e. :math:`c\\,\\psi(r/c)` with :math:`\\psi(u) = u\\,w(u)` and the
biweight :math:`w(u) = (1 - u^2)^2` for :math:`|u| \\le 1`, zero else
(Beaton & Tukey 1974, section 7, p. 151).  The paper gives :math:`\\psi` and
:math:`w` only; the value above is the integral of the derivative.

**Geman-McClure** (:class:`GemanMcClureLoss`)

.. math::

    \\rho^{\\text{GM}}_{c}(r) = c^2\\,\\frac{(r/c)^2}{1 + (r/c)^2}
        = c^2\\, \\varphi_{GM}(r/c),

where :math:`\\varphi_{GM}(t) = t^2/(1 + t^2)` is the form quoted by
Charbonnier et al. (1997, Table I).  Geman & McClure (1985, eq. 4.3) write
:math:`\\Phi(\\xi) = -1/\\bigl(1 + (\\xi/\\delta)^2\\bigr)`; with
:math:`\\delta = c` the loss is :math:`c^2\\,(\\Phi + 1)`, so the two differ by
an additive constant and the factor :math:`c^2`.

For :math:`|r| \\ll c` the Cauchy and Tukey losses tend to
:math:`\\tfrac{1}{2} r^2` and the Geman-McClure loss tends to :math:`r^2`.
For :math:`|r| \\to \\infty` the derivative of all three tends to zero
(it is exactly zero for Tukey when :math:`|r| > c`).

Differences from the paper
--------------------------
``CauchyLoss``

* The value is :math:`c^2` times Crase et al. (1990, eq. 4), so that the
  small-residual limit is :math:`r^2/2` for every ``c``.
* ``c`` is one constant for all data (default 1.0).  Crase et al. (1990,
  p. 529) set :math:`\\sigma` for each shot record to the rms or to the
  average absolute value of its samples.  When all residuals are much
  smaller than ``c`` the loss equals the L2 misfit.
* The default ``reduction="mean"`` divides the sum by the number of samples
  (by the sum of the mask when a mask is given); Crase et al. (1990, eq. 1)
  sum.
* Not checked against Black & Anandan (1996); that paper is not in the
  reference library.

``TukeyLoss``

* Beaton & Tukey (1974) define the weight :math:`w` and :math:`\\psi`, not the
  value; the value is the integral of :math:`c\\,\\psi(r/c)`.
* The paper scales the residuals by :math:`cS`, with :math:`c = 2` and
  :math:`S` the H-spread (interquartile range) of the residuals of the
  previous fit, and solves by iteratively reweighted least squares.  Here
  ``c`` is a fixed constant in data units.
* ``c`` is a constant (default 1.0).  Samples with :math:`|r| > c` have
  zero gradient, so ``c`` has to be larger than the residuals that should
  drive the update.
* The default reduction is the mean.
* In single precision the value loses digits when :math:`(r/c)^2` is below
  about :math:`10^{-7}`; the gradient is not affected.

``GemanMcClureLoss``

* The value is :math:`c^2(\\Phi(r) + 1)` with :math:`\\Phi` of Geman & McClure
  (1985, eq. 4.3) and :math:`\\delta = c`, i.e. :math:`c^2\\varphi_{GM}(r/c)` as
  quoted by Charbonnier et al. (1997, Table I).
* Geman & McClure (1985) use :math:`\\Phi` in a prior on the differences
  between neighbouring pixels, and Charbonnier et al. (1997) as a potential
  on image gradients; here it is applied to data residuals.
* ``c`` is a constant (default 1.0) and the default reduction is the
  mean.

References
----------
* Crase, E., Pica, A., Noble, M., McDonald, J. & Tarantola, A. (1990).
  *Robust elastic nonlinear waveform inversion: Application to real data.*
  **Geophysics** 55 (5), 527-538. doi:10.1190/1.1442864
* Charbonnier, P., Blanc-Feraud, L., Aubert, G. & Barlaud, M. (1997).
  *Deterministic edge-preserving regularization in computed imaging.*
  **IEEE Trans. Image Process.** 6 (2), 298-311. doi:10.1109/83.551699
* Beaton, A. E. & Tukey, J. W. (1974). *The fitting of power series, meaning
  polynomials, illustrated on band-spectroscopic data.* **Technometrics**
  16 (2), 147-185. doi:10.1080/00401706.1974.10489171
* Geman, S. & McClure, D. E. (1985). *Bayesian image analysis: An
  application to single photon emission tomography.* Proc. Stat. Comp.
  Sect., Amer. Stat. Assoc., 12-18.
* Black, M. J. & Anandan, P. (1996). *The robust estimation of multiple
  motions: Parametric and piecewise-smooth flow fields.* **Comput. Vis.
  Image Underst.** 63 (1), 75-104. doi:10.1006/cviu.1996.0006
"""

from __future__ import annotations

import torch

from .base import BaseFWILoss


# ---------------------------------------------------------------------------
# Cauchy / Lorentzian
# ---------------------------------------------------------------------------
class CauchyLoss(BaseFWILoss):
    """Cauchy misfit, :math:`c^2` times Crase et al. (1990, eq. 4).

    Parameters
    ----------
    c : float
        The error deviation :math:`\\sigma` of eq. 4, in data units.  One
        value for all data; it is not estimated per shot.
    reduction, mask
        See :class:`BaseFWILoss`.
    """

    def __init__(
        self,
        c: float = 1.0,
        reduction: str = "mean",
        mask: "torch.Tensor | None" = None,
    ) -> None:
        super().__init__(reduction=reduction, mask=mask)
        if c <= 0:
            raise ValueError(f"c must be > 0, got {c}")
        self.c = float(c)

    def _pointwise(self, syn: torch.Tensor, obs: torch.Tensor) -> torch.Tensor:
        r = syn - obs
        c2 = self.c * self.c
        # c^2 * W_Cauchy, Crase 1990, eq. 4 (sigma = c)
        return 0.5 * c2 * torch.log1p((r * r) / c2)


# ---------------------------------------------------------------------------
# Tukey biweight
# ---------------------------------------------------------------------------
class TukeyLoss(BaseFWILoss):
    """Tukey biweight misfit.

    Samples with :math:`|r| > c` contribute the constant :math:`c^2/6` and
    have zero gradient.  Weight function of Beaton & Tukey (1974, p. 151).

    Parameters
    ----------
    c : float
        Cut-off, in data units.
    reduction, mask
        See :class:`BaseFWILoss`.
    """

    def __init__(
        self,
        c: float = 1.0,
        reduction: str = "mean",
        mask: "torch.Tensor | None" = None,
    ) -> None:
        super().__init__(reduction=reduction, mask=mask)
        if c <= 0:
            raise ValueError(f"c must be > 0, got {c}")
        self.c = float(c)

    def _pointwise(self, syn: torch.Tensor, obs: torch.Tensor) -> torch.Tensor:
        r = syn - obs
        c = self.c
        c2_over_6 = (c * c) / 6.0
        inside = 1.0 - (r / c) ** 2
        # Cube of clamped (so that |r| > c gives 0)
        cube = inside.clamp(min=0.0) ** 3
        return c2_over_6 * (1.0 - cube)


# ---------------------------------------------------------------------------
# Geman-McClure
# ---------------------------------------------------------------------------
class GemanMcClureLoss(BaseFWILoss):
    """Geman-McClure misfit, :math:`c^2 \\varphi_{GM}(r/c)` (form of Charbonnier et al. 1997, Table I).

    Equals :math:`c^2(\\Phi + 1)` with :math:`\\Phi` of Geman & McClure (1985,
    eq. 4.3) and :math:`\\delta = c`.

    Parameters
    ----------
    c : float
        Scale, in data units.
    reduction, mask
        See :class:`BaseFWILoss`.
    """

    def __init__(
        self,
        c: float = 1.0,
        reduction: str = "mean",
        mask: "torch.Tensor | None" = None,
    ) -> None:
        super().__init__(reduction=reduction, mask=mask)
        if c <= 0:
            raise ValueError(f"c must be > 0, got {c}")
        self.c = float(c)

    def _pointwise(self, syn: torch.Tensor, obs: torch.Tensor) -> torch.Tensor:
        r = syn - obs
        u = (r / self.c) ** 2
        # c^2 * phi_GM(r / c), form quoted in Charbonnier 1997, Table I
        return self.c * self.c * u / (1.0 + u)


# ---------------------------------------------------------------------------
# Functional API
# ---------------------------------------------------------------------------
def cauchy_loss(syn, obs, c: float = 1.0, reduction: str = "mean") -> torch.Tensor:
    return CauchyLoss(c=c, reduction=reduction)(syn, obs)


def tukey_loss(syn, obs, c: float = 1.0, reduction: str = "mean") -> torch.Tensor:
    return TukeyLoss(c=c, reduction=reduction)(syn, obs)


def geman_mcclure_loss(
    syn, obs, c: float = 1.0, reduction: str = "mean"
) -> torch.Tensor:
    return GemanMcClureLoss(c=c, reduction=reduction)(syn, obs)


__all__ = [
    "CauchyLoss",
    "GemanMcClureLoss",
    "TukeyLoss",
    "cauchy_loss",
    "geman_mcclure_loss",
    "tukey_loss",
]
