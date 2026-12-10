"""Multiscale structural-similarity (SSIM) misfit of He, Song & Liu (2026).

Each shot gather is treated as a 2-D image over (time, receiver).  For a
Gaussian window :math:`G_{\\sigma_i}` (He et al. 2026, text after eq. 9) the
local statistics of the predicted data :math:`p` and observed data :math:`o`
are

.. math::

    \\mu_p = G_{\\sigma_i} * p, \\qquad
    \\sigma_p^2 = G_{\\sigma_i} * p^2 - \\mu_p^2, \\qquad
    \\sigma_{po} = G_{\\sigma_i} * (p\\,o) - \\mu_p \\mu_o ,

and the three contrast factors are

.. math::

    L_i = \\frac{2\\mu_p\\mu_o + C_1}{\\mu_p^2 + \\mu_o^2 + C_1}
        \\quad\\text{(eq. 9)}, \\qquad
    C_i = \\frac{2\\sigma_p\\sigma_o + C_2}{\\sigma_p^2 + \\sigma_o^2 + C_2}
        \\quad\\text{(eq. 10)}, \\qquad
    S_i = \\frac{\\sigma_{po} + C_3}{\\sigma_p\\sigma_o + C_3}
        \\quad\\text{(eq. 11)},

with :math:`C_1 = 10^{-4}`, :math:`C_2 = 9\\times10^{-4}`, :math:`C_3 = C_2/2`.
The multiscale SSIM is :math:`MS = \\sum_i L_i C_i S_i` (eq. 8) and the
objective is :math:`J = -\\sum_{s,r}\\int MS\\,dt` (eq. 7), with
:math:`\\sigma_w = 0.5, 1, 2` samples.

Differences from the paper
--------------------------
* The value returned per sample is :math:`\\sum_i (1 - L_i C_i S_i)`, i.e.
  eq. 7 plus the constant number of scales, so that identical data give zero.
  The gradient is that of eq. 7.
* Because :math:`C_3 = C_2/2`, the product of eqs. 10 and 11 reduces exactly to
  :math:`(2\\sigma_{po} + C_2)/(\\sigma_p^2 + \\sigma_o^2 + C_2)`; this form is
  evaluated, which avoids the square roots (and their unbounded derivative on
  dead traces).  ``tests/loss/test_match_papers.py`` checks it against the
  three-factor form.
* The paper does not say how the data are scaled, although :math:`C_1` and
  :math:`C_2` are absolute.  The default ``normalize="shot"`` divides the
  predicted and the observed gather each by its own peak absolute value, as in
  the authors' released code; ``normalize=None`` uses the data as given.
* The Gaussian window is truncated at ``truncate * max(sigmas)`` samples and
  the gather is zero-padded at its edges (not specified in the paper).

References
----------
* He, L., Song, C. & Liu, C. (2026). *SSIM-FWI: Full-waveform inversion based
  on multiscale structural similarity index measure.* **Geophysics** 91 (5),
  R225-R243. doi:10.1190/GEO-2025-0477
* Wang, Z., Bovik, A. C., Sheikh, H. R. & Simoncelli, E. P. (2004). *Image
  quality assessment: from error visibility to structural similarity.*
  **IEEE Trans. Image Process.** 13 (4), 600-612. doi:10.1109/TIP.2003.819861
"""

from __future__ import annotations

from typing import Optional, Sequence

import torch
import torch.nn.functional as F

from .base import BaseFWILoss


def _gaussian_windows(
    sigmas: Sequence[float], radius: int, dtype: torch.dtype, device: torch.device
) -> torch.Tensor:
    """Unit-sum 1-D Gaussian windows, one row per scale, ``(n_scales, 2*radius+1)``."""
    z = torch.arange(-radius, radius + 1, dtype=dtype, device=device)
    s = torch.as_tensor(list(sigmas), dtype=dtype, device=device).unsqueeze(-1)
    g = torch.exp(-0.5 * (z / s) ** 2)
    return g / g.sum(dim=-1, keepdim=True)


class MultiscaleSSIMLoss(BaseFWILoss):
    """Multiscale SSIM misfit over (time, receiver) windows (He et al. 2026, eqs. 7-11).

    Parameters
    ----------
    sigmas : sequence of float
        Standard deviations of the Gaussian windows, in samples (the same in
        time and across receivers).  Default ``(0.5, 1.0, 2.0)`` as in the paper.
    c1, c2 : float
        Stabilising constants of eqs. 9 and 10; ``C3 = c2 / 2`` (eq. 11).
    normalize : {"shot", None}
        ``"shot"`` divides predicted and observed gathers each by its own peak
        absolute value before the comparison; ``None`` leaves them unchanged.
    truncate : float
        Half-width of the window in units of ``max(sigmas)``.
    reduction, mask
        See :class:`BaseFWILoss`.  The mask is applied as a mute to both data
        sets; traces that are masked everywhere are left out of the mean.
    """

    def __init__(
        self,
        sigmas: Sequence[float] = (0.5, 1.0, 2.0),
        c1: float = 1e-4,
        c2: float = 9e-4,
        normalize: Optional[str] = "shot",
        truncate: float = 2.0,
        reduction: str = "mean",
        mask: "torch.Tensor | None" = None,
    ) -> None:
        super().__init__(reduction=reduction, mask=mask)
        sigmas = tuple(float(s) for s in sigmas)
        if not sigmas or min(sigmas) <= 0:
            raise ValueError(f"sigmas must be positive, got {sigmas}")
        if c1 <= 0 or c2 <= 0:
            raise ValueError("c1 and c2 must be positive")
        if normalize not in ("shot", None):
            raise ValueError(f"normalize must be 'shot' or None, got {normalize!r}")
        if truncate <= 0:
            raise ValueError("truncate must be positive")
        self.sigmas = sigmas
        self.c1 = float(c1)
        self.c2 = float(c2)
        self.normalize = normalize
        self.truncate = float(truncate)

    def _smooth(self, x: torch.Tensor) -> torch.Tensor:
        """Gaussian-filter ``(B, 1, nt, nr)`` at every scale -> ``(B, n_scales, nt, nr)``."""
        radius = max(1, int(self.truncate * max(self.sigmas)))
        g = _gaussian_windows(self.sigmas, radius, x.dtype, x.device)
        n = g.shape[0]
        x = F.conv2d(x, g.view(n, 1, -1, 1), padding=(radius, 0))
        return F.conv2d(x, g.view(n, 1, 1, -1), padding=(0, radius), groups=n)

    def forward(self, syn: torch.Tensor, obs: torch.Tensor) -> torch.Tensor:
        syn_c, obs_c, keep = self._mute(syn, obs)
        ns, nt, nr, nc = syn_c.shape
        # One image per (shot, component): (ns * nc, nt, nr).
        p = syn_c.permute(0, 3, 1, 2).reshape(ns * nc, nt, nr)
        o = obs_c.permute(0, 3, 1, 2).reshape(ns * nc, nt, nr)
        if self.normalize == "shot":
            tiny = torch.finfo(p.dtype).tiny
            p = p / p.abs().amax(dim=(1, 2), keepdim=True).clamp_min(tiny)
            o = o / o.abs().amax(dim=(1, 2), keepdim=True).clamp_min(tiny)

        b = p.shape[0]
        stats = self._smooth(torch.cat([p, o, p * p, o * o, p * o]).unsqueeze(1))
        mu_p, mu_o, pp, oo, po = stats.view(5, b, len(self.sigmas), nt, nr)
        var_p = pp - mu_p * mu_p
        var_o = oo - mu_o * mu_o
        cov = po - mu_p * mu_o

        lum = (2 * mu_p * mu_o + self.c1) / (mu_p * mu_p + mu_o * mu_o + self.c1)  # eq. 9
        # eq. 10 times eq. 11 with C3 = C2 / 2.
        cs = (2 * cov + self.c2) / (var_p + var_o + self.c2)
        pw = (1.0 - lum * cs).sum(dim=1)  # eq. 8, shifted by the number of scales
        pw = pw.view(ns, nc, nt, nr).permute(0, 2, 3, 1)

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


def multiscale_ssim_loss(
    syn: torch.Tensor,
    obs: torch.Tensor,
    sigmas: Sequence[float] = (0.5, 1.0, 2.0),
    c1: float = 1e-4,
    c2: float = 9e-4,
    normalize: Optional[str] = "shot",
    truncate: float = 2.0,
    reduction: str = "mean",
) -> torch.Tensor:
    """Functional form of :class:`MultiscaleSSIMLoss`."""
    return MultiscaleSSIMLoss(
        sigmas=sigmas, c1=c1, c2=c2, normalize=normalize, truncate=truncate,
        reduction=reduction,
    )(syn, obs)


__all__ = ["MultiscaleSSIMLoss", "multiscale_ssim_loss"]
