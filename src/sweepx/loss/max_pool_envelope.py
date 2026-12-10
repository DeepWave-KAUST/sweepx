"""Max-pooling-based approximate envelope (MPBAE) misfit, with shot patching.

Mu et al. (2026) replace the Hilbert envelope by :math:`q` successive 2-D
max-pooling operations on each shot gather (time by receiver),

.. math::

    Y_{i,j} = \\max_{0 \\le a < k_h,\\ 0 \\le b < k_w}
        X_{i s_h + a,\\ j s_w + b}
    \\qquad\\text{(Mu et al. 2026, eq. 6)},

with kernel :math:`(k_h, k_w) = (2, 2)` and stride :math:`(1, 1)`, so each
operation shortens both axes by one sample.  The pooled data
:math:`\\zeta` are compared with the Euclidean distance, the square root of
the squared residual, not its square:

.. math::

    L_{\\mathrm{MPBAE}} = \\sqrt{\\sum_{s,r,t}
        (\\zeta_{\\mathrm{sim}}(s,r,t) - \\zeta_{\\mathrm{obs}}(s,r,t))^2}
    \\qquad\\text{(eq. 5)}.

Eq. 9 applies the pooling to the energy-normalised data
:math:`\\hat d = d / \\|d\\|_2` (eq. 7); that is ``normalize=True``
(default).  The MPBAEP misfit divides each pooled shot gather into
non-overlapping patches of :math:`s_1` receivers by :math:`s_2` samples and
adds the Euclidean distances of the patches (section 2.3); that is
``patch=(s2, s1)``.  The examples of the paper use
:math:`s_1 = s_2 = 64` and :math:`q` from 4 to 18.

Differences from the paper
--------------------------
* Energy normalisation.  The paper writes :math:`\\hat d = d / \\|d\\|_2`
  without saying over which samples the norm is taken.  Here it is taken
  per shot gather (all receivers, samples and components of one shot).  A
  gather of zeros stays zero and carries no gradient.
* Edge patches.  When the pooled axes are not multiples of the patch size
  the last patch along each axis is smaller; the paper does not say how
  the edges are handled.
* Reduction.  Without patches the value is eq. 5 (or 9) for all shots of the
  call together, so it depends on how the shots are split between calls.
  With patches, ``reduction="sum"`` adds the patch distances as in the
  paper and ``"mean"`` divides the sum by the number of patches.
  ``"none"`` returns the patch distances, shape ``(ns, nc, n_t, n_r)``.
* Single traces.  A kernel of 2 receivers needs at least ``q + 1``
  receivers; for the 1-D examples of the paper (Figs. 1, 3-5) use
  ``kernel=(2, 1)``, which pools along time only.
* The Euclidean distance has no gradient at a zero residual; PyTorch returns
  zero there.
* The mask is applied as a mute before normalisation and pooling.

References
----------
* Mu, X., Saad, O. M., Wang, S., & Alkhalifah, T. (2026).  *Mitigating
  cycle skipping in full waveform inversion using max-pooling-based
  approximate envelope and shot patching.*  **Artificial Intelligence in
  Geosciences**, 100293.  doi:10.1016/j.aiig.2026.100293 (arXiv:2605.09564)
"""

from __future__ import annotations

from typing import Optional, Sequence

import torch
import torch.nn.functional as F

from .base import BaseFWILoss


def max_pool_envelope(x: torch.Tensor, q: int, kernel: Sequence[int] = (2, 2)) -> torch.Tensor:
    """Apply ``q`` max-pooling operations with stride 1 (Mu et al. 2026, eq. 6).

    ``x`` has shape ``(ns, nt, nr, nc)``; the result has shape
    ``(ns, nt - q (k_h - 1), nr - q (k_w - 1), nc)``.
    """
    kh, kw = int(kernel[0]), int(kernel[1])
    ns, nt, nr, nc = x.shape
    y = x.permute(0, 3, 1, 2).reshape(ns * nc, 1, nt, nr)
    for _ in range(q):
        y = F.max_pool2d(y, kernel_size=(kh, kw), stride=1)
    y = y.reshape(ns, nc, y.shape[-2], y.shape[-1])
    return y.permute(0, 2, 3, 1)


class MaxPoolEnvelopeLoss(BaseFWILoss):
    """MPBAE and MPBAEP misfits of Mu et al. (2026), eqs. 5-9.

    See the module docstring for the formulas and the differences from the
    paper.

    Parameters
    ----------
    q
        Number of max-pooling operations.  ``0`` gives the Euclidean
        distance of the data (eq. 2, or eq. 7 when normalised) and, with
        ``patch``, the patching-based loss of the paper.
    kernel
        Pooling kernel (samples in time, receivers).  Default ``(2, 2)``.
    patch
        ``None`` (default): one Euclidean distance over all data (MPBAE).
        ``(n_t, n_r)``: non-overlapping patches of ``n_t`` samples by
        ``n_r`` receivers per shot and component (MPBAEP, :math:`s_2` and
        :math:`s_1` of the paper).
    normalize
        ``True`` (default): energy-normalise each shot gather before pooling
        (eqs. 7 and 9).  ``False``: eq. 5.
    eps
        Norm threshold below which a shot gather counts as zero.
    reduction, mask
        See the module docstring and :class:`BaseFWILoss`.
    """

    def __init__(
        self,
        q: int = 10,
        kernel: Sequence[int] = (2, 2),
        patch: Optional[Sequence[int]] = None,
        normalize: bool = True,
        eps: float = 1e-12,
        reduction: str = "mean",
        mask: "torch.Tensor | None" = None,
    ) -> None:
        super().__init__(reduction=reduction, mask=mask)
        if q < 0:
            raise ValueError(f"q must be >= 0, got {q}")
        kernel = tuple(int(k) for k in kernel)
        if len(kernel) != 2 or min(kernel) < 1:
            raise ValueError(f"kernel must be two sizes >= 1, got {kernel}")
        if patch is not None:
            patch = tuple(int(p) for p in patch)
            if len(patch) != 2 or min(patch) < 1:
                raise ValueError(f"patch must be two sizes >= 1, got {patch}")
        if eps < 0:
            raise ValueError(f"eps must be >= 0, got {eps}")
        self.q = int(q)
        self.kernel = kernel
        self.patch = patch
        self.normalize = bool(normalize)
        self.eps = float(eps)

    def _prepare(self, x: torch.Tensor) -> torch.Tensor:
        if self.normalize:
            # Eq. 7: energy normalisation, here per shot gather.
            norm = torch.linalg.vector_norm(x, dim=(1, 2, 3), keepdim=True)
            ok = norm > self.eps
            x = x / torch.where(ok, norm, torch.ones_like(norm)) * ok
        return max_pool_envelope(x, self.q, self.kernel)

    def forward(self, syn: torch.Tensor, obs: torch.Tensor) -> torch.Tensor:
        syn_c, obs_c, _keep = self._mute(syn, obs)
        ns, nt, nr, nc = syn_c.shape
        kh, kw = self.kernel
        if nt - self.q * (kh - 1) < 1 or nr - self.q * (kw - 1) < 1:
            raise ValueError(
                f"q={self.q} pooling operations with kernel {self.kernel} need "
                f"more than {self.q * (kh - 1)} samples and {self.q * (kw - 1)} "
                f"receivers, got nt={nt}, nr={nr}")
        r = self._prepare(syn_c) - self._prepare(obs_c)      # (ns, nt', nr', nc)

        if self.patch is None:
            return torch.linalg.vector_norm(r)                # eqs. 5 and 9

        pt, pr = self.patch
        _, ntp, nrp, _ = r.shape
        n_t, n_r = -(-ntp // pt), -(-nrp // pr)
        # Zero padding to whole patches does not change the patch norms.
        r = F.pad(r.permute(0, 3, 1, 2), (0, n_r * pr - nrp, 0, n_t * pt - ntp))
        r = r.reshape(ns, nc, n_t, pt, n_r, pr)
        per_patch = torch.linalg.vector_norm(r, dim=(3, 5))   # (ns, nc, n_t, n_r)
        if self.reduction == "sum":
            return per_patch.sum()
        if self.reduction == "mean":
            return per_patch.mean()
        return per_patch


def max_pool_envelope_loss(syn, obs, **kw) -> torch.Tensor:
    """Functional form of :class:`MaxPoolEnvelopeLoss`."""
    return MaxPoolEnvelopeLoss(**kw)(syn, obs)


__all__ = ["MaxPoolEnvelopeLoss", "max_pool_envelope", "max_pool_envelope_loss"]
