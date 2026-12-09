"""Source-independent correlation misfit with convolved wavefields.

Song et al. (2025) convolve each predicted trace :math:`u_s(x_r, t)` with a
reference trace :math:`d_s(x_k, t)` of the observed shot gather, and each
observed trace with the reference trace :math:`u_s(x_k, t)` of the predicted
gather.  Both products contain the two source wavelets once, so a wrong
wavelet in the modelling cancels.  The traces are then compared with the
global correlation norm,

.. math::

    J_{\\mathrm{new}}(v) = \\sum_s \\sum_r \\int -
        \\frac{u_s(x_r, t, v) * d_s(x_k, t)}
             {\\|u_s(x_r, t, v) * d_s(x_k, t)\\|_2}
        \\cdot
        \\frac{d_s(x_r, t) * u_s(x_k, t, v)}
             {\\|d_s(x_r, t) * u_s(x_k, t, v)\\|_2}\\, dt
    \\qquad\\text{(Song et al. 2025, eq. 4)},

where :math:`*` is convolution in time and :math:`\\cdot` the zero-lag
correlation.  :class:`SourceIndependentCorrelationLoss` returns this sum,
trace by trace.

Differences from the paper
--------------------------
* The convolution is the full linear convolution (``2 nt - 1`` samples),
  computed with zero-padded FFTs.  The paper does not state the length.
* ``offset_one=True`` returns :math:`1 -` the correlation per trace, which is
  zero for a perfect match; the gradient is the same.
* ``reduction="mean"`` averages over the traces; the paper sums.
* The reference trace :math:`x_k` is one receiver index for all shots or one
  index per shot; the paper takes a near-offset trace.  The reference trace
  itself (:math:`r = k`) gives the correlation 1 for any model and
  contributes no gradient.
* Traces whose convolved norm does not exceed ``eps`` are treated as dead
  (zero correlation, no gradient).
* The mask is applied as a mute to both data sets before the convolution.
  Traces that are masked everywhere, and all traces of a shot whose
  reference trace is masked everywhere, are left out.

References
----------
* Song, C., Alkhalifah, T., Waheed, U. B., Wang, S., & Liu, C. (2025).  *A new practical
  and effective source-independent full-waveform inversion with a
  velocity-distribution supported deep image prior: Applications to two
  real datasets.*  arXiv:2503.00658
"""

from __future__ import annotations

from typing import Sequence, Union

import torch

from ._utils import l2_normalize
from .base import BaseFWILoss


def _fft_len(n: int) -> int:
    """Smallest power of two that is not smaller than ``n``."""
    return 1 << max(int(n) - 1, 0).bit_length()


class SourceIndependentCorrelationLoss(BaseFWILoss):
    """Correlation of convolved wavefields (Song et al. 2025, eq. 4).

    See the module docstring for the formula and the differences from the
    paper.

    Parameters
    ----------
    ref_trace
        Receiver index :math:`k` of the reference trace: one integer for all
        shots, or a sequence with one index per shot.
    offset_one
        ``False`` (default): :math:`-\\mathrm{corr}` per trace, the form of
        eq. 4.  ``True``: :math:`1 - \\mathrm{corr}`.
    eps
        Norm threshold below which a convolved trace counts as dead.
    reduction, mask
        See :class:`BaseFWILoss`.  ``"none"`` returns one value per trace in
        the order of the flattened ``(ns, nr, nc)`` traces.
    """

    def __init__(
        self,
        ref_trace: Union[int, Sequence[int]],
        offset_one: bool = False,
        eps: float = 1e-12,
        reduction: str = "mean",
        mask: "torch.Tensor | None" = None,
    ) -> None:
        super().__init__(reduction=reduction, mask=mask)
        if isinstance(ref_trace, int):
            if ref_trace < 0:
                raise ValueError(f"ref_trace must be >= 0, got {ref_trace}")
            self.ref_trace = int(ref_trace)
        else:
            idx = [int(k) for k in ref_trace]
            if not idx or min(idx) < 0:
                raise ValueError("ref_trace must be a non-empty sequence of indices >= 0")
            self.ref_trace = tuple(idx)
        if eps < 0:
            raise ValueError(f"eps must be >= 0, got {eps}")
        self.offset_one = bool(offset_one)
        self.eps = float(eps)

    def forward(self, syn: torch.Tensor, obs: torch.Tensor) -> torch.Tensor:
        syn_c, obs_c, keep = self._mute(syn, obs)
        ns, nt, nr, nc = syn_c.shape
        if isinstance(self.ref_trace, int):
            k = torch.full((ns,), self.ref_trace, dtype=torch.long)
        else:
            if len(self.ref_trace) != ns:
                raise ValueError(
                    f"ref_trace has {len(self.ref_trace)} entries for {ns} shots")
            k = torch.tensor(self.ref_trace, dtype=torch.long)
        if int(k.max()) >= nr:
            raise ValueError(f"ref_trace {int(k.max())} out of range for {nr} receivers")
        k = k.to(syn_c.device)
        shots = torch.arange(ns, device=syn_c.device)

        # Spectra along time, padded for the full linear convolution.
        m = _fft_len(2 * nt - 1)
        U = torch.fft.rfft(syn_c, n=m, dim=1)                 # (ns, nf, nr, nc)
        D = torch.fft.rfft(obs_c, n=m, dim=1)
        U_k = U[shots, :, k].unsqueeze(2)                      # (ns, nf, 1, nc)
        D_k = D[shots, :, k].unsqueeze(2)
        a = torch.fft.irfft(U * D_k, n=m, dim=1)[:, : 2 * nt - 1]   # u_r * d_k
        b = torch.fft.irfft(D * U_k, n=m, dim=1)[:, : 2 * nt - 1]   # d_r * u_k

        a = l2_normalize(a, dim=1, eps=self.eps)
        b = l2_normalize(b, dim=1, eps=self.eps)
        corr = (a * b).sum(dim=1)                              # (ns, nr, nc)
        per_trace = 1.0 - corr if self.offset_one else -corr   # eq. 4

        if keep is not None:
            keep = keep & keep[shots, k].unsqueeze(1)
            per_trace = torch.where(keep, per_trace, torch.zeros_like(per_trace))
            if self.reduction == "mean":
                return per_trace.sum() / keep.sum().clamp_min(1)
        if self.reduction == "mean":
            return per_trace.mean()
        if self.reduction == "sum":
            return per_trace.sum()
        return per_trace.reshape(-1)


def source_independent_correlation_loss(syn, obs, **kw) -> torch.Tensor:
    """Functional form of :class:`SourceIndependentCorrelationLoss`."""
    return SourceIndependentCorrelationLoss(**kw)(syn, obs)


__all__ = ["SourceIndependentCorrelationLoss", "source_independent_correlation_loss"]
