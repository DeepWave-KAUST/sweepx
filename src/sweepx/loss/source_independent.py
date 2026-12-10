"""Source-independent misfits of convolved wavefields.

Choi & Alkhalifah (2011) convolve each predicted trace :math:`u_{i,j}` with a
reference trace :math:`d_{i,k}` of the observed shot gather, and each
observed trace with the reference trace :math:`u_{i,k}` of the predicted
gather.  Both products contain the two source wavelets once,

.. math::

    u_{i,j} * d_{i,k} = g^u_{i,j} * g^d_{i,k} * s^u * s^d,
    \\qquad
    d_{i,j} * u_{i,k} = g^d_{i,j} * g^u_{i,k} * s^u * s^d
    \\quad\\text{(Choi \\& Alkhalifah 2011, eq. 4)},

so a wrong wavelet in the modelling cancels.  Two misfits compare the
products:

* :class:`SourceIndependentL2Loss`, the least-squares norm of their
  difference,

  .. math::

      E = \\sum_i\\sum_j \\frac12
          \\bigl\\lVert u_{i,j} * d_{i,k} - d_{i,j} * u_{i,k}\\bigr\\rVert^2
      \\quad\\text{(Choi \\& Alkhalifah 2011, eqs. 3 and 5)};

  the reference is one trace or the average of the traces of the gather.
* :class:`SourceIndependentCorrelationLoss`, the global correlation norm of
  Song et al. (2025),

  .. math::

      J_{\\mathrm{new}}(v) = \\sum_s \\sum_r \\int -
          \\frac{u_s(x_r, t, v) * d_s(x_k, t)}
               {\\|u_s(x_r, t, v) * d_s(x_k, t)\\|_2}
          \\cdot
          \\frac{d_s(x_r, t) * u_s(x_k, t, v)}
               {\\|d_s(x_r, t) * u_s(x_k, t, v)\\|_2}\\, dt
      \\quad\\text{(Song et al. 2025, eq. 4)},

  where :math:`\\cdot` is the zero-lag correlation.

Both sums over time run over the lags :math:`0, \\dots, n_t - 1` of the
record.

:math:`*` is convolution in time, :math:`i` (or :math:`s`) the shot,
:math:`j` (or :math:`r`) the receiver and :math:`k` the reference receiver.

Differences from the papers
---------------------------
* The papers do not state the length of the convolutions.  Eq. 4 holds for
  records of infinite length.  For causal records cut at ``nt`` samples the
  two products are equal at the lags ``0 .. nt - 1`` and differ at the
  later lags, where the cut has removed part of each record.  Both losses
  therefore use the lags ``0 .. nt - 1`` only (the products and their norms
  in eq. 4 of Song et al.), so at the true model :math:`E = 0` and every
  correlation is 1 for any wavelet.  The convolutions are computed with
  FFTs zero-padded to at least ``2 nt - 1`` samples, so the lags kept are
  those of the linear convolution.
* ``reduction="mean"`` averages over the traces; the papers sum.
* The reference trace :math:`k` is one receiver index for all shots or one
  index per shot; both papers prefer a near-offset trace.  For the
  reference trace itself (:math:`j = k`) both products are equal, so it
  adds nothing to the misfit of eq. 3 and gives the correlation 1 in eq. 4.
* ``SourceIndependentL2Loss(ref_trace="mean")`` takes the sum of the traces
  of the gather divided by their number (Choi & Alkhalifah 2011, p. R131);
  with a mask, the sum and the number are over the traces that are not
  masked everywhere.
* The value of eq. 3 is the plain sum over samples of the discrete
  convolutions, without factors of the sampling interval; eq. 5 adds the
  factor 1/2, which is kept.
* The gradient of :class:`SourceIndependentL2Loss` is that of the returned
  value, from automatic differentiation.  For a single reference trace it
  is the first correlated residual of eq. 13 at every receiver plus, at the
  reference receiver, the sum over receivers of the second correlated
  residual of eq. 14, as the paper back-propagates them.  With the average
  trace the paper back-propagates only the first correlated residual "for
  convenience"; here the derivative through the average is kept.
* Traces whose convolved norm does not exceed ``eps`` are treated as dead in
  the correlation (zero correlation, no gradient).
* The mask is applied as a mute to both data sets before the convolution.
  Traces that are masked everywhere, and all traces of a shot whose
  reference trace is masked everywhere, are left out.

References
----------
* Choi, Y. & Alkhalifah, T. (2011).  *Source-independent time-domain
  waveform inversion using convolved wavefields: Application to the encoded
  multisource waveform inversion.*  **Geophysics** 76 (5), R125-R134.
  doi:10.1190/geo2010-0210.1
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


def _reference_index(ref_trace, ns: int, nr: int, device) -> torch.Tensor:
    """Receiver index of the reference trace of each shot, ``(ns,)``."""
    if isinstance(ref_trace, int):
        k = torch.full((ns,), ref_trace, dtype=torch.long)
    else:
        if len(ref_trace) != ns:
            raise ValueError(f"ref_trace has {len(ref_trace)} entries for {ns} shots")
        k = torch.tensor(ref_trace, dtype=torch.long)
    if int(k.max()) >= nr:
        raise ValueError(f"ref_trace {int(k.max())} out of range for {nr} receivers")
    return k.to(device)


class SourceIndependentCorrelationLoss(BaseFWILoss):
    """Correlation of convolved wavefields (Song et al. 2025, eq. 4).

    See the module docstring for the formula and the differences from the
    papers.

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
        k = _reference_index(self.ref_trace, ns, nr, syn_c.device)
        shots = torch.arange(ns, device=syn_c.device)

        # Spectra along time, padded for the linear convolution; the lags of
        # the record are kept, where the products of the cut records are
        # equal at the true model.
        m = _fft_len(2 * nt - 1)
        U = torch.fft.rfft(syn_c, n=m, dim=1)                 # (ns, nf, nr, nc)
        D = torch.fft.rfft(obs_c, n=m, dim=1)
        U_k = U[shots, :, k].unsqueeze(2)                      # (ns, nf, 1, nc)
        D_k = D[shots, :, k].unsqueeze(2)
        a = torch.fft.irfft(U * D_k, n=m, dim=1)[:, :nt]       # u_r * d_k
        b = torch.fft.irfft(D * U_k, n=m, dim=1)[:, :nt]       # d_r * u_k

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


class SourceIndependentL2Loss(BaseFWILoss):
    """Least-squares misfit of convolved wavefields (Choi & Alkhalifah 2011,
    eqs. 3 and 5).

    See the module docstring for the formula and the differences from the
    paper.

    Parameters
    ----------
    ref_trace
        Receiver index :math:`k` of the reference trace: one integer for all
        shots, a sequence with one index per shot, or ``"mean"`` for the
        average of the traces of each gather.  Required.
    reduction, mask
        See :class:`BaseFWILoss`.  ``"none"`` returns one value per trace in
        the order of the flattened ``(ns, nr, nc)`` traces.
    """

    def __init__(
        self,
        ref_trace: Union[int, Sequence[int], str],
        reduction: str = "mean",
        mask: "torch.Tensor | None" = None,
    ) -> None:
        super().__init__(reduction=reduction, mask=mask)
        if isinstance(ref_trace, str):
            if ref_trace != "mean":
                raise ValueError(f"ref_trace must be an index or 'mean', got {ref_trace!r}")
            self.ref_trace = "mean"
        elif isinstance(ref_trace, int):
            if ref_trace < 0:
                raise ValueError(f"ref_trace must be >= 0, got {ref_trace}")
            self.ref_trace = int(ref_trace)
        else:
            idx = [int(k) for k in ref_trace]
            if not idx or min(idx) < 0:
                raise ValueError("ref_trace must be a non-empty sequence of indices >= 0")
            self.ref_trace = tuple(idx)

    def forward(self, syn: torch.Tensor, obs: torch.Tensor) -> torch.Tensor:
        syn_c, obs_c, keep = self._mute(syn, obs)
        ns, nt, nr, nc = syn_c.shape
        m = _fft_len(2 * nt - 1)
        U = torch.fft.rfft(syn_c, n=m, dim=1)                 # (ns, nf, nr, nc)
        D = torch.fft.rfft(obs_c, n=m, dim=1)
        if self.ref_trace == "mean":
            # Average of the traces of the gather (Choi & Alkhalifah 2011,
            # p. R131), over the traces that are not masked everywhere.
            if keep is None:
                n_live = syn_c.new_full((ns, 1, 1, nc), float(nr))
            else:
                n_live = keep.sum(dim=1).clamp_min(1).to(syn_c.dtype)[:, None, None, :]
            U_k = U.sum(dim=2, keepdim=True) / n_live
            D_k = D.sum(dim=2, keepdim=True) / n_live
        else:
            k = _reference_index(self.ref_trace, ns, nr, syn_c.device)
            shots = torch.arange(ns, device=syn_c.device)
            U_k = U[shots, :, k].unsqueeze(2)                  # (ns, nf, 1, nc)
            D_k = D[shots, :, k].unsqueeze(2)
            if keep is not None:
                keep = keep & keep[shots, k].unsqueeze(1)
        # eq. 3: u_{i,j} * d_{i,k} - d_{i,j} * u_{i,k}, at the lags of the
        # record (see SourceIndependentCorrelationLoss.forward).
        r = torch.fft.irfft(U * D_k - D * U_k, n=m, dim=1)[:, :nt]
        per_trace = 0.5 * (r * r).sum(dim=1)                   # eq. 5, (ns, nr, nc)

        if keep is not None:
            per_trace = torch.where(keep, per_trace, torch.zeros_like(per_trace))
            if self.reduction == "mean":
                return per_trace.sum() / keep.sum().clamp_min(1)
        if self.reduction == "mean":
            return per_trace.mean()
        if self.reduction == "sum":
            return per_trace.sum()
        return per_trace.reshape(-1)


def source_independent_l2_loss(syn, obs, **kw) -> torch.Tensor:
    """Functional form of :class:`SourceIndependentL2Loss`."""
    return SourceIndependentL2Loss(**kw)(syn, obs)


def source_independent_correlation_loss(syn, obs, **kw) -> torch.Tensor:
    """Functional form of :class:`SourceIndependentCorrelationLoss`."""
    return SourceIndependentCorrelationLoss(**kw)(syn, obs)


__all__ = [
    "SourceIndependentCorrelationLoss",
    "SourceIndependentL2Loss",
    "source_independent_correlation_loss",
    "source_independent_l2_loss",
]
