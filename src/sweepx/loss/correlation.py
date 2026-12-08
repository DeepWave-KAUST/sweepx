"""Amplitude-normalised correlation misfits.

Both losses act on unit-norm traces :math:`\\hat d(t) = d(t)/\\|d\\|_2`, one
trace per shot, receiver and component.

1. **Global correlation** (normalised zero-lag cross-correlation),
   :class:`GlobalCorrelationLoss`.  Per trace

   .. math::
       \\chi = 1 - \\sum_t \\hat d_{\\mathrm{syn}}(t)\\,\\hat d_{\\mathrm{obs}}(t)
            = 1 - \\frac{\\int d_{\\mathrm{obs}}\\,d_{\\mathrm{syn}}\\,dt}
                       {\\sqrt{\\int d_{\\mathrm{obs}}^2\\,dt\\,\\int d_{\\mathrm{syn}}^2\\,dt}}
       \\quad\\text{(Gao et al. 2023, eq. 37)}.

   With ``offset_one=False`` the per-trace value is :math:`-\\phi_k`, where

   .. math::
       \\phi_k = \\frac{d^{\\mathrm{sim}} \\otimes d^{\\mathrm{meas}}}
                     {\\|d^{\\mathrm{sim}}\\|\\,\\|d^{\\mathrm{meas}}\\|}
       \\quad\\text{(Routh et al. 2011, eq. 1)}

   is the normalised zero-lag cross-correlation that Routh et al. sum over
   receivers and maximise.

   With ``offset_one=False`` the sum over traces is the objective function
   :math:`E = \\sum_{i,j} -\\hat u_{i,j}\\cdot\\hat d_{i,j}` of Choi &
   Alkhalifah (2012, eq. 4), who call it the global correlation norm.

2. **Trace-normalised L2**, :class:`TraceNormalizedL2Loss`:

   .. math::
       \\mathcal{J}_{\\text{nL2}} = \\tfrac{1}{2}\\!\\sum_{\\text{trace}}
            \\sum_t \\bigl(\\hat d_{\\mathrm{syn}}(t) - \\hat d_{\\mathrm{obs}}(t)\\bigr)^2 .

   This is :math:`\\tfrac12` of :math:`E = \\sum_{i,j}\\|\\hat u_{i,j} - \\hat d_{i,j}\\|^2`
   of Choi & Alkhalifah (2012, eq. 6), who show that it differs from their
   eq. 4 by a constant.  Because :math:`\\|\\hat d\\|_2 = 1`, the per-trace value
   equals :math:`1 - \\langle\\hat d_{\\mathrm{syn}}, \\hat d_{\\mathrm{obs}}\\rangle`,
   i.e. Gao et al. (2023, eq. 37), so with ``reduction="sum"`` the two losses
   of this module have the same value and gradient on traces that are not
   dead.

Differences from the papers
---------------------------
:class:`GlobalCorrelationLoss`

* Routh et al. maximise :math:`\\sum_k \\phi_k`; the loss is minimised and
  returns :math:`1 - \\phi_k` (default, as Gao et al. eq. 37) or
  :math:`-\\phi_k` (``offset_one=False``).
* The trace of Routh et al. is the encoded simultaneous-source record of one
  receiver; here every (shot, receiver, component) trace is normalised on its
  own, over the whole record rather than a time window.
* ``reduction="mean"`` (default) divides the sum over traces by the number of
  traces; the papers sum.
* The sums over samples carry no ``dt``; the ratio does not depend on it.
* ``demean`` (off by default) removes the temporal mean of each trace before
  normalising; it is not part of the cited equations.
* A trace whose norm does not exceed ``eps`` is replaced by zeros and carries
  no gradient; its value is 1 (``offset_one=True``) or 0.  The papers have
  no such guard.
* The mask is reduced to one weight per trace, :math:`w = \\max_t |\\text{mask}|`;
  samples inside a trace are not muted.  With ``reduction="mean"`` the sum
  is divided by :math:`\\max(\\sum w, 1)`.

:class:`TraceNormalizedL2Loss`

* ``reduction="mean"`` (default) divides by the number of samples, not of
  traces, so the default value is :math:`1/n_t` times that of
  :class:`GlobalCorrelationLoss`.
* The norms are computed from the whole unmasked trace.  The mask multiplies
  the sample-wise misfit, and the mean divides by :math:`\\max(\\sum\\text{mask}, 1)`.
* A trace whose norm does not exceed ``eps`` is replaced by zeros and carries
  no gradient; the other trace of the pair then contributes
  :math:`\\tfrac12\\|\\hat d\\|^2 = \\tfrac12`.
* ``demean`` as above.

References
----------
* Choi, Y. & Alkhalifah, T. (2012). *Application of multi-source waveform
  inversion to marine streamer data using the global correlation norm.*
  **Geophys. Prospect.** 60 (4), 748-758.
  doi:10.1111/j.1365-2478.2012.01079.x
* Routh, P., Krebs, J., Lazaratos, S., Baumstein, A., Lee, S., Cha, Y. H.,
  Chikichev, I., Downey, N., Hinkley, D. & Anderson, J. (2011). *Encoded
  simultaneous source full-wavefield inversion for spectrally shaped
  marine streamer data.* SEG Tech. Progr. Expanded Abstracts, 2433-2438.
  doi:10.1190/1.3627697
* Gao, Y., Tilmann, F. & Rietbrock, A. (2023). *A review of misfit functions
  for adjoint full waveform inversion in seismology.* **Geophys. J. Int.**
  235 (3), 2794-2827. doi:10.1093/gji/ggad372
"""

from __future__ import annotations

import torch

from ._utils import l2_normalize
from .base import BaseFWILoss, flatten_traces, to_canonical


class GlobalCorrelationLoss(BaseFWILoss):
    """Global-correlation misfit (Gao et al. 2023, eq. 37; Routh et al. 2011, eq. 1).

    See the module docstring for the formula and the differences from the
    papers.

    Parameters
    ----------
    offset_one
        If True (default) compute :math:`1 - \\langle\\hat d_s, \\hat d_o\\rangle`
        per trace (Gao et al. 2023, eq. 37), so a perfect match gives 0.
        Otherwise return :math:`-\\langle\\hat d_s, \\hat d_o\\rangle`, the
        negative of :math:`\\phi_k` in Routh et al. (2011, eq. 1).
    demean
        If True, subtract the per-trace temporal mean before L2-normalising.
        This makes the misfit insensitive to a DC offset.  For bandpassed
        data the mean is already close to zero and the effect is small.
        Default False, which is the form of the cited equations.
    eps
        A trace whose L2 norm does not exceed ``eps`` is treated as dead: it
        is replaced by zeros and carries no gradient.
    reduction, mask
        ``"mean"`` averages over traces.  The mask is reduced to one weight
        per trace, ``max(|mask|)`` along time; it does not mute samples
        inside a trace.
    """

    def __init__(
        self,
        offset_one: bool = True,
        demean: bool = False,
        eps: float = 1e-12,
        reduction: str = "mean",
        mask: "torch.Tensor | None" = None,
    ) -> None:
        super().__init__(reduction=reduction, mask=mask)
        self.offset_one = bool(offset_one)
        self.demean = bool(demean)
        self.eps = float(eps)

    def forward(self, syn: torch.Tensor, obs: torch.Tensor) -> torch.Tensor:
        syn_c, _ = to_canonical(syn)
        obs_c, _ = to_canonical(obs)
        if syn_c.shape != obs_c.shape:
            raise ValueError(
                f"shape mismatch: syn={tuple(syn.shape)} obs={tuple(obs.shape)}"
            )

        # Flatten to (N, nt) and L2-normalise per trace.
        syn_f, canon = flatten_traces(syn_c)
        obs_f, _ = flatten_traces(obs_c)
        if self.demean:
            syn_f = syn_f - syn_f.mean(dim=-1, keepdim=True)
            obs_f = obs_f - obs_f.mean(dim=-1, keepdim=True)
        syn_n = l2_normalize(syn_f, dim=-1, eps=self.eps)
        obs_n = l2_normalize(obs_f, dim=-1, eps=self.eps)

        # phi_k of Routh 2011, eq. 1 (zero-lag correlation of unit-norm traces)
        per_trace_corr = (syn_n * obs_n).sum(dim=-1)   # (N,)
        if self.offset_one:
            # Gao 2023, eq. 37
            per_trace = 1.0 - per_trace_corr
        else:
            # -phi_k; Routh 2011, eq. 1 is maximised
            per_trace = -per_trace_corr

        # Trace-level reduction -> a scalar.  We don't have a per-sample mask
        # here, so honour reduction directly on the per-trace values.
        if self.mask is not None:
            # If the user supplied a sample-level mask, collapse it to a
            # per-trace weight by max(|mask|) along time so dead traces are 0.
            mask, _ = flatten_traces(
                self._canonical_mask(tuple(syn.shape), syn_c)
            )
            w = mask.abs().amax(dim=-1)                 # (N,)
            num = (per_trace * w).sum()
            if self.reduction == "mean":
                denom = w.sum().clamp_min(1.0)
                return num / denom
            if self.reduction == "sum":
                return num
            return per_trace * w
        if self.reduction == "mean":
            return per_trace.mean()
        if self.reduction == "sum":
            return per_trace.sum()
        return per_trace


class TraceNormalizedL2Loss(BaseFWILoss):
    """Trace-by-trace amplitude-normalised L2 misfit.

    Returns :math:`\\tfrac12(\\hat d_s - \\hat d_o)^2` per sample, with
    :math:`\\hat d = d/\\|d\\|_2` per trace, :math:`\\tfrac12` of Choi &
    Alkhalifah (2012, eq. 6).  Summed over
    a trace it equals :math:`1 - \\langle\\hat d_s, \\hat d_o\\rangle`
    (Gao et al. 2023, eq. 37).  See the module docstring for the differences.

    Parameters
    ----------
    demean
        If True, subtract the per-trace temporal mean before L2-normalising.
        See :class:`GlobalCorrelationLoss`.
    eps
        A trace whose L2 norm does not exceed ``eps`` is replaced by zeros
        and carries no gradient.
    reduction, mask
        ``"mean"`` averages over samples.  The mask multiplies the
        sample-wise misfit; the norms use the whole unmasked trace.
    """

    def __init__(
        self,
        demean: bool = False,
        eps: float = 1e-12,
        reduction: str = "mean",
        mask: "torch.Tensor | None" = None,
    ) -> None:
        super().__init__(reduction=reduction, mask=mask)
        self.demean = bool(demean)
        self.eps = float(eps)

    def _pointwise(self, syn: torch.Tensor, obs: torch.Tensor) -> torch.Tensor:
        # L2-normalise per trace along time.  ``syn`` and ``obs`` are
        # canonical (ns, nt, nr, nc).  Time axis = -3.
        if self.demean:
            syn = syn - syn.mean(dim=-3, keepdim=True)
            obs = obs - obs.mean(dim=-3, keepdim=True)
        syn_n = l2_normalize(syn, dim=-3, eps=self.eps)
        obs_n = l2_normalize(obs, dim=-3, eps=self.eps)
        d = syn_n - obs_n
        # Summed over a trace: 1 - <syn_n, obs_n>, i.e. Gao 2023, eq. 37.
        return 0.5 * d * d


def global_correlation_loss(
    syn: torch.Tensor,
    obs: torch.Tensor,
    offset_one: bool = True,
    demean: bool = False,
    eps: float = 1e-12,
    reduction: str = "mean",
) -> torch.Tensor:
    """Functional NCC misfit; see :class:`GlobalCorrelationLoss`."""
    return GlobalCorrelationLoss(
        offset_one=offset_one, demean=demean, eps=eps, reduction=reduction
    )(syn, obs)


def trace_normalized_l2_loss(
    syn: torch.Tensor,
    obs: torch.Tensor,
    demean: bool = False,
    eps: float = 1e-12,
    reduction: str = "mean",
) -> torch.Tensor:
    """Functional trace-normalised L2 misfit; see :class:`TraceNormalizedL2Loss`."""
    return TraceNormalizedL2Loss(demean=demean, eps=eps, reduction=reduction)(syn, obs)


__all__ = [
    "GlobalCorrelationLoss",
    "TraceNormalizedL2Loss",
    "global_correlation_loss",
    "trace_normalized_l2_loss",
]
