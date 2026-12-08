"""Jensen-Shannon divergence misfit between normalised traces.

Each trace is mapped to a discrete probability distribution by a positive
transform (``positive``, default ``"square"``) followed by division by its
sum.  With :math:`m = \\tfrac12 (p + q)` the loss of one trace is

.. math::

    \\mathrm{JSD}(p, q) = \\tfrac12\\,\\mathrm{KL}(p\\,\\|\\,m)
        + \\tfrac12\\,\\mathrm{KL}(q\\,\\|\\,m),
    \\qquad
    \\mathrm{KL}(p\\,\\|\\,m) = \\sum_t p(t) \\log\\frac{p(t)}{m(t)} .

In terms of the quantity studied by Endres & Schindelin (2003),

.. math::

    D_{PQ}^2 = D(P\\,\\|\\,R) + D(Q\\,\\|\\,R)
        = \\sum_i \\Bigl( p_i \\log\\frac{2 p_i}{p_i + q_i}
        + q_i \\log\\frac{2 q_i}{p_i + q_i} \\Bigr),
    \\qquad R = \\tfrac12 (P + Q)
    \\quad\\text{(eq. 1)},

the loss is :math:`\\mathrm{JSD} = \\tfrac12 D_{PQ}^2`.  The maximum of
:math:`D_{PQ}^2` is :math:`2 \\log 2` (Endres & Schindelin 2003),
so :math:`0 \\le \\mathrm{JSD} \\le \\log 2`.

The loss equals :math:`\\mathrm{JSD}(P\\|D)` of Yan et al. (2024, eq. 3), who
use it as an FWI misfit.  Yan et al. (2024, eq. 4) turn a trace :math:`s`
into a distribution by :math:`s/\\max|s| + 1.1`, scaled to unit integral;
``positive="peak_linear"`` with ``c=None`` (1.1) gives that transform.

Differences from the paper
--------------------------
* The value is :math:`\\tfrac12` of Endres & Schindelin (2003), eq. 1, and
  equal to Yan et al. (2024), eq. 3.
* The metric of Endres & Schindelin (2003) is the square root
  :math:`D_{PQ}`.  The loss is the divergence itself, without the square
  root.
* Natural logarithms are used.  ``normalize_by_log2=True`` divides by
  :math:`\\log 2`, which maps the loss to :math:`[0, 1]`.
* The arguments of the logarithms are clamped at :math:`10^{-30}`.
* Traces are made positive by ``"square"`` (default), ``"abs"``,
  ``"linear"`` (:math:`d + c`), ``"peak_linear"``
  (:math:`d/\\max_t|d| + c`, per trace) or ``"exp"`` and then scaled to unit
  sum.  The default is not the transform of Yan et al. (2024, eq. 4); use
  ``positive="peak_linear"`` for it.
  Endres & Schindelin (2003) deal with probability distributions only.  With
  ``positive="linear"`` and ``c=None`` the constant is taken from the data of
  the call and stays in the autograd graph.  ``"linear"`` adds one constant
  to all traces of the call, unlike Yan et al. (2024, eq. 4).
* With ``positive="peak_linear"`` the peak :math:`\\max_t|d|` of each trace
  stays in the autograd graph; Yan et al. (2024) do not say whether their
  adjoint source includes its derivative.  A trace of zeros (peak at most
  ``1e-30``) becomes the uniform distribution.
* The mask is applied as a mute and fully masked traces are skipped.
  ``reduction="mean"`` averages over the live traces.

References
----------
* Endres, D. M. & Schindelin, J. E. (2003). *A new metric for
  probability distributions.*  **IEEE Trans. Inf. Theory** 49 (7),
  1858-1860.  doi:10.1109/TIT.2003.813506
* Yan, Y., Chen, X., Li, J., et al. (2024). *Multiparameter
  shallow-seismic waveform inversion based on the Jensen-Shannon
  divergence.*  **Geophys. J. Int.** 238 (1), 132-155.
  doi:10.1093/gji/ggae143
* Lin, J. (1991). *Divergence measures based on the Shannon entropy.*
  **IEEE Trans. Inf. Theory** 37 (1), 145-151.  doi:10.1109/18.61115
"""

from __future__ import annotations

import math

import torch

from ._utils import normalize_density, positive_transform
from .base import BaseFWILoss


class JensenShannonLoss(BaseFWILoss):
    """Jensen-Shannon divergence between positive, normalised traces;
    half of :math:`D_{PQ}^2` of Endres & Schindelin (2003), eq. 1.

    Parameters
    ----------
    positive : {"square", "abs", "linear", "peak_linear", "exp"}
        Positive transform applied to each trace before normalisation.
        ``"peak_linear"`` is :math:`d/\\max_t|d| + c` per trace, the transform
        of Yan et al. (2024, eq. 4).
    c : float, optional
        Constant of the ``"linear"`` and ``"peak_linear"`` transforms.  For
        ``"linear"``, ``None`` takes the largest absolute amplitude of the
        synthetic and observed live traces of the call, plus ``1e-6``; this
        value stays in the autograd graph.  For ``"peak_linear"``, ``None``
        is 1.1 (Yan et al. 2024, eq. 4) and ``c`` must be at least 1.  Passing
        ``c`` with any other transform raises an error.
    normalize_by_log2 : bool
        Divide by :math:`\\log 2` so that the loss lies in :math:`[0, 1]`.
    reduction, mask
        See :class:`BaseFWILoss`.  The mask is applied as a mute; traces that
        are masked everywhere are skipped.
    """

    def __init__(
        self,
        positive: str = "square",
        c: "float | None" = None,
        normalize_by_log2: bool = False,
        reduction: str = "mean",
        mask: "torch.Tensor | None" = None,
    ) -> None:
        super().__init__(reduction=reduction, mask=mask)
        if positive not in ("square", "abs", "linear", "peak_linear", "exp"):
            raise ValueError(f"unknown positive='{positive}'")
        if c is not None and positive not in ("linear", "peak_linear"):
            raise ValueError(
                f"c is used only by positive='linear' or 'peak_linear', "
                f"got positive='{positive}'")
        if positive == "peak_linear":
            if c is None:
                c = 1.1  # Yan et al. 2024, eq. 4
            if c < 1.0:
                raise ValueError(
                    f"positive='peak_linear' needs c >= 1 so that "
                    f"d/max|d| + c >= 0, got c={c}")
        self.positive = positive
        self.c = float(c) if c is not None else None
        self.normalize_by_log2 = bool(normalize_by_log2)

    def forward(self, syn: torch.Tensor, obs: torch.Tensor) -> torch.Tensor:
        s, o, _index, _ntr = self._live_traces(syn, obs)
        if s.shape[0] == 0:
            return self._reduce_traces(s.sum(dim=-1), _index, _ntr)

        if self.positive == "peak_linear":
            # Yan et al. 2024, eq. 4: s / max|s| + 1.1 per trace (the unit
            # integral follows below).  The peak stays in the graph.
            fs = s / s.abs().amax(dim=-1, keepdim=True).clamp_min(1e-30) + self.c
            fo = o / o.abs().amax(dim=-1, keepdim=True).clamp_min(1e-30) + self.c
        else:
            c_param = self.c
            if self.positive == "linear" and c_param is None:
                # Kept in the graph: the constant depends on the synthetic.
                c_param = torch.max(s.abs().max(), o.abs().max()) + 1e-6
            fs = positive_transform(s, method=self.positive, c=c_param)
            fo = positive_transform(o, method=self.positive, c=c_param)
        p = normalize_density(fs, dim=-1)
        q = normalize_density(fo, dim=-1)
        # Endres & Schindelin 2003, eq. 1: R = (P + Q) / 2 and the two
        # relative entropies D(P||R), D(Q||R); the loss is half their sum.
        m = 0.5 * (p + q)
        eps = 1e-30
        kl_pm = (p * (torch.log(p.clamp_min(eps)) - torch.log(m.clamp_min(eps)))).sum(dim=-1)
        kl_qm = (q * (torch.log(q.clamp_min(eps)) - torch.log(m.clamp_min(eps)))).sum(dim=-1)
        per_trace = 0.5 * (kl_pm + kl_qm)

        if self.normalize_by_log2:
            per_trace = per_trace / math.log(2.0)

        return self._reduce_traces(per_trace, _index, _ntr)


def jensen_shannon_loss(
    syn: torch.Tensor,
    obs: torch.Tensor,
    positive: str = "square",
    c: "float | None" = None,
    normalize_by_log2: bool = False,
    reduction: str = "mean",
) -> torch.Tensor:
    """Functional form of :class:`JensenShannonLoss`."""
    return JensenShannonLoss(
        positive=positive,
        c=c,
        normalize_by_log2=normalize_by_log2,
        reduction=reduction,
    )(syn, obs)


__all__ = ["JensenShannonLoss", "jensen_shannon_loss"]
