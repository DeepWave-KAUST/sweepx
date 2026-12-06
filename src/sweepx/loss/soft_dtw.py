"""Soft-DTW (differentiable dynamic time warping) misfit.

With the generalised minimum

.. math::

    \\min{}^\\gamma\\{a_1, \\dots, a_n\\} = -\\gamma \\log \\sum_{i=1}^{n} e^{-a_i/\\gamma}
    \\quad\\text{(Cuturi \\& Blondel 2017, section 2.1; Chen et al. 2022, eq. 3)},

soft-DTW between two series is

.. math::

    \\mathrm{dtw}_\\gamma(x, y) = \\min{}^\\gamma\\{\\langle A, \\Delta(x, y)\\rangle,\\ A \\in \\mathcal A_{n,m}\\}
    \\quad\\text{(Cuturi \\& Blondel 2017, section 2.1; Chen et al. 2022, eq. 2)},

where :math:`\\mathcal A_{n,m}` is the set of monotone alignment matrices and
:math:`\\Delta_{ij} = (x_i - y_j)^2` is the squared difference of two samples.
The two definitions carry no equation number in Cuturi & Blondel (2017).
The value is computed by the forward recursion

.. math::

    r_{i,j} = \\Delta_{ij} + \\min{}^\\gamma\\{r_{i-1,j-1},\\ r_{i-1,j},\\ r_{i,j-1}\\},
    \\qquad r_{0,0} = 0,\\quad r_{i,0} = r_{0,j} = \\infty

(Cuturi & Blondel 2017, algorithm 1, lines 2 and 5; Chen et al. 2022,
eq. 5), with :math:`\\mathrm{dtw}_\\gamma = r_{n,m}`.

With ``divergence=True`` (default) the value is

.. math::

    D_\\gamma(x, y) = \\mathrm{dtw}_\\gamma(x, y)
        - \\tfrac12\\bigl[\\mathrm{dtw}_\\gamma(x, x) + \\mathrm{dtw}_\\gamma(y, y)\\bigr],

the soft-DTW divergence attributed to Blondel, Mensch & Vert (2021).  Not
checked against the original paper: it is not in the reference library, so no
equation number is given, and its stated properties (non-negative, zero only
for :math:`x = y`) have not been verified there.

Differences from the paper
--------------------------
* The default output is the divergence :math:`D_\\gamma`, not
  :math:`\\mathrm{dtw}_\\gamma`.  Cuturi & Blondel (2017) and Chen et al. (2022)
  use :math:`\\mathrm{dtw}_\\gamma`, which can be negative.  ``divergence=False``
  gives :math:`\\mathrm{dtw}_\\gamma`.
* With ``normalize_by_length=True`` (default) the value is divided by
  :math:`n_t`.  Neither paper has this factor.
* The penalised distance of Chen et al. (2022), eq. 7
  (:math:`\\varepsilon_\\gamma + \\lambda\\langle W^*, I\\rangle`), is not
  implemented; the loss corresponds to :math:`\\lambda = 0`.
* The gradient comes from automatic differentiation through the recursion,
  not from the backward recursion of Cuturi & Blondel (2017), algorithm 2.
* :math:`\\gamma` has the units of the squared amplitude and the data are not
  normalised, so the effect of the default ``gamma=1`` depends on the
  amplitude scale of the data.
* The soft minimum is evaluated with ``logsumexp``, which serves the same
  purpose as the overflow-free form of Chen et al. (2022), eq. 4.
* The mask is applied as a mute and fully masked traces are skipped.
  ``reduction="mean"`` averages over the live traces.

Equation numbers follow the arXiv versions (Cuturi & Blondel: arXiv:1703.01541;
Chen et al.: arXiv:2109.04402).

References
----------
* Cuturi, M. & Blondel, M. (2017). *Soft-DTW: a differentiable loss
  function for time-series.*  **ICML**, PMLR 70, 894-903.  arXiv:1703.01541
* Chen, F., Peter, D. & Ravasi, M. (2022). *Cycle-skipping mitigation
  using misfit measurements based on differentiable dynamic time
  warping.*  **Geophysics** 87 (4), R325-R335.
  doi:10.1190/geo2021-0598.1  (arXiv:2109.04402)
* Blondel, M., Mensch, A. & Vert, J.-P. (2021). *Differentiable divergences
  between time series.*  **AISTATS**, PMLR 130.  (not in the reference
  library)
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
    (Cuturi & Blondel 2017, section 2.1; Chen et al. 2022, eq. 3).
    """
    # Stack to (N, 3) then logsumexp for numerical stability.
    stack = torch.stack([-a / gamma, -b / gamma, -c / gamma], dim=-1)
    return -gamma * torch.logsumexp(stack, dim=-1)


def _soft_dtw_forward(D: torch.Tensor, gamma: float) -> torch.Tensor:
    """Forward Soft-DTW recursion (Cuturi & Blondel 2017, algorithm 1;
    Chen et al. 2022, eq. 5).

    Parameters
    ----------
    D
        Pointwise cost ``(N, nt_s, nt_o)``.
    gamma
        Soft-min temperature; ``gamma -> 0`` recovers classical DTW.

    Returns
    -------
    ``(N,)`` Soft-DTW value per batch entry.
    """
    N, n, m = D.shape
    # Padded DP table with +inf on the boundary and R[0, 0] = 0
    # (Cuturi & Blondel 2017, algorithm 1, line 2).
    R = torch.full((N, n + 2, m + 2), float("inf"), device=D.device, dtype=D.dtype)
    R[:, 0, 0] = 0.0
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            # Cuturi & Blondel 2017, algorithm 1, line 5; Chen et al. 2022, eq. 5.
            R[:, i, j] = D[:, i - 1, j - 1] + _soft_min(
                R[:, i - 1, j], R[:, i, j - 1], R[:, i - 1, j - 1], gamma
            )
    return R[:, n, m]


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
        If True (default), return the soft-DTW divergence attributed to
        Blondel, Mensch & Vert (2021; not checked against the original
        paper),

        .. math::

            D_\\gamma(x, y) = \\mathrm{sDTW}_\\gamma(x, y)
                - \\tfrac{1}{2}\\bigl[\\mathrm{sDTW}_\\gamma(x, x)
                + \\mathrm{sDTW}_\\gamma(y, y)\\bigr].

        which is zero for :math:`x = y`.  Setting ``divergence=False``
        returns :math:`\\mathrm{dtw}_\\gamma` of Cuturi & Blondel (2017),
        which can be negative for ``gamma > 0`` because the soft minimum
        runs over all alignment paths.
    reduction, mask
        See :class:`BaseFWILoss`.  The mask is applied as a mute; traces that
        are masked everywhere are skipped.
    """

    def __init__(
        self,
        gamma: float = 1.0,
        normalize_by_length: bool = True,
        divergence: bool = True,
        reduction: str = "mean",
        mask: "torch.Tensor | None" = None,
    ) -> None:
        super().__init__(reduction=reduction, mask=mask)
        if gamma <= 0:
            raise ValueError(f"gamma must be > 0, got {gamma}")
        self.gamma = float(gamma)
        self.normalize_by_length = bool(normalize_by_length)
        self.divergence = bool(divergence)

    def forward(self, syn: torch.Tensor, obs: torch.Tensor) -> torch.Tensor:
        s, o, _index, _ntr = self._live_traces(syn, obs)
        if s.shape[0] == 0:
            return self._reduce_traces(s.sum(dim=-1), _index, _ntr)
        N, nt = s.shape

        # Pointwise cost matrix Delta[i, j] = (s[i] - o[j])^2 per trace
        # (squared Euclidean cost; Chen et al. 2022, text after eq. 1).
        D_so = (s.unsqueeze(-1) - o.unsqueeze(-2)) ** 2

        per_trace = _soft_dtw_forward(D_so, self.gamma)
        # Soft-DTW divergence (Blondel et al. 2021; not checked against the paper).
        if self.divergence:
            D_ss = (s.unsqueeze(-1) - s.unsqueeze(-2)) ** 2
            D_oo = (o.unsqueeze(-1) - o.unsqueeze(-2)) ** 2
            per_trace = per_trace - 0.5 * (
                _soft_dtw_forward(D_ss, self.gamma)
                + _soft_dtw_forward(D_oo, self.gamma)
            )
        if self.normalize_by_length:
            per_trace = per_trace / nt

        return self._reduce_traces(per_trace, _index, _ntr)


def soft_dtw_loss(
    syn,
    obs,
    gamma: float = 1.0,
    normalize_by_length: bool = True,
    divergence: bool = True,
    reduction: str = "mean",
) -> torch.Tensor:
    """Functional form of :class:`SoftDTWLoss`."""
    return SoftDTWLoss(
        gamma=gamma,
        normalize_by_length=normalize_by_length,
        divergence=divergence,
        reduction=reduction,
    )(syn, obs)


__all__ = ["SoftDTWLoss", "soft_dtw_loss"]
