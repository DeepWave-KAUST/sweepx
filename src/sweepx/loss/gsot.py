"""Graph-space optimal transport (GSOT) misfit of Métivier et al. (2019).

A sampled trace is seen as the point cloud :math:`(t_i, d_i)` in the
time-amplitude plane (Métivier et al. 2019, eq. 32).  Between two clouds of
:math:`K` points of equal mass the :math:`p`-Wasserstein distance is a linear
sum assignment problem,

.. math::

    W_p(\\mu, \\nu)^p = \\frac{1}{K} \\min_{\\sigma \\in S(K)}
        \\sum_{i=1}^{K} \\|u_i - v_{\\sigma(i)}\\|^p
    \\quad\\text{(eq. 16)},

and the misfit of one trace is, with the optimal permutation
:math:`\\sigma^*`,

.. math::

    h_{W_p}(d_\\mathrm{cal}, d_\\mathrm{obs}) = K\\,W_p^p =
        \\sum_{i=1}^{K} |t_i - t_{\\sigma^*(i)}|^p
        + |d_{\\mathrm{cal},i} - d_{\\mathrm{obs},\\sigma^*(i)}|^p
    \\quad\\text{(eqs. 31, 33)}.

Time and amplitude are balanced by a factor :math:`\\eta` on the amplitude,

.. math::

    c^\\eta_{ij} = |t_i - t_j|^p
        + |\\eta\\,(d_{\\mathrm{cal},i} - d_{\\mathrm{obs},j})|^p
    \\quad\\text{(eq. 90)}, \\qquad
    \\eta = \\frac{\\Delta T}{A} \\quad\\text{(eq. 92)},

where :math:`A` is the largest amplitude range of the two traces (eq. 88) and
:math:`\\Delta T` is the largest time shift expected.  The permutation is
piecewise constant in the data, so the adjoint source is

.. math::

    \\frac{\\partial h_{W_p}}{\\partial d_{\\mathrm{cal},k}} =
        p\\,\\eta^p\\,|d_{\\mathrm{cal},k} - d_{\\mathrm{obs},\\sigma^*(k)}|^{p-2}
        \\bigl(d_{\\mathrm{cal},k} - d_{\\mathrm{obs},\\sigma^*(k)}\\bigr)
    \\quad\\text{(eq. 91; eq. 70 for } \\eta = 1\\text{)}.

This module implements :math:`p = 2` with the cost

.. math::

    c_{ij} = \\eta_c\\,(t_i - t_j)^2 + (d_{\\mathrm{syn},i} - d_{\\mathrm{obs},j})^2 ,

i.e. eq. 90 with :math:`\\eta = \\eta_c^{-1/2}`, multiplied by :math:`\\eta_c`.
The assignment is solved exactly with
``scipy.optimize.linear_sum_assignment`` (:math:`O(n_t^3)`), the loss is
evaluated in PyTorch with the permutation held fixed, and automatic
differentiation gives :math:`2\\,(d_{\\mathrm{syn},i} - d_{\\mathrm{obs},\\sigma^*(i)})`,
which is eq. 70 for :math:`p = 2`.

Differences from the paper
--------------------------
* ``eta`` multiplies the squared time difference; in eq. 90 :math:`\\eta`
  multiplies the amplitude.  With :math:`\\eta = \\eta_c^{-1/2}` the
  permutation is the same and the value is :math:`\\eta_c` times eq. 89, so
  the loss has units of squared amplitude and the gradient is eq. 91 times
  :math:`\\eta_c`.
* With ``eta=None``, :math:`\\eta_c = (\\max|d_\\mathrm{obs}| / \\Delta T)^2`
  for each trace, with :math:`\\Delta T = n_t\\,\\Delta t / 4`.  This is eq. 92
  with :math:`A` replaced by the peak absolute amplitude of the observed
  trace (eq. 88 uses the largest range between the extrema of both traces)
  and with a default :math:`\\Delta T` of a quarter of the trace.  The paper
  gives no default for :math:`\\Delta T`; it is chosen by the user.
* Only :math:`p = 2` is implemented.
* The trace weights :math:`w_\\mathrm{obs}` of eqs. 98-99 (mean energy of the
  observed trace) are not applied.  With ``eta=None`` each trace carries the
  factor :math:`\\max|d_\\mathrm{obs}|^2 / \\Delta T^2` relative to eq. 89.
* The assignment is solved exactly.  The paper uses the auction algorithm
  with :math:`\\varepsilon`-scaling (section 4.2), which is approximate.
* ``max_shift_samples`` forbids assignments with :math:`|i - j|` above the
  given number of samples.  The paper has no such constraint; restricting the
  displacement is mentioned as a perspective in its section 6.
* The mask is applied as a mute and fully masked traces are skipped.
  ``reduction="mean"`` averages over the live traces; eq. 30 is a sum over
  sources and receivers.
* Métivier et al. (2018) is a different method: the trace is mapped to a
  Gaussian-smoothed graph on a 2-D (time, amplitude) grid (their eqs. 16-17)
  and compared with a Wasserstein distance on that grid (their eq. 19).
  There is no assignment problem in that paper, and it is not what this
  module computes.

Equation numbers of Métivier et al. (2019) follow the HAL version
(hal-02325618).

References
----------
* Métivier, L., Brossier, R., Mérigot, Q. & Oudet, E. (2019). *A graph
  space optimal transport distance as a generalization of Lp distances:
  application to a seismic imaging inverse problem.*  **Inverse Problems**
  35 (8), 085001.  doi:10.1088/1361-6420/ab206f
* Métivier, L., Allain, A., Brossier, R., Mérigot, Q., Oudet, E. &
  Virieux, J. (2018). *Optimal transport for mitigating cycle skipping
  in full-waveform inversion: A graph-space transform approach.*
  **Geophysics** 83 (5), R515-R540.  doi:10.1190/geo2017-0807.1
* Jonker, R. & Volgenant, A. (1987). *A shortest augmenting path
  algorithm for dense and sparse linear assignment problems.*
  **Computing** 38 (4), 325-340.  doi:10.1007/BF02278710
"""

from __future__ import annotations

from typing import Optional

import torch

from .base import BaseFWILoss

try:
    from scipy.optimize import linear_sum_assignment as _scipy_lsa  # type: ignore
    HAS_SCIPY = True
except ImportError:                                                   # pragma: no cover
    HAS_SCIPY = False


def _solve_assignment(cost: torch.Tensor) -> torch.Tensor:
    """Exact linear assignment (``scipy.optimize.linear_sum_assignment``, a modified Jonker-Volgenant algorithm).

    Parameters
    ----------
    cost
        ``(nt, nt)`` cost matrix (non-negative).

    Returns
    -------
    ``(nt,)`` LongTensor giving the column index assigned to each row.
    """
    if not HAS_SCIPY:                                                 # pragma: no cover
        raise RuntimeError(
            "GSOTLoss requires scipy.optimize.linear_sum_assignment. "
            "Install scipy: pip install scipy"
        )
    c = cost.detach().cpu().numpy()
    row_ind, col_ind = _scipy_lsa(c)
    return torch.as_tensor(col_ind, dtype=torch.long, device=cost.device)


class GSOTLoss(BaseFWILoss):
    """Graph-space optimal transport misfit for :math:`p = 2`
    (Métivier et al. 2019, eqs. 33 and 89-90, scaled by ``eta``).

    Parameters
    ----------
    eta
        Weight on the squared *time* difference, in units of squared
        amplitude over squared time.  It corresponds to
        :math:`\\eta^{-2}` of Métivier et al. (2019), eq. 90, i.e. to
        ``(A / Delta_T)**2`` in the notation of eq. 92.  If ``None``, it is
        set per trace from the peak absolute amplitude of the observed trace
        and ``Delta_T = nt * dt / 4``.
    dt
        Sampling interval in seconds.
    max_shift_samples
        If given, restrict the assignment to ``|i - j| <= max_shift_samples``.
        This constraint is not part of Métivier et al. (2019).  Pass ``None``
        (default) for the unrestricted assignment.
    reduction, mask
        See :class:`BaseFWILoss`.  The mask is applied as a mute; traces that
        are masked everywhere are skipped.
    """

    def __init__(
        self,
        eta: Optional[float] = None,
        dt: float = 1.0,
        max_shift_samples: Optional[int] = None,
        reduction: str = "mean",
        mask: "torch.Tensor | None" = None,
    ) -> None:
        super().__init__(reduction=reduction, mask=mask)
        if dt <= 0:
            raise ValueError(f"dt must be > 0, got {dt}")
        if eta is not None and eta <= 0:
            raise ValueError(f"eta must be > 0 if given, got {eta}")
        if max_shift_samples is not None and max_shift_samples <= 0:
            raise ValueError(
                f"max_shift_samples must be > 0 if given, got {max_shift_samples}"
            )
        self.eta = float(eta) if eta is not None else None
        self.dt = float(dt)
        self.max_shift_samples = (
            int(max_shift_samples) if max_shift_samples is not None else None
        )

    def forward(self, syn: torch.Tensor, obs: torch.Tensor) -> torch.Tensor:
        s, o, _index, _ntr = self._live_traces(syn, obs)
        if s.shape[0] == 0:
            return self._reduce_traces(s.sum(dim=-1), _index, _ntr)
        N, nt = s.shape

        t = torch.arange(nt, device=s.device, dtype=s.dtype) * self.dt
        # Time cost (same for every trace)
        time_cost = (t.unsqueeze(0) - t.unsqueeze(1)) ** 2          # (nt, nt)

        per_trace = torch.zeros(N, device=s.device, dtype=s.dtype)
        BIG = 1.0e30
        for n in range(N):
            # Amplitude part of Métivier et al. 2019, eq. 90 (p = 2)
            amp_cost = (s[n].unsqueeze(0) - o[n].unsqueeze(1)) ** 2  # (nt, nt) [j=obs_t, i=syn_t]
            # Effective eta
            eta = self.eta
            if eta is None:
                # eta = (max|d_obs| / Tshiftmax)^2 with Tshiftmax = nt*dt/4:
                # Métivier et al. 2019, eq. 92, with A = max|d_obs| (not eq. 88)
                # and Delta_T = nt*dt/4 (a default of this package).
                # The amplitude scale is taken from the observed trace only,
                # so eta is a constant of the inversion.
                d_max = float(o[n].abs().max())
                Tshift = nt * self.dt / 4.0
                eta = (d_max / Tshift) ** 2 + 1e-30
            # Total cost C[i, j] = eta * (t_i - t_j)^2 + (s_i - o_j)^2:
            # eta times Métivier et al. 2019, eq. 90, with eta_paper = eta**-0.5.
            # We orient so rows=i (syn time), cols=j (obs time).
            cost = eta * time_cost + amp_cost.t()
            if self.max_shift_samples is not None:
                # Forbid assignments with |i - j| > max_shift_samples.
                idx_i = torch.arange(nt, device=s.device).unsqueeze(1)
                idx_j = torch.arange(nt, device=s.device).unsqueeze(0)
                forbidden = (idx_i - idx_j).abs() > self.max_shift_samples
                cost = cost.masked_fill(forbidden, BIG)

            # Métivier et al. 2019, eq. 16: optimal permutation (exact solver).
            col = _solve_assignment(cost)
            # eta times eq. 89 with the optimal permutation held fixed; its
            # derivative is 2 (s_i - o_sigma(i)), eq. 70 for p = 2.
            o_perm = o[n][col]
            per_trace[n] = (eta * (t - t[col]) ** 2 + (s[n] - o_perm) ** 2).sum()

        return self._reduce_traces(per_trace, _index, _ntr)


def gsot_loss(
    syn,
    obs,
    eta: Optional[float] = None,
    dt: float = 1.0,
    max_shift_samples: Optional[int] = None,
    reduction: str = "mean",
) -> torch.Tensor:
    """Functional form of :class:`GSOTLoss`."""
    return GSOTLoss(
        eta=eta,
        dt=dt,
        max_shift_samples=max_shift_samples,
        reduction=reduction,
    )(syn, obs)


__all__ = ["GSOTLoss", "gsot_loss"]
