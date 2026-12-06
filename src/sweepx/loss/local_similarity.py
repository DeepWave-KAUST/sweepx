"""Windowed-correlation misfit related to the local similarity of Fomel (2007).

For a synthetic trace :math:`s(t)` and an observed trace :math:`o(t)` the
loss evaluates the correlation coefficient

.. math::

    \\gamma = \\frac{\\langle a, b\\rangle}
                  {\\sqrt{\\langle a, a\\rangle\\,\\langle b, b\\rangle}}
    \\quad\\text{(Fomel 2007, eq. 8)}

in a sliding Gaussian window.  With :math:`S` the convolution with a
unit-sum Gaussian of standard deviation ``sigma_samples``,

.. math::

    \\gamma(t) = \\frac{S[s\\,o](t)}
                     {\\sqrt{\\max\\bigl(S[s^2](t)\\,S[o^2](t),\\ \\epsilon\\bigr)}},
    \\qquad \\gamma(t) \\in [-1, 1],

and the value returned per sample is

.. math::

    \\tfrac{1}{2}\\,w(t)\\,\\bigl(1-\\gamma(t)\\bigr)^2, \\qquad
    w(t) = \\frac{S[s^2](t)\\,S[o^2](t)}{\\max_t S[s^2](t)\\,S[o^2](t)} .

The energy weight :math:`w` removes the contribution of windows in which
either trace is silent (there :math:`\\gamma = 0` and
:math:`(1-\\gamma)^2 = 1`).  It depends on the synthetic data and is
differentiated with the rest of the loss.

Differences from the paper
--------------------------
* Fomel (2007) defines the local similarity as the component-wise product
  :math:`c_1 c_2` of two shaping-regularised inversions,

  .. math::

      c_1 = [\\lambda^2 I + S(A^TA - \\lambda^2 I)]^{-1} S A^T b
      \\quad\\text{(eq. 12)}, \\qquad
      c_2 = [\\lambda^2 I + S(B^TB - \\lambda^2 I)]^{-1} S B^T a
      \\quad\\text{(eq. 13)},

  the local form of :math:`\\gamma^2 = \\gamma_1\\gamma_2` (eqs. 9-11).  Eqs. 12
  and 13 are not solved here.  The loss uses the sliding-window form of
  eq. 8, which is a different quantity in general.  Its numerator
  :math:`S[s\\,o]` is the smoothed product :math:`S A^T b` that the paper
  identifies as the first conjugate-gradient iterate of eqs. 12-13 (text
  after eq. 13).
* :math:`\\gamma(t)` keeps its sign, so a polarity reversal gives
  :math:`\\gamma = -1`; :math:`c_1 c_2` is the analogue of :math:`\\gamma^2`.
* :math:`S` is a Gaussian truncated at four standard deviations, applied
  with replicate padding of the product series.  The shaping operator in the
  paper's example (after eq. 7) is a triangle smoother.
* The paper defines an attribute and no misfit function.  The misfit
  :math:`\\tfrac12 w (1-\\gamma)^2` and the energy weight :math:`w` are not
  taken from it.
* ``eps`` (default ``1e-12``) is a floor on :math:`S[s^2]\\,S[o^2]`, a fourth
  power of the amplitude.  For data with amplitudes of about ``1e-3`` or
  less the floor is active, :math:`\\gamma` is reduced and the loss is no
  longer independent of the amplitude; scale the data or lower ``eps``.
* ``reduction="mean"`` (default) averages over all samples of the traces
  that are not fully masked.
* The mask is applied as a mute to both data sets before the windows are
  formed; traces that are masked everywhere are left out.

Equation numbers follow the Madagascar reproducible version of the paper.

References
----------
* Fomel, S. (2007). *Local seismic attributes.*  **Geophysics** 72 (3),
  A29-A33.  doi:10.1190/1.2437573
"""

from __future__ import annotations

import torch

from .base import BaseFWILoss


def _gaussian_kernel(sigma_samples: float, device, dtype) -> torch.Tensor:
    """1-D Gaussian convolution kernel with standard deviation ``sigma_samples``.

    The kernel is truncated at +/- 4 sigma and normalised to unit sum.
    """
    r = max(1, int(4.0 * sigma_samples))
    x = torch.arange(-r, r + 1, device=device, dtype=dtype)
    k = torch.exp(-0.5 * (x / sigma_samples) ** 2)
    return (k / k.sum()).view(1, 1, -1)


def _smooth(x: torch.Tensor, kernel: torch.Tensor) -> torch.Tensor:
    """Conv1d over the last axis with a single Gaussian kernel, replicate pad."""
    nt = x.shape[-1]
    r = kernel.shape[-1] // 2
    xp = torch.nn.functional.pad(x.unsqueeze(1), (r, r), mode="replicate")
    y = torch.nn.functional.conv1d(xp, kernel).squeeze(1)
    return y.view(*x.shape[:-1], nt)


class LocalSimilarityLoss(BaseFWILoss):
    """Energy-weighted misfit of the Gaussian-window correlation coefficient.

    The correlation coefficient of Fomel (2007, eq. 8) is evaluated in a
    sliding Gaussian window; this is not the local similarity of Fomel
    (2007, eqs. 12-13).  See the module docstring.

    Parameters
    ----------
    sigma_samples
        Standard deviation of the Gaussian sliding window, in samples.
        Smaller values are more local; larger values approach the
        whole-trace correlation of :class:`GlobalCorrelationLoss`.
    eps
        Floor on the product of the two windowed energies (under the square
        root) and on the peak of the energy weight.
    reduction, mask
        See :class:`BaseFWILoss`.  The mask is applied as a mute to both
        data sets; traces that are masked everywhere are left out.
    """

    def __init__(
        self,
        sigma_samples: float = 8.0,
        eps: float = 1e-12,
        reduction: str = "mean",
        mask: "torch.Tensor | None" = None,
    ) -> None:
        super().__init__(reduction=reduction, mask=mask)
        if sigma_samples <= 0:
            raise ValueError(f"sigma_samples must be > 0, got {sigma_samples}")
        self.sigma_samples = float(sigma_samples)
        self.eps = float(eps)

    def forward(self, syn: torch.Tensor, obs: torch.Tensor) -> torch.Tensor:
        s, o, _index, _ntr = self._live_traces(syn, obs)
        if s.shape[0] == 0:
            return self._reduce_traces(s.sum(dim=-1), _index, _ntr)
        k = _gaussian_kernel(self.sigma_samples, s.device, s.dtype)

        # Fomel 2007, eq. 8 with the dot products taken in a Gaussian window
        # (not eqs. 12-13).
        sx = _smooth(s * o, k)              # numerator
        ss = _smooth(s * s, k)
        oo = _smooth(o * o, k)
        denom = torch.sqrt((ss * oo).clamp_min(self.eps))
        gamma = sx / denom                  # shape (N, nt) in [-1, 1] approx

        # Energy weight (not in Fomel 2007), kept in the graph:
        # only count samples where BOTH signals carry energy.
        # Without this, silent-trace boundaries contribute spurious (1-0)^2 =
        # 1 to the loss because gamma = 0/sqrt(eps) -> 0 there.
        energy = ss * oo
        peak = energy.amax(dim=-1, keepdim=True).clamp_min(self.eps)
        w = energy / peak                   # in [0, 1] per sample

        # Misfit of this package; Fomel 2007 defines no misfit function.
        pw = 0.5 * w * (1.0 - gamma) ** 2
        return self._reduce_traces(pw, _index, _ntr)


def local_similarity_loss(
    syn,
    obs,
    sigma_samples: float = 8.0,
    eps: float = 1e-12,
    reduction: str = "mean",
) -> torch.Tensor:
    return LocalSimilarityLoss(
        sigma_samples=sigma_samples, eps=eps, reduction=reduction
    )(syn, obs)


__all__ = ["LocalSimilarityLoss", "local_similarity_loss"]
