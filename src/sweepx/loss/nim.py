"""Normalised Integration Method (NIM) misfit of Donno, Chauris & Calandra (2013).

Each trace :math:`P(t)` is replaced by its normalised running energy

.. math::

    Q(P)(t) = \\frac{\\int_0^t P^2(\\tau)\\,\\mathrm d\\tau}
                   {\\int_0^T P^2(\\tau)\\,\\mathrm d\\tau},
    \\qquad Q \\to 1 \\ \\text{as}\\ t \\to T
    \\quad\\text{(Donno et al. 2013, eq. 1.2)},

and the objective is the least-squares difference of these monotone
functions,

.. math::

    J_{\\mathrm{NIM}} = \\tfrac{1}{2}\\sum_{x} \\int_0^T
        \\bigl(Q(P) - Q(P^{\\mathrm{obs}})\\bigr)^2\\,\\mathrm d t
    \\quad\\text{(Donno et al. 2013, eq. 1.1)}.

The default ``positive="square"`` is the :math:`P^2` of eq. 1.2.  The paper
states that another positive function such as the absolute value or the
envelope can be used instead (text after eq. 1.3); ``positive="abs"`` is
the first of these.

:math:`\\int (Q_{\\mathrm{syn}} - Q_{\\mathrm{obs}})^2\\,dt` is the squared L2
distance between the two cumulative functions.  The 1-Wasserstein distance
between the normalised densities is :math:`\\int |Q_{\\mathrm{syn}} -
Q_{\\mathrm{obs}}|\\,dt`, a different quantity.

Differences from the paper
--------------------------
* :math:`Q` is a cumulative sum that includes the current sample, so its
  last value is 1.  The time integral of eq. 1.1 is evaluated with the
  trapezoidal rule and multiplied by ``dt``.
* ``dt`` defaults to 1 (integral in samples).  ``reduction="mean"``
  (default) divides the sum over traces of eq. 1.1 by the number of traces.
* The normalising sum of eq. 1.2 has a floor of ``1e-12``.  A trace whose
  summed positive signal is below it gives :math:`Q(T) < 1`.
* ``positive="linear"`` (:math:`P + c`) and ``positive="exp"``
  (:math:`e^P`) are not in the paper.  The envelope, which the paper
  mentions, is not implemented.  For ``"linear"`` without ``c``, the offset
  is the largest absolute value of the synthetic and observed traces of the
  call plus ``1e-6``; it depends on the synthetic data and is
  differentiated.
* The gradient is obtained by automatic differentiation of eq. 1.1; the
  adjoint source of eq. 1.3 is not coded separately.
* The mask is applied as a mute to both data sets before :math:`Q` is
  formed; traces that are masked everywhere are left out.
* The paper refers to Liu et al. (2011) and Chauris et al. (2012) for the
  method.  Neither paper is in the reference library; the implementation
  is not checked against them.

References
----------
* Chauris, H., Donno, D. & Calandra, H. (2012). *Velocity estimation with
  the normalized integration method.*  74th EAGE Conference & Exhibition,
  W020.  doi:10.3997/2214-4609.20148721
* Donno, D., Chauris, H. & Calandra, H. (2013). *Estimating the
  background velocity model with the normalized integration method.*
  75th EAGE Conference & Exhibition.  doi:10.3997/2214-4609.20130411
* Liu, J., Chauris, H. & Calandra, H. (2011). *The normalized integration
  method - an alternative to full waveform inversion?*  Near Surface 2011,
  17th EAGE European Meeting of Environmental and Engineering Geophysics,
  B07.  doi:10.3997/2214-4609.20144373
"""

from __future__ import annotations

import torch

from ._utils import normalize_density, positive_transform
from .base import BaseFWILoss


class NIMLoss(BaseFWILoss):
    """Normalised Integration Method misfit (Donno et al. 2013, eqs. 1.1-1.2).

    Parameters
    ----------
    positive : {"square", "abs", "linear", "exp"}
        Positive function applied before the integration.  ``"square"``
        (default) is eq. 1.2; ``"abs"`` is mentioned in the paper;
        ``"linear"`` and ``"exp"`` are not from the paper.
    c
        Offset for ``positive="linear"``.  When ``None`` it is taken from
        the data of the call and stays in the graph.
    dt
        Sampling interval of the time integral of eq. 1.1.  Default 1.
    reduction, mask
        See :class:`BaseFWILoss`.  ``"mean"`` averages over traces.  The
        mask is applied as a mute to both data sets; traces that are masked
        everywhere are left out.
    """

    def __init__(
        self,
        positive: str = "square",
        c: "float | None" = None,
        dt: float = 1.0,
        reduction: str = "mean",
        mask: "torch.Tensor | None" = None,
    ) -> None:
        super().__init__(reduction=reduction, mask=mask)
        if positive not in ("square", "abs", "linear", "exp"):
            raise ValueError(f"unknown positive='{positive}'")
        if dt <= 0:
            raise ValueError(f"dt must be > 0, got {dt}")
        self.positive = positive
        self.c = float(c) if c is not None else None
        self.dt = float(dt)

    def forward(self, syn: torch.Tensor, obs: torch.Tensor) -> torch.Tensor:
        # Work per trace.
        syn_f, obs_f, _index, _ntr = self._live_traces(syn, obs)
        if syn_f.shape[0] == 0:
            return self._reduce_traces(syn_f.sum(dim=-1), _index, _ntr)

        # Map to non-negative and normalise to a probability density on time.
        c_param = self.c
        if self.positive == "linear" and c_param is None:
            # Use a common offset for the two signals so they remain comparable.
            # Kept in the graph: the constant depends on the synthetic.
            c_param = torch.max(syn_f.abs().max(), obs_f.abs().max()) + 1e-6
        fs = positive_transform(syn_f, method=self.positive, c=c_param)
        fo = positive_transform(obs_f, method=self.positive, c=c_param)
        ps = normalize_density(fs, dim=-1)
        po = normalize_density(fo, dim=-1)

        # Q(P) of Donno 2013, eq. 1.2 (cumulative sum of the normalised signal)
        Fs = torch.cumsum(ps, dim=-1)
        Fo = torch.cumsum(po, dim=-1)
        # Donno 2013, eq. 1.1 per trace:
        # trapezoidal numerical integration of (Fs - Fo)^2 over time.
        diff2 = (Fs - Fo) ** 2
        per_trace = 0.5 * self.dt * (
            diff2.sum(dim=-1) - 0.5 * (diff2[..., 0] + diff2[..., -1])
        )                                                     # (N,)
        return self._reduce_traces(per_trace, _index, _ntr)


def nim_loss(
    syn: torch.Tensor,
    obs: torch.Tensor,
    positive: str = "square",
    c: "float | None" = None,
    dt: float = 1.0,
    reduction: str = "mean",
) -> torch.Tensor:
    return NIMLoss(positive=positive, c=c, dt=dt, reduction=reduction)(syn, obs)


__all__ = ["NIMLoss", "nim_loss"]
