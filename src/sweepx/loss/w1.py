"""Trace-by-trace 1-Wasserstein misfit from the 1-D cumulative-sum formula.

Each trace is turned into a discrete probability distribution by a positive
transform (``positive``) followed by division by its sum.  For
``positive="linear"`` this is

.. math::

    P(d) = \\frac{d + c}{\\langle d + c \\rangle}
    \\quad\\text{(Yang et al. 2018, eq. 27)}.

For two such distributions :math:`p, q` on the time axis, with cumulative
sums :math:`F, G`, the loss of one trace is

.. math::

    W_1(p, q) \\;=\\; \\int_0^T \\bigl|F(t) - G(t)\\bigr|\\,\\mathrm dt ,

the closed form of the 1-Wasserstein distance between two distributions on
the real line.  This closed form is a textbook result.  It is not an equation
of Métivier et al. (2016) or of Engquist & Froese (2014), so no equation
number is given for it.

Métivier et al. (2016) write the 1-Wasserstein distance in its dual form,

.. math::

    W_1(f, g) = \\max_{\\varphi \\in \\mathrm{Lip}_1}
        \\int \\varphi(x)\\,\\bigl(f(x) - g(x)\\bigr)\\,\\mathrm dx
    \\quad\\text{(eq. 5)}, \\qquad
    |\\varphi(x) - \\varphi(y)| \\le \\|x - y\\|_1
    \\quad\\text{(eq. 6)},

and build their FWI misfit from it by adding the bound
:math:`|\\varphi(x)| \\le c` (eq. 9):

.. math::

    \\widetilde W_1(d_\\mathrm{cal}, d_\\mathrm{obs}) =
        \\max_{\\varphi \\in \\mathrm{BLip}_1} \\int_t\\!\\int_{x_r}
        \\varphi(x_r, t)\\,\\bigl(d_\\mathrm{cal}(x_r, t)
        - d_\\mathrm{obs}(x_r, t)\\bigr)\\,\\mathrm dx_r\\,\\mathrm dt
    \\quad\\text{(eq. 13; discrete form eq. 15)}.

Differences from the paper
--------------------------
* The loss is not the misfit of Métivier et al. (2016), eq. 13.  That misfit
  is evaluated on a whole shot gather in (receiver, time), on the signed
  residual without positive transform or normalisation, with the bound of
  eq. 9, and is solved iteratively by a proximal splitting method (SDMM).
  Here every trace is treated separately in time, the data are made positive
  and normalised, there is no bound and no Lipschitz constraint across
  receivers, and the 1-D closed form is evaluated directly.
* Positivity and unit mass follow Yang et al. (2018), eq. 27, for
  ``positive="linear"``.  ``"square"``, ``"abs"`` and ``"exp"`` are further
  options of this package.
* Yang et al. (2018) keep :math:`c` fixed during the inversion (about
  :math:`1.1\\,|g_{\\min}|`).  With ``c=None`` the constant is
  :math:`\\max(|d_\\mathrm{syn}|, |d_\\mathrm{obs}|) + 10^{-6}` over all live
  traces of the call; it depends on the synthetic data and stays in the
  autograd graph.  Pass ``c`` to keep it fixed.
* :math:`F` and :math:`G` are cumulative sums and the integral is the
  trapezoidal sum
  :math:`\\Delta t\\,(\\sum_k |F_k - G_k| - \\tfrac12|F_0 - G_0|
  - \\tfrac12|F_{n_t-1} - G_{n_t-1}|)`.  The last term is zero; the first
  makes the value smaller than the rectangle sum by
  :math:`\\tfrac12\\Delta t\\,|p_0 - q_0|`.
* The mask is applied as a mute and fully masked traces are skipped.
  ``reduction="mean"`` averages over the live traces; the papers sum over
  traces and shots (Métivier et al. 2016, eq. 12).

Equation numbers of Métivier et al. (2016) follow the submitted preprint
(``submitted to Geophys. J. Int.``); those of Yang et al. (2018) follow the
arXiv version (arXiv:1612.05075).

References
----------
* Métivier, L., Brossier, R., Mérigot, Q., Oudet, E. & Virieux, J. (2016).
  *Measuring the misfit between seismograms using an optimal transport
  distance: application to full waveform inversion.*  **Geophys. J. Int.**
  205 (1), 345-377.  doi:10.1093/gji/ggw014
* Yang, Y., Engquist, B., Sun, J. & Hamfeldt, B. F. (2018). *Application of
  optimal transport and the quadratic Wasserstein metric to full-waveform
  inversion.*  **Geophysics** 83 (1), R43-R62.  doi:10.1190/geo2016-0663.1
* Engquist, B. & Froese, B. D. (2014). *Application of the Wasserstein
  metric to seismic signals.*  **Commun. Math. Sci.** 12 (5), 979-988.
  doi:10.4310/CMS.2014.v12.n5.a7
"""

from __future__ import annotations

import torch

from ._utils import normalize_density, positive_transform
from .base import BaseFWILoss


class Wasserstein1Loss(BaseFWILoss):
    """Trace-by-trace 1-Wasserstein misfit, :math:`\\int |F - G|\\,dt`.

    This is the 1-D closed form applied to positive, normalised traces.  It is
    not the gather-wide bounded dual problem of Métivier et al. (2016),
    eq. 13; see the module docstring.

    Parameters
    ----------
    positive : {"linear", "square", "abs", "exp"}
        Positive transform applied to each trace before normalisation.
        ``"linear"`` with the normalisation is Yang et al. (2018), eq. 27.
    c : float, optional
        Constant of the ``"linear"`` transform.  ``None`` takes the largest
        absolute amplitude of the synthetic and observed live traces of the
        call, plus ``1e-6``; this value stays in the autograd graph.
    dt : float
        Sampling interval; the result is in time units.
    reduction, mask
        See :class:`BaseFWILoss`.  The mask is applied as a mute; traces that
        are masked everywhere are skipped.
    """

    def __init__(
        self,
        positive: str = "linear",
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
        s, o, _index, _ntr = self._live_traces(syn, obs)
        if s.shape[0] == 0:
            return self._reduce_traces(s.sum(dim=-1), _index, _ntr)

        c_param = self.c
        if self.positive == "linear" and c_param is None:
            # Kept in the graph: the constant depends on the synthetic.
            c_param = torch.max(s.abs().max(), o.abs().max()) + 1e-6
        # Yang et al. 2018, eq. 27 when positive="linear": (d + c) / <d + c>.
        fs = positive_transform(s, method=self.positive, c=c_param)
        fo = positive_transform(o, method=self.positive, c=c_param)
        ps = normalize_density(fs, dim=-1)
        po = normalize_density(fo, dim=-1)

        Fs = torch.cumsum(ps, dim=-1)
        Fo = torch.cumsum(po, dim=-1)
        # 1-D closed form W1 = int |F - G| dt (trapezoidal sum).  This is not
        # the bounded dual problem of Métivier et al. 2016, eq. 13.
        diff = (Fs - Fo).abs()
        per_trace = self.dt * (diff.sum(dim=-1) - 0.5 * (diff[..., 0] + diff[..., -1]))

        return self._reduce_traces(per_trace, _index, _ntr)


def w1_loss(
    syn: torch.Tensor,
    obs: torch.Tensor,
    positive: str = "linear",
    c: "float | None" = None,
    dt: float = 1.0,
    reduction: str = "mean",
) -> torch.Tensor:
    """Functional form of :class:`Wasserstein1Loss`."""
    return Wasserstein1Loss(
        positive=positive, c=c, dt=dt, reduction=reduction
    )(syn, obs)


__all__ = ["Wasserstein1Loss", "w1_loss"]
