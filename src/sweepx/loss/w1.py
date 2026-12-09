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

Signed traces without normalisation (``positive="mainini"``).  Engquist &
Yang (2019, section 4.1) extend the dual form to signed :math:`f, g` by

.. math::

    W_1(f, g) = W_1(f^+ + g^-,\\ f^- + g^+)
    \\quad\\text{(eqs. 16-20)},

with :math:`f^\\pm = \\max(\\pm f, 0)`.  The two arguments have equal mass
when :math:`\\int f = \\int g`, and since their difference is
:math:`f - g`, the 1-D closed form gives

.. math::

    W_1(f^+ + g^-,\\ f^- + g^+) = \\int_0^T \\Bigl|\\int_0^t
        \\bigl(f(s) - g(s)\\bigr)\\,\\mathrm ds\\Bigr|\\,\\mathrm dt ,

evaluated with :math:`\\Delta t` times the cumulative sum for the inner
integral and the trapezoidal sum for the outer one.  The value is in
amplitude times squared time units; nothing is normalised.  When
:math:`\\int f \\ne \\int g` the distance of eq. 20 is not defined; the
formula is still evaluated and then charges the excess mass as if it were
moved to the end of the trace.  Engquist & Yang (2019) note that the
transport of eq. 20 may map :math:`f^+` to :math:`f^-` within one trace
(their Figure 2).

``positive="softplus"`` encodes each trace as
:math:`\\log(1 + e^{\\beta d})/|\\beta|` (Qiu 2021, eq. 43) before the
division by its sum.

Equation numbers of Métivier et al. (2016) follow the submitted preprint
(``submitted to Geophys. J. Int.``); those of Yang et al. (2018), Engquist &
Yang (2019) and Qiu (2021) follow the arXiv versions (arXiv:1612.05075,
arXiv:1810.08686, arXiv:2009.04138).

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
* Engquist, B. & Yang, Y. (2019). *Seismic inversion and the data
  normalization for optimal transport.*  **Methods Appl. Anal.** 26 (2),
  133-148.  doi:10.4310/MAA.2019.v26.n2.a3
* Qiu, L. (2021). *Analysis of seismic inversion with optimal
  transportation and softplus encoding.*  **Inverse Problems** 37 (9),
  095004.  doi:10.1088/1361-6420/ac1511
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
    positive : {"linear", "square", "abs", "exp", "softplus", "mainini"}
        Positive transform applied to each trace before normalisation.
        ``"linear"`` with the normalisation is Yang et al. (2018), eq. 27.
        ``"mainini"`` is the unnormalised signed form of Engquist & Yang
        (2019), eqs. 16-20 (see the module docstring).
    c : float, optional
        Constant of the ``"linear"`` transform.  ``None`` takes the largest
        absolute amplitude of the synthetic and observed live traces of the
        call, plus ``1e-6``; this value stays in the autograd graph.
    dt : float
        Sampling interval; the result is in time units.
    reduction, mask
        See :class:`BaseFWILoss`.  The mask is applied as a mute; traces that
        are masked everywhere are skipped.
    beta : float, optional
        Parameter of the ``"softplus"`` encoding (Qiu 2021, eq. 43), in
        inverse data units; non-zero, default 1.  Only for
        ``positive="softplus"``.
    """

    def __init__(
        self,
        positive: str = "linear",
        c: "float | None" = None,
        dt: float = 1.0,
        reduction: str = "mean",
        mask: "torch.Tensor | None" = None,
        beta: "float | None" = None,
    ) -> None:
        super().__init__(reduction=reduction, mask=mask)
        if positive not in ("square", "abs", "linear", "exp", "softplus", "mainini"):
            raise ValueError(f"unknown positive='{positive}'")
        if dt <= 0:
            raise ValueError(f"dt must be > 0, got {dt}")
        if beta is not None and positive != "softplus":
            raise ValueError("beta is only used with positive='softplus'")
        if beta is not None and beta == 0:
            raise ValueError("beta must be non-zero")
        self.positive = positive
        self.c = float(c) if c is not None else None
        self.dt = float(dt)
        self.beta = float(beta) if beta is not None else None

    def forward(self, syn: torch.Tensor, obs: torch.Tensor) -> torch.Tensor:
        s, o, _index, _ntr = self._live_traces(syn, obs)
        if s.shape[0] == 0:
            return self._reduce_traces(s.sum(dim=-1), _index, _ntr)

        if self.positive == "mainini":
            # Engquist & Yang 2019, eqs. 16-20: W1(f+ + g-, f- + g+), whose
            # arguments differ by f - g; inner integral dt * cumsum.
            R = self.dt * torch.cumsum(s - o, dim=-1)
            diff = R.abs()
        else:
            c_param = self.c
            if self.positive == "linear" and c_param is None:
                # Kept in the graph: the constant depends on the synthetic.
                c_param = torch.max(s.abs().max(), o.abs().max()) + 1e-6
            beta = 1.0 if self.beta is None else self.beta
            # Yang et al. 2018, eq. 27 when positive="linear": (d + c) / <d + c>.
            fs = positive_transform(s, method=self.positive, c=c_param, beta=beta)
            fo = positive_transform(o, method=self.positive, c=c_param, beta=beta)
            ps = normalize_density(fs, dim=-1)
            po = normalize_density(fo, dim=-1)

            Fs = torch.cumsum(ps, dim=-1)
            Fo = torch.cumsum(po, dim=-1)
            diff = (Fs - Fo).abs()
        # 1-D closed form W1 = int |F - G| dt (trapezoidal sum).  This is not
        # the bounded dual problem of Métivier et al. 2016, eq. 13.
        per_trace = self.dt * (diff.sum(dim=-1) - 0.5 * (diff[..., 0] + diff[..., -1]))

        return self._reduce_traces(per_trace, _index, _ntr)


def w1_loss(
    syn: torch.Tensor,
    obs: torch.Tensor,
    positive: str = "linear",
    c: "float | None" = None,
    dt: float = 1.0,
    reduction: str = "mean",
    beta: "float | None" = None,
) -> torch.Tensor:
    """Functional form of :class:`Wasserstein1Loss`."""
    return Wasserstein1Loss(
        positive=positive, c=c, dt=dt, reduction=reduction, beta=beta
    )(syn, obs)


__all__ = ["Wasserstein1Loss", "w1_loss"]
