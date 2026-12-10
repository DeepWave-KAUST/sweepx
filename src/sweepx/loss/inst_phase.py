"""Instantaneous-phase misfit of Bozdağ, Trampert & Tromp (2011) and an
envelope + phase combination.

For a real trace :math:`d(t)` with analytic signal
:math:`a(t) = d(t) + i\\,\\mathcal H[d](t) = E(t)\\,e^{i\\phi(t)}`
(Bozdağ et al. 2011, eq. 17), the instantaneous phase and the envelope are

.. math::

    \\phi(t) = \\arctan\\frac{\\Im a(t)}{\\Re a(t)} \\quad\\text{(eq. 18)},
    \\qquad
    E(t) = \\sqrt{\\Re a(t)^2 + \\Im a(t)^2} \\quad\\text{(eq. 19)}.

:class:`InstantaneousPhaseLoss` evaluates the squared instantaneous-phase
misfit

.. math::

    \\chi = \\tfrac12 \\sum_r \\int_0^T
        \\bigl[\\phi_r^{\\mathrm{obs}}(t) - \\phi_r(t, m)\\bigr]^2 \\,\\mathrm dt
    \\qquad\\text{(Bozdağ et al. 2011, eq. 20)},

with the phase difference taken between :math:`\\pm\\pi`
(Bozdağ et al. 2011, Section 4.2):
:math:`\\Delta\\phi = \\operatorname{atan2}(\\sin(\\phi_s - \\phi_o),
\\cos(\\phi_s - \\phi_o))`.

:class:`EnvelopePhaseLoss` evaluates

.. math::

    J = (1 - \\alpha)\\,J_E + \\alpha\\,J_\\phi ,

where :math:`J_E` is one of the envelope misfits of
:class:`sweepx.loss.EnvelopeLoss` (Wu et al. 2014, eq. 6 with envelope
power 1, its L1 form, or Bozdağ et al. 2011, eq. 28) and :math:`J_\\phi` is
eq. 20 with an optional envelope weight.  This weighted sum is not taken from
a paper.

Differences from the paper
--------------------------
*InstantaneousPhaseLoss*

* The integral is a plain sum over samples without :math:`\\mathrm dt`; the
  default ``reduction="mean"`` divides by the number of samples.
* The phase difference is wrapped to :math:`(-\\pi, \\pi]` and is not
  unwrapped.  It is discontinuous where :math:`\\Delta\\phi = \\pm\\pi`.
* ``water_level`` (default ``1e-3``) plays the role of the window
  :math:`w_r` that Bozdağ et al. introduce in the adjoint source (eqs. 26-27)
  and set to zero where the signal vanishes.  Here the window acts on the
  misfit itself: :math:`\\Delta\\phi` is set to zero at samples where the
  envelope of the synthetic or of the observed trace is not above
  ``water_level`` times the peak envelope of the observed trace.  These
  samples still count in the mean.  The paper gives no threshold.
  ``water_level=0`` keeps every sample.
* ``envelope_weight=True`` multiplies :math:`\\Delta\\phi` by
  :math:`E_o(t)/\\max_t E_o`, with
  :math:`E_o = \\sqrt{|a_o|^2 + \\epsilon}` and an absolute ``eps`` (default
  ``1e-6``).  This weight is not part of eq. 20.  The default is no weight.
* The phase of a sample whose analytic signal is exactly zero is set to zero
  with zero gradient.
* The Hilbert transform is an FFT over the whole trace and is periodic in
  time.  The traces are not windowed or filtered here; Bozdağ et al. do so
  before the measurement (text after eq. 20).
* ``mask`` removes samples from the reduction; the phase is computed from the
  unmasked traces.

*EnvelopePhaseLoss*

* The combination with ``alpha`` has no counterpart in Bozdağ et al. (2011)
  or Wu et al. (2014).  The envelope term scales with the squared data
  amplitude (except for ``envelope_log=True``) and the phase term does not
  depend on amplitude, so the balance set by ``alpha`` depends on the scaling
  of the data.
* The phase term has no ``water_level`` window and uses the envelope weight
  :math:`E_o/\\max_t E_o` by default (``envelope_weight_phase=True``).
* ``eps`` (default ``1e-12``) is added under the square root of both
  envelopes and is absolute.
* Sums without :math:`\\mathrm dt`, ``reduction="mean"``, wrapped phase,
  whole-trace FFT Hilbert transform and ``mask`` as above.

References
----------
* Bozdağ, E., Trampert, J. & Tromp, J. (2011). *Misfit functions for full
  waveform inversion based on instantaneous phase and envelope
  measurements.* **Geophys. J. Int.** 185 (2), 845-870.
  doi:10.1111/j.1365-246X.2011.04970.x
* Wu, R.-S., Luo, J. & Wu, B. (2014). *Seismic envelope inversion and
  modulation signal model.* **Geophysics** 79 (3), WA13-WA24.
  doi:10.1190/geo2013-0294.1
"""

from __future__ import annotations

import torch

from ._utils import hilbert, safe_angle
from .base import BaseFWILoss


def _wrap_phase_diff(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Wrapped phase difference d phi = arctan2(sin(a-b), cos(a-b)).

    a, b can be the instantaneous phases of two signals.  The result lies in
    (-pi, pi] (Bozdağ et al. 2011, Section 4.2: the phase difference is
    measured between +-pi).
    """
    s = torch.sin(a - b)
    c = torch.cos(a - b)
    return torch.atan2(s, c)


class InstantaneousPhaseLoss(BaseFWILoss):
    """Instantaneous-phase misfit (Bozdağ et al. 2011, eq. 20).

    The value per sample is :math:`\\tfrac12 (w\\,\\Delta\\phi)^2` with the
    phase difference wrapped to :math:`(-\\pi, \\pi]`.

    Parameters
    ----------
    envelope_weight : bool
        ``False`` (default) uses :math:`w = 1`, which is eq. 20.  ``True``
        uses :math:`w = E_o(t)/\\max_t E_o`, which is not in the paper.
    water_level : float
        Window :math:`w_r` of the paper (eqs. 26-27 and the text after
        them: "care has to be taken to put :math:`w_r` to zero for those
        parts of the signal").  Samples where the envelope of either trace
        is not above ``water_level`` times the peak envelope of the observed
        trace get :math:`\\Delta\\phi = 0`.  ``0`` keeps every sample.
    eps : float
        Absolute term added under the square root of the envelope used in
        the weight.  Only used with ``envelope_weight=True``.
    reduction, mask
        See :class:`BaseFWILoss`.  The mask removes samples from the
        reduction; the phase is computed from the unmasked traces.
    """

    def __init__(
        self,
        envelope_weight: bool = False,
        water_level: float = 1e-3,
        eps: float = 1e-6,
        reduction: str = "mean",
        mask: "torch.Tensor | None" = None,
    ) -> None:
        super().__init__(reduction=reduction, mask=mask)
        if water_level < 0:
            raise ValueError(f"water_level must be >= 0, got {water_level}")
        self.envelope_weight = bool(envelope_weight)
        self.water_level = float(water_level)
        self.eps = float(eps)

    def _pointwise(self, syn: torch.Tensor, obs: torch.Tensor) -> torch.Tensor:
        as_ = hilbert(syn, dim=-3)
        ao_ = hilbert(obs, dim=-3)
        # Bozdağ 2011, eq. 18 (eq. 22 for the synthetic trace)
        phi_s = safe_angle(as_.imag, as_.real)
        phi_o = safe_angle(ao_.imag, ao_.real)
        # Phase difference between +-pi (Bozdağ 2011, Section 4.2)
        dphi = _wrap_phase_diff(phi_s, phi_o)
        if self.water_level > 0:
            # Window w_r of Bozdağ 2011, eqs. 26-27: no phase where there is no
            # signal.  The phase of a sample whose envelope is round-off is
            # arbitrary and would otherwise enter the misfit at full weight.
            Es2 = as_.real * as_.real + as_.imag * as_.imag
            Eo2 = ao_.real * ao_.real + ao_.imag * ao_.imag
            floor = self.water_level ** 2 * Eo2.amax(dim=-3, keepdim=True)
            dphi = torch.where(
                (Es2 > floor) & (Eo2 > floor), dphi, torch.zeros_like(dphi)
            )
        if self.envelope_weight:
            # Weight E_o / max E_o; not part of Bozdağ 2011, eq. 20.
            Eo = torch.sqrt(ao_.real * ao_.real + ao_.imag * ao_.imag + self.eps)
            # Normalise by max along time so the weight is in [0, 1].
            wmax = Eo.amax(dim=-3, keepdim=True).clamp_min(self.eps)
            w = Eo / wmax
            dphi = w * dphi
        # Bozdağ 2011, eq. 20 (integrand)
        return 0.5 * dphi * dphi


class EnvelopePhaseLoss(BaseFWILoss):
    """Weighted sum of an envelope misfit and the instantaneous-phase misfit.

    :math:`J = (1-\\alpha) J_E + \\alpha J_\\phi`.  The two terms follow
    Wu et al. (2014), eq. 6 or Bozdağ et al. (2011), eq. 28 (envelope) and
    Bozdağ et al. (2011), eq. 20 (phase).  The weighted sum itself is not
    taken from a paper.

    Parameters
    ----------
    alpha : float
        Weight of the phase term, in ``[0, 1]``.  ``0`` is the envelope
        misfit alone and ``1`` the phase misfit alone.  The envelope term
        scales with the data amplitude and the phase term does not, so the
        balance for a given ``alpha`` depends on the scaling of the data.
    envelope_p : {2, 1}
        ``2``: :math:`\\tfrac12 (E_s - E_o)^2` (Wu et al. 2014, eq. 6 with
        envelope power 1).  ``1``: :math:`|E_s - E_o|` (not from the cited
        papers).
    envelope_log : bool
        Use :math:`\\tfrac12 (\\ln E_s - \\ln E_o)^2` (Bozdağ et al. 2011,
        eq. 28) as the envelope term.
    envelope_weight_phase : bool
        Multiply the wrapped phase difference by :math:`E_o(t)/\\max_t E_o`
        (default ``True``; not part of eq. 20).  There is no ``water_level``
        window in this class.
    eps : float
        Absolute term added under the square root of both envelopes.
    reduction, mask
        See :class:`BaseFWILoss`.  The mask removes samples from the
        reduction.
    """

    def __init__(
        self,
        alpha: float = 0.5,
        envelope_p: int = 2,
        envelope_log: bool = False,
        envelope_weight_phase: bool = True,
        eps: float = 1e-12,
        reduction: str = "mean",
        mask: "torch.Tensor | None" = None,
    ) -> None:
        super().__init__(reduction=reduction, mask=mask)
        if not 0.0 <= alpha <= 1.0:
            raise ValueError(f"alpha must be in [0, 1], got {alpha}")
        if envelope_p not in (1, 2):
            raise ValueError(f"envelope_p must be 1 or 2, got {envelope_p}")
        self.alpha = float(alpha)
        self.envelope_p = int(envelope_p)
        self.envelope_log = bool(envelope_log)
        self.envelope_weight_phase = bool(envelope_weight_phase)
        self.eps = float(eps)

    def _pointwise(self, syn: torch.Tensor, obs: torch.Tensor) -> torch.Tensor:
        as_ = hilbert(syn, dim=-3)
        ao_ = hilbert(obs, dim=-3)
        Es = torch.sqrt(as_.real * as_.real + as_.imag * as_.imag + self.eps)
        Eo = torch.sqrt(ao_.real * ao_.real + ao_.imag * ao_.imag + self.eps)

        # Envelope term
        if self.envelope_log:
            # Bozdağ 2011, eq. 28
            re = torch.log(Es.clamp_min(self.eps)) - torch.log(Eo.clamp_min(self.eps))
            env_pw = 0.5 * re * re
        elif self.envelope_p == 2:
            # Wu 2014, eq. 6 with envelope power 1
            re = Es - Eo
            env_pw = 0.5 * re * re
        else:
            # L1 envelope difference; not from the cited papers
            env_pw = (Es - Eo).abs()

        # Phase term: Bozdağ 2011, eq. 20 with the wrapped difference and an
        # optional weight E_o / max E_o that is not in the paper.
        phi_s = safe_angle(as_.imag, as_.real)
        phi_o = safe_angle(ao_.imag, ao_.real)
        dphi = _wrap_phase_diff(phi_s, phi_o)
        if self.envelope_weight_phase:
            wmax = Eo.amax(dim=-3, keepdim=True).clamp_min(self.eps)
            w = Eo / wmax
            dphi = w * dphi
        phi_pw = 0.5 * dphi * dphi

        # Weighted sum; not from a paper.
        return (1.0 - self.alpha) * env_pw + self.alpha * phi_pw


def instantaneous_phase_loss(
    syn: torch.Tensor,
    obs: torch.Tensor,
    envelope_weight: bool = False,
    water_level: float = 1e-3,
    eps: float = 1e-6,
    reduction: str = "mean",
) -> torch.Tensor:
    return InstantaneousPhaseLoss(
        envelope_weight=envelope_weight, water_level=water_level, eps=eps,
        reduction=reduction
    )(syn, obs)


def envelope_phase_loss(
    syn: torch.Tensor,
    obs: torch.Tensor,
    alpha: float = 0.5,
    envelope_p: int = 2,
    envelope_log: bool = False,
    envelope_weight_phase: bool = True,
    eps: float = 1e-12,
    reduction: str = "mean",
) -> torch.Tensor:
    return EnvelopePhaseLoss(
        alpha=alpha,
        envelope_p=envelope_p,
        envelope_log=envelope_log,
        envelope_weight_phase=envelope_weight_phase,
        eps=eps,
        reduction=reduction,
    )(syn, obs)


__all__ = [
    "EnvelopePhaseLoss",
    "InstantaneousPhaseLoss",
    "envelope_phase_loss",
    "instantaneous_phase_loss",
]
