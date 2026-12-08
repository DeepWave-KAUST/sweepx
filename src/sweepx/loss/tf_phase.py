"""Time-frequency envelope and phase misfit of Fichtner et al. (2008).

Each trace is mapped to the time-frequency plane with a Gaussian-windowed
Fourier transform (Gabor transform),

.. math::

    \\tilde u(t, \\omega) = \\frac{1}{\\sqrt{2\\pi}} \\int u(\\tau)\\,
        h^*(\\tau - t)\\, e^{-i\\omega\\tau}\\,\\mathrm d\\tau ,
    \\qquad h(t) = (\\pi\\sigma^2)^{-1/4} e^{-t^2/2\\sigma^2}
    \\qquad\\text{(Fichtner et al. 2008, eq. 1 and Section 2.2.3)},

and written as :math:`\\tilde u = |\\tilde u|\\,e^{i\\phi}` (eq. 2).  The
envelope and phase misfits are

.. math::

    E_e^n = \\iint W_e^n(t,\\omega)\\,
        \\bigl[\\,|\\tilde u| - |\\tilde u^0|\\,\\bigr]^n \\mathrm dt\\,\\mathrm d\\omega
        \\quad\\text{(eq. 3a)}, \\qquad
    E_p^n = \\iint W_p^n(t,\\omega)\\,
        \\bigl[\\phi - \\phi^0\\bigr]^n \\mathrm dt\\,\\mathrm d\\omega
        \\quad\\text{(eq. 3b)},

where the superscript 0 marks the observed data.  The phase difference is
measured as the phase of :math:`\\tilde u\\,\\tilde u^{0*}`,

.. math::

    \\Delta\\phi = \\phi - \\phi^0
        = -i\\,\\mathrm{Ln}\\frac{\\tilde u\\,\\tilde u^{0*}}
                                 {|\\tilde u\\,\\tilde u^{0*}|}
        \\in (-\\pi, \\pi] \\qquad\\text{(eqs. 5-6)},

and the phase weight used in the examples of the paper is

.. math::

    W_p = \\frac{\\log(1 + |\\tilde u^0|)}
               {\\max_{\\omega,t}\\log(1 + |\\tilde u^0|)}
        \\qquad\\text{(eq. 12; used in Section 2.2.4)}.

With :math:`G_s, G_o` the discrete transforms of the synthetic and observed
traces, :class:`TimeFrequencyPhaseLoss` computes by default

.. math::

    J_{\\mathrm{env}} = \\tfrac12 \\sum_{t,\\omega} \\bigl(|G_s| - |G_o|\\bigr)^2
        \\quad\\text{(eq. 3a, } n = 2,\\ W_e = 1\\text{)}, \\qquad
    J_{\\mathrm{phase}} = \\tfrac12 \\sum_{t,\\omega}
        \\bigl(W_p\\,\\Delta\\phi\\bigr)^2
        \\quad\\text{(eq. 3b, } n = 2\\text{)},

.. math::

    J = (1-\\alpha)\\,J_{\\mathrm{env}} + \\alpha\\,J_{\\mathrm{phase}} .

Options
-------
* ``phase_measure="cosine"`` replaces :math:`\\Delta\\phi^2` by
  :math:`|e^{i\\phi_s} - e^{i\\phi_o}|^2 = 2(1-\\cos\\Delta\\phi)`, the
  exponentiated-phase form of Yuan et al. (2020), eq. 14, applied in the
  time-frequency plane.  The two agree to second order in
  :math:`\\Delta\\phi`; the cosine form is continuous at
  :math:`\\Delta\\phi = \\pm\\pi`, where it equals 4 instead of
  :math:`\\pi^2` and has zero derivative.
* ``weight="amplitude"`` uses :math:`W_p = |G_o| / \\max_{\\omega,t}|G_o|`,
  the "most straightforward choice" :math:`W_p = |\\tilde u|` of Fichtner et
  al. (2008), Section 2.2.2, divided by its maximum; it is the amplitude
  factor :math:`A_r/\\max A_r` of the globally normalised phase misfit of
  Kristeková et al. (2009), eq. 14.
* ``transform_scale="none"`` leaves out the constants of eq. 1.

With ``phase_measure="cosine"``, ``weight="amplitude"`` and
``transform_scale="none"``, the phase term is
:math:`J_{\\mathrm{phase}} = \\sum w^2 (1-\\cos\\Delta\\phi)` on the
transform without constants; the loss equals this sum with ``alpha=1.0`` and
``reduction="sum"``.

Differences from the paper
--------------------------
* The value is :math:`\\tfrac12\\sum(\\cdot)^2` over frames and frequencies,
  without :math:`\\mathrm dt\\,\\mathrm d\\omega` and without the square
  root that turns eqs. 3a-3b into norms.  The default ``reduction="mean"``
  divides by the number of time-frequency points.
* The transform is discrete: :func:`torch.stft` with a Gaussian window cut to
  ``n_fft`` samples, a frame every ``hop_length`` samples (the paper
  integrates over all :math:`t`), reflect padding at both trace ends, and the
  ``n_fft // 2 + 1`` non-negative frequencies up to Nyquist (the paper
  integrates over all :math:`\\omega`).  The phase reference of each frame is
  the frame start instead of :math:`\\tau = 0`; this changes
  :math:`\\phi` and :math:`\\phi^0` by the same amount and leaves
  :math:`\\Delta\\phi` and the moduli unchanged.
* ``transform_scale="eq1"`` (default) multiplies the discrete sum by
  :math:`\\Delta t\\,(\\pi\\sigma^2)^{-1/4}/\\sqrt{2\\pi}`, the constants of
  eq. 1.  Without ``dt`` the time unit is one sample.  The weight of eq. 12
  depends on the absolute size of :math:`|\\tilde u^0|`, hence on the units
  of the data and of time: for :math:`|\\tilde u^0| \\ll 1` it tends to
  :math:`|\\tilde u^0|/\\max|\\tilde u^0|` and for
  :math:`|\\tilde u^0| \\gg 1` it flattens.  The paper does not say how the
  data are scaled before eq. 12 is applied.
* :math:`\\sigma`: Fichtner et al. (2008, Section 2.2.3) recommend the
  dominant period of the data.  The dominant period is a property of the
  data and is not estimated here; pass ``sigma`` (seconds) together with
  ``dt``.  Without it the window has ``sigma_samples = n_fft / 6`` samples.
* :math:`W_p` is computed from the observed data, per trace, as in the
  examples of the paper (eq. 12 is written there for a generic
  :math:`\\tilde u`).
  The derivative of :math:`\\Delta\\phi` with respect to the
  synthetic grows as :math:`1/|G_s|`, and a weight built from the observed
  data does not bound it where the synthetic is much weaker than the
  observed data (the stability condition of Section 2.2.2 asks for bounded
  :math:`\\|W_p/\\tilde u\\|`).  No floor is applied.
* The wrapped phase difference is discontinuous at
  :math:`\\Delta\\phi = \\pm\\pi` (Fichtner et al. 2008, Sections 2.2.1 and
  2.2.4: a cycle skip).  :math:`(W_p\\Delta\\phi)^2` is continuous there
  and has a kink: its derivative with respect to :math:`\\Delta\\phi`
  changes sign, from :math:`+2\\pi W_p^2` to :math:`-2\\pi W_p^2`.  Nothing
  is done about it; the gradient is that of the branch the point lies on.
* A time-frequency point where :math:`G_s` or :math:`G_o` is zero or below
  the smallest normal floating-point number (dead or muted trace) gets
  :math:`\\Delta\\phi = 0` and zero gradient.
* The envelope term has no weight and no normalisation.  It scales with the
  squared data amplitude while the phase term with ``weight="amplitude"``
  does not depend on amplitude, so the balance set by ``alpha`` depends on
  the scaling of the data.  The weighted sum with ``alpha`` is not taken
  from the cited papers.
* ``eps`` (absolute, default ``1e-12``) enters the envelope term, whose
  amplitudes are :math:`\\sqrt{|G|^2 + \\epsilon}`, and, with
  ``phase_measure="cosine"``, the unit phasors and the weight, which use the
  same amplitudes.  It does not enter the phase term with
  ``phase_measure="difference"``.  In the cosine form, transform amplitudes
  below :math:`\\sqrt\\epsilon` shrink the phasors and flatten the weight.
* Kristeková et al. (2006, 2009) define the same phase difference on a
  continuous wavelet transform with a Morlet wavelet (Kristeková et al.
  2009, eqs. 4-6, 10) and normalise the single-valued misfits by the energy
  of the reference transform.  Neither is implemented.
* ``mask`` is applied as a mute to both traces before the transform, and
  traces that are masked everywhere are left out of the reduction.
  ``reduction="none"`` returns ``(n_traces, n_fft // 2 + 1, n_frames)``.

References
----------
* Fichtner, A., Kennett, B. L. N., Igel, H. & Bunge, H.-P. (2008).
  *Theoretical background for continental- and global-scale full-waveform
  inversion in the time-frequency domain.* **Geophys. J. Int.** 175 (2),
  665-685. doi:10.1111/j.1365-246X.2008.03923.x
* Kristeková, M., Kristek, J. & Moczo, P. (2009). *Time-frequency misfit
  and goodness-of-fit criteria for quantitative comparison of time
  signals.* **Geophys. J. Int.** 178 (2), 813-825.
  doi:10.1111/j.1365-246X.2009.04177.x
* Kristeková, M., Kristek, J., Moczo, P. & Day, S. M. (2006). *Misfit
  criteria for quantitative comparison of seismograms.* **Bull. Seismol.
  Soc. Am.** 96 (5), 1836-1850. doi:10.1785/0120060012
* Yuan, Y. O., Bozdağ, E., Ciardelli, C., Gao, F. & Simons, F. J. (2020).
  *The exponentiated phase measurement, and objective-function
  hybridization for adjoint waveform tomography.* **Geophys. J. Int.**
  221 (2), 1145-1164. doi:10.1093/gji/ggaa063
"""

from __future__ import annotations

import math

import torch

from ._utils import safe_angle
from .base import BaseFWILoss

_PHASE_MEASURES = ("difference", "cosine")
_WEIGHTS = ("log", "amplitude")
_SCALES = ("eq1", "none")


def _gabor_stft(
    x: torch.Tensor,
    n_fft: int,
    hop_length: int,
    sigma_samples: float,
    scale: float = 1.0,
) -> torch.Tensor:
    """Short-time Fourier transform with a Gaussian (Gabor) window.

    Discrete form of Fichtner et al. (2008), eq. 1, with the window cut to
    ``n_fft`` samples.

    Parameters
    ----------
    x
        ``(N, nt)`` real input.
    n_fft
        FFT length per window.
    hop_length
        Window step in samples.
    sigma_samples
        Standard deviation of the Gaussian window in samples.
    scale
        Constant that multiplies the discrete sum.

    Returns
    -------
    ``(N, n_fft//2 + 1, n_frames)`` complex STFT.
    """
    # Gaussian window of Fichtner 2008, Section 2.2.3 (the text after eq. 1
    # prints (pi sigma)^(-1/4))
    win = scale * torch.exp(
        -0.5
        * (torch.arange(n_fft, device=x.device, dtype=x.dtype) - n_fft // 2) ** 2
        / sigma_samples ** 2
    )
    return torch.stft(
        x,
        n_fft=n_fft,
        hop_length=hop_length,
        win_length=n_fft,
        window=win,
        center=True,
        return_complex=True,
        normalized=False,
        pad_mode="reflect",
    )


def _unit_scale(G: torch.Tensor, tiny: float):
    """Real and imaginary parts of ``G`` divided by ``max(|Re G|, |Im G|)``.

    The divisor is treated as a constant, which leaves the phase of ``G`` and
    its derivative unchanged.  Coefficients below the smallest normal number
    are returned as exact zeros.
    """
    c = torch.maximum(G.real.abs(), G.imag.abs()).detach()
    dead = c < tiny
    c = torch.where(dead, torch.ones_like(c), c)
    zero = torch.zeros_like(c)
    return torch.where(dead, zero, G.real / c), torch.where(dead, zero, G.imag / c)


class TimeFrequencyPhaseLoss(BaseFWILoss):
    r"""Time-frequency envelope and phase misfit (Fichtner et al. 2008, eqs. 3a-3b).

    The envelope term is eq. 3a with :math:`n = 2` and unit weight.  The
    phase term is eq. 3b with :math:`n = 2`,
    :math:`\tfrac12\sum (W_p\,\Delta\phi)^2`, with the wrapped phase
    difference of eqs. 5-6 and the weight of eq. 12.  See the module
    docstring for the options and the full list of differences.

    Parameters
    ----------
    alpha : float
        Weight of the phase term, in ``[0, 1]``.  ``0`` is the envelope term
        alone and ``1`` the phase term alone.  Default ``0.5``.
    n_fft : int
        FFT length and window length in samples.  Default ``128``.  Must be
        at least ``4 * sigma`` in samples (window cut at two standard
        deviations or further out).
    hop_length : int or None
        Step between frames in samples.  ``None`` (default) uses
        ``n_fft // 4``.
    sigma_samples : float or None
        Standard deviation of the Gaussian window in samples.  ``None``
        (default) uses ``n_fft / 6`` unless ``sigma`` is given.
    eps : float
        Absolute term added under the square root of the amplitudes.
    phase_measure : {"difference", "cosine"}
        ``"difference"`` (default): :math:`\Delta\phi^2`, eq. 3b.
        ``"cosine"``: :math:`2(1-\cos\Delta\phi)`.
    weight : {"log", "amplitude"}
        ``"log"`` (default): eq. 12.  ``"amplitude"``:
        :math:`|G_o|/\max|G_o|`.
    sigma : float or None
        Standard deviation of the Gaussian window in seconds; needs ``dt``.
        Fichtner et al. (2008, Section 2.2.3) recommend the dominant period
        of the data.  Cannot be combined with ``sigma_samples``.
    dt : float or None
        Sampling interval in seconds.  Used to convert ``sigma`` and in the
        constants of eq. 1.  ``None`` (default): the time unit is one sample.
    transform_scale : {"eq1", "none"}
        ``"eq1"`` (default): the transform carries the constants of eq. 1.
        ``"none"``: plain windowed sum; ``dt`` is then accepted only together
        with ``sigma``.
    reduction, mask
        See :class:`BaseFWILoss`.  The mask is applied as a mute to both
        data sets; traces that are masked everywhere are left out of the
        reduction.
    """

    def __init__(
        self,
        alpha: float = 0.5,
        n_fft: int = 128,
        hop_length: "int | None" = None,
        sigma_samples: "float | None" = None,
        eps: float = 1e-12,
        reduction: str = "mean",
        mask: "torch.Tensor | None" = None,
        phase_measure: str = "difference",
        weight: str = "log",
        sigma: "float | None" = None,
        dt: "float | None" = None,
        transform_scale: str = "eq1",
    ) -> None:
        super().__init__(reduction=reduction, mask=mask)
        if not 0.0 <= alpha <= 1.0:
            raise ValueError(f"alpha must be in [0, 1], got {alpha}")
        if n_fft < 8:
            raise ValueError(f"n_fft must be >= 8, got {n_fft}")
        if phase_measure not in _PHASE_MEASURES:
            raise ValueError(
                f"phase_measure must be one of {_PHASE_MEASURES}, got {phase_measure!r}"
            )
        if weight not in _WEIGHTS:
            raise ValueError(f"weight must be one of {_WEIGHTS}, got {weight!r}")
        if transform_scale not in _SCALES:
            raise ValueError(
                f"transform_scale must be one of {_SCALES}, got {transform_scale!r}"
            )
        if dt is not None and not dt > 0:
            raise ValueError(f"dt must be positive, got {dt}")
        if sigma is not None:
            if sigma_samples is not None:
                raise ValueError("give sigma (seconds) or sigma_samples, not both")
            if dt is None:
                raise ValueError("sigma is in seconds and needs dt")
            sigma_samples = float(sigma) / float(dt)
        elif dt is not None and transform_scale == "none":
            raise ValueError(
                "dt has no effect with transform_scale='none' and no sigma"
            )
        if sigma_samples is None:
            sigma_samples = n_fft / 6.0
        if not sigma_samples > 0:
            raise ValueError(f"the window width must be positive, got {sigma_samples}")
        if n_fft < 4.0 * sigma_samples:
            raise ValueError(
                f"n_fft={n_fft} cuts the Gaussian window (sigma = "
                f"{sigma_samples:g} samples) inside two standard deviations; "
                f"use n_fft >= {math.ceil(4.0 * sigma_samples)}"
            )
        self.alpha = float(alpha)
        self.n_fft = int(n_fft)
        self.hop_length = int(hop_length) if hop_length is not None else n_fft // 4
        self.sigma_samples = float(sigma_samples)
        self.eps = float(eps)
        self.phase_measure = phase_measure
        self.weight = weight
        self.sigma = None if sigma is None else float(sigma)
        self.dt = None if dt is None else float(dt)
        self.transform_scale = transform_scale
        if transform_scale == "eq1":
            # constants of eq. 1: dt / sqrt(2 pi) * (pi sigma^2)^(-1/4)
            step = 1.0 if dt is None else float(dt)
            self._scale = (
                step
                / math.sqrt(2.0 * math.pi)
                * (math.pi * (self.sigma_samples * step) ** 2) ** -0.25
            )
        else:
            self._scale = 1.0

    def forward(self, syn: torch.Tensor, obs: torch.Tensor) -> torch.Tensor:
        s, o, _index, _ntr = self._live_traces(syn, obs)
        if s.shape[0] == 0:
            return self._reduce_traces(s.sum(dim=-1), _index, _ntr)
        nt = s.shape[-1]
        if nt < self.n_fft:
            raise ValueError(
                f"trace length {nt} < n_fft {self.n_fft}; reduce n_fft or "
                f"resample input"
            )

        # eq. 1
        Gs = _gabor_stft(s, self.n_fft, self.hop_length, self.sigma_samples, self._scale)
        Go = _gabor_stft(o, self.n_fft, self.hop_length, self.sigma_samples, self._scale)

        As = torch.sqrt(Gs.real ** 2 + Gs.imag ** 2 + self.eps)
        Ao = torch.sqrt(Go.real ** 2 + Go.imag ** 2 + self.eps)
        tiny = torch.finfo(As.dtype).tiny

        # Envelope term: eq. 3a with n = 2 and W_e = 1
        d_env = As - Ao
        env = 0.5 * d_env * d_env

        # Phase weight, per trace, from the observed data.  The modulus is
        # |G_o| itself for the phase difference and sqrt(|G_o|^2 + eps), the
        # denominator of the unit phasors, for the cosine form.
        if self.phase_measure == "difference":
            Aw = torch.abs(Go)
            floor = tiny
        else:
            Aw = Ao
            floor = max(self.eps, tiny)
        if self.weight == "log":
            # eq. 12
            lw = torch.log1p(Aw)
            w = lw / lw.amax(dim=(-2, -1), keepdim=True).clamp_min(tiny)
        else:
            # |G_o| / max |G_o|: W_p = |u~| of Section 2.2.2 over its maximum
            # (amplitude factor of Kristekova 2009, eq. 14)
            w = Aw / Aw.amax(dim=(-2, -1), keepdim=True).clamp_min(floor)

        if self.phase_measure == "difference":
            # eqs. 5-6: dphi is the phase of G_s G_o^*, in (-pi, pi].  The
            # phase does not depend on the moduli, so each factor is first
            # divided by a constant of its own size; the product and the
            # derivative of atan2 then stay inside the floating-point range
            # for coefficients of any size.  Points where a factor is zero
            # or subnormal get dphi = 0 and no gradient.
            sr, si = _unit_scale(Gs, tiny)
            or_, oi = _unit_scale(Go, tiny)
            cross_re = sr * or_ + si * oi
            cross_im = si * or_ - sr * oi
            dphi = safe_angle(cross_im, cross_re)
            wd = w * dphi
            phi = 0.5 * wd * wd  # eq. 3b, n = 2
        else:
            # Unit-modulus phasors are compared (Yuan 2020, eq. 14, per
            # time-frequency point): 2 (1 - cos dphi) in place of dphi^2.
            # Points that are exactly zero get a zero phasor and no gradient.
            zs = (Gs.real == 0) & (Gs.imag == 0)
            zo = (Go.real == 0) & (Go.imag == 0)
            zero = torch.zeros_like(As)
            cs_real = torch.where(zs, zero, Gs.real / As)
            cs_imag = torch.where(zs, zero, Gs.imag / As)
            co_real = torch.where(zo, zero, Go.real / Ao)
            co_imag = torch.where(zo, zero, Go.imag / Ao)
            dR = cs_real - co_real
            dI = cs_imag - co_imag
            phi = 0.5 * (w * w) * (dR * dR + dI * dI)

        # Weighted sum; not from the cited papers.
        per_sample = (1.0 - self.alpha) * env + self.alpha * phi

        return self._reduce_traces(per_sample, _index, _ntr)

    def extra_repr(self) -> str:  # pragma: no cover - cosmetic
        return (
            f"alpha={self.alpha}, n_fft={self.n_fft}, hop_length={self.hop_length}, "
            f"sigma_samples={self.sigma_samples:g}, phase_measure={self.phase_measure!r}, "
            f"weight={self.weight!r}, transform_scale={self.transform_scale!r}, "
            f"reduction={self.reduction!r}"
        )


def time_frequency_phase_loss(
    syn,
    obs,
    alpha: float = 0.5,
    n_fft: int = 128,
    hop_length: "int | None" = None,
    sigma_samples: "float | None" = None,
    eps: float = 1e-12,
    reduction: str = "mean",
    phase_measure: str = "difference",
    weight: str = "log",
    sigma: "float | None" = None,
    dt: "float | None" = None,
    transform_scale: str = "eq1",
) -> torch.Tensor:
    """Functional form of :class:`TimeFrequencyPhaseLoss`."""
    return TimeFrequencyPhaseLoss(
        alpha=alpha,
        n_fft=n_fft,
        hop_length=hop_length,
        sigma_samples=sigma_samples,
        eps=eps,
        reduction=reduction,
        phase_measure=phase_measure,
        weight=weight,
        sigma=sigma,
        dt=dt,
        transform_scale=transform_scale,
    )(syn, obs)


__all__ = ["TimeFrequencyPhaseLoss", "time_frequency_phase_loss"]
