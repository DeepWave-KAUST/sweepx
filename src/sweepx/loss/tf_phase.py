"""Time-frequency envelope and phase misfit after Fichtner et al. (2008).

Each trace is mapped to the time-frequency plane with a Gaussian-windowed
Fourier transform (Gabor transform),

.. math::

    \\tilde u(t, \\omega) = \\frac{1}{\\sqrt{2\\pi}} \\int u(\\tau)\\,
        h^*(\\tau - t)\\, e^{-i\\omega\\tau}\\,\\mathrm d\\tau ,
    \\qquad h(t) = (\\pi\\sigma^2)^{-1/4} e^{-t^2/2\\sigma^2}
    \\qquad\\text{(Fichtner et al. 2008, eq. 1 and the text after it)},

and written as :math:`\\tilde u = |\\tilde u|\\,e^{i\\phi}` (eq. 2).  The
envelope and phase misfits of Fichtner et al. are

.. math::

    E_e^n = \\iint W_e^n(t,\\omega)\\,
        \\bigl[\\,|\\tilde u| - |\\tilde u^0|\\,\\bigr]^n \\mathrm dt\\,\\mathrm d\\omega
        \\quad\\text{(eq. 3a)}, \\qquad
    E_p^n = \\iint W_p^n(t,\\omega)\\,
        \\bigl[\\phi - \\phi^0\\bigr]^n \\mathrm dt\\,\\mathrm d\\omega
        \\quad\\text{(eq. 3b)},

where the superscript 0 marks the observed data and the phase difference is
the phase of :math:`\\tilde u\\,\\tilde u^{0*}` (eqs. 5-6).

With :math:`G_s, G_o` the discrete transforms of the synthetic and observed
traces, :class:`TimeFrequencyPhaseLoss` computes

.. math::

    J_{\\mathrm{env}} = \\tfrac12 \\sum_{t,\\omega} \\bigl(|G_s| - |G_o|\\bigr)^2 ,
    \\qquad
    J_{\\mathrm{phase}} = \\tfrac12 \\sum_{t,\\omega} w^2\\,
        \\bigl| e^{i\\phi_s} - e^{i\\phi_o} \\bigr|^2
      = \\sum_{t,\\omega} w^2\\,\\bigl(1 - \\cos\\Delta\\phi\\bigr),

.. math::

    w(t,\\omega) = \\frac{|G_o(t,\\omega)|}{\\max_{t,\\omega} |G_o|}, \\qquad
    J = (1-\\alpha)\\,J_{\\mathrm{env}} + \\alpha\\,J_{\\mathrm{phase}} .

:math:`J_{\\mathrm{env}}` is eq. 3a with :math:`n = 2` and :math:`W_e = 1`.
The weight :math:`w` is the amplitude factor
:math:`A_r/\\max_{t,f} A_r` of the globally normalised phase misfit of
Kristeková et al. (2009), eq. 14, and is proportional to the choice
:math:`W_p = |\\tilde u^0|` used by Fichtner et al. (2008) in Section 4.1.

Differences from the paper
--------------------------
* The phase term is not eq. 3b.  The squared phase difference
  :math:`\\Delta\\phi^2` is replaced by
  :math:`|e^{i\\phi_s} - e^{i\\phi_o}|^2 = 2(1-\\cos\\Delta\\phi)`, the
  exponentiated-phase form of Yuan et al. (2020), eq. 14, applied in the
  time-frequency plane.  The two agree to second order in
  :math:`\\Delta\\phi`.  At :math:`\\Delta\\phi = \\pi` the term is 4 instead of
  :math:`\\pi^2` and its derivative with respect to :math:`\\Delta\\phi` is
  zero.
* The transform is a short-time Fourier transform, as in Fichtner et al.
  (2008).  Kristeková et al. (2006, 2009) use a continuous wavelet transform
  with a Morlet wavelet (Kristeková et al. 2009, eqs. 4-6); that transform
  is not implemented here.
* :func:`torch.stft` is used with a Gaussian window of ``n_fft`` samples that
  is not normalised (no :math:`(\\pi\\sigma^2)^{-1/4}` and no
  :math:`1/\\sqrt{2\\pi}`), a frame every ``hop_length`` samples, reflect
  padding at both trace ends and non-negative frequencies only.
* ``sigma_samples`` is given in samples (default ``n_fft / 6``) and does not
  follow the sampling interval or the frequency band.  Fichtner et al.
  (2008, Section 2.2.3) recommend :math:`\\sigma` equal to the dominant
  period of the data.
* The value is :math:`\\tfrac12\\sum(\\cdot)^2` over frames and frequencies,
  without :math:`\\mathrm dt\\,\\mathrm d\\omega` and without the :math:`n`-th
  root that turns eqs. 3a-3b into norms.  The default ``reduction="mean"``
  divides by the number of time-frequency points.  The single-valued misfits
  of Kristeková et al. are normalised by the energy of the reference
  transform; no such normalisation is applied.
* The envelope term has no weight and no normalisation.  It scales with the
  squared data amplitude, while the phase term does not depend on amplitude,
  so the balance set by ``alpha`` depends on the scaling of the data.  The
  weighted sum with ``alpha`` is not taken from the cited papers.
* The amplitudes are :math:`\\sqrt{|G|^2 + \\epsilon}` with an absolute
  ``eps`` (default ``1e-12``).  A bin that is exactly zero contributes a
  zero unit phasor with zero gradient.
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

import torch

from .base import BaseFWILoss


def _gabor_stft(
    x: torch.Tensor,
    n_fft: int,
    hop_length: int,
    sigma_samples: float,
) -> torch.Tensor:
    """Short-time Fourier transform with a Gaussian (Gabor) window.

    Discrete form of Fichtner et al. (2008), eq. 1, with a window that is
    not normalised and is truncated to ``n_fft`` samples.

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

    Returns
    -------
    ``(N, n_fft//2 + 1, n_frames)`` complex STFT.
    """
    # Gaussian window of Fichtner 2008 (text after eq. 1), not normalised
    win = torch.exp(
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


class TimeFrequencyPhaseLoss(BaseFWILoss):
    """Time-frequency envelope and phase misfit (after Fichtner et al. 2008, eqs. 3a-3b).

    The envelope term is eq. 3a with :math:`n = 2` and unit weight.  The
    phase term uses :math:`2(1-\\cos\\Delta\\phi)` in place of the
    :math:`\\Delta\\phi^2` of eq. 3b, weighted by
    :math:`(|G_o|/\\max|G_o|)^2`.  See the module docstring for the full list
    of differences.

    Parameters
    ----------
    alpha : float
        Weight of the phase term, in ``[0, 1]``.  ``0`` is the envelope term
        alone and ``1`` the phase term alone.  Default ``0.5``.
    n_fft : int
        FFT length and window length in samples.  Default ``128``.
    hop_length : int or None
        Step between frames in samples.  ``None`` (default) uses
        ``n_fft // 4``.
    sigma_samples : float or None
        Standard deviation of the Gaussian window in samples.  ``None``
        (default) uses ``n_fft / 6``.
    eps : float
        Absolute term added under the square root of the amplitudes.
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
    ) -> None:
        super().__init__(reduction=reduction, mask=mask)
        if not 0.0 <= alpha <= 1.0:
            raise ValueError(f"alpha must be in [0, 1], got {alpha}")
        if n_fft < 8:
            raise ValueError(f"n_fft must be >= 8, got {n_fft}")
        self.alpha = float(alpha)
        self.n_fft = int(n_fft)
        self.hop_length = int(hop_length) if hop_length is not None else n_fft // 4
        self.sigma_samples = (
            float(sigma_samples) if sigma_samples is not None else n_fft / 6.0
        )
        self.eps = float(eps)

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

        Gs = _gabor_stft(s, self.n_fft, self.hop_length, self.sigma_samples)
        Go = _gabor_stft(o, self.n_fft, self.hop_length, self.sigma_samples)

        As = torch.sqrt(Gs.real ** 2 + Gs.imag ** 2 + self.eps)
        Ao = torch.sqrt(Go.real ** 2 + Go.imag ** 2 + self.eps)

        # Envelope term: Fichtner 2008, eq. 3a with n = 2 and W_e = 1
        d_env = As - Ao
        env = 0.5 * d_env * d_env

        # Phase term: unit-modulus phasors are compared (Yuan 2020, eq. 14,
        # applied per time-frequency bin), which gives 2 (1 - cos dphi) in
        # place of the dphi^2 of Fichtner 2008, eq. 3b.  The two agree to
        # second order in dphi.
        # Bins that are exactly zero (dead or fully muted trace) get a zero
        # unit phasor and no gradient instead of a 1/sqrt(eps) one.
        zs = (Gs.real == 0) & (Gs.imag == 0)
        zo = (Go.real == 0) & (Go.imag == 0)
        zero = torch.zeros_like(As)
        cs_real = torch.where(zs, zero, Gs.real / As)
        cs_imag = torch.where(zs, zero, Gs.imag / As)
        co_real = torch.where(zo, zero, Go.real / Ao)
        co_imag = torch.where(zo, zero, Go.imag / Ao)
        dR = cs_real - co_real
        dI = cs_imag - co_imag
        d_unit_sq = dR * dR + dI * dI
        # Weight |G_o| / max |G_o| per trace: amplitude factor of
        # Kristeková 2009, eq. 14; proportional to W_p = |u0~| of
        # Fichtner 2008, Section 4.1.
        wmax = Ao.amax(dim=(-2, -1), keepdim=True).clamp_min(self.eps)
        w = Ao / wmax
        phi = 0.5 * (w * w) * d_unit_sq

        # Weighted sum; not from the cited papers.
        per_sample = (1.0 - self.alpha) * env + self.alpha * phi

        return self._reduce_traces(per_sample, _index, _ntr)


def time_frequency_phase_loss(
    syn,
    obs,
    alpha: float = 0.5,
    n_fft: int = 128,
    hop_length: "int | None" = None,
    sigma_samples: "float | None" = None,
    eps: float = 1e-12,
    reduction: str = "mean",
) -> torch.Tensor:
    return TimeFrequencyPhaseLoss(
        alpha=alpha,
        n_fft=n_fft,
        hop_length=hop_length,
        sigma_samples=sigma_samples,
        eps=eps,
        reduction=reduction,
    )(syn, obs)


__all__ = ["TimeFrequencyPhaseLoss", "time_frequency_phase_loss"]
