"""Frequency- and Laplace-domain FWI misfits.

The data are transformed along the time axis with an unnormalised one-sided
FFT, :math:`D(\\omega_k)=\\sum_t d(t)\\,e^{-i\\omega_k t}` (``torch.fft.rfft``),
and the misfit is evaluated on the complex spectra :math:`D_{\\mathrm s}`
(synthetic) and :math:`D_{\\mathrm o}` (observed).  :math:`\\Omega` is an
optional inclusive band of frequency *indices* ``freq_band=(k0, k1)``.

1. :class:`FrequencyDomainL2Loss`.  With the residual
   :math:`\\delta d_i = u_i - d_i` at receiver :math:`i` (Pratt et al. 1998,
   eq. 7), the single-frequency misfit is

   .. math::

       E(\\mathbf p) =\\tfrac12\\,\\delta\\mathbf d^{t}\\,\\delta\\mathbf d^{*}
       \\qquad\\text{(Pratt et al. 1998, eq. 8)},

   and the class returns
   :math:`\\tfrac12\\sum_{\\omega\\in\\Omega}|D_{\\mathrm s}-D_{\\mathrm o}|^2`.

2. :class:`FrequencyPhaseLoss`.  The logarithmic phase-only objective is

   .. math::

       E =\\tfrac12\\sum_j(\\delta\\theta_j)^2
       \\qquad\\text{(Bednar et al. 2007, eq. 17)},

   with :math:`\\delta\\theta_j = \\theta_{\\mathrm{cal},j} + \\theta_{\\mathrm{src}}
   - \\theta_{\\mathrm{obs},j}` (Bednar et al. 2007, Table 1, which also sums
   over frequency).  The same phase residual is the third option of
   Shin & Min (2006, eq. 24).

3. :class:`FrequencyAmplitudeLoss` returns

   .. math::

       \\tfrac12\\sum_{\\omega\\in\\Omega}
            \\bigl(|D_{\\mathrm s}(\\omega)| - |D_{\\mathrm o}(\\omega)|\\bigr)^2 .

   This amplitude-difference form is not in Shin & Min (2006), whose
   amplitude-only option is the logarithmic amplitude ratio (first term of
   their eq. 10, residual eq. 23).  Not checked against the original paper.

4. :class:`LogarithmicShinMinLoss`.  With
   :math:`\\ln(\\tilde u/\\tilde d) = \\ln(g_s A^m/A^f) + i[\\theta^m + \\theta_s
   - \\theta^f + 2\\pi(n_m+n_s-n_f)]` (Shin & Min 2006, eq. 9) and the
   assumption :math:`n_m+n_s=n_f`, the single-frequency objective is

   .. math::

       E =\\tfrac12\\Bigl\\{\\bigl[\\ln(g_s A^m/A^f)\\bigr]^2
            + \\bigl[\\theta^m + \\theta_s - \\theta^f\\bigr]^2\\Bigr\\}
       \\qquad\\text{(Shin \\& Min 2006, eq. 10)}.

5. :class:`LaplaceL2Loss` returns the time-domain damped least-squares
   misfit :math:`\\tfrac12\\sum_t\\bigl(e^{-st}(d_{\\mathrm s}-d_{\\mathrm o})\\bigr)^2`.
   This is not the Laplace-domain objective of Shin & Cha (2008), which is
   :math:`E=\\sum_i\\sum_j[\\ln(\\tilde u_{ij}/\\tilde d_{ij})]^2` (eqs. 8-9) with
   :math:`\\tilde u(s)=\\int_0^\\infty u(t)e^{-st}dt` (eq. 1).

Differences from the paper
--------------------------
Common to the four spectral classes:

* The FFT is unnormalised and not multiplied by ``dt``; only non-negative
  frequencies are kept (one-sided spectrum).  The papers work with one
  frequency at a time from a frequency-domain solver.
* ``freq_band`` holds FFT indices, not Hz.  Frequencies outside the band are
  multiplied by zero and stay in the output of ``reduction="none"`` and in
  the denominator of ``reduction="mean"``.
* The default ``reduction="mean"`` divides the sum by the number of
  elements ``(ns, nf, nr, nc)``; the papers use plain sums.
* ``mask`` is applied as a mute to both data sets before the FFT.  A trace
  that is masked at every sample is left out of the sum and of the mean.
* No source-wavelet terms (:math:`g_s`, :math:`\\theta_s`,
  :math:`\\theta_{\\mathrm{src}}`): the synthetic data are taken as given.

Per class:

* ``FrequencyDomainL2Loss``: eq. 8 of Pratt et al. (1998) summed over the
  selected frequencies, shots and components; no other change.
* ``FrequencyPhaseLoss``: the phase difference is wrapped to
  :math:`(-\\pi,\\pi]`; the paper states that unwrapping is formally needed
  and uses the phases as obtained.  The ``water_level`` window and the
  optional ``amplitude_weight`` are not in the paper.
* ``FrequencyAmplitudeLoss``: the formula is not the one of Shin & Min
  (2006); ``eps`` is added under the square root of the amplitude.
* ``LogarithmicShinMinLoss``: wrapped phase difference; ``eps`` is added to
  the power :math:`|D|^2` before the logarithm, so the value is not exactly
  invariant to a common scaling of the data when :math:`|D|^2` is comparable
  to ``eps``.
* ``LaplaceL2Loss``: no time integration and no logarithm; see the class
  docstring.

References
----------
* Pratt, R. G., Shin, C. & Hicks, G. J. (1998). *Gauss-Newton and full
  Newton methods in frequency-space seismic waveform inversion.*
  **Geophys. J. Int.** 133 (2), 341-362.
  doi:10.1046/j.1365-246X.1998.00498.x
* Shin, C. & Min, D.-J. (2006). *Waveform inversion using a logarithmic
  wavefield.* **Geophysics** 71 (3), R31-R42.  doi:10.1190/1.2194523
* Bednar, J. B., Shin, C. & Pyun, S. (2007). *Comparison of waveform
  inversion, part 2: phase approach.*  **Geophys. Prospect.** 55 (4),
  465-475.  doi:10.1111/j.1365-2478.2007.00618.x
* Shin, C. & Cha, Y. H. (2008). *Waveform inversion in the Laplace
  domain.*  **Geophys. J. Int.** 173 (3), 922-931.
  doi:10.1111/j.1365-246X.2008.03768.x
* Shin, C. & Cha, Y. H. (2009). *Waveform inversion in the
  Laplace-Fourier domain.*  **Geophys. J. Int.** 177 (3), 1067-1079.
  doi:10.1111/j.1365-246X.2009.04102.x
"""

from __future__ import annotations

from typing import Optional, Sequence

import torch

from ._utils import safe_angle
from .base import BaseFWILoss


def _band_mask(nf: int, freq_band: Optional[Sequence[int]] = None,
               device=None) -> torch.Tensor:
    """Return a (nf,) bool mask selecting the given inclusive index range.

    ``None`` means "all frequencies".  ``(k0, k1)`` selects indices in
    ``[k0, k1]`` inclusive.
    """
    if freq_band is None:
        return torch.ones(nf, dtype=torch.bool, device=device)
    k0, k1 = freq_band
    if k0 < 0 or k1 < 0 or k0 > k1 or k1 >= nf:
        raise ValueError(f"invalid freq_band {freq_band} for nf={nf}")
    m = torch.zeros(nf, dtype=torch.bool, device=device)
    m[k0 : k1 + 1] = True
    return m


def _reduce_spectral(
    pw: torch.Tensor, keep: Optional[torch.Tensor], reduction: str
) -> torch.Tensor:
    """Reduce a ``(ns, nf, nr, nc)`` misfit, leaving out fully masked traces."""
    if keep is not None:
        k = keep.unsqueeze(-3)
        pw = torch.where(k, pw, torch.zeros_like(pw))
        if reduction == "mean":
            return pw.sum() / (k.sum() * pw.shape[-3]).clamp(min=1)
    if reduction == "mean":
        return pw.mean()
    if reduction == "sum":
        return pw.sum()
    return pw


def _rfft_time(x: torch.Tensor) -> torch.Tensor:
    """rFFT along the time axis (-3) of a canonical tensor."""
    return torch.fft.rfft(x, dim=-3)


class FrequencyDomainL2Loss(BaseFWILoss):
    """Frequency-domain L2 misfit (Pratt et al. 1998, eqs. 7-8).

    :math:`\\tfrac12\\sum_{\\omega\\in\\Omega}|D_s(\\omega)-D_o(\\omega)|^2`, i.e.
    :math:`E=\\tfrac12\\,\\delta\\mathbf d^t\\delta\\mathbf d^*` (eq. 8) with
    :math:`\\delta d_i=u_i-d_i` (eq. 7), summed over the selected frequencies.

    Differences from the paper: the spectrum is an unnormalised one-sided
    FFT without ``dt``; eq. 8 is written for one frequency and the sum over
    frequencies, shots and components is added here; ``reduction="mean"``
    divides by the number of elements including frequencies outside
    ``freq_band``; the identity data covariance of the paper is kept.

    Parameters
    ----------
    freq_band : (int, int), optional
        Inclusive range of FFT indices.  ``None`` keeps all frequencies.
    reduction, mask
        See :class:`BaseFWILoss`.  The mask is applied as a mute before the
        FFT; traces that are masked everywhere are left out of the mean.
    """

    def __init__(
        self,
        freq_band: Optional[Sequence[int]] = None,
        reduction: str = "mean",
        mask: "torch.Tensor | None" = None,
    ) -> None:
        super().__init__(reduction=reduction, mask=mask)
        self.freq_band = tuple(freq_band) if freq_band is not None else None

    def forward(self, syn: torch.Tensor, obs: torch.Tensor) -> torch.Tensor:
        syn_c, obs_c, keep = self._mute(syn, obs)
        Ds = _rfft_time(syn_c)
        Do = _rfft_time(obs_c)
        nf = Ds.shape[-3]
        m = _band_mask(nf, self.freq_band, device=Ds.device)

        # Broadcast mask to (1, nf, 1, 1)
        shape = [1] * Ds.ndim
        shape[-3] = nf
        m = m.view(shape)

        r = (Ds - Do) * m  # Pratt 1998, eq. 7
        pw = 0.5 * (r.real * r.real + r.imag * r.imag)  # Pratt 1998, eq. 8
        return _reduce_spectral(pw, keep, self.reduction)


class FrequencyPhaseLoss(BaseFWILoss):
    """Phase-only frequency-domain misfit (Bednar et al. 2007, eq. 17).

    :math:`E=\\tfrac12\\sum_\\omega\\sum_j(\\delta\\theta_j)^2` (eq. 17; the sum
    over frequency is in Table 1), with :math:`\\delta\\theta` the phase of the
    synthetic spectrum minus the phase of the observed spectrum.

    Differences from the paper:

    * :math:`\\delta\\theta` is wrapped to :math:`(-\\pi, \\pi]` with
      ``atan2(sin, cos)``.  The paper notes that the objective formally needs
      unwrapped phases and uses the phases as obtained.
    * No source phase :math:`\\theta_{\\mathrm{src}}`.
    * Frequencies where the power of either trace is below
      ``water_level**2`` times the peak power of the observed trace (peak
      over all FFT indices, also outside ``freq_band``) get
      :math:`\\delta\\theta=0`.  The paper has no such window; ``0`` disables
      it.
    * ``amplitude_weight=True`` multiplies :math:`\\delta\\theta` by
      :math:`\\sqrt{|D_o|^2+\\mathrm{eps}}` divided by its maximum over the
      trace.  This weight is not in the paper and is not its conventional
      phase objective :math:`\\tfrac12\\sum_j\\{2A_j^2-2A_j^2\\cos\\delta\\theta_j\\}`
      (eq. 6) either.  The weight depends on the observed data only.
    * The phase of an exactly zero spectral value is set to 0 with zero
      gradient.
    * Unnormalised one-sided FFT; ``reduction="mean"`` by default.

    Parameters
    ----------
    freq_band : (int, int), optional
        Inclusive range of FFT indices.
    amplitude_weight : bool
        Weight the phase difference by the normalised observed amplitude.
        Default ``False`` (eq. 17).
    water_level : float
        Relative amplitude threshold of the window described above.
    eps : float
        Added to :math:`|D_o|^2` in the amplitude weight; unused otherwise.
    reduction, mask
        See :class:`BaseFWILoss`.  The mask is applied as a mute before the
        FFT; traces that are masked everywhere are left out of the mean.
    """

    def __init__(
        self,
        freq_band: Optional[Sequence[int]] = None,
        amplitude_weight: bool = False,
        water_level: float = 1e-3,
        eps: float = 1e-6,
        reduction: str = "mean",
        mask: "torch.Tensor | None" = None,
    ) -> None:
        super().__init__(reduction=reduction, mask=mask)
        if water_level < 0:
            raise ValueError(f"water_level must be >= 0, got {water_level}")
        self.freq_band = tuple(freq_band) if freq_band is not None else None
        self.water_level = float(water_level)
        self.amplitude_weight = bool(amplitude_weight)
        self.eps = float(eps)

    def forward(self, syn: torch.Tensor, obs: torch.Tensor) -> torch.Tensor:
        syn_c, obs_c, keep = self._mute(syn, obs)
        Ds = _rfft_time(syn_c)
        Do = _rfft_time(obs_c)
        nf = Ds.shape[-3]
        m = _band_mask(nf, self.freq_band, device=Ds.device)
        shape = [1] * Ds.ndim
        shape[-3] = nf
        m = m.view(shape)

        Phi_s = safe_angle(Ds.imag, Ds.real)
        Phi_o = safe_angle(Do.imag, Do.real)
        dphi = torch.atan2(torch.sin(Phi_s - Phi_o), torch.cos(Phi_s - Phi_o))
        if self.water_level > 0:
            # A frequency with no energy has an arbitrary phase.
            Ps = Ds.real ** 2 + Ds.imag ** 2
            Po = Do.real ** 2 + Do.imag ** 2
            floor = self.water_level ** 2 * Po.amax(dim=-3, keepdim=True)
            dphi = torch.where((Ps > floor) & (Po > floor), dphi, torch.zeros_like(dphi))
        if self.amplitude_weight:
            # Weight by the observed amplitude; not in Bednar 2007.
            Ao = torch.sqrt(Do.real ** 2 + Do.imag ** 2 + self.eps)
            wmax = Ao.amax(dim=-3, keepdim=True).clamp_min(self.eps)
            dphi = dphi * (Ao / wmax)
        pw = 0.5 * dphi * dphi * m.float()  # Bednar 2007, eq. 17
        return _reduce_spectral(pw, keep, self.reduction)


class FrequencyAmplitudeLoss(BaseFWILoss):
    """Amplitude-only frequency-domain misfit.

    :math:`\\tfrac12\\sum_{\\omega\\in\\Omega}(|D_s(\\omega)|-|D_o(\\omega)|)^2`
    with :math:`|D|=\\sqrt{\\mathrm{Re}^2+\\mathrm{Im}^2+\\mathrm{eps}}`.

    Not checked against the original paper.  A conventional amplitude
    objective is the subject of Pyun, Shin & Bednar (2007, *Comparison of
    waveform inversion, part 3: amplitude approach*, Geophys. Prospect. 55),
    which is not in the reference library.

    Differences from the paper: this is not the amplitude-only objective of
    Shin & Min (2006).  Theirs is the logarithmic amplitude ratio
    :math:`\\tfrac12[\\ln(g_sA^m/A^f)]^2` (first term of eq. 10, residual
    eq. 23), which does not change when both data sets are scaled; the
    amplitude difference used here weights each trace by its amplitude.

    Parameters
    ----------
    freq_band : (int, int), optional
        Inclusive range of FFT indices.
    eps : float
        Added under the square root of the amplitude.
    reduction, mask
        See :class:`BaseFWILoss`.  The mask is applied as a mute before the
        FFT; traces that are masked everywhere are left out of the mean.
    """

    def __init__(
        self,
        freq_band: Optional[Sequence[int]] = None,
        eps: float = 1e-12,
        reduction: str = "mean",
        mask: "torch.Tensor | None" = None,
    ) -> None:
        super().__init__(reduction=reduction, mask=mask)
        self.freq_band = tuple(freq_band) if freq_band is not None else None
        self.eps = float(eps)

    def forward(self, syn: torch.Tensor, obs: torch.Tensor) -> torch.Tensor:
        syn_c, obs_c, keep = self._mute(syn, obs)
        Ds = _rfft_time(syn_c)
        Do = _rfft_time(obs_c)
        nf = Ds.shape[-3]
        m = _band_mask(nf, self.freq_band, device=Ds.device)
        shape = [1] * Ds.ndim
        shape[-3] = nf
        m = m.view(shape)

        As = torch.sqrt(Ds.real ** 2 + Ds.imag ** 2 + self.eps)
        Ao = torch.sqrt(Do.real ** 2 + Do.imag ** 2 + self.eps)
        # Amplitude difference; not the log ratio of Shin & Min 2006, eq. 10.
        d = (As - Ao) * m.float()
        pw = 0.5 * d * d
        return _reduce_spectral(pw, keep, self.reduction)


class LogarithmicShinMinLoss(BaseFWILoss):
    """Logarithmic wavefield misfit (Shin & Min 2006, eqs. 9-10).

    :math:`\\tfrac12\\sum_{\\omega\\in\\Omega}\\{[\\ln(|D_s|/|D_o|)]^2
    + [\\delta\\theta]^2\\}` (eq. 10), the squared modulus of the logarithmic
    residual :math:`\\ln(D_s/D_o)` (eq. 9) with the :math:`2\\pi` terms dropped.

    Differences from the paper:

    * The phase difference :math:`\\delta\\theta` is wrapped to
      :math:`(-\\pi,\\pi]` with ``atan2(sin, cos)``, so the value equals
      :math:`\\tfrac12|\\mathrm{Ln}(D_s/D_o)|^2` with the principal logarithm.
      Eq. 10 assumes :math:`n_m+n_s=n_f` in eq. 9; the paper's examples use
      wrapped phases.
    * No source terms :math:`g_s`, :math:`\\theta_s`.
    * :math:`|D|` is :math:`\\sqrt{\\mathrm{Re}^2+\\mathrm{Im}^2+\\mathrm{eps}}`.
      ``eps`` is an absolute floor on the power, so for data with
      :math:`|D|^2` comparable to ``eps`` the log-amplitude term is reduced
      and the value depends on the scaling of the data.
    * The phase of an exactly zero spectral value is set to 0 with zero
      gradient.
    * Eq. 10 is for one frequency and one trace; the sum over the band
      (eq. 15 of the paper integrates the gradient over frequency), traces,
      shots and components is added here.  Unnormalised one-sided FFT;
      ``reduction="mean"`` by default.

    Parameters
    ----------
    freq_band : (int, int), optional
        Inclusive range of FFT indices.
    eps : float
        Added to :math:`|D|^2` before the logarithm.
    reduction, mask
        See :class:`BaseFWILoss`.  The mask is applied as a mute before the
        FFT; traces that are masked everywhere are left out of the mean.
    """

    def __init__(
        self,
        freq_band: Optional[Sequence[int]] = None,
        eps: float = 1e-8,
        reduction: str = "mean",
        mask: "torch.Tensor | None" = None,
    ) -> None:
        super().__init__(reduction=reduction, mask=mask)
        self.freq_band = tuple(freq_band) if freq_band is not None else None
        self.eps = float(eps)

    def forward(self, syn: torch.Tensor, obs: torch.Tensor) -> torch.Tensor:
        syn_c, obs_c, keep = self._mute(syn, obs)
        Ds = _rfft_time(syn_c)
        Do = _rfft_time(obs_c)
        nf = Ds.shape[-3]
        # Take the logarithm of the band only: a zero outside it gives
        # log(0) = -inf, and -inf * 0 would turn the whole value into NaN.
        idx = _band_mask(nf, self.freq_band, device=Ds.device).nonzero().squeeze(-1)
        Ds_b = Ds.index_select(-3, idx)
        Do_b = Do.index_select(-3, idx)

        As = torch.sqrt(Ds_b.real ** 2 + Ds_b.imag ** 2 + self.eps)
        Ao = torch.sqrt(Do_b.real ** 2 + Do_b.imag ** 2 + self.eps)
        log_amp = torch.log(As) - torch.log(Ao)
        Phi_s = safe_angle(Ds_b.imag, Ds_b.real)
        Phi_o = safe_angle(Do_b.imag, Do_b.real)
        dphi = torch.atan2(torch.sin(Phi_s - Phi_o), torch.cos(Phi_s - Phi_o))
        # Shin & Min 2006, eq. 10: |ln(Ds/Do)|^2 = log_amp^2 + dphi^2
        pw_b = 0.5 * (log_amp * log_amp + dphi * dphi)
        # Frequencies outside the band contribute zero; the shape stays
        # (ns, nf, nr, nc) so that reduction="mean" still divides by nf.
        pw = pw_b.new_zeros(Ds.shape).index_copy(-3, idx, pw_b)
        return _reduce_spectral(pw, keep, self.reduction)


class LaplaceL2Loss(BaseFWILoss):
    """Time-domain exponentially damped L2 misfit.

    :math:`\\tfrac12\\sum_t\\bigl(e^{-st}(d_s(t)-d_o(t))\\bigr)^2` with
    :math:`t = n\\,\\mathrm{dt}`, i.e. the sample-wise L2 misfit of the damped
    traces :math:`e^{-st}d(t)`.

    Differences from the paper: this is not the objective of Shin & Cha
    (2008).  Their Laplace-domain wavefield is
    :math:`\\tilde u(s)=\\int_0^\\infty u(t)e^{-st}dt` (eq. 1), the residual is
    :math:`\\delta r_{ij}=\\ln(\\tilde u_{ij}/\\tilde d_{ij})` (eq. 8) and the
    objective is :math:`E=\\sum_i\\sum_j\\delta r_{ij}^2` (eq. 9).  Compared
    with those equations:

    * No time integration.  The damped residual is squared sample by sample
      and then summed; eq. 1 integrates over time first, giving one number
      per trace and damping constant.
    * No logarithm.  The residual is an amplitude difference; eq. 8 is a
      logarithmic ratio.
    * The damping enters the misfit as :math:`e^{-2st}`.
    * A factor 1/2 is included; eq. 9 has none.  ``reduction="mean"`` by
      default.
    * Defaults ``s=1.0``, ``dt=1.0``.  With ``dt=1.0`` the time axis is the
      sample index, so sample :math:`n` has weight :math:`e^{-2sn}`; pass the
      sampling interval in seconds.  Shin & Cha (2008) report 2 as the lowest
      usable damping constant and use 2 to 20 in their salt-model example.
    * ``s`` is real.  The Laplace-Fourier objective of Shin & Cha (2009,
      eqs. 1, 9, 10: :math:`E=\\sum\\delta r\\,\\delta r^*` with complex
      :math:`s`) is not implemented.

    Parameters
    ----------
    s
        Real damping rate (units: 1/time).  Larger ``s`` emphasises
        early arrivals.
    dt
        Sampling interval.
    reduction, mask
        See :class:`BaseFWILoss`.  The misfit is sample-wise: masked samples
        are excluded from the sum and from the mean.
    """

    def __init__(
        self,
        s: float = 1.0,
        dt: float = 1.0,
        reduction: str = "mean",
        mask: "torch.Tensor | None" = None,
    ) -> None:
        super().__init__(reduction=reduction, mask=mask)
        if s <= 0:
            raise ValueError(f"s must be > 0, got {s}")
        if dt <= 0:
            raise ValueError(f"dt must be > 0, got {dt}")
        self.s = float(s)
        self.dt = float(dt)

    def _pointwise(self, syn: torch.Tensor, obs: torch.Tensor) -> torch.Tensor:
        nt = syn.shape[-3]
        t = torch.arange(nt, device=syn.device, dtype=syn.dtype) * self.dt
        damp_shape = [1] * syn.ndim
        damp_shape[-3] = nt
        damp = torch.exp(-self.s * t).view(damp_shape)
        # Damped residual, squared per sample; not Shin & Cha 2008, eqs. 8-9.
        r = damp * (syn - obs)
        return 0.5 * r * r


def frequency_domain_l2_loss(syn, obs, **kw):
    return FrequencyDomainL2Loss(**kw)(syn, obs)


def frequency_phase_loss(syn, obs, **kw):
    return FrequencyPhaseLoss(**kw)(syn, obs)


def frequency_amplitude_loss(syn, obs, **kw):
    return FrequencyAmplitudeLoss(**kw)(syn, obs)


def shin_min_log_loss(syn, obs, **kw):
    return LogarithmicShinMinLoss(**kw)(syn, obs)


def laplace_l2_loss(syn, obs, **kw):
    return LaplaceL2Loss(**kw)(syn, obs)


__all__ = [
    "FrequencyAmplitudeLoss",
    "FrequencyDomainL2Loss",
    "FrequencyPhaseLoss",
    "LaplaceL2Loss",
    "LogarithmicShinMinLoss",
    "frequency_amplitude_loss",
    "frequency_domain_l2_loss",
    "frequency_phase_loss",
    "laplace_l2_loss",
    "shin_min_log_loss",
]
