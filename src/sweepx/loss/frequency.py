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
   With ``alpha`` the spectral residual is weighted by
   :math:`|\\omega|^\\alpha`,

   .. math::

       L_{2,\\alpha}(d_m, d_o) = (\\hat d_m - \\hat d_o)^T W_\\alpha
           (\\hat d_m - \\hat d_o), \\qquad
       W_\\alpha = \\operatorname{diag}(|\\omega|^\\alpha)
       \\qquad\\text{(Izzatullah \\& Alkhalifah 2022, eq. 2)},

   the case :math:`p = 2` of their eq. 1; the misfit of their eq. 5 is
   :math:`\\tfrac12 L_{2,\\alpha}`.  :math:`\\alpha = 0` is the plain
   misfit, and :math:`\\alpha < 0` boosts the low frequencies (the paper
   uses :math:`\\alpha = -2`).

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

5. :class:`LaplaceLogLoss`.  With the Laplace-domain wavefield
   :math:`\\tilde u(s)=\\int_0^\\infty u(t)e^{-st}dt` (Shin & Cha 2008, eq. 1)
   and the residual :math:`\\delta r_{ij}=\\ln(\\tilde u_{ij}/\\tilde d_{ij})`
   (Shin & Cha 2008, eq. 8), the objective for one damping constant is

   .. math::

       E =\\sum_i\\sum_j \\delta r_{ij}^2
       \\qquad\\text{(Shin \\& Cha 2008, eq. 9)}.

   With complex :math:`s=\\sigma+i\\omega` the same class returns
   :math:`E=\\sum\\delta r\\,\\delta r^*` (Shin & Cha 2009, eqs. 1, 9, 10).

6. :class:`DampedL2Loss` returns the time-domain damped least-squares
   misfit :math:`\\tfrac12\\sum_t\\bigl(e^{-st}(d_{\\mathrm s}-d_{\\mathrm o})\\bigr)^2`.
   This is not a Laplace-domain objective: there is no time integration and
   no logarithm.  ``LaplaceL2Loss`` is a deprecated alias of it.

Differences from the paper
--------------------------
Common to the four FFT-based classes:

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
* ``LaplaceLogLoss``: eq. 1 is evaluated with the trapezoidal rule over
  the recorded samples; the sign and tolerance rules are in the class
  docstring.  It does not use the FFT or ``freq_band``.
* ``DampedL2Loss``: not a paper formula; see the class docstring.
* ``FrequencyDomainL2Loss(alpha=...)``: :math:`\\omega = 2\\pi k/(n_t\\,\\Delta t)`
  of the one-sided FFT, so the sum covers non-negative frequencies only,
  whereas eq. 2 of Izzatullah & Alkhalifah (2022) uses the full DFT.  The
  paper does not say how the zero frequency is weighted when
  :math:`\\alpha < 0`; here its weight is zero (it is :math:`|0|^\\alpha = 0`
  for :math:`\\alpha > 0` and 1 for :math:`\\alpha = 0`).

References
----------
* Pratt, R. G., Shin, C. & Hicks, G. J. (1998). *Gauss-Newton and full
  Newton methods in frequency-space seismic waveform inversion.*
  **Geophys. J. Int.** 133 (2), 341-362.
  doi:10.1046/j.1365-246X.1998.00498.x
* Izzatullah, M. & Alkhalifah, T. (2022). *ω-FWI: Robust full-waveform
  inversion with Fourier-based metric.*  arXiv:2205.09234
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

import math
import warnings
from typing import Optional, Sequence, Union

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

    With ``alpha`` the squared residual at angular frequency :math:`\\omega`
    is multiplied by :math:`|\\omega|^\\alpha` (the ω-FWI misfit of
    Izzatullah & Alkhalifah 2022, eqs. 2 and 5; see the module docstring).

    Parameters
    ----------
    freq_band : (int, int), optional
        Inclusive range of FFT indices.  ``None`` keeps all frequencies.
    reduction, mask
        See :class:`BaseFWILoss`.  The mask is applied as a mute before the
        FFT; traces that are masked everywhere are left out of the mean.
    alpha : float
        Exponent of the frequency weight :math:`|\\omega|^\\alpha`.  Default 0
        (no weight).  For ``alpha < 0`` the zero frequency gets weight 0.
    dt : float, optional
        Sampling interval, which sets the units of
        :math:`\\omega = 2\\pi k/(n_t\\,\\Delta t)`.  Default 1.  Only with
        ``alpha != 0``.
    """

    def __init__(
        self,
        freq_band: Optional[Sequence[int]] = None,
        reduction: str = "mean",
        mask: "torch.Tensor | None" = None,
        alpha: float = 0.0,
        dt: "float | None" = None,
    ) -> None:
        super().__init__(reduction=reduction, mask=mask)
        self.freq_band = tuple(freq_band) if freq_band is not None else None
        if dt is not None and alpha == 0:
            raise ValueError("dt is only used with alpha != 0")
        if dt is not None and dt <= 0:
            raise ValueError(f"dt must be > 0, got {dt}")
        self.alpha = float(alpha)
        self.dt = float(dt) if dt is not None else None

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
        if self.alpha != 0:
            # Izzatullah & Alkhalifah 2022, eq. 2: W = diag(|omega|^alpha).
            nt = syn_c.shape[-3]
            dt = 1.0 if self.dt is None else self.dt
            omega = 2 * math.pi * torch.arange(nf, device=pw.device, dtype=pw.dtype) / (nt * dt)
            w = torch.zeros_like(omega)
            w[1:] = omega[1:] ** self.alpha
            pw = pw * w.view(shape)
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

    The logarithmic amplitude misfit of Shin & Min (2006) is
    ``LogarithmicShinMinLoss(terms="amplitude")``.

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

    ``terms="amplitude"`` keeps the first term of eq. 10 only,
    :math:`\\tfrac12[\\ln(|D_s|/|D_o|)]^2`, whose residual is the amplitude-only
    residual of the paper (eq. 23); ``terms="phase"`` keeps the second term
    only (residual of eq. 24).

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
    terms : {"both", "amplitude", "phase"}
        ``"both"`` (default): eq. 10.  ``"amplitude"``: the logarithmic
        amplitude term only (Shin & Min 2006, eq. 23).  ``"phase"``: the
        phase term only (eq. 24).
    """

    def __init__(
        self,
        freq_band: Optional[Sequence[int]] = None,
        eps: float = 1e-8,
        reduction: str = "mean",
        mask: "torch.Tensor | None" = None,
        terms: str = "both",
    ) -> None:
        super().__init__(reduction=reduction, mask=mask)
        if terms not in ("both", "amplitude", "phase"):
            raise ValueError(
                f"terms must be 'both', 'amplitude' or 'phase', got {terms!r}"
            )
        self.freq_band = tuple(freq_band) if freq_band is not None else None
        self.eps = float(eps)
        self.terms = terms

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

        pw_b = 0.0
        if self.terms != "phase":
            As = torch.sqrt(Ds_b.real ** 2 + Ds_b.imag ** 2 + self.eps)
            Ao = torch.sqrt(Do_b.real ** 2 + Do_b.imag ** 2 + self.eps)
            log_amp = torch.log(As) - torch.log(Ao)
            # first term of Shin & Min 2006, eq. 10 (residual: eq. 23)
            pw_b = pw_b + 0.5 * log_amp * log_amp
        if self.terms != "amplitude":
            Phi_s = safe_angle(Ds_b.imag, Ds_b.real)
            Phi_o = safe_angle(Do_b.imag, Do_b.real)
            dphi = torch.atan2(torch.sin(Phi_s - Phi_o), torch.cos(Phi_s - Phi_o))
            # second term of eq. 10 (residual: eq. 24)
            pw_b = pw_b + 0.5 * dphi * dphi
        # Shin & Min 2006, eq. 10: |ln(Ds/Do)|^2 = log_amp^2 + dphi^2
        # Frequencies outside the band contribute zero; the shape stays
        # (ns, nf, nr, nc) so that reduction="mean" still divides by nf.
        pw = pw_b.new_zeros(Ds.shape).index_copy(-3, idx, pw_b)
        return _reduce_spectral(pw, keep, self.reduction)


#: Damping constants of the salt-model example of Shin & Cha (2008): 2 to 20
#: at an interval of 1 (in 1/s).
SHIN_CHA_2008_DAMPING = tuple(float(k) for k in range(2, 21))


class LaplaceLogLoss(BaseFWILoss):
    r"""Logarithmic Laplace-domain misfit (Shin & Cha 2008, eqs. 1, 8, 9).

    Each trace is transformed to the Laplace domain,

    .. math::

        \tilde u(s) = \int_0^\infty u(t)\,e^{-st}\,dt
        \qquad\text{(Shin \& Cha 2008, eq. 1)},

    the residual of one trace at one damping constant is

    .. math::

        \delta r_{ij} = \ln\tilde u_{ij} - \ln\tilde d_{ij}
                      = \ln(\tilde u_{ij}/\tilde d_{ij})
        \qquad\text{(Shin \& Cha 2008, eq. 8)},

    and the objective is

    .. math::

        E = \sum_i\sum_j \delta r_{ij}^2
        \qquad\text{(Shin \& Cha 2008, eq. 9)},

    summed here over the damping constants ``s`` as well.  :math:`\tilde u`
    is the synthetic and :math:`\tilde d` the observed wavefield.

    With a complex constant :math:`s=\sigma+i\omega` the transform is

    .. math::

        \tilde u(s) = \int_0^\infty u(t)\,e^{-i\omega t}e^{-\sigma t}\,dt
        \qquad\text{(Shin \& Cha 2009, eq. 1)},

    the residual :math:`\delta r=\ln(\tilde u/\tilde d)` is complex
    (Shin & Cha 2009, eq. 9) and the objective is

    .. math::

        E = \sum \delta r\,\delta r^{*}
          = \sum\bigl\{[\ln(|\tilde u|/|\tilde d|)]^2 + \delta\theta^2\bigr\}
        \qquad\text{(Shin \& Cha 2009, eq. 10)}.

    Real and complex constants can be mixed in ``s``.

    Sign of the transformed wavefield.  For real ``s`` the logarithm of eq. 8
    exists when :math:`\tilde u/\tilde d>0`.  The paper does not discuss the
    sign.  For data :math:`u=g*w` the transform is
    :math:`\tilde u(s)=\tilde g(s)\,\tilde w(s)`; the Laplace-domain Green's
    function of the acoustic wave equation is positive, so every trace has
    the sign of :math:`\tilde w(s)` and the ratio is positive when the two
    data sets share the sign of the wavelet.  A Ricker wavelet has
    :math:`\tilde w(s)<0` for every :math:`s>0`, so the transformed traces are
    negative and the ratio is positive.  Here the residual is evaluated as
    :math:`\ln|\tilde u|-\ln|\tilde d|` whenever the two have the same sign.
    A pair with opposite signs has no real logarithm: by default it raises
    ``ValueError``; ``opposite_sign="exclude"`` leaves it out.

    Small values.  Shin & Cha (2008, p. 927) include a wavefield only when
    it is greater than a tolerance, :math:`10^{-35}` in single and
    :math:`10^{-70}` in double precision.  A pair is used when
    :math:`|\tilde u|` and :math:`|\tilde d|` both exceed ``tolerance``;
    otherwise it contributes zero value and zero gradient (this covers dead
    traces).  Nothing is clamped.

    Differences from the paper:

    * Eq. 1 is evaluated from the recorded samples :math:`t_n=n\,\mathrm{dt}`,
      :math:`n=0..n_t-1`, with the trapezoidal rule (the paper: "a numerical
      integration scheme such as a trapezoidal integration technique") or,
      with ``quadrature="rectangle"``, :math:`\mathrm{dt}\sum_n u(t_n)e^{-st_n}`.
      The integral stops at the end of the record.  In the paper only the
      observed data are transformed numerically; the modelled wavefield
      comes from a Laplace-domain solver.
    * The tolerance is applied to the magnitude :math:`|\tilde u|`; the
      paper says "greater than a given tolerance" and does not treat
      negative values.
    * No source-wavelet estimation; the synthetic data are taken as given.
    * Eq. 9 is for one damping constant; the sum over ``s`` is added here
      (the paper sums the normalised gradients of the damping constants).
    * For complex ``s`` the phase difference :math:`\delta\theta` is wrapped
      to :math:`(-\pi,\pi]` (principal logarithm); Shin & Cha (2009) do not
      state the branch.  A real ``s`` in a mixed set follows the real rules
      above.
    * Default ``reduction="mean"`` divides the sum by
      (number of traces) x (number of damping constants), counting excluded
      pairs; the papers use plain sums.  ``reduction="none"`` returns
      ``(ns, len(s), nr, nc)``.
    * ``mask`` is applied as a mute to both data sets before the transform
      (the paper mutes the field data before the first arrival); a trace
      masked at every sample is left out of the sum and of the mean.

    Parameters
    ----------
    s : float, complex or sequence of them
        Damping constants in 1/time (the unit of ``1/dt``).  Real values must
        be positive; complex values :math:`\sigma+i\omega` need
        :math:`\sigma>0` and have :math:`\omega` in rad/time.  Default: 2 to 20
        at an interval of 1, the 19 constants of the salt-model example of
        Shin & Cha (2008, p. 927), which assume seconds.  Their field-data
        example uses 4 to 25, and 2 is given as the lowest usable value.
    dt : float
        Sampling interval.  Required.
    tolerance : float, optional
        Pairs with :math:`|\tilde u|` or :math:`|\tilde d|` not above this
        value are left out.  Default: ``1e-35`` for single and ``1e-70`` for
        double precision data (Shin & Cha 2008).
    opposite_sign : {"raise", "exclude"}
        What to do with a real-``s`` pair whose transforms have opposite
        signs.
    quadrature : {"trapezoid", "rectangle"}
        Rule used for eq. 1.
    reduction, mask
        See :class:`BaseFWILoss`.
    """

    def __init__(
        self,
        s: Union[float, complex, Sequence[Union[float, complex]]] = SHIN_CHA_2008_DAMPING,
        *,
        dt: float,
        tolerance: Optional[float] = None,
        opposite_sign: str = "raise",
        quadrature: str = "trapezoid",
        reduction: str = "mean",
        mask: "torch.Tensor | None" = None,
    ) -> None:
        super().__init__(reduction=reduction, mask=mask)
        if isinstance(s, (int, float, complex)):
            s = (s,)
        s = tuple(complex(v) for v in s)
        if len(s) == 0:
            raise ValueError("s must hold at least one damping constant")
        for v in s:
            if not (math.isfinite(v.real) and math.isfinite(v.imag)) or v.real <= 0:
                raise ValueError(f"damping constants need a real part > 0, got {v}")
        if not dt > 0:
            raise ValueError(f"dt must be > 0, got {dt}")
        if tolerance is not None and tolerance < 0:
            raise ValueError(f"tolerance must be >= 0, got {tolerance}")
        if opposite_sign not in ("raise", "exclude"):
            raise ValueError(
                f"opposite_sign must be 'raise' or 'exclude', got {opposite_sign!r}")
        if quadrature not in ("trapezoid", "rectangle"):
            raise ValueError(
                f"quadrature must be 'trapezoid' or 'rectangle', got {quadrature!r}")
        self.s = tuple(v.real if v.imag == 0 else v for v in s)
        self.dt = float(dt)
        self.tolerance = None if tolerance is None else float(tolerance)
        self.opposite_sign = opposite_sign
        self.quadrature = quadrature
        self.register_buffer(
            "_sigma", torch.tensor([v.real for v in s], dtype=torch.float64),
            persistent=False)
        self.register_buffer(
            "_omega", torch.tensor([v.imag for v in s], dtype=torch.float64),
            persistent=False)

    def _tolerance(self, dtype: torch.dtype) -> float:
        if self.tolerance is not None:
            return self.tolerance
        return 1e-70 if dtype == torch.float64 else 1e-35

    def transform(self, x: torch.Tensor):
        """Laplace(-Fourier) transform of canonical data along time.

        Returns ``(re, im)`` of shape ``(ns, len(s), nr, nc)``; ``im`` is
        ``None`` when every damping constant is real.
        """
        nt = x.shape[-3]
        t = torch.arange(nt, device=x.device, dtype=torch.float64) * self.dt
        w = torch.full((nt,), self.dt, device=x.device, dtype=torch.float64)
        if self.quadrature == "trapezoid" and nt > 1:
            w[0] *= 0.5
            w[-1] *= 0.5
        sigma = self._sigma.to(x.device)[:, None]
        omega = self._omega.to(x.device)[:, None]
        damp = torch.exp(-sigma * t) * w                      # (n_s, nt)
        # eq. 1 (2008) / eq. 1 (2009): quadrature of u(t) exp(-s t)
        re = torch.einsum("kt,itrc->ikrc", (damp * torch.cos(omega * t)).to(x.dtype), x)
        if bool((omega != 0).any()):
            im = torch.einsum(
                "kt,itrc->ikrc", (-damp * torch.sin(omega * t)).to(x.dtype), x)
        else:
            im = None
        return re, im

    def forward(self, syn: torch.Tensor, obs: torch.Tensor) -> torch.Tensor:
        syn_c, obs_c, keep = self._mute(syn, obs)
        u_re, u_im = self.transform(syn_c)
        d_re, d_im = self.transform(obs_c)
        tol = self._tolerance(u_re.dtype)
        # Tolerance of Shin & Cha (2008), applied to |u~| and |d~|.  hypot is
        # used because the squares underflow for strong damping.
        with torch.no_grad():
            u_abs = u_re.abs() if u_im is None else torch.hypot(u_re, u_im)
            d_abs = d_re.abs() if d_im is None else torch.hypot(d_re, d_im)
        valid = (u_abs > tol) & (d_abs > tol)

        real_s = (self._omega.to(u_re.device) == 0).view(1, -1, 1, 1)
        opposite = valid & real_s & ((u_re.detach() > 0) != (d_re.detach() > 0))
        if keep is not None:
            opposite = opposite & keep.unsqueeze(-3)
        if self.opposite_sign == "raise" and bool(opposite.any()):
            n_bad = int(opposite.sum())
            raise ValueError(
                f"LaplaceLogLoss: {n_bad} of {opposite.numel()} (trace, s) pairs "
                "have Laplace transforms of opposite sign, so ln(u/d) of "
                "Shin & Cha (2008, eq. 8) is undefined for them.  Check the "
                "polarity of the wavelet, the mute before the first arrival "
                "and the record length, or pass opposite_sign='exclude'.")
        valid = valid & ~opposite

        one = torch.ones_like(u_re)
        if u_im is None:
            log_amp = (torch.log(torch.where(valid, u_re, one).abs())
                       - torch.log(torch.where(valid, d_re, one).abs()))
            pw = log_amp * log_amp                             # eqs. 8-9 (2008)
        else:
            zero = torch.zeros_like(u_re)
            u_amp = torch.hypot(torch.where(valid, u_re, one),
                                torch.where(valid, u_im, zero))
            d_amp = torch.hypot(torch.where(valid, d_re, one),
                                torch.where(valid, d_im, zero))
            log_amp = torch.log(u_amp) - torch.log(d_amp)
            # The phase does not depend on the scale: divide by the (constant)
            # magnitude first so that atan2 never squares a tiny number.
            cplx = valid & ~real_s
            cu = torch.where(cplx, u_abs, one)
            cd = torch.where(cplx, d_abs, one)
            th_u = safe_angle(torch.where(cplx, u_im, zero) / cu,
                              torch.where(cplx, u_re, one) / cu)
            th_d = safe_angle(torch.where(cplx, d_im, zero) / cd,
                              torch.where(cplx, d_re, one) / cd)
            dphi = torch.atan2(torch.sin(th_u - th_d), torch.cos(th_u - th_d))
            pw = log_amp * log_amp + dphi * dphi               # eqs. 9-10 (2009)
        pw = torch.where(valid, pw, torch.zeros_like(pw))
        return _reduce_spectral(pw, keep, self.reduction)


class DampedL2Loss(BaseFWILoss):
    r"""Time-domain exponentially damped L2 misfit.

    :math:`\tfrac12\sum_t\bigl(e^{-st}(d_s(t)-d_o(t))\bigr)^2` with
    :math:`t = n\,\mathrm{dt}`, i.e. the sample-wise L2 misfit of the damped
    traces :math:`e^{-st}d(t)`.  Not checked against an original paper.

    Differences from the paper: this is not the objective of Shin & Cha
    (2008); use :class:`LaplaceLogLoss` for that.  Their Laplace-domain
    wavefield is :math:`\tilde u(s)=\int_0^\infty u(t)e^{-st}dt` (eq. 1), the
    residual is :math:`\delta r_{ij}=\ln(\tilde u_{ij}/\tilde d_{ij})` (eq. 8)
    and the objective is :math:`E=\sum_i\sum_j\delta r_{ij}^2` (eq. 9).
    Compared with those equations:

    * No time integration.  The damped residual is squared sample by sample
      and then summed; eq. 1 integrates over time first, giving one number
      per trace and damping constant.
    * No logarithm.  The residual is an amplitude difference; eq. 8 is a
      logarithmic ratio.
    * The damping enters the misfit as :math:`e^{-2st}`.
    * A factor 1/2 is included; eq. 9 has none.  ``reduction="mean"`` by
      default.
    * One real ``s``.

    Parameters
    ----------
    s : float
        Real damping rate in 1/time (the unit of ``1/dt``).  Larger ``s``
        emphasises early arrivals.  Required.
    dt : float
        Sampling interval.  Required: sample :math:`n` has the weight
        :math:`e^{-2sn\,\mathrm{dt}}`, so a wrong ``dt`` changes which part of
        the record is used.
    reduction, mask
        See :class:`BaseFWILoss`.  The misfit is sample-wise: masked samples
        are excluded from the sum and from the mean.
    """

    def __init__(
        self,
        s: float,
        dt: float,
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


_LAPLACE_L2_DEPRECATION = (
    "LaplaceL2Loss is deprecated: it is the time-domain damped L2 misfit, not "
    "the Laplace-domain objective of Shin & Cha (2008).  Use DampedL2Loss "
    "for the same formula or LaplaceLogLoss for the logarithmic "
    "Laplace-domain misfit."
)


class LaplaceL2Loss(DampedL2Loss):
    r"""Deprecated alias of :class:`DampedL2Loss`.

    The class computes the time-domain damped L2 misfit
    :math:`\tfrac12\sum_t(e^{-st}(d_s-d_o))^2`, which is not the objective of
    Shin & Cha (2008).  Use :class:`DampedL2Loss` for the same formula or
    :class:`LaplaceLogLoss` for the logarithmic Laplace-domain misfit
    (Shin & Cha 2008, eqs. 1, 8, 9).  Creating an instance emits a
    ``DeprecationWarning``.

    The alias keeps the defaults ``s=1.0``, ``dt=1.0``.  With ``dt=1.0`` the
    time axis is the sample index and sample :math:`n` has the weight
    :math:`e^{-2sn}`, so only the first few samples count; pass the sampling
    interval.
    """

    def __init__(
        self,
        s: float = 1.0,
        dt: float = 1.0,
        reduction: str = "mean",
        mask: "torch.Tensor | None" = None,
    ) -> None:
        warnings.warn(_LAPLACE_L2_DEPRECATION, DeprecationWarning, stacklevel=2)
        super().__init__(s=s, dt=dt, reduction=reduction, mask=mask)


def frequency_domain_l2_loss(syn, obs, **kw):
    return FrequencyDomainL2Loss(**kw)(syn, obs)


def frequency_phase_loss(syn, obs, **kw):
    return FrequencyPhaseLoss(**kw)(syn, obs)


def frequency_amplitude_loss(syn, obs, **kw):
    return FrequencyAmplitudeLoss(**kw)(syn, obs)


def shin_min_log_loss(syn, obs, **kw):
    return LogarithmicShinMinLoss(**kw)(syn, obs)


def laplace_log_loss(syn, obs, **kw):
    return LaplaceLogLoss(**kw)(syn, obs)


def damped_l2_loss(syn, obs, **kw):
    return DampedL2Loss(**kw)(syn, obs)


def laplace_l2_loss(syn, obs, **kw):
    """Deprecated: use :func:`damped_l2_loss` or :func:`laplace_log_loss`."""
    warnings.warn(_LAPLACE_L2_DEPRECATION.replace("LaplaceL2Loss", "laplace_l2_loss", 1),
                  DeprecationWarning, stacklevel=2)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        return LaplaceL2Loss(**kw)(syn, obs)


__all__ = [
    "DampedL2Loss",
    "FrequencyAmplitudeLoss",
    "FrequencyDomainL2Loss",
    "FrequencyPhaseLoss",
    "LaplaceL2Loss",
    "LaplaceLogLoss",
    "LogarithmicShinMinLoss",
    "damped_l2_loss",
    "frequency_amplitude_loss",
    "frequency_domain_l2_loss",
    "frequency_phase_loss",
    "laplace_l2_loss",
    "laplace_log_loss",
    "shin_min_log_loss",
]
