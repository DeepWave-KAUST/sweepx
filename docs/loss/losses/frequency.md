# Frequency- and Laplace-domain misfits

Four misfits act on the temporal Fourier transform
$D(\omega_k) = \sum_t d(t)\,e^{-i\omega_k t}$ of each trace (unnormalised
one-sided FFT, `torch.fft.rfft`), and one acts on exponentially damped
traces in the time domain.  The four spectral misfits accept an inclusive
band of FFT indices `freq_band=(k0, k1)`, which can be used for multi-scale
FWI (Bunks et al. 1995).

$D_\mathrm{s}$ is the synthetic spectrum, $D_\mathrm{o}$ the observed one,
and $\delta\theta = \arg D_\mathrm{s} - \arg D_\mathrm{o}$.

## Definition

| Class | Quantity | Formula | Paper |
|---|---|---|---|
| `FrequencyDomainL2Loss` | Residual at receiver $i$ | $\delta d_i = u_i - d_i$ | Pratt et al. 1998, eq. 7 |
| | Misfit, one frequency | $E = \tfrac12\,\delta\mathbf d^{t}\,\delta\mathbf d^{*}$ | Pratt et al. 1998, eq. 8 |
| `FrequencyPhaseLoss` | Logarithmic phase-only objective | $E = \tfrac12\sum_j(\delta\theta_j)^2$ | Bednar et al. 2007, eq. 17 |
| | Same, summed over frequency | $E = \tfrac12\sum_\omega\sum_j(\theta_{\mathrm{cal},j}+\theta_\mathrm{src}-\theta_{\mathrm{obs},j})^2$ | Bednar et al. 2007, Table 1 |
| `FrequencyAmplitudeLoss` | Amplitude difference | $\tfrac12\sum_{\omega\in\Omega}(\lvert D_\mathrm{s}\rvert-\lvert D_\mathrm{o}\rvert)^2$ | Not checked against the original paper |
| `LogarithmicShinMinLoss` | Logarithmic residual | $\ln(\tilde u/\tilde d) = \ln(g_sA^m/A^f) + i[\theta^m+\theta_s-\theta^f+2\pi(n_m+n_s-n_f)]$ | Shin & Min 2006, eq. 9 |
| | Objective, one frequency | $E = \tfrac12\{[\ln(g_sA^m/A^f)]^2 + [\theta^m+\theta_s-\theta^f]^2\}$ | Shin & Min 2006, eq. 10 |
| `LaplaceL2Loss` | Damped L2 (what the class computes) | $\tfrac12\sum_t\bigl(e^{-st}(d_\mathrm{s}-d_\mathrm{o})\bigr)^2$ | not in Shin & Cha 2008 |
| | Laplace-domain wavefield | $\tilde u(s)=\int_0^\infty u(t)\,e^{-st}\,dt$ | Shin & Cha 2008, eq. 1 |
| | Laplace-domain residual | $\delta r_{ij} = \ln(\tilde u_{ij}/\tilde d_{ij})$ | Shin & Cha 2008, eq. 8 |
| | Laplace-domain objective | $E=\sum_i\sum_j\delta r_{ij}^2$ | Shin & Cha 2008, eq. 9 |

The last three rows are given for comparison; `LaplaceL2Loss` does not
evaluate them.

Related equations: the amplitude-only and phase-only residuals of the
logarithmic objective are Shin & Min (2006), eqs. 23 and 24.  The
conventional phase objective of Bednar et al. (2007) is
$E=\tfrac12\sum_j\{2A_j^2-2A_j^2\cos\delta\theta_j\}$ (eq. 6).  The
Laplace–Fourier objective is $E=\sum\delta r\,\delta r^*$ with complex $s$
(Shin & Cha 2009, eqs. 1, 9, 10).

## Differences from the paper

Common to the four spectral classes:

* The FFT is unnormalised and not multiplied by `dt`, and only non-negative
  frequencies are kept.  The papers treat one frequency at a time from a
  frequency-domain solver.
* `freq_band` holds FFT indices, not Hz.  Frequencies outside the band are
  multiplied by zero; they stay in the output of `reduction="none"` and in
  the denominator of `reduction="mean"`.
* `reduction="mean"` (default) divides the sum by the number of elements;
  the papers use plain sums.
* `mask` is applied as a mute to both data sets before the FFT.  A trace
  that is masked at every sample is left out of the sum and of the mean.
* No source-wavelet terms ($g_s$, $\theta_s$, $\theta_\mathrm{src}$).

`FrequencyDomainL2Loss`

* Eq. 8 of Pratt et al. (1998) summed over the selected frequencies, shots
  and components.  No other change.

`FrequencyPhaseLoss`

* $\delta\theta$ is wrapped to $(-\pi,\pi]$ with `atan2(sin, cos)`.  The
  paper notes that eq. 17 formally needs unwrapped phases and uses the
  phases as obtained.
* `water_level` (default `1e-3`): frequencies where the power of either
  trace is below `water_level**2` times the peak power of the observed trace
  get $\delta\theta = 0$.  The peak is taken over all FFT indices.  The
  paper has no such window; `water_level=0` disables it.
* `amplitude_weight=True` multiplies $\delta\theta$ by
  $\sqrt{\lvert D_\mathrm{o}\rvert^2+\mathrm{eps}}$ divided by its maximum
  over the trace.  This weight is not in the paper and differs from its
  eq. 6.  The default is `False`.
* The phase of an exactly zero spectral value is set to 0 with zero
  gradient.

`FrequencyAmplitudeLoss`

* The formula is not the amplitude-only objective of Shin & Min (2006).
  Theirs is the logarithmic amplitude ratio $\tfrac12[\ln(g_sA^m/A^f)]^2$
  (first term of eq. 10, residual eq. 23), which does not change when both
  data sets are scaled.  The amplitude difference weights each trace by its
  amplitude.
* A conventional amplitude objective is the subject of Pyun, Shin & Bednar
  (2007, part 3 of the series), which is not in the reference library.
* $\lvert D\rvert$ is $\sqrt{\mathrm{Re}^2+\mathrm{Im}^2+\mathrm{eps}}$ with
  `eps=1e-12`.

`LogarithmicShinMinLoss`

* Wrapped $\delta\theta$, so the value is
  $\tfrac12\lvert\mathrm{Ln}(D_\mathrm{s}/D_\mathrm{o})\rvert^2$ with the
  principal logarithm.  Eq. 10 assumes $n_m+n_s=n_f$ in eq. 9; the paper's
  examples use wrapped phases.
* `eps=1e-8` is added to $\lvert D\rvert^2$ before the logarithm.  It is an
  absolute floor: for data with $\lvert D\rvert^2$ comparable to `eps` the
  log-amplitude term is reduced and the value depends on the scaling of the
  data.
* Eq. 10 is for one frequency and one trace; the sum over the band, traces,
  shots and components is added.
* The phase of an exactly zero spectral value is set to 0 with zero
  gradient.

`LaplaceL2Loss`

* Not the objective of Shin & Cha (2008).  No time integration: the damped
  residual is squared sample by sample, whereas eq. 1 integrates over time
  first and gives one number per trace and damping constant.
* No logarithm: the residual is an amplitude difference, whereas eq. 8 is a
  logarithmic ratio.
* The damping enters the misfit as $e^{-2st}$.
* A factor 1/2 is included; eq. 9 has none.
* Defaults `s=1.0`, `dt=1.0`.  With `dt=1.0` the time axis is the sample
  index, so sample $n$ has weight $e^{-2sn}$; pass the sampling interval in
  seconds.  Shin & Cha (2008) report 2 as the lowest usable damping constant
  and use 2 to 20 in their salt-model example.
* `s` is real.  The Laplace–Fourier objective of Shin & Cha (2009) is not
  implemented.
* The misfit is sample-wise, so `mask` excludes samples from the sum and
  from the mean (no mute).

## Properties

* $\lvert D(\omega)\rvert$ does not change under a time shift of the trace,
  so `FrequencyAmplitudeLoss` is insensitive to pure traveltime errors.
* `FrequencyPhaseLoss` and the phase term of `LogarithmicShinMinLoss` jump
  where $\delta\theta$ crosses $\pm\pi$.
* A larger `s` in `LaplaceL2Loss` gives more weight to early arrivals.

## API

```python
from sweepx.loss import (
    FrequencyDomainL2Loss, FrequencyPhaseLoss, FrequencyAmplitudeLoss,
    LogarithmicShinMinLoss, LaplaceL2Loss,
)

FrequencyDomainL2Loss(freq_band=(5, 30))(syn, obs)
FrequencyPhaseLoss()(syn, obs)                        # Bednar et al. 2007, eq. 17
FrequencyPhaseLoss(amplitude_weight=True)(syn, obs)   # weighted by |D_o| / max|D_o|
FrequencyAmplitudeLoss()(syn, obs)
LogarithmicShinMinLoss()(syn, obs)
LaplaceL2Loss(s=2.0, dt=1e-3)(syn, obs)
```

## Tests

`tests/loss/test_frequency.py` checks:

* `FrequencyDomainL2Loss` matches the explicit `0.5 * sum |rfft(s)-rfft(o)|^2`,
* band restriction $\Omega \subsetneq$ all-frequencies gives a strictly
  smaller misfit,
* all five loss classes give 0 for identical inputs,
* `LogarithmicShinMinLoss` equals `(log_amp)^2 + (wrap dphi)^2` numerically,
* `FrequencyAmplitudeLoss` is essentially invariant to a small time shift,
* the amplitude-weighted phase misfit does not decrease with shift magnitude,
* `LaplaceL2Loss` reproduces the explicit damped-L2 formula,
* gradients flow through all five misfits,
* invalid arguments raise.

`tests/loss/test_match_papers.py` checks that the default
`FrequencyPhaseLoss` equals eq. 17 of Bednar et al. (2007) evaluated by hand.

## References

* Pratt, R. G., Shin, C. & Hicks, G. J. (1998). *Gauss-Newton and full
  Newton methods in frequency-space seismic waveform inversion.*
  **Geophys. J. Int.** 133 (2), 341-362.
  doi:[10.1046/j.1365-246X.1998.00498.x](https://doi.org/10.1046/j.1365-246X.1998.00498.x)
* Shin, C. & Min, D.-J. (2006). *Waveform inversion using a logarithmic
  wavefield.* **Geophysics** 71 (3), R31-R42.
  doi:[10.1190/1.2194523](https://doi.org/10.1190/1.2194523)
* Bednar, J. B., Shin, C. & Pyun, S. (2007). *Comparison of waveform
  inversion, part 2: phase approach.* **Geophys. Prospect.** 55 (4),
  465-475.
  doi:[10.1111/j.1365-2478.2007.00618.x](https://doi.org/10.1111/j.1365-2478.2007.00618.x)
* Shin, C. & Cha, Y. H. (2008). *Waveform inversion in the Laplace
  domain.* **Geophys. J. Int.** 173 (3), 922-931.
  doi:[10.1111/j.1365-246X.2008.03768.x](https://doi.org/10.1111/j.1365-246X.2008.03768.x)
* Shin, C. & Cha, Y. H. (2009). *Waveform inversion in the
  Laplace-Fourier domain.* **Geophys. J. Int.** 177 (3), 1067-1079.
  doi:[10.1111/j.1365-246X.2009.04102.x](https://doi.org/10.1111/j.1365-246X.2009.04102.x)
* Bunks, C., Saleck, F. M., Zaleski, S. & Chavent, G. (1995).
  *Multiscale seismic waveform inversion.* **Geophysics** 60 (5),
  1457-1473.
  doi:[10.1190/1.1443880](https://doi.org/10.1190/1.1443880)
