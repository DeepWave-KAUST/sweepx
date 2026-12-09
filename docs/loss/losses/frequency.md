# Frequency- and Laplace-domain misfits

Four misfits act on the temporal Fourier transform
$D(\omega_k) = \sum_t d(t)\,e^{-i\omega_k t}$ of each trace (unnormalised
one-sided FFT, `torch.fft.rfft`).  `LaplaceLogLoss` acts on the Laplace
transform of each trace, and `DampedL2Loss` on exponentially damped traces
in the time domain.  The four spectral misfits accept an inclusive
band of FFT indices `freq_band=(k0, k1)`, which can be used for multi-scale
FWI (Bunks et al. 1995).

$D_\mathrm{s}$ is the synthetic spectrum, $D_\mathrm{o}$ the observed one,
and $\delta\theta = \arg D_\mathrm{s} - \arg D_\mathrm{o}$.

## Definition

| Class | Quantity | Formula | Paper |
|---|---|---|---|
| `FrequencyDomainL2Loss` | Residual at receiver $i$ | $\delta d_i = u_i - d_i$ | Pratt et al. 1998, eq. 7 |
| | Misfit, one frequency | $E = \tfrac12\,\delta\mathbf d^{t}\,\delta\mathbf d^{*}$ | Pratt et al. 1998, eq. 8 |
| `FrequencyDomainL2Loss(alpha=...)` | Weighted spectral misfit (ω-FWI) | $E = \tfrac12(\hat d_\mathrm s - \hat d_\mathrm o)^{H} W_\alpha(\hat d_\mathrm s - \hat d_\mathrm o)$, $W_\alpha = \operatorname{diag}(\lvert\omega\rvert^\alpha)$ | Izzatullah & Alkhalifah 2022, eqs. 2 and 5 |
| `FrequencyPhaseLoss` | Logarithmic phase-only objective | $E = \tfrac12\sum_j(\delta\theta_j)^2$ | Bednar et al. 2007, eq. 17 |
| | Same, summed over frequency | $E = \tfrac12\sum_\omega\sum_j(\theta_{\mathrm{cal},j}+\theta_\mathrm{src}-\theta_{\mathrm{obs},j})^2$ | Bednar et al. 2007, Table 1 |
| `FrequencyAmplitudeLoss` | Amplitude difference | $\tfrac12\sum_{\omega\in\Omega}(\lvert D_\mathrm{s}\rvert-\lvert D_\mathrm{o}\rvert)^2$ | Not checked against the original paper |
| `LogarithmicShinMinLoss` | Logarithmic residual | $\ln(\tilde u/\tilde d) = \ln(g_sA^m/A^f) + i[\theta^m+\theta_s-\theta^f+2\pi(n_m+n_s-n_f)]$ | Shin & Min 2006, eq. 9 |
| | Objective, one frequency | $E = \tfrac12\{[\ln(g_sA^m/A^f)]^2 + [\theta^m+\theta_s-\theta^f]^2\}$ | Shin & Min 2006, eq. 10 |
| | `terms="amplitude"` | $\tfrac12[\ln(g_sA^m/A^f)]^2$ | first term of eq. 10; residual of Shin & Min 2006, eq. 23 |
| | `terms="phase"` | $\tfrac12[\theta^m+\theta_s-\theta^f]^2$ | second term of eq. 10; residual of Shin & Min 2006, eq. 24 |
| `LaplaceLogLoss` | Laplace-domain wavefield | $\tilde u(s)=\int_0^\infty u(t)\,e^{-st}\,dt$ | Shin & Cha 2008, eq. 1 |
| | Residual | $\delta r_{ij} = \ln\tilde u_{ij}-\ln\tilde d_{ij} = \ln(\tilde u_{ij}/\tilde d_{ij})$ | Shin & Cha 2008, eq. 8 |
| | Objective, one damping constant | $E=\sum_i\sum_j\delta r_{ij}^2$ | Shin & Cha 2008, eq. 9 |
| | Wavefield, complex $s=\sigma+i\omega$ | $\tilde u(s)=\int_0^\infty u(t)\,e^{-i\omega t}e^{-\sigma t}\,dt$ | Shin & Cha 2009, eq. 1 |
| | Complex residual | $\delta r = \ln(\tilde u/\tilde d)$ | Shin & Cha 2009, eq. 9 |
| | Objective | $E=\sum\delta r\,\delta r^*$ | Shin & Cha 2009, eq. 10 |
| `DampedL2Loss` | Damped L2 | $\tfrac12\sum_t\bigl(e^{-st}(d_\mathrm{s}-d_\mathrm{o})\bigr)^2$ | Not checked against the original paper |

`LaplaceL2Loss` is a deprecated alias of `DampedL2Loss`; creating it emits
a `DeprecationWarning`.

The conventional phase objective of Bednar et al. (2007) is
$E=\tfrac12\sum_j\{2A_j^2-2A_j^2\cos\delta\theta_j\}$ (eq. 6).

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
* With `alpha` (default 0, no weight) each frequency is weighted by
  $\lvert\omega\rvert^\alpha$, $\omega = 2\pi k/(n_t\,\Delta t)$ with
  `dt` (default 1; only with `alpha != 0`).  Izzatullah & Alkhalifah (2022)
  sum over the full DFT, here over the non-negative frequencies.  They do
  not say how the zero frequency is weighted for $\alpha < 0$; here its
  weight is zero.  $\alpha < 0$ boosts the low frequencies; the paper uses
  $\alpha = -2$.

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

* The formula is not the amplitude-only objective of Shin & Min (2006);
  that one is `LogarithmicShinMinLoss(terms="amplitude")`.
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

`LaplaceLogLoss`

* Eq. 1 is evaluated from the recorded samples $t_n = n\,\mathrm{dt}$ with
  the trapezoidal rule (the paper: "a numerical integration scheme such as
  a trapezoidal integration technique"), or with
  `quadrature="rectangle"` as $\mathrm{dt}\sum_n u(t_n)e^{-st_n}$.  The
  integral stops at the end of the record.  In the paper only the observed
  data are transformed numerically; the modelled wavefield comes from a
  Laplace-domain solver.
* Sign.  The paper does not discuss the sign of $\tilde u$.  The residual is
  evaluated as $\ln\lvert\tilde u\rvert-\ln\lvert\tilde d\rvert$ when
  $\tilde u$ and $\tilde d$ have the same sign.  A pair with opposite signs
  has no real logarithm: it raises `ValueError` by default and is left out
  with `opposite_sign="exclude"`.
* Small values.  The paper includes a wavefield only when it is greater than
  a tolerance ($10^{-35}$ single, $10^{-70}$ double precision).  Here a pair
  is used when $\lvert\tilde u\rvert$ and $\lvert\tilde d\rvert$ both exceed
  `tolerance` (same defaults); otherwise it has zero value and zero
  gradient.  Nothing is clamped.
* `s` defaults to 2, 3, ..., 20 s$^{-1}$, the 19 constants of the salt-model
  example (Shin & Cha 2008); `dt` has no default.
* Eq. 9 is for one damping constant; the sum over `s` is added.
* For complex `s` the phase difference is wrapped to $(-\pi,\pi]$ (principal
  logarithm); Shin & Cha (2009) do not state the branch.
* No source-wavelet estimation.
* `reduction="mean"` divides by (traces) × (damping constants), counting
  excluded pairs; `reduction="none"` returns `(ns, len(s), nr, nc)`.
* `mask` is a mute applied before the transform.

`DampedL2Loss`

* Not the objective of Shin & Cha (2008).  No time integration: the damped
  residual is squared sample by sample, whereas eq. 1 integrates over time
  first and gives one number per trace and damping constant.
* No logarithm: the residual is an amplitude difference, whereas eq. 8 is a
  logarithmic ratio.
* The damping enters the misfit as $e^{-2st}$.
* A factor 1/2 is included; eq. 9 has none.
* `s` and `dt` have no defaults.  The alias `LaplaceL2Loss` keeps `s=1.0`,
  `dt=1.0`; with `dt=1.0` the time axis is the sample index, so sample $n$
  has weight $e^{-2sn}$ and only the first few samples count.
* The misfit is sample-wise, so `mask` excludes samples from the sum and
  from the mean (no mute).

## Properties

* $\lvert D(\omega)\rvert$ does not change under a time shift of the trace,
  so `FrequencyAmplitudeLoss` is insensitive to pure traveltime errors.
* `FrequencyPhaseLoss` and the phase term of `LogarithmicShinMinLoss` jump
  where $\delta\theta$ crosses $\pm\pi$.
* A larger `s` in `DampedL2Loss` and `LaplaceLogLoss` gives more weight to
  early arrivals.
* `LaplaceLogLoss`, real `s`: a delay $\tau$ and a gain $a$ of the whole
  trace give $\ln(\tilde u/\tilde d)=\ln a - s\tau$, so the value is
  $(\ln a - s\tau)^2$ per damping constant: quadratic in the shift with no
  side minima, and unchanged when both data sets are scaled.
* Sign of $\tilde u$.  For $u=g*w$, $\tilde u(s)=\tilde g(s)\tilde w(s)$.
  The Laplace-domain acoustic Green's function is positive, so every trace
  has the sign of $\tilde w(s)$.  A Ricker wavelet has $\tilde w(s)<0$ for
  all $s>0$: the transformed traces are negative and the ratio is positive.
  Opposite signs appear when a wavelet is cut by the start or the end of
  the record, when the two data sets have different polarity, or with noise
  before the first arrival.
* Conditioning.  For a Ricker wavelet of peak frequency $f$,
  $\lvert\tilde u\rvert/\int\lvert u\rvert e^{-st}dt\approx
  s^2/(2\pi^2f^2)$ for small $s$ (0.004 at $s=2$, $f=7$ Hz): the transform
  is a small difference of large lobes, and noise before the first arrival
  is amplified.  Shin & Cha (2008) mute the field data before the first
  arrival; use `mask` for that.

## Figures of the papers

[Adjoint source and gradient of the frequency-domain L2 misfit](../examples/frequency_l2_pratt1998.ipynb) reproduces Figures 3(e, f) and 4 of Pratt et al. (1998) for their point-diffractor model, and draws the model and the acquisition. As in the paper, the partial derivative seismogram is a diffraction hyperbola, the adjoint source has the opposite polarity, and the first-iteration update is largest at the anomaly. The paper's figures imply different depths of the receivers and of the anomaly; the nearest nodes are used here, and the moveout is close to the paper's.

![First-iteration velocity update for a point diffractor](../examples/figures/frequency_l2_pratt1998_gradient.png)

[Laplace-domain transforms and logarithmic misfits](../examples/laplace_shin2008_2009.ipynb) reproduces Figures 1 and 2 of Shin & Cha (2009) with `LaplaceLogLoss.transform`, and Figures 1, 4 and 5d of Shin & Cha (2008) on a small salt model. As in the paper, the Laplace-domain objective has a single minimum at the true salt velocity, while the 7.5 Hz logarithmic objective has local minima. The paper does not define the dominant frequency of its wavelet; a peak frequency of 7 Hz is used here, and the conclusions do not depend on it.

![Logarithmic frequency-domain and Laplace-domain objectives against salt velocity](../examples/figures/laplace_shin2008_2009_objective.png)

[Frequency-weighted L2 misfit of a shifted wavelet](../examples/frequency_weight_izzatullah2022.ipynb) computes Figure 1 of Izzatullah & Alkhalifah (2022), the misfit of a shifted Ricker wavelet for five values of $\alpha$, with `FrequencyDomainL2Loss(alpha=...)`. It does not match the paper. The curve for $\alpha = 0$, the plain L2 misfit, rises above its value at large shifts before it levels off, as the L2 misfit of a wavelet must, while the paper's curve rises monotonically. A negative $\alpha$ widens the basin only a little here, much less than in the paper. The cause is not known.

![Frequency-weighted L2 misfit against time shift for five exponents](../examples/figures/frequency_weight_izzatullah2022_shift.png)

No figure of Shin & Min (2006) or Bednar et al. (2007) is reproduced: their figures show inversions of the Marmousi model and of field data. Bunks et al. (1995) is not in the reference library.

## API

```python
from sweepx.loss import (
    FrequencyDomainL2Loss, FrequencyPhaseLoss, FrequencyAmplitudeLoss,
    LogarithmicShinMinLoss, LaplaceLogLoss, DampedL2Loss,
)

FrequencyDomainL2Loss(freq_band=(5, 30))(syn, obs)
FrequencyDomainL2Loss(alpha=-2.0, dt=1e-3)(syn, obs)  # Izzatullah & Alkhalifah 2022
FrequencyPhaseLoss()(syn, obs)                        # Bednar et al. 2007, eq. 17
FrequencyPhaseLoss(amplitude_weight=True)(syn, obs)   # weighted by |D_o| / max|D_o|
FrequencyAmplitudeLoss()(syn, obs)
LogarithmicShinMinLoss()(syn, obs)
LogarithmicShinMinLoss(terms="amplitude")(syn, obs)   # Shin & Min 2006, amplitude only
LaplaceLogLoss(dt=1e-3)(syn, obs)                     # Shin & Cha 2008, s = 2..20
LaplaceLogLoss([4.0, 8.0, 16.0], dt=1e-3)(syn, obs)
LaplaceLogLoss([3 + 12.6j], dt=1e-3)(syn, obs)        # Shin & Cha 2009, sigma + i omega
DampedL2Loss(s=2.0, dt=1e-3)(syn, obs)                # time-domain damped L2
```

## Tests

`tests/loss/test_frequency.py` checks:

* `FrequencyDomainL2Loss` matches the explicit `0.5 * sum |rfft(s)-rfft(o)|^2`,
* band restriction $\Omega \subsetneq$ all-frequencies gives a strictly
  smaller misfit,
* all loss classes give 0 for identical inputs,
* `LogarithmicShinMinLoss` equals `(log_amp)^2 + (wrap dphi)^2` numerically,
* `FrequencyAmplitudeLoss` is essentially invariant to a small time shift,
* the amplitude-weighted phase misfit does not decrease with shift magnitude,
* `DampedL2Loss` reproduces the explicit damped-L2 formula and
  `LaplaceL2Loss` warns and gives the same value,
* `LaplaceLogLoss` gives $(\ln a - s\tau)^2$ for a delayed and scaled
  trace, does not change under a common scaling, raises (or excludes) pairs
  of opposite sign, leaves out pairs below the tolerance and has a finite
  float32 gradient under strong damping,
* gradients flow through all misfits,
* invalid arguments raise.

`tests/loss/test_paper_eqs_freq.py` evaluates Shin & Cha (2008), eqs. 1, 8,
9 (value, per-pair values and gradient, both quadrature rules) and Shin &
Cha (2009), eqs. 1, 9, 10 by hand in numpy and compares with
`LaplaceLogLoss`.

`tests/loss/test_match_papers.py` checks that the default
`FrequencyPhaseLoss` equals eq. 17 of Bednar et al. (2007) evaluated by hand.

`tests/loss/test_paper_eqs_options.py` checks `FrequencyDomainL2Loss(alpha=...)`
against eqs. 2 and 5 of Izzatullah & Alkhalifah (2022) in numpy, and that
`alpha=0` gives the default bit for bit.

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
* Pyun, S., Shin, C. & Bednar, J. B. (2007). *Comparison of waveform
  inversion, part 3: amplitude approach.* **Geophys. Prospect.** 55 (4),
  477-485.
  doi:[10.1111/j.1365-2478.2007.00619.x](https://doi.org/10.1111/j.1365-2478.2007.00619.x)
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
* Izzatullah, M. & Alkhalifah, T. (2022). *ω-FWI: Robust full-waveform
  inversion with Fourier-based metric.* arXiv:[2205.09234](https://arxiv.org/abs/2205.09234)
