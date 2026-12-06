# Time-frequency envelope and phase misfit

`TimeFrequencyPhaseLoss` maps each trace to the time-frequency plane with a
Gaussian-windowed Fourier transform and compares amplitudes and phases there,
after Fichtner, Kennett, Igel & Bunge (2008).

## Definition

$G_\mathrm{s}(t,\omega)$ and $G_\mathrm{o}(t,\omega)$ are the transforms of the
synthetic and observed traces, $G = |G|\,e^{i\phi}$.

| Quantity | Formula | Paper |
|---|---|---|
| Gabor transform | $\tilde u(t,\omega) = \frac{1}{\sqrt{2\pi}}\int u(\tau)\,h^*(\tau-t)\,e^{-i\omega\tau}d\tau$, $h(t) = (\pi\sigma^2)^{-1/4}e^{-t^2/2\sigma^2}$ | Fichtner et al. 2008, eq. 1 and the text after it |
| Envelope misfit | $E_e^n = \iint W_e^n\,[\,\lvert\tilde u\rvert - \lvert\tilde u^0\rvert\,]^n\,dt\,d\omega$ | Fichtner et al. 2008, eq. 3a |
| Phase misfit | $E_p^n = \iint W_p^n\,[\phi - \phi^0]^n\,dt\,d\omega$ | Fichtner et al. 2008, eq. 3b |
| Phase difference | phase of $\tilde u\,\tilde u^{0*}$ | Fichtner et al. 2008, eqs. 5-6 |
| Envelope term (code) | $J_\mathrm{env} = \tfrac12\sum_{t,\omega}(\lvert G_\mathrm{s}\rvert - \lvert G_\mathrm{o}\rvert)^2$ | eq. 3a with $n=2$, $W_e=1$ |
| Phase term (code) | $J_\mathrm{phase} = \tfrac12\sum_{t,\omega} w^2\,\lvert e^{i\phi_\mathrm{s}} - e^{i\phi_\mathrm{o}}\rvert^2 = \sum_{t,\omega} w^2(1-\cos\Delta\phi)$ | differs from eq. 3b; form of Yuan et al. 2020, eq. 14 per bin |
| Weight (code) | $w = \lvert G_\mathrm{o}\rvert/\max_{t,\omega}\lvert G_\mathrm{o}\rvert$ | amplitude factor of Kristeková et al. 2009, eq. 14; proportional to $W_p = \lvert\tilde u^0\rvert$ of Fichtner et al. 2008, Section 4.1 |
| Combination (code) | $J = (1-\alpha)\,J_\mathrm{env} + \alpha\,J_\mathrm{phase}$ | not from the cited papers |

## Differences from the paper

* The phase term is not eq. 3b.  $\Delta\phi^2$ is replaced by
  $|e^{i\phi_\mathrm{s}}-e^{i\phi_\mathrm{o}}|^2 = 2(1-\cos\Delta\phi)$.  The
  two agree to second order in $\Delta\phi$.  At $\Delta\phi=\pi$ the term is
  4 instead of $\pi^2$ and its derivative with respect to $\Delta\phi$ is
  zero.
* The transform is a short-time Fourier transform, as in Fichtner et al.
  (2008).  Kristeková et al. (2006, 2009) use a continuous wavelet transform
  with a Morlet wavelet (Kristeková et al. 2009, eqs. 4-6); that transform is
  not implemented.
* `torch.stft` is used with a Gaussian window of `n_fft` samples that is not
  normalised, a frame every `hop_length` samples (default `n_fft // 4`),
  reflect padding at both trace ends and non-negative frequencies only.
* `sigma_samples` is given in samples (default `n_fft / 6`) and does not
  follow the sampling interval or the frequency band.  Fichtner et al. (2008,
  Section 2.2.3) recommend $\sigma$ equal to the dominant period of the data.
* The value is $\tfrac12\sum(\cdot)^2$ over frames and frequencies, without
  $dt\,d\omega$ and without the $n$-th root that turns eqs. 3a-3b into norms.
  The default `reduction="mean"` divides by the number of time-frequency
  points.  The single-valued misfits of Kristeková et al. are normalised by
  the energy of the reference transform; no such normalisation is applied.
* The envelope term has no weight and no normalisation.  It scales with the
  squared data amplitude and the phase term does not depend on amplitude, so
  the balance set by `alpha` depends on the scaling of the data.
* The amplitudes are $\sqrt{|G|^2+\epsilon}$ with an absolute `eps` (default
  `1e-12`).  A bin that is exactly zero contributes a zero unit phasor with
  zero gradient.
* `mask` is applied as a mute to both traces before the transform; traces
  that are masked everywhere are left out of the reduction.
  `reduction="none"` returns `(n_traces, n_fft // 2 + 1, n_frames)`.

## API

```python
from sweepx.loss import TimeFrequencyPhaseLoss
TimeFrequencyPhaseLoss(alpha=0.5, n_fft=128, sigma_samples=20)(syn, obs)
```

`alpha=0` gives the envelope term alone and `alpha=1` the phase term alone.
`n_fft` must not exceed the trace length.  A larger `n_fft` with a larger
`sigma_samples` gives finer frequency resolution and coarser time resolution.

## Tests

`tests/loss/test_tf_phase.py` checks:

* zero for identical signals, for all $\alpha$,
* the loss at $\alpha=0.5$ is the mean of the losses at $\alpha=0$ and
  $\alpha=1$,
* the envelope term is zero for a polarity reversal and the phase term is not,
* growth with shift,
* the phase term per time-frequency point is at most 2,
* gradients flow,
* parameter and shape validation.

## References

* Fichtner, A., Kennett, B. L. N., Igel, H. & Bunge, H.-P. (2008).
  *Theoretical background for continental- and global-scale full-waveform
  inversion in the time-frequency domain.* **Geophys. J. Int.** 175 (2),
  665-685.
  doi:[10.1111/j.1365-246X.2008.03923.x](https://doi.org/10.1111/j.1365-246X.2008.03923.x)
* Kristeková, M., Kristek, J. & Moczo, P. (2009). *Time-frequency misfit
  and goodness-of-fit criteria for quantitative comparison of time
  signals.* **Geophys. J. Int.** 178 (2), 813-825.
  doi:[10.1111/j.1365-246X.2009.04177.x](https://doi.org/10.1111/j.1365-246X.2009.04177.x)
* Kristeková, M., Kristek, J., Moczo, P. & Day, S. M. (2006). *Misfit
  criteria for quantitative comparison of seismograms.* **Bull. Seismol.
  Soc. Am.** 96 (5), 1836-1850.
  doi:[10.1785/0120060012](https://doi.org/10.1785/0120060012)
* Yuan, Y. O., Bozdağ, E., Ciardelli, C., Gao, F. & Simons, F. J. (2020).
  *The exponentiated phase measurement, and objective-function
  hybridization for adjoint waveform tomography.* **Geophys. J. Int.**
  221 (2), 1145-1164.
  doi:[10.1093/gji/ggaa063](https://doi.org/10.1093/gji/ggaa063)
