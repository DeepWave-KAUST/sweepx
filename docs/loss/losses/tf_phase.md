# Time-frequency envelope and phase misfit

`TimeFrequencyPhaseLoss` maps each trace to the time-frequency plane with a
Gaussian-windowed Fourier transform and compares amplitudes and phases there.
It is the misfit of Fichtner, Kennett, Igel & Bunge (2008).

## Definition

$G_\mathrm{s}(t,\omega)$ and $G_\mathrm{o}(t,\omega)$ are the transforms of the
synthetic and observed traces, $G = |G|\,e^{i\phi}$.

| Quantity | Formula | Paper |
|---|---|---|
| Gabor transform | $\tilde u(t,\omega) = \frac{1}{\sqrt{2\pi}}\int u(\tau)\,h^*(\tau-t)\,e^{-i\omega\tau}d\tau$, $h(t) = (\pi\sigma^2)^{-1/4}e^{-t^2/2\sigma^2}$ | Fichtner et al. 2008, eq. 1 and Section 2.2.3 (the text after eq. 1 prints $(\pi\sigma)^{-1/4}$) |
| Envelope misfit | $E_e^n = \iint W_e^n\,[\,\lvert\tilde u\rvert - \lvert\tilde u^0\rvert\,]^n\,dt\,d\omega$ | Fichtner et al. 2008, eq. 3a |
| Phase misfit | $E_p^n = \iint W_p^n\,[\phi - \phi^0]^n\,dt\,d\omega$ | Fichtner et al. 2008, eq. 3b |
| Phase difference | $\Delta\phi = -i\,\mathrm{Ln}\,\dfrac{\tilde u\,\tilde u^{0*}}{\lvert\tilde u\,\tilde u^{0*}\rvert}\in(-\pi,\pi]$ | Fichtner et al. 2008, eqs. 5-6 |
| Phase weight | $W_p = \dfrac{\log(1+\lvert\tilde u^0\rvert)}{\max_{\omega,t}\log(1+\lvert\tilde u^0\rvert)}$ | Fichtner et al. 2008, eq. 12 (used in Section 2.2.4) |
| Envelope term (code) | $J_\mathrm{env} = \tfrac12\sum_{t,\omega}(\lvert G_\mathrm{s}\rvert - \lvert G_\mathrm{o}\rvert)^2$ | eq. 3a with $n=2$, $W_e=1$ |
| Phase term (code, default) | $J_\mathrm{phase} = \tfrac12\sum_{t,\omega}(W_p\,\Delta\phi)^2$ | eq. 3b with $n=2$, eqs. 5-6, eq. 12 |
| Phase term, `phase_measure="cosine"` | $\tfrac12\sum_{t,\omega} W_p^2\,\lvert e^{i\phi_\mathrm{s}} - e^{i\phi_\mathrm{o}}\rvert^2 = \sum_{t,\omega} W_p^2(1-\cos\Delta\phi)$ | not eq. 3b; form of Yuan et al. 2020, eq. 14 per point |
| Weight, `weight="amplitude"` | $W_p = \lvert G_\mathrm{o}\rvert/\max_{t,\omega}\lvert G_\mathrm{o}\rvert$ | $W_p = \lvert\tilde u\rvert$ of Fichtner et al. 2008, Section 2.2.2, over its maximum; amplitude factor of Kristeková et al. 2009, eq. 14 |
| Combination (code) | $J = (1-\alpha)\,J_\mathrm{env} + \alpha\,J_\mathrm{phase}$ | not from the cited papers |

## Options

| Argument | Values | Meaning |
|---|---|---|
| `phase_measure` | `"difference"` (default), `"cosine"` | $\Delta\phi^2$ of eq. 3b, or $2(1-\cos\Delta\phi)$ |
| `weight` | `"log"` (default), `"amplitude"` | eq. 12, or $\lvert G_\mathrm{o}\rvert/\max\lvert G_\mathrm{o}\rvert$ |
| `sigma`, `dt` | seconds | width of the Gaussian window; `sigma` needs `dt` |
| `sigma_samples` | samples | width of the window in samples (default `n_fft / 6` when `sigma` is not given) |
| `transform_scale` | `"eq1"` (default), `"none"` | with or without the constants of eq. 1 |

With `phase_measure="cosine"`, `weight="amplitude"` and
`transform_scale="none"`, the phase term is
$J_\mathrm{phase} = \sum w^2(1-\cos\Delta\phi)$ on the plain windowed sum.
The loss equals this sum with `alpha=1.0` and `reduction="sum"`; with the
defaults `alpha=0.5` and `reduction="mean"` it is
$\tfrac12\,\mathrm{mean}(J_\mathrm{env}) + \tfrac12\,\mathrm{mean}(J_\mathrm{phase})$ over the points.

Fichtner et al. (2008, Section 2.2.3) recommend $\sigma$ equal to the dominant
period of the data.  The dominant period is not estimated from the data; pass
it:

```python
from sweepx.loss import TimeFrequencyPhaseLoss
# 8 Hz data sampled at 4 ms: sigma = 0.125 s = 31 samples, n_fft >= 4 sigma
loss = TimeFrequencyPhaseLoss(alpha=1.0, sigma=0.125, dt=0.004, n_fft=128)
value = loss(syn, obs)
```

`alpha=0` gives the envelope term alone and `alpha=1` the phase term alone.
`n_fft` must not exceed the trace length and must be at least four times the
window width in samples.

## Differences from the paper

* The value is $\tfrac12\sum(\cdot)^2$ over frames and frequencies, without
  $dt\,d\omega$ and without the square root that turns eqs. 3a-3b into norms.
  The default `reduction="mean"` divides by the number of time-frequency
  points.
* The transform is discrete: `torch.stft` with a Gaussian window cut to
  `n_fft` samples, a frame every `hop_length` samples (default `n_fft // 4`;
  the paper integrates over all $t$), reflect padding at both trace ends, and
  the `n_fft // 2 + 1` non-negative frequencies up to Nyquist (the paper
  integrates over all $\omega$).  The phase reference of each frame is the
  frame start, which leaves $\Delta\phi$ and the moduli unchanged.
* `transform_scale="eq1"` multiplies the discrete sum by
  $\Delta t\,(\pi\sigma^2)^{-1/4}/\sqrt{2\pi}$.  Without `dt` the time unit is
  one sample.  The weight of eq. 12 depends on the absolute size of
  $|\tilde u^0|$, hence on the units of the data and of time: for
  $|\tilde u^0|\ll1$ it tends to $|\tilde u^0|/\max|\tilde u^0|$ and for
  $|\tilde u^0|\gg1$ it flattens and gives weight to points with little
  signal.  The paper does not say how the data are scaled before eq. 12 is
  applied.
* $W_p$ is computed from the observed data, per trace.  The derivative of
  $\Delta\phi$ with respect to the synthetic grows as $1/|G_\mathrm{s}|$, and
  a weight built from the observed data does not bound it where the synthetic
  is much weaker than the observed data.  No floor is applied.
* The wrapped phase difference is discontinuous at $\Delta\phi=\pm\pi$ (a
  cycle skip; Fichtner et al. 2008, Sections 2.2.1 and 2.2.4).
  $(W_p\Delta\phi)^2$ is continuous there with a kink: its derivative changes
  sign.  For a time shift $\tau$ of a whole trace, $\Delta\phi=-\omega\tau$,
  so the point at frequency $\omega$ reaches the kink at
  $\tau=\pi/\omega$, the high frequencies first.
* A time-frequency point where $G_\mathrm{s}$ or $G_\mathrm{o}$ is zero or
  below the smallest normal floating-point number gets $\Delta\phi=0$ and zero
  gradient.
* The envelope term has no weight and no normalisation.  It scales with the
  squared data amplitude and with the constants of eq. 1, so the balance set
  by `alpha` depends on the scaling of the data, on `dt` and on
  `transform_scale`.
* `eps` (absolute, default `1e-12`) enters the envelope term, whose amplitudes
  are $\sqrt{|G|^2+\epsilon}$, and, with `phase_measure="cosine"`, the unit
  phasors and the weight.  It does not enter the phase term with
  `phase_measure="difference"`.
* Kristeková et al. (2006, 2009) define the same phase difference on a
  continuous wavelet transform with a Morlet wavelet (Kristeková et al. 2009,
  eqs. 4-6, 10) and normalise the single-valued misfits by the energy of the
  reference transform.  Neither is implemented.
* `mask` is applied as a mute to both traces before the transform; traces
  that are masked everywhere are left out of the reduction.
  `reduction="none"` returns `(n_traces, n_fft // 2 + 1, n_frames)`.

## Figures of the paper

[Weighted phase difference in the time-frequency plane](../examples/tf_phase_fichtner2008.ipynb) computes Figures 1 and 2 of Fichtner et al. (2008). As in the paper, the weighted phase difference of the two dispersed wave trains shows a phase advance at low frequencies, a phase delay at high frequencies and a cycle skip near 620 s and 0.09 Hz. These features need the upper limit $2\pi/10$ of the integral of eq. 13; the printed $2\pi/15$ is probably a typo. The amplitudes of the signals differ from the paper's, which does not give their scaling; the sign of the paper's Figure 2 is opposite to that of its Figure 1 and of eqs. 5 and 6, probably a mistake in the figure; and the constant $(\pi\sigma)^{-1/4}$ after eq. 1 is probably a typo for $(\pi\sigma^2)^{-1/4}$.

![Weighted phase difference of the two wave trains of Fichtner et al. (2008), eq. 13](../examples/figures/tf_phase_fichtner2008_weighted_phase.png)

## Tests

`tests/loss/test_paper_eqs_phase.py` evaluates eq. 1 by quadrature in numpy
and checks eq. 3a, eq. 3b with the weight of eq. 12 and with
$W_p=|\tilde u^0|/\max|\tilde u^0|$, the window with `sigma` in seconds, and
the cosine option (relative tolerance $10^{-10}$).
`tests/loss/test_tf_phase.py` checks zero for identical signals, the bounds
per time-frequency point, the cosine option against its formula, traces with
silent parts, dead and masked traces, the directional derivative against
finite differences, and argument validation.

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
