# Phase derivative of damped data (Choi–Alkhalifah)

`PhaseDerivativeLoss` damps each trace by $e^{-\alpha t}$, transforms it at a
set of frequencies and compares the derivative of the phase with respect to
angular frequency (DPAF) of the modelled and observed traces (Choi &
Alkhalifah 2013).  With a strong damping only the first arrival is left and
the DPAF is its traveltime; unlike the phase, it does not wrap.

## Definition

| Quantity | Formula | Paper |
|---|---|---|
| Damping | $\bar u(t) = u(t)\,e^{-\alpha t}$ | Choi & Alkhalifah 2013, eq. 1 |
| Spectrum | $\hat u(\omega) = \int_0^\infty \bar u(t)\,e^{i\omega t}\,dt$ | eq. 2 |
| Phase derivative | $\mathrm{DPAF}(\omega) = \mathrm{Im}\bigl[(\partial\hat u/\partial\omega)/\hat u\bigr]$ | eq. 9 |
| Derivative of the spectrum | $\partial\hat u/\partial\omega = \mathcal F[i t\,\bar u(t)]$ | eq. 12 |
| Misfit, one shot and one frequency | $E = \tfrac12\sum_j\bigl[\mathrm{DPAF}(\hat u_j) - \mathrm{DPAF}(\hat d_j)\bigr]^2$ | eq. 13 |

With $T(\omega) = \int t\,\bar u(t)\,e^{i\omega t}dt$,
$\partial\hat u/\partial\omega = iT$ and $\mathrm{DPAF} = \mathrm{Re}(T/\hat u)$,
a weighted mean time of the damped trace.  It is the same for either sign
convention of the transform.  For an impulse at $\tau$ it is $\tau$ at every
frequency and damping factor (eq. 10), and a time shift of a trace adds the
shift to its DPAF.

## Options

| Argument | Meaning |
|---|---|
| `freqs` | frequencies $f$ in cycles per unit of `dt` ($\omega = 2\pi f$), one value or a sequence (required) |
| `damping` | damping factors $\alpha \ge 0$ in 1/(unit of `dt`), one value or a sequence (required) |
| `dt` | sampling interval (required); the DPAF is in its units |
| `tolerance` | a pair whose $\lvert\hat u\rvert$ or $\lvert\hat d\rvert$ does not exceed it is left out (default: the smallest normal double) |

The misfit is summed over every pair of frequency and damping factor.

## Differences from the paper

* The paper computes $\hat u$ with a frequency-domain solver at the complex
  frequency $\omega + i\alpha$ and $\partial\hat u/\partial\omega$ with a
  second solve (eq. 11).  Here both data sets are time-domain traces and
  both are transformed with eq. 12, as the paper does for the observed data.
  The integrals are sums over the samples and stop at the end of the record;
  the sampling interval cancels in the ratio.
* Eq. 13 is for one frequency and one damping factor.  The sum over the
  pairs has the gradient that the paper forms by summing the gradients of
  the single frequencies.
* The paper may replace the observed DPAF by picked first-arrival times for
  noisy data and a strong damping; that is not offered.
* The transforms are computed in double precision whatever the input dtype:
  $e^{-\alpha t}$ for $\alpha$ = 40 s$^{-1}$ and $t$ = 3 s is $10^{-52}$,
  below the range of single precision.  The paper notes the same need.  The
  mask is applied in double precision too, and the value is returned in the
  input dtype.
* The gradient is that of the returned value, from automatic
  differentiation, not the back-propagated residuals of eqs. 18 and 19.
* `reduction="mean"` divides the sum by the number of live traces times the
  number of pairs; the paper sums.  `reduction="none"` returns
  `(ns, len(damping) * len(freqs), nr, nc)`, the damping factor varying
  slowest.
* `mask` is applied as a mute to both data sets before the transform;
  traces that are masked everywhere are left out.

## Properties and limits

* The DPAF of a trace is the DPAF of the wavelet plus that of the Green's
  function, so a wrong wavelet delay shifts every DPAF by the same amount.
* With a strong damping the DPAF is close to the first-arrival time, but not
  equal to it in 2-D: the tail of the 2-D Green's function adds about
  $\alpha/[2(\alpha^2 + \omega^2)]$, 12.5 ms at 0 Hz for 40 s$^{-1}$.  In
  the example below the DPAF at 1 km follows this curve within 0.4 ms.
* With a weak damping the transform needs the whole trace.  The DPAF then
  depends on the record length at low frequencies: in the example, going
  from a 16 s to a 32 s record changes it by 0.24 s (median) at 0.5–1 Hz and
  by several seconds below 0.3 Hz for $10^{-5}$ s$^{-1}$, and not at all
  for 40 s$^{-1}$.  Where $\lvert\hat u\rvert$ is small, the DPAF and its
  gradient take large values.
* The gradient at a sample $t$ before the first arrival $\tau$ grows like
  $e^{\alpha(\tau - t)}$.  For single-precision data it overflows when
  $\alpha(\tau - t)$ exceeds about 80.  A `mask` that mutes the samples
  before the first arrival makes it zero there.
* Cost: two complex matrix products per call, of the number of pairs by the
  number of samples and the number of samples by the number of traces.  The
  value and gradient for 20 pairs, 4000 samples and 851 traces take 39 ms
  on 8 CPU threads, for 1200 pairs, 4000 samples and 301 traces 0.31 s.

## Figures of the paper

[Phase derivative of damped wavefields](../examples/phase_derivative_choi2013.ipynb)
reproduces Figures 2 and 5–8 of Choi & Alkhalifah (2013) with Marmousi2,
since the original Marmousi model is not in `sweep.datasets`.  Marmousi2 has
450 m of water near the shot, so the first arrival at short offsets is the
direct wave (DPAF at 1 km about 0.68 s, against 0.611 s in the paper).  As
in the paper, the DPAF with 40 s$^{-1}$ increases linearly with offset
without wrapping, and with $10^{-5}$ s$^{-1}$ it has stream-like
fluctuations and singular values.  Two differences: below about 0.3 Hz at
$10^{-5}$ s$^{-1}$ the maps have bands from the finite record, and at 1 km
and 40 s$^{-1}$ the DPAF falls by 6 ms between 0 and 6 Hz, as the 2-D
Green's function predicts, while the paper's rises by 3 ms.  The inversions
(Figures 9–16) are not reproduced.

![PVP and DPAF maps for damping factors of 1e-5 and 40 1/s](../examples/figures/phase_derivative_choi2013_maps.png)

![DPAF profiles at 1 km and at 0.5 and 5 Hz](../examples/figures/phase_derivative_choi2013_profiles.png)

![Shot gather and damped gathers](../examples/figures/phase_derivative_choi2013_damping.png)

## API

```python
from sweepx.loss import PhaseDerivativeLoss, phase_derivative_loss
loss = PhaseDerivativeLoss(freqs=[2.0, 4.0], damping=[10.0, 30.0], dt=0.004)
loss(syn, obs)
tau = loss.phase_derivative(obs)   # (ns, len(damping) * len(freqs), nr, nc)
```

## Tests

`tests/loss/test_paper_eqs_phase_derivative.py` checks eq. 9 against a
central difference in $\omega$ and the sign convention, that an impulse
gives its time (eq. 10), that a strong damping keeps the first arrival, that
a time shift moves the DPAF by the shift, eq. 13 summed over the pairs and
the reductions, the overflow before the first arrival in single precision
and the mask that removes it, and the argument checks.
`tests/loss/test_gradient_fd.py` checks the gradient against finite
differences, and `tests/loss/test_mask_and_dead_traces.py` checks masks and
dead traces.

## References

* Choi, Y. & Alkhalifah, T. (2013). *Frequency-domain waveform inversion
  using the phase derivative.* **Geophys. J. Int.** 195 (3), 1904-1916.
  doi:[10.1093/gji/ggt351](https://doi.org/10.1093/gji/ggt351)
