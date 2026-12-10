# Deconvolution misfit of damped data (Choi–Alkhalifah)

`DampedDeconvolutionLoss` damps both traces exponentially along time, divides
the synthetic spectrum by the observed one in a low band, and penalises the
resulting filter away from zero lag (Choi & Alkhalifah 2018).  The damping
creates low frequencies that carry the kinematics of the early arrivals.

## Definition

| Quantity | Formula | Paper |
|---|---|---|
| Damping | $\hat d(t) = d(t)\,e^{-\alpha t}$ | Choi & Alkhalifah 2018, eq. 1 |
| Spectra | $\tilde d(\omega) = \mathrm{FFT}[\hat d(t)]$, $\tilde u(\omega) = \mathrm{FFT}[\hat u(t)]$ | eq. 2 |
| Filter, $0 \le \omega \le \omega_M$ | $\tilde f(\omega) = \tilde u/\tilde d$ where $\lvert\tilde d\rvert \ge \varepsilon$, $1$ elsewhere | eq. 3 |
| Filter in time | $f(t) = \mathrm{FFT}^{-1}[\tilde f(\omega)]$, sampled at $1/(2\omega_M)$ | eq. 4 |
| Objective | $E = \sum_{\text{shot, receiver}}\tfrac12\int_0^T\{f(t)\,w(t)\}^2\,dt$, $w$ increasing linearly away from $t = 0$ | eq. 5 |
| Adjoint source | $r(t) = \mathrm{FFT}^{-1}\bigl[\mathrm{FFT}[w^2 f]/\tilde d^*\bigr]\,e^{-\alpha t}$ | eq. 7 |

The filter is an impulse at zero lag when the damped traces agree, and
$E = 0$ then.

## Options

| Argument | Default | Meaning |
|---|---|---|
| `alpha` | `4.0` | Damping factor $\alpha$ in 1/s (eq. 1). |
| `f_max` | `3.0` | Upper end $\omega_M$ of the band, in Hz. |
| `epsilon` | `0.1` | Threshold of eq. 3 as a fraction of the largest $\lvert\tilde d\rvert$ in the band of each trace. |
| `dt` | `1.0` | Sampling interval in seconds. |

## Differences from the paper

* $\omega_M$ is given as `f_max` in Hz.  The kept bins are those of the
  `rfft` of the trace with frequency $\le$ `f_max`; with $M$ bins above zero
  the filter has $2M$ samples at $T/(2M) \approx 1/(2f_{\max})$ seconds.  A
  band that keeps no bin above zero frequency raises an error.
* The transforms are circular and the traces are not padded, as in the
  paper.
* $w(t) = \lvert t\rvert$ in seconds; the paper gives no slope.  The integral
  of eq. 5 is a sum over the filter samples.
* $\varepsilon$ is `epsilon` times the largest $\lvert\tilde d\rvert$ in the
  band of each trace.  The paper uses 20 to 30 % early in the inversion and
  lowers it to 10, 5 and 1 % (Discussion).  The threshold depends on the
  observed data only.
* The defaults $\alpha = 4\ \mathrm{s}^{-1}$ and `f_max = 3` Hz are the first
  stage of the paper's Marmousi example; the paper lowers $\alpha$ and raises
  $\omega_M$ in later stages.
* The gradient comes from automatic differentiation.  It equals
  $n_t/(2M)$ times the adjoint source of eq. 7 (zero-padded from $\omega_M$
  to the Nyquist frequency), with the bins below the threshold set to zero
  and the bin at $\omega_M$, the Nyquist bin of the filter, counted once;
  $n_t/(2M)$ comes from the normalisation of the transforms.
* `mask` is applied as a mute to both traces before damping; traces that are
  masked everywhere are left out.  `reduction="mean"` (default) averages
  over traces; eq. 5 sums (`reduction="sum"`).

## Behaviour for a time shift

If the synthetic trace is the observed one delayed by $s$, the damped
synthetic is $e^{-\alpha s}$ times the damped observed trace delayed by $s$,
so the filter of eq. 3 is $e^{-\alpha s}$ times an impulse at lag $s$, up to
the band limit and the threshold.  Eq. 5 does not divide by the energy of the
filter, so $E$ is not symmetric in $s$.  When the synthetic arrives early
($s < 0$), $E$ follows $s^2 e^{-2\alpha s}$ and grows quickly.  When it
arrives late, the factor $e^{-2\alpha s}$ keeps $E$ small, and beyond a
fraction of a second $E$ hardly changes.  On two-event traces (8 and 6 Hz
Ricker wavelets, 4 s at 4 ms) with the defaults, $E$ at $s = -0.5$ s is 220
times $E$ at $s = +0.5$ s and nearly constant for $s > 0.15$ s; with
$\alpha = 2\ \mathrm{s}^{-1}$ and `f_max = 5` the ratio is 37.  The paper
does not discuss this.

## Relation to `DeconvolutionLoss`

[`DeconvolutionLoss`](deconvolution.md) divides with a stabiliser,
$\overline{U_o}U_s/(\lvert U_o\rvert^2 + \epsilon^2)$, over all frequencies and
without damping.  Choi & Alkhalifah (2018, Discussion) prefer the threshold
of eq. 3: with a large stabiliser the stabilised filter does not become an
impulse even when the data agree, while eq. 3 does.

## Figures of the paper

[Deconvolution of exponentially damped data](../examples/damped_deconvolution_choi2018.ipynb)
reproduces Figure 1 of Choi & Alkhalifah (2018), the damped 4 Hz cosine and
its spectrum.  At 0 Hz the spectrum is 0.064 ($\alpha = 4\ \mathrm{s}^{-1}$)
and 0.20 ($\alpha = 8\ \mathrm{s}^{-1}$) of its maximum, against about
0.05 and 0.18 in the paper and 0.049 and 0.178 for the continuous Fourier
transform; the difference is the half sample at $t = 0$ of the discrete
transform at 4 ms.  Figures 2 to 4 and 7 use a Marmousi gather whose source
and record length are not given.  In their place the page uses the direct
wave in a homogeneous medium of 2 km/s (exact 2-D Green's function, data
without the band below 5 Hz).  As in the paper, damping brings energy back
below 5 Hz (cf. Figure 3), and the filter of eq. 3 is an impulse at zero lag
for the right velocity and has energy at other lags for wrong ones (cf.
Figure 7).  The misfit summed over offsets has its minimum at the right
velocity and grows for velocities that are too high.  For velocities that
are too low it stays at about 5 % of its maximum with shallow local minima,
the asymmetry described above.  In this example the $L_2$ misfit of the
damped data has the wider basin; the paper does not make this comparison.
Figures 5 to 14 show inversions of the Marmousi and SEG 2014 models and are
not reproduced.

![L2, damped L2 and damped-deconvolution misfits against the velocity](../examples/figures/damped_deconvolution_choi2018_velocity.png)

## API

```python
from sweepx.loss import DampedDeconvolutionLoss, damped_deconvolution_loss
loss = DampedDeconvolutionLoss(dt=0.004, alpha=4.0, f_max=3.0, epsilon=0.1)
loss(syn, obs)
f, lag = loss.filter(syn, obs)   # filter of eq. 4, one row per trace, lags in s
```

## Tests

`tests/loss/test_paper_eqs_mf.py` checks the value against eqs. 1 to 5 written
out in numpy, the filter against eq. 4, the gradient against eq. 7, the zero
for identical traces, and the error for an empty band.

## References

* Choi, Y. & Alkhalifah, T. (2018). *Time-domain full-waveform inversion of
  exponentially damped wavefield using the deconvolution-based objective
  function.* **Geophysics** 83 (2), R77-R88.
  doi:[10.1190/geo2017-0057.1](https://doi.org/10.1190/geo2017-0057.1)
