# Optimal Transport of the Matching Filter (OTMF)

`OTMFLoss` normalises the matching filter between the synthetic and the
observed trace to a distribution over lag and returns its moment about zero
lag, i.e. its Wasserstein distance to an exact delta at zero lag. It follows
the construction of Sun & Alkhalifah (2019b) but does not evaluate their
eq. 11 with a band-limited or Gaussian target; see the differences below.

## Definition

| Quantity | Formula | Paper |
|---|---|---|
| Matching filter | $d * w = p$ | Sun & Alkhalifah 2019b, eq. 7 |
| Its solution | $w = \mathcal F^{-1}\!\left[\dfrac{\mathcal F[p]\,\overline{\mathcal F[d]}}{\mathcal F[d]\,\overline{\mathcal F[d]}+\epsilon}\right]$ | eq. 8 |
| Filter distribution | $\tilde w = w^2/\lVert w\rVert_2^2$ | eq. 10 |
| OTMF objective | $J_\mathrm{OTMF} = W_2^2(\tilde w,\delta) = \dfrac{\int_0^1 \lvert t-\Delta^{-1}(\tilde W(t))\rvert^2\,w^2(t)\,dt}{\lVert w\rVert_2^2}$ | eq. 11 |
| Cumulative distributions $\Delta$, $\tilde W$ | $\Delta = \int_0^t\delta(t'-0.5)\,dt'$, $\tilde W = \int_0^t\tilde w(t')\,dt'$ | eq. 12 |
| Band-limited target (not used here) | $\delta_\mathrm{appro} = \mathcal F^{-1}\!\left[\dfrac{\lvert\mathcal F[d]\rvert^2}{\lvert\mathcal F[d]\rvert^2+\epsilon}\right]$ | eq. 13 |
| Exact-delta case, called AWI in the paper | $J_\mathrm{AWI} = \int_0^1 (t-0.5)^2\,\tilde w(t)\,dt$ | eqs. 19–20 |

$d$ is the measured and $p$ the predicted trace; the lag interval $[-T,T]$ is
mapped to $[0,1]$ in the paper.

The code evaluates, per trace,

$$
W(\omega) = \frac{\overline{S}\,O}{|S|^2+\epsilon\max_\omega|S|^2},\qquad
\hat w = \frac{g(w)}{\sum_\tau g(w)},\qquad
J = \sum_\tau \tau^2\,\hat w(\tau)\ \ (\texttt{order=2}),\quad
J = \sum_\tau |\tau|\,\hat w(\tau)\ \ (\texttt{order=1}),
$$

with $S$, $O$ the spectra of the synthetic and observed traces, $g$ the
`positive` transform (`"square"` by default, eq. 10) and $\tau$ the lag in
seconds.

## Differences from the paper

* The target is the exact delta, so the distance is a moment of $\hat w$; no
  cumulative distribution or quantile function is computed. With `order=2`
  and `positive="square"` this is eq. 20, not eq. 11 with the Gaussian or
  band-limited target of eq. 13, and the value is twice that of `AWILoss`
  with the same `dt` and `epsilon`. Identical traces give a small positive
  value; eq. 11 with the target of eq. 13 gives zero.
* The filter maps the synthetic onto the observed trace (divided by the
  synthetic spectrum). Eqs. 7–8 map the measured onto the predicted data
  (divided by the measured spectrum).
* The stabiliser is `epsilon` times the peak of $|S|^2$ of each trace, with
  default `epsilon=1e-4`; it depends on the synthetic and is differentiated.
  The paper uses 10 % of the peak of $|\mathcal F[d]|^2$ (text after eq. 8).
* $\tau$ is in seconds over `-nt, ..., nt - 1` samples and is not mapped to
  $[0,1]$; for `order=2` the value is $(2\,nt\,dt)^2$ times that on the unit
  interval. The spectral division is circular on traces zero-padded to
  `2 * nt` samples.
* `order=1` (first absolute moment) is not in the paper. Adaptive traveltime
  inversion (Sun & Alkhalifah 2019a, eq. 12) uses the square of the mean lag
  $\int t\,w^2dt/\lVert w\rVert_2^2$; it is not implemented.
* The paper squares the filter (eq. 10) and mentions the envelope and
  exponential encoding as alternatives. `positive="abs"` and `"linear"` are
  not in the paper; the envelope is not available. For `"linear"` with
  `c=None` the shift is the largest $|w|$ of the whole batch plus `1e-6` and
  is differentiated. `"exp"` is applied to the unscaled filter, so the result
  depends on the filter amplitude.
* `reduction="mean"` (default) averages the per-trace values.
* `mask` is applied as a mute to both traces before the filter is computed;
  traces that are masked everywhere are left out.
* The stereo regulariser of Sun & Alkhalifah (2019c) is not implemented.

Equation numbers follow the KAUST repository post-prints of Sun & Alkhalifah
(2019a, 2019b).

## Behaviour for a time shift

For a pure time shift $\Delta t$ the filter is a band-limited impulse at lag
$\Delta t$ and, with `order=2`,

$$
J \approx (\Delta t)^2 + J(\text{identical traces}),
$$

so $J$ grows monotonically with $|\Delta t|$ over a range where the L2 misfit
oscillates. With `positive="square"` or `"abs"` $J$ does not change when
either trace is multiplied by a positive constant.

## API

```python
from sweepx.loss import OTMFLoss, otmf_loss
OTMFLoss(dt=1e-3, epsilon=1e-4, positive="square", order=2)(syn, obs)
```

## Tests

`tests/loss/test_otmf.py` checks:

* a small non-negative value for identical inputs,
* amplitude invariance under positive rescaling of either input,
* monotone growth with shift,
* monotone growth over a shift range where L2 is not monotone,
* `order=2`: growth above the identical-trace value matches $(\Delta t)^2$
  to 15 %,
* `order=1`: monotone growth,
* finite gradients,
* parameter validation,
* the functional alias `otmf_loss`.

## References

* Sun, B. & Alkhalifah, T. (2019a). *Adaptive traveltime inversion.*
  **Geophysics** 84 (4), U13-U29.
  doi:[10.1190/geo2018-0595.1](https://doi.org/10.1190/geo2018-0595.1)
* Sun, B. & Alkhalifah, T. (2019b). *The application of an optimal
  transport to a preconditioned data matching function for robust
  waveform inversion.* **Geophysics** 84 (6), R923-R945.
  doi:[10.1190/geo2018-0413.1](https://doi.org/10.1190/geo2018-0413.1)
* Sun, B. & Alkhalifah, T. (2019c). *Stereo optimal transport of the
  matching filter.* SEG Tech. Progr. Expanded Abstracts, pp. 1505-1509.
  doi:[10.1190/segam2019-3199662.1](https://doi.org/10.1190/segam2019-3199662.1)
* Warner, M. & Guasch, L. (2016). *Adaptive waveform inversion: Theory.*
  **Geophysics** 81 (6), R429-R445.
  doi:[10.1190/geo2015-0387.1](https://doi.org/10.1190/geo2015-0387.1)
