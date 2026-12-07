# Optimal Transport of the Matching Filter (OTMF)

`OTMFLoss` turns the matching filter between the observed and the synthetic
trace into a probability distribution and measures its Wasserstein distance
to a band-limited delta at zero lag (Sun & Alkhalifah 2019b).

## Definition

| Quantity | Formula | Paper |
|---|---|---|
| Matching filter | $d * w = p$ | Sun & Alkhalifah 2019b, eq. 7 |
| Its solution | $w = \mathcal F^{-1}\!\left[\dfrac{\mathcal F[p]\,\overline{\mathcal F[d]}}{\lvert\mathcal F[d]\rvert^2 + \epsilon}\right]$, $\epsilon$ = 10 % of $\max\lvert\mathcal F[d]\rvert^2$ | eq. 8 and the text after it |
| Filter distribution | $\tilde w = w^2/\lVert w\rVert_2^2$ | eq. 10 |
| Misfit | $J = W_2^2(\tilde w,\delta) = \dfrac{\int_0^1 \lvert t - \Delta^{-1}(\tilde W(t))\rvert^2 w^2(t)\,dt}{\lVert w\rVert_2^2}$ | eq. 11 |
| Cumulative distributions | $\Delta(t)$ of the target, $\tilde W(t)$ of $\tilde w$ | eq. 12 |
| Band-limited target | $\delta_{\mathrm{appro}} = \mathcal F^{-1}\!\left[\dfrac{\lvert\mathcal F[d]\rvert^2}{\lvert\mathcal F[d]\rvert^2 + \epsilon}\right]$ (or a narrow Gaussian) | eq. 13 |
| Exact delta target | $J_{\mathrm{AWI}} = \int_0^1 (t-0.5)^2\,\tilde w(t)\,dt$ | eq. 20 |

With the defaults the code evaluates eqs. 8, 10, 11 and 13 per trace:

$$
w = \mathcal F^{-1}\!\left[\frac{S\,\overline{O}}{|O|^2+\epsilon\max|O|^2}\right],\quad
\delta_{\mathrm{appro}} = \mathcal F^{-1}\!\left[\frac{|O|^2}{|O|^2+\epsilon\max|O|^2}\right],\quad
\tilde w_i = \frac{w_i^2}{\sum_k w_k^2},\quad
\tilde\delta_i = \frac{\delta_{\mathrm{appro},i}^2}{\sum_k \delta_{\mathrm{appro},k}^2},
$$

$$
J = \sum_i \bigl|\tau_i - \Delta^{-1}(\tilde W_i)\bigr|^2\,\tilde w_i ,
\qquad \tilde W_i = \sum_{k\le i}\tilde w_k,\quad \Delta_i = \sum_{k\le i}\tilde\delta_k ,
$$

with $S$, $O$ the spectra of the synthetic and observed traces zero-padded to
`2 * nt` samples, $\epsilon = 0.1$, $\tau$ the lag in seconds and
$\Delta^{-1}$ the piecewise-linear inverse of the cumulative target.

## Options

| Argument | Effect |
|---|---|
| `target="gaussian"`, `sigma` | Gaussian target of standard deviation `sigma` seconds (text before eq. 13) |
| `target="delta"` | exact delta: $J = \sum_i \tau_i^2\tilde w_i$ (eq. 20) |
| `direction="syn"` | filter that turns the synthetic into the observed trace, divided by the synthetic spectrum; the band-limited target is built from the synthetic |
| `order=1` | $\sum_i \lvert\tau_i - \Delta^{-1}(\tilde W_i)\rvert\,\tilde w_i$ |
| `positive`, `c` | `"square"` (eq. 10), `"abs"`, `"linear"`, `"exp"` |
| `epsilon` | stabiliser relative to the spectral peak (default 0.1) |

`OTMFLoss(direction="syn", target="delta", epsilon=1e-4)` is the moment form
with the filter divided by the synthetic; it equals twice
`AWILoss(direction="syn", solver="spectral")`. `sigma` without
`target="gaussian"` and `c` without `positive="linear"` raise `ValueError`.

## Differences from the paper

* Target distribution: eq. 13 gives a signed function and the paper does not
  say how it is made a distribution. It receives the transform of the filter
  (eq. 10). For identical traces the filter equals $\delta_{\mathrm{appro}}$
  and $J = 0$, as the paper states (text after eq. 20).
* Lag axis: $\tau$ is in seconds, not mapped to $[0,1]$; the value is
  $(2\,nt\,\Delta t)^2$ times that on the unit interval (`order=2`). The
  paper does not give the transform length; the traces are zero-padded to
  `2 * nt` samples and the division is circular with that period.
* Discretisation of eq. 11: sum over the lag samples, running sums for the
  cumulative distributions, linear interpolation for $\Delta^{-1}$ (as in the
  paper, text after eq. 3). The paper adds a small constant to the target
  density to make $\Delta$ strictly increasing; here flat parts are skipped
  by the search and nothing is added.
* Gradient: automatic differentiation of the discrete sum, not eqs. 14–17.
* Stabiliser: `epsilon` times the peak of the power spectrum of the trace
  that is divided by, default 0.1 as in the paper. With `direction="syn"` it
  depends on the synthetic and is differentiated.
* `direction="syn"`, `order=1`, `positive="abs"` and `"linear"` are not in
  the paper; the envelope preconditioning it mentions is not available. For
  `"linear"` with `c=None` the shift is the largest $|w|$ of the whole batch
  plus `1e-6`, is differentiated, and is also applied to the band-limited
  target. `"exp"` is applied to the unscaled filter. Adaptive traveltime
  inversion (Sun & Alkhalifah 2019a, eq. 12) is not implemented.
* A synthetic trace of zeros gives a zero filter, the value 0 and a zero
  gradient (the sum in eq. 10 is clamped at `1e-12`).
* `reduction="mean"` (default) averages the per-trace values.
* `mask` is applied as a mute to both traces before the filter is computed;
  traces that are masked everywhere are left out.
* The stereo regulariser of Sun & Alkhalifah (2019c) is not implemented.

Equation numbers follow the KAUST repository post-prints of Sun & Alkhalifah
(2019a, 2019b).

## Behaviour for a time shift

For a pure time shift $\Delta t$ the filter distribution is the target moved
by $\Delta t$, so $J = (\Delta t)^2$ (`order=2`) or $\lvert\Delta t\rvert$
(`order=1`): zero at zero shift, one minimum, convex over the whole range
tested ($\pm 0.3$ s, 10 Hz Ricker). With `target="delta"` the same curve is
offset by the value for identical traces. With `positive="square"` or
`"abs"` $J$ does not change when either trace is multiplied by a positive
constant.

## API

```python
from sweepx.loss import OTMFLoss, otmf_loss
OTMFLoss(dt=1e-3)(syn, obs)                                   # eqs. 8, 10, 11, 13
OTMFLoss(dt=1e-3, target="gaussian", sigma=0.004)(syn, obs)   # Gaussian target
OTMFLoss(dt=1e-3, direction="syn", target="delta", epsilon=1e-4)(syn, obs)  # moment form
```

## Tests

`tests/loss/test_paper_eqs_mf.py` compares with a numpy evaluation of
eqs. 8, 10–13 and 20 (default, Gaussian and delta targets, `positive`
options, the quantile form of $W_1$ and $W_2^2$, zero for identical traces,
the moment form and its relation to `AWILoss`). `tests/loss/test_otmf.py`
checks amplitude invariance, monotone growth with shift, $J=(\Delta t)^2$ for
the default, finite-difference gradients of every option, masks and dead
traces, and parameter validation.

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
