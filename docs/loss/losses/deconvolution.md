# Deconvolution-based misfit (Luo–Sava)

`DeconvolutionLoss` deconvolves the synthetic trace by the observed trace and
penalises the result away from zero lag (Luo & Sava 2011).

## Definition

| Quantity | Formula | Paper |
|---|---|---|
| Objective | $H_\mathrm{DEC} = \dfrac12\sum_{e,x,\tau}\lVert K(e,x)\,P(\tau)\,d(e,x,\tau)\rVert^2$ | Luo & Sava 2011, eq. 18 |
| Deconvolution | $d(\tau) = \sum_\omega \dfrac{\overline{u_o}\,u_s\,e^{2i\omega\tau}}{\overline{u_o}\,u_o + \epsilon^2}$ | eq. 19 |
| Penalty | $P(\tau) = \tau$ for $\lvert\tau\rvert\le\tau_0$, $0$ otherwise | eq. 15 |
| Same functional in matrix form | $f = \tfrac12\lVert Tv\rVert^2$, $v = (D^TD)^{-1}D^Tp$ | Warner & Guasch 2016, eq. D-2 |

$u_s$ and $u_o$ are the synthetic and observed data, $e$ the shot, $x$ the
receiver, $K$ the restriction to the receiver positions and $\epsilon$ a
constant.

With the defaults the code evaluates, per trace,

$$
J = \frac12\sum_{|\tau|\le\tau_0}\tau^2\,d(\tau)^2,
\qquad
d = \mathcal F^{-1}\!\left[\frac{\overline{U_o}\,U_s}{|U_o|^2+\epsilon^2}\right].
$$

## Options

| Argument | Default | Meaning |
|---|---|---|
| `direction` | `"obs"` | `"obs"`: divide by the observed spectrum (eq. 19). `"syn"`: divide by the synthetic spectrum, $\overline{U_s}U_o/(\lvert U_s\rvert^2+\epsilon^2)$. |
| `stabilizer` | `"relative"` | `"relative"`: $\epsilon^2$ is `epsilon` times the peak of the power spectrum in the denominator, per trace. `"absolute"`: $\epsilon^2$ is `epsilon` itself. |
| `epsilon` | `1e-4` | See `stabilizer`. |
| `max_lag` | `None` | $\tau_0$ in seconds; lags beyond it are not penalised. `None` keeps all lags. |
| `normalize` | `False` | Divide the penalty by $\sum_\tau d(\tau)^2$ (all lags). |

## Differences from the paper

* $\tau$ is the cross-correlation lag in seconds. The paper's
  $e^{2i\omega\tau}$ convention makes its $\tau$ half of that lag, so with all
  lags kept the value is four times that of eq. 18 for the same $d$.
  `max_lag` is given on the lag axis used here.
* The division is circular, on traces zero-padded to `2 * nt` samples; lags
  run over `-nt, ..., nt - 1` samples. The inverse transform carries the
  `1 / (2 * nt)` factor of `irfft`; eq. 19 is a plain sum over frequencies.
* With `stabilizer="relative"` (default) $\epsilon^2$ is `epsilon` times the
  peak of $|U_o|^2$ of each trace. It does not depend on the model, as in the
  paper, but differs from trace to trace. `stabilizer="absolute"` uses the
  same constant for all traces.
* `max_lag=None` (default) keeps all lags; the paper uses a finite $\tau_0$
  chosen from the expected traveltime error.
* $K$ is not needed because the data are already at the receivers. `mask` is
  applied as a mute to both traces before the deconvolution; traces that are
  masked everywhere are left out.
* `reduction="mean"` (default) averages the per-trace values; eq. 18 sums
  over shots and receivers (`reduction="sum"`).
* `direction="syn"` and `normalize=True` are not in Luo & Sava (2011); see
  the next section.

## Amplitude and relation to AWI

With the defaults $d$ is linear in the synthetic, so $J$ scales with the
square of the synthetic amplitude. With `direction="syn"` and
`normalize=False` $J$ scales with the inverse square of the synthetic
amplitude.

`normalize=True` removes the dependence on amplitude:

* `direction="obs", normalize=True` is the reverse AWI functional
  (Warner & Guasch 2016, eq. 6);
* `direction="syn", normalize=True` is the forward AWI functional (eq. 4)
  and, for `max_lag=None` and the relative stabiliser, equals
  `AWILoss(direction="syn", solver="spectral")`.

In both cases the filter comes from the spectral division, not from the
time-domain eqs. 5 and 3 of Warner & Guasch (2016).

## API

```python
from sweepx.loss import DeconvolutionLoss
DeconvolutionLoss(dt=1e-3)(syn, obs)                         # eqs. 18-19, all lags
DeconvolutionLoss(dt=1e-3, max_lag=0.2)(syn, obs)            # tau_0 = 0.2 s
DeconvolutionLoss(dt=1e-3, epsilon=0.3, stabilizer="absolute")(syn, obs)
DeconvolutionLoss(dt=1e-3, normalize=True)(syn, obs)         # reverse AWI form
```

## Tests

`tests/loss/test_match_papers.py` evaluates eqs. 18–19 by hand (relative and
absolute stabiliser, with and without `max_lag`) and compares with the loss;
it also checks that the default scales with the square of the synthetic
amplitude and that unknown `direction`, `stabilizer` and non-positive
`max_lag` are rejected.

`tests/loss/test_deconvolution.py` checks:

* `normalize=True` is invariant under positive amplitude scaling,
* `normalize=False` is not,
* monotone growth with small shifts (`normalize=True`),
* monotone growth over a shift range where L2 is not monotone
  (`normalize=True`),
* finite gradients,
* parameter validation,
* the functional alias `deconvolution_loss`.

## References

* Luo, S. & Sava, P. (2011). *A deconvolution-based objective function
  for wave-equation inversion.* SEG Tech. Progr. Expanded Abstracts,
  pp. 2788-2792.
  doi:[10.1190/1.3627773](https://doi.org/10.1190/1.3627773)
* van Leeuwen, T. & Mulder, W. A. (2010). *A correlation-based misfit
  criterion for wave-equation traveltime tomography.* **Geophys. J. Int.**
  182 (3), 1383-1394.
  doi:[10.1111/j.1365-246X.2010.04681.x](https://doi.org/10.1111/j.1365-246X.2010.04681.x)
* Warner, M. & Guasch, L. (2016). *Adaptive waveform inversion: Theory.*
  **Geophysics** 81 (6), R429-R445.
  doi:[10.1190/geo2015-0387.1](https://doi.org/10.1190/geo2015-0387.1)
