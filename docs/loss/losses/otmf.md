# Optimal Transport of the Matching Filter (OTMF)

`OTMFLoss` turns the matching filter between the observed and the synthetic
trace into a probability distribution and measures its Wasserstein distance
to a band-limited delta at zero lag (Sun & Alkhalifah 2019b).  With
`stereo > 0` it adds the distance between the filters of neighbouring
receivers, the stereo OTMF of Sun & Alkhalifah (2019c).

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
| Coherence of neighbouring filters | $R_{\mathrm{OTMF}} = \sum_{x_i} W_2^2\bigl(\tilde w(t,x_i), \tilde w(t,x_{i+1})\bigr)$ | Sun & Alkhalifah 2019c, eq. 6 |
| Stereo OTMF | $J_{\mathrm{SOTMF}} = \sum_{x_i}\bigl[W_2^2(\tilde w(t,x_i), \delta(t)) + l\,W_2^2(\tilde w(t,x_i), \tilde w(t,x_{i+1}))\bigr]$ | 2019c, eq. 7 |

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
$\Delta^{-1}$ the piecewise-linear inverse of the cumulative target.  With
`stereo = l` each trace $i$ that has a next receiver $j$ adds
$l\sum_k |\tau_k - \tilde W_j^{-1}(\tilde W_{i,k})|^2\,\tilde w_{i,k}$, the
same sum with the neighbour's filter in place of the target.

## Options

| Argument | Effect |
|---|---|
| `target="gaussian"`, `sigma` | Gaussian target of standard deviation `sigma` seconds (text before eq. 13) |
| `target="delta"` | exact delta: $J = \sum_i \tau_i^2\tilde w_i$ (eq. 20) |
| `direction="syn"` | filter that turns the synthetic into the observed trace, divided by the synthetic spectrum; the band-limited target is built from the synthetic |
| `order=1` | $\sum_i \lvert\tau_i - \Delta^{-1}(\tilde W_i)\rvert\,\tilde w_i$ |
| `positive`, `c` | `"square"` (eq. 10), `"abs"`, `"linear"`, `"exp"` |
| `epsilon` | stabiliser relative to the spectral peak (default 0.1) |
| `stereo` | weight $l$ of the coherence term (Sun & Alkhalifah 2019c, eq. 7); default 0, i.e. OTMF.  The paper uses a narrow Gaussian target: `target="gaussian"` |

`OTMFLoss(direction="syn", target="delta", epsilon=1e-4)` is the moment form
with the filter divided by the synthetic; it equals twice
`AWILoss(direction="syn", solver="spectral")`, forward AWI (Warner & Guasch
2016, eqs. 3–4) with a spectral filter. `sigma` without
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
* `stereo`: the neighbours $x_{i+1}$ are the next receivers of the same
  shot and component (the "space (offset) direction" of the paper); the
  last receiver of a line has no coherence term and a pair that contains a
  trace masked everywhere is left out.  With `order=1` both terms are
  $W_1$.  The paper gives no value for $l$.
* A narrow Gaussian target (a few samples) makes the running sum $\Delta$
  flat in double precision beyond about eight standard deviations; the
  map $\Delta^{-1}(\tilde W)$ jumps across these flat parts, so the value
  has small jumps and finite-difference checks fail for such targets.  The
  constant that the paper adds to the target density would remove the flat
  parts; it is not added here (see above).

Equation numbers are those of the published versions of Sun & Alkhalifah
(2019a, 2019b, 2019c).

## Behaviour for a time shift

For a pure time shift $\Delta t$ the filter distribution is the target moved
by $\Delta t$, so $J = (\Delta t)^2$ (`order=2`) or $\lvert\Delta t\rvert$
(`order=1`): zero at zero shift, one minimum, convex over the whole range
tested ($\pm 0.3$ s, 10 Hz Ricker). With `target="delta"` the same curve is
offset by the value for identical traces. With `positive="square"` or
`"abs"` $J$ does not change when either trace is multiplied by a positive
constant.

The stereo term compares the filters of neighbouring receivers, so it does
not change $J$ when every trace is shifted by the same amount.  With trace
$i$ shifted by $s_i$ it adds about $l\sum_i (s_i - s_{i+1})^2$ (`order=2`).
On three traces shifted by $-s$, $0$ and $s$, `stereo=0.5` multiplies $J$ by
1.50 to 1.51 for $\lvert s\rvert$ from 0.05 to 0.5 s, against $1 + 0.5 \cdot
2s^2 / 2s^2 = 1.5$ from eqs. 6-7; with the same shift on every trace the
factor is 1.000 to 1.007.

## Figures of the paper

[OTMF and AWI for shifted, scaled and polarity-reversed wavelets](../examples/otmf_sun2019.ipynb) reproduces Figures 2 to 8 of Sun & Alkhalifah (2019b). As in the paper, OTMF is zero at zero shift, increases monotonically with the shift and is not changed by an amplitude factor, while $L_2$ has local minima and $L_2$ and OT are flat for large shifts. Steepest descent on OTMF moves a predicted event to the measured arrival time; with one event it does not correct the polarity, with two events it does. The legend of the paper's Figure 4 gives $p(t) = e^{-2\tau} d(t + \tau)$, whereas its panel (a) and its text put the larger wavelet at early times; one of the two is probably a typo, and both give the same misfit curves.

![L2, MF, OT, AWI and OTMF against a time shift](../examples/figures/otmf_sun2019_shift.png)

No figure of Sun & Alkhalifah (2019c) is reproduced: its examples are a Marmousi inversion and offshore field data, with no misfit of single traces. [Stereo optimal transport of the matching filter](../examples/otmf_stereo_sun2019.ipynb) checks eqs. 6-7 instead on a reflection whose 21 traces are delayed by errors of the same size: the same at every offset, growing with offset, and the same values in random order. Without the stereo term the three gathers have the same misfit, 0.999 of $\sum_i s_i^2$. The stereo term adds $l\sum_i (s_i - s_{i+1})^2$ to within 0.3 %: nothing for the constant error, and a hundred times more for the random order than for the error that grows with offset.

![OTMF misfit of three gathers against the stereo weight](../examples/figures/otmf_stereo_sun2019_weight.png)

No figure of Warner & Guasch (2016) is reproduced: its figures show velocity models, shot records and inversion results, none the misfit of single traces.

## API

```python
from sweepx.loss import OTMFLoss, otmf_loss
OTMFLoss(dt=1e-3)(syn, obs)                                   # eqs. 8, 10, 11, 13
OTMFLoss(dt=1e-3, target="gaussian", sigma=0.004)(syn, obs)   # Gaussian target
OTMFLoss(dt=1e-3, direction="syn", target="delta", epsilon=1e-4)(syn, obs)  # moment form
OTMFLoss(dt=1e-3, target="gaussian", sigma=0.004, stereo=0.5)(syn, obs)      # stereo OTMF
```

## Tests

`tests/loss/test_paper_eqs_mf.py` compares with a numpy evaluation of
eqs. 8, 10–13 and 20 (default, Gaussian and delta targets, `positive`
options, the quantile form of $W_1$ and $W_2^2$, zero for identical traces,
the moment form and its relation to `AWILoss`) and of eqs. 6–7 of
Sun & Alkhalifah (2019c) for `stereo` (pairs within a shot and component,
masked traces left out). `tests/loss/test_gradient_fd.py` checks the
gradient of the stereo term by finite differences. `tests/loss/test_otmf.py`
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
  matching filter.* SEG Tech. Progr. Expanded Abstracts, pp. 1285-1289.
  doi:[10.1190/segam2019-3199662.1](https://doi.org/10.1190/segam2019-3199662.1)
* Warner, M. & Guasch, L. (2016). *Adaptive waveform inversion: Theory.*
  **Geophysics** 81 (6), R429-R445.
  doi:[10.1190/geo2015-0387.1](https://doi.org/10.1190/geo2015-0387.1)
