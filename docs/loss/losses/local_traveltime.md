# Local traveltime misfit

`LocalTraveltimeLoss` localises each trace with a sliding Gaussian window,
picks a traveltime difference in every window from the cross-correlation of
the synthetic and observed windows, and returns the weighted sum of the
squared differences (Hu et al. 2020).  A trace with several events gets one
delay per event instead of one delay per trace.

## Definition

| Quantity | Formula | Paper |
|---|---|---|
| Localised data | $U(k,t) = u(t)\,h(t-k)$, $D(k,t) = d(t)\,h(t-k)$, $\lVert h\rVert_2 = 1$ | Hu et al. 2020, eq. 1 |
| Local cross-correlation | $C(k,\tau) \propto \int U(k,t)\,D(k,t+\tau)\,dt$ | Hu et al. 2020, eq. 3 (without the normalisation) |
| Local traveltime difference | $C(k,\Delta\tau) = \max\{C(k,\tau)\mid\tau\in[-T_0,T_0]\}$ | Hu et al. 2020, eq. 4 |
| Misfit | $\sigma = \tfrac12\sum_s\sum_r\int W(k)\,[\Delta\tau(k)]^2\,dk$ | Hu et al. 2020, eq. 5 |
| Weight, `weight="energy"` (default) | $W(k) = \varepsilon(k)\int[\dot U(k,t)]^2dt$, $\varepsilon(k) = \max_t\lvert D\rvert/\max_t\lvert U\rvert$ | Hu et al. 2020, text after eqs 12 and 14 |
| Adjoint source | $f_s(t) = \displaystyle\int\frac{W\,\Delta\tau(k)\,\dot D(k,t+\Delta\tau)}{\int\dot D(k,t+\Delta\tau)\,\dot U(k,t)\,dt}\,h(t-k)\,dk$ | Hu et al. 2020, eq. 10 |

$u$ is the synthetic and $d$ the observed trace.  The observed window is the
one that is shifted, so an observed arrival later than the synthetic one
gives a positive $\Delta\tau$.

## Options

| Argument | Meaning |
|---|---|
| `window` | standard deviation of the Gaussian window, in samples (required) |
| `max_lag` | $T_0$ of eq. 4, in samples (required) |
| `dt` | sampling interval (default 1) |
| `hop` | step between window centres in samples; default `max(1, round(window / 4))` |
| `weight` | `"energy"` (default) or `"none"` ($W=1$) |
| `truncate` | the window is cut at `truncate * window` samples on each side (default 4) |

`local_shifts(syn, obs)` returns the window centres, $\Delta\tau(k)$ and
$W(k)$ for quality control.

## Discretisation

* Window centres are $k = 0, \mathrm{hop}, 2\,\mathrm{hop},\dots$ and
  $\int\cdot\,dk$ is the sum over centres times $\mathrm{hop}\,dt$.
* In each window the maximum is searched on the sample grid and refined with
  a three-point parabola, as in
  [`CrossCorrelationTraveltimeLoss`](traveltime.md).  The integer lag is held
  fixed in the derivative; autograd through the refinement gives eq. 8 with
  central differences, the denominator written as
  $-\int\ddot D(k,t+\Delta\tau)\,U(k,t)\,dt$.
* $\dot U$ is the central difference of $U(k,t)$ in $t$ divided by $dt$.

## Differences from the paper

* The paper gives window lengths (0.2 to 1.7 s) without stating how the
  length relates to the Gaussian.  Here the window is set by its standard
  deviation and cut at `truncate * window` samples.
* The paper does not say how often the window is moved; `hop=1` samples the
  integral over $k$ at every time sample.
* The normalisation of eq. 3 does not change the lag of the maximum and is
  left out.
* $\varepsilon(k)$ uses $\max_t\lvert\cdot\rvert$.  A window in which the
  synthetic trace is zero gets $W=0$.
* $W$ is detached, as in eq. 6.  With `weight="energy"` the gradient is the
  adjoint source of eq. 10 and not the derivative of the returned value;
  with `weight="none"` the two are the same.
* A window whose maximum is at an end of the lag range, is not positive or
  is flat gets the unrefined lag (zero when not positive) and zero gradient.
* Window centres lie inside the record, so the reconstruction of eq. 2 is
  complete only for samples at least one half-window from both ends.
* $W$ is the energy of the synthetic window scaled by the amplitude ratio,
  so a window that holds a synthetic event and no observed event has a small
  weight.  When an event is shifted by more than about the window, the
  misfit with `weight="energy"` decreases with the shift.
* The offset-dependent multi-window strategy of the paper is not
  implemented.
* `mask` is applied as a mute to both traces before windowing; traces that
  are masked everywhere are left out of the reduction.

## Figures of the paper

[Local traveltime differences](../examples/local_traveltime_hu2020.ipynb) reproduces Figures 1 to 4 and 6 of Hu et al. (2020), and panels (a) and (d) of Figure 5. As in the paper, the local traveltime difference recovers the delay of each event, a short window cuts the wavelet and gives a wrong delay, long windows spread the delay over a longer time and mix neighbouring events, and the best window length grows as the dominant frequency falls. In Figures 1 to 3 of the paper the observed wavelet is drawn earlier than the synthetic one, which by eq. 3 would give a negative delay, while the figures show a positive one; these figures are probably drawn wrongly, and here the observed wavelet arrives later. The paper does not relate the window length to the Gaussian, and the delay here spreads further than in the paper; a spike with the 400 ms window and the values beyond the axis in the paper's Figure 6e are not reproduced, for reasons not known.

![Local delay of five events for four window lengths](../examples/figures/local_traveltime_hu2020_events.png)

## Tests

`tests/loss/test_paper_eqs_corr.py` evaluates eqs 1, 3, 4, 5, the weight and
the adjoint source of eq. 10 with loops in numpy and compares them with the
loss (value: relative tolerance $10^{-10}$; gradient: $10^{-8}$), checks
$\lVert h\rVert_2=1$ and eq. 2, and checks that two events with different
delays each return their own delay.

## Reference

* Hu, Y., Han, L. G., Liu, Y. S. & Jin, Z. Y. (2020). *Wave equation-based
  local traveltime inversion.* **Earth and Space Science** 7, e2020EA001193.
  doi:[10.1029/2020EA001193](https://doi.org/10.1029/2020EA001193)
