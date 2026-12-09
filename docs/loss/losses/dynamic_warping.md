# Dynamic-warping traveltime misfit

`DynamicWarpingTraveltimeLoss` estimates a time shift $\tau(t)$ at every
sample between the synthetic and the observed trace by dynamic time
warping with a bound on strain (Hale 2013), and returns the traveltime
misfit $\tfrac12\int\tau^2dt$ of Ma & Hale (2013).  The gradient is the
adjoint source of Ma & Hale (2013, appendix A).

## Definition

| Quantity | Formula | Paper |
|---|---|---|
| Shifts | $\tau = \arg\min_l D(l)$, $D(l) = \tfrac12\int(p_c(t) - p_o(t + l(t)))^2dt$, $\lvert\partial\tau/\partial t\rvert \le \sigma_t$ | Ma & Hale 2013, eqs. 5-7 |
| Alignment errors | $e[i,l] = (f[i] - g[i+l])^2$, $f = p_c$, $g = p_o$, $l = -L,\dots,L$ | Hale 2013, eq. 1 |
| Accumulation, $\sigma_t = 1$ | $d[i,l] = e[i,l] + \min\{d[i-1,l-1],\ d[i-1,l],\ d[i-1,l+1]\}$ | Hale 2013, eq. 6 |
| Accumulation, $\sigma_t = 1/b$ | $d[i,l] = e[i,l] + \min\{d[i-b,l-1] + \sum_{k=1}^{b-1}e[i-k,l-1],\ d[i-1,l],\ d[i-b,l+1] + \sum_{k=1}^{b-1}e[i-k,l+1]\}$ | Hale 2013, eq. 10 for $b = 2$ |
| Backtracking | $u[N-1] = \arg\min_l d[N-1,l]$, then back along the branches taken | Hale 2013, eqs. 7 and 8 |
| Misfit | $E_T = \tfrac12\int\tau^2(t)\,dt$, $\tau = u\,\Delta t$ | Ma & Hale 2013, eq. 8 |
| Adjoint source | $A(t) = \dfrac{\tau(t)}{c(t)}\,\dot p_o(t+\tau)$, $c = \dot p_o(t+\tau)^2 - \ddot p_o(t+\tau)\,(p_c(t) - p_o(t+\tau))$ | Ma & Hale 2013, eqs. A-3, A-6 and A-7 |

An observed arrival later than the synthetic one gives a positive $\tau$.
The adjoint source differentiates $\tau$ through the condition that $D$ is
stationary at $\tau$ (eq. A-1), $\partial\tau/\partial p_c = \dot p_o/c$.

## Options

| Argument | Meaning |
|---|---|
| `max_lag` | largest shift $L$ searched, in samples (required) |
| `dt` | sampling interval (default 1) |
| `max_strain` | $\sigma_t$, of the form $1/b$ with $b$ a positive integer (default 0.5, the value of Ma & Hale 2013) |

`shifts(syn, obs)` returns $\tau$ for every trace and sample, for quality
control.

## Differences from the paper

* Shifts are estimated trace by trace with the constraint in time only.
  Ma & Hale (2013) also bound the change of shift between receivers,
  $\sigma_r = 0.1\,\Delta t/\Delta x_r$.
* Lags are integers, so $E_T$ is piecewise constant in the synthetic trace
  and its derivative is zero almost everywhere.  The gradient is the
  adjoint source of eq. A-7, as in the paper, and not the derivative of the
  returned value.
* $\dot p_o$ and $\ddot p_o$ are central differences, one-sided at the ends
  of the trace, evaluated at sample $i + u[i]$.  Where $c = 0$ the adjoint
  source is set to zero; the paper does not say what to do there.
* Alignment errors for $i + l$ outside the trace are extrapolated as
  constants in $i$ for each lag (Hale 2013, text after eq. 1).
* Where branches of the accumulation have the same value the unchanged
  shift is taken, and the last shift is the first minimising lag; Hale
  (2013) does not specify ties.
* For $i < b$ the accumulation uses eq. 6; Hale (2013) applies the strain
  limit to "all samples (except those near the beginning)".
* The two-sided smoothing of the alignment errors (Hale 2013, eqs. 11-13)
  is not applied; Hale (2013) reports that it leaves the shifts of
  one-dimensional sequences unchanged.
* The mask is applied as a mute to both traces; fully masked traces are
  skipped.  `reduction="mean"` averages over the live traces.

## Cost and limits

* The accumulation takes $O(n_t L)$ operations per trace and the
  backtracking $O(n_t)$; on a CPU, 32 traces of 2001 samples with $L = 50$
  take about 0.7 s.  The adjoint source costs almost nothing.
* $c$ is small where the observed trace is quiet, and the adjoint source
  then has isolated spikes.  In the noise-free example of
  [the paper-figure page](../examples/dynamic_warping_hale2013_ma2013.ipynb)
  its largest value is tens of times its 99th percentile.  $c$ can also be
  negative.
* Shifts larger than `max_lag` cannot be found, and a strain limit below
  the strain of the true shifts gives wrong shifts (Hale 2013).

## Figures of the paper

[Dynamic warping shifts and traveltime misfit](../examples/dynamic_warping_hale2013_ma2013.ipynb) reproduces Figures 1 to 5 of Hale (2013) and Figures 1 and 2 of Ma & Hale (2013) with `DynamicWarpingTraveltimeLoss.shifts`. As in the papers, the shifts follow the known sinusoidal shifts without noise and roughly with noise, follow them more closely as the strain limit is reduced, and are more robust to noise than a windowed cross-correlation. The papers give neither the wavelet, the reflectivity nor the noise filter; the shift panels are drawn over the alignment errors, not the accumulated distances of Hale (2013).

![Dynamic warping shifts for three strain limits](../examples/figures/dynamic_warping_hale2013_strain.png)

## API

```python
from sweepx.loss import DynamicWarpingTraveltimeLoss, dynamic_warping_traveltime_loss
loss = DynamicWarpingTraveltimeLoss(max_lag=50, dt=0.004)
loss(syn, obs).backward()          # adjoint source of Ma & Hale (2013), eq. A-7
tau = loss.shifts(syn, obs)        # (n_traces, nt), in time units
dynamic_warping_traveltime_loss(syn, obs, max_lag=50, dt=0.004, max_strain=0.2)
```

## Tests

`tests/loss/test_paper_eqs_dtw.py` checks:

* the shifts against Hale (2013), eqs. 1, 6, 8 and 10, written out loop by
  loop, for strain limits 1, 1/2 and 1/3;
* that changes of shift are separated by at least $b$ samples and recover
  a sinusoidal shift to within a sample;
* the sign convention and the value $\tfrac12\sum\tau^2\,dt$;
* the adjoint source against eqs. A-6 and A-7, and against the derivative
  of $\tau$ found by solving the stationarity condition of eq. A-1 with an
  analytic observed trace;
* parameter validation.

## References

* Ma, Y. & Hale, D. (2013). *Wave-equation reflection traveltime
  inversion with dynamic warping and full-waveform inversion.*
  **Geophysics** 78 (6), R223-R233.
  doi:[10.1190/geo2013-0004.1](https://doi.org/10.1190/geo2013-0004.1)
* Hale, D. (2013). *Dynamic warping of seismic images.* **Geophysics**
  78 (2), S105-S115.
  doi:[10.1190/geo2012-0327.1](https://doi.org/10.1190/geo2012-0327.1)
* Sakoe, H. & Chiba, S. (1978). *Dynamic programming algorithm
  optimization for spoken word recognition.* **IEEE Transactions on
  Acoustics, Speech, and Signal Processing** 26 (1), 43-49.
  doi:[10.1109/TASSP.1978.1163055](https://doi.org/10.1109/TASSP.1978.1163055)
