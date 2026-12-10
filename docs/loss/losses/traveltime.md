# Cross-correlation travel-time misfit

`CrossCorrelationTraveltimeLoss` measures a time shift between each synthetic
trace and the observed one from their cross-correlation and returns half its
square (Luo & Schuster 1991).  By default the shift is the lag of the maximum
of the correlation and the gradient is the one of the connective function of
the paper.  A centroid of the correlation is available as a soft pick.

## Definition

| Quantity | Formula | Paper |
|---|---|---|
| Cross-correlation | $c(\tau) = \sum_t d_\mathrm{syn}(t)\,d_\mathrm{obs}(t+\tau)$ | Luo & Schuster 1991, crosscorrelation function $f(x_r,\tau;x_s)$ before eq. 2 (without $1/A_\mathrm{obs}$); van Leeuwen & Mulder 2010, eq. 6 |
| Traveltime residual, `pick="peak"` (default) | $f(x_r,\Delta\tau;x_s) = \max\{f(x_r,\tau;x_s)\mid\tau\in[-T,T]\}$ | Luo & Schuster 1991, eq. 2; van Leeuwen & Mulder 2010, eq. 8 |
| Misfit | $S = \tfrac12\sum_s\sum_r \Delta\tau(x_r,x_s)^2$ | Luo & Schuster 1991, eq. 4; Gao et al. 2023, eq. 8 |
| Connective function | $\dot f_{\Delta\tau} = \int \dot d_\mathrm{obs}(t+\Delta\tau)\,d_\mathrm{syn}(t)\,dt = 0$ | Luo & Schuster 1991, eq. 3 |
| Derivative of the residual | $\dfrac{\partial\Delta\tau}{\partial d_\mathrm{syn}(t)} = \dfrac{\dot d_\mathrm{obs}(t+\Delta\tau)}{E}$, $E = -\int \ddot d_\mathrm{obs}(t+\Delta\tau)\,d_\mathrm{syn}(t)\,dt$ | Luo & Schuster 1991, eq. 7b |
| Adjoint source | $\dfrac{\partial S}{\partial d_\mathrm{syn}(t)} = \dfrac{\Delta\tau\,\dot d_\mathrm{obs}(t+\Delta\tau)}{E}$ | $-\tfrac12$ times the pseudo-residual of Luo & Schuster 1991, eq. 8b |
| Lag estimate, `pick="soft"` | $\tau^\star = \dfrac{\sum_\tau \tau\,[c(\tau)]_+^{\,p}\,w(\tau)}{\max\bigl(\sum_\tau [c(\tau)]_+^{\,p}\,w(\tau),\,10^{-12}\bigr)}$, misfit $\tfrac12(\tau^\star dt)^2$ | not in the cited papers |

The observed trace is the one that is shifted, so an observed arrival later
than the synthetic one gives a positive lag.  The correlation is computed
with zero-padded FFTs in $O(n_t\log n_t)$.

The pseudo-residual of eq. 8b, $\delta\tau = -(2/E)\,\dot
d_\mathrm{obs}(t+\Delta\tau)\,\Delta\tau$, differs from the adjoint source
by the factor 2 of the velocity derivative of the wavefield (eq. 7c) and the
sign of the descent direction $\gamma = -\partial S/\partial c$ (eq. 6).

### Discretisation of the peak pick

The maximum is searched on the sample grid (lag $k_0$) and refined by the
parabola through $c(k_0-1)$, $c(k_0)$, $c(k_0+1)$:

$$
\Delta\tau = (k_0+\delta)\,dt,\qquad
\delta = \frac{c(k_0-1)-c(k_0+1)}{2\,[c(k_0-1)-2c(k_0)+c(k_0+1)]} .
$$

$k_0$ is held fixed in the derivative and autograd differentiates $\delta$.
This is eq. 7b with

$$
\dot d_\mathrm{obs}(t+\Delta\tau)\to\frac{d_{t+k_0+1}-d_{t+k_0-1}}{2\,dt}
+\delta\,\frac{d_{t+k_0+1}-2d_{t+k_0}+d_{t+k_0-1}}{dt},\qquad
E\to-\sum_t d_{\mathrm{syn},t}\,\frac{d_{t+k_0+1}-2d_{t+k_0}+d_{t+k_0-1}}{dt^2}
$$

($d = d_\mathrm{obs}$, zero outside the record).  The gradient is the exact
derivative of the discrete misfit as long as $k_0$ does not change.

### Soft pick

$[c]_+ = \max(c, 0)$, $p$ is `power` (default 2) and $w(\tau) =
\exp(-\tau^2/2\sigma^2)$ is an optional Gaussian gate around zero lag
(`sigma`, in samples; $w=1$ when `sigma=None`).  The gradient is that of the
centroid.  The centroid equals the peak pick when $[c]_+^p w$ is symmetric
about its peak, as for one noise-free event shifted in time.  All lags
contribute to it, so noise pulls $\tau^\star$ towards zero lag and several
events with different shifts are averaged.  `power` and `sigma` raise
`ValueError` with `pick="peak"`.

## Differences from the papers

* Peak pick: the argmax is taken on the sample grid and refined with a
  three-point parabola; Luo & Schuster (1991) do not say how the maximum is
  located.  The time derivatives of eq. 7b are the finite differences above.
* Peak pick: the misfit is piecewise smooth.  When the maximum switches from
  one lobe of the correlation to another, $\Delta\tau$ jumps (by about one
  period for cycle skipping, by the separation of two events when a cross
  term takes over) and the gradient is not defined at the switch.  When $k_0$
  moves to the neighbouring sample the parabola changes and $\Delta\tau$ has
  a small jump, which vanishes as $(f\,dt)^2$ for band-limited data.
* Peak pick: when the maximum is at an end of the lag window, eq. 3 does not
  hold (Luo & Schuster 1991, text before eq. 3).  The end lag is returned
  without refinement and the gradient of that trace is zero.  The same holds
  for a flat maximum (zero curvature).
* Luo & Schuster search $\tau\in[-T,T]$ on windowed transmitted arrivals.
  `max_lag` is $T$ in samples and restricts both picks to the lags
  $-T,\dots,T$; by default all lags $-(n_t-1),\dots,n_t-1$ are used.  `sigma`
  (soft pick only) applies a Gaussian taper, not a hard limit.  The windowing
  of the transmitted arrival is left to `mask`.
* The correlation is not divided by the peak observed amplitude
  $A_\mathrm{obs}$.  Neither pick depends on the scale of either trace, and
  $A_\mathrm{obs}$ cancels in eq. 7b.
* `dt` defaults to 1, which gives the misfit in samples squared; with `dt` in
  seconds it is in seconds squared.  The gradient is with respect to the
  samples of the synthetic trace: the integrals of eq. 7b are sums over
  samples in the numerator and in $E$, and their `dt` cancel.
* `reduction="mean"` (default) divides the sum of eq. 4 by the number of
  traces.
* A trace pair whose correlation has no positive value (for example an
  all-zero synthetic trace) gives a zero residual and a zero gradient.
* The mask is applied as a mute to both data sets before the correlation;
  traces that are masked everywhere are left out.
* van Leeuwen & Mulder (2010): eq. 6 (correlation) and eq. 8 (picked shift)
  are implemented by the peak pick.  Their picking misfit $\phi_{\max} =
  (\Delta t)^2$ (eq. 9) is twice the per-trace value returned here.  The
  criterion that the paper proposes, the weighted norm $\phi_W = \|W\cdot
  C\|_2^2$ (eq. 12) with the weights of eqs 14–15, is a different misfit:
  [`WeightedCorrelationLoss`](weighted_correlation.md).
* Gao et al. (2023, eq. 10) shift the synthetic trace, which changes the sign
  of the lag and not the misfit.

Related work, not checked against the original papers: Wang et al. (2024)
use a softmax of $c(\tau)$ as weights of a similar centroid, and Marquering
et al. (1999) treat cross-correlation traveltimes at finite frequency.
Neither is implemented here.

## Behaviour of the two picks

Measured on a Ricker wavelet of 8 Hz sampled at 4 ms (400 samples), true lag
$-10$ samples:

| Case | `pick="peak"` | `pick="soft"`, `power=2` |
|---|---|---|
| White noise on both traces, std 0.2 of the peak, mean ± std over 20 draws | $-9.9 \pm 0.9$ | $-7.6 \pm 5.1$ |
| Two events with lags $-10$ and $-30$ samples, all lags | $-180$ (cross term between the events) | $-20.1$ |
| Same, `max_lag=50` | $-9.5$ (the stronger event) | $-19.7$ |

With noise std 0.5 of the peak the peak pick locks onto noise in some draws
(lags of tens of samples).  Use `mask` to isolate one arrival and `max_lag`
to exclude cross terms.

## When to use

* Cycle-skipped data in which the kinematic information is in the position of
  the correlation peak, one windowed arrival per trace.
* Building starting models for subsequent waveform inversion.

## Figures of the papers

[Picked shift and weighted correlation norms with unequal source spectra](../examples/traveltime_vanleeuwen2010.ipynb) reproduces Figures 1 to 4 of van Leeuwen & Mulder (2010), except the FBI transforms of panels (d), with this loss for the picking approach and [`WeightedCorrelationLoss`](weighted_correlation.md) for the weighted norms. As in the paper, a phase rotation of the source spectra moves the picked correlation maximum away from the true shift, to the paper's lags, and when the modelled waveform is rotated the adjoint source of the picking misfit keeps its shape and is only shifted. The paper gives neither the arrival times of Figure 4 nor which waveform it rotates; with the modelled waveform at 5.1 s, rotated, and the observed one at 5.0 s the extrema of the adjoint source are at the times of the paper's Figure 4a, with the opposite sign. With $\varepsilon_T$ as defined in eq. 10 the picking misfit is $(\Delta T - \varepsilon_T)^2$; the plus sign of eq. 11 (and of eqs. B4 and B5) is probably a typo.

![Correlation of two Ricker wavelets and the shift picked by the loss for equal and phase-rotated spectra](../examples/figures/traveltime_vanleeuwen2010_pick.png)

[Exponentiated and instantaneous phase](../examples/exponentiated_phase_yuan2020.ipynb) and [Instantaneous phase and envelope misfits](../examples/inst_phase_bozdag2011.ipynb) use this misfit as the reference for the phase misfits of Yuan et al. (2020) and Bozdağ et al. (2011); as in these papers, its adjoint source is confined to the window of the arrival.

No figure of Luo & Schuster (1991) is reproduced: its figures show cross-well data, tomograms and traveltime residuals. No figure of Gao et al. (2023) is reproduced: its figures show elastic models, SPECFEM2D waveforms, kernels and inversion results.

## API

```python
from sweepx.loss import CrossCorrelationTraveltimeLoss
# Luo & Schuster (1991): peak pick, lags limited to +-0.2 s at dt = 1 ms
loss = CrossCorrelationTraveltimeLoss(dt=1e-3, max_lag=200)(syn, obs)
# centroid of the correlation
loss = CrossCorrelationTraveltimeLoss(
    dt=1e-3, pick="soft", power=4.0, sigma=200.0,
)(syn, obs)
```

## Tests

`tests/loss/test_paper_eqs_corr.py` compares with the paper:

* eqs 2 and 4 evaluated by hand, with and without the lag window,
* the gradient against eq. 7b written with the finite differences above
  (round-off agreement) and with the analytic derivative of a Ricker wavelet
  (agreement to $10^{-3}$ of the peak at 5 Hz, 2 ms),
* the soft pick against its formula.

`tests/loss/test_traveltime.py` checks zero for identical data, recovery of
integer and fractional shifts, a finite-difference directional derivative on
band-limited data for both picks, the behaviour with noise and with two
events, the end points of the lag window, dead traces and the validation of
the options.

## References

* Luo, Y. & Schuster, G. T. (1991). *Wave-equation traveltime inversion.*
  **Geophysics** 56 (5), 645-653.
  doi:[10.1190/1.1443081](https://doi.org/10.1190/1.1443081)
* van Leeuwen, T. & Mulder, W. A. (2010). *A correlation-based misfit
  criterion for wave-equation traveltime tomography.*
  **Geophys. J. Int.** 182 (3), 1383-1394.
  doi:[10.1111/j.1365-246X.2010.04681.x](https://doi.org/10.1111/j.1365-246X.2010.04681.x)
* Gao, Y., Tilmann, F. & Rietbrock, A. (2023). *A review of misfit functions
  for adjoint full waveform inversion in seismology.* **Geophys. J. Int.**
  235 (3), 2794-2827.
  doi:[10.1093/gji/ggad372](https://doi.org/10.1093/gji/ggad372)
* Marquering, H., Dahlen, F. A. & Nolet, G. (1999). *Three-dimensional
  sensitivity kernels for finite-frequency traveltimes: the banana-doughnut
  paradox.*
  **Geophys. J. Int.** 137 (3), 805-815.
  doi:[10.1046/j.1365-246x.1999.00837.x](https://doi.org/10.1046/j.1365-246x.1999.00837.x)
* Wang, S., Song, P., Tan, J., Xia, D., Zhao, B. & Mao, S. (2024).
  *Differentiable Traveltime Misfit for Wave-Equation Tomography.*
  85th EAGE Annual Conference & Exhibition, Oslo, Norway, Expanded
  Abstracts, 1-5.
  doi:[10.3997/2214-4609.202410170](https://doi.org/10.3997/2214-4609.202410170)
* Yuan, Y. O., Bozdağ, E., Ciardelli, C., Gao, F. & Simons, F. J. (2020).
  *The exponentiated phase measurement, and objective-function
  hybridization for adjoint waveform tomography.* **Geophys. J. Int.**
  221 (2), 1145-1164.
  doi:[10.1093/gji/ggaa063](https://doi.org/10.1093/gji/ggaa063)
* Bozdağ, E., Trampert, J. & Tromp, J. (2011). *Misfit functions for full
  waveform inversion based on instantaneous phase and envelope
  measurements.* **Geophys. J. Int.** 185 (2), 845-870.
  doi:[10.1111/j.1365-246X.2011.04970.x](https://doi.org/10.1111/j.1365-246X.2011.04970.x)
