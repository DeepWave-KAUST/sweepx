# Cross-correlation travel-time misfit

`CrossCorrelationTraveltimeLoss` measures a time shift between each synthetic
trace and the observed one from their cross-correlation and returns half its
square (Luo & Schuster 1991).  The shift is a centroid of the correlation,
not its argmax.

## Definition

| Quantity | Formula | Paper |
|---|---|---|
| Cross-correlation | $c(\tau) = \sum_t d_\mathrm{syn}(t)\,d_\mathrm{obs}(t+\tau)$ | Luo & Schuster 1991, crosscorrelation function $f(x_r,\tau;x_s)$ before eq. 2 (without $1/A_\mathrm{obs}$); van Leeuwen & Mulder 2010, eq. 6 |
| Traveltime residual of the papers (not computed) | $f(x_r,\Delta\tau;x_s) = \max\{f(x_r,\tau;x_s)\mid\tau\in[-T,T]\}$ | Luo & Schuster 1991, eq. 2; van Leeuwen & Mulder 2010, eq. 8 |
| Lag estimate (computed) | $\tau^\star = \dfrac{\sum_\tau \tau\,[c(\tau)]_+^{\,p}\,w(\tau)}{\max\bigl(\sum_\tau [c(\tau)]_+^{\,p}\,w(\tau),\,10^{-12}\bigr)}$ | not in the cited papers |
| Misfit | $S = \tfrac12\sum_s\sum_r \Delta\tau(x_r,x_s)^2$, evaluated with $\Delta\tau = \tau^\star\,dt$ | Luo & Schuster 1991, eq. 4; Gao et al. 2023, eq. 8 |

$[c]_+ = \max(c, 0)$, $p$ is `power` and $w(\tau) = \exp(-\tau^2/2\sigma^2)$
is an optional Gaussian gate around zero lag (`sigma`, in samples; $w=1$ when
`sigma=None`).  The observed trace is the one that is shifted, so an observed
arrival later than the synthetic one gives a positive lag.  The correlation
is computed with zero-padded FFTs in $O(n_t\log n_t)$.

## Differences from the papers

* $\tau^\star$ is a centroid, not the argmax of Luo & Schuster (1991, eq. 2).
  The centroid formula appears neither in Luo & Schuster (1991) nor in van
  Leeuwen & Mulder (2010).  It equals the argmax when $[c]_+^p w$ is
  symmetric about its peak, as for one noise-free event shifted in time.
  All lags contribute to it, so noise and several events with different
  shifts move $\tau^\star$ away from the argmax; a larger `power` or a gate
  `sigma` reduces this.
* Luo & Schuster search $\tau\in[-T,T]$ on windowed transmitted arrivals.  By
  default all lags $-(n_t-1),\dots,n_t-1$ are used; `sigma` applies a
  Gaussian taper, not a hard limit.
* The correlation is not divided by the peak observed amplitude
  $A_\mathrm{obs}$.  The centroid is a ratio and does not depend on the scale
  of either trace.
* The gradient is that of the centroid, obtained by autograd.  It is not the
  gradient of Luo & Schuster, who differentiate the connective function
  (eq. 3) and back-propagate the pseudo-residual of eq. 8b.
* The weighted-norm criterion $\phi_W = \|W\cdot C\|_2^2$ proposed by van
  Leeuwen & Mulder (2010, eq. 12, weights of eqs. 14–15) is not implemented.
  Their picking misfit $\phi_{\max} = (\Delta t)^2$ (eq. 9) has no factor 1/2.
* Gao et al. (2023, eq. 10) shift the synthetic trace, which changes the sign
  of the lag and not the misfit.
* `dt` defaults to 1, which gives the misfit in samples squared.
  `reduction="mean"` (default) divides the sum of eq. 4 by the number of
  traces.
* A trace pair whose correlation has no positive value gives $\tau^\star=0$.
* The mask is applied as a mute to both data sets before the correlation;
  traces that are masked everywhere are left out.

Related work, not checked against the original papers: Wang et al. (2024)
use a softmax of $c(\tau)$ as weights of a similar centroid, and Marquering
et al. (1999) treat cross-correlation traveltimes at finite frequency.
Neither is implemented here.

## When to use

* Cycle-skipped data in which the kinematic information is in the position of
  the correlation peak.
* Building starting models for subsequent waveform inversion.

## API

```python
from sweepx.loss import CrossCorrelationTraveltimeLoss
loss = CrossCorrelationTraveltimeLoss(
    dt=1e-3, power=4.0, sigma=200.0,
)(syn, obs)
```

## Tests

`tests/loss/test_traveltime.py` checks:

* perfect match → 0,
* recovery of a known integer-sample Ricker shift to within ~0.5 dt
  (`power=8`, `sigma=200`),
* monotone growth with shift magnitude,
* finite & non-zero gradients,
* `module == functional` alias,
* parameter validation.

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
  sensitivity kernels for finite-frequency traveltimes.*
  **Geophys. J. Int.** 137 (3), 805-815.
  doi:[10.1046/j.1365-246x.1999.00837.x](https://doi.org/10.1046/j.1365-246x.1999.00837.x)
* Wang, S., Song, P., Tan, J., Xia, D., Zhao, B. & Mao, S. (2024).
  *Differentiable Traveltime Misfit for Wave-Equation Tomography.*
  85th EAGE Annual Conference & Exhibition, Oslo, Norway, Expanded
  Abstracts, 1-5.
  doi:[10.3997/2214-4609.202410170](https://doi.org/10.3997/2214-4609.202410170)
