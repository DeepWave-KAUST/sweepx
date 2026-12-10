# Weighted norm of the correlation

`WeightedCorrelationLoss` multiplies the cross-correlation of each synthetic
trace with the observed one by a weight that depends on the lag and returns
the squared norm of the product (van Leeuwen & Mulder 2010).  The linear
weight penalises correlation energy away from zero lag; the Gaussian weight
measures the energy near zero lag.  Unlike the picked shift of
[`CrossCorrelationTraveltimeLoss`](traveltime.md), the misfit does not need
the maximum of the correlation to lie at the true shift, so a phase rotation
between the source spectra does not move its minimum.

## Definition

| Quantity | Formula | Paper |
|---|---|---|
| Correlation | $C(\tau) = \int d_\mathrm{obs}(t+\tau)\,d_\mathrm{syn}(t)\,dt$ | van Leeuwen & Mulder 2010, eq. 6 |
| Misfit | $\phi_W = \lVert W\cdot C\rVert_2^2 = \int W(\tau)^2 C(\tau)^2\,d\tau$ | eq. 12 |
| Linear weight, `weight="linear"` | $W^{(1)}_{t_0}(\tau) = \Pi_{t_0}(\tau)\,\tau$, $\ \Pi_{t_0}(\tau) = 1$ for $\lvert\tau/t_0\rvert \le 1$, 0 otherwise; minimised | eq. 14 |
| Gaussian weight, `weight="gaussian"` | $W^{(2)}_{t_0}(\tau) = e^{-(\tau/t_0)^2}$; maximised in the paper, the loss returns $-\phi_W$ | eq. 15 |
| One shifted event | $\phi_W(\Delta T) = \int B(t+\Delta T)\,\chi(t)\,dt$, $B = W^2$, $\chi = F^2$, $F$ the correlation of the two source signatures | eqs. 13 and A4 |
| Linear weight, even $\chi$ | $\phi_{W^{(1)}}(\Delta T) = \Delta T^2\lVert F\rVert_2^2 + \lVert W^{(1)}\cdot F\rVert_2^2$ | eqs. 16 and A7 |
| Adjoint source | $\partial\phi_W/\partial d_\mathrm{syn}(t) = 2\int W(\tau)^2 C(\tau)\,d_\mathrm{obs}(t+\tau)\,d\tau$ | eq. B3 (without the factor 2) |

$\chi$ is even when the source spectra are equal or differ by a phase
rotation of $\pi/2$ (or a factor $i\omega$).  Then zero shift is a minimum of
the linear-weight misfit and a maximum of the Gaussian-weight one
(Appendix A).  Discretely, $C(\tau_k) = \sum_t d_\mathrm{syn}(t)\,
d_\mathrm{obs}(t+\tau_k)\,dt$ for $\tau_k = k\,dt$,
$k = -(n_t-1),\dots,n_t-1$, by zero-padded FFTs, and
$\phi_W = \sum_k W(\tau_k)^2 C(\tau_k)^2\,dt$.  The gradient is that of
the sum, from autograd.

## Options

| Argument | Meaning |
|---|---|
| `t0` | width $t_0$ of the weight, in the units of `dt` (required) |
| `weight` | `"linear"` (default) or `"gaussian"` |
| `dt` | sampling interval (default 1: lags and $t_0$ in samples) |

## Differences from the paper

* `weight="gaussian"` returns $-\phi_W$; the paper maximises $\phi_W$.
* Neither the correlation nor the misfit is normalised, as in the paper.
  $\phi_W$ is proportional to the squared amplitude of each trace.  With the
  Gaussian weight a larger synthetic amplitude always lowers the loss, so
  the misfit is meant for traveltime and not for amplitudes.
* The paper's eq. B3 has no factor 2; the gradient here is the derivative of
  the returned value.
* Appendix A states that zero shift is the only stationary point for the
  Gaussian weight.  This holds for a weight wider than the correlation
  of the source signatures.  For $t_0$ = 0.01 s, 10 Hz wavelets and spectra
  rotated by $\pi/2$, the misfit has two maxima at $\pm$0.022 s and a
  minimum at zero shift, as the paper's Figure 2c shows ("local maxima,
  indicating that $t_0$ is too small").
* The mask is applied as a mute and fully masked traces are skipped.
  `reduction="mean"` averages over the live traces.

## Cost and limits

* One correlation by FFT per trace, $O(n_t\log n_t)$, and its weighted sum;
  about the cost of `CrossCorrelationTraveltimeLoss`.
* $t_0$ sets the largest lag over which events interact.  With the linear
  weight the misfit is a parabola in the shift only while the correlation
  stays inside $\lvert\tau\rvert \le t_0$; beyond that the window cuts it and
  the misfit decreases again.  A short $t_0$ with the Gaussian weight tends
  to the picking approach (section 3.2.2 of the paper) and has its local
  maxima.
* With several events per trace the correlation contains cross terms
  between them, which the weight treats like any other lag.  The paper
  analyses one event.

## Figures of the paper

[Picked shift and weighted correlation norms with unequal source spectra](../examples/traveltime_vanleeuwen2010.ipynb) reproduces panels (b) and (c) of Figures 1 to 3 and Figure 4 of van Leeuwen & Mulder (2010). As in the paper, the linear-weight misfit is a parabola with its minimum at zero shift for equal spectra and for rotations by $\pi/2$ and $\pi/3$; the Gaussian-weight misfit has one maximum at zero shift for $t_0$ = 1 and 0.1 s and the local maxima of the paper's figures for $t_0$ = 0.01 s, with heights within about 0.01 of the paper's for Figures 1c and 2c. For the rotation by $\pi/3$ the two maxima are the mirror image of the paper's Figure 3c, as if the rotation had the opposite sign; the paper does not give the sign, and the sign used fits its Figure 3a. The adjoint sources of Figure 4 have the extrema of the paper's at the same times to within about 5 ms when the modelled waveform arrives at 5.1 s and the observed one at 5.0 s (the paper gives neither time); a phase rotation of the modelled waveform rotates the adjoint sources of the weighted norms, as the caption states.

![Weighted norms of the correlation against the shift for equal and phase-rotated spectra](../examples/figures/traveltime_vanleeuwen2010_weighted.png)

The FBI transform of the correlation (panels d, eq. 17), the sensitivity kernels (Figures 5 to 7) and the cross-well inversions (Figures 8 and 9) are not reproduced.

## API

```python
from sweepx.loss import WeightedCorrelationLoss, weighted_correlation_loss
# linear weight, lags up to 0.5 s at dt = 1 ms
loss = WeightedCorrelationLoss(t0=0.5, dt=1e-3)(syn, obs)
# Gaussian weight (returns minus the norm)
loss = weighted_correlation_loss(syn, obs, t0=0.1, weight="gaussian", dt=1e-3)
```

## Tests

`tests/loss/test_paper_eqs_weighted_corr.py` compares with the paper:

* eqs. 6 and 12 with both weights against a sample-by-sample sum;
* eq. 13 for shifted source signatures with spectra equal or rotated by
  $\pi/2$ and $\pi/3$, and eq. 16 for the linear weight;
* zero shift as the extremum of Appendix A for wide weights, and the two
  maxima of the paper's Figure 2c for $t_0$ = 0.01 s;
* the adjoint source against eq. B3 with the factor 2;
* the amplitude scaling and the validation of the arguments.

`tests/loss/test_gradient_fd.py` checks the gradient with both weights
against finite differences, and `tests/loss/test_mask_and_dead_traces.py`
the mask.

## References

* van Leeuwen, T. & Mulder, W. A. (2010). *A correlation-based misfit
  criterion for wave-equation traveltime tomography.*
  **Geophys. J. Int.** 182 (3), 1383-1394.
  doi:[10.1111/j.1365-246X.2010.04681.x](https://doi.org/10.1111/j.1365-246X.2010.04681.x)
* Luo, Y. & Schuster, G. T. (1991). *Wave-equation traveltime inversion.*
  **Geophysics** 56 (5), 645-653.
  doi:[10.1190/1.1443081](https://doi.org/10.1190/1.1443081)
