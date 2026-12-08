# Normalised Integration Method (NIM)

`NIMLoss` replaces each trace by its normalised running energy, a monotone
function of time between 0 and 1, and compares the synthetic and observed
ones in the least-squares sense (Donno, Chauris & Calandra 2013).

## Definition

| Quantity | Formula | Paper |
|---|---|---|
| Objective | $J_\mathrm{NIM} = \tfrac12\sum_x\int_0^T\bigl(Q(P) - Q(P^\mathrm{obs})\bigr)^2\,dt$ | Donno et al. 2013, eq. 1.1 |
| Normalised integral | $Q(P)(t) = \dfrac{\int_0^t P^2(\tau)\,d\tau}{\int_0^T P^2(\tau)\,d\tau}$, $Q\to1$ as $t\to T$ | Donno et al. 2013, eq. 1.2 |

The positive function applied before the integration is selectable:

| `positive=` | Function | Paper |
|-------------|----------|-------|
| `"square"` (default) | $P^2$ | Donno et al. 2013, eq. 1.2 |
| `"abs"`     | $\lvert P\rvert$ | mentioned in the text after eq. 1.3 |
| `"linear"`  | $P + c$ ($c \ge \max\lvert P\rvert$) | not in Donno et al. (2013) |
| `"exp"`     | $\exp(P)$ | not in Donno et al. (2013) |

$\int(Q_\mathrm{syn}-Q_\mathrm{obs})^2\,dt$ is the squared L2 distance between
the two cumulative functions.  The 1-Wasserstein distance between the
normalised densities is $\int\lvert Q_\mathrm{syn}-Q_\mathrm{obs}\rvert\,dt$,
a different quantity.  Because $Q$ is monotone, the misfit keeps growing with
the time shift of an event beyond half a period, where the L2 waveform misfit
stops growing.

## Differences from the paper

* $Q$ is a cumulative sum that includes the current sample, so its last
  value is 1.  The time integral of eq. 1.1 is evaluated with the
  trapezoidal rule and multiplied by `dt`.
* `dt` defaults to 1 (integral in samples).  `reduction="mean"` (default)
  divides the sum over traces of eq. 1.1 by the number of traces.
* The normalising sum of eq. 1.2 has a floor of `1e-12`.  A trace whose
  summed positive signal is below it gives $Q(T) < 1$.
* `positive="linear"` and `positive="exp"` are not in the paper.  The
  envelope, which the paper mentions, is not implemented.  For `"linear"`
  without `c`, the offset is the largest absolute value of the synthetic and
  observed traces of the call plus `1e-6`; it depends on the synthetic data
  and is differentiated.
* The gradient is obtained by automatic differentiation of eq. 1.1; the
  adjoint source of eq. 1.3 is not coded separately.
* The mask is applied as a mute to both data sets before $Q$ is formed;
  traces that are masked everywhere are left out.
* The paper refers to Liu et al. (2011) and Chauris et al. (2012) for the
  method.  Neither paper is in the reference library; the implementation is
  not checked against them, and none of their figures is reproduced.

## Figures of the paper

[Normalised integration method](../examples/nim_donno2013.ipynb) reproduces Figures 1 and 2 of Donno et al. (2013). As in the paper, the least-squares objective of a cross-hole experiment has local minima besides the true velocity of 2500 m/s, whereas the NIM objective has a single minimum there. Above 4600 m/s the NIM objective decreases slightly, while the paper's keeps increasing; the cause is not known.

![NIM and least-squares objective functions against the velocity of the anomaly](../examples/figures/nim_donno2013_objective.png)

## API

```python
from sweepx.loss import NIMLoss, nim_loss
NIMLoss(positive="square", dt=1e-3)(syn, obs)
nim_loss(syn, obs, positive="linear", dt=1e-3)
```

## Tests

`tests/loss/test_nim.py` checks:

* zero for identical signals across all four positive transforms,
* monotone growth in the shift of a Gaussian wavelet,
* equality with the explicit CDF-difference formula,
* NIM keeps growing past the half-wavelength shift where L2 starts to drop,
* gradients flow,
* parameter validation.

## References

* Chauris, H., Donno, D. & Calandra, H. (2012). *Velocity estimation with
  the normalized integration method.*  74th EAGE Conference & Exhibition,
  W020.
  doi:[10.3997/2214-4609.20148721](https://doi.org/10.3997/2214-4609.20148721)
  (not in the reference library)
* Donno, D., Chauris, H. & Calandra, H. (2013). *Estimating the background
  velocity model with the normalized integration method.*  75th EAGE
  Conference & Exhibition.
  doi:[10.3997/2214-4609.20130411](https://doi.org/10.3997/2214-4609.20130411)
* Liu, J., Chauris, H. & Calandra, H. (2011). *The normalized integration
  method - an alternative to full waveform inversion?*  Near Surface 2011,
  17th EAGE European Meeting of Environmental and Engineering Geophysics,
  B07.
  doi:[10.3997/2214-4609.20144373](https://doi.org/10.3997/2214-4609.20144373)
  (not in the reference library)
