# Soft-DTW misfit

`SoftDTWLoss` compares each synthetic trace with the observed one by
soft dynamic time warping (Cuturi & Blondel 2017), used as an FWI misfit by
Chen, Peter & Ravasi (2022).  By default it returns the divergence form
divided by the trace length.

## Definition

| Quantity | Formula | Paper |
|---|---|---|
| Soft minimum | $\min^\gamma\{a_1,\dots,a_n\} = -\gamma\log\sum_i e^{-a_i/\gamma}$ | Cuturi & Blondel 2017, section 2.1 (unnumbered); Chen et al. 2022, eq. 3 |
| Soft-DTW | $\mathrm{dtw}_\gamma(x,y) = \min^\gamma\{\langle A, \Delta(x,y)\rangle,\ A\in\mathcal A_{n,m}\}$ | Cuturi & Blondel 2017, section 2.1 (unnumbered); Chen et al. 2022, eq. 2 |
| Sample cost | $\Delta_{ij} = (x_i - y_j)^2$ | Chen et al. 2022, text after eq. 1 |
| Forward recursion | $r_{i,j} = \Delta_{ij} + \min^\gamma\{r_{i-1,j-1}, r_{i-1,j}, r_{i,j-1}\}$, $\ r_{0,0}=0$, $r_{i,0}=r_{0,j}=\infty$, $\ \mathrm{dtw}_\gamma = r_{n,m}$ | Cuturi & Blondel 2017, algorithm 1 (lines 2, 5); Chen et al. 2022, eq. 5 |
| Divergence (default output) | $D_\gamma(x,y) = \mathrm{dtw}_\gamma(x,y) - \tfrac12[\mathrm{dtw}_\gamma(x,x) + \mathrm{dtw}_\gamma(y,y)]$ | Blondel, Mensch & Vert 2021; not checked against the original paper |

Equation numbers follow the arXiv versions (Cuturi & Blondel:
arXiv:1703.01541; Chen et al.: arXiv:2109.04402).  Blondel, Mensch & Vert
(2021) is not in the reference library, so no equation number is given for
the divergence and its stated properties (non-negative, zero only for
$x = y$) have not been verified there.

## Differences from the paper

* The default output is the divergence $D_\gamma$, not $\mathrm{dtw}_\gamma$.
  Cuturi & Blondel (2017) and Chen et al. (2022) use $\mathrm{dtw}_\gamma$,
  which can be negative.  `divergence=False` gives $\mathrm{dtw}_\gamma$.
* With `normalize_by_length=True` (default) the value is divided by $n_t$.
  Neither paper has this factor.
* The penalised distance of Chen et al. (2022), eq. 7
  ($\varepsilon_\gamma + \lambda\langle W^*, I\rangle$), is not implemented;
  the loss corresponds to $\lambda = 0$.
* The gradient comes from automatic differentiation through the recursion,
  not from the backward recursion of Cuturi & Blondel (2017), algorithm 2.
* $\gamma$ has the units of the squared amplitude and the data are not
  normalised, so the effect of the default `gamma=1` depends on the
  amplitude scale of the data.
* The soft minimum is evaluated with `logsumexp`, which serves the same
  purpose as the overflow-free form of Chen et al. (2022), eq. 4.
* The mask is applied as a mute and fully masked traces are skipped.
  `reduction="mean"` averages over the live traces.

## Cost and limits

* The recursion takes $O(n_t^2)$ time and memory per trace, and the
  divergence form evaluates it three times.
* $\gamma \to 0^+$: classical DTW, which is not differentiable.
* Larger $\gamma$: smoother loss; more alignment paths contribute.

## API

```python
from sweepx.loss import SoftDTWLoss, soft_dtw_loss
SoftDTWLoss(gamma=0.1)(syn, obs)
soft_dtw_loss(syn, obs, gamma=0.1, normalize_by_length=True, divergence=False)
```

## Tests

`tests/loss/test_soft_dtw.py` checks:

* small $\gamma$ ⇒ Soft-DTW $\approx 0$ for identical signals,
* growth with shift,
* Soft-DTW is smaller than L2 for shifted Rickers,
* gradient flow,
* the effect of a larger $\gamma$,
* parameter validation.

## References

* Cuturi, M. & Blondel, M. (2017). *Soft-DTW: a differentiable loss
  function for time-series.* **ICML**, PMLR 70, 894-903.
  arXiv:[1703.01541](https://arxiv.org/abs/1703.01541)
* Chen, F., Peter, D. & Ravasi, M. (2022). *Cycle-skipping mitigation
  using misfit measurements based on differentiable dynamic time
  warping.* **Geophysics** 87 (4), R325-R335.
  doi:[10.1190/geo2021-0598.1](https://doi.org/10.1190/geo2021-0598.1)
  (arXiv:[2109.04402](https://arxiv.org/abs/2109.04402))
* Blondel, M., Mensch, A. & Vert, J.-P. (2021). *Differentiable divergences
  between time series.* **AISTATS**, PMLR 130.  (not in the reference
  library)
* Ma, Y. & Hale, D. (2013). *Wave-equation reflection traveltime
  inversion with dynamic warping and full-waveform inversion.*
  **Geophysics** 78 (6), R223-R233.
  doi:[10.1190/geo2013-0004.1](https://doi.org/10.1190/geo2013-0004.1)
