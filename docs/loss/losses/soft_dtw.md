# Soft-DTW misfit

`SoftDTWLoss` compares each synthetic trace with the observed one by
soft dynamic time warping (Cuturi & Blondel 2017), used as an FWI misfit by
Chen, Peter & Ravasi (2022).  By default it returns the divergence form
divided by the trace length.  `penalty` adds the penalisation term of
Chen et al. (2022), eq. 8, and `band` restricts the alignments to a window
around the diagonal.

## Definition

| Quantity | Formula | Paper |
|---|---|---|
| Soft minimum | $\min^\gamma\{a_1,\dots,a_n\} = -\gamma\log\sum_i e^{-a_i/\gamma}$ | Cuturi & Blondel 2017, section 2.1 (unnumbered); Chen et al. 2022, eq. 4 |
| Soft-DTW | $\mathrm{dtw}_\gamma(x,y) = \min^\gamma\{\langle A, \Delta(x,y)\rangle,\ A\in\mathcal A_{n,m}\}$ | Cuturi & Blondel 2017, section 2.1 (unnumbered); Chen et al. 2022, eq. 3 |
| Sample cost | $\Delta_{ij} = (x_i - y_j)^2$ | Chen et al. 2022, text after eq. 1 |
| Forward recursion | $r_{i,j} = \Delta_{ij} + \min^\gamma\{r_{i-1,j-1}, r_{i-1,j}, r_{i,j-1}\}$, $\ r_{0,0}=0$, $r_{i,0}=r_{0,j}=\infty$, $\ \mathrm{dtw}_\gamma = r_{n,m}$ | Cuturi & Blondel 2017, algorithm 1 (lines 2, 5); Chen et al. 2022, eq. 6 |
| Backward recursion (gradient) | $e_{i,j} = e_{i+1,j}a_{i,j} + e_{i,j+1}b_{i,j} + e_{i+1,j+1}c_{i,j}$, $\ a_{i,j} = e^{(r_{i+1,j}-r_{i,j}-\Delta_{i+1,j})/\gamma}$, $b$, $c$ alike; $E = \partial\,\mathrm{dtw}_\gamma/\partial\Delta$ | Cuturi & Blondel 2017, algorithm 2 |
| Divergence (default output) | $D_\gamma(x,y) = \mathrm{dtw}_\gamma(x,y) - \tfrac12[\mathrm{dtw}_\gamma(x,x) + \mathrm{dtw}_\gamma(y,y)]$ | Blondel, Mensch & Vert 2021, section 3 (unnumbered) |
| Penalised distance (`penalty` $=\lambda$) | $\varepsilon_{\gamma,\lambda} = \mathrm{dtw}_\gamma + \lambda\phi$, $\phi = \langle E, I\rangle$ | Chen et al. 2022, eq. 8 |
| Prior | $I_{ij} = (i - j)^2/n_t^2$ | Chen et al. 2022, text after eq. 8; Le Guen & Thome 2019, eq. 3 |
| Directional derivative | $v_{i,j} = I_{ij} + \sum_{p} q_{p}\,v_{p}$ over the three predecessors $p$ of $(i,j)$, $q_p = e^{(r_{i,j} - \Delta_{ij} - r_p)/\gamma}$; $\phi = v_{n,m}$ | Chen et al. 2022, eq. 17; Mensch & Blondel 2018, section 3.4 and algorithm 6 |
| Gradient of $\phi$ | derivative of the backward recursion along $I$: $\dot e_{p} = \sum_c(\dot q_{c,p} e_c + q_{c,p}\dot e_c)$, $\dot q_{c,p} = -q_{c,p}(\dot v_p - \dot v_c + I_c)/\gamma$ | Chen et al. 2022, eqs. 18 and 26; Mensch & Blondel 2018, algorithm 6 |
| Adjoint source | $\partial\varepsilon_{\gamma,\lambda}/\partial f_i = 2\sum_j(\partial\mathrm{dtw}_\gamma/\partial\Delta_{ij} + \lambda\,\partial\phi/\partial\Delta_{ij})(f_i - g_j)$ | Chen et al. 2022, eq. 27 |
| Window (`band` $=r$) | $r_{i,j} = \infty$ for $\lvert i - j\rvert > r$ | Sakoe & Chiba 1978, eq. 21 |

Equation numbers follow the arXiv version of Cuturi & Blondel
(arXiv:1703.01541) and the published version of Chen et al. (2022).  The divergence is
zero for $x = y$ by construction.  Blondel, Mensch & Vert (2021, Proposition 3)
prove that it is non-negative and zero only for $x = y$ for two other costs
(their eqs. 11 and 12); for the squared Euclidean cost used here they prove
only that $x = y$ is a stationary point (Proposition 4) and conjecture
non-negativity.

## Options

| Argument | Meaning |
|---|---|
| `gamma` | smoothing $\gamma$ (default 1) |
| `divergence` | `True` (default): $D_\gamma$; `False`: $\mathrm{dtw}_\gamma$ |
| `normalize_by_length` | divide by $n_t$ (default `True`) |
| `penalty` | $\lambda$ of eq. 8 (default 0); needs `divergence=False` |
| `band` | window $r$ in samples; `None` (default): no window |

## Differences from the paper

* The default output is the divergence $D_\gamma$, not $\mathrm{dtw}_\gamma$.
  Cuturi & Blondel (2017) and Chen et al. (2022) use $\mathrm{dtw}_\gamma$,
  which can be negative.  `divergence=False` gives $\mathrm{dtw}_\gamma$.
* With `normalize_by_length=True` (default) the value is divided by $n_t$.
  Neither paper has this factor.
* Of the two priors that Chen et al. (2022) give for eq. 8, only
  $I_{ij} = (i - j)^2/n_t^2$ is implemented; $I = C$ (Blondel et al. 2021)
  is not.  The paper does not say which prior its figures use; with
  $I = C$, $\phi \approx \mathrm{dtw}_\gamma$ for small $\gamma$ and the
  normalised maps of its Figure 5 would not change with $\lambda$.
* `penalty > 0` requires `divergence=False`: eq. 8 is defined for
  $\mathrm{dtw}_\gamma$.
* `band` is in neither paper.
* Both recursions run over the anti-diagonals $i + j = k$, whose cells do
  not depend on each other; Cuturi & Blondel (2017) loop over $i$ and $j$.
  The cells and their values are the same.
* $\gamma$ has the units of the squared amplitude and the data are not
  normalised, so the effect of the default `gamma=1` depends on the
  amplitude scale of the data.
* The soft minimum is evaluated with `logsumexp`, which serves the same
  purpose as the overflow-free form of Chen et al. (2022), eq. 5.
* The mask is applied as a mute and fully masked traces are skipped.
  `reduction="mean"` averages over the live traces.

## Cost and limits

* The forward and backward recursions each take $O(n_t^2)$ time and memory
  per trace, and the divergence form evaluates them three times.  On a CPU,
  one trace of 2001 samples takes about 1.3 s forward and 1.6 s backward
  (`divergence=False`).  `penalty > 0` adds a directional forward and a
  directional backward recursion, about 60 % more time.  `band` does not
  reduce the cost: the cells outside the window are computed and
  discarded.
* The expected alignment matrix $E$ (Cuturi & Blondel 2017, section 2.3;
  the warping path of Chen et al. 2022, Figures 7 and 8) is the gradient of
  $\mathrm{dtw}_\gamma$ with respect to the cost matrix $\Delta$.
* $\gamma \to 0^+$: classical DTW, which is not differentiable.
* Larger $\gamma$: smoother loss; more alignment paths contribute.
* The effect of $\gamma$ depends on the sampling interval, because the cost
  of an alignment path is a sum over samples while $\gamma$ is fixed.  For
  large $\gamma$ the value is close to the mean cost over all alignment
  paths minus $\gamma\log N$, where the number of paths $N$ grows with
  $n_t$.  In the two-event example of Chen et al. (2022) with
  $\gamma = 100$, the observed times aligned with the synthetic sample at
  1.5 s of Model 1 have a standard deviation of 0.072 s at 10-ms sampling
  and 0.023 s at 1-ms sampling, and at 10 ms the misfit map lacks the
  $L_2$-like cross of their Figure 5g (see
  [Soft-DTW misfit maps and warping paths](../examples/soft_dtw_chen2022.ipynb)).

## Figures of the paper

[Soft-DTW misfit maps and warping paths](../examples/soft_dtw_chen2022.ipynb) reproduces Figures 2 to 8 of Chen, Peter & Ravasi (2022) with `SoftDTWLoss(divergence=False, normalize_by_length=False)`, Figures 5 and 6 for $\lambda = 0$, 9 and 99 with `penalty`, and computes adjoint sources in place of Figures 10, 12 and 14. As in the paper, the soft-DTW misfit is flat around the true model for small $\gamma$ and takes the shape of the $L_2$ misfit for large $\gamma$; the penalty turns the flat map of small $\gamma$ into a basin around the true model; the warping path is sharp for small $\gamma$ and a band along the diagonal for large $\gamma$; and the adjoint source changes abruptly within the event for small $\gamma$. The maps of Figure 5 are computed at 10 ms to keep the run short, which changes the maps for $\gamma = 1$ and 100; at 1 ms (separate run) they agree with the paper for $\lambda = 0$, 9 and 99. The penalty term of the 1-ms sections is about 10 % larger than in the paper's Figure 6, whose traces' length and sampling are not given.

![Soft-DTW misfit maps at 10 ms and sections at 1 ms for three values of gamma](../examples/figures/soft_dtw_chen2022_maps.png)

No figure of Cuturi & Blondel (2017) is reproduced: its figures are sketches and experiments on time-series datasets, and only its algorithms 1 and 2 are used.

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
* the gradient of the backward recursion against finite differences and
  against automatic differentiation through the forward recursion,
* the effect of a larger $\gamma$,
* parameter validation.

`tests/loss/test_paper_eqs_dtw.py` checks:

* `band` against algorithm 1 restricted to the window, and that a window
  covering the whole matrix or `penalty=0` leaves the value unchanged bit
  for bit;
* that the penalty term equals $\lambda$ times the derivative of
  $\mathrm{dtw}_\gamma(\Delta + hI)$ at $h = 0$, by central differences of
  algorithm 1, with and without the window.

`tests/loss/test_gradient_fd.py` checks the gradient with `band`, with
`penalty` and with both against finite differences.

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
  between time series.* **AISTATS**, PMLR 130.
  arXiv:[2010.08354](https://arxiv.org/abs/2010.08354)
* Ma, Y. & Hale, D. (2013). *Wave-equation reflection traveltime
  inversion with dynamic warping and full-waveform inversion.*
  **Geophysics** 78 (6), R223-R233.
  doi:[10.1190/geo2013-0004.1](https://doi.org/10.1190/geo2013-0004.1)
* Mensch, A. & Blondel, M. (2018). *Differentiable dynamic programming for
  structured prediction and attention.* **ICML**, PMLR 80.
  arXiv:[1802.03676](https://arxiv.org/abs/1802.03676)
* Le Guen, V. & Thome, N. (2019). *Shape and time distortion loss for
  training deep time series forecasting models.* **NeurIPS** 32.
  arXiv:[1909.09020](https://arxiv.org/abs/1909.09020)
* Sakoe, H. & Chiba, S. (1978). *Dynamic programming algorithm
  optimization for spoken word recognition.* **IEEE Transactions on
  Acoustics, Speech, and Signal Processing** 26 (1), 43-49.
  doi:[10.1109/TASSP.1978.1163055](https://doi.org/10.1109/TASSP.1978.1163055)
