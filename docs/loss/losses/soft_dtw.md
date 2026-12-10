# Soft-DTW misfit

`SoftDTWLoss` compares each synthetic trace with the observed one by
soft dynamic time warping (Cuturi & Blondel 2017), used as an FWI misfit by
Chen, Peter & Ravasi (2022).  By default it returns the divergence form
divided by the trace length.  `penalty` adds the penalisation term of
Chen et al. (2022), eq. 8, `sharp` replaces soft-DTW by the sharp soft-DTW
of Blondel, Mensch & Vert (2021), and `band` restricts the alignments to a
window around the diagonal.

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
| Sharp soft-DTW (`sharp=True`) | $\mathrm{sharp}_\gamma = \langle E, \Delta\rangle$: the directional derivative above with $I = \Delta$ | Blondel, Mensch & Vert 2021, eq. 14 |
| Gradient of the sharp soft-DTW | $E + \nabla^2\mathrm{dtw}_\gamma\,\Delta$: the gradient of $\phi$ above with $I = \Delta$, plus $E$ | Blondel et al. 2021, eq. 15 |
| Sharp divergence (`sharp=True`, default `divergence`) | $S_\gamma(x,y) = \mathrm{sharp}_\gamma(x,y) - \tfrac12[\mathrm{sharp}_\gamma(x,x) + \mathrm{sharp}_\gamma(y,y)]$ | Blondel et al. 2021, section 3 (unnumbered) |
| Window (`band` $=r$) | $r_{i,j} = \infty$ for $\lvert i - j\rvert > r$ | Sakoe & Chiba 1978, eq. 21 |

Equation numbers follow the arXiv version of Cuturi & Blondel
(arXiv:1703.01541) and the published version of Chen et al. (2022).  The divergence is
zero for $x = y$ by construction.  Blondel, Mensch & Vert (2021, Proposition 3)
prove that it is non-negative and zero only for $x = y$ for two other costs
(their eqs. 11 and 12); for the squared Euclidean cost used here they prove
only that $x = y$ is a stationary point (Proposition 4) and conjecture
non-negativity.

The sharp soft-DTW is the cost of the expected alignment, without the
entropy term that soft-DTW adds to it.  The same holds for the sharp
divergence: $x = y$ is a stationary point (Proposition 4), and $S_\gamma$
tends to the DTW divergence as $\gamma \to 0$ and to the mean-cost
divergence (the cost averaged uniformly over all alignments) as
$\gamma \to \infty$ (Proposition 5).

## Options

| Argument | Meaning |
|---|---|
| `gamma` | smoothing $\gamma$ (default 1) |
| `divergence` | `True` (default): $D_\gamma$; `False`: $\mathrm{dtw}_\gamma$ |
| `normalize_by_length` | divide by $n_t$ (default `True`) |
| `penalty` | $\lambda$ of eq. 8 (default 0); needs `divergence=False` |
| `sharp` | `True`: sharp soft-DTW (with `divergence`, the sharp divergence); default `False`; not with `penalty` |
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
* The cost is $(x_i - y_j)^2$, as in Cuturi & Blondel (2017) and Chen et
  al. (2022).  Blondel et al. (2021) use $\tfrac12(x_i - y_j)^2$ (their
  cost (1)); since $\mathrm{dtw}_{2\gamma}(2C) = 2\,\mathrm{dtw}_\gamma(C)$,
  and the same for the sharp soft-DTW and the divergences, their $\gamma$
  corresponds to `gamma` $= 2\gamma$ here, with twice their value.
* Eq. 15 of Blondel et al. (2021) writes the gradient of the sharp soft-DTW
  as $E + \tfrac1\gamma\nabla^2\mathrm{dtw}_\gamma\,C$, with $\nabla^2$ defined
  without the factor $1/\gamma$ (their algorithm 4 and eq. B.6,
  $\nabla^2 = -\mathrm{Cov}$).  It is the same gradient; the directional
  backward recursion here includes $1/\gamma$.
* `sharp=True` with `penalty > 0` raises: eq. 8 is defined for
  $\mathrm{dtw}_\gamma$.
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

* The divergences hardly penalise oscillations from sample to sample: for a
  series plus an alternating perturbation of amplitude 0.1, the soft-DTW and
  sharp divergences (`gamma=20`) are 0.013, against 2.5 for the sum of squared
  differences.  Minimised to convergence, an interpolation between two series
  oscillates (see [Figures of the paper](#figures-of-the-paper)).
* The forward and backward recursions each take $O(n_t^2)$ time and memory
  per trace, and the divergence form evaluates them for three cost
  matrices, in one batched recursion.  On a CPU,
  one trace of 2001 samples takes about 1.3 s forward and 1.6 s backward
  (`divergence=False`).  `penalty > 0` adds a directional forward and a
  directional backward recursion, about 60 % more time.  `sharp` needs the
  same two recursions: value and gradient of two traces of 251 samples take
  0.51 s against 0.29 s without it.  `band` does not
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

[Interpolating two time series with soft-DTW, sharp soft-DTW and their divergences](../examples/sharp_soft_dtw_blondel2021.ipynb) reproduces Figure 4 of Blondel, Mensch & Vert (2021) with `gamma` doubled for their cost (1) and the stopping rule of their code (`tol=1e-3`, at most 200 L-BFGS iterations). Seven of the eight panels agree with the paper; in the sharp divergence panel two curves have narrow spikes where the paper's are smooth. Run to convergence, the soft-DTW and sharp divergence panels oscillate from sample to sample between the two series, at an objective 2 to 10 % lower: the smooth panels of the paper depend on stopping early.

![Interpolation between two ArrowHead series with soft-DTW, the sharp soft-DTW, the mean cost, DTW and their divergences](../examples/figures/sharp_soft_dtw_blondel2021.png)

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
  algorithm 1, with and without the window;
* the sharp soft-DTW and its gradient (eqs. 14 and 15) against automatic
  differentiation, to second order, through algorithm 1 written cell by
  cell, with and without the window;
* that the sharp divergence is zero and stationary at $x = y$
  (Proposition 4), and tends to the DTW divergence for $\gamma = 10^{-8}$
  and to the mean-cost divergence for $\gamma = 10^7$ (Proposition 5).

`tests/loss/test_gradient_fd.py` checks the gradient with `band`, with
`penalty`, with both, and with `sharp` against finite differences.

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
