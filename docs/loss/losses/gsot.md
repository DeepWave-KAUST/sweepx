# Graph-space optimal transport (GSOT) misfit

`GSOTLoss` treats each sampled trace as a point cloud $(t_i, d_i)$ in the
time-amplitude plane and solves the assignment problem between the
synthetic and the observed cloud (Métivier et al. 2019), for $p = 2$.

## Definition

| Quantity | Formula | Paper |
|---|---|---|
| Point clouds | $u_i = (t_i, d_{\mathrm{cal},i})$, $v_i = (t_i, d_{\mathrm{obs},i})$ | Métivier et al. 2019, eq. 32 |
| Assignment problem | $W_p(\mu,\nu)^p = \dfrac1K \min_{\sigma\in S(K)} \sum_{i=1}^K \lVert u_i - v_{\sigma(i)}\rVert^p$ | eq. 16 |
| Misfit of one trace | $h_{W_p} = K\,W_p^p = \sum_i \lvert t_i - t_{\sigma^*(i)}\rvert^p + \lvert d_{\mathrm{cal},i} - d_{\mathrm{obs},\sigma^*(i)}\rvert^p$ | eqs. 31, 33 |
| Scaled cost | $c^\eta_{ij} = \lvert t_i - t_j\rvert^p + \lvert\eta\,(d_{\mathrm{cal},i} - d_{\mathrm{obs},j})\rvert^p$, $\ h_{W_p} = \sum_i c^\eta_{i\sigma^*(i)}$ | eqs. 89–90 |
| Scaling | $\eta = \Delta T / A$, $A$ = largest amplitude range of the two traces | eqs. 92, 88 |
| Adjoint source | $\partial h_{W_p}/\partial d_{\mathrm{cal},k} = p\,\eta^p\,\lvert d_{\mathrm{cal},k} - d_{\mathrm{obs},\sigma^*(k)}\rvert^{p-2}(d_{\mathrm{cal},k} - d_{\mathrm{obs},\sigma^*(k)})$ | eq. 91 (eq. 70 for $\eta = 1$) |
| Trace weights (not applied here) | $w_\mathrm{obs} = \dfrac1T\displaystyle\int_0^T \lvert d_\mathrm{obs}(t)\rvert^2\,\mathrm dt$ | eqs. 98–99 |

Equation numbers follow the HAL version of Métivier et al. (2019)
(hal-02325618).

The code uses the cost

$$
c_{ij} = \eta_c\,(t_i - t_j)^2 + (d_{\mathrm{syn},i} - d_{\mathrm{obs},j})^2 ,
$$

where $\eta_c$ is the argument `eta`.  This is eq. 90 with
$\eta = \eta_c^{-1/2}$, multiplied by $\eta_c$.

## Differences from the paper

* `eta` multiplies the squared time difference; in eq. 90 $\eta$ multiplies
  the amplitude.  With $\eta = \eta_c^{-1/2}$ the permutation is the same and
  the value is $\eta_c$ times eq. 89, so the loss has units of squared
  amplitude and its gradient is $2\,(d_{\mathrm{syn},i} - d_{\mathrm{obs},\sigma^*(i)})$
  (eq. 70 for $p = 2$; eq. 91 times $\eta_c$).
* With `eta=None`, $\eta_c = (\max|d_\mathrm{obs}| / \Delta T)^2$ for each
  trace, with $\Delta T = n_t\,\Delta t/4$.  This is eq. 92 with $A$ replaced
  by the peak absolute amplitude of the observed trace (eq. 88 uses the
  largest range between the extrema of both traces) and a default $\Delta T$
  of a quarter of the trace.  The paper gives no default for $\Delta T$; it
  is the largest time shift expected and is chosen by the user.
* Only $p = 2$ is implemented.
* The trace weights of eqs. 98–99 are not applied.  With `eta=None` each
  trace carries the factor $\max|d_\mathrm{obs}|^2/\Delta T^2$ relative to
  eq. 89.
* The assignment is solved exactly with
  `scipy.optimize.linear_sum_assignment` ($O(n_t^3)$; decimate long traces).
  The paper uses the auction algorithm with $\varepsilon$-scaling
  (section 4.2), which is approximate.
* `max_shift_samples=k` forbids assignments with $|i-j| > k$.  The paper has
  no such constraint; restricting the displacement is mentioned as a
  perspective in its section 6.
* The mask is applied as a mute and fully masked traces are skipped.
  `reduction="mean"` averages over the live traces; eq. 30 is a sum over
  sources and receivers.
* Métivier et al. (2018) is a different method: the trace is mapped to a
  Gaussian-smoothed graph on a 2-D (time, amplitude) grid (their
  eqs. 16–17), and the graphs are compared with a Wasserstein distance on
  that grid (their eq. 19).  It has no assignment problem and is not what
  `GSOTLoss` computes.

## Solver / differentiability

* The permutation $\sigma^*$ is computed by SciPy on the detached cost
  matrix.
* The loss is then evaluated in PyTorch with $\sigma^*$ fixed.  The
  permutation is piecewise constant in the data (Métivier et al. 2019,
  section 3.2.1), so the derivative of this expression is the gradient.
* No positive transform is needed: the amplitude is a coordinate of the
  point cloud.

## Figures of the paper

[Optimal transport misfits of shifted signals](../examples/gsot_metivier2018_2019.ipynb) reproduces Figures 1 to 3 and 6 to 8 of Métivier et al. (2019) with `GSOTLoss`. As in the paper, the GSOT misfit of a noisy wavelet passes from an $L_2$-like curve to a convex one as $\Delta T$ grows, and the crosshole gradient moves the velocity towards the true value in both media, where the $L_2$ gradient has the wrong sign in the faster one. The assignments of Figure 1 and the shapes of Figure 3 appear at larger $\Delta T$ than in the paper. Both figures are matched with $\Delta T$ multiplied by $T/A$, where $T$ is the trace length and $A$ the amplitude range of eq. 88. This amounts to dividing $t$ by $T$ and the amplitudes by $A$ in eq. 90 before the scaling of eq. 92, a normalisation the paper does not state; `GSOTLoss` follows eq. 90 as written. The traces of Figure 6 are reversed in time, as for a time-derivative source, and the legend of Figure 7 swaps the two velocities, probably a typo.

![Noisy Ricker wavelet and GSOT misfit against the time shift for four values of ΔT](../examples/figures/gsot_metivier2018_2019_shift.png)

Jonker & Volgenant (1987) is not in the reference library, so none of its figures is reproduced.

## API

```python
from sweepx.loss import GSOTLoss, gsot_loss
GSOTLoss(eta=None, dt=1e-3, max_shift_samples=None)(syn, obs)
gsot_loss(syn, obs, eta=1e3, dt=1e-3, max_shift_samples=20)
```

## Tests

`tests/loss/test_gsot.py` checks:

* zero for identical inputs,
* growth with small shifts,
* monotone growth across a range of shifts where L2 is not monotone,
* `max_shift_samples=nt` matches the unrestricted assignment,
* a narrow band limits the shift,
* gradients flow,
* parameter validation.

## References

* Métivier, L., Brossier, R., Mérigot, Q. & Oudet, E. (2019). *A graph
  space optimal transport distance as a generalization of Lp distances:
  application to a seismic imaging inverse problem.* **Inverse
  Problems** 35 (8), 085001.
  doi:[10.1088/1361-6420/ab206f](https://doi.org/10.1088/1361-6420/ab206f)
* Métivier, L., Allain, A., Brossier, R., Mérigot, Q., Oudet, E. &
  Virieux, J. (2018). *Optimal transport for mitigating cycle skipping
  in full-waveform inversion: A graph-space transform approach.*
  **Geophysics** 83 (5), R515-R540.
  doi:[10.1190/geo2017-0807.1](https://doi.org/10.1190/geo2017-0807.1)
* Jonker, R. & Volgenant, A. (1987). *A shortest augmenting path
  algorithm for dense and sparse linear assignment problems.*
  **Computing** 38 (4), 325-340.
  doi:[10.1007/BF02278710](https://doi.org/10.1007/BF02278710)
