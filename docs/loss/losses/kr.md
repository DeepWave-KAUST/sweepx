# Bounded Kantorovich-Rubinstein norm (Métivier 2016)

`KantorovichRubinsteinLoss` compares whole shot gathers, as functions of
receiver position and time, with the bounded Kantorovich-Rubinstein (KR)
norm of Métivier et al. (2016).  It is the dual form of the
Wasserstein-1 distance with an extra bound on the potential, so it needs
neither positive data nor equal total amplitude.

## Definition

| Quantity | Formula | Paper |
|---|---|---|
| Wasserstein-1, dual form | $W^1(f,g) = \max_{\varphi\in\mathrm{Lip}_1}\displaystyle\int \varphi(x)\,(f(x)-g(x))\,dx$ | Métivier et al. 2016, eq. 5 |
| 1-Lipschitz for the $\ell_1$ distance | $\lvert\varphi(x)-\varphi(y)\rvert \le \lVert x-y\rVert_1$ | eqs. 4, 6 |
| Bound | $\lvert\varphi(x)\rvert \le c$ | eq. 9 |
| Bounded KR norm of one gather | $\widetilde W^1(d_\mathrm{cal}, d_\mathrm{obs}) = \max_{\varphi\in\mathrm{BLip}_1}\displaystyle\iint \varphi(x_r,t)\,(d_\mathrm{cal}-d_\mathrm{obs})(x_r,t)\,dx_r\,dt$ | eqs. 10, 13 |
| Misfit | $f(m) = \sum_s \widetilde W^1(d^s_\mathrm{cal}[m], d^s_\mathrm{obs})$ | eq. 12 |
| Discrete problem | $\max_\varphi \sum_{ij}\varphi_{ij} r_{ij}\,\Delta t\,\Delta x_r$ subject to $\lvert\varphi_{ij}\rvert\le c$, $\lvert\varphi_{i+1,j}-\varphi_{ij}\rvert\le\Delta x_r$, $\lvert\varphi_{i,j+1}-\varphi_{ij}\rvert\le\Delta t$ | eq. 17 (equivalent to eq. 15, appendix A) |
| Solver | SDMM, 50 iterations, $c = 1$ | Algorithm 1, section 3 |
| Linear systems of SDMM | $Q = I + A'^TA'$, block tridiagonal | eq. C.6 |
| Adjoint source | $\partial f/\partial d_\mathrm{cal} = \varphi^*\,\Delta t\,\Delta x_r$, $\varphi^*$ the maximiser | eq. 32 |
| Without the Lipschitz constraint | $\varphi^*_{ij} = c\,\operatorname{sign}(r_{ij})$ | eq. 33 |

$r = d_\mathrm{cal} - d_\mathrm{obs}$; $i$ runs over receivers and $j$ over
time samples.

## Implementation

* One gather per shot and component, receivers in spatial order with
  spacing `dx`.
* The linear programme is solved by SDMM (Combettes & Pesquet 2011) with
  the splitting $f_1 = -h + \iota_{\lvert\varphi\rvert\le c}$, $L_1 = I$,
  and $f_2 = \iota_K$ (the unit box), $L_2 = A'$, the two difference blocks
  of eq. 23 divided by $\Delta x_r$ and $\Delta t$.
* The matrix of the linear systems is then $I + L_x/\Delta x_r^2 +
  L_t/\Delta t^2$ (eq. C.6), with $L$ the 1-D Laplacian with Neumann ends.
  The DCT-II diagonalises it along each axis, so each solve is exact and
  costs two forward and two inverse FFTs of the gather.
* SDMM starts from zero and runs `n_iter` iterations (default 50, as in
  the paper).  The step is $\gamma = \mathrm{step}\cdot c/\max\lvert
  r\rvert$ per gather (default `step=10`).
* The value is $\sum\varphi\,r\,\Delta t\,\Delta x_r$ for the last iterate
  and the gradient is $\varphi\,\Delta t\,\Delta x_r$ (eq. 32).  This is
  the exact gradient of the converged maximum (Danskin's theorem), not the
  derivative of the value after `n_iter` iterations.
* `potential(syn, obs)` returns $\varphi$ in the canonical layout.

## Differences from the paper

* The bound $\lvert\varphi\rvert\le c$ is applied in the proximity operator
  of the linear term rather than as a block of $A$ (eq. 23).  This gives the
  matrix of eq. C.6; with the bound in $A$ the diagonal would carry
  $1 + 1/c^2$, which eq. C.6 does not have.  Both splittings converge to the
  same maximum.
* Eq. B.3 is the proximity operator of $+h$; for the maximisation the
  residual is added, not subtracted.
* The linear systems are solved with the DCT instead of the block cyclic
  reduction of appendix C (same matrix, exact in both cases).
* The paper uses $c = 1$ together with "a scaling of the residuals" whose
  factor it does not give.  The converged maximum does not depend on that
  factor; the value after a fixed number of iterations does.  Here the
  scaling is fixed by `step`: on the cross-well example of the paper's
  Fig. 6 (time in s, depth in km), 50 iterations reach 96–98 % of the
  maximum with `step=10`, 61–83 % with `step=1` and 81–100 % with
  `step=100`, unevenly across models.
* $\Delta x_r$ and $\Delta t$ enter the constraints as they are, so their
  units set the relative weight of offset and time in the $\ell_1$
  distance.  The paper does not state its units (its figures use km and s).
* Where the residual vanishes over a region the maximiser is not unique;
  SDMM started from zero returns one of the maximisers.
* `reduction="none"` returns $\varphi\,r\,\Delta t\,\Delta x_r$ per sample
  (its sum over a gather is $\widetilde W^1$), `"sum"` is eq. 12 summed over
  shots and components, and `"mean"` (default) divides that by the number
  of samples of the live traces.
* `mask` is applied as a mute to both data sets.  A trace masked everywhere
  stays in the gather with zero residual, so receiver distances are kept;
  it is left out of the mean.
* The value is piecewise linear in the residual; second derivatives are not
  provided.

## Figures of the paper

[Bounded Kantorovich-Rubinstein norm of cross-well gathers](../examples/kr_metivier2016.ipynb) reproduces Figures 2 to 6 of Métivier et al. (2016) with `KantorovichRubinsteinLoss`, with data from the exact 2-D Green's function and the source term read from the residual of Figure 4. The $L_2$ curve and the KR curves after 25 and 50 iterations of Figure 6 match the paper's, including the local minimum at 1760 m/s and the decrease of the misfit above 2160 m/s; both remain when SDMM is run to convergence, so the KR misfit is not convex in this range. The curves after 5 and 10 iterations and the amplitude of $\varphi$ after 50 iterations (Figures 2, 4 and 5) differ from the paper's; they depend on the residual scaling, which the paper does not give.

![L2 and KR misfits against the velocity of a homogeneous cross-well model](../examples/figures/kr_metivier2016_velocity.png)

## API

```python
from sweepx.loss import KantorovichRubinsteinLoss, kantorovich_rubinstein_loss
loss = KantorovichRubinsteinLoss(dt=0.004, dx=0.025)   # s and km; c=1, 50 iterations
loss(syn, obs)
loss.potential(syn, obs)                               # phi, the adjoint source / (dt dx)
kantorovich_rubinstein_loss(syn, obs, dt=0.004, dx=0.025, n_iter=200)
```

## Tests

`tests/loss/test_paper_eqs_ot.py` compares the loss with the maximum of
eq. 17 computed by the dual simplex method (HiGHS):

* the value per (shot, component) gather equals the maximum of eq. 17,
* the gradient is the maximiser times $\Delta t\,\Delta x_r$ (eq. 32), and
  the derivative of the exact maximum is the exact maximiser,
* with neighbour bounds much larger than $2c$, $\varphi = c\,\mathrm{sign}(r)$
  (eq. 33),
* one trace with a zero-sum residual and an inactive bound gives the
  Wasserstein-1 distance of eq. 5,
* positive homogeneity and symmetry, reductions, masked traces,
* the DCT solve against a dense solve of eq. C.6,
* parameter validation.

`tests/loss/test_gradient_fd.py` leaves the loss out: its gradient is the
derivative of the converged maximum, not of the value after `n_iter`
iterations.

## References

* Métivier, L., Brossier, R., Mérigot, Q., Oudet, E. & Virieux, J. (2016).
  *Measuring the misfit between seismograms using an optimal transport
  distance: application to full waveform inversion.* **Geophys. J. Int.**
  205 (1), 345-377.
  doi:[10.1093/gji/ggw014](https://doi.org/10.1093/gji/ggw014)
* Combettes, P. L. & Pesquet, J.-C. (2011). *Proximal splitting methods in
  signal processing.* In *Fixed-Point Algorithms for Inverse Problems in
  Science and Engineering*, Springer, 185-212.
  doi:[10.1007/978-1-4419-9569-8_10](https://doi.org/10.1007/978-1-4419-9569-8_10)
* Makhoul, J. (1980). *A fast cosine transform in one and two dimensions.*
  **IEEE Trans. Acoust. Speech Signal Process.** 28 (1), 27-34.
  doi:[10.1109/TASSP.1980.1163351](https://doi.org/10.1109/TASSP.1980.1163351)
