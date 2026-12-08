# Adaptive matching filter (Zhu & Fomel 2016)

`AMFLoss` computes a non-stationary matching filter $f(\gamma, t)$ that
turns the observed trace, stretched by factors $\gamma$, into the synthetic
trace, and penalises the energy of the filter away from $\gamma = 1$
(Zhu & Fomel 2016).  The filter is computed as in the authors' program for
the paper's figures, which stops its conjugate gradients early; the stopping
is part of the misfit.

## Definition

$p$ is the predicted (synthetic) trace and $d$ the observed trace.

| Quantity | Formula | Paper |
|---|---|---|
| Stationary matching filter | $\min_f \bigl\lVert\sum_\gamma d(\gamma t)\,f(\gamma) - p(t)\bigr\rVert^2$ | Zhu & Fomel 2016, eq. 1 |
| Adaptive matching filter | $\min_f \bigl\lVert\sum_\gamma d(\gamma t)\,f(\gamma, t) - p(t)\bigr\rVert^2$ | eq. 2 |
| Shaping-regularised solution | $f = [S(D^TD - \lambda^2 I) + \lambda^2 I]^{-1} S D^T p$, $D$ the data matrix of the stretched traces, $S$ triangle smoothing | eq. 3 |
| Same with $S = HH^T$ | $f = H[H^T(D^TD - \lambda^2 I)H + \lambda^2 I]^{-1} H^T D^T p$ | eq. 4 |
| Misfit | $J = \dfrac12\,\dfrac{\iint [f(\gamma,t)(\gamma-1)]^2\,d\gamma\,dt}{\iint f(\gamma,t)^2\,d\gamma\,dt} = \dfrac12\,\dfrac{\lVert wf\rVert^2}{\lVert f\rVert^2}$, $w = \gamma - 1$ | eqs. 5–6 |
| Adjoint source | $\dfrac{\partial J}{\partial p} = \Bigl(\dfrac{\partial f}{\partial p}\Bigr)^T \dfrac{w^Twf - 2Jf}{f^Tf}$ | eq. 7 |
| Filter derivative | $\Bigl(\dfrac{\partial f}{\partial p}\Bigr)^T = DH[H^T(D^TD - \lambda^2 I)H + \lambda^2 I]^{-1} H^T$ | eq. 8 |

## Implementation

The filter follows Madagascar's `sflpf`, called from the authors' scripts in
`book/tccs/amf`:

* $\gamma$ takes `n_gamma` equally spaced values from `gamma_min` to
  `gamma_max`.  The stretched trace is $d_\gamma(t) = d(t/\gamma)$ ($t$ from
  time zero, the first sample at `t0`), interpolated linearly and zero after
  the end of the trace, and $(Df)(t) = \sum_\gamma d_\gamma(t)\,f(\gamma, t)$.
* $H$ is triangle smoothing of radius `radius` along $t$ and `radius_gamma`
  along $\gamma$, with even reflection at the ends, so $H^T = H$.  The
  default is no smoothing ($H = I$), as in the authors' script for Figure 4.
* $\lambda^2$ is the mean of $d_\gamma(t)^2$ over the samples of
  $(\gamma, t)$.
* With $M = \lambda^2(I - H^2) + HD^TDH$, eq. 4 is $f = Hx$ with
  $Mx = HD^Tp$.  $x$ is the conjugate-gradient iterate from $x = 0$ after at
  most `n_iter` iterations (default 100).  A trace stops earlier when
  $\lVert HD^Tp - Mx_k\rVert^2$ falls below `tol` (default $10^{-6}$) times its
  first value or below `tol` times its previous value.
* Without smoothing, $M = D^TD$ and every vector of the iterations is $D^T$
  applied to a trace.  The iterations then run on traces of `nt` samples with
  the diagonal $a(t) = \sum_\gamma d_\gamma(t)^2$, the filter is
  $f(\gamma, t) = d_\gamma(t)\,\xi(t)$, and eq. 6 is evaluated without
  forming $f$.  The iterates are those of the full system.
* `gradient="exact"` (default) differentiates through the iterations: it is
  the derivative of the returned value.  `gradient="paper"` is eqs. 7–8,
  with $M^{-1}$ applied by the same early-stopped iterations.  That is the
  derivative of the converged filter, not of the returned value, because the
  early-stopped filter is not linear in $p$.  It needs smoothing: without it,
  $M = D^TD$ is singular.
* `AMFLoss.filter(syn, obs)` returns $f(\gamma, t)$ with shape
  `(n_traces, n_gamma, nt)`.

## Accuracy

* $J$ is piecewise smooth in the prediction.  Where a perturbation moves
  the stop of a trace by one iteration, $J$ jumps, by about $10^{-4}J$ in the
  tests.
* Once the iterations approach the number of time samples that carry
  signal, the iterates, $J$ and its gradient are dominated by rounding.  The
  stopping rule reaches this on short traces: 19 iterations on traces of 48
  samples.  On the 700-sample traces of the paper's Figure 4, with
  $\gamma$ from 0.7 to 1.3, it stops after 6 to 177 iterations, and single
  and double precision agree to $4\times10^{-7}$.  With $\gamma$ from 0.9 to
  1.1 the larger shifts of the figure are out of reach, the iterations run
  to `n_iter`, and the two precisions agree to $3\times10^{-4}$.
* With smoothing, $M$ is ill conditioned and the rounding errors grow much
  faster.  On the Figure 4 traces single and double precision differ by up
  to 5 % with radius 5 along time and up to 10 % with radius 5 in both
  directions.  Eqs. 7–8 are then almost orthogonal to the derivative of the
  value: the cosine is 0.03 to 0.35 with radius 5 along time.

## Differences from the paper

* Stretch: eq. 2 is written with $d(\gamma t)$.  The authors' scripts stretch
  with `sfiwarp warp=gamma*t`, which returns $d(t/\gamma)$; the latter is
  used.  The weight in eq. 6 is $\gamma - 1$ in both.
* $\lambda$: the paper takes $\lambda = \lVert d\rVert_2$ (after eq. 3).
  `sflpf` divides the stretched data and the prediction by the root mean
  square of the stretched data and runs the shaping solver with
  $\lambda = 1$, which gives the same iterates as $\lambda^2$ equal to the
  mean of $d_\gamma(t)^2$.  The latter is used.  Without smoothing,
  $\lambda$ drops out.
* Iterations: the paper says only that conjugate gradients converge in a
  small number of iterations.  `sflpf` runs at most `niter` iterations
  (default 100; the authors' scripts use 100 to 500) and stops with the rule
  above with `tol = 1e-6`; the defaults follow.  Solved to convergence
  instead, eq. 4 does not reproduce the paper's Figure 4.  The exact
  solution continues the filter smoothly into the times and $\gamma$ where
  the observed data are weak and spreads its energy over all $\gamma$; early
  stopping leaves these parts small.
* Smoothing: the paper uses triangle smoothing of five grid points "in both
  directions" in its inversion example.  Its Figure 4 is computed without
  smoothing, and `sflpf` smooths the filter of one trace along time only.
  The default is no smoothing, which reproduces Figure 4 and keeps $J$
  stable (see Accuracy).  With five points in both directions, the misfit
  curve of Figure 4 has its minimum away from zero shift.
* Gradient: the default is the derivative of the returned value, not
  eqs. 7–8 (see Implementation).
* $\gamma$: the paper does not give the number of values.  The default 51
  has the spacing 0.004 of the paper's Figure 2, and the range 0.9 to 1.1 is
  that of the inversion example.
* The stretch is interpolated linearly; the paper does not say how.
* For a trace whose filter is zero, e.g. a synthetic trace of zeros, eq. 5
  is $0/0$; the value is set to 0 and the gradient is zero.
* No gradient is returned for the observed data.
* `reduction="mean"` (default) averages the per-trace values.  `mask` is
  applied as a mute to both traces before the filter is computed; traces
  that are masked everywhere are left out.

## Properties

* $J$ does not change when either trace is multiplied by a non-zero
  constant ($f$ scales with $p$ and with $1/d$, and the stopping rule uses
  ratios).
* $J$ is not zero for identical traces: the filter spreads around
  $\gamma = 1$.  It is bounded by $\tfrac12\max(\gamma-1)^2$.
* Cost: stretching the observed trace and the sums over $\gamma$ in eq. 6
  touch `n_gamma` times as many samples as the data, once.  Without
  smoothing each iteration costs a few operations per data sample, and the
  exact gradient keeps a few traces per iteration.  With smoothing each
  iteration applies the triangle smoother three times to arrays of the
  filter's size, and the exact gradient keeps about six such arrays per
  iteration.

## Figures of the paper

[Adaptive matching filter misfit of a shifted and scaled signal](../examples/amf_zhu2016.ipynb) reproduces Figures 3 and 4 of Zhu & Fomel (2016) with `AMFLoss`, with the settings of the authors' script. The $L_2$ misfit has a valley at every period of the signal; the AMF misfit has a single minimum at zero shift, does not change with the amplitude, and differs from the values of the authors' program by about $10^{-4}$ of its maximum. With five points of smoothing in both directions, as in the paper's text, the curve is not that of Figure 4.

![L2 and AMF misfits against the time shift and amplitude of an analytical signal](../examples/figures/amf_zhu2016_misfit.png)

## API

```python
from sweepx.loss import AMFLoss, amf_loss
loss = AMFLoss(dt=1e-3)                    # gamma 0.9-1.1 in 51 values, no smoothing
loss(syn, obs)
loss.filter(syn, obs)                      # f(gamma, t), (n_traces, n_gamma, nt)
AMFLoss(dt=1e-3, gamma_min=0.7, gamma_max=1.3, n_gamma=101, n_iter=500)
AMFLoss(dt=1e-3, radius=5, gradient="paper")   # smoothing along time, eqs. 7-8
amf_loss(syn, obs, dt=1e-3)
```

## Tests

`tests/loss/test_paper_eqs_mf.py` builds eq. 4 with dense matrices and
checks:

* the filter after $k$ iterations against the $k$-th conjugate-gradient
  iterate (the minimiser over the Krylov subspace), with and without
  smoothing, and the value against eq. 6,
* the stopping rule of the authors' program, with and without smoothing,
* the converged filter against eq. 3,
* `gradient="paper"` against eqs. 7–8, converged and after three iterations,
  and that it is not the derivative of the early-stopped value while
  `gradient="exact"` is,
* the default gradient against central differences on 300-sample traces,
* the values on the paper's Figure 4 against those of Madagascar `sflpf`,
* the amplitude invariance and the parameter checks.

The finite-difference test of `tests/loss/test_gradient_fd.py` uses five
iterations: on its 48-sample traces the default stopping rule ends in the
rounding-dominated range.  The mask and dead-trace tests of `tests/loss` run
on the loss as well.

## References

* Zhu, H. & Fomel, S. (2016). *Building good starting models for
  full-waveform inversion using adaptive matching filtering misfit.*
  **Geophysics** 81 (5), U61-U72.
  doi:[10.1190/geo2015-0596.1](https://doi.org/10.1190/geo2015-0596.1)
* Fomel, S. (2007). *Shaping regularization in geophysical-estimation
  problems.* **Geophysics** 72 (2), R29-R36.
  doi:[10.1190/1.2433716](https://doi.org/10.1190/1.2433716)
* Fletcher, R. & Reeves, C. M. (1964). *Function minimization by conjugate
  gradients.* **The Computer Journal** 7 (2), 149-154.
  doi:[10.1093/comjnl/7.2.149](https://doi.org/10.1093/comjnl/7.2.149)
