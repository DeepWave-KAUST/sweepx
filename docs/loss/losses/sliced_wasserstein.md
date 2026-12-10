# Sliced Wasserstein misfit (Chen–Peter)

`SlicedWassersteinLoss` slant-stacks each shot gather along straight lines
(a linear Radon transform), turns each slope of the stack into a probability
density along time by exponential scaling, and compares the densities of the
modelled and observed gathers slope by slope with the 1-D quadratic
Wasserstein distance (Chen & Peter 2018).  Each slope mixes all the traces of
the gather, so the transport sees the moveout across receivers.

## Definition

| Quantity | Formula | Paper |
|---|---|---|
| Linear Radon transform | $Rd(p, \tau) = \sum_r d(x_r, \tau + p\,x_r)$ | "discrete radon transform with the linear summation paths" |
| Density per slope | $\alpha(p, \tau) = e^{cRd(p, \tau)}\big/\int_0^{T_0} e^{cRd(p, \tau)}\,d\tau$ | Chen & Peter 2018, eq. 1 |
| Misfit | $SW(\alpha, \alpha_0) = \iint \bigl(\tau - T_p(\tau)\bigr)^2\,\alpha(p, \tau)\,d\tau\,dp$ | eq. 2 |
| Transport map | $\dfrac{dT_p(\tau)}{d\tau}\,\alpha_0(p, \tau) = \alpha(p, \tau)$ | eq. 3 |

$\alpha_0$ is the density of the observed gather.  For each slope the
integral over $\tau$ is evaluated with the quantile formula of
[`Wasserstein2Loss`](w2.md),
$W_2^2 = \int_0^1 \lvert F^{-1}(z) - G^{-1}(z)\rvert^2 dz$, which equals the
integral of eq. 2 for the monotone map of eq. 3.

## Options

| Argument | Meaning |
|---|---|
| `offsets` | receiver offsets $x_r$, one per receiver for all shots or one row per shot (required) |
| `slopes` | slopes $p$ of the transform, in units of `dt` per unit of `offsets` (required) |
| `dt` | sampling interval (required); the misfit is in squared time units |
| `c` | constant of the exponential scaling of eq. 1, in inverse data units (default 1) |
| `n_quantiles` | number of midpoints of the quantile integral (default 256) |

The method `radon(x)` returns the transform, `(ns, len(slopes), nt, nc)`.

## Differences from the paper

* The paper does not specify the transform beyond its linear summation
  paths, nor the slopes or $c$.  The transform interpolates linearly between
  time samples and is zero outside the record; the time axis of each slope
  is that of the data.
* The value per slope is $\tfrac12 W_2^2$, as in `Wasserstein2Loss`; eq. 2
  has no factor $\tfrac12$.  The integral over the slope is a sum over the
  given slopes, without the slope interval.  `reduction="sum"` returns it,
  `"mean"` divides by the number of slices (live shots × slopes ×
  components) and `"none"` returns one value per slice.
* The integral of eq. 1 is a sum over the samples, so each slope sums to one
  (a softmax of $cRd$ along $\tau$).
* The gradient comes from automatic differentiation, not from the adjoint
  source of eq. 9.
* The mask is applied as a mute before the transform.  Because every slope
  mixes all the traces, the value with a masked trace is not the value of
  the gather without that trace.  A shot whose traces are all masked
  everywhere is left out.

## Properties and limits

* The slopes must cover the moveouts of the events of both gathers.  In the
  example below, with 0.5 s/km as the largest slope a second minimum
  appears at a velocity scale of 0.77, where the far-offset moveouts of the
  modelled gathers (up to 0.67 s/km) leave the transform; with 0.8 s/km it
  is gone.
* The exponential scaling makes the densities follow the positive peaks of
  the stack; an event of negative polarity carries little mass.  $c$ is in
  inverse data units and has to be chosen with the data scale.  In the
  example, $c$ between 3 and 30 divided by the largest absolute value of the
  transform gives a single minimum.
* In the example the misfit has a single minimum over velocity errors of
  ±30 %, where the L2 misfit has a basin of about ±7 %; the trace-by-trace
  `Wasserstein2Loss` with the same exponential scaling has a single minimum
  too and is flatter near it.
* Cost: the transform reads every trace once per slope.  The value and
  gradient for 91 slopes take 0.34 s for 121 traces of 1000 samples and
  5.3 s for 851 traces of 4000 samples on 8 CPU threads, more than one
  simulation of the second gather (about 4 s).

## Figures of the paper

The figures of Chen & Peter (2018) are inversions of the Marmousi and BP
models and are not reproduced.  [Sliced Wasserstein distance of a
gather](../examples/sliced_wasserstein_chen2018.ipynb) shows the transform
and the densities of a gather of two reflections, and the misfit against an
error in the moveout velocity next to the L2 and trace-by-trace Wasserstein
misfits.

![Gather, Radon transform and densities](../examples/figures/sliced_wasserstein_chen2018_radon.png)

![L2, trace-by-trace W2 and sliced W2 against the velocity scale](../examples/figures/sliced_wasserstein_chen2018_misfit.png)

## API

```python
from sweepx.loss import SlicedWassersteinLoss, sliced_wasserstein_loss
loss = SlicedWassersteinLoss(offsets, slopes=np.linspace(-1e-4, 8e-4, 91), dt=0.004, c=0.5)
loss(syn, obs)
loss.radon(obs)   # (ns, len(slopes), nt, nc)
```

## Tests

`tests/loss/test_paper_eqs_sliced_w.py` checks the transform against a
slant stack written with `np.interp`, eqs. 1 and 2 against numpy, that one
trace and one slope give `Wasserstein2Loss(positive="exp")` of the scaled
traces, that a time shift common to all traces gives $\tfrac12$ the squared
shift for a large $c$, offsets per shot and the argument checks, and that a
masked shot is left out.  `tests/loss/test_gradient_fd.py` checks the
gradient against finite differences.

## References

* Chen, F. & Peter, D. (2018). *Constructing misfit function for full
  waveform inversion based on sliced Wasserstein distance.* 80th EAGE
  Conference and Exhibition.
  doi:[10.3997/2214-4609.201801030](https://doi.org/10.3997/2214-4609.201801030)
* Engquist, B., Froese, B. D. & Yang, Y. (2016). *Optimal transport for
  seismic full waveform inversion.* **Commun. Math. Sci.** 14 (8),
  2309-2330.
  doi:[10.4310/CMS.2016.v14.n8.a9](https://doi.org/10.4310/CMS.2016.v14.n8.a9)
