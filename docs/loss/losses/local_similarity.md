# Local similarity

Two losses compare the synthetic and the observed trace locally in time and
penalise the departure of a local similarity from one.

* `LocalSimilarityLoss` evaluates the correlation coefficient in a sliding
  Gaussian window.  It is a local normalised cross-correlation, not the
  attribute of Fomel (2007).
* `ShapingLocalSimilarityLoss` computes the local similarity attribute of
  Fomel (2007), eqs. 12 and 13, by shaping regularisation
  ([below](#shaping-regularised-local-similarity-shapinglocalsimilarityloss)).

## Definition

$S$ denotes the convolution with a unit-sum Gaussian of standard deviation
`sigma_samples`; $s$ and $o$ are the synthetic and observed traces.

| Quantity | Formula | Paper |
|---|---|---|
| Correlation coefficient | $\gamma = \dfrac{\langle a,b\rangle}{\sqrt{\langle a,a\rangle\langle b,b\rangle}}$ | Fomel 2007, eq. 8 |
| Windowed correlation (computed) | $\gamma(t) = \dfrac{S[s\,o](t)}{\sqrt{\max\bigl(S[s^2](t)\,S[o^2](t),\,\epsilon\bigr)}}$ | eq. 8 with the dot products taken in a Gaussian window; not a numbered equation of the paper |
| Local similarity of the paper (computed by `ShapingLocalSimilarityLoss`) | $c_1 c_2$, with $c_1 = [\lambda^2 I + S(A^TA-\lambda^2 I)]^{-1}SA^Tb$ and $c_2 = [\lambda^2 I + S(B^TB-\lambda^2 I)]^{-1}SB^Ta$ | Fomel 2007, eqs. 12 and 13 |
| Energy weight | $w(t) = \dfrac{S[s^2](t)\,S[o^2](t)}{\max_t S[s^2](t)\,S[o^2](t)}$ | not in the paper |
| Misfit, per sample | $\tfrac12\,w(t)\,\bigl(1-\gamma(t)\bigr)^2$ | not in the paper |

The energy weight removes the contribution of windows in which either trace
is silent (there $\gamma = 0$ and $(1-\gamma)^2 = 1$).  It depends on the
synthetic data and is differentiated with the rest of the loss.

Equation numbers follow the Madagascar reproducible version of the paper.

## Differences from the paper

* Fomel (2007) defines the local similarity as the component-wise product
  $c_1c_2$ of two shaping-regularised inversions (eqs. 12 and 13), the local
  form of $\gamma^2 = \gamma_1\gamma_2$ (eqs. 9–11).  This class does not
  solve eqs. 12 and 13 (`ShapingLocalSimilarityLoss` does).  It uses the
  sliding-window form of eq. 8, which is a
  different quantity in general.  Its numerator $S[s\,o]$ is the smoothed
  product $SA^Tb$ that the paper identifies as the first conjugate-gradient
  iterate of eqs. 12–13 (text after eq. 13).
* $\gamma(t)$ keeps its sign, so a polarity reversal gives $\gamma=-1$;
  $c_1c_2$ is the analogue of $\gamma^2$.
* $S$ is a Gaussian truncated at four standard deviations, applied with
  replicate padding of the product series.  The shaping operator in the
  paper's example (after eq. 7) is a triangle smoother.
* The paper defines an attribute and no misfit function.  The misfit
  $\tfrac12 w(1-\gamma)^2$ and the energy weight are not taken from it.
* `eps` (default `1e-12`) is a floor on $S[s^2]\,S[o^2]$, a fourth power of
  the amplitude.  For data with amplitudes of about `1e-3` or less the floor
  is active, $\gamma$ is reduced and the loss is no longer independent of the
  amplitude; scale the data or lower `eps`.
* `reduction="mean"` (default) averages over all samples of the traces that
  are not fully masked.
* The mask is applied as a mute to both data sets before the windows are
  formed; traces that are masked everywhere are left out.

## Shaping-regularised local similarity — `ShapingLocalSimilarityLoss`

### Definition

$H$ is triangle smoothing of radius $r$ = `radius` (weights $(r-|k|)/r^2$
for $|k|<r$, the trace continued by even reflection about its end samples)
and the shaping operator is $S = H^2$.  $A$ and $B$ are the diagonal
operators made from the synthetic trace $a = s$ and the observed trace
$b = o$; $\overline{a^2}$ is the mean of $a^2$ over the trace.

| Quantity | Formula | Paper |
|---|---|---|
| Local ratio with the synthetic as denominator | $c_1 = [\lambda_a^2 I + S(A^TA-\lambda_a^2 I)]^{-1} S A^T b$ | Fomel 2007, eq. 12 |
| Local ratio with the observed as denominator | $c_2 = [\lambda_b^2 I + S(B^TB-\lambda_b^2 I)]^{-1} S B^T a$ | eq. 13 |
| Scale | $\lambda_a^2 = \overline{a^2}$, $\lambda_b^2 = \overline{b^2}$ | after eq. 7 ("the least-squares norm of $D$"); normalisation of Madagascar's `sfsimilarity` |
| Local similarity | $c_1 c_2$, component by component | text after eq. 13 |
| Energy weight | $w(t) = \dfrac{S[s^2](t)\,S[o^2](t)}{\max_t S[s^2](t)\,S[o^2](t)}$ | not in the paper |
| Misfit, per sample | $\tfrac12\,w(t)\,\bigl(1-c_1(t)\,c_2(t)\bigr)^2$ | not in the paper |

Because $[\lambda^2 I + H^2(A^TA-\lambda^2 I)]\,H = HM$ with
$M = \lambda^2(I-H^2) + HA^TAH$, eq. 12 is evaluated as
$c_1 = HM^{-1}HA^Tb$.  $M$ is symmetric and positive definite for
$a \neq 0$ and is solved by conjugate gradients to the relative residual
`tol`.  The gradient is that of the exact solution (implicit
differentiation: one more solve per system in the backward pass).

### Options

| Option | Default | Meaning |
|---|---|---|
| `radius` | 14 | radius $r$ of $H$ in samples (`rect1` of `sfsimilarity`); $S$ then has a standard deviation of $\sqrt{(r^2-1)/3} = 8$ samples, the default window of `LocalSimilarityLoss` |
| `tol` | `1e-5` | relative residual at which the conjugate gradients stop; in single precision do not go below about `1e-6` |
| `max_iter` | 1000 | largest number of iterations; a `RuntimeWarning` is issued if a system has not reached `tol` |
| `eps` | `1e-12` | floor on the peak of the energy weight |

### Differences from the paper

* The paper takes $\lambda$ as "the least-squares norm of $D$" (after
  eq. 7) without a normalisation.  Here $\lambda_a^2 = \overline{a^2} =
  \|A\|_F^2/n_t$, which is what the author's program `sfsimilarity` in
  Madagascar does (`user/fomels/Msimilarity.c` with `api/c/divn.c`): it
  scales numerator and denominator so that the mean square of the
  denominator is one and runs the shaping solver with $\lambda = 1$.
  $\lambda$ depends on the data and is differentiated.
* The paper calls $S$ a triangle smoother.  As in `sfsimilarity`, the
  triangle smoother is $H$ and $S = H^2$; the even reflection at the trace
  ends is that of the Madagascar triangle smoother.  With it $S$ maps a
  constant to itself, so $c_1 = k$ exactly when $b = k\,a$.
* `sfsimilarity` stops the conjugate gradients after `niter` iterations
  (default 20) or once the squared norm of the gradient has fallen by a
  factor $10^6$, and writes $((p+1)/2)^4$ with $p = \pm\sqrt{|c_1c_2|}$
  instead of $c_1c_2$.  Here the systems are solved to `tol` and the product
  of the paper is used.
* $c_1c_2$ is the local analogue of $\gamma^2$ and does not see the polarity:
  for a trace and its negative $c_1 \approx c_2 \approx -1$ and the misfit is
  close to zero.  `LocalSimilarityLoss` keeps the sign.
* Second derivatives are not available.
* The paper defines an attribute and no misfit function.  The misfit and the
  energy weight are those of `LocalSimilarityLoss`, formed with $S = H^2$.
* `reduction` and `mask` behave as for `LocalSimilarityLoss`.

### Check against `sfsimilarity`

On two pairs of 120-sample traces the converged attribute, passed through
the output map of `sfsimilarity`, was compared with the output of
`sfsimilarity` (Madagascar 4.2).  Re-running the same conjugate-gradient
iteration in single precision with the stopping rule of `sfsimilarity`
reduces the difference, so what remains is where the iterations stop.

| `rect1` | converged, largest difference | same stopping rule, largest difference |
|---|---|---|
| 14 | 1.8e-3 | 3.3e-5 |
| 8 | 8.7e-3 | 1.8e-3 |
| 3 | 4.2e-1 | 1.3e-1 |

The output lies between 0.04 and 1.05.  At radius 3 the systems are poorly
conditioned and both iterations stop well before convergence, so the
attribute depends on the stopping point.

No figure of Fomel (2007) is reproduced: the version in the reference
library has only Figures 1 and 2 (pp. 3-4), the instantaneous and local
frequency of three test signals, which these losses do not compute, and the
other figures of the paper use nine-component land data.

[Shaping-regularised local similarity](../examples/local_similarity_fomel2007.ipynb)
checks eqs. 8-13 instead on two traces whose first event is the same, the
second shifted by 30 ms and the third of 8 Hz against 14 Hz.  Eq. 11 holds,
$\gamma^2 = \gamma_1\gamma_2$.  With a radius of 15 samples the similarity
is 1.00, 0.00 and 0.56 at the three events.  Without smoothing (radius 1) it
is 1 to $3\times10^{-8}$ wherever both traces exceed 1 % of their peak, and
as the radius grows it tends to $\gamma^2$ of the whole traces (to
$5\times10^{-4}$ for a radius of 1000 samples on 400-sample traces), as eqs.
12-13 imply.  It is not bounded by 1 (up to 1.1 for a radius of 5).  As a
misfit against a time shift, the shaping version has a further minimum at
about half a period, where the shifted trace is close to the negative of the
other: $c_1c_2$, like $\gamma^2$, ignores the polarity.

![Two traces and their local similarity for three smoother radii](../examples/figures/local_similarity_fomel2007_traces.png)

## Properties

* `LocalSimilarityLoss`: scaling either signal by a positive constant leaves
  $\gamma(t)$ and $w(t)$ unchanged as long as the `eps` floor is not active.
* A short window of reversed polarity contributes more to this loss than to
  the whole-trace correlation of `GlobalCorrelationLoss`.
* `ShapingLocalSimilarityLoss` is unchanged when either data set is scaled
  by any non-zero constant, including a sign flip, and is zero when one
  trace is a scaled copy of the other.
* Both are local correlation coefficients: against a time shift they have a
  side minimum at about every period of the data, as $L_2$ does, and are not
  meant to avoid cycle skipping.  The paper makes no such claim.

## When to use

* Time-lapse FWI where the residual should be localised in time.
* As an attribute to display next to the inversion.

## API

```python
from sweepx.loss import LocalSimilarityLoss, local_similarity_loss
LocalSimilarityLoss(sigma_samples=8.0)(syn, obs)
local_similarity_loss(syn, obs, sigma_samples=8.0)

from sweepx.loss import ShapingLocalSimilarityLoss, shaping_local_similarity_loss
loss = ShapingLocalSimilarityLoss(radius=14)
loss(syn, obs)
loss.similarity(syn, obs)   # c1 c2, one row per trace
shaping_local_similarity_loss(syn, obs, radius=14)
```

## Tests

`tests/loss/test_local_similarity.py` checks:

* zero for identical inputs,
* invariance under per-trace amplitude scaling,
* growth with small shifts,
* a brief polarity flip is more visible to this loss than to the global
  correlation,
* gradients flow,
* parameter validation.

`tests/loss/test_paper_eqs_corr.py` checks `ShapingLocalSimilarityLoss`
against a dense solve of eqs. 12 and 13 (radii 3, 8 and 14) for the
similarity and the misfit, that scaled copies give $c_1c_2 = 1$ and zero
misfit, the invariance under scaling and sign flips, the warning when the
iterations stop early and the parameter checks.  The finite-difference,
mask and dead-trace tests run on both classes.

## Related work and references

* Fomel, S. (2007). *Local seismic attributes.* **Geophysics** 72 (3),
  A29-A33.
  doi:[10.1190/1.2437573](https://doi.org/10.1190/1.2437573)
