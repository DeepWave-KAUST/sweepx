# Local normalised cross-correlation misfit

`LocalSimilarityLoss` evaluates the correlation coefficient of the synthetic
and the observed trace in a sliding Gaussian window and penalises its
departure from one.  It is a local normalised cross-correlation and not the
local similarity attribute of Fomel (2007), which is listed as related work
below.

## Definition

$S$ denotes the convolution with a unit-sum Gaussian of standard deviation
`sigma_samples`; $s$ and $o$ are the synthetic and observed traces.

| Quantity | Formula | Paper |
|---|---|---|
| Correlation coefficient | $\gamma = \dfrac{\langle a,b\rangle}{\sqrt{\langle a,a\rangle\langle b,b\rangle}}$ | Fomel 2007, eq. 8 |
| Windowed correlation (computed) | $\gamma(t) = \dfrac{S[s\,o](t)}{\sqrt{\max\bigl(S[s^2](t)\,S[o^2](t),\,\epsilon\bigr)}}$ | eq. 8 with the dot products taken in a Gaussian window; not a numbered equation of the paper |
| Local similarity of the paper (not computed) | $c_1 c_2$, with $c_1 = [\lambda^2 I + S(A^TA-\lambda^2 I)]^{-1}SA^Tb$ and $c_2 = [\lambda^2 I + S(B^TB-\lambda^2 I)]^{-1}SB^Ta$ | Fomel 2007, eqs. 12 and 13 |
| Energy weight | $w(t) = \dfrac{S[s^2](t)\,S[o^2](t)}{\max_t S[s^2](t)\,S[o^2](t)}$ | not in the paper |
| Misfit, per sample | $\tfrac12\,w(t)\,\bigl(1-\gamma(t)\bigr)^2$ | not in the paper |

The energy weight removes the contribution of windows in which either trace
is silent (there $\gamma = 0$ and $(1-\gamma)^2 = 1$).  It depends on the
synthetic data and is differentiated with the rest of the loss.

Equation numbers follow the Madagascar reproducible version of the paper.

## Differences from the paper

* Fomel (2007) defines the local similarity as the component-wise product
  $c_1c_2$ of two shaping-regularised inversions (eqs. 12 and 13), the local
  form of $\gamma^2 = \gamma_1\gamma_2$ (eqs. 9–11).  Eqs. 12 and 13 are not
  solved here.  The loss uses the sliding-window form of eq. 8, which is a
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

## Properties

* Scaling either signal by a positive constant leaves $\gamma(t)$ and $w(t)$
  unchanged as long as the `eps` floor is not active.
* A short window of reversed polarity contributes more to this loss than to
  the whole-trace correlation of `GlobalCorrelationLoss`.

## When to use

* Time-lapse FWI where the residual should be localised in time.
* As an attribute to display next to the inversion.

## API

```python
from sweepx.loss import LocalSimilarityLoss, local_similarity_loss
LocalSimilarityLoss(sigma_samples=8.0)(syn, obs)
local_similarity_loss(syn, obs, sigma_samples=8.0)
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

## Related work and references

* Fomel, S. (2007). *Local seismic attributes.* **Geophysics** 72 (3),
  A29-A33.
  doi:[10.1190/1.2437573](https://doi.org/10.1190/1.2437573)
