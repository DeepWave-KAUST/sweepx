# Jensen–Shannon divergence misfit

`JensenShannonLoss` maps each trace to a probability distribution $p$ / $q$
with a positive transform (`"square"` by default, or `"abs"`, `"linear"`,
`"exp"`) and division by its sum, and compares the two distributions with
the Jensen–Shannon divergence.

## Definition

| Quantity | Formula | Paper |
|---|---|---|
| Loss of one trace | $\mathrm{JSD}(p,q) = \tfrac12\,\mathrm{KL}(p\,\Vert\,m) + \tfrac12\,\mathrm{KL}(q\,\Vert\,m)$, $\ m = \tfrac12(p+q)$, $\ \mathrm{KL}(p\Vert m) = \sum_t p(t)\log\dfrac{p(t)}{m(t)}$ | $\tfrac12$ of Endres & Schindelin 2003, eq. 1 |
| Quantity of Endres & Schindelin | $D_{PQ}^2 = D(P\Vert R) + D(Q\Vert R) = \sum_i \Bigl(p_i\log\dfrac{2p_i}{p_i+q_i} + q_i\log\dfrac{2q_i}{p_i+q_i}\Bigr)$, $\ R = \tfrac12(P+Q)$ | Endres & Schindelin 2003, eq. 1 |
| Use as an FWI misfit | — | Yan et al. 2024; not checked against the original paper |

Yan et al. (2024) is not in the reference library.  No equation number is
given for it, and the transform from a trace to a distribution used here
(and its default) has not been compared with that paper.

## Differences from the paper

* The value is $\tfrac12$ of Endres & Schindelin (2003), eq. 1.
* The metric of Endres & Schindelin (2003) is the square root $D_{PQ}$.  The
  loss is the divergence itself, without the square root.
* Natural logarithms are used.  `normalize_by_log2=True` divides by
  $\log 2$, which maps the loss to $[0, 1]$.
* The arguments of the logarithms are clamped at $10^{-30}$.
* Traces are made positive by `"square"` (default), `"abs"`, `"linear"`
  ($d + c$) or `"exp"` and then scaled to unit sum.  Endres & Schindelin
  (2003) deal with probability distributions only.  With
  `positive="linear"` and `c=None` the constant is taken from the data of
  the call and stays in the autograd graph.
* The mask is applied as a mute and fully masked traces are skipped.
  `reduction="mean"` averages over the live traces.

## Properties

* Symmetric: $\mathrm{JSD}(p, q) = \mathrm{JSD}(q, p)$.
* Bounded: $0 \le \mathrm{JSD}(p, q) \le \log 2$ (the maximum of $D_{PQ}^2$
  is $2\log 2$; Endres & Schindelin 2003).
* The loss equals $\log 2$ for distributions with disjoint support and does
  not grow further with the time shift.  It is informative only where the
  two signals overlap.
* With `positive="square"` the polarity of the trace is not used and the
  gradient is zero where the synthetic trace is zero.

## API

```python
from sweepx.loss import JensenShannonLoss, jensen_shannon_loss
JensenShannonLoss(positive="square")(syn, obs)
jensen_shannon_loss(syn, obs, normalize_by_log2=True)
```

## Tests

`tests/loss/test_jsd.py` checks:

* zero for identical signals across positive transforms,
* symmetry $\mathrm{JSD}(p, q) = \mathrm{JSD}(q, p)$,
* upper bound $\le \log 2$ per trace,
* `normalize_by_log2=True` scales to $[0, 1]$,
* saturation at $\log 2$ for disjoint signals,
* growth with shift,
* gradients flow,
* parameter validation.

## References

* Endres, D. M. & Schindelin, J. E. (2003). *A new metric for
  probability distributions.* **IEEE Trans. Inf. Theory** 49 (7),
  1858-1860.
  doi:[10.1109/TIT.2003.813506](https://doi.org/10.1109/TIT.2003.813506)
* Yan, Y., Chen, X., Li, J., et al. (2024). *Multiparameter
  shallow-seismic waveform inversion based on the Jensen-Shannon
  divergence.* **Geophys. J. Int.** 238 (1), 132-155.
  doi:[10.1093/gji/ggae143](https://doi.org/10.1093/gji/ggae143)
  (not in the reference library; citation not checked)
* Lin, J. (1991). *Divergence measures based on the Shannon entropy.*
  **IEEE Trans. Inf. Theory** 37 (1), 145-151.
  doi:[10.1109/18.61115](https://doi.org/10.1109/18.61115)
