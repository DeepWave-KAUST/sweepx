# Jensen–Shannon divergence misfit

`JensenShannonLoss` maps each trace to a probability distribution $p$ / $q$
with a positive transform (`"square"` by default, or `"abs"`, `"linear"`,
`"peak_linear"`, `"exp"`) and division by its sum, and compares the two distributions with
the Jensen–Shannon divergence.

## Definition

| Quantity | Formula | Paper |
|---|---|---|
| Loss of one trace | $\mathrm{JSD}(p,q) = \tfrac12\,\mathrm{KL}(p\,\Vert\,m) + \tfrac12\,\mathrm{KL}(q\,\Vert\,m)$, $\ m = \tfrac12(p+q)$, $\ \mathrm{KL}(p\Vert m) = \sum_t p(t)\log\dfrac{p(t)}{m(t)}$ | $\tfrac12$ of Endres & Schindelin 2003, eq. 1 |
| Quantity of Endres & Schindelin | $D_{PQ}^2 = D(P\Vert R) + D(Q\Vert R) = \sum_i \Bigl(p_i\log\dfrac{2p_i}{p_i+q_i} + q_i\log\dfrac{2q_i}{p_i+q_i}\Bigr)$, $\ R = \tfrac12(P+Q)$ | Endres & Schindelin 2003, eq. 1 |
| Use as an FWI misfit | $\mathrm{JSD}(P\Vert D) = \tfrac12\bigl\langle P\ln\dfrac{2P}{P+D} + D\ln\dfrac{2D}{P+D}\bigr\rangle$ | Yan et al. 2024, eq. 3 (equal to the loss) |
| Trace to distribution | $s_N = \dfrac{s/\max\lvert s\rvert + 1.1}{\langle s/\max\lvert s\rvert + 1.1\rangle}$ | Yan et al. 2024, eq. 4; `positive="peak_linear"`, `c=None` (1.1) |

Endres & Schindelin (2003, pp. 1858-1860) has no figures, Lin (1991) is not
in the reference library, and the figures of Yan et al. (2024) show elastic
inversions of surface waves, so no figure of these papers is reproduced.

## Differences from the paper

* The value is $\tfrac12$ of Endres & Schindelin (2003), eq. 1, and equal to
  Yan et al. (2024), eq. 3.
* The metric of Endres & Schindelin (2003) is the square root $D_{PQ}$.  The
  loss is the divergence itself, without the square root.
* Natural logarithms are used.  `normalize_by_log2=True` divides by
  $\log 2$, which maps the loss to $[0, 1]$.
* The arguments of the logarithms are clamped at $10^{-30}$.
* Traces are made positive by `"square"` (default), `"abs"`, `"linear"`
  ($d + c$), `"peak_linear"` ($d/\max_t\lvert d\rvert + c$, per trace) or
  `"exp"` and then scaled to unit sum.  Endres & Schindelin (2003) deal with
  probability distributions only.  The default is not the transform of Yan
  et al. (2024, eq. 4); `positive="peak_linear"` gives it, with $c = 1.1$
  unless `c` is passed ($c \ge 1$ is required).
* With `positive="linear"` and `c=None` the constant is taken from the data
  of the call and stays in the autograd graph; it is one constant for all
  traces, unlike Yan et al. (2024, eq. 4).
* With `positive="peak_linear"` the peak of each trace stays in the autograd
  graph; Yan et al. (2024) do not say whether their adjoint source includes
  its derivative.  A trace of zeros becomes the uniform distribution.
* Passing `c` with `"square"`, `"abs"` or `"exp"` raises an error.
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
* With `positive="peak_linear"` the loss does not depend on the amplitude
  of each trace, only on its shape.

## API

```python
from sweepx.loss import JensenShannonLoss, jensen_shannon_loss
JensenShannonLoss(positive="square")(syn, obs)
JensenShannonLoss(positive="peak_linear")(syn, obs)   # Yan et al. 2024, eq. 4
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

`tests/loss/test_paper_eqs_ot.py` checks the loss against Endres & Schindelin
(2003, eq. 1) and, with `positive="peak_linear"`, against Yan et al. (2024,
eqs. 3 and 4).

## References

* Endres, D. M. & Schindelin, J. E. (2003). *A new metric for
  probability distributions.* **IEEE Trans. Inf. Theory** 49 (7),
  1858-1860.
  doi:[10.1109/TIT.2003.813506](https://doi.org/10.1109/TIT.2003.813506)
* Yan, Y., Chen, X., Li, J., et al. (2024). *Multiparameter
  shallow-seismic waveform inversion based on the Jensen-Shannon
  divergence.* **Geophys. J. Int.** 238 (1), 132-155.
  doi:[10.1093/gji/ggae143](https://doi.org/10.1093/gji/ggae143)
* Lin, J. (1991). *Divergence measures based on the Shannon entropy.*
  **IEEE Trans. Inf. Theory** 37 (1), 145-151.
  doi:[10.1109/18.61115](https://doi.org/10.1109/18.61115)
