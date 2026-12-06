# Global-correlation and trace-normalised L2 misfits

`GlobalCorrelationLoss` and `TraceNormalizedL2Loss` compare unit-norm traces
$\hat d(t) = d(t)/\|d\|_2$, one trace per shot, receiver and component.

## Definition

| Quantity | Formula | Paper |
|---|---|---|
| Global correlation, per trace (`offset_one=True`, default) | $\chi = 1 - \dfrac{\int d_\mathrm{obs}\,d_\mathrm{syn}\,dt}{\sqrt{\int d_\mathrm{obs}^2\,dt\,\int d_\mathrm{syn}^2\,dt}} = 1 - \langle\hat d_\mathrm{s},\hat d_\mathrm{o}\rangle$ | Gao et al. 2023, eq. 37 |
| Normalised zero-lag cross-correlation (`offset_one=False` returns $-\phi_k$) | $\phi_k = \dfrac{d^\mathrm{sim}\otimes d^\mathrm{meas}}{\lVert d^\mathrm{sim}\rVert\,\lVert d^\mathrm{meas}\rVert}$, maximise $\sum_k\phi_k$ | Routh et al. 2011, eq. 1 |
| Trace-normalised L2 | $\mathcal J_\mathrm{nL2} = \tfrac12\sum_\mathrm{trace}\sum_t\bigl(\hat d_\mathrm{s}(t)-\hat d_\mathrm{o}(t)\bigr)^2$ | attributed to Choi & Alkhalifah 2012; not checked against the original paper |

The name "global correlation norm" is that of Choi & Alkhalifah (2012).  Not
checked against the original paper.

Because $\|\hat d\|_2 = 1$, the trace-normalised L2 value of one trace is
$1 - \langle\hat d_\mathrm{s},\hat d_\mathrm{o}\rangle$, i.e. Gao et al.
(2023, eq. 37).  With `reduction="sum"` the two losses have the same value
and gradient on traces that are not dead.  With the default
`reduction="mean"` they differ by the factor $n_t$ (see below).

## Differences from the papers

`GlobalCorrelationLoss`

* Routh et al. maximise $\sum_k\phi_k$.  The loss is minimised and returns
  $1-\phi_k$ (default, as Gao et al. eq. 37) or $-\phi_k$
  (`offset_one=False`).
* The trace of Routh et al. is the encoded simultaneous-source record of one
  receiver.  Here every (shot, receiver, component) trace is normalised on
  its own, over the whole record rather than a time window.
* `reduction="mean"` (default) divides the sum over traces by the number of
  traces; the papers sum.
* The sums over samples carry no `dt`; the ratio does not depend on it.
* `demean` (off by default) removes the temporal mean of each trace before
  normalising.  It is not part of the cited equations.
* A trace whose norm does not exceed `eps` is replaced by zeros and carries
  no gradient; its value is 1 (`offset_one=True`) or 0.  The papers have no
  such guard.
* The mask is reduced to one weight per trace, $w = \max_t|\mathrm{mask}|$.
  Samples inside a trace are not muted.  With `reduction="mean"` the sum is
  divided by $\max(\sum w, 1)$.

`TraceNormalizedL2Loss`

* `reduction="mean"` (default) divides by the number of samples, not of
  traces, so the default value is $1/n_t$ times that of
  `GlobalCorrelationLoss`.
* The norms are computed from the whole unmasked trace.  The mask multiplies
  the sample-wise misfit, and the mean divides by $\max(\sum\mathrm{mask}, 1)$.
* A trace whose norm does not exceed `eps` is replaced by zeros and carries
  no gradient; the other trace of the pair then contributes $\tfrac12$.
* `demean` as above.

## Properties

* Both losses are invariant to a positive rescaling of any trace of either
  input.
* The zero-lag correlation does not address cycle skipping; these losses
  remove the dependence on amplitude only.

## When to use

* Field data where source signature or receiver coupling makes absolute
  amplitudes unreliable.

## API

```python
from sweepx.loss import GlobalCorrelationLoss, TraceNormalizedL2Loss
GlobalCorrelationLoss(offset_one=True)(syn, obs)
TraceNormalizedL2Loss()(syn, obs)
```

## Tests

`tests/loss/test_correlation.py` checks:

* invariance under per-trace positive rescaling,
* perfect match → 0,
* perfectly anti-correlated traces → 2 per trace,
* `offset_one=False` returns $-1$ for a perfect match,
* `TraceNormalizedL2Loss == GlobalCorrelationLoss(offset_one=True)` with
  `reduction="sum"`,
* the `demean` option,
* autograd flows.

## References

* Choi, Y. & Alkhalifah, T. (2012). *Application of multi-source waveform
  inversion to marine streamer data using the global correlation norm.*
  **Geophysical Prospecting** 60 (4), 748-758.
  doi:[10.1111/j.1365-2478.2012.01079.x](https://doi.org/10.1111/j.1365-2478.2012.01079.x)
* Routh, P., Krebs, J., Lazaratos, S., Baumstein, A., Lee, S., Cha, Y. H.,
  Chikichev, I., Downey, N., Hinkley, D. & Anderson, J. (2011). *Encoded
  simultaneous source full-wavefield inversion for spectrally shaped marine
  streamer data.* SEG Tech. Progr. Expanded Abstracts, pp. 2433-2438.
  doi:[10.1190/1.3627697](https://doi.org/10.1190/1.3627697)
* Gao, Y., Tilmann, F. & Rietbrock, A. (2023). *A review of misfit functions
  for adjoint full waveform inversion in seismology.* **Geophys. J. Int.**
  235 (3), 2794-2827.
  doi:[10.1093/gji/ggad372](https://doi.org/10.1093/gji/ggad372)
