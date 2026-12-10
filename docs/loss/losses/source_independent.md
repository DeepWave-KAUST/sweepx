# Source-independent misfits of convolved wavefields

Both losses convolve each predicted trace with a reference trace of the
observed shot gather, and each observed trace with the same reference trace
of the predicted gather.  Both products contain the two source wavelets
once, so a wrong wavelet in the modelling cancels.
`SourceIndependentL2Loss` compares the products by the least-squares norm of
their difference (Choi & Alkhalifah 2011), `SourceIndependentCorrelationLoss`
by the global correlation norm (Song et al. 2025).

## Definition

| Quantity | Formula | Paper |
|---|---|---|
| Convolved traces | $u_{i,j} * d_{i,k} = g^u_{i,j} * g^d_{i,k} * s^u * s^d$, $\ d_{i,j} * u_{i,k} = g^d_{i,j} * g^u_{i,k} * s^u * s^d$ | Choi & Alkhalifah 2011, eq. 4 |
| L2 misfit | $E = \displaystyle\sum_i\sum_j \tfrac12\lVert u_{i,j} * d_{i,k} - d_{i,j} * u_{i,k}\rVert^2$ | Choi & Alkhalifah 2011, eqs. 3 and 5 |
| First correlated residual | $r'_{i,j} = d_{i,k} \otimes (u_{i,j} * d_{i,k} - d_{i,j} * u_{i,k})$ | eq. 13 |
| Second correlated residual | $r''_{i,j} = -d_{i,j} \otimes (u_{i,j} * d_{i,k} - d_{i,j} * u_{i,k})$, back-propagated at the reference receiver | eq. 14 |
| Correlation misfit | $J_\mathrm{new}(v) = \displaystyle\sum_s\sum_r \int -\frac{u_s(x_r) * d_s(x_k)}{\lVert u_s(x_r) * d_s(x_k)\rVert_2}\cdot\frac{d_s(x_r) * u_s(x_k)}{\lVert d_s(x_r) * u_s(x_k)\rVert_2}\,\mathrm dt$ | Song et al. 2025, eq. 4 |

$*$ is convolution and $\otimes$ correlation in time, $\cdot$ the zero-lag
correlation, $i$ (or $s$) the shot, $j$ (or $r$) the receiver and $k$ the
reference receiver.  At the true model both products are
$G * G * s^u * s^d$ whatever the two wavelets are, so $E = 0$ and each term
of $J_\mathrm{new}$ is $-1$.  Both losses evaluate the products, their
difference and their norms at the lags $0, \dots, n_t - 1$ of the record.

## Options

| Argument | Loss | Meaning |
|---|---|---|
| `ref_trace` | both | receiver index $k$ of the reference trace: one integer for all shots or one index per shot (required); `SourceIndependentL2Loss` also takes `"mean"`, the average of the traces of each gather |
| `offset_one` | correlation | `True`: return $1 -$ the correlation per trace, zero for a perfect match; same gradient |
| `eps` | correlation | norm of a convolved trace below which the trace counts as dead |

## Differences from the papers

* The papers do not state the length of the convolutions.  Eq. 4 holds for
  records of infinite length.  For causal records cut at $n_t$ samples the
  two products are equal at the lags $0, \dots, n_t - 1$ and differ at the
  later lags, where the cut has removed part of each record.  Both losses
  therefore keep the lags of the record only, so at the true model $E = 0$
  and every correlation is 1 for any wavelet.  The convolutions use FFTs
  zero-padded to at least $2n_t - 1$ samples, so the lags kept are those of
  the linear convolution.
* `reduction="mean"` averages over the traces; the papers sum.
* Both papers prefer a near-offset reference trace.  For the reference
  trace itself ($j = k$) both products are equal: it adds nothing to $E$ and
  gives the correlation 1 in $J_\mathrm{new}$.
* `ref_trace="mean"` takes the sum of the traces of the gather divided by
  their number (Choi & Alkhalifah 2011, p. R131); with a mask, over the
  traces that are not masked everywhere.
* $E$ is the plain sum over the samples of the discrete convolutions,
  without factors of the sampling interval.
* The gradient of `SourceIndependentL2Loss` is that of the returned value,
  from automatic differentiation.  For a single reference trace it is
  $r'_{i,j}$ at every receiver plus, at the reference receiver, the sum of
  $r''_{i,j}$ over the receivers, as the paper back-propagates them.  With
  the average trace the paper back-propagates only $r'$ "for convenience";
  here the derivative through the average is kept.
* Traces whose convolved norm does not exceed `eps` are treated as dead in
  the correlation (zero correlation, no gradient).
* The mask is applied as a mute to both data sets before the convolution.
  Traces that are masked everywhere, and all traces of a shot whose
  reference trace is masked everywhere, are left out.

## Properties and limits

* A delay or a scale common to all traces of a shot looks like a change of
  the wavelet and is not seen by either misfit.
* In the Choi & Alkhalifah (2011) example below, $E$ for the true model
  with the wrong wavelet is $2\times10^{-11}$ of $E$ for the starting model,
  the rounding of the single-precision modelling.  Over all $2n_t - 1$ lags
  it would be 1 %, all of it from the lags beyond the record.  For the
  correlation the effect of those lags is larger, because every trace has
  the same weight: over all lags, one minus the correlation at the true
  model would average 0.024 (0.56 for the starting model) and reach 0.49 on
  the traces 6 to 8 km from the shot, whose first arrivals the 6 s record
  cuts off.
* Because the sums stop at the end of the record, the gradients fade
  towards the last samples: at time $t$ they collect the lags from $t$ to
  the end of the record only.
* The modelled reference trace acts as a low-pass filter on the observed
  data: the first correlated residual has the band of the modelling wavelet
  (Choi & Alkhalifah 2011).
* The correlation misfit ignores the amplitude of each trace, like the
  global correlation norm.
* Noise in the reference trace enters every trace of the shot.
* Cost: two FFT convolutions of length $2n_t - 1$ per trace.  The value and
  gradient of `SourceIndependentL2Loss` for 851 traces of 4000 samples take
  65 ms on 8 CPU threads, against 4 ms for the L2 misfit and about 4 s for
  one simulation of that gather.

## Figures of the papers

[Correlated residuals of convolved wavefields](../examples/source_independent_choi2011.ipynb)
reproduces Figures 2 and 3 of Choi & Alkhalifah (2011): the first correlated
residual for data modelled with a wrong wavelet in a linear starting model,
next to the conventional residual for the right wavelet.  The panels show
the same events as the paper's, and the correlated residual has the band of
the 4 Hz modelling wavelet (below 1 % of its peak above 3.5 Hz).  One
difference: the conventional residual trace at 6 km is dominated by the
first arrival and its spectrum peaks at 1.8 Hz, where the paper's peaks at
3.5 Hz.  The inversions (Figures 4–11) are not reproduced.

![Observed and modelled data, first correlated residual and conventional residual](../examples/figures/source_independent_choi2011_residuals.png)

![Wavelets and residual traces at 6 km with their spectra](../examples/figures/source_independent_choi2011_traces.png)

No figure of Song et al. (2025) is reproduced: its figures show inversions
with a deep image prior on synthetic and field data.  [Source-independent correlation with a wrong wavelet](../examples/source_independent_song2025.ipynb)
checks instead, on a gather of shifted events, that the misfit has its
minimum at the true model when the wavelet of the modelling is wrong, while
the L2 and global correlation misfits do not.

![L2, global correlation and source-independent misfits with a wrong wavelet](../examples/figures/source_independent_song2025_wavelet.png)

## API

```python
from sweepx.loss import SourceIndependentCorrelationLoss, SourceIndependentL2Loss
SourceIndependentL2Loss(ref_trace=0)(syn, obs)
SourceIndependentL2Loss(ref_trace="mean")(syn, obs)
SourceIndependentCorrelationLoss(ref_trace=0)(syn, obs)
SourceIndependentCorrelationLoss(ref_trace=[3, 5, 7], offset_one=True)(syn, obs)
```

## Tests

`tests/loss/test_paper_eqs_si_mpbae.py` checks eqs. 3 and 5 of Choi &
Alkhalifah and eq. 4 of Song et al. against `np.convolve`, that both misfits
are blind to the wavelet while a moved trace is seen, that both stay at
their minimum for a wrong wavelet when the record cuts events off, that the
gradient of
$E$ is the correlated residuals of eqs. 13 and 14, the checks on the
reference trace, that the average reference uses the live traces and that a
masked reference trace drops its shot.  `tests/loss/test_gradient_fd.py`
checks the gradients against finite differences, and
`tests/loss/test_mask_and_dead_traces.py` checks masks and dead traces.

## References

* Choi, Y. & Alkhalifah, T. (2011). *Source-independent time-domain waveform
  inversion using convolved wavefields: Application to the encoded
  multisource waveform inversion.* **Geophysics** 76 (5), R125-R134.
  doi:[10.1190/geo2010-0210.1](https://doi.org/10.1190/geo2010-0210.1)
* Song, C., Alkhalifah, T., Waheed, U. B., Wang, S. & Liu, C. (2025). *A
  new practical and effective source-independent full-waveform inversion
  with a velocity-distribution supported deep image prior: Applications to
  two real datasets.* arXiv:[2503.00658](https://arxiv.org/abs/2503.00658)
