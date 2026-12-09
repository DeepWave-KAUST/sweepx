# Source-independent correlation of convolved wavefields

`SourceIndependentCorrelationLoss` convolves each predicted trace with a
reference trace of the observed shot gather, and each observed trace with
the same reference trace of the predicted gather.  Both products contain
the two source wavelets once, so a wrong wavelet in the modelling cancels.
The products are compared with the global correlation norm (Song et al.
2025).

## Definition

| Quantity | Formula | Paper |
|---|---|---|
| Convolved predicted trace | $u_s(x_r, t, v) * d_s(x_k, t)$ | Song et al. 2025, eq. 4 |
| Convolved observed trace | $d_s(x_r, t) * u_s(x_k, t, v)$ | eq. 4 |
| Misfit | $J_\mathrm{new}(v) = \displaystyle\sum_s\sum_r \int -\frac{u_s(x_r) * d_s(x_k)}{\lVert u_s(x_r) * d_s(x_k)\rVert_2}\cdot\frac{d_s(x_r) * u_s(x_k)}{\lVert d_s(x_r) * u_s(x_k)\rVert_2}\,\mathrm dt$ | eq. 4 |

$*$ is convolution in time, $\cdot$ the zero-lag correlation and $x_k$ the
reference receiver.  If $u = G_u * w_u$ and $d = G_d * w_d$, both products
are $G * G * w_u * w_d$ at the true model, so each term is $-1$ whatever
the two wavelets are.

## Options

| Argument | Meaning |
|---|---|
| `ref_trace` | receiver index $k$ of the reference trace: one integer for all shots, or one index per shot (required) |
| `offset_one` | `True`: return $1 -$ the correlation per trace, zero for a perfect match; same gradient |
| `eps` | norm of a convolved trace below which the trace counts as dead |

## Differences from the paper

* The convolution is the full linear convolution ($2n_t - 1$ samples),
  computed with zero-padded FFTs.  The paper does not state the length.
* `reduction="mean"` averages over the traces; the paper sums.
* The paper takes a near-offset trace as reference.  The reference trace
  itself ($r = k$) gives the correlation 1 for any model and contributes no
  gradient.
* Traces whose convolved norm does not exceed `eps` are treated as dead
  (zero correlation, no gradient).
* The mask is applied as a mute to both data sets before the convolution.
  Traces that are masked everywhere, and all traces of a shot whose
  reference trace is masked everywhere, are left out.

## Cost and limits

* Two FFT convolutions of length $2n_t - 1$ per trace, less than one wave
  simulation.
* The misfit cancels the wavelet but not amplitude information: like the
  global correlation norm, it ignores the amplitude of each trace.
* Noise in the reference trace enters every trace of the shot.

## Figures of the papers

No figure of Song et al. (2025) is reproduced: its figures show inversions
with a deep image prior on synthetic and field data.  [Source-independent correlation with a wrong wavelet](../examples/source_independent_song2025.ipynb)
checks instead, on a gather of shifted events, that the misfit has its
minimum at the true model when the wavelet of the modelling is wrong, while
the L2 and global correlation misfits do not.

![L2, global correlation and source-independent misfits with a wrong wavelet](../examples/figures/source_independent_song2025_wavelet.png)

## API

```python
from sweepx.loss import SourceIndependentCorrelationLoss
SourceIndependentCorrelationLoss(ref_trace=0)(syn, obs)
SourceIndependentCorrelationLoss(ref_trace=[3, 5, 7], offset_one=True)(syn, obs)
```

## Tests

`tests/loss/test_paper_eqs_si_mpbae.py` checks eq. 4 against `np.convolve`,
that each term is $-1$ at the true model with a different wavelet, the
checks on the reference trace and that a masked reference trace drops its
shot.  `tests/loss/test_gradient_fd.py` checks the gradient against finite
differences, and `tests/loss/test_mask_and_dead_traces.py` checks masks
and dead traces.

## References

* Song, C., Alkhalifah, T., Waheed, U. B., Wang, S. & Liu, C. (2025). *A
  new practical and effective source-independent full-waveform inversion
  with a velocity-distribution supported deep image prior: Applications to
  two real datasets.* arXiv:[2503.00658](https://arxiv.org/abs/2503.00658)
