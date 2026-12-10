# Max-pooling envelope (MPBAE, MPBAEP)

`MaxPoolEnvelopeLoss` replaces the Hilbert envelope by $q$ successive 2-D
max-pooling operations on each shot gather (time by receiver) and compares
the pooled data with the Euclidean distance (Mu et al. 2026).  With
`patch` each pooled gather is divided into non-overlapping patches whose
distances are added (MPBAEP, shot patching).

## Definition

| Quantity | Formula | Paper |
|---|---|---|
| Max pooling, stride 1 | $Y_{i,j} = \max_{0 \le a < k_h,\ 0 \le b < k_w} X_{i+a,\ j+b}$, kernel $(k_h, k_w) = (2, 2)$ | Mu et al. 2026, eq. 6 |
| Pooled data | $\zeta = \mathrm{MaxPool}^{q}(d)$, each operation shortens both axes by one sample | section 2.2 |
| Euclidean loss | $L = \sqrt{\sum (d_\mathrm{sim} - d_\mathrm{obs})^2}$ | eq. 2 |
| MPBAE | $L_\mathrm{MPBAE} = \sqrt{\sum (\zeta_\mathrm{sim} - \zeta_\mathrm{obs})^2}$ | eq. 5 |
| Energy normalisation | $\hat d = d / \lVert d\rVert_2$ | eq. 7 |
| MPBAE of normalised data | eq. 5 applied to $\hat d$ | eq. 9 |
| MPBAEP | sum over non-overlapping patches of $s_1$ receivers by $s_2$ samples of eq. 9 on each patch | section 2.3 |

The value is the distance itself, not its square.  The examples of the
paper use $s_1 = s_2 = 64$ and $q$ from 4 to 18.

## Options

| Argument | Meaning |
|---|---|
| `q` | number of pooling operations (default 10); `q=0` gives eq. 2 (or eq. 7 when normalised) |
| `kernel` | pooling kernel (samples, receivers), default `(2, 2)`; `(2, 1)` pools along time only |
| `patch` | `None` (default): one distance over all data (MPBAE); `(n_t, n_r)`: patches of $s_2 = n_t$ samples by $s_1 = n_r$ receivers (MPBAEP) |
| `normalize` | `True` (default): normalise each shot gather before pooling (eqs. 7 and 9); `False`: eq. 5 |
| `eps` | norm below which a shot gather counts as zero |

## Differences from the paper

* The paper writes $\hat d = d/\lVert d\rVert_2$ without saying over which
  samples the norm is taken.  Here it is taken per shot gather (all
  receivers, samples and components of one shot).  A gather of zeros stays
  zero and carries no gradient.
* When the pooled axes are not multiples of the patch size the last patch
  along each axis is smaller; the paper does not say how the edges are
  handled.
* Without patches the value is eq. 5 (or 9) for all shots of the call
  together, so it depends on how the shots are split between calls.  With
  patches, `reduction="sum"` adds the patch distances as in the paper and
  `"mean"` divides the sum by the number of patches.  `"none"` returns the
  patch distances, shape `(ns, nc, n_t, n_r)`.
* A kernel of 2 receivers needs at least $q + 1$ receivers.  For the 1-D
  examples of the paper (Figures 1 and 3-5) use `kernel=(2, 1)`.
* The Euclidean distance has no gradient at a zero residual; PyTorch returns
  zero there.
* The mask is applied as a mute before normalisation and pooling.  Pooling
  across receivers takes the maximum over neighbouring traces, so a muted
  trace still takes part in the pooled value of its neighbour.

## Cost and limits

* One pooling operation is one `max_pool2d` call; the cost is $q$ passes
  over the data, much less than one wave simulation.
* The gradient of a maximum goes to one sample of each window, so the
  adjoint source is sparse and blocky.
* $q$ sets the width of the envelope: $q$ operations with a kernel of 2
  samples act as a running maximum over $q + 1$ samples.  A larger $q$
  removes more of the oscillation and widens the basin of a time shift,
  at the cost of resolution.

## Figures of the papers

[Max-pooling envelope of shifted wavelets](../examples/max_pool_envelope_mu2026.ipynb) reproduces Figures 1, 3, 4 and 5 of Mu et al. (2026) with `max_pool_envelope` and `MaxPoolEnvelopeLoss(kernel=(2, 1))`: the spectra of a Ricker wavelet, of its Hilbert envelope and of its MPBAE, and the misfit of shifted, damped and noisy wavelets.  As in the paper, the MPBAE has more energy at low frequencies than the wavelet, the Euclidean misfit has side maxima and is flat for shifts larger than the wavelet while the MPBAE misfit grows over a range of shifts that widens with $q$, and with patches of one sample the misfit grows linearly.  Figure 4(a) of the paper draws the damped wavelets mirrored with respect to the formula in its text; the curves of panel (b) agree with the paper.  The paper does not give the sampling interval of Figures 3 to 5; 3 ms is used.

![Euclidean, envelope and MPBAE misfits against time shift](../examples/figures/max_pool_envelope_mu2026_shift.png)

## API

```python
from sweepx.loss import MaxPoolEnvelopeLoss, max_pool_envelope
MaxPoolEnvelopeLoss(q=10)(syn, obs)                                   # eq. 9
MaxPoolEnvelopeLoss(q=10, patch=(64, 64), reduction="sum")(syn, obs)  # MPBAEP
MaxPoolEnvelopeLoss(q=0, normalize=False)(syn, obs)                   # eq. 2
max_pool_envelope(obs, q=10)                                          # pooled data
```

## Tests

`tests/loss/test_paper_eqs_si_mpbae.py` checks eqs. 5 and 9 and the patches
against the pooling written out in numpy, that `q=0` without normalisation
is eq. 2, and the output shapes.  `tests/loss/test_gradient_fd.py` checks
the gradient against finite differences with and without patches, and
`tests/loss/test_mask_and_dead_traces.py` checks masks and dead traces.

## References

* Mu, X., Saad, O. M., Wang, S. & Alkhalifah, T. (2026). *Mitigating cycle
  skipping in full waveform inversion using max-pooling-based approximate
  envelope and shot patching.* **Artificial Intelligence in Geosciences**,
  100293. doi:[10.1016/j.aiig.2026.100293](https://doi.org/10.1016/j.aiig.2026.100293),
  arXiv:[2605.09564](https://arxiv.org/abs/2605.09564)
