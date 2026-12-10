# Dynamic time warping (Sakoe–Chiba)

`DTWLoss` returns the time-normalised distance of dynamic time warping in
the symmetric form of Sakoe & Chiba (1978): the smallest weighted sum of
sample distances along a monotone, continuous alignment of the synthetic
and the observed trace, divided by the length of both traces.  The slope
constraint $P$ limits how many samples the alignment may advance along one
trace while it stays on one sample of the other.

## Definition

| Quantity | Formula | Paper |
|---|---|---|
| Sample distance | $d(i,j) = \lVert a_i - b_j\rVert$ | Sakoe & Chiba 1978, eq. 3 |
| Warping function | $F = c(1),\dots,c(K)$, $c(k) = (i(k), j(k))$, monotone and continuous, $c(1) = (1,1)$, $c(K) = (I,J)$ | eqs. 4-7 |
| Time-normalised distance | $D(a,b) = \dfrac{1}{N}\min_F\sum_{k=1}^K d(c(k))\,w(k)$, $N = I + J$ | eqs. 11 and 13 |
| Symmetric weights | $w(k) = (i(k) - i(k-1)) + (j(k) - j(k-1))$ | eq. 12 |
| DP-equation, $P = 0$ | $g(1,1) = 2d(1,1)$; $g(i,j) = \min\{g(i,j-1) + d(i,j),\ g(i-1,j-1) + 2d(i,j),\ g(i-1,j) + d(i,j)\}$ | eqs. 19 and 20 |
| DP-equation, $P = 1/2, 1, 2$ | the symmetric column of table I | table I |
| Adjustment window | $j - r \le i \le j + r$ | eqs. 8 and 21 |
| Distance | $D = g(I,J)/N$ | eq. 22 |

For $P = 1$, the condition the paper finds best (section IV-B),

$$
g(i,j) = \min\begin{cases}
g(i-1,j-2) + 2d(i,j-1) + d(i,j)\\
g(i-1,j-1) + 2d(i,j)\\
g(i-2,j-1) + 2d(i-1,j) + d(i,j)
\end{cases}
$$

so the alignment cannot step twice in a row along one trace.

The minimising alignment does not change under small changes of the data
except where two alignments have the same cost, so $D$ is piecewise linear
in $d$.  The gradient is that of $\frac1N\sum_k w(k)\,d(c(k))$ along the
minimising alignment, found by following the branches of the DP-equation
back from $(I,J)$.

## Options

| Argument | Meaning |
|---|---|
| `slope` | slope constraint $P$ of table I: 0, 0.5, 1 (default) or 2 |
| `band` | window length $r$ of eq. 21, in samples; `None` (default): no window |
| `cost` | `"abs"` (default): $d(i,j) = \lvert a_i - b_j\rvert$; `"squared"`: $(a_i - b_j)^2$ |

## Differences from the paper

* The traces are sequences of scalars, so the norm of eq. 3 is the absolute
  value.  `cost="squared"` uses the squared difference, the cost of Hale
  (2013, eq. 1) and of [`SoftDTWLoss`](soft_dtw.md).
* Only the symmetric form is implemented; the paper finds it better than
  the asymmetric form.
* The two traces have the same length, so $N = 2n_t$.
* Where two branches of the DP-equation have the same value, the first one
  in the order of table I is taken; the gradient is that of this alignment.
* The mask is applied as a mute and fully masked traces are skipped.
  `reduction="mean"` averages over the live traces.

## Cost and limits

* The DP-equation runs over the anti-diagonals $i + j = k$, one whole
  anti-diagonal per step; forward and backward each take $O(n_t^2)$ time
  and memory per trace.  On a CPU, 32 traces of 2001 samples take about
  5 s forward and 6 s backward.  `band` does not reduce the cost: the
  cells outside the window are computed and discarded.
* $D$ is continuous but not differentiable where two alignments have the
  same cost, and with `cost="abs"` where $a_i = b_j$ on the alignment.
  [`SoftDTWLoss`](soft_dtw.md) replaces the minimum by a soft minimum and
  is differentiable everywhere.
* $D \ge 0$, and $D = 0$ for identical traces.  A larger $P$ only removes
  alignments, so $D$ does not decrease with $P$.

## Figures of the paper

No figure of Sakoe & Chiba (1978) is reproduced: its figures are sketches
of the warping function and the slope constraints, and its experiments are
on spoken words.  Table I and eqs. 19-22 are checked cell by cell in the
tests.

## API

```python
from sweepx.loss import DTWLoss, dtw_loss
DTWLoss(slope=1, band=50)(syn, obs)
dtw_loss(syn, obs, slope=0, cost="squared")
```

## Tests

`tests/loss/test_paper_eqs_dtw.py` checks:

* for $P = 0$, the minimum over all monotone, continuous alignments of
  short sequences, found by enumerating them;
* every $P$ of table I with and without the window and both costs, against
  the DP-equations written out cell by cell;
* that $D$ does not decrease with $P$ and is zero for identical traces;
* parameter validation.

`tests/loss/test_gradient_fd.py` checks the gradient against finite
differences for $P = 0$, 1 and 2.

## References

* Sakoe, H. & Chiba, S. (1978). *Dynamic programming algorithm
  optimization for spoken word recognition.* **IEEE Transactions on
  Acoustics, Speech, and Signal Processing** 26 (1), 43-49.
  doi:[10.1109/TASSP.1978.1163055](https://doi.org/10.1109/TASSP.1978.1163055)
* Hale, D. (2013). *Dynamic warping of seismic images.* **Geophysics**
  78 (2), S105-S115.
  doi:[10.1190/geo2012-0327.1](https://doi.org/10.1190/geo2012-0327.1)
