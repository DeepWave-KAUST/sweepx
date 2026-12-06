# Adaptive Waveform Inversion (AWI)

`AWILoss` computes, for each trace, the matching filter that turns the
synthetic into the observed trace and penalises its energy away from zero lag
(Warner & Guasch 2016, forward AWI).

## Definition

| Quantity | Formula | Paper |
|---|---|---|
| Matching filter (least squares) | $w = \arg\min_w \tfrac12\lVert Pw - d\rVert^2$ | Warner & Guasch 2016, eq. 2 |
| Its solution | $w = (P^TP)^{-1}P^Td$ | eq. 3 |
| Objective (forward AWI) | $f = \dfrac12\,\dfrac{\lVert Tw\rVert^2}{\lVert w\rVert^2}$ | eq. 4 |
| Reverse filter and objective (not used here) | $v = (D^TD)^{-1}D^Tp$, $f = \dfrac12\,\dfrac{\lVert Tv\rVert^2}{\lVert v\rVert^2}$ | eqs. 5–6 |
| Stabilised reverse filter (not used here) | $w = (D^TD + \mu I)^{-1}D^Tp$ | Guasch et al. 2019, eq. 2 |

$p$ is the predicted trace, $d$ the observed trace, $P$ and $D$ their
convolution matrices and $T$ a diagonal weight that grows with the magnitude
of the lag.

The code evaluates

$$
W(\omega) = \frac{\overline{S(\omega)}\,O(\omega)}
                 {|S(\omega)|^2 + \epsilon\,\max_\omega |S(\omega)|^2},
\qquad
J = \frac12\,\frac{\sum_\tau \tau^2\,w(\tau)^2}{\sum_\tau w(\tau)^2},
\qquad w = \mathcal F^{-1}W ,
$$

with $S$, $O$ the spectra of the synthetic and observed traces zero-padded to
`2 * nt` samples and $\tau$ the lag in seconds. $J$ is eq. 4 with
$T(\tau)=\tau$.

## Differences from the paper

* The filter comes from a circular spectral division on traces padded to
  `2 * nt` samples, not from the time-domain Toeplitz system of eq. 3. The
  paper gives no frequency-domain formula. The filter has `2 * nt`
  coefficients at lags `-nt, ..., nt - 1` samples. The two solutions are not
  identical.
* The filter maps the synthetic onto the observed trace (forward AWI,
  eqs. 3–4). The examples of Warner & Guasch (2016, Appendix C) and
  Guasch et al. (2019, eqs. 2–3) use the reverse filter (eqs. 5–6). The
  reverse form is `DeconvolutionLoss(direction="obs", normalize=True)`.
* The stabiliser is `epsilon` times the peak of $|S|^2$ of each trace, with
  default `epsilon=1e-4`; it depends on the synthetic and is differentiated.
  The paper adds a small positive number to the diagonal of $P^TP$ (text
  after eq. 3); Guasch et al. (2019) use 1 % of the zero-lag autocorrelation
  and the examples of Warner & Guasch (2016, Appendix C) use "10 % noise
  stabilization".
* $T(\tau)=\tau$ in seconds over all `2 * nt` lags. There is no maximum lag
  and no Gaussian weight (the paper's examples use a Gaussian with a standard
  deviation of 5 % of the maximum lag and maximise the functional).
* Eq. 4 is written for one trace. `reduction="mean"` (default) averages the
  per-trace values.
* `mask` is applied as a mute to both traces before the filter is computed;
  traces that are masked everywhere are left out.
* Identical traces give a small positive value, not zero, because of the
  stabiliser and the finite bandwidth.

## Behaviour for a time shift

For a pure time shift $\Delta t$ the filter is a band-limited impulse at lag
$\Delta t$, so $J \approx \tfrac12(\Delta t)^2$ plus the small value obtained
for identical traces. $J$ grows monotonically with the shift over a range
where the L2 misfit oscillates
(`test_awi_monotone_across_l2_cycle_skipping`). $J$ does not change when
either trace is multiplied by a positive constant.

## API

```python
from sweepx.loss import AWILoss
AWILoss(dt=1e-3, epsilon=1e-4)(syn, obs)
```

A smaller `epsilon` gives a sharper filter on noise-free data; a larger one
damps the frequencies where the synthetic spectrum is weak.

## Tests

`tests/loss/test_awi.py` checks:

* invariance under positive amplitude scaling of either input,
* monotone growth with small time shifts,
* monotone growth over a shift range where L2 is not monotone,
* finite gradients through the spectral division,
* parameter validation,
* the functional alias `awi_loss`.

## References

* Warner, M. & Guasch, L. (2016). *Adaptive waveform inversion: Theory.*
  **Geophysics** 81 (6), R429-R445.
  doi:[10.1190/geo2015-0387.1](https://doi.org/10.1190/geo2015-0387.1)
* Guasch, L., Warner, M. & Ravaut, C. (2019). *Adaptive waveform
  inversion: Practice.* **Geophysics** 84 (3), R447-R461.
  doi:[10.1190/geo2018-0377.1](https://doi.org/10.1190/geo2018-0377.1)
* Warner, M. & Guasch, L. (2014). *Adaptive waveform inversion: Theory.*
  SEG Tech. Progr. Expanded Abstracts, pp. 1089-1093.
  doi:[10.1190/segam2014-0371.1](https://doi.org/10.1190/segam2014-0371.1)
  (not checked against this abstract)
