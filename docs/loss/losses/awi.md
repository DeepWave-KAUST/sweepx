# Adaptive Waveform Inversion (AWI)

`AWILoss` computes, for each trace, the least-squares matching filter between
the observed and the synthetic trace and penalises its energy away from zero
lag (Warner & Guasch 2016; Guasch et al. 2019). The default is reverse AWI
with a time-domain filter.

## Definition

| Quantity | Formula | Paper |
|---|---|---|
| Forward filter (least squares) | $w = \arg\min_w \tfrac12\lVert Pw - d\rVert^2$, $w = (P^TP)^{-1}P^Td$ | Warner & Guasch 2016, eqs. 2–3 |
| Forward objective | $f = \dfrac12\,\dfrac{\lVert Tw\rVert^2}{\lVert w\rVert^2}$ | eq. 4 |
| Reverse filter | $v = (D^TD)^{-1}D^Tp$ | eq. 5 |
| Reverse objective | $f = \dfrac12\,\dfrac{\lVert Tv\rVert^2}{\lVert v\rVert^2}$ | eq. 6 |
| Stabilised reverse filter | $w = (D^TD + \mu I)^{-1}D^Tp$, $\mu$ = 1 % of the zero-lag autocorrelation | Guasch et al. 2019, eq. 2 |
| Weight | $T = \lvert\tau\rvert$ ("simplest usable form", minimise) or a Gaussian centred at zero lag, $\sigma$ = 5 % of the maximum lag (maximise) | text after eq. 4; Appendix C; Guasch et al. 2019, text after eq. 3 |

$p$ is the predicted trace, $d$ the observed trace, $P$ and $D$ the Toeplitz
matrices that convolve with them.

With the defaults the code evaluates eqs. 5–6 in the stabilised form of
Guasch et al. (2019):

$$
(R_{dd} + \mu\,r_{dd}(0)\,I)\,v = c_{dp},
\qquad
J = \frac12\,\frac{\sum_l \tau_l^2\,v_l^2}{\sum_l v_l^2},
\qquad \tau_l = l\,\Delta t,\; l=-L,\dots,L ,
$$

with $r_{dd}(k)=\sum_t d_t d_{t+k}$, $(R_{dd})_{ij}=r_{dd}(i-j)$,
$c_{dp}(l)=\sum_t d_t p_{t+l}$, $L = nt-1$ and $\mu = 0.01$.

## Options

| Argument | Effect |
|---|---|
| `direction="syn"` | forward AWI, eqs. 3–4: $(R_{pp} + \mu\,r_{pp}(0) I)\,w = c_{pd}$ |
| `weight="gaussian"`, `sigma` | $T^2 = 1 - e^{-\tau^2/\sigma^2}$, i.e. $J = \tfrac12 - f_G$ with $f_G$ the Gaussian-weighted functional that the papers maximise; `sigma` defaults to 5 % of the maximum lag |
| `mu` | stabiliser relative to the energy of the trace that is divided by (default 0.01) |
| `max_lag` | filter restricted to $\lvert\tau\rvert \le$ `max_lag` seconds |
| `solver="spectral"`, `epsilon` | circular spectral division on traces padded to `2 * nt` samples, $\overline{A}B/(\lvert A\rvert^2+\epsilon\max\lvert A\rvert^2)$, default `epsilon=1e-4`; `AWILoss(direction="syn", solver="spectral")` is forward AWI with that filter |
| `cg_tol`, `cg_max_iter` | tolerance and iteration limit of the solve |
| `normalize=False` | drop the denominator: $J = \tfrac12\sum_l T_l^2 v_l^2$; with `direction="syn"` this is the matched source waveform inversion (MSWI) objective of Symes (2024, eqs. 6-7), with $\sigma = \mu\,r_{pp}(0)$ |

Arguments that have no effect in the chosen mode raise `ValueError`
(`epsilon` with `solver="lsq"`; `mu`, `max_lag`, `cg_tol`, `cg_max_iter` with
`solver="spectral"`; `sigma` with `weight="linear"`).

## Differences from the paper

* Default form: reverse AWI (eqs. 5–6), which the examples of Warner & Guasch
  (2016, Appendix C) and the definition of Guasch et al. (2019) use. The
  theory section of Warner & Guasch (2016) also defines forward AWI
  (eqs. 3–4): `direction="syn"`.
* Default weight: $T=\lvert\tau\rvert$ in seconds, minimised. The examples of
  both papers use the Gaussian weight and maximise; `weight="gaussian"`
  returns $\tfrac12 - f_G$.
* Stabiliser: relative to the zero-lag autocorrelation, default 0.01 (Guasch
  et al. 2019). Warner & Guasch (2016, Appendix C) state "10 % noise
  stabilization" without a formula; `mu=0.1` is the closest setting. With
  `direction="syn"` the stabiliser depends on the synthetic and is
  differentiated. A trace of zeros gets the diagonal `1e-30`.
* Convolution matrix: the papers do not state the number of rows of $P$ and
  $D$. The convolution is not truncated here, so $D^TD$ is the Toeplitz
  autocorrelation matrix.
* Filter length: `2 L + 1` coefficients, $L = nt-1$. `max_lag` shortens the
  filter itself; the papers do not say whether their maximum lag limits the
  filter or only the weight.
* Solution method: conjugate gradients with a circulant preconditioner to a
  relative residual of `1e-12` (double) or `1e-5` (single precision). The
  gradient comes from one more solve of the same system; second derivatives
  through the solve are not available.
* Eq. 6 is written for one trace. `reduction="mean"` (default) averages the
  per-trace values.
* The denominator is clamped at `1e-30`; a synthetic trace of zeros gives the
  value 0 and a zero gradient.
* `mask` is applied as a mute to both traces before the filter is computed;
  traces that are masked everywhere are left out.
* `normalize=False` (MSWI): the factor $\tfrac12$ is added, and the
  stabiliser is relative to the energy of the trace that is divided by,
  where Symes (2024, eq. 6) uses an absolute $\sigma$.  The value scales
  with the squared amplitude ratio of the two traces.  Eq. 5 of Symes
  (2024) is the normalised objective of the default.

## Identical traces

For $p = d$ the filter is $(R_{dd} + \mu r_{dd}(0) I)^{-1} r_{dd}$: a
band-limited spike of finite width, not a single coefficient, so $J>0$
(half the second moment of the squared spike). Warner & Guasch (2016,
"Pathological cases") describe the same filter. For a 10 Hz Ricker
(`dt` = 1 ms, 1000 samples, default weight) it is $5.6\times10^{-4}$ s$^2$:
1 % of the value at a shift of 0.3 s, but equal to the shift term
$\tfrac12(\Delta t)^2$ at $\Delta t \approx 33$ ms, a third of the dominant
period, and 92 % of the value at a 10 ms shift.  For shifts smaller than
about a third of the period this offset dominates $J$.

## Behaviour for a time shift

For a pure time shift $\Delta t$ the filter is the band-limited spike at lag
$\Delta t$, so with the linear weight
$J \approx \tfrac12(\Delta t)^2 + J(\text{identical})$: one minimum at zero
shift and convex over the whole range tested ($\pm 0.3$ s, 10 Hz Ricker). With
the Gaussian weight $J$ rises to $\tfrac12$ within about $2\sigma$ and is
flat beyond; it is convex only for $\lvert\Delta t\rvert \lesssim 0.7\sigma$.
$J$ does not change when either trace is multiplied by a positive constant.

## Figures of the papers

[Single source-receiver gradients of FWI and AWI](../examples/awi_guasch2019.ipynb) reproduces Figure 12 of Guasch et al. (2019) with `AWILoss(weight="gaussian")`. As in the paper, the AWI gradient for one source and one receiver has a narrower central lobe than the FWI gradient and sidebands of alternating sign, and the pattern hardly depends on the stabiliser. With the linear weight $T = |\tau|$ the update on the source-receiver line has the wrong sign, unlike the statement of the paper, which shows no gradient for this weight; the cause is not known.

![FWI and AWI gradients for one source and one receiver](../examples/figures/awi_guasch2019_gradients.png)

[OTMF and AWI for shifted, scaled and polarity-reversed wavelets](../examples/otmf_sun2019.ipynb) compares AWI in the form of eq. 19 of Sun & Alkhalifah (2019b) (`AWILoss(solver="spectral", epsilon=0.1)`) with the other misfits against a time shift (their Figures 3 and 4). As in the paper, AWI increases monotonically with the shift and is not changed by an amplitude factor.

[AWI and MSWI for a shifted wavelet](../examples/mswi_symes2024.ipynb) checks Proposition 4 of Symes (2024) with `AWILoss(direction="syn")` and `normalize=False`, in place of his figures, which show 2-D inversions. As stated there, for a trace shifted by $\Delta\tau$ and a wavelet of width $\lambda$, the AWI value differs from $\tfrac12\Delta\tau^2$ by a term of order $\lambda^2$, and $\lambda$ times the MSWI value approaches a multiple of $\Delta\tau^2$ with an error of order $\lambda$.

![AWI and MSWI against squared time shift for four wavelet widths](../examples/figures/mswi_symes2024_prop4.png)

No figure of Warner & Guasch (2016) is reproduced: its figures show velocity models, shot records and inversion results, none the misfit of single traces.

## API

```python
from sweepx.loss import AWILoss
AWILoss(dt=1e-3)(syn, obs)                                  # reverse AWI, eqs. 5-6
AWILoss(dt=1e-3, direction="syn")(syn, obs)                 # forward AWI, eqs. 3-4
AWILoss(dt=1e-3, weight="gaussian", mu=0.1)(syn, obs)       # Appendix C settings
AWILoss(dt=1e-3, direction="syn", solver="spectral")(syn, obs)  # spectral division
AWILoss(dt=1e-3, direction="syn", normalize=False)(syn, obs)   # MSWI, Symes 2024
```

The time-domain solve costs about 10–20 times the spectral division
(CPU, 200 traces of 500–2000 samples).

## Tests

`tests/loss/test_paper_eqs_mf.py` compares with dense least-squares solutions
of eqs. 3–6 (default, `direction="syn"`, Gaussian weight, `max_lag`, identical
traces, both spectral forms). `tests/loss/test_awi.py` checks amplitude
invariance, monotone growth with shift, the quadratic growth of the default,
the saturation of the Gaussian weight, finite-difference gradients of every
option, masks and dead traces, single precision, the convergence warning and
parameter validation. `tests/loss/test_paper_eqs_options.py` compares
`normalize=False` with dense solutions of eqs. 6-7 of Symes (2024) and checks
that it scales with the squared amplitude of the observed trace.

## References

* Warner, M. & Guasch, L. (2016). *Adaptive waveform inversion: Theory.*
  **Geophysics** 81 (6), R429-R445.
  doi:[10.1190/geo2015-0387.1](https://doi.org/10.1190/geo2015-0387.1)
* Guasch, L., Warner, M. & Ravaut, C. (2019). *Adaptive waveform
  inversion: Practice.* **Geophysics** 84 (3), R447-R461.
  doi:[10.1190/geo2018-0377.1](https://doi.org/10.1190/geo2018-0377.1)
* Sun, B. & Alkhalifah, T. (2019b). *The application of an optimal
  transport to a preconditioned data matching function for robust
  waveform inversion.* **Geophysics** 84 (6), R923-R945.
  doi:[10.1190/geo2018-0413.1](https://doi.org/10.1190/geo2018-0413.1)
* Symes, W. W. (2024). *Adaptive waveform inversion for transmitted wave
  data.* arXiv:[2402.17696](https://arxiv.org/abs/2402.17696)
