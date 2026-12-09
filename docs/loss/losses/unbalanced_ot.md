# Unbalanced optimal transport (KL-relaxed Sinkhorn, Wasserstein-Fisher-Rao, mixed L1/W2)

`UnbalancedSinkhornLoss` makes each trace non-negative but does not scale
it to unit mass; the marginal constraints of the transport problem are
relaxed by Kullback-Leibler penalties, so traces of different mass can be
compared (Li et al. 2022).  `cost="wfr"` gives the Wasserstein-Fisher-Rao
metric of Zhou et al. (2023).  `MixedL1WassersteinLoss` compares the
shapes of the normalised traces with $W_2^2$ and their masses with a
squared difference (Li et al. 2022).

## Definition

$a = (a_i)$ and $b = (b_j)$ are the transformed synthetic and observed
samples at times $t_i$.

| Quantity | Formula | Paper |
|---|---|---|
| KL divergence | $\mathrm{KL}(x\,\vert\,a) = \sum_i x_i\log(x_i/a_i) - x_i + a_i$ | Li et al. 2022, eq. 10 |
| Unbalanced OT | $W_{2,\varepsilon_u}^2 = \min_{P\ge0}\langle P, C\rangle + \varepsilon_u\mathrm{KL}(P\mathbf 1\,\vert\,a) + \varepsilon_u\mathrm{KL}(P^T\mathbf 1\,\vert\,b)$, $C_{ij} = \lvert t_i - t_j\rvert^2$ | eqs. 17-19 |
| Scaling iteration | $u = \bigl(a / Kv\bigr)^{\varepsilon_u/(\varepsilon_u+\varepsilon)}$, $v = \bigl(b / K^Tu\bigr)^{\varepsilon_u/(\varepsilon_u+\varepsilon)}$, $K = e^{-C/\varepsilon}$ | algorithm 2 |
| Gradient | $\partial/\partial a_i = \varepsilon_u\bigl(1 - u_i^{-\varepsilon/\varepsilon_u}\bigr)$ | algorithm 2 |
| Positivity | $d + k$ (eq. 26), $e^{kd}$ (eq. 27) | eqs. 26-27 |
| WFR cost | $c(x,y) = -\log\cos_+^2\bigl(\lvert x-y\rvert/(2\gamma)\bigr)$, $\cos_+(z) = 0$ for $z \ge \pi/2$ | Zhou et al. 2023, eqs. 3.3-3.4 |
| WFR metric | the problem above with KL weight 1 and this cost, times $2\gamma^2$ | eqs. 3.7-3.8 |
| Mixed L1/W2 | $E_m = W_2^2(\hat a, \hat b) + \lambda_m(\lVert a\rVert_1 - \lVert b\rVert_1)^2$, $\hat a = a/\lVert a\rVert_1$ | Li et al. 2022, eqs. 20-22 |
| $W_2^2$ of the mixed misfit | $\langle P_\varepsilon, C\rangle$, $P_\varepsilon = \mathrm{diag}(u)K\mathrm{diag}(v)$ of the balanced Sinkhorn iteration | algorithm 1 |
| Gradient of the mixed misfit | $\nabla E_m = D_{\hat a}^T\,\varepsilon\log u + 2\lambda_m(\lVert a\rVert_1 - \lVert b\rVert_1)\mathbf 1$, $(D_{\hat a})_{ij} = \partial\hat a_i/\partial a_j$ | algorithm 1, eqs. 24-25 |

`UnbalancedSinkhornLoss` returns, per trace, the regularised dual

$$
\max_{f,g}\ \rho\langle a, 1 - e^{-f/\rho}\rangle + \rho\langle b, 1 - e^{-g/\rho}\rangle
- \varepsilon\sum_{ij} e^{(f_i + g_j - C_{ij})/\varepsilon},
$$

whose maximiser is the fixed point of algorithm 2 with
$u = e^{f/\varepsilon}$, $v = e^{g/\varepsilon}$ and $\rho = \varepsilon_u$;
its derivative with respect to $a_i$ is $\rho(1 - e^{-f_i/\rho})$, the
gradient of algorithm 2.

## Options

| Argument | Meaning |
|---|---|
| `epsilon` | entropic regularisation $\varepsilon$ (default `1e-3`); dimensionless for `cost="quadratic"`, in units of the WFR cost for `cost="wfr"` |
| `rho` | KL weight $\varepsilon_u$ (default 1); only for `cost="quadratic"` |
| `cost` | `"quadratic"` (default, Li et al. 2022) or `"wfr"` (Zhou et al. 2023) |
| `gamma` | length scale $\gamma$ of the WFR cost, in time units; required for and only used with `cost="wfr"` |
| `positive` | `"linear"` ($d + c$, default), `"exp"` ($e^{cd}$), `"square"`, `"abs"`, `"softplus"` |
| `c` | $k$ of eqs. 26-27; only for `"linear"` (default: from the data) and `"exp"` (default 1) |
| `beta` | parameter of `"softplus"` |
| `max_iter`, `tol` | at most `max_iter` sweeps (default 10000), stop when the potentials change by less than `tol` (default `1e-9`) |
| `lam` | $\lambda_m$ of eq. 22 (`MixedL1WassersteinLoss`, default `1e-10`) |

## Differences from the papers

* Value.  Algorithm 2 of Li et al. (2022) returns the transport cost plus
  the two KL terms at the regularised plan, without the entropy term, while
  its gradient is that of the regularised dual.  Here the value is the
  regularised dual, so value and gradient agree; it exceeds the value of
  algorithm 2 by $\varepsilon\sum_{ij}P_{ij}(\log P_{ij} - 1)$ at the
  optimal plan.  Eq. 3.8 of Zhou et al. (2023) also adds the constant
  $\varepsilon n_t^2$ (times $2\gamma^2$), which is left out.
* Masses.  $a$ and $b$ are the transformed samples without $\Delta t$, as
  in the discrete measures of Li et al. (2022), eq. 16.  Zhou et al.
  (2023) integrate over time; multiply the data by $\sqrt{\Delta t}$ before
  squaring to get their scaling.
* Times.  For `cost="quadratic"` the cost is built on the time axis mapped
  to $[0, 1]$ and the value is multiplied by $T^2$, $T = (n_t-1)\Delta t$,
  as for [`SinkhornLoss`](sinkhorn.md).  This equals the problem on
  physical times with $T^2\varepsilon$ and $T^2\rho$.  The defaults
  `epsilon=1e-3` and `rho=1` are those of the 1-s traces of Li et al.
  (2022, section 4.1).  For `cost="wfr"`, $t_i = i\,\Delta t$.
* With `c=None` the linear constant is
  $\max(\lvert d_\mathrm{syn}\rvert, \lvert d_\mathrm{obs}\rvert) + 10^{-6}$
  over all live traces of the call and stays in the autograd graph.
* Stopping.  The loop stops on the change of the potentials; Li et al.
  (2022) stop on the relative change of the transport cost.  Zhou et al.
  (2023) decrease $\varepsilon$ during the iteration; this is not done.
* Translation step.  After each sweep both potentials are moved by the
  optimal common translation $(f + \lambda, g - \lambda)$ (Séjourné et al.
  2022, eq. 8).  The fixed point is that of algorithm 2; without the step
  the iteration contracts only by $\rho/(\rho + \varepsilon)$ per sweep,
  which needs of the order of $10^4$ sweeps for the settings of Li et al.
  (2022).
* Sections 4.2 and 5 of Li et al. (2022) treat a whole shot gather as one
  measure in (time, receiver); here each trace is a separate 1-D measure.
* `MixedL1WassersteinLoss`: as in the paper, $W_2^2$ is the transport cost
  $\langle P_\varepsilon, C\rangle$ and its gradient is the potential of
  the regularised problem, which is not the derivative of the value: the
  two differ by the derivative of the entropy of the plan.  The gradient
  therefore does not pass a finite-difference check against the value, and
  a line search sees a slightly different function from the one the
  gradient describes.  Eq. 24 writes $(D_{\hat a})\nabla W_2^2$; the chain
  rule needs the transpose, used here.  The masses are
  sums of samples without $\Delta t$, so `lam` depends on the number of
  samples and on the amplitude; the examples of the paper use $\lambda_m$
  from $10^{-10}$ to $10^{-20}$.
* The mask is applied as a mute and fully masked traces are skipped.
  `reduction="mean"` averages over the live traces.

## Cost and limits

* Each sweep costs $O(n_t^2)$ per trace in time and memory.  With
  `epsilon=1e-3`, 41 to 51 traces of 1001 samples took between one and
  eleven minutes to `tol=1e-7` on 8 CPU threads.  Smaller `epsilon` needs
  more sweeps.
* With `cost="wfr"` no mass is moved further than $\pi\gamma$: beyond that
  distance the misfit no longer depends on the shift.
* The value is not zero for identical traces: it is the entropic
  regularisation of the transport of a trace onto itself.

## Figures of the papers

[Unbalanced and mixed L1/Wasserstein misfits of a dilated wavelet](../examples/unbalanced_ot_li2022.ipynb) reproduces Figure 5 of Li et al. (2022): the misfit between a wavelet and the same wavelet with another width, for the linear and exponential normalisations and three values of $k$. As in the paper, the minimum of the UOT distance moves to smaller widths as $k$ grows with the linear normalisation and towards the true width with the exponential one; with $k = 0.1$ it lies slightly further right than in the paper. The minima of the mixed distance are at the true width for every $k$, as in the paper. With the regularised dual value in place of $\langle P_\varepsilon, C\rangle$ they would move to narrower wavelets, like those of the UOT distance; the UOT curves of the paper, on the other hand, match the dual value and not the value of its algorithm 2, whose minima are all near the true width. The page uses 501 samples instead of 1001 to keep the run time short. Figure 3 (time shifts) is not drawn, because it takes about an hour; computed with 1001 samples and the same 51 shifts, its four panels match those of the paper.

![UOT and mixed misfits against the width of the wavelet](../examples/figures/unbalanced_ot_li2022_dilation.png)

No figure of Zhou et al. (2023) is reproduced: its examples locate earthquakes in 2-D models.

## API

```python
from sweepx.loss import UnbalancedSinkhornLoss, MixedL1WassersteinLoss
UnbalancedSinkhornLoss(epsilon=1e-3, rho=1.0, positive="linear", c=0.45, dt=dt)(syn, obs)
UnbalancedSinkhornLoss(positive="exp", c=1.0, dt=dt)(syn, obs)                      # eq. 27
UnbalancedSinkhornLoss(cost="wfr", gamma=0.05, epsilon=0.01, positive="square", dt=dt)(syn, obs)
MixedL1WassersteinLoss(lam=1e-10, positive="linear", c=0.45, dt=dt)(syn, obs)       # eq. 22
```

## Tests

`tests/loss/test_paper_eqs_uot.py` compares the value and the gradient with
algorithm 2 of Li et al. (2022) written in numpy (plain scaling
iterations, no translation step), the WFR value with eq. 3.8 of Zhou et
al. (2023), and the mixed misfit and its gradient with eqs. 22 and 24.  It
also checks the scaling with the trace duration, that WFR does not move
mass further than $\pi\gamma$, and parameter validation.
`tests/loss/test_gradient_fd.py` checks the gradients against finite
differences (not that of the mixed misfit, see above), and `tests/loss/test_mask_and_dead_traces.py` checks masks
and dead traces.

## References

* Li, D., Lamoureux, M. P. & Liao, W. (2022). *Application of an
  unbalanced optimal transport distance and a mixed L1/Wasserstein
  distance to full waveform inversion.* **Geophys. J. Int.** 230 (2),
  1338-1357. doi:[10.1093/gji/ggac119](https://doi.org/10.1093/gji/ggac119)
* Séjourné, T., Vialard, F.-X. & Peyré, G. (2022). *Faster unbalanced
  optimal transport: translation invariant Sinkhorn and 1-D Frank-Wolfe.*
  **AISTATS 2022**, PMLR 151, 4995-5021.
  arXiv:[2201.00730](https://arxiv.org/abs/2201.00730)
* Zhou, D., Chen, J., Wu, H., Yang, D. & Qiu, L. (2023). *The
  Wasserstein-Fisher-Rao metric for waveform based earthquake location.*
  **J. Comput. Math.** 41 (3), 437-457.
  doi:[10.4208/jcm.2109-m2021-0045](https://doi.org/10.4208/jcm.2109-m2021-0045)
