# Sinkhorn divergence (entropic OT) misfit

`SinkhornLoss` turns each trace into a probability distribution on a time
axis mapped to $[0, 1]$ and returns the Sinkhorn divergence of Feydy et al.
(2019) for the cost $C_{ij} = (t_i - t_j)^2$, rescaled to squared time units.

## Definition

| Quantity | Formula | Paper |
|---|---|---|
| Entropy-regularised plan | $P^\lambda = \operatorname{argmin}_{P\in U(r,c)} \langle P, M\rangle - \tfrac1\lambda h(P)$, $\ \varepsilon = 1/\lambda$ | Cuturi 2013, eq. 2 |
| Entropic OT cost | $\mathrm{OT}_\varepsilon(\alpha,\beta) = \min_{\pi_1=\alpha,\,\pi_2=\beta} \displaystyle\int C\,\mathrm d\pi + \varepsilon\,\mathrm{KL}(\pi\,\vert\,\alpha\otimes\beta)$ | Feydy et al. 2019, eq. 1 |
| Sinkhorn divergence (default output) | $S_\varepsilon(p,q) = \mathrm{OT}_\varepsilon(p,q) - \tfrac12\mathrm{OT}_\varepsilon(p,p) - \tfrac12\mathrm{OT}_\varepsilon(q,q)$ | Feydy et al. 2019, eq. 3 |
| Plan from the potentials | $\pi = \exp\bigl(\tfrac1\varepsilon(f\oplus g - C)\bigr)\cdot(\alpha\otimes\beta)$ | Feydy et al. 2019, eq. 9 |
| Sinkhorn updates | $f_i = -\varepsilon\,\mathrm{LSE}_k\bigl(\log\beta_k + \tfrac1\varepsilon g_k - \tfrac1\varepsilon C(x_i,y_k)\bigr)$, $\ g_j = -\varepsilon\,\mathrm{LSE}_k\bigl(\log\alpha_k + \tfrac1\varepsilon f_k - \tfrac1\varepsilon C(x_k,y_j)\bigr)$ | Feydy et al. 2019, eqs. 20–22 |
| Value at the optimum | $\mathrm{OT}_\varepsilon = \langle\alpha, f\rangle + \langle\beta, g\rangle$ | Feydy et al. 2019, eqs. 13, 23 |
| Gradient | $\nabla\mathrm{OT}_\varepsilon = (f, g)$; $\ \partial_{\alpha_i} S_\varepsilon = f_i - p_i$ ($p$: potential of the symmetric problem) | Feydy et al. 2019, eqs. 15, 26 |
| Positivity, limits | $S_\varepsilon \ge 0$, zero only for $\alpha=\beta$; $S_\varepsilon \to \mathrm{OT}_0$ for $\varepsilon\to0$ | Feydy et al. 2019, eqs. 5–6, 4 |
| Log-domain iteration with the maximum subtracted | — | Schmitzer 2019, eq. 3.1 |

Equation numbers follow the arXiv versions (Cuturi: arXiv:1306.0895; Feydy
et al.: arXiv:1810.08278; Schmitzer: arXiv:1610.06519).

## Differences from the paper

* The code solves
  $\mathrm{OT}^{\#}_\varepsilon(p,q) = \min_\Pi \sum_{ij} C_{ij}\Pi_{ij} + \varepsilon\sum_{ij}\Pi_{ij}(\log\Pi_{ij}-1)$,
  i.e. the entropy is taken relative to the counting measure (the form of
  Cuturi 2013, eq. 2), not relative to $\alpha\otimes\beta$ (Feydy et al.
  2019, eq. 1).  Its potentials are those of eqs. 20–21 plus
  $\varepsilon\log p$ and $\varepsilon\log q$, and
  $\mathrm{OT}^{\#}_\varepsilon = \langle f,p\rangle + \langle g,q\rangle - \varepsilon
  = \mathrm{OT}_\varepsilon - \varepsilon\,(1 + H(p) + H(q))$ with
  $H(p) = -\sum_i p_i\log p_i$.  These terms cancel in eq. 3, so the
  divergence $S_\varepsilon$ is that of Feydy et al.
* `debiased=False` returns $\mathrm{OT}^{\#}_\varepsilon(p,q)$ (times the
  squared duration).  This is neither the Sinkhorn distance
  $\langle P^\lambda, M\rangle$ of Cuturi (2013), eq. 2, nor
  $\mathrm{OT}_\varepsilon$ of Feydy et al. (2019), eq. 1.  The difference
  from the latter depends on the synthetic data, and the value can be
  negative.
* The symmetric terms $\mathrm{OT}(p,p)$ and $\mathrm{OT}(q,q)$ are solved
  with the same alternating loop, not with the symmetric update of Feydy et
  al. (2019), eq. 25.  The fixed point is the same.
* The loop stops when the largest absolute change of a potential over one
  sweep is below `tol` (default `1e-9`), or after `max_iter` sweeps (default
  2000) with a `RuntimeWarning`.  Feydy et al. (2019) monitor the L1 norm of
  the updates; Cuturi (2013), algorithm 1, iterates the scaling vectors
  until they stop changing.  There is no $\varepsilon$-scaling (Schmitzer
  2019, Algorithm 3).  When a distribution has separated events with
  near-zero mass between them (`"square"`, `"abs"`, `"exp"`), the share of
  mass between the events converges slowly: for two Gaussians 0.4 trace
  lengths apart, `epsilon=1e-2` leaves a relative error of $3\times10^{-4}$
  after 2000 sweeps and $1.4\times10^{-5}$ after 20000, with the warning.
* The potentials are computed without a graph and held fixed in the backward
  pass (Feydy et al. 2019, section 3.2), so the gradient with respect to the
  distributions is that of eq. 26 at convergence.  It is then propagated
  through the normalisation and the positive transform by automatic
  differentiation.
* The time axis is normalised to $[0,1]$, so `epsilon` is dimensionless
  (relative to the squared trace duration) and does not depend on `dt` or on
  the trace length.  The result is multiplied by $((n_t-1)\Delta t)^2$ and
  tends to $W_2^2$ for small `epsilon`, without the factor $\tfrac12$ of
  `Wasserstein2Loss`.
* The papers compare probability measures.  Traces are made positive and
  scaled to unit mass as in Yang et al. (2018), eq. 27 (`"linear"`,
  default), or by `"square"`, `"abs"`, `"exp"`.  With `c=None` the constant
  of the linear transform is taken from the data of the call and stays in
  the autograd graph.
* The mask is applied as a mute and fully masked traces are skipped.
  `reduction="mean"` averages over the live traces.

## Parameters

| Parameter | Default | Meaning |
|---|---|---|
| `epsilon` | `1e-2` | Entropic regularisation relative to the squared trace duration (dimensionless).  `sqrt(epsilon)` is the blur, as a fraction of the trace length: differences in the shape of the distributions below it are smoothed out.  With `positive="square"` or `"abs"`, the divergence of a shifted isolated event is the squared shift for any `epsilon`.  With `"linear"` or `"exp"`, whose transformed traces keep a constant background, shifts smaller than the blur give values well below $W_2^2$. |
| `max_iter` | `2000` | Maximum number of Sinkhorn sweeps. |
| `tol` | `1e-9` | Threshold on the change of the potentials per sweep, in units of the normalised cost. |
| `positive` | `"linear"` | Positive transform (`"linear"`, `"square"`, `"abs"`, `"exp"`, `"softplus"`).  `"softplus"` is $\log(1 + e^{\beta d})/\lvert\beta\rvert$ (Qiu 2021, eq. 43), divided by its sum instead of its mean. |
| `beta` | `None` | Parameter $\beta$ of `"softplus"`, in inverse data units; non-zero, `None` means 1.  Only with `positive="softplus"`. |
| `c` | `None` | Constant of the linear transform; `None` takes it from the data. |
| `dt` | `1.0` | Sampling interval, used for the units of the result. |
| `debiased` | `True` | Return $S_\varepsilon$; `False` returns $\mathrm{OT}^{\#}_\varepsilon$. |

The cost per evaluation is $O(N\,n_t^2)$ per sweep for $N$ traces, and the
debiased form solves three problems.  Smaller `epsilon` needs more sweeps.

## Figures of the papers

[Sinkhorn divergence: gap to W2 and entropic bias](../examples/sinkhorn_cuturi2013_feydy2019.ipynb) computes, on 1-D traces, the quantities of Figure 3 of Cuturi (2013) and Figure 1 of Feydy et al. (2019) in place of these figures, whose settings `SinkhornLoss` does not cover. As in the papers, the debiased value approaches $W_2^2$ as $\lambda$ grows and is smallest at the target. The value with `debiased=False` favours a wider distribution, the opposite of $\mathrm{OT}_\varepsilon$ in Feydy et al., because its entropy is taken relative to the counting measure.

![Relative difference of the Sinkhorn values from W2 squared against lambda for three pairs of densities](../examples/figures/sinkhorn_cuturi2013_feydy2019_gap.png)

No figure of Schmitzer (2019) is reproduced: its figures show optimal couplings, which `SinkhornLoss` does not return, run times and 2-D applications.

## API

```python
from sweepx.loss import SinkhornLoss, sinkhorn_loss
SinkhornLoss(epsilon=1e-2, max_iter=2000, tol=1e-9, positive="square",
             dt=dt, debiased=True)(syn, obs)
sinkhorn_loss(syn, obs, epsilon=1e-3, dt=dt)
```

## Tests

`tests/loss/test_sinkhorn.py` checks:

* debiased Sinkhorn → 0 for identical inputs,
* debiased and non-debiased values differ for distinct inputs,
* debiased ≥ 0 for distinct signals,
* growth with shift,
* approach to $W_2^2$ for small $\varepsilon$,
* monotone growth across a range of shifts where L2 is not monotone,
* gradients flow,
* parameter validation.

`tests/loss/test_match_papers.py` checks that the default `epsilon` gives
$W_2^2 = (\Delta t)^2$ for a translated Gaussian at several sampling
intervals, that the gradient matches finite differences, and that a warning
is issued when `max_iter` is reached.

## References

* Cuturi, M. (2013). *Sinkhorn distances: lightspeed computation of
  optimal transport.* **Advances in Neural Information Processing Systems**
  26.  arXiv:[1306.0895](https://arxiv.org/abs/1306.0895)
* Feydy, J., Séjourné, T., Vialard, F.-X., Amari, S., Trouvé, A. &
  Peyré, G. (2019). *Interpolating between optimal transport and MMD
  using Sinkhorn divergences.* **AISTATS**, PMLR 89, 2681-2690.
  arXiv:[1810.08278](https://arxiv.org/abs/1810.08278)
* Qiu, L. (2021). *Analysis of seismic inversion with optimal
  transportation and softplus encoding.* **Inverse Problems** 37 (9),
  095004. doi:[10.1088/1361-6420/ac1511](https://doi.org/10.1088/1361-6420/ac1511)
* Schmitzer, B. (2019). *Stabilized sparse scaling algorithms for entropy
  regularized transport problems.* **SIAM J. Sci. Comput.** 41 (3),
  A1443-A1481.
  doi:[10.1137/16M1106018](https://doi.org/10.1137/16M1106018)
* Yang, Y., Engquist, B., Sun, J. & Hamfeldt, B. F. (2018). *Application
  of optimal transport and the quadratic Wasserstein metric to
  full-waveform inversion.* **Geophysics** 83 (1), R43-R62.
  doi:[10.1190/geo2016-0663.1](https://doi.org/10.1190/geo2016-0663.1)
