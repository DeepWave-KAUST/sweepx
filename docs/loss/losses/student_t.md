# Student-t negative-log-likelihood misfit

## Definition

With $r = d_{\mathrm{syn}} - d_{\mathrm{obs}}$, degrees of freedom $\nu$ and
scale $\sigma$:

| Quantity | Formula | Paper |
|---|---|---|
| Objective | $\phi_T(m) = \dfrac{s+l}{2}\sum_i \log\bigl(s + r_i^2\bigr)$, $l = 1$ | Aravkin et al. 2011, eq. 7 |
| Penalty, second form | $\rho_s(x) = \log(1 + x^2/\nu)$ | Aravkin et al. 2013, eq. 7.1 |
| `StudentTLoss` | $\rho^{\nu,\sigma}(r) = \dfrac{\nu+1}{2}\log\Bigl(1 + \tfrac{1}{\nu}(r/\sigma)^2\Bigr)$ | eq. 7 minus $\tfrac{\nu+1}{2}\log\nu$ per sample, for $\sigma = 1$, $\nu = s$ |

The influence function

$$
\rho'(r) = \frac{(\nu+1)\,r}{\nu\sigma^2 + r^2}
$$

tends to zero as $|r|\to\infty$, so large residuals contribute little to the
gradient.

## Limits

* $\nu = 1$: $\rho = \log(1 + (r/\sigma)^2)$, equal to `CauchyLoss(c=sigma)`
  times $2/\sigma^2$.
* $\nu \to \infty$: $\rho \to r^2/(2\sigma^2)$, equal to
  `L2Loss(half=True)` divided by $\sigma^2$.
* `full_nll=True` adds the normalisation constant of the Student's t
  log-density, $\log\Gamma(\nu/2) - \log\Gamma((\nu+1)/2) +
  \tfrac{1}{2}\log(\nu\pi) + \log\sigma$, to every sample.  The loss is then
  the full negative log-likelihood and can be compared between runs with
  different $(\nu,\sigma)$.

## Differences from the paper

* The value differs from Aravkin et al. (2011, eq. 7) by the constant
  $\tfrac{\nu+1}{2}\log\nu$ per sample ($\sigma = 1$).  The gradient is that
  of eq. 7.
* The scale `sigma` is not part of eq. 7, which has unit scale; `sigma = 1`
  gives eq. 7.  `sigma` is a constant and is not estimated from the data.
  When all residuals are much smaller than $\sqrt{\nu}\,\sigma$ the loss is
  $(\nu+1)/(2\nu\sigma^2)\,r^2$, a scaled L2 misfit.
* The default is `nu = 1`.  Aravkin et al. (2011, p. 2) take the degrees of
  freedom small, "for example 2 or 3".
* The gradient printed as eq. 9 of Aravkin et al. (2011) has the factor
  $(s+l)/2$.  The derivative of eq. 7, which automatic differentiation
  returns, has the factor $s+l$.
* The default `reduction="mean"` divides the sum by the number of samples (by
  the sum of the mask when a mask is given); eq. 7 is a sum.
* The constant added by `full_nll=True` is not in eq. 7.

Equation numbers of Aravkin et al. (2011) follow the SLIM author version;
those of Aravkin et al. (2013) follow the arXiv version (arXiv:1211.3724).

## When to use

Field data with heavy-tailed noise and an unknown number of bad traces.
Smaller $\nu$ down-weights large residuals more strongly; large $\nu$
approaches L2.  `sigma` has to be set from the amplitude of the noise.

## Figures of the paper

[Penalty and influence functions of robust misfits](../examples/robust_brossier2010_aravkin2011.ipynb) reproduces Figure 1 of Aravkin et al. (2011): the Student's t density with $\nu = 1$, its negative log-likelihood (`StudentTLoss(nu=1, sigma=1)`) and its influence function, next to the Gaussian and Laplace cases, in agreement with the paper. The influence function of the figure is the derivative of eq. 7; the coefficient $(s+l)/2$ of eq. 9 is probably a typo for $s + l$.

No figure of Aravkin, Burke & Friedlander (2013) is reproduced: its figures show value functions, sketches of penalties without scales and sparse-signal recoveries.

## API

```python
from sweepx.loss import StudentTLoss, student_t_loss
StudentTLoss(nu=4.0, sigma=0.5)(syn, obs)
student_t_loss(syn, obs, nu=4.0, sigma=0.5, full_nll=False)
```

## Tests

`tests/loss/test_student_t.py` checks:

* point-wise formula on hand-picked residuals,
* zero at zero,
* the $\nu=1$ ↔ Cauchy correspondence,
* the $\nu\to\infty$ ↔ L2 correspondence (float64),
* `full_nll=True` adds exactly the analytic constant,
* gradient decays at large $|r|$,
* invalid parameters raise.

## References

* Aravkin, A., van Leeuwen, T. & Herrmann, F. (2011). *Robust full-waveform
  inversion using the Student's t-distribution.* SEG Technical Program
  Expanded Abstracts, 2669-2673.
  doi:[10.1190/1.3627747](https://doi.org/10.1190/1.3627747)
* Aravkin, A. Y., Burke, J. V. & Friedlander, M. P. (2013). *Variational
  properties of value functions.* **SIAM J. Optim.** 23 (3), 1689-1717.
  doi:[10.1137/120899157](https://doi.org/10.1137/120899157)
