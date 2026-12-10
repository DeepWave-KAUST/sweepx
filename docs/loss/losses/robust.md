# Cauchy / Tukey / Geman–McClure robust misfits

The influence function (derivative of the sample misfit with respect to the
residual) of all three losses returns to zero for large residuals.  For
Cauchy and Geman–McClure it tends to zero as $|r| \to \infty$; for Tukey it
is exactly zero for $|r| > c$.

## Definitions

Let $r = d_{\mathrm{syn}} - d_{\mathrm{obs}}$ and $c > 0$ the scale.

| Quantity | Formula | Paper |
|---|---|---|
| Cauchy criterion | $W_{\mathrm{Cauchy}} = \tfrac{1}{2}\ln\bigl\{1 + [(d - f(m))/\sigma]^2\bigr\}$, $S = \sum_i W$ | Crase et al. 1990, eqs. 1 and 4 |
| Cauchy weighted residual | $\dfrac{1}{\sigma}\,\dfrac{(d - f)/\sigma}{1 + [(d - f)/\sigma]^2}$ | Crase et al. 1990, eq. 14 |
| `CauchyLoss` | $\rho^{\mathrm{C}}_c(r) = \tfrac{c^2}{2}\log\bigl(1 + (r/c)^2\bigr)$, $\sigma = c$ | $c^2$ times eq. 4 |
| `TukeyLoss` | $\rho^{\mathrm{T}}_c(r) = \tfrac{c^2}{6}\bigl(1-[1-(r/c)^2]^3\bigr)$ for $\lvert r\rvert \le c$; $\tfrac{c^2}{6}$ for $\lvert r\rvert > c$ | derivative $c\,\psi(r/c)$, $\psi(u) = u\,w(u)$, $w(u) = (1-u^2)^2$ for $\lvert u\rvert \le 1$: Beaton & Tukey 1974, p. 151 |
| Geman–McClure potential | $\Phi(\xi) = -1/\bigl(1+(\xi/\delta)^2\bigr)$ | Geman & McClure 1985, eq. 4.3 |
| Geman–McClure potential, quoted | $\varphi_{GM}(t) = t^2/(1+t^2)$ | Charbonnier et al. 1997, Table I |
| `GemanMcClureLoss` | $\rho^{\mathrm{GM}}_c(r) = c^2\,\dfrac{(r/c)^2}{1+(r/c)^2} = c^2\,\varphi_{GM}(r/c) = c^2(\Phi+1)$, $\delta = c$ | eq. 4.3 up to a constant and $c^2$ |

Derivatives with respect to the residual:
$r/(1 + (r/c)^2)$ (Cauchy), $r\,(1-(r/c)^2)^2\,\mathbf 1_{|r|\le c}$ (Tukey)
and $2r/(1 + (r/c)^2)^2$ (Geman–McClure).

For $|r|\ll c$ the Cauchy and Tukey losses tend to $\tfrac{1}{2}r^2$ and the
Geman–McClure loss tends to $r^2$.

## Differences from the paper

`CauchyLoss`

* The value is $c^2$ times Crase et al. (1990, eq. 4), so that the
  small-residual limit is $r^2/2$ for every `c`.
* `c` is one constant for all data (default 1.0).  Crase et al. (1990,
  p. 529) set $\sigma$ for each shot record to the rms or to the average
  absolute value of its samples.  When all residuals are much smaller than
  `c` the loss equals the L2 misfit.
* The default `reduction="mean"` divides the sum by the number of samples (by
  the sum of the mask when a mask is given); Crase et al. (1990, eq. 1) sum.
* Not checked against Black & Anandan (1996); that paper is not in the
  reference library.

`TukeyLoss`

* Beaton & Tukey (1974) define the weight $w$ and $\psi$, not the value; the
  value is the integral of $c\,\psi(r/c)$.
* The paper scales the residuals by $cS$, with $c = 2$ and $S$ the H-spread
  (interquartile range) of the residuals of the previous fit, and solves by
  iteratively reweighted least squares.  Here `c` is a fixed constant in data
  units.
* `c` is a constant (default 1.0).  Samples with $|r| > c$ have zero
  gradient, so `c` has to be larger than the residuals that should drive the
  update.
* The default reduction is the mean.
* In single precision the value loses digits when $(r/c)^2$ is below about
  $10^{-7}$; the gradient is not affected.

`GemanMcClureLoss`

* The value is $c^2(\Phi + 1)$ with $\Phi$ of Geman & McClure (1985, eq. 4.3)
  and $\delta = c$, i.e. $c^2\varphi_{GM}(r/c)$ as quoted by Charbonnier et
  al. (1997, Table I).
* Geman & McClure (1985) use $\Phi$ in a prior on the differences between
  neighbouring pixels, and Charbonnier et al. (1997) as a potential on image
  gradients; here it is applied to data residuals.
* `c` is a constant (default 1.0) and the default reduction is the mean.

## When to use

* Strong, isolated outliers (bad picks, mistraced gathers).
* Tukey removes samples with $|r| > c$ from the gradient; it needs an
  estimate of the noise scale to set `c`.

## Figures of the paper

[Penalty and influence functions of robust misfits](../examples/robust_brossier2010_aravkin2011.ipynb) draws the potential and weighting functions of Table I of Charbonnier et al. (1997); $\varphi_{GM}$ is `GemanMcClureLoss(c=1)` and $\varphi_{HL}$ is twice `CauchyLoss(c=1)`, and both agree with the table. Crase et al. (1990) do not plot the Cauchy criterion against the residual, and no paper figure is reproduced for `TukeyLoss`.

## API

```python
from sweepx.loss import CauchyLoss, TukeyLoss, GemanMcClureLoss
CauchyLoss(c=0.5)(syn, obs)
TukeyLoss(c=0.5)(syn, obs)
GemanMcClureLoss(c=0.5)(syn, obs)
```

## Tests

`tests/loss/test_robust.py` checks:

* point-wise formulas on hand-picked residuals,
* Cauchy log-growth for $|r|\gg c$,
* Tukey clamps to $c^2/6$ for $|r|>c$ and has zero gradient there,
* Geman–McClure stays below $c^2$ everywhere and is quadratic near zero,
* leading-order agreement with a quadratic in the small-residual regime.

## References

* Beaton, A. E. & Tukey, J. W. (1974). *The fitting of power series, meaning
  polynomials, illustrated on band-spectroscopic data.* **Technometrics** 16,
  147-185.
  doi:[10.1080/00401706.1974.10489171](https://doi.org/10.1080/00401706.1974.10489171)
* Black, M. J. & Anandan, P. (1996). *The robust estimation of multiple
  motions: parametric and piecewise-smooth flow fields.*  CVIU 63 (1),
  75-104.  doi:[10.1006/cviu.1996.0006](https://doi.org/10.1006/cviu.1996.0006)
* Charbonnier, P., Blanc-Feraud, L., Aubert, G. & Barlaud, M. (1997).
  *Deterministic edge-preserving regularization in computed imaging.*
  **IEEE Trans. Image Process.** 6 (2), 298-311.
  doi:[10.1109/83.551699](https://doi.org/10.1109/83.551699)
* Crase, E., Pica, A., Noble, M., McDonald, J. & Tarantola, A. (1990).
  *Robust elastic nonlinear waveform inversion: application to real data.*
  **Geophysics** 55 (5), 527-538.
  doi:[10.1190/1.1442864](https://doi.org/10.1190/1.1442864)
* Geman, S. & McClure, D. E. (1985). *Bayesian image analysis: an application
  to single photon emission tomography.*  Proc. Stat. Comp. Sect., ASA, 12-18.
  *(no DOI; see [permanent record](https://www.dam.brown.edu/people/geman/Homepage/Society%20publications/85GemanMcClure.pdf))*
