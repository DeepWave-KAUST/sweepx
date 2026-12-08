# Huber and pseudo-Huber misfits

## Definition

Let $r = d_{\mathrm{syn}} - d_{\mathrm{obs}}$ and $\delta > 0$.

| Quantity | Formula | Paper |
|---|---|---|
| Huber function | $M_\epsilon(r) = r^2/(2\epsilon)$ for $\lvert r\rvert \le \epsilon$; $\lvert r\rvert - \epsilon/2$ for $\lvert r\rvert > \epsilon$ | Guitton & Symes 2003, eq. 1; Ha et al. 2009, eq. 1; Brossier et al. 2010, eq. 6 |
| Huber function, second form | $H_k(r) = \tfrac{1}{2}r^2$ for $\lvert r\rvert \le k$; $k\lvert r\rvert - \tfrac{1}{2}k^2$ for $\lvert r\rvert > k$ | Aravkin et al. 2011, eq. 4; Aravkin et al. 2013, section 6.2.1 |
| Threshold | $\epsilon = \max\lvert d\rvert / 100$ | Guitton & Symes 2003, eq. A-15 |
| Threshold | $\epsilon = 0.2\,\mathrm{mean}(\lvert d_{\mathrm{obs}}\rvert)$ | Brossier et al. 2010, p. R41 |
| `HuberLoss` | $h_\delta(r) = H_\delta(r) = \delta\,M_\delta(r)$ | eq. 4 of Aravkin et al. 2011; $\delta$ times eq. 1 of Guitton & Symes 2003 |
| Potential function | $\varphi_{HS}(t) = 2\sqrt{1+t^2} - 2$ | Charbonnier et al. 1997, Table I |
| `PseudoHuberLoss` | $\tilde h_\delta(r) = \delta^2\bigl(\sqrt{1 + (r/\delta)^2} - 1\bigr) = \tfrac{1}{2}\delta^2\,\varphi_{HS}(r/\delta)$ | $\delta^2/2$ times Table I |

The gradient of the Huber misfit is
$h_\delta'(r) = \operatorname{clip}(r, -\delta, \delta)$.  The pseudo-Huber
misfit is smooth, with $\tilde h_\delta(r) \approx \tfrac{1}{2} r^2$ for
$|r| \ll \delta$ and $\tilde h_\delta(r) \approx \delta |r| - \delta^2$ for
$|r| \gg \delta$.

## Differences from the paper

`HuberLoss`

* The value is $\delta$ times the Huber function of Guitton & Symes (2003,
  eq. 1), Ha et al. (2009, eq. 1) and Brossier et al. (2010, eq. 6): the
  quadratic part is $r^2/2$ and the linear part has slope $\delta$.  It is
  equal to Aravkin et al. (2011, eq. 4).
* `delta` is a constant given by the user (default 1.0).  The papers set
  the threshold from the data (table above).  When all residuals are smaller
  than `delta` the loss equals the L2 misfit.
* The default `reduction="mean"` divides the sum by the number of samples (by
  the sum of the mask when a mask is given); the papers sum.
* Guitton & Symes (2003) apply the norm to a linear velocity-analysis
  problem.  Ha et al. (2009, eqs. 2–3) and Brossier et al. (2010) define it
  for complex frequency-domain data; here the data are real time samples.
* Not checked against Huber (1964); that paper is not in the reference
  library.

`PseudoHuberLoss`

* The value is $\delta^2/2$ times $\varphi_{HS}(r/\delta)$ of Charbonnier et
  al. (1997, Table I).
* Charbonnier et al. (1997) use $\varphi_{HS}$ as a potential on image
  gradients in a regularisation term; here it is applied to data residuals.
  The name "pseudo-Huber" does not appear in that paper.
* `delta` is a constant (default 1.0) and the default reduction is the
  mean.
* In single precision the value loses digits when $(r/\delta)^2$ is below
  about $10^{-7}$; the gradient is not affected.

Equation numbers of Aravkin et al. (2011) follow the SLIM author version;
those of Aravkin et al. (2013) follow the arXiv version (arXiv:1211.3724).

## When to use

* Field data with a long-tailed noise distribution.
* When you need a smooth gradient (`PseudoHuberLoss`) but still want
  outlier resistance.

`delta` is the residual amplitude at which the misfit changes from quadratic
to linear growth.  It is in data units and has to be set from the amplitude
of the data or of the noise (see the thresholds in the table above).

## Figures of the papers

[Velocity-stack inversion with spikes: least squares and Huber](../examples/huber_guitton2003.ipynb) reproduces Figures 2, 3, 4 and 6 of Guitton & Symes (2003). As in the paper, with `HuberLoss` the hyperbolic Radon inversion of a CMP gather with spikes leaves the spikes in the residual and recovers the five events, where least squares spreads the spikes over the panel. Remnants of the spikes stay in the predicted data, more than in the paper; the result depends on the number of iterations, which the paper does not give.

![Huber inversion of the CMP gather with spikes: velocity panel, predicted data and residual](../examples/figures/huber_guitton2003_inversion.png)

[Penalty and influence functions of robust misfits](../examples/robust_brossier2010_aravkin2011.ipynb) reproduces Figure 1 of Brossier et al. (2010) with `HuberLoss(delta=1)` and draws the Huber function of Guitton & Symes (2003, Figure 1) and Ha et al. (2009, Figure 1). The sketch of Guitton & Symes agrees with their eq. 1; Ha et al. draw the straight branch through the origin, which does not follow their eq. 1, so their figure is probably drawn inaccurately.

No figure of Aravkin, Burke & Friedlander (2013) is reproduced: its figures show value functions, sketches of penalties without scales and sparse-signal recoveries.

## API

```python
from sweepx.loss import HuberLoss, PseudoHuberLoss
huber = HuberLoss(delta=0.5, reduction="mean")(syn, obs)
psh   = PseudoHuberLoss(delta=0.5, reduction="mean")(syn, obs)
```

## Tests

`tests/loss/test_huber.py` checks:

* point-wise formula on hand-picked residuals,
* agreement with `torch.nn.functional.huber_loss`,
* recovery of L2 as $\delta\to\infty$,
* recovery of L1 (up to a constant) as $\delta\to 0$,
* analytic bound `|grad| <= delta` of the Huber norm,
* the leading-order quadratic / linear asymptotics of the pseudo-Huber.

## References

* Huber, P. J. (1964). *Robust estimation of a location parameter.*
  Ann. Math. Stat. 35 (1), 73-101.
  doi:[10.1214/aoms/1177703732](https://doi.org/10.1214/aoms/1177703732)
* Guitton, A. & Symes, W. W. (2003). *Robust inversion of seismic data using
  the Huber norm.* **Geophysics** 68 (4), 1310-1319.
  doi:[10.1190/1.1598124](https://doi.org/10.1190/1.1598124)
* Ha, T., Chung, W. & Shin, C. (2009). *Waveform inversion using a
  back-propagation algorithm and a Huber function norm.*
  **Geophysics** 74 (3), R15-R24.
  doi:[10.1190/1.3112572](https://doi.org/10.1190/1.3112572)
* Brossier, R., Operto, S. & Virieux, J. (2010). *Which data residual norm
  for robust elastic frequency-domain full waveform inversion?*
  **Geophysics** 75 (3), R37-R46.
  doi:[10.1190/1.3379323](https://doi.org/10.1190/1.3379323)
* Aravkin, A., van Leeuwen, T. & Herrmann, F. (2011). *Robust full-waveform
  inversion using the Student's t-distribution.* SEG Technical Program
  Expanded Abstracts, 2669-2673.
  doi:[10.1190/1.3627747](https://doi.org/10.1190/1.3627747)
* Aravkin, A. Y., Burke, J. V. & Friedlander, M. P. (2013). *Variational
  properties of value functions.* **SIAM J. Optim.** 23 (3), 1689-1717.
  doi:[10.1137/120899157](https://doi.org/10.1137/120899157)
* Charbonnier, P., Blanc-Feraud, L., Aubert, G. & Barlaud, M. (1997).
  *Deterministic edge-preserving regularization in computed imaging.*
  **IEEE Trans. Image Process.** 6 (2), 298-311.
  doi:[10.1109/83.551699](https://doi.org/10.1109/83.551699)
