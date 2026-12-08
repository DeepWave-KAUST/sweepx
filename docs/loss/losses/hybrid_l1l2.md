# Hybrid L1/L2 misfit (Bube–Langan)

## Definition

With $r = d_{\mathrm{syn}} - d_{\mathrm{obs}}$ and $\delta > 0$:

| Quantity | Formula | Paper |
|---|---|---|
| Objective | $J_f(x) = \sum_i f(r_i)$ | Bube & Langan 1997, eq. 8 |
| Hybrid function | $f(r) = \sqrt{1 + (r/\sigma)^2} - 1$ | Bube & Langan 1997, eq. 15 |
| Limits | $f(r) \approx \tfrac{1}{2}(r/\sigma)^2$ for small $\lvert r\rvert$; $\lvert r\rvert/\sigma$ for large $\lvert r\rvert$ | Bube & Langan 1997, eq. 16 |
| One $\sigma_i$ per datum | $f_i(r) = \sqrt{1 + (r/\sigma_i)^2} - 1$ | Bube & Langan 1997, eqs. 17–18 |
| Same function, complex data | $c_i = \bigl(1 + \lvert s_{d_i}\Delta d_i\rvert^2/\epsilon^2\bigr)^{1/2} - 1$ | Brossier et al. 2010, eq. 8 |
| Same function | $H_\sigma(r) = \sqrt{1 + (r/\sigma)^2} - 1$ | Aravkin et al. 2011, eq. 3 |
| `HybridL1L2Loss` | $\rho_\delta(r) = \delta^2\bigl(\sqrt{1 + (r/\delta)^2} - 1\bigr) = \delta^2 f(r)$, $\sigma = \delta$ | $\delta^2$ times eq. 15 |

Limits of the implemented function:

* $|r|\ll\delta$: $\rho_\delta(r)\approx \tfrac{1}{2}r^2$ (L2 regime).
* $|r|\gg\delta$: $\rho_\delta(r)\approx \delta|r|-\delta^2$ (L1 regime).

`HybridL1L2Loss` evaluates the same expression as `PseudoHuberLoss`.  It is
kept under the name used in the seismic literature: Bube & Langan (1997)
introduced the function for linear systems in tomography, and Brossier et al.
(2010) compare it with the L2, L1 and Huber criteria in frequency-domain
elastic FWI.

## Differences from the paper

* The value is $\delta^2$ times Bube & Langan (1997, eq. 15), so that the
  small-residual limit is $r^2/2$ for every `delta`.
* `delta` is one constant for all samples (default 1.0).  The paper allows
  one $\sigma_i$ per datum (eqs. 17–18) and relates it to the standard
  deviation of the data errors; Brossier et al. (2010, p. R41) use
  $\epsilon = 0.2\,\mathrm{mean}(\lvert d_{\mathrm{obs}}\rvert)$.  When all
  residuals are much smaller than `delta` the loss equals the L2 misfit.
* The default `reduction="mean"` divides the sum by the number of samples (by
  the sum of the mask when a mask is given); eq. 8 is a sum.
* Bube & Langan (1997) minimise the function with iteratively reweighted
  least squares for linear systems.  Here it is a data misfit differentiated
  by automatic differentiation.
* In single precision the value loses digits when $(r/\delta)^2$ is below
  about $10^{-7}$; the gradient is not affected.

Equation numbers of Aravkin et al. (2011) follow the SLIM author version.

## Figures of the papers

[Penalty and influence functions of robust misfits](../examples/robust_brossier2010_aravkin2011.ipynb) reproduces Figure 1 of Brossier et al. (2010), where `HybridL1L2Loss(delta=1)` gives the hybrid criterion and its residual source term next to the $\ell_2$, $\ell_1$ and Huber criteria, in agreement with the paper. The same page draws $\varphi_{HS}$ of Charbonnier et al. (1997, Table I), which equals twice `PseudoHuberLoss(delta=1)` and `HybridL1L2Loss(delta=1)`.

![L2, L1, Huber and hybrid criteria and their residual source terms](../examples/figures/robust_brossier2010_aravkin2011_criteria.png)

The figures of Bube & Langan (1997) are tomography results; none is reproduced.

## API

```python
from sweepx.loss import HybridL1L2Loss
loss = HybridL1L2Loss(delta=0.5)(syn, obs)
```

## Tests

`tests/loss/test_hybrid_l1l2.py` checks:

* numerical agreement with `PseudoHuberLoss` for several $\delta$,
* L2 limit for $|r|\ll\delta$,
* L1 limit for $|r|\gg\delta$,
* gradient is uniformly bounded by $\delta$,
* `module == functional` alias.

## References

* Bube, K. P. & Langan, R. T. (1997). *Hybrid l1/l2 minimization with
  applications to tomography.* **Geophysics** 62 (4), 1183-1195.
  doi:[10.1190/1.1444219](https://doi.org/10.1190/1.1444219)
* Charbonnier, P., Blanc-Feraud, L., Aubert, G. & Barlaud, M. (1997).
  *Deterministic edge-preserving regularization in computed imaging.*
  **IEEE Trans. Image Process.** 6 (2), 298-311.
  doi:[10.1109/83.551699](https://doi.org/10.1109/83.551699)
* Brossier, R., Operto, S. & Virieux, J. (2010). *Which data residual norm
  for robust elastic frequency-domain full waveform inversion?*
  **Geophysics** 75 (3), R37-R46.
  doi:[10.1190/1.3379323](https://doi.org/10.1190/1.3379323)
* Aravkin, A., van Leeuwen, T. & Herrmann, F. (2011). *Robust full-waveform
  inversion using the Student's t-distribution.* SEG Technical Program
  Expanded Abstracts, 2669-2673.
  doi:[10.1190/1.3627747](https://doi.org/10.1190/1.3627747)
