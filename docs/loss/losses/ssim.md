# Multiscale SSIM

`MultiscaleSSIMLoss` compares each shot gather with the observed one as a
2-D image over (time, receiver), using the structural similarity index in
Gaussian windows of several sizes (He, Song & Liu 2026).

## Definition

| Quantity | Formula | Paper |
|---|---|---|
| Objective | $J = -\sum_s\sum_r\int MS(d_\mathrm{pre}, d_\mathrm{obs})\,dt$ | eq. 7 |
| Multiscale SSIM | $MS = \sum_i L_i\,C_i\,S_i$ | eq. 8 |
| Local mean amplitude | $L_i = \dfrac{2\mu_p\mu_o + C_1}{\mu_p^2+\mu_o^2+C_1}$ | eq. 9 |
| Local energy | $C_i = \dfrac{2\sigma_p\sigma_o + C_2}{\sigma_p^2+\sigma_o^2+C_2}$ | eq. 10 |
| Local waveform | $S_i = \dfrac{\sigma_{po} + C_3}{\sigma_p\sigma_o + C_3}$ | eq. 11 |

with $\mu_p = G_{\sigma_i} * p$, $\sigma_p^2 = G_{\sigma_i} * p^2 - \mu_p^2$,
$\sigma_{po} = G_{\sigma_i} * (p\,o) - \mu_p\mu_o$, $C_1 = 10^{-4}$,
$C_2 = 9\times10^{-4}$, $C_3 = C_2/2$ and window widths
$\sigma_i = 0.5, 1, 2$ samples.

## Differences from the paper

* The loss is $\sum_i (1 - L_iC_iS_i)$ per sample: eq. 7 plus a constant, so
  that identical data give zero.  The gradient is unchanged.
* $C_iS_i$ is evaluated as $(2\sigma_{po}+C_2)/(\sigma_p^2+\sigma_o^2+C_2)$,
  which is identical for $C_3=C_2/2$ and has no square root.
* `normalize="shot"` (default) divides the predicted and the observed gather
  each by its own peak absolute value, as the authors' code does; the paper
  does not state the scaling.  Use `normalize=None` to compare the data as
  given; $C_1$ and $C_2$ then have to match the amplitude of the data.
* The window is truncated at `truncate * max(sigmas)` samples and gathers are
  zero-padded at their edges, as in the authors' code; the paper specifies
  neither.

## Figures of the paper

[Multiscale SSIM: shift test and local statistics](../examples/ssim_he2026.ipynb) reproduces Figures 1, 4 and 5 of He et al. (2026). As in the paper, the multiscale SSIM misfit grows with the shift and levels off without the side minima of $l_2$, the local means and standard deviations of a shot gather are smooth versions of the data, and the peak of the spectrum of the local mean moves to lower frequencies as the window grows. The SSIM curve lies above the paper's, for a reason not known. The text gives a 30 m grid, used here, whereas the axes of the figures correspond to 25 m; one of the two is probably wrong, and the conclusions do not depend on it.

![Normalised misfit against a time shift for l2, envelope, W1 and multiscale SSIM](../examples/figures/ssim_he2026_shift.png)

Wang et al. (2004) is not in the reference library, so none of its figures is reproduced.

## API

```python
from sweepx.loss import MultiscaleSSIMLoss
MultiscaleSSIMLoss()(syn, obs)                       # sigmas = (0.5, 1, 2)
MultiscaleSSIMLoss(sigmas=(2, 4, 8))(syn, obs)       # wider windows
```

The anisotropic $\ell_p$ total-variation term of the same paper (eq. 12) is a
model regulariser and is not part of this loss.

## Tests

`tests/loss/test_match_papers.py` evaluates eqs. 7–11 by hand with the three
factors written out and compares with the loss, with and without the
per-gather normalisation.

## References

* He, L., Song, C. & Liu, C. (2026). *SSIM-FWI: Full-waveform inversion based
  on multiscale structural similarity index measure.* **Geophysics** 91 (5),
  R225-R243. doi:[10.1190/GEO-2025-0477](https://doi.org/10.1190/GEO-2025-0477)
* Wang, Z., Bovik, A. C., Sheikh, H. R. & Simoncelli, E. P. (2004). *Image
  quality assessment: from error visibility to structural similarity.*
  **IEEE Trans. Image Process.** 13 (4), 600-612.
  doi:[10.1109/TIP.2003.819861](https://doi.org/10.1109/TIP.2003.819861)
