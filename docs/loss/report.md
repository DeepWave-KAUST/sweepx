# `sweepx.loss` — formula report & bibliography

This document gathers, in one place, the **mathematical definition and
DOI-linked source paper** of every misfit (loss) implemented in the
`sweepx.loss` package.  It is also the canonical landing page for the
mkdocs site (`docs/loss/report.md`).

Tensor layout throughout:

$$
d_{\mathrm s}, d_{\mathrm o} \in \mathbb R^{n_s\times n_t\times n_r\times n_c}
\quad(\text{shots} \times \text{time} \times \text{receivers} \times \text{channels})
$$

with residual $r = d_{\mathrm s} - d_{\mathrm o}$.

| Family | Misfits implemented |
|--------|--------------------|
| **A.** Data-domain Lp / robust M-estimators | L2, L1, Huber, pseudo-Huber, hybrid L1/L2, Cauchy, Tukey, Geman-McClure, Student-t |
| **B.** Correlation / amplitude-normalised   | trace-normalised L2, global correlation (NCC), source-independent L2 (Choi-Alkhalifah) and correlation (Song) of convolved wavefields |
| **C.** Travel-time / picking                | cross-correlation travel-time, weighted norm of the correlation (van Leeuwen-Mulder) |
| **D.** Envelope & phase                     | envelope (p=1,2 / log / squared), instantaneous-phase, **exponentiated phase**, envelope+phase combined, **time-frequency phase/envelope**, max-pooling envelope with shot patching (Mu) |
| **E.** Frequency / Laplace domain           | freq-L2 (Pratt; frequency-weighted ω-FWI), phase-only, amplitude-only, Shin-Min log, Laplace L2, phase derivative of damped data (Choi-Alkhalifah) |
| **F.** Convolution / matching filter        | Adaptive Waveform Inversion (Warner-Guasch; MSWI of Symes), Luo-Sava deconvolution, deconvolution of damped data (Choi-Alkhalifah), **OT of Matching Filter (OTMF)**, stereo OTMF, adaptive matching filter (Zhu-Fomel) |
| **G.** Density-domain divergences           | NIM (Liu / Donno), **Jensen-Shannon divergence (Yan 2024)** |
| **H.** Optimal transport                    | W1 (Métivier; signed form of Engquist-Yang), W2 via CDF (Engquist-Froese / Yang; separate parts, softplus encoding of Qiu), Sinkhorn divergence, unbalanced OT and mixed L1/W2 (Li), Wasserstein-Fisher-Rao (Zhou), GSOT (graph-space), bounded KR norm on gathers (Métivier), HV metric in time and frequency (Han-Slepčev-Yang; Neumann-Yang; Zeng et al.), sliced Wasserstein of linear Radon transforms (Chen-Peter) |
| **I.** Dynamic warping                      | Soft-DTW (with the penalty of Chen et al. 2022; sharp soft-DTW and sharp divergence of Blondel et al. 2021), DTW (Sakoe-Chiba), dynamic-warping traveltime (Ma-Hale) |
| **J.** Local attribute                      | local normalised cross-correlation; local similarity (Fomel, shaping regularisation) |

A total of **53 PyTorch loss classes** implementing **≈ 64 named misfits**
across families A-J (the variants of `EnvelopeLoss`, `FrequencyXxxLoss`,
`SinkhornLoss(debiased=...)`, `OTMFLoss(order=1|2)` count as separate
misfits in the literature).

> All references below carry a DOI link. Sections D-H reference the same
> "anti-cycle-skipping property" — these are misfits that remain monotone
> with respect to a time shift on a Ricker, well past the half-wavelength
> shift where the plain L2 misfit oscillates.  This is exercised in the
> corresponding test files (`test_<family>.py`).

---

## A. Data-domain Lp norms and robust M-estimators

### A.1 L2 / least-squares — `L2Loss`

$$
\mathcal J_{L_2} = \tfrac12 \sum r^2.
$$

* Lailly, P. (1983). *The seismic inverse problem as a sequence of
  before-stack migrations.* In: *Conference on Inverse Scattering*,
  SIAM, 206-220.  *(no DOI)*
* Tarantola, A. (1984). *Inversion of seismic reflection data in the
  acoustic approximation.* **Geophysics** 49 (8), 1259-1266.
  doi:[10.1190/1.1441754](https://doi.org/10.1190/1.1441754)
* Virieux, J. & Operto, S. (2009). *An overview of full-waveform
  inversion in exploration geophysics.* **Geophysics** 74 (6), WCC1-
  WCC26.
  doi:[10.1190/1.3238367](https://doi.org/10.1190/1.3238367)

### A.2 L1 — `L1Loss`

$$
\mathcal J_{L_1} = \sum |r|.
$$

* Crase, E., Pica, A., Noble, M., McDonald, J. & Tarantola, A. (1990).
  *Robust elastic nonlinear waveform inversion: application to real
  data.* **Geophysics** 55 (5), 527-538.
  doi:[10.1190/1.1442864](https://doi.org/10.1190/1.1442864)
* Brossier, R., Operto, S. & Virieux, J. (2010). *Which data residual
  norm for robust elastic frequency-domain full waveform inversion?*
  **Geophysics** 75 (3), R37-R46.
  doi:[10.1190/1.3379323](https://doi.org/10.1190/1.3379323)

### A.3 Huber — `HuberLoss`

$$
h_\delta(r) = \begin{cases}\tfrac12 r^2 & |r|\le\delta\\ \delta(|r|-\tfrac12\delta) & |r|>\delta\end{cases}.
$$

* Huber, P. J. (1964). *Robust estimation of a location parameter.*
  Ann. Math. Stat. 35 (1), 73-101.
  doi:[10.1214/aoms/1177703732](https://doi.org/10.1214/aoms/1177703732)
* Guitton, A. & Symes, W. W. (2003). *Robust inversion of seismic data
  using the Huber norm.* **Geophysics** 68 (4), 1310-1319.
  doi:[10.1190/1.1598124](https://doi.org/10.1190/1.1598124)

### A.4 Pseudo-Huber / Hybrid L1/L2 — `PseudoHuberLoss`, `HybridL1L2Loss`

$$
\tilde h_\delta(r) = \delta^2\bigl(\sqrt{1+(r/\delta)^2}-1\bigr).
$$

* Bube, K. P. & Langan, R. T. (1997). *Hybrid l1/l2 minimization with
  applications to tomography.* **Geophysics** 62 (4), 1183-1195.
  doi:[10.1190/1.1444219](https://doi.org/10.1190/1.1444219)
* Ha, T., Chung, W. & Shin, C. (2009). *Waveform inversion using a
  back-propagation algorithm and a Huber function norm.* **Geophysics**
  74 (3), R15-R24.
  doi:[10.1190/1.3112572](https://doi.org/10.1190/1.3112572)
* Charbonnier, P., Blanc-Feraud, L., Aubert, G. & Barlaud, M. (1997).
  *Deterministic edge-preserving regularization in computed imaging.*
  IEEE Trans. Image Process. 6 (2), 298-311.
  doi:[10.1109/83.551699](https://doi.org/10.1109/83.551699)

### A.5 Cauchy / Lorentzian — `CauchyLoss`

$$
\rho^{\mathrm C}_c(r) = \tfrac{c^2}{2}\log(1+(r/c)^2).
$$

* Black, M. J. & Anandan, P. (1996). *The robust estimation of multiple
  motions: parametric and piecewise-smooth flow fields.*  CVIU 63 (1),
  75-104.
  doi:[10.1006/cviu.1996.0006](https://doi.org/10.1006/cviu.1996.0006)
* Crase, E., Pica, A., Noble, M., McDonald, J. & Tarantola, A. (1990).
  *Robust elastic nonlinear waveform inversion: application to real
  data.* **Geophysics** 55 (5), 527-538.
  doi:[10.1190/1.1442864](https://doi.org/10.1190/1.1442864)

### A.6 Tukey biweight — `TukeyLoss`

$$
\rho^{\mathrm T}_c(r) = \begin{cases}\tfrac{c^2}{6}\bigl(1-(1-(r/c)^2)^3\bigr) & |r|\le c\\ c^2/6 & |r|>c\end{cases}.
$$

* Beaton, A. E. & Tukey, J. W. (1974). *The fitting of power series,
  meaning polynomials, illustrated on band-spectroscopic data.*
  Technometrics 16, 147-185.
  doi:[10.1080/00401706.1974.10489171](https://doi.org/10.1080/00401706.1974.10489171)
* Bube, K. P. & Nemeth, T. (2007). *Fast line searches for the robust
  solution of linear systems in the hybrid l1/l2 and Huber norms.*
  **Geophysics** 72 (2), A13-A17.
  doi:[10.1190/1.2431639](https://doi.org/10.1190/1.2431639)

### A.7 Geman-McClure — `GemanMcClureLoss`

$$
\rho^{\mathrm{GM}}_c(r) = c^2 \frac{(r/c)^2}{1+(r/c)^2}.
$$

* Geman, S. & McClure, D. E. (1985). *Bayesian image analysis: an
  application to single photon emission tomography.*  Proc. Stat. Comp.
  Sect., ASA, 12-18.  *(no DOI; see
  [permanent record](https://www.dam.brown.edu/people/geman/Homepage/Society%20publications/85GemanMcClure.pdf))*

### A.8 Student-t negative log-likelihood — `StudentTLoss`

$$
\rho^{\nu,\sigma}(r) = \tfrac{\nu+1}{2}\log\bigl(1+\tfrac{1}{\nu}(r/\sigma)^2\bigr).
$$

Limits: $\nu = 1$ is Cauchy; $\nu\to\infty$ is Gaussian / L2.

* Aravkin, A. Y., van Leeuwen, T. & Herrmann, F. J. (2011). *Robust
  full-waveform inversion using the Student's t-distribution.* SEG Tech.
  Progr. Expanded Abstracts, pp. 2669-2673.
  doi:[10.1190/1.3627747](https://doi.org/10.1190/1.3627747)
* Aravkin, A., Burke, J. V. & Friedlander, M. P. (2013). *Variational
  properties of value functions.* SIAM J. Optim. 23 (3), 1689-1717.
  doi:[10.1137/120899157](https://doi.org/10.1137/120899157)

---

## B. Correlation / amplitude-normalised

### B.1 Global correlation (NCC) — `GlobalCorrelationLoss`

Per trace with unit-norm $\hat d = d/\|d\|_2$:

$$
\mathcal J_{\mathrm{NCC}} = \sum_{\mathrm{trace}}(1-\langle\hat d_{\mathrm s},\hat d_{\mathrm o}\rangle).
$$

* Choi, Y. & Alkhalifah, T. (2012). *Application of multi-source
  waveform inversion to marine streamer data using the global
  correlation norm.* **Geophysical Prospecting** 60 (4), 748-758.
  doi:[10.1111/j.1365-2478.2012.01079.x](https://doi.org/10.1111/j.1365-2478.2012.01079.x)
* Routh, P., Krebs, J., Lazaratos, S., et al. (2011). SEG Tech. Progr.
  Expanded Abstracts, 2433-2438.
  doi:[10.1190/1.3627697](https://doi.org/10.1190/1.3627697)

### B.2 Trace-normalised L2 — `TraceNormalizedL2Loss`

$$
\mathcal J_{\mathrm{nL2}} = \tfrac12\sum_{\mathrm{trace}}\sum_t (\hat d_{\mathrm s}-\hat d_{\mathrm o})^2 = \mathcal J_{\mathrm{NCC}}.
$$

*Same DOIs as B.1.*

### B.3 Source-independent correlation — `SourceIndependentCorrelationLoss`

Each predicted trace is convolved with a reference trace $d(x_k)$ of the
observed gather and each observed trace with $u(x_k)$, so that both
contain the two wavelets once:

$$
\mathcal J = -\sum_{s,r}\Bigl\langle
\frac{u(x_r) * d(x_k)}{\|u(x_r) * d(x_k)\|},\
\frac{d(x_r) * u(x_k)}{\|d(x_r) * u(x_k)\|}\Bigr\rangle .
$$

The products and their norms are taken at the lags $0, \dots, n_t - 1$ of
the record, where the products of two cut records are equal at the true
model for any wavelet.

* Song, C., Alkhalifah, T., Waheed, U. B., Wang, S. & Liu, C. (2025). *A
  new practical and effective source-independent full-waveform inversion
  with a velocity-distribution supported deep image prior: Applications
  to two real datasets.* arXiv:[2503.00658](https://arxiv.org/abs/2503.00658)

### B.4 Source-independent L2 — `SourceIndependentL2Loss`

The same convolved traces compared by the least-squares norm of their
difference; the reference is one trace or the average of the traces of the
gather:

$$
E = \sum_{i,j}\tfrac12\bigl\|u_{i,j} * d_{i,k} - d_{i,j} * u_{i,k}\bigr\|^2 .
$$

The norm runs over the lags $0, \dots, n_t - 1$ of the record, as in B.3.
Its gradient with respect to $u_{i,j}$ is the first correlated residual
$d_{i,k}\otimes(u_{i,j} * d_{i,k} - d_{i,j} * u_{i,k})$, plus the sum of the
second correlated residuals at the reference receiver.

* Choi, Y. & Alkhalifah, T. (2011). *Source-independent time-domain
  waveform inversion using convolved wavefields: Application to the
  encoded multisource waveform inversion.* **Geophysics** 76 (5),
  R125-R134.  doi:[10.1190/geo2010-0210.1](https://doi.org/10.1190/geo2010-0210.1)

---

## C. Travel-time / picking

### C.1 Cross-correlation travel-time — `CrossCorrelationTraveltimeLoss`

Per trace, with $\tau^\star = \arg\max_\tau \int d_{\mathrm s}(t) d_{\mathrm o}(t+\tau)\,dt$:

$$
\mathcal J_{\mathrm{CCT}} = \tfrac12 \sum_{\text{trace}} (\tau^\star)^2.
$$

`pick="peak"` (default) is this $\arg\max$ (Luo & Schuster 1991, eq. 2;
van Leeuwen & Mulder 2010, eq. 8), located on the sample grid and refined
by a three-point parabola.  `pick="soft"` replaces it with the centroid of
the lags weighted by the positive part of the correlation to the power
`power` (default 2) and, optionally, by a Gaussian gate around zero lag
(`sigma`).  This centroid is in neither Luo & Schuster (1991) nor van
Leeuwen & Mulder (2010).  The weighted norm of the correlation that van
Leeuwen & Mulder (2010) propose is `WeightedCorrelationLoss` (C.2).

* Luo, Y. & Schuster, G. T. (1991). *Wave-equation traveltime
  inversion.* **Geophysics** 56 (5), 645-653.
  doi:[10.1190/1.1443081](https://doi.org/10.1190/1.1443081)
* van Leeuwen, T. & Mulder, W. A. (2010). *A correlation-based misfit
  criterion for wave-equation traveltime tomography.* **Geophys. J.
  Int.** 182 (3), 1383-1394.
  doi:[10.1111/j.1365-246X.2010.04681.x](https://doi.org/10.1111/j.1365-246X.2010.04681.x)
* Marquering, H., Dahlen, F. A. & Nolet, G. (1999). *Three-dimensional
  sensitivity kernels for finite-frequency traveltimes: the banana-doughnut
  paradox.* **Geophys. J. Int.** 137 (3), 805-815.
  doi:[10.1046/j.1365-246x.1999.00837.x](https://doi.org/10.1046/j.1365-246x.1999.00837.x)
* Wang, S., Song, P., Tan, J., Xia, D., Zhao, B. & Mao, S. (2024). *Differentiable Traveltime Misfit for Wave-Equation
  Tomography.* 85th EAGE Annual Conference & Exhibition, Oslo, Norway,
  Expanded Abstracts. doi:[10.3997/2214-4609.202410170](https://doi.org/10.3997/2214-4609.202410170). Related work,
  not checked against the paper and not implemented: a softmax of the
  cross-correlation is used as weights of a centroid, similar to
  `pick="soft"`.

### C.2 Weighted norm of the correlation — `WeightedCorrelationLoss`

Per trace, with the correlation $C(\tau) = \int d_{\mathrm o}(t+\tau)\,d_{\mathrm s}(t)\,dt$:

$$
\phi_W = \lVert W\cdot C\rVert_2^2,\qquad
W^{(1)}_{t_0}(\tau) = \Pi_{t_0}(\tau)\,\tau,\qquad
W^{(2)}_{t_0}(\tau) = e^{-(\tau/t_0)^2}.
$$

The linear weight (`weight="linear"`) penalises correlation away from zero
lag and $\phi_W$ is minimised; the Gaussian weight (`weight="gaussian"`) is
maximised in the paper, and the loss returns $-\phi_W$.  For one event and
an even correlation of the source signatures $F$, the linear-weight misfit is
$\Delta T^2\lVert F\rVert^2 + \lVert W F\rVert^2$ (eq. 16), a parabola in the
shift whose minimum stays at zero shift when the spectra differ by a phase
rotation of $\pi/2$, unlike the picked shift of C.1.  Nothing is normalised,
so $\phi_W$ grows with the amplitudes.

* van Leeuwen, T. & Mulder, W. A. (2010). *A correlation-based misfit
  criterion for wave-equation traveltime tomography.* **Geophys. J.
  Int.** 182 (3), 1383-1394.
  doi:[10.1111/j.1365-246X.2010.04681.x](https://doi.org/10.1111/j.1365-246X.2010.04681.x)

---

## D. Envelope and instantaneous-phase misfits

Let $a(t)=d(t)+i\mathcal H[d](t) = E(t) e^{i\phi(t)}$ be the analytic
signal.

### D.1 Envelope misfits — `EnvelopeLoss`

* $\mathcal J_E^{(p)} = \tfrac{1}{p}\sum |E_{\mathrm s}-E_{\mathrm o}|^p$ for $p\in\{1,2\}$  (Wu 2014)
* $\mathcal J_E^{\log} = \tfrac12\sum(\log E_{\mathrm s}-\log E_{\mathrm o})^2$  (Bozdağ 2011)
* $\mathcal J_{E^2} = \tfrac12\sum(E_{\mathrm s}^2-E_{\mathrm o}^2)^2$  (Chi 2014)

* Bozdağ, E., Trampert, J. & Tromp, J. (2011). *Misfit functions for
  full waveform inversion based on instantaneous phase and envelope
  measurements.* **Geophys. J. Int.** 185 (2), 845-870.
  doi:[10.1111/j.1365-246X.2011.04970.x](https://doi.org/10.1111/j.1365-246X.2011.04970.x)
* Wu, R.-S., Luo, J. & Wu, B. (2014). *Seismic envelope inversion and
  modulation signal model.* **Geophysics** 79 (3), WA13-WA24.
  doi:[10.1190/geo2013-0294.1](https://doi.org/10.1190/geo2013-0294.1)
* Chi, B., Dong, L. & Liu, Y. (2014). *Full waveform inversion method using
  envelope objective function without low frequency data.*  **J. Appl. Geophys.** 109, 36-46.
  doi:[10.1016/j.jappgeo.2014.07.010](https://doi.org/10.1016/j.jappgeo.2014.07.010)

### D.2 Instantaneous-phase misfit — `InstantaneousPhaseLoss`

$$
\mathcal J_\phi = \tfrac12 \sum [w_\phi(t)\Delta\phi(t)]^2,
\qquad \Delta\phi = \arctan2(\sin(\phi_{\mathrm s}-\phi_{\mathrm o}),\cos(\phi_{\mathrm s}-\phi_{\mathrm o})).
$$

* Bozdağ et al. (2011) — same DOI as D.1.
* Fichtner, A., Kennett, B. L. N., Igel, H. & Bunge, H.-P. (2008).
  *Theoretical background for continental- and global-scale full-waveform
  inversion in the time-frequency domain.* **Geophys. J. Int.** 175 (2),
  665-685.
  doi:[10.1111/j.1365-246X.2008.03923.x](https://doi.org/10.1111/j.1365-246X.2008.03923.x)

### D.3 Exponentiated phase — `ExponentiatedPhaseLoss`

Normalised analytic signal $\tilde s(t) = a(t)/E_s(t) = e^{i\phi_s(t)}$:

$$
\chi_{\mathrm{EP}} = \tfrac{1}{2}\sum\int_0^T |\Re\tilde s-\Re\tilde d|^2 + |\Im\tilde s-\Im\tilde d|^2 \,dt.
$$

* Yuan, Y. O., Bozdağ, E., Ciardelli, C., Gao, F. & Simons, F. J. (2020).
  *The exponentiated phase measurement, and objective-function
  hybridization for adjoint waveform tomography.* **Geophys. J. Int.**
  221 (2), 1145-1164.
  doi:[10.1093/gji/ggaa063](https://doi.org/10.1093/gji/ggaa063)
* Gao, Y., Tilmann, F. & Rietbrock, A. (2023). *A review of misfit functions
  for adjoint full waveform inversion in seismology.* **Geophys. J. Int.**
  235 (3), 2794-2827.
  doi:[10.1093/gji/ggad372](https://doi.org/10.1093/gji/ggad372)

### D.4 Envelope + phase combined — `EnvelopePhaseLoss`

$$
\mathcal J_{E+\phi} = (1-\alpha)\,\mathcal J_E + \alpha\,\mathcal J_\phi.
$$

The weighted sum has no paper source.  The envelope term follows Wu et
al. (2014) and Bozdağ et al. (2011, eq. 28), the phase term Bozdağ et al.
(2011, eq. 20); see `inst_phase.md`.

### D.5 Time-Frequency phase / envelope — `TimeFrequencyPhaseLoss`

Gabor STFT $G_s, G_o$ with magnitude $A$ and phase $\phi$. Envelope
term $\tfrac{1}{2}\sum_{t,\omega}(|G_s|-|G_o|)^2$; phase term uses the
unit-circle residual $|e^{i\phi_s}-e^{i\phi_o}|^2$ weighted by $|G_o|$.
Mixed by $\alpha$.

* Fichtner, A., Kennett, B. L. N., Igel, H. & Bunge, H.-P. (2008).
  *Theoretical background for continental- and global-scale full-waveform
  inversion in the time-frequency domain.* **Geophys. J. Int.** 175 (2),
  665-685.
  doi:[10.1111/j.1365-246X.2008.03923.x](https://doi.org/10.1111/j.1365-246X.2008.03923.x)
* Kristeková, M., Kristek, J. & Moczo, P. (2009). *Time-frequency misfit
  and goodness-of-fit criteria for quantitative comparison of time
  signals.* **Geophys. J. Int.** 178 (2), 813-825.
  doi:[10.1111/j.1365-246X.2009.04177.x](https://doi.org/10.1111/j.1365-246X.2009.04177.x)
* Kristeková, M., Kristek, J., Moczo, P. & Day, S. M. (2006). *Misfit
  criteria for quantitative comparison of seismograms.* **Bull. Seismol.
  Soc. Am.** 96 (5), 1836-1850.
  doi:[10.1785/0120060012](https://doi.org/10.1785/0120060012)

### D.6 Max-pooling envelope (MPBAE, MPBAEP) — `MaxPoolEnvelopeLoss`

$q$ stride-1 max-pooling operations with a $2\times2$ kernel (time by
receiver) on each energy-normalised shot gather, compared with the
Euclidean distance; with shot patching, the distances of non-overlapping
patches are added:

$$
\mathcal J = \Bigl\|\mathrm{MaxPool}^q\bigl(d_{\mathrm s}/\|d_{\mathrm s}\|\bigr)
- \mathrm{MaxPool}^q\bigl(d_{\mathrm o}/\|d_{\mathrm o}\|\bigr)\Bigr\|_2 .
$$

* Mu, X., Saad, O. M., Wang, S. & Alkhalifah, T. (2026). *Mitigating
  cycle skipping in full waveform inversion using max-pooling-based
  approximate envelope and shot patching.* **Artificial Intelligence in
  Geosciences**, 100293.
  doi:[10.1016/j.aiig.2026.100293](https://doi.org/10.1016/j.aiig.2026.100293)

---

## E. Frequency / Laplace domain

### E.1 Frequency-domain L2 — `FrequencyDomainL2Loss`

$$
\mathcal J_\Omega = \tfrac12 \sum_{\omega\in\Omega} |D_{\mathrm s}-D_{\mathrm o}|^2.
$$

`alpha` weights each frequency by $|\omega|^\alpha$ (ω-FWI; Izzatullah &
Alkhalifah 2022 use $\alpha = -2$).

* Pratt, R. G., Shin, C. & Hicks, G. J. (1998). *Gauss-Newton and full
  Newton methods in frequency-space seismic waveform inversion.*
  **Geophys. J. Int.** 133 (2), 341-362.
  doi:[10.1046/j.1365-246X.1998.00498.x](https://doi.org/10.1046/j.1365-246X.1998.00498.x)
* Bunks, C., Saleck, F. M., Zaleski, S. & Chavent, G. (1995).
  *Multiscale seismic waveform inversion.* **Geophysics** 60 (5),
  1457-1473.
  doi:[10.1190/1.1443880](https://doi.org/10.1190/1.1443880)
* Izzatullah, M. & Alkhalifah, T. (2022). *ω-FWI: Robust full-waveform
  inversion with Fourier-based metric.* arXiv:[2205.09234](https://arxiv.org/abs/2205.09234)

### E.2 Phase-only — `FrequencyPhaseLoss`

$$
\mathcal J_\phi^{(\Omega)} = \tfrac12 \sum_{\omega\in\Omega} |\Delta\Phi(\omega)|^2.
$$

* Bednar, J. B., Shin, C. & Pyun, S. (2007). *Comparison of waveform
  inversion, part 2: phase approach.* **Geophys. Prospect.** 55 (4),
  465-475.
  doi:[10.1111/j.1365-2478.2007.00618.x](https://doi.org/10.1111/j.1365-2478.2007.00618.x)

### E.3 Amplitude-only — `FrequencyAmplitudeLoss`

$$
\mathcal J_A = \tfrac12 \sum_{\omega\in\Omega} (|D_{\mathrm s}|-|D_{\mathrm o}|)^2.
$$

* Shin, C. & Min, D.-J. (2006). *Waveform inversion using a logarithmic
  wavefield.* **Geophysics** 71 (3), R31-R42.
  doi:[10.1190/1.2194523](https://doi.org/10.1190/1.2194523)

### E.4 Shin-Min log misfit — `LogarithmicShinMinLoss`

$$
\mathcal J_{\log} = \tfrac12 \sum_{\omega\in\Omega} |\log D_{\mathrm s}-\log D_{\mathrm o}|^2
                 = \tfrac12 \sum (\log|D_{\mathrm s}|-\log|D_{\mathrm o}|)^2 + \tfrac12\sum|\Delta\Phi|^2.
$$

* Shin & Min (2006) — same DOI as E.3.
* Choi, Y. & Alkhalifah, T. (2013). *Frequency-domain waveform
  inversion using the phase derivative.* **Geophys. J. Int.** 195 (3),
  1904-1916.
  doi:[10.1093/gji/ggt351](https://doi.org/10.1093/gji/ggt351)

### E.5 Laplace domain — `LaplaceLogLoss`, `DampedL2Loss`

`LaplaceLogLoss` compares the logarithms of the Laplace transforms of the
traces, for one or several damping constants $s$ (Shin & Cha 2008, eqs. 1,
8 and 9; complex $s = \sigma + i\omega$ as in Shin & Cha 2009, eqs. 1, 9 and
10):

$$
\tilde d(s) = \int_0^\infty d(t)\,e^{-st}\,dt,\qquad
\mathcal J = \sum_s \sum_{\mathrm{traces}}
\bigl|\ln\bigl(\tilde d_{\mathrm s}(s)/\tilde d_{\mathrm o}(s)\bigr)\bigr|^2 .
$$

`DampedL2Loss` (formerly `LaplaceL2Loss`, kept as a deprecated alias) is the
L2 misfit of exponentially damped traces in the time domain:

$$
\mathcal J_{\mathrm{damped}} = \tfrac12 \sum_t (e^{-s t}(d_{\mathrm s} - d_{\mathrm o}))^2.
$$

* Shin, C. & Cha, Y. H. (2008). *Waveform inversion in the Laplace
  domain.* **Geophys. J. Int.** 173 (3), 922-931.
  doi:[10.1111/j.1365-246X.2008.03768.x](https://doi.org/10.1111/j.1365-246X.2008.03768.x)
* Shin, C. & Cha, Y. H. (2009). *Waveform inversion in the
  Laplace-Fourier domain.* **Geophys. J. Int.** 177 (3), 1067-1079.
  doi:[10.1111/j.1365-246X.2009.04102.x](https://doi.org/10.1111/j.1365-246X.2009.04102.x)

### E.6 Phase derivative of damped data — `PhaseDerivativeLoss`

Each trace is damped by $e^{-\alpha t}$ and the derivative of the phase of
its spectrum with respect to angular frequency is compared:

$$
\mathrm{DPAF}(\omega) = \mathrm{Re}\,\frac{\int t\,u(t)e^{(-\alpha + i\omega)t}dt}
{\int u(t)e^{(-\alpha + i\omega)t}dt},\qquad
\mathcal J = \tfrac12\sum_{\omega,\alpha}\sum_{\mathrm{trace}}
\bigl[\mathrm{DPAF}_\mathrm{s} - \mathrm{DPAF}_\mathrm{o}\bigr]^2 .
$$

With a strong damping the DPAF is the first-arrival time and does not wrap.

* Choi, Y. & Alkhalifah, T. (2013). *Frequency-domain waveform inversion
  using the phase derivative.* **Geophys. J. Int.** 195 (3), 1904-1916.
  doi:[10.1093/gji/ggt351](https://doi.org/10.1093/gji/ggt351)

---

## F. Convolution / matching filter

### F.1 Adaptive Waveform Inversion (AWI) — `AWILoss`

For each trace, with Wiener filter
$w = \arg\min \|d_{\mathrm s}\ast w - d_{\mathrm o}\|^2 + \epsilon\|w\|^2$:

$$
\mathcal J_{\mathrm{AWI}} = \tfrac12 \sum_{\mathrm{trace}} \frac{\sum_\tau (T(\tau) w(\tau))^2}{\sum_\tau w(\tau)^2},\quad T(\tau) = \tau\cdot\Delta t.
$$

* Warner, M. & Guasch, L. (2016). *Adaptive waveform inversion:
  theory.* **Geophysics** 81 (6), R429-R445.
  doi:[10.1190/geo2015-0387.1](https://doi.org/10.1190/geo2015-0387.1)
* Warner, M. & Guasch, L. (2014). SEG Tech. Progr. Expanded Abstracts,
  1089-1093.
  doi:[10.1190/segam2014-0371.1](https://doi.org/10.1190/segam2014-0371.1)
* Guasch, L., Warner, M. & Ravaut, C. (2019). *Adaptive waveform
  inversion: practice.* **Geophysics** 84 (3), R447-R461.
  doi:[10.1190/geo2018-0377.1](https://doi.org/10.1190/geo2018-0377.1)
* Symes, W. W. (2024). *Adaptive waveform inversion for transmitted wave
  data.* arXiv:[2402.17696](https://arxiv.org/abs/2402.17696) —
  `normalize=False` drops the denominator (matched source waveform
  inversion, MSWI).

### F.2 Optimal Transport of Matching Filter — `OTMFLoss`

Compute the Wiener matching filter $w(\tau)$ as in AWI, preprocess to a
density $\hat w$, then measure Wasserstein distance to the Dirac at zero
lag:

$$
W_2^2(\hat w, \delta_0) = \int \tau^2\,\hat w(\tau)\,d\tau, \qquad W_1(\hat w, \delta_0) = \int |\tau|\,\hat w(\tau)\,d\tau.
$$

`stereo = l` adds the stereo regulariser of Sun & Alkhalifah (2019c),
$l\sum_{x_i} W_2^2\bigl(\hat w(\tau, x_i), \hat w(\tau, x_{i+1})\bigr)$ over
neighbouring receivers.

* Sun, B. & Alkhalifah, T. (2019a). *Adaptive traveltime inversion.*
  **Geophysics** 84 (4), U13-U29.
  doi:[10.1190/geo2018-0595.1](https://doi.org/10.1190/geo2018-0595.1)
* Sun, B. & Alkhalifah, T. (2019b). *The application of an optimal
  transport to a preconditioned data matching function for robust
  waveform inversion.* **Geophysics** 84 (6), R923-R945.
  doi:[10.1190/geo2018-0413.1](https://doi.org/10.1190/geo2018-0413.1)
* Sun, B. & Alkhalifah, T. (2019c). *Stereo optimal transport of the
  matching filter.*  SEG Tech. Progr. Expanded Abstracts, pp. 1285-1289.
  doi:[10.1190/segam2019-3199662.1](https://doi.org/10.1190/segam2019-3199662.1)

### F.3 Deconvolution-based — `DeconvolutionLoss`

$$
d(\tau) = \mathcal F^{-1}\!\Bigl[\frac{\overline{U_{\mathrm o}}\,U_{\mathrm s}}{|U_{\mathrm o}|^2+\epsilon^2}\Bigr],\quad
\mathcal J_{\mathrm{Decon}} = \tfrac12 \sum_\tau \tau^2\, d(\tau)^2
$$

(Luo & Sava 2011, eqs. 18-19: the synthetic deconvolved by the observed).

* Luo, S. & Sava, P. (2011). *A deconvolution-based objective function
  for wave-equation inversion.* SEG Tech. Progr. Expanded Abstracts,
  2788-2792.
  doi:[10.1190/1.3627773](https://doi.org/10.1190/1.3627773)

### F.4 Deconvolution of damped data — `DampedDeconvolutionLoss`

$$
\tilde f(\omega) = \begin{cases} \tilde u/\tilde d, & |\tilde d| \ge \varepsilon \\ 1, & |\tilde d| < \varepsilon \end{cases}
\ (0 \le \omega \le \omega_M),\quad
\mathcal J = \tfrac12 \sum_t \{f(t)\,w(t)\}^2
$$

with $\tilde u$, $\tilde d$ the spectra of the traces damped by $e^{-\alpha t}$
and $w(t) = |t|$ (Choi & Alkhalifah 2018, eqs. 1-5).

* Choi, Y. & Alkhalifah, T. (2018). *Time-domain full-waveform inversion of
  exponentially damped wavefield using the deconvolution-based objective
  function.* **Geophysics** 83 (2), R77-R88.
  doi:[10.1190/geo2017-0057.1](https://doi.org/10.1190/geo2017-0057.1)

### F.5 Adaptive matching filter — `AMFLoss`

$$
f = Higl[H^T(D^TD - \lambda^2 I)H + \lambda^2 I\bigr]^{-1} H^T D^T p,\quad
\mathcal J = \tfrac12\,\frac{\sum_{\gamma,t} [(\gamma - 1) f(\gamma, t)]^2}{\sum_{\gamma,t} f(\gamma, t)^2}
$$

with $(Df)(t) = \sum_\gamma d_{\mathrm o}(t/\gamma)\,f(\gamma, t)$, $p = d_{\mathrm s}$
and $H$ triangle smoothing (Zhu & Fomel 2016, eqs. 2-6).  The filter is the
conjugate-gradient iterate with the stopping rule of the authors' program
(Madagascar `sflpf`), by default without smoothing; the gradient is the
derivative of that value, or eqs. 7-8 with `gradient="paper"`.

* Zhu, H. & Fomel, S. (2016). *Building good starting models for
  full-waveform inversion using adaptive matching filtering misfit.*
  **Geophysics** 81 (5), U61-U72.
  doi:[10.1190/geo2015-0596.1](https://doi.org/10.1190/geo2015-0596.1)

---

## G. Density-domain divergences

### G.1 NIM (CDF distance) — `NIMLoss`

$$
f = \sigma(d),\quad F(t) = \tfrac{\int_0^t f}{\int_0^T f},\quad \mathcal J_{\mathrm{NIM}} = \tfrac12 \sum \int_0^T (F_{\mathrm s}-F_{\mathrm o})^2\, dt.
$$

* Donno, D., Chauris, H. & Calandra, H. (2013). 75th EAGE Conf.
  doi:[10.3997/2214-4609.20130411](https://doi.org/10.3997/2214-4609.20130411)

### G.2 Jensen-Shannon divergence — `JensenShannonLoss`

$$
\mathrm{JSD}(p, q) = \tfrac12\mathrm{KL}(p\|m) + \tfrac12\mathrm{KL}(q\|m),\quad m = \tfrac12(p+q).
$$

Symmetric, bounded by $\log 2$.

* Yan, Y., Chen, X., Li, J., et al. (2024). *Multiparameter
  shallow-seismic waveform inversion based on the Jensen-Shannon
  divergence.* **Geophys. J. Int.** 238 (1), 132-155.
  doi:[10.1093/gji/ggae143](https://doi.org/10.1093/gji/ggae143)
* Endres, D. M. & Schindelin, J. E. (2003). *A new metric for
  probability distributions.* **IEEE T. Inf. Theory** 49 (7), 1858-1860.
  doi:[10.1109/TIT.2003.813506](https://doi.org/10.1109/TIT.2003.813506)
* Lin, J. (1991). *Divergence measures based on the Shannon entropy.*
  **IEEE T. Inf. Theory** 37 (1), 145-151.
  doi:[10.1109/18.61115](https://doi.org/10.1109/18.61115)

---

## H. Optimal transport

### H.1 1-Wasserstein — `Wasserstein1Loss`

$$
W_1(f, g) = \int_0^T |F(t)-G(t)|\, dt.
$$

`positive="mainini"` evaluates $W_1(f^+ + g^-, f^- + g^+)$ on the signed
traces without normalisation (Engquist & Yang 2019); `positive="softplus"`
uses the encoding of Qiu (2021).

* Métivier, L., Brossier, R., Mérigot, Q., Oudet, E. & Virieux, J.
  (2016). *Measuring the misfit between seismograms using an optimal
  transport distance: application to full waveform inversion.*
  **Geophys. J. Int.** 205 (1), 345-377.
  doi:[10.1093/gji/ggw014](https://doi.org/10.1093/gji/ggw014)
* Engquist, B. & Froese, B. D. (2014). *Application of the Wasserstein
  metric to seismic signals.* **Commun. Math. Sci.** 12 (5), 979-988.
  doi:[10.4310/CMS.2014.v12.n5.a7](https://doi.org/10.4310/CMS.2014.v12.n5.a7)
* Engquist, B. & Yang, Y. (2019). *Seismic inversion and the data
  normalization for optimal transport.* **Methods Appl. Anal.** 26 (2),
  133-148.
  doi:[10.4310/MAA.2019.v26.n2.a3](https://doi.org/10.4310/MAA.2019.v26.n2.a3)

### H.2 2-Wasserstein via CDF transport — `Wasserstein2Loss`

$$
W_2^2(f, g) = \int_0^1 (F^{-1}(z)-G^{-1}(z))^2\, dz.
$$

`positive="split"` compares the positive and negative parts separately
(Engquist & Froese 2014, section 2.1); `positive="softplus"` encodes the
trace as $\log(1 + e^{\beta f})/|\beta|$ (Qiu 2021, eq. 43).

* Engquist, Froese & Yang (2016).  *Optimal transport for seismic full
  waveform inversion.*  **Commun. Math. Sci.** 14 (8), 2309-2330.
  doi:[10.4310/CMS.2016.v14.n8.a9](https://doi.org/10.4310/CMS.2016.v14.n8.a9)
* Yang, Y., Engquist, B., Sun, J. & Hamfeldt, B. F. (2018).
  *Application of optimal transport and the quadratic Wasserstein
  metric to full-waveform inversion.* **Geophysics** 83 (1), R43-R62.
  doi:[10.1190/geo2016-0663.1](https://doi.org/10.1190/geo2016-0663.1)
* Qiu, L. (2021). *Analysis of seismic inversion with optimal
  transportation and softplus encoding.* **Inverse Problems** 37 (9),
  095004.
  doi:[10.1088/1361-6420/ac1511](https://doi.org/10.1088/1361-6420/ac1511)

### H.3 Sinkhorn / entropic OT — `SinkhornLoss`

$$
\mathrm{OT}_\varepsilon(p, q) = \min_{\Pi \in \Pi(p,q)}\sum_{ij} C_{ij}\Pi_{ij} + \varepsilon \sum_{ij} \Pi_{ij}(\log\Pi_{ij}-1),
$$
$$
S_\varepsilon(p, q) = \mathrm{OT}_\varepsilon(p,q) - \tfrac12 \mathrm{OT}_\varepsilon(p,p) - \tfrac12 \mathrm{OT}_\varepsilon(q,q).
$$

* Cuturi, M. (2013). *Sinkhorn distances: lightspeed computation of
  optimal transport.* **NeurIPS** 26.
  arXiv:[1306.0895](https://arxiv.org/abs/1306.0895)
* Feydy, J., Séjourné, T., Vialard, F.-X., Amari, S., Trouvé, A. &
  Peyré, G. (2019). *Interpolating between optimal transport and MMD
  using Sinkhorn divergences.*  AISTATS 22, 2681-2690.
  arXiv:[1810.08278](https://arxiv.org/abs/1810.08278)
* Schmitzer, B. (2019). *Stabilized sparse scaling algorithms for
  entropy regularized transport problems.* **SIAM J. Sci. Comput.** 41
  (3), A1443-A1481.
  doi:[10.1137/16M1106018](https://doi.org/10.1137/16M1106018)

### H.4 Graph-space OT — `GSOTLoss`

Per-trace assignment on $(t, d)$ with ground cost
$c(\cdot, \cdot) = \eta(t-t')^2 + (d-d')^2$ (Métivier et al. 2019), solved
exactly with `scipy.optimize.linear_sum_assignment` (a modified
Jonker-Volgenant algorithm).  Métivier et al. (2018) is a different method
(Gaussian-smoothed graph and Kantorovich-Rubinstein distance), listed as
related work.

* Métivier, L., Brossier, R., Mérigot, Q. & Oudet, E. (2019). *A graph
  space optimal transport distance as a generalization of Lp distances:
  application to a seismic imaging inverse problem.* **Inverse
  Problems** 35 (8), 085001.
  doi:[10.1088/1361-6420/ab206f](https://doi.org/10.1088/1361-6420/ab206f)
* Métivier, L., Allain, A., Brossier, R., Mérigot, Q., Oudet, E. &
  Virieux, J. (2018). *Optimal transport for mitigating cycle skipping
  in full-waveform inversion: A graph-space transform approach.*
  **Geophysics** 83 (5), R515-R540.
  doi:[10.1190/geo2017-0807.1](https://doi.org/10.1190/geo2017-0807.1)
* Jonker, R. & Volgenant, A. (1987). *A shortest augmenting path
  algorithm for dense and sparse linear assignment problems.*
  **Computing** 38 (4), 325-340.
  doi:[10.1007/BF02278710](https://doi.org/10.1007/BF02278710)

### H.5 Bounded Kantorovich-Rubinstein norm — `KantorovichRubinsteinLoss`

$$
\widetilde W^1 = \max_{\varphi} \sum_{i,j} \varphi_{ij}\, r_{ij}\, \Delta t\, \Delta x_r
\quad\text{s.t.}\quad |\varphi_{ij}| \le c,\;
|\varphi_{i+1,j}-\varphi_{ij}| \le \Delta x_r,\;
|\varphi_{i,j+1}-\varphi_{ij}| \le \Delta t,
$$

one linear programme per gather (receivers $i$, time $j$), solved by SDMM
with exact DCT solves of the linear systems; the adjoint source is the
maximiser times $\Delta t\,\Delta x_r$.

* Métivier, L., Brossier, R., Mérigot, Q., Oudet, E. & Virieux, J.
  (2016). *Measuring the misfit between seismograms using an optimal
  transport distance: application to full waveform inversion.*
  **Geophys. J. Int.** 205 (1), 345-377.
  doi:[10.1093/gji/ggw014](https://doi.org/10.1093/gji/ggw014)
* Combettes, P. L. & Pesquet, J.-C. (2011). *Proximal splitting methods in
  signal processing.* In *Fixed-Point Algorithms for Inverse Problems in
  Science and Engineering*, Springer, 185-212.
  doi:[10.1007/978-1-4419-9569-8_10](https://doi.org/10.1007/978-1-4419-9569-8_10)

### H.6 Unbalanced OT, Wasserstein-Fisher-Rao, mixed L1/W2 — `UnbalancedSinkhornLoss`, `MixedL1WassersteinLoss`

The marginal constraints are relaxed by Kullback-Leibler penalties, so the
traces are made positive but not scaled to unit mass:

$$
W_{2,\varepsilon_u}^2(a, b) = \min_{P\ge0}\langle P, C\rangle
+ \varepsilon_u\mathrm{KL}(P\mathbf 1\,|\,a) + \varepsilon_u\mathrm{KL}(P^T\mathbf 1\,|\,b),
$$

solved with entropic regularisation by the scaling algorithm (Li et al.
2022, algorithm 2).  `cost="wfr"` uses
$c = -\log\cos_+^2(|x-y|/2\gamma)$ with KL weight 1 (Zhou et al. 2023).
The mixed misfit compares shape and mass separately:
$E_m = W_2^2(a/\|a\|_1, b/\|b\|_1) + \lambda_m(\|a\|_1 - \|b\|_1)^2$,
with $W_2^2$ the transport cost $\langle P_\varepsilon, C\rangle$ of the
Sinkhorn plan and the gradient of eq. 24 (the potential), as in the paper;
that gradient is not the derivative of the value.

* Li, D., Lamoureux, M. P. & Liao, W. (2022). *Application of an
  unbalanced optimal transport distance and a mixed L1/Wasserstein
  distance to full waveform inversion.* **Geophys. J. Int.** 230 (2),
  1338-1357. doi:[10.1093/gji/ggac119](https://doi.org/10.1093/gji/ggac119)
* Zhou, D., Chen, J., Wu, H., Yang, D. & Qiu, L. (2023). *The
  Wasserstein-Fisher-Rao metric for waveform based earthquake location.*
  **J. Comput. Math.** 41 (3), 437-457.
  doi:[10.4208/jcm.2109-m2021-0045](https://doi.org/10.4208/jcm.2109-m2021-0045)
* Séjourné, T., Vialard, F.-X. & Peyré, G. (2022). *Faster unbalanced
  optimal transport: translation invariant Sinkhorn and 1-D Frank-Wolfe.*
  **AISTATS 2022**, PMLR 151, 4995-5021.
  arXiv:[2201.00730](https://arxiv.org/abs/2201.00730)

### H.7 HV metric — `HVLoss`, `FrequencyHVLoss`

Signed signals are compared by the cheapest path that moves one into the
other along $x \in [0, 1]$ with velocity $v$ and changes its value at rate
$z$:

$$
d_\mathrm{HV}^2(f_0, f_1) = \min_{f_t + f_xv = z}\tfrac12\int_0^1\!\!\int_0^1
\kappa v^2 + \lambda v_x^2 + \varepsilon v_{xx}^2 + z^2\,dx\,dt,\qquad
\frac{\partial d_\mathrm{HV}^2}{\partial f_0} = -z(x, 0),
$$

solved by the alternating scheme of Han et al. (2024, section 4).  The
initial path follows their code (straight lines between matched peaks),
because the one written in their section 4.3 does not reproduce the shift
curves of the papers; it is kept as `initial_path="flow"`.
`FrequencyHVLoss` sums the metric of the real and imaginary parts of the
spectra along the receiver axis (Zeng et al. 2025).  The damped iteration
stops before the discrete path is stationary, so $-z(x,0)\,\Delta x$ is
only close to the derivative of the returned value.

* Han, R., Slepčev, D. & Yang, Y. (2024). *HV geometry for signal
  comparison.* **Q. Appl. Math.** 82 (2), 391-430.
  doi:[10.1090/qam/1672](https://doi.org/10.1090/qam/1672)
* Neumann, M. & Yang, Y. (2026). *HV metric for time-domain full-waveform
  inversion.* **Res. Math. Sci.** 13, 73.
  doi:[10.1007/s40687-026-00653-8](https://doi.org/10.1007/s40687-026-00653-8)
* Zeng, Z., Neumann, M. & Yang, Y. (2025). *Robust frequency domain
  full-waveform inversion via HV-geometry.* **IEEE Trans. Comput.
  Imaging** 11, 1271-1282.
  doi:[10.1109/TCI.2025.3608969](https://doi.org/10.1109/TCI.2025.3608969)

### H.8 Sliced Wasserstein — `SlicedWassersteinLoss`

Each gather is slant-stacked, $Rd(p, \tau) = \sum_r d(x_r, \tau + p x_r)$, each
slope is made a density $\alpha = e^{cRd}/\int e^{cRd}d\tau$, and the
densities are compared slope by slope with the 1-D quadratic Wasserstein
distance:

$$
\mathcal J = \sum_p \tfrac12 W_2^2\bigl(\alpha(p, \cdot), \alpha_0(p, \cdot)\bigr).
$$

* Chen, F. & Peter, D. (2018). *Constructing misfit function for full
  waveform inversion based on sliced Wasserstein distance.* 80th EAGE
  Conference and Exhibition.
  doi:[10.3997/2214-4609.201801030](https://doi.org/10.3997/2214-4609.201801030)

---

## I. Dynamic warping

### I.1 Soft-DTW — `SoftDTWLoss`

$$
\mathrm{sDTW}_\gamma(d_{\mathrm s}, d_{\mathrm o}) = -\gamma\log\sum_{A\in\mathcal A} \exp\!\bigl(-\tfrac{1}{\gamma}\langle A, \Delta\rangle\bigr),\quad \Delta_{ij} = (d_{\mathrm s,i}-d_{\mathrm o,j})^2.
$$

* Cuturi, M. & Blondel, M. (2017). *Soft-DTW: a differentiable loss
  function for time-series.* **ICML** 70, 894-903.
  arXiv:[1703.01541](https://arxiv.org/abs/1703.01541)
* Hale, D. (2013). *Dynamic warping of seismic images.* **Geophysics**
  78 (2), S105-S115.
  doi:[10.1190/geo2012-0327.1](https://doi.org/10.1190/geo2012-0327.1)
* Ma, Y. & Hale, D. (2013). *Wave-equation reflection traveltime
  inversion with dynamic warping and full-waveform inversion.*
  **Geophysics** 78 (6), R223-R233.
  doi:[10.1190/geo2013-0004.1](https://doi.org/10.1190/geo2013-0004.1)

Penalised form (`penalty` $=\lambda$), with the expected alignment
$E = \partial\,\mathrm{sDTW}_\gamma/\partial\Delta$:

$$
\varepsilon_{\gamma,\lambda} = \mathrm{sDTW}_\gamma + \lambda\langle E, I\rangle,\quad I_{ij} = (i-j)^2/n_t^2.
$$

* Chen, F., Peter, D. & Ravasi, M. (2022). *Cycle-skipping mitigation
  using misfit measurements based on differentiable dynamic time
  warping.* **Geophysics** 87 (4), R325-R335.
  doi:[10.1190/geo2021-0598.1](https://doi.org/10.1190/geo2021-0598.1)
* Mensch, A. & Blondel, M. (2018). *Differentiable dynamic programming for
  structured prediction and attention.* **ICML**, PMLR 80.
  arXiv:[1802.03676](https://arxiv.org/abs/1802.03676)

Divergence (default) and sharp form (`sharp=True`): the sharp soft-DTW is the
cost of the expected alignment without the entropy term,

$$
\mathrm{sharp}_\gamma = \langle E, \Delta\rangle,\qquad
D_\gamma(x, y) = f(x, y) - \tfrac12[f(x, x) + f(y, y)],
$$

with $f = \mathrm{sDTW}_\gamma$ or $f = \mathrm{sharp}_\gamma$; $x = y$ is a
stationary point of both divergences, and the sharp divergence tends to the
DTW divergence as $\gamma\to0$.  The divergences hardly penalise oscillations
of one sample, so minimising them to convergence (e.g. interpolating two
series) can give oscillating solutions.

* Blondel, M., Mensch, A. & Vert, J.-P. (2021). *Differentiable divergences
  between time series.* **AISTATS**, PMLR 130.
  arXiv:[2010.08354](https://arxiv.org/abs/2010.08354)

### I.2 Dynamic time warping — `DTWLoss`

$$
D(d_{\mathrm s}, d_{\mathrm o}) = \frac{1}{2n_t}\min_F\sum_k \lvert d_{\mathrm s,i(k)} - d_{\mathrm o,j(k)}\rvert\,w(k),\quad w(k) = \Delta i(k) + \Delta j(k),
$$

over monotone, continuous alignments $F$ with the slope constraint $P$
(symmetric form, table I).

* Sakoe, H. & Chiba, S. (1978). *Dynamic programming algorithm
  optimization for spoken word recognition.* **IEEE Trans. Acoust.,
  Speech, Signal Process.** 26 (1), 43-49.
  doi:[10.1109/TASSP.1978.1163055](https://doi.org/10.1109/TASSP.1978.1163055)

### I.3 Dynamic-warping traveltime — `DynamicWarpingTraveltimeLoss`

$$
\tau = \arg\min_{l,\ \lvert\partial l/\partial t\rvert\le\sigma_t}\tfrac12\int\bigl(d_{\mathrm s}(t) - d_{\mathrm o}(t + l(t))\bigr)^2dt,\quad
\mathcal J = \tfrac12\int\tau^2\,dt,
$$

with $\tau$ found by dynamic time warping and the adjoint source
$\tau\,\dot d_{\mathrm o}(t+\tau)/[\dot d_{\mathrm o}(t+\tau)^2 - \ddot d_{\mathrm o}(t+\tau)(d_{\mathrm s}(t) - d_{\mathrm o}(t+\tau))]$.

* Ma, Y. & Hale, D. (2013). *Wave-equation reflection traveltime
  inversion with dynamic warping and full-waveform inversion.*
  **Geophysics** 78 (6), R223-R233.
  doi:[10.1190/geo2013-0004.1](https://doi.org/10.1190/geo2013-0004.1)
* Hale, D. (2013). *Dynamic warping of seismic images.* **Geophysics**
  78 (2), S105-S115.
  doi:[10.1190/geo2012-0327.1](https://doi.org/10.1190/geo2012-0327.1)

---

## J. Local-similarity attribute

### J.1 Local similarity — `LocalSimilarityLoss`

$$
\gamma_\sigma(\tau) = \frac{\sum_t w_\sigma(t-\tau) d_{\mathrm s}(t) d_{\mathrm o}(t)}{\sqrt{\sum_t w_\sigma(t-\tau) d_{\mathrm s}^2 \cdot \sum_t w_\sigma(t-\tau) d_{\mathrm o}^2}},
\quad
\mathcal J_{\mathrm{LS}} = \tfrac12 \sum w_\sigma^E(\tau)\,(1-\gamma_\sigma(\tau))^2.
$$

### J.2 Shaping-regularised local similarity — `ShapingLocalSimilarityLoss`

$$
c_1 = [\lambda_s^2 I + S(D_s^2-\lambda_s^2 I)]^{-1} S D_s d_{\mathrm o},\quad
c_2 = [\lambda_o^2 I + S(D_o^2-\lambda_o^2 I)]^{-1} S D_o d_{\mathrm s},\quad
\mathcal J_{\mathrm{SLS}} = \tfrac12 \sum w^E(\tau)\,(1-c_1c_2)^2,
$$

with $D_s = \mathrm{diag}(d_{\mathrm s})$, $\lambda_s^2$ the mean of
$d_{\mathrm s}^2$, and $S = H^2$ for the triangle smoother $H$.

* Fomel, S. (2007). *Local seismic attributes.* **Geophysics** 72 (3),
  A29-A33.
  doi:[10.1190/1.2437573](https://doi.org/10.1190/1.2437573)

---

## Misfits NOT implemented (and why)

These FWI objectives **couple the misfit with the forward problem** or
require *additional* inputs (extended wavefields, model perturbations,
…) that don't fit into a pure `loss(syn, obs)` interface.  They are
listed here for completeness:

* Symes, W. W. & Carazzone, J. J. (1991). *Velocity inversion by
  differential semblance optimization.* **Geophysics** 56 (5), 654-663.
  doi:[10.1190/1.1443082](https://doi.org/10.1190/1.1443082)
* van Leeuwen, T. & Herrmann, F. J. (2013). *Mitigating local minima in
  full-waveform inversion by expanding the search space.* **Geophys.
  J. Int.** 195 (1), 661-667.
  doi:[10.1093/gji/ggt258](https://doi.org/10.1093/gji/ggt258)
* Chauris, H. & Plessix, R.-E. (2012). *Investigating the differential
  waveform inversion.*  74th EAGE Conf.
  doi:[10.3997/2214-4609.20149790](https://doi.org/10.3997/2214-4609.20149790)

These can be added later by exposing the additional inputs (extended
gather offsets, the wavefield, the model gradient, …) as constructor
arguments — but the consensus is to treat them as separate inversion
*frameworks* rather than `loss(syn, obs)` losses.

---

## Plugging `sweepx.loss` into the `sweep` propagator

The misfit API matches the one already used in
`geophyai/examples/FWI/2d/acoustic/torch/_fwi_marmousi_common.py`,
which currently computes the L2 misfit inline as

```python
loss_sum = (syn - obs_batch).pow(2).sum()
(loss_sum / normalization_elements).backward()
```

Replacing it with any `sweepx.loss` misfit is a two-line change:

```python
from sweepx.loss import HuberLoss          # or any other misfit in this report
loss_fn = HuberLoss(delta=0.5, reduction="sum")

# inside the training loop:
loss_value = loss_fn(syn, obs_batch)   # canonical (ns, nt, nr, nc)
loss_value.backward()
```

For misfits that need extra parameters (`dt`, `epsilon`, `freq_band`,
`gamma`, ...), see the per-loss docs under `docs/loss/losses/`.

---

## How to cite

> Wang, S., and Alkhalifah, T. (2026). *sweepx: the SWEEP toolkit for seismic
> modelling and inversion.* Zenodo.
> [doi:10.5281/zenodo.24745929](https://doi.org/10.5281/zenodo.24745929)

This is the permanent DOI of sweepx and covers all versions. To refer to one
release exactly, use that release's DOI from the Zenodo page instead.

```bibtex
@software{wang2026sweepx,
  title     = {sweepx: the {SWEEP} toolkit for seismic modelling and inversion},
  author    = {Wang, Shaowen and Alkhalifah, Tariq},
  year      = {2026},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.24745929},
  url       = {https://doi.org/10.5281/zenodo.24745929},
}
```

Per-loss citations: see the DOI links above.
