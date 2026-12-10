# References

This page is a running, **DOI-rich** bibliography of every misfit that
`sweepx.loss` implements (or plans to).  When a loss has multiple
"foundational" papers all are listed.  Sections A to I group the papers
by method; the entries of section J are sorted alphabetically by first
author.

## A. Data-domain Lp norms and robust M-estimators

* Aravkin, A. Y., van Leeuwen, T. & Herrmann, F. J. (2011). *Robust
  full-waveform inversion using the Student's t-distribution.* SEG Technical
  Program Expanded Abstracts, pp. 2669-2673.
  doi:[10.1190/1.3627747](https://doi.org/10.1190/1.3627747)
* Beaton, A. E. & Tukey, J. W. (1974). *The fitting of power series, meaning
  polynomials, illustrated on band-spectroscopic data.*
  **Technometrics** 16, 147-185.
  doi:[10.1080/00401706.1974.10489171](https://doi.org/10.1080/00401706.1974.10489171)
* Brossier, R., Operto, S. & Virieux, J. (2010). *Which data residual norm
  for robust elastic frequency-domain full waveform inversion?*
  **Geophysics** 75 (3), R37-R46.
  doi:[10.1190/1.3379323](https://doi.org/10.1190/1.3379323)
* Bube, K. P. & Langan, R. T. (1997). *Hybrid l1/l2 minimization with
  applications to tomography.* **Geophysics** 62 (4), 1183-1195.
  doi:[10.1190/1.1444219](https://doi.org/10.1190/1.1444219)
* Bube, K. P. & Nemeth, T. (2007). *Fast line searches for the robust
  solution of linear systems in the hybrid l1/l2 and Huber norms.*
  **Geophysics** 72 (2), A13-A17.
  doi:[10.1190/1.2431639](https://doi.org/10.1190/1.2431639)
* Charbonnier, P., Blanc-Feraud, L., Aubert, G. & Barlaud, M. (1997).
  *Deterministic edge-preserving regularization in computed imaging.*
  IEEE Trans. Image Process. 6 (2), 298-311.
  doi:[10.1109/83.551699](https://doi.org/10.1109/83.551699)
* Crase, E., Pica, A., Noble, M., McDonald, J. & Tarantola, A. (1990).
  *Robust elastic nonlinear waveform inversion: application to real data.*
  **Geophysics** 55 (5), 527-538.
  doi:[10.1190/1.1442864](https://doi.org/10.1190/1.1442864)
* Geman, S. & McClure, D. E. (1985). *Bayesian image analysis: an
  application to single photon emission tomography.*  Proc. Stat. Comp.
  Sect., ASA, 12-18.  *(no DOI; see
  [permanent record](https://www.dam.brown.edu/people/geman/Homepage/Society%20publications/85GemanMcClure.pdf))*
* Guitton, A. & Symes, W. W. (2003). *Robust inversion of seismic data
  using the Huber norm.* **Geophysics** 68 (4), 1310-1319.
  doi:[10.1190/1.1598124](https://doi.org/10.1190/1.1598124)
* Ha, T., Chung, W. & Shin, C. (2009). *Waveform inversion using a
  back-propagation algorithm and a Huber function norm.*
  **Geophysics** 74 (3), R15-R24.
  doi:[10.1190/1.3112572](https://doi.org/10.1190/1.3112572)
* Huber, P. J. (1964). *Robust estimation of a location parameter.*
  Ann. Math. Stat. 35 (1), 73-101.
  doi:[10.1214/aoms/1177703732](https://doi.org/10.1214/aoms/1177703732)
* Lailly, P. (1983). *The seismic inverse problem as a sequence of
  before-stack migrations.*  In: *Conference on Inverse Scattering: Theory
  and Application*, SIAM, Philadelphia, 206-220.  *(no DOI)*
* Tarantola, A. (1984). *Inversion of seismic reflection data in the
  acoustic approximation.* **Geophysics** 49 (8), 1259-1266.
  doi:[10.1190/1.1441754](https://doi.org/10.1190/1.1441754)
* Virieux, J. & Operto, S. (2009). *An overview of full-waveform inversion
  in exploration geophysics.* **Geophysics** 74 (6), WCC1-WCC26.
  doi:[10.1190/1.3238367](https://doi.org/10.1190/1.3238367)

## B. Correlation / amplitude-normalised

* Choi, Y. & Alkhalifah, T. (2011). *Source-independent time-domain
  waveform inversion using convolved wavefields: Application to the
  encoded multisource waveform inversion.* **Geophysics** 76 (5),
  R125-R134.  doi:[10.1190/geo2010-0210.1](https://doi.org/10.1190/geo2010-0210.1)
  (`SourceIndependentL2Loss`, eqs. 3-5, 13 and 14)
* Choi, Y. & Alkhalifah, T. (2012). *Application of multi-source waveform
  inversion to marine streamer data using the global correlation norm.*
  **Geophysical Prospecting** 60 (4), 748-758.
  doi:[10.1111/j.1365-2478.2012.01079.x](https://doi.org/10.1111/j.1365-2478.2012.01079.x)
* Choi, Y. & Alkhalifah, T. (2018). *Time-domain full-waveform inversion of
  exponentially damped wavefield using the deconvolution-based objective
  function.* **Geophysics** 83 (2), R77-R88.
  doi:[10.1190/geo2017-0057.1](https://doi.org/10.1190/geo2017-0057.1)
* Fomel, S. (2007). *Local seismic attributes.*  **Geophysics** 72 (3),
  A29-A33.  doi:[10.1190/1.2437573](https://doi.org/10.1190/1.2437573)
  (`ShapingLocalSimilarityLoss`, eqs. 12-13; related work for
  `LocalSimilarityLoss`, which is a local normalised cross-correlation)
* Routh, P., Krebs, J., Lazaratos, S., et al. (2011). *Encoded simultaneous
  source full-wavefield inversion for spectrally shaped marine streamer
  data.*  SEG Technical Program Expanded Abstracts, pp. 2433-2438.
  doi:[10.1190/1.3627697](https://doi.org/10.1190/1.3627697)
* Song, C., Alkhalifah, T., Waheed, U. B., Wang, S. & Liu, C. (2025). *A
  new practical and effective source-independent full-waveform inversion
  with a velocity-distribution supported deep image prior: Applications
  to two real datasets.* arXiv:[2503.00658](https://arxiv.org/abs/2503.00658)
  (`SourceIndependentCorrelationLoss`, eq. 4)
* van Leeuwen, T. & Mulder, W. A. (2010). *A correlation-based misfit
  criterion for wave-equation traveltime tomography.*  Geophys. J. Int.
  182 (3), 1383-1394.
  doi:[10.1111/j.1365-246X.2010.04681.x](https://doi.org/10.1111/j.1365-246X.2010.04681.x)

## C. Envelope / instantaneous phase

* Bozdağ, E., Trampert, J. & Tromp, J. (2011). *Misfit functions for full
  waveform inversion based on instantaneous phase and envelope
  measurements.*  Geophys. J. Int. 185 (2), 845-870.
  doi:[10.1111/j.1365-246X.2011.04970.x](https://doi.org/10.1111/j.1365-246X.2011.04970.x)
* Fichtner, A., Kennett, B. L. N., Igel, H. & Bunge, H.-P. (2008).
  *Theoretical background for continental- and global-scale full-waveform
  inversion in the time-frequency domain.*  Geophys. J. Int. 175 (2),
  665-685.
  doi:[10.1111/j.1365-246X.2008.03923.x](https://doi.org/10.1111/j.1365-246X.2008.03923.x)
* Mu, X., Saad, O. M., Wang, S. & Alkhalifah, T. (2026). *Mitigating
  cycle skipping in full waveform inversion using max-pooling-based
  approximate envelope and shot patching.* **Artificial Intelligence in
  Geosciences**, 100293.
  doi:[10.1016/j.aiig.2026.100293](https://doi.org/10.1016/j.aiig.2026.100293)
  (`MaxPoolEnvelopeLoss`, eqs. 5-9)
* Wu, R.-S., Luo, J. & Wu, B. (2014). *Seismic envelope inversion and
  modulation signal model.* **Geophysics** 79 (3), WA13-WA24.
  doi:[10.1190/geo2013-0294.1](https://doi.org/10.1190/geo2013-0294.1)

## D. Frequency / Laplace domain

* Choi, Y. & Alkhalifah, T. (2013). *Frequency-domain waveform inversion
  using the phase derivative.* **Geophys. J. Int.** 195 (3), 1904-1916.
  doi:[10.1093/gji/ggt351](https://doi.org/10.1093/gji/ggt351)
  (`PhaseDerivativeLoss`, eqs. 1, 2, 9, 12 and 13)
* Pratt, R. G., Shin, C. & Hicks, G. J. (1998). *Gauss-Newton and full
  Newton methods in frequency-space seismic waveform inversion.*
  Geophys. J. Int. 133 (2), 341-362.
  doi:[10.1046/j.1365-246X.1998.00498.x](https://doi.org/10.1046/j.1365-246X.1998.00498.x)
* Shin, C. & Min, D.-J. (2006). *Waveform inversion using a logarithmic
  wavefield.*  **Geophysics** 71 (3), R31-R42.
  doi:[10.1190/1.2194523](https://doi.org/10.1190/1.2194523)
* Shin, C. & Cha, Y. H. (2008). *Waveform inversion in the Laplace domain.*
  Geophys. J. Int. 173 (3), 922-931.
  doi:[10.1111/j.1365-246X.2008.03768.x](https://doi.org/10.1111/j.1365-246X.2008.03768.x)
* Shin, C. & Cha, Y. H. (2009). *Waveform inversion in the
  Laplace-Fourier domain.*  Geophys. J. Int. 177 (3), 1067-1079.
  doi:[10.1111/j.1365-246X.2009.04102.x](https://doi.org/10.1111/j.1365-246X.2009.04102.x)
* Bednar, J. B., Shin, C. & Pyun, S. (2007). *Comparison of waveform
  inversion, part 2: phase approach.*  Geophys. Prospect. 55 (4), 465-475.
  doi:[10.1111/j.1365-2478.2007.00618.x](https://doi.org/10.1111/j.1365-2478.2007.00618.x)
* Pyun, S., Shin, C. & Bednar, J. B. (2007). *Comparison of waveform
  inversion, part 3: amplitude approach.*  Geophys. Prospect. 55 (4),
  477-485.
  doi:[10.1111/j.1365-2478.2007.00619.x](https://doi.org/10.1111/j.1365-2478.2007.00619.x)
  (not in the reference library)

## E. Travel-time / picking

* Luo, Y. & Schuster, G. T. (1991). *Wave-equation traveltime inversion.*
  **Geophysics** 56 (5), 645-653.
  doi:[10.1190/1.1443081](https://doi.org/10.1190/1.1443081)
* van Leeuwen, T. & Mulder, W. A. (2010). *A correlation-based misfit
  criterion for wave-equation traveltime tomography.*  Geophys. J. Int.
  182 (3), 1383-1394.
  doi:[10.1111/j.1365-246X.2010.04681.x](https://doi.org/10.1111/j.1365-246X.2010.04681.x)
  (`WeightedCorrelationLoss`, eqs. 6, 12, 14 and 15; `CrossCorrelationTraveltimeLoss`, eqs. 6 and 8)
* Hu, Y., Han, L. G., Liu, Y. S. & Jin, Z. Y. (2020). *Wave equation-based
  local traveltime inversion.* **Earth and Space Science** 7, e2020EA001193.
  doi:[10.1029/2020EA001193](https://doi.org/10.1029/2020EA001193)
* Marquering, H., Dahlen, F. A. & Nolet, G. (1999). *Three-dimensional
  sensitivity kernels for finite-frequency traveltimes: the banana-doughnut
  paradox.* Geophys. J. Int. 137 (3), 805-815.
  doi:[10.1046/j.1365-246x.1999.00837.x](https://doi.org/10.1046/j.1365-246x.1999.00837.x)
* Hale, D. (2013). *Dynamic warping of seismic images.*  **Geophysics**
  78 (2), S105-S115.  doi:[10.1190/geo2012-0327.1](https://doi.org/10.1190/geo2012-0327.1)
* Ma, Y. & Hale, D. (2013). *Wave-equation reflection traveltime inversion
  with dynamic warping and full-waveform inversion.*  **Geophysics** 78 (6),
  R223-R233.  doi:[10.1190/geo2013-0004.1](https://doi.org/10.1190/geo2013-0004.1)
* Sakoe, H. & Chiba, S. (1978). *Dynamic programming algorithm optimization
  for spoken word recognition.* **IEEE Trans. Acoust., Speech, Signal
  Process.** 26 (1), 43-49.
  doi:[10.1109/TASSP.1978.1163055](https://doi.org/10.1109/TASSP.1978.1163055)

## F. Convolution / matching-filter

* Luo, S. & Sava, P. (2011). *A deconvolution-based objective function for
  wave-equation inversion.* SEG Technical Program Expanded Abstracts,
  pp. 2788-2792.
  doi:[10.1190/1.3627773](https://doi.org/10.1190/1.3627773)
* Sun, B. & Alkhalifah, T. (2019b). *The application of an optimal
  transport to a preconditioned data matching function for robust waveform
  inversion.* **Geophysics** 84 (6), R923-R945.
  doi:[10.1190/geo2018-0413.1](https://doi.org/10.1190/geo2018-0413.1)
* Sun, B. & Alkhalifah, T. (2019c). *Stereo optimal transport of the
  matching filter.* SEG Tech. Progr. Expanded Abstracts, pp. 1285-1289.
  doi:[10.1190/segam2019-3199662.1](https://doi.org/10.1190/segam2019-3199662.1)
  (`OTMFLoss(stereo=...)`)
* Warner, M. & Guasch, L. (2016). *Adaptive waveform inversion: Theory.*
  **Geophysics** 81 (6), R429-R445.
  doi:[10.1190/geo2015-0387.1](https://doi.org/10.1190/geo2015-0387.1)
* Zhu, H. & Fomel, S. (2016). *Building good starting models for
  full-waveform inversion using adaptive matching filtering misfit.*
  **Geophysics** 81 (5), U61-U72.
  doi:[10.1190/geo2015-0596.1](https://doi.org/10.1190/geo2015-0596.1)
  (`AMFLoss`, eqs. 2-8; filter as in the authors' program)

## G. Normalized integration method

* Chauris, H., Donno, D. & Calandra, H. (2012). *Velocity estimation with
  the normalized integration method.*  74th EAGE Conference & Exhibition,
  W020.
  doi:[10.3997/2214-4609.20148721](https://doi.org/10.3997/2214-4609.20148721)
  (not in the reference library)
* Donno, D., Chauris, H. & Calandra, H. (2013). *Estimating the
  background velocity model with the normalized integration method.*  75th
  EAGE Conference & Exhibition.
  doi:[10.3997/2214-4609.20130411](https://doi.org/10.3997/2214-4609.20130411)
* Liu, J., Chauris, H. & Calandra, H. (2011). *The normalized integration
  method - an alternative to full waveform inversion?*  Near Surface 2011,
  17th EAGE European Meeting of Environmental and Engineering Geophysics,
  B07.
  doi:[10.3997/2214-4609.20144373](https://doi.org/10.3997/2214-4609.20144373)
  (not in the reference library)

## H. Optimal transport

* Chen, F. & Peter, D. (2018). *Constructing misfit function for full
  waveform inversion based on sliced Wasserstein distance.* 80th EAGE
  Conference and Exhibition.
  doi:[10.3997/2214-4609.201801030](https://doi.org/10.3997/2214-4609.201801030)
  (`SlicedWassersteinLoss`, eqs. 1-3)
* Cuturi, M. (2013). *Sinkhorn distances: lightspeed computation of
  optimal transport.*  NeurIPS 26.
  *(arXiv:[1306.0895](https://arxiv.org/abs/1306.0895))*
* Engquist, B. & Froese, B. D. (2014). *Application of the Wasserstein
  metric to seismic signals.*  Comm. Math. Sci. 12 (5), 979-988.
  doi:[10.4310/CMS.2014.v12.n5.a7](https://doi.org/10.4310/CMS.2014.v12.n5.a7)
* Engquist, B., Froese, B. D. & Yang, Y. (2016). *Optimal transport for
  seismic full waveform inversion.*  Comm. Math. Sci. 14 (8), 2309-2330.
  doi:[10.4310/CMS.2016.v14.n8.a9](https://doi.org/10.4310/CMS.2016.v14.n8.a9)
* Engquist, B. & Yang, Y. (2019). *Seismic inversion and the data
  normalization for optimal transport.* **Methods Appl. Anal.** 26 (2),
  133-148.
  doi:[10.4310/MAA.2019.v26.n2.a3](https://doi.org/10.4310/MAA.2019.v26.n2.a3)
  (`Wasserstein1Loss(positive="mainini")`, eqs. 16-20)
* Han, R., Slepčev, D. & Yang, Y. (2024). *HV geometry for signal
  comparison.* **Q. Appl. Math.** 82 (2), 391-430.
  doi:[10.1090/qam/1672](https://doi.org/10.1090/qam/1672)
  (`HVLoss`, eqs. 50-61 and algorithms 2-4)
* Li, D., Lamoureux, M. P. & Liao, W. (2022). *Application of an
  unbalanced optimal transport distance and a mixed L1/Wasserstein
  distance to full waveform inversion.* **Geophys. J. Int.** 230 (2),
  1338-1357. doi:[10.1093/gji/ggac119](https://doi.org/10.1093/gji/ggac119)
  (`UnbalancedSinkhornLoss`, `MixedL1WassersteinLoss`)
* Métivier, L., Brossier, R., Mérigot, Q., Oudet, E. & Virieux, J. (2016).
  *Measuring the misfit between seismograms using an optimal transport
  distance: application to full waveform inversion.*  Geophys. J. Int.
  205 (1), 345-377.  doi:[10.1093/gji/ggw014](https://doi.org/10.1093/gji/ggw014)
  (`KantorovichRubinsteinLoss`, eqs. 12-17 and 32; related work for
  `Wasserstein1Loss`, which is the trace-by-trace 1-D closed form)
* Métivier, L., Allain, A., Brossier, R., Mérigot, Q., Oudet, E. & Virieux,
  J. (2018). *Optimal transport for mitigating cycle skipping in
  full-waveform inversion: A graph-space transform approach.*  **Geophysics**
  83 (5), R515-R540.
  doi:[10.1190/geo2017-0807.1](https://doi.org/10.1190/geo2017-0807.1)
* Neumann, M. & Yang, Y. (2026). *HV metric for time-domain full-waveform
  inversion.* **Res. Math. Sci.** 13, 73.
  doi:[10.1007/s40687-026-00653-8](https://doi.org/10.1007/s40687-026-00653-8)
  (`HVLoss`, eqs. 7 and 13)
* Qiu, L. (2021). *Analysis of seismic inversion with optimal
  transportation and softplus encoding.* **Inverse Problems** 37 (9),
  095004. doi:[10.1088/1361-6420/ac1511](https://doi.org/10.1088/1361-6420/ac1511)
  (`positive="softplus"`, eqs. 43-44)
* Yang, Y., Engquist, B., Sun, J. & Hamfeldt, B. F. (2018). *Application of
  optimal transport and the quadratic Wasserstein metric to full-waveform
  inversion.*  **Geophysics** 83 (1), R43-R62.
  doi:[10.1190/geo2016-0663.1](https://doi.org/10.1190/geo2016-0663.1)
* Zeng, Z., Neumann, M. & Yang, Y. (2025). *Robust frequency domain
  full-waveform inversion via HV-geometry.* **IEEE Trans. Comput.
  Imaging** 11, 1271-1282.
  doi:[10.1109/TCI.2025.3608969](https://doi.org/10.1109/TCI.2025.3608969)
  (`FrequencyHVLoss`, section II-F)
* Zhou, D., Chen, J., Wu, H., Yang, D. & Qiu, L. (2023). *The
  Wasserstein-Fisher-Rao metric for waveform based earthquake location.*
  **J. Comput. Math.** 41 (3), 437-457.
  doi:[10.4208/jcm.2109-m2021-0045](https://doi.org/10.4208/jcm.2109-m2021-0045)
  (`UnbalancedSinkhornLoss(cost="wfr")`)

## I. Extended / wavefield-coupled (listed, NOT implemented)

These objectives couple the misfit with the forward problem itself
(extended-image volumes, wavefield reconstruction, …) and therefore do
not fit a pure `loss(syn, obs)` interface.  They are listed for
completeness:

* Symes, W. W. & Carazzone, J. J. (1991). *Velocity inversion by
  differential semblance optimization.*  **Geophysics** 56 (5), 654-663.
  doi:[10.1190/1.1443082](https://doi.org/10.1190/1.1443082)
* van Leeuwen, T. & Herrmann, F. J. (2013). *Mitigating local minima in
  full-waveform inversion by expanding the search space.*  Geophys. J.
  Int. 195 (1), 661-667.
  doi:[10.1093/gji/ggt258](https://doi.org/10.1093/gji/ggt258)
* Chauris, H. & Plessix, R.-E. (2012). *Investigating the differential
  waveform inversion.*  74th EAGE Conference & Exhibition.
  doi:[10.3997/2214-4609.20149790](https://doi.org/10.3997/2214-4609.20149790)

## J. Further references cited on the loss pages

* Aravkin, A. Y., Burke, J. V. & Friedlander, M. P. (2013). *Variational
  properties of value functions.* **SIAM J. Optim.** 23 (3), 1689-1717.
  doi:[10.1137/120899157](https://doi.org/10.1137/120899157)
* Black, M. J. & Anandan, P. (1996). *The robust estimation of multiple
  motions: parametric and piecewise-smooth flow fields.*  CVIU 63 (1),
  75-104.  doi:[10.1006/cviu.1996.0006](https://doi.org/10.1006/cviu.1996.0006)
* Blondel, M., Mensch, A. & Vert, J.-P. (2021). *Differentiable divergences
  between time series.* **AISTATS**, PMLR 130.
  [arXiv:2010.08354](https://arxiv.org/abs/2010.08354)
  (`SoftDTWLoss`: divergence, section 3; `sharp`, eqs. 14 and 15)
* Bunks, C., Saleck, F. M., Zaleski, S. & Chavent, G. (1995).
  *Multiscale seismic waveform inversion.* **Geophysics** 60 (5),
  1457-1473.
  doi:[10.1190/1.1443880](https://doi.org/10.1190/1.1443880)
* Chen, F., Peter, D. & Ravasi, M. (2022). *Cycle-skipping mitigation
  using misfit measurements based on differentiable dynamic time
  warping.* **Geophysics** 87 (4), R325-R335.
  doi:[10.1190/geo2021-0598.1](https://doi.org/10.1190/geo2021-0598.1)
  (arXiv:[2109.04402](https://arxiv.org/abs/2109.04402))
* Chi, B., Dong, L. & Liu, Y. (2014). *Full waveform inversion method using
  envelope objective function without low frequency data.*
  **J. Appl. Geophys.** 109, 36-46.
  doi:[10.1016/j.jappgeo.2014.07.010](https://doi.org/10.1016/j.jappgeo.2014.07.010)
* Combettes, P. L. & Pesquet, J.-C. (2011). *Proximal splitting methods in
  signal processing.*  In *Fixed-Point Algorithms for Inverse Problems in
  Science and Engineering*, Springer, 185-212.
  doi:[10.1007/978-1-4419-9569-8_10](https://doi.org/10.1007/978-1-4419-9569-8_10)
  (not in the reference library)
* Cuturi, M. & Blondel, M. (2017). *Soft-DTW: a differentiable loss
  function for time-series.* **ICML**, PMLR 70, 894-903.
  arXiv:[1703.01541](https://arxiv.org/abs/1703.01541)
* Endres, D. M. & Schindelin, J. E. (2003). *A new metric for
  probability distributions.* **IEEE Trans. Inf. Theory** 49 (7),
  1858-1860.
  doi:[10.1109/TIT.2003.813506](https://doi.org/10.1109/TIT.2003.813506)
* Feydy, J., Séjourné, T., Vialard, F.-X., Amari, S., Trouvé, A. &
  Peyré, G. (2019). *Interpolating between optimal transport and MMD
  using Sinkhorn divergences.* **AISTATS**, PMLR 89, 2681-2690.
  arXiv:[1810.08278](https://arxiv.org/abs/1810.08278)
* Fletcher, R. & Reeves, C. M. (1964). *Function minimization by conjugate
  gradients.* **The Computer Journal** 7 (2), 149-154.
  doi:[10.1093/comjnl/7.2.149](https://doi.org/10.1093/comjnl/7.2.149)
  (not in the reference library)
* Fomel, S. (2007). *Shaping regularization in geophysical-estimation
  problems.* **Geophysics** 72 (2), R29-R36.
  doi:[10.1190/1.2433716](https://doi.org/10.1190/1.2433716)
  (not in the reference library)
* Gao, Y., Tilmann, F. & Rietbrock, A. (2023). *A review of misfit functions
  for adjoint full waveform inversion in seismology.* **Geophys. J. Int.**
  235 (3), 2794-2827.
  doi:[10.1093/gji/ggad372](https://doi.org/10.1093/gji/ggad372)
* Guasch, L., Warner, M. & Ravaut, C. (2019). *Adaptive waveform
  inversion: Practice.* **Geophysics** 84 (3), R447-R461.
  doi:[10.1190/geo2018-0377.1](https://doi.org/10.1190/geo2018-0377.1)
* He, L., Song, C. & Liu, C. (2026). *SSIM-FWI: Full-waveform inversion based
  on multiscale structural similarity index measure.*  Geophysics 91 (5),
  R225-R243.
  doi:[10.1190/GEO-2025-0477](https://doi.org/10.1190/GEO-2025-0477)
* Izzatullah, M. & Alkhalifah, T. (2022). *ω-FWI: Robust full-waveform
  inversion with Fourier-based metric.* arXiv:[2205.09234](https://arxiv.org/abs/2205.09234)
  (`FrequencyDomainL2Loss(alpha=...)`)
* Jonker, R. & Volgenant, A. (1987). *A shortest augmenting path
  algorithm for dense and sparse linear assignment problems.*
  **Computing** 38 (4), 325-340.
  doi:[10.1007/BF02278710](https://doi.org/10.1007/BF02278710)
* Kristeková, M., Kristek, J., Moczo, P. & Day, S. M. (2006). *Misfit
  criteria for quantitative comparison of seismograms.* **Bull. Seismol.
  Soc. Am.** 96 (5), 1836-1850.
  doi:[10.1785/0120060012](https://doi.org/10.1785/0120060012)
* Kristeková, M., Kristek, J. & Moczo, P. (2009). *Time-frequency misfit
  and goodness-of-fit criteria for quantitative comparison of time
  signals.* **Geophys. J. Int.** 178 (2), 813-825.
  doi:[10.1111/j.1365-246X.2009.04177.x](https://doi.org/10.1111/j.1365-246X.2009.04177.x)
* Le Guen, V. & Thome, N. (2019). *Shape and time distortion loss for
  training deep time series forecasting models.* **NeurIPS** 32.
  [arXiv:1909.09020](https://arxiv.org/abs/1909.09020)
* Lin, J. (1991). *Divergence measures based on the Shannon entropy.*
  **IEEE Trans. Inf. Theory** 37 (1), 145-151.
  doi:[10.1109/18.61115](https://doi.org/10.1109/18.61115)
* Makhoul, J. (1980). *A fast cosine transform in one and two dimensions.*
  **IEEE Trans. Acoust. Speech Signal Process.** 28 (1), 27-34.
  doi:[10.1109/TASSP.1980.1163351](https://doi.org/10.1109/TASSP.1980.1163351)
  (not in the reference library)
* Mensch, A. & Blondel, M. (2018). *Differentiable dynamic programming
  for structured prediction and attention.* **ICML**, PMLR 80.
  [arXiv:1802.03676](https://arxiv.org/abs/1802.03676)
* Métivier, L., Brossier, R., Mérigot, Q. & Oudet, E. (2019). *A graph
  space optimal transport distance as a generalization of Lp distances:
  application to a seismic imaging inverse problem.* **Inverse
  Problems** 35 (8), 085001.
  doi:[10.1088/1361-6420/ab206f](https://doi.org/10.1088/1361-6420/ab206f)
* Miller, M. I. & Younes, L. (2001). *Group actions, homeomorphisms, and
  matching: a general framework.* **Int. J. Comput. Vis.** 41, 61-84.
  doi:[10.1023/A:1011161132514](https://doi.org/10.1023/A:1011161132514)
  (the geometry behind the HV metric)
* Schmitzer, B. (2019). *Stabilized sparse scaling algorithms for entropy
  regularized transport problems.* **SIAM J. Sci. Comput.** 41 (3),
  A1443-A1481.
  doi:[10.1137/16M1106018](https://doi.org/10.1137/16M1106018)
* Séjourné, T., Vialard, F.-X. & Peyré, G. (2022). *Faster unbalanced
  optimal transport: translation invariant Sinkhorn and 1-D Frank-Wolfe.*
  **AISTATS 2022**, PMLR 151, 4995-5021.
  arXiv:[2201.00730](https://arxiv.org/abs/2201.00730)
* Sun, B. & Alkhalifah, T. (2019a). *Adaptive traveltime inversion.*
  **Geophysics** 84 (4), U13-U29.
  doi:[10.1190/geo2018-0595.1](https://doi.org/10.1190/geo2018-0595.1)
* Symes, W. W. (2024). *Adaptive waveform inversion for transmitted wave
  data.* arXiv:[2402.17696](https://arxiv.org/abs/2402.17696)
  (`AWILoss(normalize=False)`, MSWI)
* Wang, S., Song, P., Tan, J., Xia, D., Zhao, B. & Mao, S. (2024).
  *Differentiable Traveltime Misfit for Wave-Equation Tomography.*
  85th EAGE Annual Conference & Exhibition, Oslo, Norway, Expanded
  Abstracts, 1-5.
  doi:[10.3997/2214-4609.202410170](https://doi.org/10.3997/2214-4609.202410170)
* Wang, Z., Bovik, A. C., Sheikh, H. R. & Simoncelli, E. P. (2004). *Image
  quality assessment: from error visibility to structural similarity.*
  **IEEE Trans. Image Process.** 13 (4), 600-612.
  doi:[10.1109/TIP.2003.819861](https://doi.org/10.1109/TIP.2003.819861)
* Warner, M. & Guasch, L. (2014). *Adaptive waveform inversion: Theory.*
  SEG Tech. Progr. Expanded Abstracts, pp. 1089-1093.
  doi:[10.1190/segam2014-0371.1](https://doi.org/10.1190/segam2014-0371.1)
  (not checked against this abstract)
* Yan, Y., Chen, X., Li, J., et al. (2024). *Multiparameter
  shallow-seismic waveform inversion based on the Jensen-Shannon
  divergence.* **Geophys. J. Int.** 238 (1), 132-155.
  doi:[10.1093/gji/ggae143](https://doi.org/10.1093/gji/ggae143)
* Yuan, Y. O., Bozdağ, E., Ciardelli, C., Gao, F. & Simons, F. J. (2020).
  *The exponentiated phase measurement, and objective-function
  hybridization for adjoint waveform tomography.* **Geophys. J. Int.**
  221 (2), 1145-1164.
  doi:[10.1093/gji/ggaa063](https://doi.org/10.1093/gji/ggaa063)
