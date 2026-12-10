# Paper figures

Each page reproduces figures of one paper, or of a few papers on related misfits,
with the losses of `sweepx.loss`.  The figures are computed here; where a paper
leaves a setting out, the page says what was used instead, and where a figure is
computed in place of the paper's or differs from it, the page says so.  The last
column gives the run time of the whole page on a CPU.

| Page | Paper and figures | Loss | Needs |
|---|---|---|---|
| [Penalty and influence functions of robust misfits](robust_brossier2010_aravkin2011.ipynb) | Brossier et al. 2010, Figure 1; Aravkin et al. 2011, Figure 1; Ha et al. 2009, Figure 1; Guitton & Symes 2003, Figure 1; Charbonnier et al. 1997, Table I | [L2](../losses/l2.md), [L1](../losses/l1.md), [Huber, pseudo-Huber](../losses/huber.md), [Hybrid L1/L2](../losses/hybrid_l1l2.md), [Cauchy, Geman–McClure](../losses/robust.md), [Student-t](../losses/student_t.md) | CPU, about ten seconds |
| [Velocity-stack inversion with spikes: least squares and Huber](huber_guitton2003.ipynb) | Guitton & Symes 2003, Figures 2, 3, 4 and 6 | [Huber](../losses/huber.md), [L2](../losses/l2.md) | CPU, about 20 seconds |
| [Picked shift and weighted correlation norms with unequal source spectra](traveltime_vanleeuwen2010.ipynb) | van Leeuwen & Mulder 2010, Figures 1 to 4 (without panels d of Figures 1 to 3) | [Cross-correlation traveltime](../losses/traveltime.md), [Weighted correlation norm](../losses/weighted_correlation.md) | CPU, about ten seconds |
| [Local traveltime differences](local_traveltime_hu2020.ipynb) | Hu et al. 2020, Figures 1 to 6 (5 in part) | [Local traveltime](../losses/local_traveltime.md) | CPU, about ten seconds |
| [Shaping-regularised local similarity](local_similarity_fomel2007.ipynb) | Fomel 2007, eqs. 8-13 (no figure reproduced; two synthetic traces) | [Local similarity](../losses/local_similarity.md) (compared with [L2](../losses/l2.md)) | CPU, about 20 seconds |
| [Source-independent correlation with a wrong wavelet](source_independent_song2025.ipynb) | Song et al. 2025, eq. 4 (no figure reproduced; a gather modelled with a wrong wavelet) | [Source-independent correlation](../losses/source_independent.md) (compared with [L2](../losses/l2.md), [global correlation](../losses/correlation.md)) | CPU, about ten seconds |
| [Envelopes of seismic traces and their low frequencies](envelope_wu2014.ipynb) | Wu et al. 2014, Figures 1, 2 and 6 | [Envelope](../losses/envelope.md) (compared with [L2](../losses/l2.md)) | CPU, about 30 seconds |
| [Instantaneous phase and envelope misfits](inst_phase_bozdag2011.ipynb) | Bozdağ et al. 2011, Figures 1 and 5 (5 with a synthetic pair, in part) | [Instantaneous phase](../losses/inst_phase.md), [Envelope](../losses/envelope.md) (compared with [Cross-correlation traveltime](../losses/traveltime.md), [L2](../losses/l2.md)) | CPU, about ten seconds |
| [Exponentiated and instantaneous phase](exponentiated_phase_yuan2020.ipynb) | Yuan et al. 2020, Figures 2, 4, 5 and A2(d-II) (2 and A2(d-II) with synthetic traces, 2 without panel (b-I) and the multitaper panels, 5 without panels c and d) | [Exponentiated phase](../losses/exponentiated_phase.md), [Instantaneous phase](../losses/inst_phase.md), [Cross-correlation traveltime](../losses/traveltime.md) | CPU, about ten seconds |
| [Weighted phase difference in the time-frequency plane](tf_phase_fichtner2008.ipynb) | Fichtner et al. 2008, Figures 1 and 2; test signals of Kristeková et al. 2006 with the Gabor transform (their Figures 3 and 4 not reproduced) | [Time-frequency phase](../losses/tf_phase.md) | CPU, about ten seconds |
| [Max-pooling envelope of shifted wavelets](max_pool_envelope_mu2026.ipynb) | Mu et al. 2026, Figures 1, 3, 4 and 5 | [Max-pooling envelope](../losses/max_pool_envelope.md) (compared with [L2](../losses/l2.md) and the Hilbert envelope) | CPU, a few seconds |
| [Adjoint source and gradient of the frequency-domain L2 misfit](frequency_l2_pratt1998.ipynb) | Pratt et al. 1998, Figures 3(e, f) and 4, with a sketch of the model and acquisition | [Frequency- and Laplace-domain misfits](../losses/frequency.md) | CPU, about ten seconds |
| [Laplace-domain transforms and logarithmic misfits](laplace_shin2008_2009.ipynb) | Shin & Cha 2008, Figures 1, 4 (without the curve for s = 0.166) and 5d (input data); Shin & Cha 2009, Figures 1 and 2 | [Frequency- and Laplace-domain misfits](../losses/frequency.md) | CPU, about 2 minutes |
| [Frequency-weighted L2 misfit of a shifted wavelet](frequency_weight_izzatullah2022.ipynb) | Izzatullah & Alkhalifah 2022, Figure 1 (not matched) | [Frequency- and Laplace-domain misfits](../losses/frequency.md) | CPU, a few seconds |
| [Normalised integration method](nim_donno2013.ipynb) | Donno et al. 2013, Figures 1 and 2 | [NIM](../losses/nim.md) (compared with [L2](../losses/l2.md)) | CPU, about 80 seconds |
| [Single source-receiver gradients of FWI and AWI](awi_guasch2019.ipynb) | Guasch et al. 2019, Figure 12 | [AWI](../losses/awi.md) (compared with [L2](../losses/l2.md)) | CPU, about 20 seconds |
| [AWI and MSWI for a shifted wavelet](mswi_symes2024.ipynb) | Symes 2024, Proposition 4 (no figure reproduced) | [AWI](../losses/awi.md) | CPU, about ten seconds |
| [Stereo optimal transport of the matching filter](otmf_stereo_sun2019.ipynb) | Sun & Alkhalifah 2019c, eqs. 6-7 (no figure reproduced; a synthetic reflection) | [OTMF](../losses/otmf.md) | CPU, about ten seconds |
| [OTMF and AWI for shifted, scaled and polarity-reversed wavelets](otmf_sun2019.ipynb) | Sun & Alkhalifah 2019b, Figures 2 to 8 (2 without the panels of w'(t); 5 to 8 with the traces at iterations 0, 30 and 300 only) | [OTMF](../losses/otmf.md), [AWI](../losses/awi.md) (compared with [L2](../losses/l2.md), [Deconvolution](../losses/deconvolution.md), [2-Wasserstein](../losses/w2.md)) | CPU, about ten seconds |
| [Adjoint sources, kernels and gradients of the deconvolution-based misfit](deconvolution_luo2011.ipynb) | Luo & Sava 2011, Figures 1 to 3 | [Deconvolution](../losses/deconvolution.md) (compared with [L2](../losses/l2.md)) | CPU, about 80 seconds |
| [Deconvolution of exponentially damped data](damped_deconvolution_choi2018.ipynb) | Choi & Alkhalifah 2018, Figure 1; Figures 3 and 7 computed in place of, with the direct wave in a homogeneous medium | [Damped deconvolution](../losses/damped_deconvolution.md) (compared with [L2](../losses/l2.md)) | CPU, about ten seconds |
| [Adaptive matching filter misfit of a shifted and scaled signal](amf_zhu2016.ipynb) | Zhu & Fomel 2016, Figures 3 and 4 | [Adaptive matching filter](../losses/amf.md) (compared with [L2](../losses/l2.md)) | CPU, about 80 seconds |
| [Quadratic Wasserstein distance of shifted signals](w2_engquist2014_yang2018.ipynb) | Engquist & Froese 2014, Figures 1.1 and 4.3 (4.3 in part); Yang et al. 2018, Figures 4 and 5; Qiu 2021, softplus encoding (no figure reproduced) | [2-Wasserstein](../losses/w2.md) (compared with [L2](../losses/l2.md)) | CPU, about ten seconds |
| [W2 and L2 misfits of a density with piecewise-constant noise](w2_engquist2016.ipynb) | Engquist, Froese & Yang 2016, Figures 2 and 3 | [2-Wasserstein](../losses/w2.md) (compared with [L2](../losses/l2.md)) | CPU, about ten seconds |
| [Sinkhorn divergence: gap to W2 and entropic bias](sinkhorn_cuturi2013_feydy2019.ipynb) | Cuturi 2013, Figure 3 (computed in place of, not reproduced); Feydy et al. 2019, Figure 1 (computed in place of, not reproduced) | [Sinkhorn divergence](../losses/sinkhorn.md) (compared with [2-Wasserstein](../losses/w2.md)) | CPU, about 20 seconds |
| [Optimal transport misfits of shifted signals](gsot_metivier2018_2019.ipynb) | Métivier et al. 2018, Figures 2 and 3; Métivier et al. 2019, Figures 1 to 3 and 6 to 8 | [Graph-space OT](../losses/gsot.md), [2-Wasserstein](../losses/w2.md), [1-Wasserstein](../losses/w1.md) (compared with [L2](../losses/l2.md)) | CPU, about 30 seconds |
| [Bounded Kantorovich-Rubinstein norm of cross-well gathers](kr_metivier2016.ipynb) | Métivier et al. 2016, Figures 2 to 6 (data from the exact 2-D Green's function) | [Bounded KR norm](../losses/kr.md) (compared with [L2](../losses/l2.md)) | CPU, about 3 minutes |
| [HV metric: shifted wavelets and constant-velocity spectra](hv_neumann2026_zeng2025.ipynb) | Neumann & Yang 2026, Figure 2; Zeng et al. 2025, Figures 1 and 3 (coarser sampling; data from the 2-D Green's function) | [HV metric](../losses/hv.md) (compared with [L2](../losses/l2.md)) | CPU, about 15 minutes |
| [Soft-DTW misfit maps and warping paths](soft_dtw_chen2022.ipynb) | Chen et al. 2022, Figures 2 to 8 (5 and 6 for λ = 0, 9 and 99; Figures 10, 12 and 14 replaced by the adjoint sources of one event); Cuturi & Blondel 2017, algorithms 1 and 2 | [Soft-DTW](../losses/soft_dtw.md), [L2](../losses/l2.md) | CPU, about 4 minutes, about 5 GB of memory |
| [Interpolating two time series with soft-DTW, sharp soft-DTW and their divergences](sharp_soft_dtw_blondel2021.ipynb) | Blondel et al. 2021, Figure 4 | [Soft-DTW](../losses/soft_dtw.md) (`sharp`, `divergence`) | CPU, about 11 minutes; downloads 0.8 MB of the UCR archive |
| [Dynamic warping shifts and traveltime misfit](dynamic_warping_hale2013_ma2013.ipynb) | Hale 2013, Figures 1 to 5; Ma & Hale 2013, Figures 1 and 2 | [Dynamic-warping traveltime](../losses/dynamic_warping.md) (compared with [Local traveltime](../losses/local_traveltime.md)) | CPU, about ten seconds |
| [Multiscale SSIM: shift test and local statistics](ssim_he2026.ipynb) | He et al. 2026, Figures 1, 4 (local statistics for σ_w = 0.5 and 2 only) and 5 | [Multiscale SSIM](../losses/ssim.md) (compared with [L2](../losses/l2.md), [Envelope](../losses/envelope.md), [1-Wasserstein](../losses/w1.md)) | CPU, about 20 seconds |

To run a page:

```bash
pip install sweepx jupyterlab
cd docs/loss/examples
jupyter lab
```
