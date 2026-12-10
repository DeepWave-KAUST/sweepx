# Loss functions — overview

`sweepx.loss` groups the FWI misfit literature into the following families:

| Family | Implemented |
|---|---|
| **A.  Data-domain Lp norms / robust M-estimators** | L2, L1, Huber, pseudo-Huber, hybrid L1/L2, Cauchy, Tukey, Geman–McClure, Student-t |
| **B.  Correlation / amplitude-normalised** | trace-normalised L2, global correlation (NCC), source-independent L2 (Choi–Alkhalifah) and correlation (Song) of convolved wavefields, local normalised cross-correlation, local similarity (Fomel, shaping regularisation), multiscale SSIM |
| **C.  Envelope / phase (Hilbert, Gabor)** | envelope, log-envelope ratio, instantaneous phase, combined envelope+phase, exponentiated phase, time-frequency phase, max-pooling envelope (MPBAE, MPBAEP) |
| **D.  Frequency / Laplace domain** | Pratt frequency-domain L2 (with the ω-FWI weight), Shin-Min log misfit, phase-only & amplitude-only, logarithmic Laplace-domain misfit, damped L2, phase derivative of damped data (Choi–Alkhalifah) |
| **E.  Travel-time / warping** | cross-correlation travel-time, weighted norm of the correlation (van Leeuwen–Mulder), local traveltime, soft-DTW (with the penalty of Chen et al. 2022, sharp soft-DTW and sharp divergence of Blondel et al. 2021), dynamic time warping (Sakoe–Chiba), dynamic-warping traveltime (Ma–Hale) |
| **F.  Convolution / matching-filter** | AWI (and MSWI), deconvolution-based, deconvolution of damped data, OT of the matching filter (OTMF), stereo OTMF, adaptive matching filter (AMF) |
| **G.  Normalized integration method (NIM)** | NIM / CDF L2 |
| **H.  Optimal transport and divergences** | trace-by-trace 1-D W1 (with the signed Mainini form), W2 via CDF (with separate parts and softplus encoding), Sinkhorn, unbalanced OT, Wasserstein-Fisher-Rao, mixed L1/W2, GSOT, bounded Kantorovich-Rubinstein norm on whole gathers, HV metric (time domain and complex spectra along receivers), sliced Wasserstein of linear Radon transforms (Chen–Peter), Jensen–Shannon divergence |

Each subsection on the left-hand sidebar gives the formula, the canonical
reference (with DOI) and the tests we ship.

If you came here looking for a one-page summary with every formula, see
the [**Report**](../report.md).
