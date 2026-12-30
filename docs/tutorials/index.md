---
title: Tutorials
template: tutorial-part.html
share: share.jpg
description: >-
  Learn seismic wave-equation modelling, gradients, full-waveform inversion and
  imaging with sweep and sweepx, one short tutorial at a time.
# Parts not yet published; tutorial_cards drops a part once its page is in the nav.
roadmap:
  - part_no: 2
    title: Spectral-element modelling
    text: >-
      meshes and time steps, sources and receivers, topography, the seafloor,
      attenuation, 3-D, and a check against SPECFEM2D
  - part_no: 3
    title: More wave equations
    text: elastic, anisotropic, attenuating, curvilinear and 3-D finite differences
  - part_no: 4
    title: Gradients
    text: "`backward()`, sensitivity kernels, the adjoint state and checking it"
  - part_no: 5
    title: FWI basics
    text: step sizes, cycle skipping, multiscale, optimizers and misfit functions
  - part_no: 6
    title: Spectral-element inversion
    text: gradients and memory, FWI, illumination compensation and local windows
  - part_no: 7
    title: YAML workflows and SEG-Y
    text: "`sweepx.tasks` for modelling, FWI and multiscale; SEG-Y and its headers"
  - part_no: 8
    title: Advanced FWI
    text: multiparameter, elastic and anisotropic FWI, frequency selection and neural parameterizations
  - part_no: 9
    title: Imaging
    text: Born modelling, RTM, LSRTM and angle gathers
  - part_no: 10
    title: Large-scale computing
    text: memory, checkpointing, boundary saving and many GPUs
  - part_no: 11
    title: More methods and equations
    text: DAS, poroelasticity, symbolic PDEs, Hessian-vector products and your own equations
hide:
  - toc
---

# Tutorials

<p class="tut-lede">Wave-equation modelling and inversion with sweep and
sweepx, one idea at a time. Each tutorial covers a single topic with a short
script you can copy and run, and the figures it makes.</p>

<ul class="tut-meta tut-meta--index">
  <li>Start here: <a href="forward-modelling/">Tutorial 1</a></li>
  <li>Tested on sweep-solver 0.3.8 · sweepx 0.4.3</li>
  <li>Parts 1–4 mostly run on a laptop CPU; a CUDA GPU from Part 5 on</li>
  <li><a href="../zh/" lang="zh" hreflang="zh">中文版：公众号「sweepx 入门」</a></li>
</ul>

<!-- tutorial-parts -->

## Coming next { #coming-next }

Each part is published all at once, a few weeks after the previous one.

<!-- tutorial-roadmap -->
