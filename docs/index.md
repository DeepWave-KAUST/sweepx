---
seo_title: "sweepx: differentiable seismic wave-equation modelling and FWI on GPUs"
description: sweepx is an open-source Python toolkit for seismic wave-equation modelling, full-waveform inversion (FWI) and imaging on GPUs, built on the differentiable sweep-solver engine. Install with pip install sweepx.
template: home.html
hide:
  - navigation
  - toc
---

<section class="sweep-features-3">
  <a class="sweep-features-3__card" href="solver/">
    <div class="sweep-features-3__tag">PACKAGE · import sweep</div>
    <h3 class="sweep-features-3__title">sweep-solver</h3>
    <p class="sweep-features-3__desc">
      The differentiable wave-equation <strong>engine</strong>. Nine equation
      families — acoustic, elastic, VTI, TTI, VRZ, SEM — on torch / JAX / native-CUDA
      backends, with FWI, LSRTM and RTM building blocks.
    </p>
    <span class="sweep-features-3__link">Open the solver docs <span aria-hidden="true">→</span></span>
  </a>
  <a class="sweep-features-3__card" href="agent/">
    <div class="sweep-features-3__tag">PACKAGE · import sweepx.agent</div>
    <h3 class="sweep-features-3__title">sweepx.agent</h3>
    <p class="sweep-features-3__desc">
      The natural-language <strong>control layer</strong>. Say what you want and a
      <em>local</em> LLM (Ollama / vLLM) turns it into a validated <code>sweep</code>
      run — forward modelling, benchmark models, plots.
    </p>
    <span class="sweep-features-3__link">Open the agent docs <span aria-hidden="true">→</span></span>
  </a>
  <a class="sweep-features-3__card" href="sweepx/">
    <div class="sweep-features-3__tag">TOOLKIT · import sweepx</div>
    <h3 class="sweep-features-3__title">…and the toolkit</h3>
    <p class="sweep-features-3__desc">
      <code>sweepx.tasks</code> (production FWI/LSRTM runner),
      <code>sweepx.loss</code>, <code>sweepx.io</code>, <code>sweepx.nn</code> and
      <code>sweepx.opt</code>, all in the one <code>sweepx</code> package; tomography follows.
    </p>
    <span class="sweep-features-3__link">Open the toolkit docs <span aria-hidden="true">→</span></span>
  </a>
</section>

<!-- What's new: six cards, rotate on release. See docs-template/README.md. -->
<section class="sweep-new">
<div class="sweep-new__eyebrow">WHAT'S NEW</div>
<h2 class="sweep-new__title">Recently shipped.</h2>
<p class="sweep-new__lede">The latest user-visible additions across the stack. The badge says where each one lives: a released version you get from <code>pip install</code>, or <span class="sweep-new__badge sweep-new__badge--dev">dev</span> for what is merged but not yet on PyPI — these docs are built from the development branch.</p>
<div class="sweep-new__grid">
  <a class="sweep-new__card" href="solver/dev/host_core/">
    <div class="sweep-new__hd"><span class="sweep-new__badge">v0.3.7</span><span class="sweep-new__date">2026-12</span></div>
    <div class="sweep-new__name"><code>impl='c'</code> on the CPU</div>
    <div class="sweep-new__desc">The CUDA core's kernels, compiled a second time by g++ with OpenMP: the same drivers, boundary saving and checkpointing, on a CPU device. The Linux wheel ships this host core prebuilt, so <code>impl='auto'</code> takes it with no compiler, 1.2–18× faster than eager at 8–28 threads.</div>
  </a>

  <a class="sweep-new__card" href="solver/getting-started/installation/#macos-apple-silicon">
    <div class="sweep-new__hd"><span class="sweep-new__badge">v0.3.7</span><span class="sweep-new__date">2026-12</span></div>
    <div class="sweep-new__name">Runs on Apple silicon</div>
    <div class="sweep-new__desc">On a Mac, sweep runs on the Apple GPU (MPS) or the CPU through the eager backend. MPS has no float64, and 0.3.6 cast to it while building an equation; that setup work now runs on the CPU. On an M3 Max, 42 of the 62 example notebooks run to the end.</div>
  </a>

  <a class="sweep-new__card" href="solver/notebooks/sensitivity/46_hessian_vector_product/">
    <div class="sweep-new__hd"><span class="sweep-new__badge">v0.3.7</span><span class="sweep-new__date">2026-12</span></div>
    <div class="sweep-new__name">Hessian-vector products</div>
    <div class="sweep-new__desc"><code>sweep.autodiff</code> gives Jacobian-, Gauss-Newton- and Hessian-vector products of any propagator and loss in one call: the exact forward-mode route where there is one, a difference of two gradients elsewhere, <code>impl='c'</code> included. <code>hessian_vector_products</code> runs K directions in one pass.</div>
  </a>

  <a class="sweep-new__card" href="solver/user-guide/parallel/#the-eager-propagator">
    <div class="sweep-new__hd"><span class="sweep-new__badge">v0.3.7</span><span class="sweep-new__date">2026-12</span></div>
    <div class="sweep-new__name">Domain decomposition by autograd</div>
    <div class="sweep-new__desc"><code>ModelParallel</code> splits an <code>impl='eager'</code> propagator into one tile per GPU — x strips in 2-D, x/y tiles in 3-D — and swaps halos through a differentiable NCCL exchange, so <code>loss.backward()</code> gives the full model and wavelet gradients. Any equation whose step is local in x runs with no DD code of its own.</div>
  </a>

  <a class="sweep-new__card" href="solver/notebooks/wavefields/86_wavefield_off_grid_locations/">
    <div class="sweep-new__hd"><span class="sweep-new__badge">v0.3.7</span><span class="sweep-new__date">2026-12</span></div>
    <div class="sweep-new__name">Sources and receivers between grid points</div>
    <div class="sweep-new__desc"><code>location_interp='linear'</code> or <code>'hicks'</code> takes fractional grid indices and spreads each point over its neighbours (Hicks, 2002), on eager and <code>impl='c'</code>, in every memory mode. Off-grid receivers matched the analytic solution to 1 % at 15 Hz, against 14 % rounded to the grid.</div>
  </a>

  <a class="sweep-new__card" href="solver/examples/from-scratch/">
    <div class="sweep-new__hd"><span class="sweep-new__badge">v0.3.7</span><span class="sweep-new__date">2026-12</span></div>
    <div class="sweep-new__name">FWI from scratch</div>
    <div class="sweep-new__desc">Eight notebooks build an acoustic finite-difference modeller and FWI in plain PyTorch, one step at a time: stencils, time stepping and stability, absorbing boundaries, autograd gradients, a hand-written adjoint, Marmousi, and at the end the same problem in a few lines of <code>sweep</code>.</div>
  </a>

</div>
</section>

<!-- Roadmap: release history (left) and work in progress (right).
     Update both columns at each release. Only list engineering work here;
     unpublished research methods stay off until their preprint is out. -->
<section class="sweep-road">
<div class="sweep-new__eyebrow">ROADMAP</div>
<h2 class="sweep-new__title">Released, and coming next.</h2>
<div class="sweep-road__grid">
  <div class="sweep-road__col">
    <div class="sweep-road__hd">Released</div>
    <ol class="sweep-road__line">
      <li><span class="sweep-road__date">Dec 2026</span><div><div class="sweep-road__what">Symbolic PDEs, CPU core, Apple silicon, MCP agent</div><div class="sweep-road__vers"><span class="sweep-road__v sweep-road__v--solver">solver 0.3.7</span> <span class="sweep-road__sep">·</span> <span class="sweep-road__v sweep-road__v--sweepx">sweepx 0.4.2</span></div></div></li>
      <li><span class="sweep-road__date">Oct 2026</span><div><div class="sweep-road__what">Spectral elements, poroelastic waves, elastic Born</div><div class="sweep-road__vers"><span class="sweep-road__v sweep-road__v--solver">solver 0.3.6</span> <span class="sweep-road__sep">·</span> <span class="sweep-road__v sweep-road__v--sweepx">sweepx 0.4.1</span></div></div></li>
      <li><span class="sweep-road__date">Oct 2026</span><div><div class="sweep-road__what">One toolkit package and <code>sweepx.opt</code></div><div class="sweep-road__vers"><span class="sweep-road__v sweep-road__v--sweepx">sweepx 0.4.0</span></div></div></li>
      <li><span class="sweep-road__date">Oct 2026</span><div><div class="sweep-road__what">Velocity gradient for RWI</div><div class="sweep-road__vers"><span class="sweep-road__v sweep-road__v--solver">solver 0.3.5</span></div></div></li>
      <li><span class="sweep-road__date">Oct 2026</span><div><div class="sweep-road__what">Visco-elastic waves with Qp and Qs</div><div class="sweep-road__vers"><span class="sweep-road__v sweep-road__v--solver">solver 0.3.3</span> <span class="sweep-road__sep">·</span> <span class="sweep-road__v sweep-road__v--sweepx">sweepx 0.3.3</span></div></div></li>
      <li><span class="sweep-road__date">Sep 2026</span><div><div class="sweep-road__what">Prebuilt CUDA cores</div><div class="sweep-road__vers"><span class="sweep-road__v sweep-road__v--solver">solver 0.3.0</span> <span class="sweep-road__sep">·</span> <span class="sweep-road__v sweep-road__v--sweepx">sweepx 0.3.0</span></div></div></li>
      <li><span class="sweep-road__date">Aug 2026</span><div><div class="sweep-road__what">Multi-GPU domain decomposition</div><div class="sweep-road__vers"><span class="sweep-road__v sweep-road__v--solver">solver 0.2.0</span> <span class="sweep-road__sep">·</span> <span class="sweep-road__v sweep-road__v--sweepx">sweepx 0.2.0</span></div></div></li>
      <li><span class="sweep-road__date">Jul 2026</span><div><div class="sweep-road__what">First release</div><div class="sweep-road__vers"><span class="sweep-road__v sweep-road__v--solver">solver 0.1.0</span> <span class="sweep-road__sep">·</span> <span class="sweep-road__v sweep-road__v--sweepx">sweepx 0.1.0</span></div></div></li>
    </ol>
    <div class="sweep-road__more">Release notes <a href="https://github.com/DeepWave-KAUST/sweep/releases" target="_blank" rel="noopener">sweep-solver</a> <a href="https://github.com/DeepWave-KAUST/sweepx/releases" target="_blank" rel="noopener">sweepx</a></div>
  </div>
  <div class="sweep-road__col">
    <div class="sweep-road__hd">In the works</div>
    <div class="sweep-road__group sweep-road__group--merged">
      <div class="sweep-road__gh"><span class="sweep-road__dot"></span>Next release<span class="sweep-road__n">1</span></div>
      <ul class="sweep-road__todo">
        <li><div class="sweep-road__name">Loss functions checked against their papers</div><div class="sweep-road__desc">Merged into sweepx; ships with the next release.</div></li>
      </ul>
    </div>
    <div class="sweep-road__group sweep-road__group--wip">
      <div class="sweep-road__gh"><span class="sweep-road__dot"></span>In progress<span class="sweep-road__n">5</span></div>
      <ul class="sweep-road__todo">
        <li><div class="sweep-road__name">Whole-Earth wave propagation</div><div class="sweep-road__desc">Cubed-sphere spectral elements with adjoints, checked against SPECFEM3D_GLOBE.</div></li>
        <li><div class="sweep-road__name">Graded spectral-element meshes</div><div class="sweep-road__desc">Doubling layers that coarsen the mesh with depth.</div></li>
        <li><div class="sweep-road__name">SPECFEM2D examples as they are</div><div class="sweep-road__desc"><code>PropSEM.from_mesh</code> reads the mesh; traces match to round-off.</div></li>
        <li><div class="sweep-road__name">Check a task before it runs</div><div class="sweep-road__desc"><code>sweepx tasks validate</code> with the exact stability limit.</div></li>
        <li><div class="sweep-road__name">Windows builds of the CUDA core</div></li>
      </ul>
    </div>
    <div class="sweep-road__group sweep-road__group--plan">
      <div class="sweep-road__gh"><span class="sweep-road__dot"></span>Planned<span class="sweep-road__n">2</span></div>
      <ul class="sweep-road__todo">
        <li><div class="sweep-road__name"><code>sweepx.tomo</code></div><div class="sweep-road__desc">Eikonal traveltime tomography with SIRT and FATT.</div></li>
        <li><div class="sweep-road__name">FWI methods library and benchmark</div></li>
      </ul>
    </div>
  </div>
</div>
</section>

<!-- Feedback banner: the one entry point on the home page to the Feedback tab. -->
<section class="sweep-ask-wrap">
<a class="sweep-ask" href="feedback/">
  <span class="sweep-ask__text"><strong>Missing an equation or a feature?</strong> Tell us what you need, anonymously and with no sign-in.</span>
  <span class="sweep-ask__link">Leave a request <span aria-hidden="true">→</span></span>
</a>
</section>

<section class="sweep-onefile" markdown>
<div class="sweep-onefile__inner" markdown>
<div class="sweep-onefile__eyebrow">ONE INSTALL · TWO PACKAGES</div>
<h2 class="sweep-onefile__title">One install.<br><span class="sweep-onefile__dim">Then <code>import sweep</code>.</span></h2>
<p class="sweep-onefile__lede"><code>sweepx</code> is the toolkit — the task runner, the agent and the libraries they use — and it pulls in the engine, <code>sweep-solver</code>, as a dependency. Install <code>sweepx</code>; <strong>import the engine as <code>sweep</code></strong> (same pattern as <code>scikit-learn</code> → <code>sklearn</code>) and the toolkit as <code>sweepx.&lt;module&gt;</code>.</p>

```python
# one install — the engine and the whole toolkit:
#     pip install sweepx

import sweep                                       # ← sweep-solver, the engine
from sweep.propagator.torch import PropTorch       # torch / JAX / native-CUDA
from sweep.equations import Acoustic, ElasticTTI   # nine equation families

from sweepx.loss import EnvelopeLoss               # ← sweepx, the toolkit
from sweepx.tasks import load_task, TaskRunner     # YAML task runner

# …or drive it all in plain language — sweepx.agent:
#     sweep-agent chat
#     >>> load Marmousi and run a forward — show the shot gather
```

<a class="sweep-cta sweep-cta--ghost-dark" href="getting-started/">Install &amp; get started →</a>
</div>
</section>

<section class="sweep-stack">
<div class="sweep-stack__eyebrow">THE FAMILY</div>
<h2 class="sweep-stack__title">The engine, and the toolkit on top.</h2>
<p class="sweep-stack__lede">The engine is its own package, <code>sweep-solver</code>, so it installs on its own. Everything built on it ships together in <code>sweepx</code>, one module per job, layered <code>agent</code> → <code>tasks</code> → <code>io</code> / <code>loss</code> / <code>nn</code> / <code>opt</code>: a module imports only from the layers below it.</p>
<div class="sweep-stack__grid sweep-stack__grid--3">
  <div class="sweep-stack__card">
    <div class="sweep-stack__head"><span class="sweep-stack__dot" style="background:#1AA690"></span><span class="sweep-stack__role">PUBLISHED</span></div>
    <div class="sweep-stack__name">sweep-solver</div>
    <div class="sweep-stack__version">import sweep · <a href="solver/">docs</a></div>
    <div class="sweep-stack__desc">Wave-equation engine — equations, propagators, FWI/LSRTM/RTM.</div>
  </div>
  <div class="sweep-stack__card">
    <div class="sweep-stack__head"><span class="sweep-stack__dot" style="background:#1AA690"></span><span class="sweep-stack__role">IN SWEEPX</span></div>
    <div class="sweep-stack__name">sweepx.agent</div>
    <div class="sweep-stack__version">in sweepx · <a href="agent/">docs</a></div>
    <div class="sweep-stack__desc">Natural-language control via a local LLM.</div>
  </div>
  <div class="sweep-stack__card">
    <div class="sweep-stack__head"><span class="sweep-stack__dot" style="background:#1AA690"></span><span class="sweep-stack__role">IN SWEEPX</span></div>
    <div class="sweep-stack__name">sweepx.tasks</div>
    <div class="sweep-stack__version">in sweepx · <a href="tasks/">docs</a></div>
    <div class="sweep-stack__desc">Production FWI/LSRTM runner — specs, YAML, multi-GPU, IO.</div>
  </div>
  <div class="sweep-stack__card">
    <div class="sweep-stack__head"><span class="sweep-stack__dot" style="background:#1AA690"></span><span class="sweep-stack__role">IN SWEEPX</span></div>
    <div class="sweep-stack__name">sweepx.loss</div>
    <div class="sweep-stack__version">in sweepx · <a href="loss/">docs</a></div>
    <div class="sweep-stack__desc">Misfit / loss functions for inversion.</div>
  </div>
  <div class="sweep-stack__card">
    <div class="sweep-stack__head"><span class="sweep-stack__dot" style="background:#1AA690"></span><span class="sweep-stack__role">IN SWEEPX</span></div>
    <div class="sweep-stack__name">sweepx.nn</div>
    <div class="sweep-stack__version">in sweepx · <a href="nn/">docs</a></div>
    <div class="sweep-stack__desc">Neural reparameterizations and priors — INR / hash / SIREN, TV, diffusion.</div>
  </div>
  <div class="sweep-stack__card">
    <div class="sweep-stack__head"><span class="sweep-stack__dot" style="background:#1AA690"></span><span class="sweep-stack__role">IN SWEEPX</span></div>
    <div class="sweep-stack__name">sweepx.io</div>
    <div class="sweep-stack__version">in sweepx · <a href="io/">docs</a></div>
    <div class="sweep-stack__desc">Seismic I/O — SEG-Y index, data plans, prefetched reads, geometry.</div>
  </div>
  <div class="sweep-stack__card">
    <div class="sweep-stack__head"><span class="sweep-stack__dot" style="background:#1AA690"></span><span class="sweep-stack__role">IN SWEEPX</span></div>
    <div class="sweep-stack__name">sweepx.opt</div>
    <div class="sweep-stack__version">in sweepx · <a href="opt/">docs</a></div>
    <div class="sweep-stack__desc">FWI optimizers — L-BFGS, truncated Newton / Gauss-Newton, Adam, Shampoo / SOAP, preconditioners, bounds.</div>
  </div>
  <div class="sweep-stack__card">
    <div class="sweep-stack__head"><span class="sweep-stack__dot sweep-stack__dot--sq" style="background:#ED8B2E"></span><span class="sweep-stack__role">COMING</span></div>
    <div class="sweep-stack__name">sweepx.tomo</div>
    <div class="sweep-stack__version">in sweepx, later</div>
    <div class="sweep-stack__desc">First-arrival traveltime tomography — eikonal + SIRT / FATT.</div>
  </div>
</div>
</section>
