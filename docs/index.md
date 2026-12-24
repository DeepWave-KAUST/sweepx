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
  <a class="sweep-new__card" href="solver/user-guide/datasets/">
    <div class="sweep-new__hd"><span class="sweep-new__badge sweep-new__badge--dev">dev</span><span class="sweep-new__date">2026-12</span></div>
    <div class="sweep-new__name">Open data sets in one line</div>
    <div class="sweep-new__desc"><code>sweep.datasets</code> gains seven: marine lines from the North Sea and the Atlantic, land vibroseis from Utah, Ontario, Indiana and Poland, and a global anisotropic model with its seismograms. Each comes with positions, a license, a citation and a header that says how the data were processed.</div>
  </a>

  <a class="sweep-new__card" href="solver/notebooks/sem/64_sem_specfem2d_input/">
    <div class="sweep-new__hd"><span class="sweep-new__badge sweep-new__badge--dev">dev</span><span class="sweep-new__date">2026-12</span></div>
    <div class="sweep-new__name">SPECFEM2D cases as they are</div>
    <div class="sweep-new__desc"><code>read_specfem2d(path).to_sweep()</code> sets a SPECFEM2D case up on its own mesh: fluids, solids, topography, SH waves, attenuation. With no absorbing layer the records are SPECFEM2D’s to round-off in float64, and autograd gives the gradients. What it cannot reproduce it refuses by name.</div>
  </a>

  <a class="sweep-new__card" href="solver/notebooks/sem/63_sem_doubling_layers/">
    <div class="sweep-new__hd"><span class="sweep-new__badge sweep-new__badge--dev">dev</span><span class="sweep-new__date">2026-12</span></div>
    <div class="sweep-new__name">Coarser elements where the rock is faster</div>
    <div class="sweep-new__desc"><code>suggest_grading(coarsen=True)</code> makes 2-D spectral elements taller and wider with the wave speed, joined by doubling bricks with no hanging nodes. The notebook’s mesh goes from 8800 elements to 3344 and its records change by 0.1&nbsp;%.</div>
  </a>

  <a class="sweep-new__card" href="solver/user-guide/proptorch-arguments/#call-arguments">
    <div class="sweep-new__hd"><span class="sweep-new__badge sweep-new__badge--dev">dev</span><span class="sweep-new__date">2026-12</span></div>
    <div class="sweep-new__name">A model per shot</div>
    <div class="sweep-new__desc">Pass models of shape <code>(nshots, *spatial)</code> and shot <code>b</code> runs in <code>model[b]</code>, with its gradient back per shot. 29 of the 34 finite-difference equations take them, in 2-D and 3-D; with <code>impl='c'</code> each record equals the single-shot run bit for bit.</div>
  </a>

  <a class="sweep-new__card" href="solver/notebooks/wavefields/104_choosing_an_equation/">
    <div class="sweep-new__hd"><span class="sweep-new__badge sweep-new__badge--dev">dev</span><span class="sweep-new__date">2026-12</span></div>
    <div class="sweep-new__name">Find the equation you need</div>
    <div class="sweep-new__desc"><code>sweep find physics=elastic symmetry=tti ndim=3</code> lists the finite-difference and spectral-element classes that meet the conditions, with their models and what each supports. <code>select</code> returns the one that is left, or says what to state to tell the rest apart.</div>
  </a>

  <a class="sweep-new__card" href="solver/user-guide/memory/#bs-custom-gradient">
    <div class="sweep-new__hd"><span class="sweep-new__badge sweep-new__badge--dev">dev</span><span class="sweep-new__date">2026-12</span></div>
    <div class="sweep-new__name">Custom gradients and imaging in little memory</div>
    <div class="sweep-new__desc"><code>register_gradient</code> and <code>imaging()</code> now run under <code>BoundarySaving()</code> on the eager backend. An elastic Born gradient on 420 × 720 cells takes 1.8 GB for 5000 steps, where the full tape takes 16 GB for 400.</div>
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
      <div class="sweep-road__gh"><span class="sweep-road__dot"></span>Next release<span class="sweep-road__n">4</span></div>
      <ul class="sweep-road__todo">
        <li><div class="sweep-road__name">Seven more open data sets</div><div class="sweep-road__desc">Field records and a global model, in <code>sweep.datasets</code>.</div></li>
        <li><div class="sweep-road__name">SPECFEM2D examples as they are</div><div class="sweep-road__desc"><code>PropSEM.from_mesh</code> reads the mesh; traces match to round-off.</div></li>
        <li><div class="sweep-road__name">Graded spectral-element meshes</div><div class="sweep-road__desc">Doubling layers that coarsen the mesh with depth.</div></li>
        <li><div class="sweep-road__name">Loss functions checked against their papers</div><div class="sweep-road__desc">Merged into sweepx; ships with the next release.</div></li>
      </ul>
    </div>
    <div class="sweep-road__group sweep-road__group--wip">
      <div class="sweep-road__gh"><span class="sweep-road__dot"></span>In progress<span class="sweep-road__n">3</span></div>
      <ul class="sweep-road__todo">
        <li><div class="sweep-road__name">Whole-Earth wave propagation</div><div class="sweep-road__desc">Cubed-sphere spectral elements with adjoints, checked against SPECFEM3D_GLOBE.</div></li>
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
<div class="sweep-stack__list">
  <a class="sweep-stack__row" href="solver/">
    <div class="sweep-stack__name">sweep-solver</div>
    <div class="sweep-stack__desc">the engine</div>
  </a>

  <a class="sweep-stack__row" href="agent/">
    <div class="sweep-stack__name">sweepx.agent</div>
    <div class="sweep-stack__desc">plain-language control</div>
  </a>

  <a class="sweep-stack__row" href="tasks/">
    <div class="sweep-stack__name">sweepx.tasks</div>
    <div class="sweep-stack__desc">FWI / LSRTM runner</div>
  </a>

  <a class="sweep-stack__row" href="loss/">
    <div class="sweep-stack__name">sweepx.loss</div>
    <div class="sweep-stack__desc">misfit functions</div>
  </a>

  <a class="sweep-stack__row" href="nn/">
    <div class="sweep-stack__name">sweepx.nn</div>
    <div class="sweep-stack__desc">neural models and priors</div>
  </a>

  <a class="sweep-stack__row" href="io/">
    <div class="sweep-stack__name">sweepx.io</div>
    <div class="sweep-stack__desc">SEG-Y and data I/O</div>
  </a>

  <a class="sweep-stack__row" href="opt/">
    <div class="sweep-stack__name">sweepx.opt</div>
    <div class="sweep-stack__desc">optimizers</div>
  </a>

  <div class="sweep-stack__row sweep-stack__row--soon">
    <div class="sweep-stack__name">sweepx.tomo</div>
    <div class="sweep-stack__desc">tomography, coming</div>
  </div>
</div>
</section>
