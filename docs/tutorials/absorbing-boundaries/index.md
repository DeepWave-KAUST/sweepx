---
title: Absorbing boundaries
template: tutorial.html
tutorial: 6
part: Acoustic modelling
summary: >-
  A model has edges, and waves bounce off them. Wrap it in an absorbing layer:
  5 points leave 3.5% of the reflection, 50 leave a hundred-thousandth.
description: >-
  sweepx tutorial 6: PML absorbing boundaries in sweep, how thick they should
  be, how much reflection is left and what they cost.
hero: fig1_snapshots.webp
hero_alt: >-
  Three snapshots. With no absorbing layer, strong reflections come back from
  the top and the bottom. With a 5-point layer they are faint; with 50 points
  they are gone.
hero_caption: >-
  The wavefield at 0.45 s with no absorbing layer (top), a 5-point layer
  (middle) and a 50-point layer, the default in sweep (bottom). The panel titles
  count each grid point as one layer.
runs: CPU, about 5 s
tested: sweep-solver 0.3.8 · sweepx 0.4.3
script: absorbing_boundaries.py
zh: "https://mp.weixin.qq.com/s?__biz=Mzg3MTg5MjE5OA==&mid=2247484030&idx=1&sn=7617455837cb26544062ccdbecd8c61f"
zh_source: s06_pml
next: >-
  A top edge that reflects on purpose: the free surface and its ghosts.
---

The real Earth has no edges near your survey, but a model has to stop
somewhere. A wave that reaches the edge bounces back as if it had hit a wall,
as in the top panel above. Real data contain no such reflections.

## Surround the model with an absorbing layer

The remedy is to wrap the model in an **absorbing layer**. A wave that enters it
is damped little by little, and hardly anything comes back.

sweep uses a PML (perfectly matched layer), by default 50 grid points thick on
every side. As [tutorial 1](../forward-modelling/index.md) mentioned, it sits
outside the model and does not use up any of your grid. The argument `abcn` sets
its thickness.

## Three thicknesses

Take a uniform model, 2 km × 1 km, with the source at the centre. Set the
absorbing layer to 0, 5 and 50 points and look at the wavefield at 0.45 s:

```python
import numpy as np, torch
from sweep.equations import Acoustic
from sweep.propagator.torch import PropTorch
from sweep.signal import ricker
if torch.cuda.is_available():
    dev = "cuda"
elif torch.backends.mps.is_available():
    dev = "mps"  # Apple GPU
else:
    dev = "cpu"

nz, nx = 100, 200
vp = torch.full((nz, nx), 2000.0,
                device=dev)
t = np.arange(500) * 1e-3
w = ricker(t - 0.1, f=10)
src = np.array([[100, 50]])  # the centre

xx, zz = np.meshgrid(np.arange(nx),
                     np.arange(nz))
rec = np.stack([xx, zz], -1)
rec = rec.reshape(1, -1, 2)

snap = {}
for n in (0, 5, 50):  # absorbing layers
    eq = Acoustic(device=dev)
    prop = PropTorch(eq, abcn=n,
                     shape=(nz, nx),
                     dh=10.0, dt=1e-3)
    d = prop(w, src, rec, models=[vp])
    d = d[0, 450, :, 0]  # field at 0.45 s
    d = d.cpu().numpy()
    snap[n] = d.reshape(nz, nx)
```

## What comes back

The figure at the top shows the three cases:

- **No absorbing layer**: a strong wave returns from the top and the bottom,
  about as large as the incident one and with the opposite sign. The pressure
  is held at zero on the edge of the model, which makes every side a free
  surface. [Tutorial 7](../free-surface-ghosts/index.md) is about that.
- **5 points**: a faint reflection is still visible.
- **50 points**: no visible reflection.

Exactly how much is left? Run a much larger model, whose edges are too far away
to matter, and subtract it from each result:

<figure class="tut-fig" markdown>
![Edge reflection in percent against the thickness of the absorbing layer, on a log scale, falling from over 100 at zero thickness to 0.001 at 50](fig2_reflection.webp)
<figcaption>The amplitude of the edge reflection relative to the incident wave,
against the thickness of the absorbing layer, on a log scale.</figcaption>
</figure>

5 points leave 3.5%, 10 leave 0.2%, 20 leave 0.015% and 50 about one part in
100,000.

## What it costs

The absorbing layer has to be computed too. This model of 100 × 200 points runs
in less than 0.01 s per shot on a GPU, with or without it. On 8 CPU threads,
recording a single line, a 50-point layer raises the time per shot from 0.04 s
to 0.29 s:

- with 50 points on each side the grid grows to 200 × 300, three times the
  model itself;
- each point in the layer carries a few extra variables.

The larger the model, the smaller the fraction of the grid taken up by the
absorbing layer, and the less you notice the cost.

In general, keep the default of 50. For a quick look at a small model, 20 is
enough. Do not skimp on it in an inversion, where edge reflections end up in the
data residual.

!!! try "Try it"
    - Replace the 5 in `(0, 5, 50)` with 2. The reflection reaches about a third
      of the peak of the wavefield.
    - Move the source close to the left edge with `src = np.array([[10, 50]])`.
      With a 5-point layer the strongest reflection is about 1.7 times larger
      than before. It appears where the echo from the left edge and the one from
      the top arrive almost together.

## Further reading

- [All `PropTorch` arguments](https://sweepx.deepwave.group/solver/user-guide/proptorch-arguments/)
- [Source code on GitHub](https://github.com/DeepWave-KAUST/sweepx)
