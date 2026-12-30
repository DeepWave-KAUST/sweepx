---
title: A boundary for each edge
template: tutorial.html
tutorial: 9
part: Acoustic modelling
summary: >-
  Each edge of the model can absorb or reflect on its own. Make all four
  reflect and the wave never gets out.
description: >-
  sweepx tutorial 9: set the free surface and the absorbing-layer thickness
  separately for the top, bottom, left and right edges of a model.
hero: fig1_snapshots.webp
hero_alt: >-
  Four snapshots at 0.5 s. All edges absorbing: only the outgoing wavefront.
  Top free: one reflection. Top and left free: three reflections. All four
  free: reflections crossing everywhere.
hero_caption: >-
  The wavefield at 0.5 s for four combinations of edges. The source is at
  x = 0.3 km, z = 0.4 km.
runs: CPU, about 5 s
tested: sweep-solver 0.3.8 · sweepx 0.4.3
script: per_edge_boundaries.py
zh: "https://mp.weixin.qq.com/s?__biz=Mzg3MTg5MjE5OA==&mid=2247484033&idx=1&sn=0e5cfdf270c1fcc2b18d5768190482bc"
zh_source: s09_edges
next: >-
  From the edges back to the source: the Ricker wavelet and its peak frequency.
---

The last three tutorials used two kinds of edge: an absorbing boundary, which
lets the wave leave for good, and a free surface, which sends it back like a
mirror.

`free_surface=True` means "the top is a free surface, the other three sides
absorb", the usual setting at sea and on land. But sweep lets you choose for
each edge.

## Four combinations

Take a uniform model of 1 km × 1 km with the source in the upper left part. Try
four cases: every edge absorbing, only the top free, the top and the left free,
and all four free:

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

n = 100  # 1 km × 1 km
vp = torch.full((n, n), 2000.0, device=dev)
t = np.arange(2000) * 1e-3
w = ricker(t - 0.1, f=10)
src = np.array([[30, 40]])
xx, zz = np.meshgrid(np.arange(n),
                     np.arange(n))
rec = np.stack([xx, zz], -1)
rec = rec.reshape(1, -1, 2)

cases = {
    "absorbing": False,
    "top": True,
    "top + left": ["top", "left"],
    "closed box": ["top", "bottom",
                   "left", "right"],
}
field = {}
for name, fs in cases.items():
    prop = PropTorch(
        Acoustic(device=dev), shape=(n, n),
        dh=10.0, dt=1e-3, free_surface=fs,
        device=dev)
    d = prop(w, src, rec, models=[vp])
    d = d[0, :, :, 0].cpu().numpy()
    field[name] = d
```

`free_surface` accepts

- `True` or `False`: only the top edge is free, or none is;
- one name or a list of names: `"left"`, `["top", "left"]`. The edges are
  called top, bottom, left and right; a 3-D model adds front and back;
- a dictionary: `{"left": True}`.

## Look at the wavefield

The figure at the top shows the wavefield at 0.5 s:

- **All absorbing**: only the outgoing wavefront is left, on its way out of the
  model.
- **Top**: the top returns a wave with the opposite sign, the ghost of
  [tutorial 7](../free-surface-ghosts/index.md).
- **Top and left**: each mirror reflects once, and a third wave comes from the
  upper left corner. It has bounced off both edges, like the image of an image
  between two mirrors.
- **All four**: more and more reflections, until the wavefield is a tangle.

## Absorbing-layer thickness per edge

`abcn` can be given per edge as well, in the order top, bottom, left, right:
`abcn=[50, 20, 50, 50]`. An edge that is a free surface gets thickness 0
automatically. If the record is too short for the wave to reach the bottom, a
thinner layer there saves some work.

In sweep 0.3.8 a per-edge thickness needs `impl="eager"`; the compiled C
backend does not support it yet. A per-edge free surface has no such
restriction.

!!! try "Try it"
    Change `["top", "left"]` to `"left"`. The reflections from the top and from
    the corner disappear, and only the one from the left edge remains.

## Further reading

- [All `PropTorch` arguments](https://sweepx.deepwave.group/solver/user-guide/proptorch-arguments/)
- [Source code on GitHub](https://github.com/DeepWave-KAUST/sweepx)
