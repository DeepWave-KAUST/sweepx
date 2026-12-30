---
title: What numerical dispersion looks like
template: tutorial.html
tutorial: 3
part: Acoustic modelling
summary: >-
  A grid four times coarser has sixteen times fewer points, and a trail of
  ripples that no real wave would leave. See it, and see where it comes from.
description: >-
  sweepx tutorial 3: numerical dispersion in finite-difference modelling, shown
  on 5, 10 and 20 m grids and explained by how a grid samples each frequency.
hero: fig1_snapshots.webp
hero_alt: >-
  Two wavefield snapshots of one quarter of the model. On the 5 m grid the
  wavefront is a clean arc. On the 20 m grid it is wider and a checkered
  pattern of ripples fills the area behind it.
hero_caption: >-
  The same model at the same time, 0.3 s, on a 5 m grid (left) and a 20 m grid
  (right). Only the quarter above and to the right of the source is shown.
runs: CPU, about 5 s
tested: sweep-solver 0.3.8 · sweepx 0.4.3
script: numerical_dispersion.py
zh: "https://mp.weixin.qq.com/s?__biz=Mzg3MTg5MjE5OA==&mid=2247484007&idx=1&sn=f678af1190c562f1554ce45228c895ac"
zh_source: s03_dispersion
next: >-
  How coarse can the grid be? Count the grid points per wavelength.
---

Going from a 5 m to a 20 m grid leaves a 2-D model with sixteen times fewer
points, so it runs much faster. The figure above shows the price: on the left
the wavefront is clean, while on the right it is wider and trailed by a mess of
ripples. The model is uniform, so none of that should be there. It is an
artefact of the calculation, called **numerical dispersion**.

## Three grids, one problem

Take a uniform model of 2000 m/s, 1200 m on a side, with a 20 Hz source at the
centre. Run it with a grid spacing of 5, 10 and 20 m, and put a receiver on
every grid point to keep the whole wavefield at every step:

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

dt, nt = 1e-3, 300
t = np.arange(nt) * dt
w = ricker(t - 0.06, f=20)  # 20 Hz peak

def run(dh):
    n = int(1200 / dh) + 1   # 1200 m square
    vp = torch.full((n, n), 2000.0,
                    device=dev)
    eq = Acoustic(device=dev)
    prop = PropTorch(eq, dh=dh,
                     shape=(n, n), dt=dt)
    c = n // 2               # centre point
    g = np.arange(n)
    xx, zz = np.meshgrid(g, g)
    rec = np.stack([xx, zz], -1)  # receiver
    rec = rec.reshape(1, -1, 2)   # per node
    d = prop(w, np.array([[c, c]]), rec,
             models=[vp])
    d = d[0, :, :, 0].cpu().numpy()
    return d.reshape(nt, n, n)  # (t, z, x)

wf = {dh: run(dh) for dh in (5, 10, 20)}
```

## Compare the traces

Here are the three traces recorded 300 m to the right of the source:

<figure class="tut-fig" markdown>
![Three traces 300 m from the source. The 5 m and 10 m curves overlap; the 20 m curve peaks later and keeps oscillating](fig2_traces.webp)
<figcaption>Traces 300 m to the right of the source, each divided by its own
maximum.</figcaption>
</figure>

- **5 m and 10 m** almost coincide.
- **20 m** peaks about 6 ms late and drags a train of ripples behind it.

In an inversion, those 6 ms would be read as "the velocity is too low here" and
would pull the result off course.

!!! note
    sweep adds the wavelet to a single grid point as it is, without scaling it
    by the grid spacing or the time step. Doubling the spacing therefore makes
    the amplitude about four times larger. That is a convention for the source,
    not physics. Both figures are normalized so that only the shape counts.

## Where it comes from

A Ricker wavelet looks like a single pulse, but it is a sum of sine waves of
many frequencies ([tutorial 10](../ricker-wavelet/index.md) plots its
spectrum). In a 20 Hz Ricker, 10 Hz and 30 Hz are both strong.

A finite difference estimates a derivative from a few neighbouring points, as
[tutorial 2](../finite-differences/index.md) showed. The farther apart the
points, the smaller the estimate, which has the same effect as a lower
velocity: the wave slows down. What counts is the distance relative to the
wavelength. At a tenth of a wavelength the estimate is very good. At a third,
the neighbours of a crest are already most of the way down to the trough:

<figure class="tut-fig" markdown>
![The same sine wave sampled ten times per wavelength, which follows the curve closely, and three times per wavelength, which misses the troughs](fig3_sampling.webp)
<figcaption>One sine wave (thick grey) on two grids. The vertical lines are
grid lines and the black dots are the values the grid keeps.</figcaption>
</figure>

A wavelength is velocity divided by frequency. At 2000 m/s, 10 Hz has a
wavelength of 200 m, ten times the 20 m spacing. 30 Hz has a wavelength of
about 67 m, only three times the spacing. **Each frequency travels at its own
speed, so the sum changes shape on the way**: the high frequencies fall behind
as ripples, and the main peak arrives late.

!!! try "Try it"
    - Change `Acoustic(device=dev)` to
      `Acoustic(spatial_order=8, device=dev)`. On the 20 m grid the peak is now
      only 2 ms late and the ripples are about half as strong.
    - Change the peak frequency from `f=20` to `f=10`. The 20 m trace now
      differs from the 5 m one by less than 5%.

## Further reading

- [All `PropTorch` arguments](https://sweepx.deepwave.group/solver/user-guide/proptorch-arguments/)
- [Source code on GitHub](https://github.com/DeepWave-KAUST/sweepx)
