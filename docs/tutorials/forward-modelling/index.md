---
title: Acoustic forward modelling
template: tutorial.html
tutorial: 1
part: Acoustic modelling
summary: >-
  Fire one shot into a two-layer model and record it, and learn the shapes and
  conventions that every sweep run uses.
description: >-
  sweepx tutorial 1: a 2-D acoustic forward model with sweep in 30 lines of
  Python, the input shapes, coordinates, free surface and stability limit.
hero: fig2_gathers.webp
hero_wide: true
hero_alt: >-
  Two shot gathers side by side. Left, absorbing top: a strong direct wave and
  a weak reflection at 0.6 s. Right, free surface: the direct wave fades at far
  offsets, the reflection is stronger and a multiple appears after 1.1 s.
hero_caption: >-
  The shot gather you will compute, with an absorbing top (a) and a free
  surface (b), on one colour scale.
runs: CPU, about 10 s
tested: sweep-solver 0.3.8 · sweepx 0.4.3
script: forward_modelling.py
zh: "https://mp.weixin.qq.com/s?__biz=Mzg3MTg5MjE5OA==&mid=2247483964&idx=1&sn=8e0b13acf101f0da045e9b7f24380ff9"
zh_source: s01_forward
next: >-
  Write the finite-difference loop yourself in NumPy and check it against sweep.
---

This is the first tutorial of the series. Each one covers a single idea with
code you can copy and run as it stands; this one models a single shot and
explains what goes in and what comes out.

## Install

Install [PyTorch](https://pytorch.org/get-started/locally/) for your GPU
driver, then sweepx. It brings in the solver, `sweep-solver`:

```bash
pip install sweepx
```

You do not need an NVIDIA GPU. All the code on this page runs in about 10
seconds on an 8-thread CPU, and on the Apple GPU of a Mac with a plain `pip
install torch`. PyPI has no macOS wheel of sweep-solver, so pip builds it from
the source package in about a minute; no compiler is needed.

## One shot over two layers

Take a two-layer model, fire one shot and record it with 200 receivers:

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

# 1500 m/s on top, 2000 m/s below 400 m
nz, nx = 100, 200
vp = torch.full((nz, nx), 1500.0, device=dev)
vp[40:] = 2000.0

prop = PropTorch(
    Acoustic(spatial_order=8, device=dev),
    shape=(nz, nx), device=dev,
    dh=10.0, dt=1e-3)

# 10 Hz Ricker wavelet, 1500 samples (1.5 s)
t = np.arange(1500) * 1e-3
wave = ricker(t - 0.1, f=10)

# Grid indices, in (x, z) order
src = np.array([[100, 2]])
rx = np.arange(nx)
rec = np.stack([rx, np.full(nx, 2)], axis=1)
rec = rec[None]
print(src.shape, rec.shape)
# (1, 2) (1, 200, 2)

d = prop(wave, src, rec, models=[vp])
print(d.shape)
# torch.Size([1, 1500, 200, 1])
# (shots, time samples, receivers, channels)
```

`Acoustic` is the 2-D acoustic wave equation, and `spatial_order=8` selects
8th-order spatial differences (the default is 4). `PropTorch` is the
propagator: build it once, then call it like a function to get the receiver
records.

<figure class="tut-fig tut-fig--wide" markdown>
![The two-layer velocity model with the source marked as a red star at column 100, row 2, and receivers along row 2](fig1_geometry.webp)
<figcaption>The model and the acquisition, with axes in grid indices. The
source is at column 100, row 2; the 200 receivers are at the same depth.</figcaption>
</figure>

Plot the gather of shot 0:

```python
import matplotlib.pyplot as plt
# Gather of shot 0, shape (nt, receivers)
g = d[0, :, :, 0].cpu().numpy()
c = np.percentile(np.abs(g), 99)
plt.imshow(g, cmap="gray", aspect="auto",
           vmin=-c, vmax=c)
plt.show()
```

This is panel (a) of the figure at the top: the direct wave, and the
reflection from the interface at 400 m arriving at about 0.6 s.

## Conventions

### Velocity model

- A float32 PyTorch tensor of shape `(nz, nx)`, depth first, in m/s.
- Passed to `models` as a list, in the order the equation defines. The
  acoustic equation takes `vp` only.
- NumPy arrays and float64 tensors are rejected. Convert first:
  `torch.tensor(arr, dtype=torch.float32, device=dev)`.

### Grid and time

- `dh` is the grid spacing in metres and `dt` the time step in seconds. For
  different vertical and horizontal spacings, write `dh=(dz, dx)`.
- The number of time steps is the length of the wavelet: a wavelet of 1500
  samples gives a record of 1500 steps.
- Delay the wavelet (by 0.1 s above). Without the delay, its first half is
  cut off.

### Coordinates

- Sources and receivers are grid indices in `(x, z)` order: horizontal first,
  then depth. That is the reverse of the axis order of the model array.
- Indices start at 0, and z = 0 is the top of the model. The source
  `(100, 2)` above sits at x = 1000 m, 20 m deep.
- Only integer coordinates are accepted by default. To put a source or a
  receiver between grid points, build the propagator with
  `location_interp="linear"` or `"hicks"`.
- Keep coordinates inside the model (0 ≤ x ≤ nx−1, 0 ≤ z ≤ nz−1). A point
  outside raises an error that says which one it is.

### Array shapes

| Argument | Shape | Notes |
| --- | --- | --- |
| wavelet | `(nt,)` | shared by all shots |
| wavelet | `(shots, nt)` | one per shot |
| sources | `(shots, 2)` | one point source per shot |
| receivers | `(shots, receivers, 2)` | one set per shot |
| returned record | `(shots, nt, receivers, channels)` | |

- Repeat the receivers for every shot, even when all shots share them.
  Passing `(receivers, 2)` raises an error that says how to fix it.
- Every shot must have the same number of receivers.
- The acoustic equation records pressure only, so there is one channel:
  `d[i, :, :, 0]` is the gather of shot `i`.

## Several shots in one call

Shots passed together run in parallel on the GPU, and the result is identical
to running them one at a time:

```python
sx = np.array([50, 100, 150])
src3 = np.stack([sx, np.full(3, 2)], axis=1)
rec3 = np.repeat(rec, 3, axis=0)
print(src3.shape, rec3.shape)
# (3, 2) (3, 200, 2)
d3 = prop(wave, src3, rec3, models=[vp])
print(d3.shape)
# torch.Size([3, 1500, 200, 1])
```

## Boundary conditions

By default every side of the model absorbs, the top included. The absorbing
layer is 50 grid points thick and sits outside the model, so it does not use up
any of your grid.

For the sea surface or the ground, turn on the free surface:

```python
prop_fs = PropTorch(
    Acoustic(spatial_order=8, device=dev),
    shape=(nz, nx), device=dev,
    dh=10.0, dt=1e-3,
    free_surface=True)
d_fs = prop_fs(wave, src, rec, models=[vp])
```

Panel (b) of the figure at the top is this gather. The source and the
receivers are only 20 m below the free surface, so its ghost reflection
follows every arrival closely: the direct wave largely cancels at far offsets
and the reflection grows stronger. After 1.1 s comes a multiple that bounced
between the surface and the interface.

## Stability

An explicit finite-difference scheme is stable only for a small enough time
step. With vmax the highest velocity in the model, vmax·dt/dh must stay below
the limit for the spatial order; above it the run diverges and the record
fills with NaN:

| Spatial order | Limit of vmax·dt/dh |
| --- | --- |
| 2 | about 0.70 |
| 4 (default) | about 0.61 |
| 8 | about 0.55 |

Here vmax = 2000 m/s, dt = 1 ms and dh = 10 m, so the ratio is 0.2. Version
0.3.8 does not check the limit before it runs, so keep the ratio below 0.5.
[Tutorial 5](../time-step-stability/index.md) explains where the limit comes
from. How the grid spacing affects accuracy is the subject of tutorials
[3](../numerical-dispersion/index.md) and [4](../points-per-wavelength/index.md).

## Wavefield snapshots

To watch the wave travel through the model, the simplest way is to put a
receiver on every grid point and read the record at one time step:

```python
zz, xx = np.meshgrid(np.arange(nz),
                     np.arange(nx),
                     indexing="ij")
rec_all = np.stack([xx.ravel(), zz.ravel()],
                   axis=1)[None]
print(rec_all.shape)
# (1, 20000, 2)
d_all = prop(wave, src, rec_all, models=[vp])
# Snapshot at t = 0.35 s (step 350)
snap = d_all[0, 350, :, 0].reshape(nz, nx)
```

This keeps the full record of every grid point, so it suits small models only.

<figure class="tut-fig tut-fig--wide" markdown>
![Three wavefield snapshots at 0.20, 0.35 and 0.50 s; at 0.50 s the wavefront has split at the dashed interface into a reflected and a transmitted wave](fig3_snapshots.webp)
<figcaption>Snapshots at three times; the dashed line is the interface. At
0.35 s the wavefront reaches it, and by 0.5 s it has split into an upgoing
reflection and a downgoing transmission. The top absorbs, so nothing comes back
from it.</figcaption>
</figure>

!!! try "Try it"
    Change `dt=1e-3` to `dt=3e-3` in `PropTorch`, and `1e-3` to `3e-3` in the
    line that builds `t`. The ratio becomes 0.6, above the limit of 0.55 for
    8th order: the values grow without bound and the record ends in NaN. At
    `2.5e-3` (ratio 0.5) it still runs.

## Further reading

- [All `PropTorch` arguments](https://sweepx.deepwave.group/solver/user-guide/proptorch-arguments/)
- [Source code on GitHub](https://github.com/DeepWave-KAUST/sweepx)
