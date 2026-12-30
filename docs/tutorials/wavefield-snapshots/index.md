---
title: Wavefield snapshots and animations
template: tutorial.html
tutorial: 18
part: Acoustic modelling
summary: >-
  Receivers at the surface see only part of the story. Store the whole
  wavefield, watch it travel through Marmousi, and make a GIF of it.
description: >-
  sweepx tutorial 18: store wavefield snapshots on the Marmousi model, estimate
  their memory, and turn them into an animated GIF with matplotlib.
hero: fig1_snapshots.webp
hero_alt: >-
  Four snapshots over the Marmousi model. The round wavefront at 0.6 s is
  stretched downwards at 1.0 s, breaks up at 1.5 s, and by 2.2 s only reflected
  and diffracted waves remain.
hero_caption: >-
  The wavefield at four times on the Marmousi model. The model is grey, the
  waves red and blue.
runs: CPU, about 40 s
tested: sweep-solver 0.3.8 · sweepx 0.4.3
script: wavefield_snapshots.py
zh: "https://mp.weixin.qq.com/s?__biz=Mzg3MTg5MjE5OA==&mid=2247484075&idx=1&sn=7e2fa175b324fe287430c88f09cac9cb"
zh_source: s18_snapshots
next: >-
  Part 2 changes the numerical method: spectral elements, the method of SPECFEM.
---

A shot gather is what a row of receivers at the surface sees. It does not show
how the wave travels below, where it is reflected or where it bends.

To see that, store the whole wavefield frame by frame. These frames are
**wavefield snapshots**.

## How to store them

Tutorials [6](../absorbing-boundaries/index.md),
[9](../per-edge-boundaries/index.md) and [15](../particle-velocity/index.md)
already did it: **cover the grid with receivers**. Each one records the pressure
at its own position, and together they hold the whole wavefield at every step.

This time, cut a piece 6 km wide out of Marmousi and put the source in the
middle:

```python
import numpy as np, torch
from sweep import datasets
from sweep.equations import Acoustic
from sweep.propagator.torch import PropTorch
from sweep.signal import ricker
if torch.cuda.is_available():
    dev = "cuda"
elif torch.backends.mps.is_available():
    dev = "mps"  # Apple GPU
else:
    dev = "cpu"

vp = datasets.load_marmousi("vp_true")
vp = vp[:, 400:880]  # a 6 km wide piece
nz, nx = vp.shape
t = np.arange(2500) * 1e-3
w = ricker(t - 0.15, f=8)
src = np.array([[240, 2]])

# a receiver every 3 grid points
zs = np.arange(0, nz, 3)
xs = np.arange(0, nx, 3)
xx, zz = np.meshgrid(xs, zs)
rec = np.stack([xx, zz], -1)
rec = rec.reshape(1, -1, 2)
eq = Acoustic(device=dev)
prop = PropTorch(eq, dh=12.5,
                 dt=1e-3, shape=(nz, nx))
v = torch.tensor(vp, device=dev)
d = prop(w, src, rec, models=[v])
snaps = d[0, :, :, 0].cpu().numpy()
snaps = snaps.reshape(-1, len(zs), len(xs))
print(snaps.shape)
print(snaps.nbytes / 1e6, "MB")
```

```text
(2500, 94, 160)
150.4 MB
```

That is 2500 frames of 94 × 160 points.

## Look at the snapshots

Four of them are in the figure at the top:

- **0.6 s**: the wavefront is still nearly round. It has just passed through the
  water.
- **1.0 s**: in the sediments the lower part runs ahead, because the velocity
  increases with depth, and the front is stretched into an egg shape.
- **1.5 s**: some of the energy is reflected and travels up, the rest goes on
  down. The front is no longer smooth and has a kink on the left.
- **2.2 s**: the main front has left the model. What remains are the waves
  reflected and diffracted by the layers, all crossing each other. When they
  reach the surface, they become the record.

## Snapshots need memory

With a receiver on every third grid point, 2500 frames already take 150 MB. On
every grid point it would be 9 times as much, 1.35 GB, and 3 s on the whole
Marmousi model (1361 columns) would take 4.6 GB.

That is why the code keeps only every third point. A few points per wavelength
are enough to see the waveform.

sweep can also store selected frames only, with `return_wavefield=True` and
`snapshot_times=[...]`. In 0.3.8 this needs `impl="eager"` and `memory=Full()`,
and the result includes the absorbing layer and a few extra variables. When you
are starting out, the receiver method above is simpler.

## Make an animation

With the snapshots in hand, matplotlib needs a couple of dozen lines to make a
GIF:

```python
import matplotlib.pyplot as plt
from matplotlib import animation

c = np.abs(snaps[600]).max() * 0.3
ext = [0, 6, 3.5, 0]  # in km
fig, ax = plt.subplots(figsize=(4, 2.6),
                       layout="constrained")
ax.imshow(vp, cmap="gray_r", extent=ext,
          alpha=0.5)  # model underneath
im = ax.imshow(snaps[0], cmap="seismic",
               vmin=-c, vmax=c, extent=ext)
ax.set_xlabel("x (km)")
ax.set_ylabel("z (km)")

def update(k):
    s = snaps[k]
    im.set_data(s)
    # weak = transparent: the model shows
    a = np.clip(np.abs(s) / c, 0, 1)
    im.set_alpha(a)
    return [im]

frames = range(0, 2500, 25)  # 1 frame in 25
ani = animation.FuncAnimation(
    fig, update, frames=frames)
gif = animation.PillowWriter(fps=12)
ani.save("wave.gif", writer=gif, dpi=130)
```

One frame in 25 gives 100 frames, played at 12 per second. Each call of `update`
puts in a new frame and sets its transparency from the amplitude. Where the wave
is weak, the frame is transparent and the model shows through, so you can tell
which layer the wave is in.

The file `wave.gif` is about 4 MB.

!!! try "Try it"
    - Change `range(0, 2500, 25)` to `range(0, 2500, 10)`. The animation runs
      more smoothly, and the file grows to about 10 MB.
    - Move the source to the left with `src = np.array([[80, 2]])`. The wave now
      crosses the faulted middle of the model from the side.

## Further reading

- [All `PropTorch` arguments](https://sweepx.deepwave.group/solver/user-guide/proptorch-arguments/)
- [Source code on GitHub](https://github.com/DeepWave-KAUST/sweepx)
