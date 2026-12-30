---
title: Finite differences from scratch
template: tutorial.html
tutorial: 2
part: Acoustic modelling
summary: >-
  The core of a forward model is one line of arithmetic. Write it in twenty
  lines of NumPy and check your answer against sweep.
description: >-
  sweepx tutorial 2: the second-order finite-difference update of the acoustic
  wave equation written in NumPy, and compared with sweep to float32 round-off.
hero: fig1_snapshots.webp
hero_alt: >-
  Four wavefield snapshots at 0.1, 0.2, 0.3 and 0.4 s showing a circular
  wavefront growing from the centre of a 2 km by 2 km model, with a receiver
  marked 300 m to the right of the source.
hero_caption: >-
  Your own finite-difference loop at work: a wavefront spreading from a source
  at the centre. The triangle marks the receiver.
runs: CPU, a few seconds
tested: sweep-solver 0.3.8 · sweepx 0.4.3
script: finite_differences.py
zh: "https://mp.weixin.qq.com/s?__biz=Mzg3MTg5MjE5OA==&mid=2247483979&idx=1&sn=5e478766891dc7ce408339b0070f26ae"
zh_source: s02_fd
next: >-
  What happens when the grid is too coarse: numerical dispersion.
---

In [tutorial 1](../forward-modelling/index.md) you called `PropTorch` and got a
shot gather back. What does it compute internally? At its core is a single
update formula. Here you write it yourself and compare the result with sweep.

## Derivatives become differences

The wave equation has derivatives in time and in space, which a computer
cannot evaluate directly. Finite differences put the model on a grid and
replace each derivative with differences between neighbouring grid points. The
pressure at the next time step then follows from the current and the previous
one:

$$p^{n+1} = 2p^{n} - p^{n-1} + \left(\frac{v\,\Delta t}{\Delta h}\right)^{2} L^{n}$$

Here n counts time steps, v is the velocity, Δt the time step and Δh the grid
spacing. L is easy to compute: add the values at the four neighbours of a grid
point (above, below, left and right) and subtract four times the value at the
point itself.

Each point's new value therefore depends only on itself and its four
neighbours. Start from step 0, apply the update over and over, and the wave
spreads out. The source is just as simple: at every step, add the current
sample of the wavelet to the source grid point.

<figure class="tut-fig" markdown>
![Two finite-difference stencils: order 2 uses one neighbour on each side of the red centre point, order 8 uses four](fig2_stencil.webp)
<figcaption>Finite-difference stencils: the red point is updated from the blue
ones. Order 2 on the left, order 8 on the right.</figcaption>
</figure>

sweep uses 4th order by default, with two neighbours in each direction; 8th
order uses four. More neighbours give more accurate derivatives, and tutorials
[3](../numerical-dispersion/index.md) and [4](../points-per-wavelength/index.md)
show how much that matters.

## Write the loop

Take a constant velocity of 2000 m/s on 201 × 201 grid points spaced 10 m
apart. The source is at the centre and the receiver 300 m to its right:

```python
import numpy as np
from sweep.signal import ricker

nz, nx = 201, 201
dh, dt, nt = 10.0, 1e-3, 400
v = 2000.0                   # uniform model
t = np.arange(nt) * dt
w = ricker(t - 0.1, f=10)

c = (v * dt / dh) ** 2
p0 = np.zeros((nz, nx))      # previous step
p1 = np.zeros((nz, nx))      # current step
trace = np.zeros(nt)
snaps = {}
for n in range(nt):
    # 4 neighbours minus 4x the point
    L = -4 * p1
    L[1:] += p1[:-1]
    L[:-1] += p1[1:]
    L[:, 1:] += p1[:, :-1]
    L[:, :-1] += p1[:, 1:]
    p2 = 2 * p1 - p0 + c * L
    p2[100, 100] += w[n]  # source at centre
    p0, p1 = p1, p2
    trace[n] = p1[100, 130]  # receiver
    if (n + 1) % 100 == 0:
        snaps[n + 1] = p1.copy()  # snapshot
```

The five lines that build `L` are the L of the formula, and the line that
computes `p2` is the formula itself. The loop keeps a snapshot every 100
steps; plotted, they give the figure at the top, a circular wavefront
expanding at 2000 m/s.

There is no absorbing boundary here. In 0.4 s the wave does not reach the
edges of the model, so it makes no difference yet.

## Check against sweep

Now give sweep the same problem. With `spatial_order=2` it uses exactly the
formula above:

```python
import torch
from sweep.equations import Acoustic
from sweep.propagator.torch import PropTorch
if torch.cuda.is_available():
    dev = "cuda"
elif torch.backends.mps.is_available():
    dev = "mps"  # Apple GPU
else:
    dev = "cpu"

vp = torch.full((nz, nx), v, device=dev)
prop = PropTorch(
    Acoustic(spatial_order=2, device=dev),
    shape=(nz, nx), device=dev,
    dh=dh, dt=dt)
src = np.array([[100, 100]])
rec = np.array([[[130, 100]]])
d = prop(w, src, rec, models=[vp])
d = d[0, :, 0, 0].cpu().numpy()
err = np.abs(d - trace).max()
print(f"{err / np.abs(trace).max():.0e}")
# 2e-06
```

Mind the coordinates: the receiver `(130, 100)` is x = 130, z = 100, which is
`p1[100, 130]` in the array. As tutorial 1 explained, sweep coordinates put x
first and array indices put z first.

The two waveforms overlap exactly and differ by two millionths of the peak
amplitude. That difference comes from precision: sweep computes in single
precision (float32), NumPy here in double.

<figure class="tut-fig" markdown>
![Top: the NumPy and sweep waveforms on top of each other. Bottom: their difference, at most about two millionths of the peak](fig3_compare.webp)
<figcaption>(a) The NumPy loop and sweep at the same receiver. (b) Their
difference, divided by the peak amplitude and multiplied by 10⁶.</figcaption>
</figure>

## So why use sweep?

Twenty lines give you a forward model, but only the simplest one. Real work
also needs

- higher-order differences, so that the grid can be coarser;
- absorbing boundaries and a free surface;
- other equations: elastic, anisotropic, attenuating;
- many shots in parallel, on a GPU;
- the gradients that inversion runs on.

sweep provides all of these behind the call you just made. A gradient takes
one call to `backward()`, and a later tutorial is devoted to it.

!!! try "Try it"
    - Set `dt` to `4e-3` and `nt` to `100`, and run your loop again. After a
      few dozen steps the values explode, reaching about 10³⁷ by 0.4 s. Why?
      [Tutorial 5](../time-step-stability/index.md) explains.
    - Set `nt` to `800` and watch what happens when the wave hits the edge of
      the model. [Tutorial 6](../absorbing-boundaries/index.md) is about
      absorbing boundaries.

## Further reading

- [From scratch](https://sweepx.deepwave.group/solver/examples/from-scratch/):
  a notebook series that writes a simulator and an inversion in plain
  PyTorch, from finite-difference weights to the Marmousi model.
- [Source code on GitHub](https://github.com/DeepWave-KAUST/sweepx)
