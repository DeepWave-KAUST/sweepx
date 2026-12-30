---
title: Time step and stability
template: tutorial.html
tutorial: 5
part: Acoustic modelling
summary: >-
  Raise the time step by three percent and the record turns into NaN. There is
  a limit to how far a wave may travel in one step.
description: >-
  sweepx tutorial 5: the CFL stability limit of explicit finite differences,
  with the limits for orders 2, 4 and 8 in 2-D and 3-D.
hero: fig1_snapshots.webp
hero_alt: >-
  Two snapshots of a two-layer model. At C = 0.60 the wavefield is clean. At
  C = 0.62 a dense checkerboard of noise covers the middle of the lower layer.
hero_caption: >-
  One two-layer model at the same time, 0.42 s, with C = 0.60 (left) and
  C = 0.62 (right). Checkerboard noise has started in the lower layer.
runs: CPU, about 5 s
tested: sweep-solver 0.3.8 · sweepx 0.4.3
script: time_step_stability.py
zh: "https://mp.weixin.qq.com/s?__biz=Mzg3MTg5MjE5OA==&mid=2247484009&idx=1&sn=6a445af2bf0afd5cae107c61178f7b43"
zh_source: s05_stability
next: >-
  What happens when a wave reaches the edge of the model.
---

Tutorials [2](../finite-differences/index.md) and
[4](../points-per-wavelength/index.md) both ended with an exercise that
increased `dt`, and the result either shot up to 10³⁷ or turned into NaN. Why
can't you make the time step as large as you like?

## How far in one step

Finite differences move forward one step at a time. In each step a grid point
only looks at a few neighbours, so information can only travel a limited
distance per step.

If the real wave goes farther than that, the calculation cannot keep up. Every
step amplifies the error a little, the error feeds on itself, and in the end it
overflows into NaN.

The number to watch is

C = highest velocity × time step ÷ grid spacing

It counts how many grid cells the wave crosses in one step. The run is stable
only while C stays below a limit.

## Try four time steps

Take two layers, 1500 m/s over 3000 m/s, on a 10 m grid. Compute C from the
faster layer, set it to 0.5, 0.6, 0.62 and 0.65, and look at the largest
amplitude the receiver records:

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

nz, nx, dh = 100, 100, 10.0
vp = torch.full((nz, nx), 1500.0,
                device=dev)
vp[50:] = 3000.0  # twice as fast below

def run(dt, rec):
    nt = int(2.0 / dt)  # run for 2 s
    t = np.arange(nt) * dt
    w = ricker(t - 0.1, f=10)
    eq = Acoustic(device=dev)
    prop = PropTorch(eq, dh=dh,
                     shape=(nz, nx), dt=dt)
    src = np.array([[50, 20]])
    return prop(w, src, rec, models=[vp])

rec = np.array([[[50, 80]]])  # lower layer
for C in (0.5, 0.6, 0.62, 0.65):
    dt = C * dh / 3000  # C from top speed
    d = run(dt, rec)
    print(C, d.abs().max().item())
```

The output:

```text
0.5 0.6707026958465576
0.6 0.4650132358074188
0.62 nan
0.65 nan
```

Somewhere between 0.6 and 0.62 the run stops being stable, and the result turns
into NaN.

## How the noise grows

Plot the amplitude at the receiver against time. For C = 0.5 and 0.6 it stays
level once the wave has passed. For C = 0.62 it climbs along a straight line on
a log scale, which means that every step multiplies it by a number slightly
above 1. It grows by 12 orders of magnitude in 0.2 s. C = 0.65 is faster still.

<figure class="tut-fig" markdown>
![Amplitude at the receiver against time on a log scale. The curves for C = 0.50 and 0.60 level off; those for 0.62 and 0.65 rise steeply to 1e12](fig2_growth.webp)
<figcaption>The largest amplitude recorded so far, against time, on a log
scale.</figcaption>
</figure>

The noise in the figure at the top is a checkerboard: neighbouring grid points
have opposite signs. It appears only in the lower layer, because the upper one
is half as fast and its C is only 0.31. One place above the limit is enough to
ruin the whole run, so **always compute C from the highest velocity in the
model**.

## The limits

The limit depends on the spatial order and on the number of dimensions:

| Spatial order | 2-D | 3-D |
| --- | --- | --- |
| 2 | 0.707 | 0.577 |
| 4 (default) | 0.612 | 0.500 |
| 8 | 0.554 | 0.452 |

Choose the grid spacing first, as in tutorial 4. Then take

dt ≤ limit × grid spacing ÷ highest velocity

and leave a small margin. For a 10 m grid, a highest velocity of 4500 m/s and
order 8, dt can be at most 1.23 ms; 1 ms is a safe choice.

sweep 0.3.8 does not check this before it runs. You only see the NaN at the
end, so work out C first.

!!! try "Try it"
    - Change the lower layer to 4500 m/s and leave the 3000 in the line for
      `dt`. Even the C = 0.5 run now ends in NaN, because its real C is 0.75.
    - Change `Acoustic(device=dev)` to
      `Acoustic(spatial_order=8, device=dev)`. C = 0.5 still runs, but C = 0.6
      gives NaN: the limit of order 8 is 0.554.

## Further reading

- [All `PropTorch` arguments](https://sweepx.deepwave.group/solver/user-guide/proptorch-arguments/)
- [Source code on GitHub](https://github.com/DeepWave-KAUST/sweepx)
