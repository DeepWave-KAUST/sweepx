---
title: Recording particle velocity
template: tutorial.html
tutorial: 15
part: Acoustic modelling
summary: >-
  Receivers can also measure which way the ground moves. Velocity and pressure
  differ by the factor ρc, and the sign tells you where the wave comes from.
description: >-
  sweepx tutorial 15: record pressure and particle velocity with the
  first-order acoustic equation, and check the plane-wave ratio v = p / (ρc).
hero: fig1_snapshots.webp
hero_alt: >-
  Snapshots of pressure, horizontal and vertical velocity. Pressure is a full
  ring. vx vanishes above and below the source, vz vanishes to its left and
  right, and both change sign across it.
hero_caption: >-
  The three components at 0.35 s. The star marks the source.
runs: CPU, about 5 s
tested: sweep-solver 0.3.8 · sweepx 0.4.3
script: particle_velocity.py
zh: "https://mp.weixin.qq.com/s?__biz=Mzg3MTg5MjE5OA==&mid=2247484072&idx=1&sn=6297f8b9b8928421e0ab91739e9e010f"
zh_source: s15_velocity
next: >-
  Use pressure and vertical velocity to separate up-going from down-going waves.
---

Every record so far was **pressure**, which is what a hydrophone in a streamer
measures.

Other instruments measure motion instead. A geophone on land records how fast
the ground moves and in which direction: the **particle velocity**. An
ocean-bottom node (OBN) records pressure and all three directions of velocity,
four components in total.

Pressure has only a magnitude, while velocity also has a direction. What does
that direction tell us?

## Another equation

`Acoustic` has a single unknown, the pressure. To record velocity, switch to the
**first-order acoustic equation**, `Acoustic1st`. It computes the pressure and
the two velocities together, and its model needs the density `rho` as well as
`vp`:

```python
import numpy as np, torch
from sweep.equations import Acoustic1st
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
rho = torch.full((nz, nx), 1000.0,
                 device=dev)
t = np.arange(600) * 1e-3
w = ricker(t - 0.1, f=10)
src = np.array([[100, 30]])
xx, zz = np.meshgrid(np.arange(nx),
                     np.arange(nz))
rec = np.stack([xx, zz], -1)
rec = rec.reshape(1, -1, 2)

eq = Acoustic1st(backend="torch",
                 device=dev)
kinds = ["p", "vx", "vz"]  # what to record
prop = PropTorch(eq, dh=10.0, dt=1e-3,
                 shape=(nz, nx),
                 receiver_type=kinds,
                 device=dev)
d = prop(w, src, rec, models=[vp, rho])
print(d.shape)
```

```text
torch.Size([1, 600, 20000, 3])
```

`receiver_type` chooses what to record. The last axis of the output holds those
components, in the order of `kinds`.

`Acoustic1st` does not support a free surface in sweep 0.3.8, so the top absorbs
here.

## Three components

The figure at the top shows the wavefield at 0.35 s:

- **Pressure p**: a ring, equally strong in every direction.
- **Horizontal velocity vx**: strongest to the left and right, zero straight
  above and below. The two sides have opposite colours because the wave pushes
  everything away from the source: to the right on the right, to the left on
  the left.
- **Vertical velocity vz**: the other way round, strongest above and below, zero
  at the sides. The z axis points down, so the lower side is positive and the
  upper side negative.

## From pressure to velocity

For a plane wave the two differ by a constant factor:

velocity = pressure ÷ (density × wave speed)

Density times wave speed is the **impedance**, written ρc. Check it 400 m below
the source:

```python
d = d[0].cpu().numpy()
d = d.reshape(600, nz, nx, 3)
# receiver 400 m below the source
p, vz = d[:, 70, 100, 0], d[:, 70, 100, 2]
print(np.abs(vz).max() * 1000 * 2000
      / np.abs(p).max())
```

```text
1.017492
```

Multiplied by ρc (1000 × 2000), the velocity matches the pressure to within
1.7%. The wavefront of a point source is a circle, not a plane, and the match
improves with distance: 3.8% off at 200 m, 1.1% at 600 m.

<figure class="tut-fig" markdown>
![Traces below, right and left of the source. Scaled velocity overlies pressure below and to the right; to the left it is upside down](fig2_traces.webp)
<figcaption>Pressure (grey) and velocity times ρc (colour) at three receivers,
all 400 m from the source.</figcaption>
</figure>

Below the source, vz has the same waveform as the pressure; to the right, vx
does. To the left, vx has the opposite polarity. In short, **the pressure tells
you how strong the wave is, and the sign of the velocity tells you where it
comes from**.

A close look shows that velocity and pressure are about 2.5 ms apart. A
first-order equation uses a staggered grid, where the velocities sit halfway
between the pressure points, half a cell (5 m) away.

## What the direction is good for

Once you know where a wave comes from, you can separate the waves from above
from those from below. That is how ocean-bottom nodes and dual-sensor streamers
remove the ghost of the sea surface.
[Tutorial 16](../wavefield-separation/index.md) does it.

!!! try "Try it"
    - Double the density to 2000. ρc doubles, the pressure stays the same, and
      the velocity is halved.
    - Look at a receiver at 45° below the source, such as `d[:, 58, 128]`. Both
      vx and vz, times ρc, are 0.71 of the pressure: the velocity points away
      from the source, and each component gets cos 45° of it.

## Further reading

- [All `PropTorch` arguments](https://sweepx.deepwave.group/solver/user-guide/proptorch-arguments/)
- [Source code on GitHub](https://github.com/DeepWave-KAUST/sweepx)
