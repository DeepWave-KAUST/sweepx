---
title: Density reflects too
template: tutorial.html
tutorial: 17
part: Acoustic modelling
summary: >-
  Change only the density and you still get a reflection. Keep the impedance
  constant and it vanishes at normal incidence, then returns at an angle.
description: >-
  sweepx tutorial 17: reflections from density and velocity contrasts, the
  reflection coefficient against angle, and a check against theory (AVO).
hero: fig1_gathers.webp
hero_alt: >-
  Reflections from three interfaces. Velocity only: strong and growing with
  offset. Density only: constant along the event. Same impedance: nearly absent
  at zero offset and visible farther out.
hero_caption: >-
  Reflections from three interfaces, with the direct wave removed.
runs: CPU, about 5 s
tested: sweep-solver 0.3.8 · sweepx 0.4.3
script: density_reflections.py
zh: "https://mp.weixin.qq.com/s?__biz=Mzg3MTg5MjE5OA==&mid=2247484074&idx=1&sn=74a756f2c4b79f572d27eac3b0cfe545"
zh_source: s17_density
next: >-
  Keep the whole wavefield, frame by frame, and turn it into an animation.
---

The `Acoustic` equation in most of these tutorials takes a velocity model and
nothing else. That hides an assumption: **the density is the same everywhere**.

In real rock it is not: sand and shale have different densities, and gas-filled
sand is lighter still. If only the density changes and the velocity does not, is
there a reflection?

## Impedance is what matters

Density times velocity is the impedance introduced in [tutorial
15](../particle-velocity/index.md). At normal incidence, the reflection
coefficient R of an interface depends on the impedances of its two
sides:

$$R = \dfrac{Z_2 - Z_1}{Z_2 + Z_1}$$

Z₁ and Z₂ are the impedances above and below. Whether the velocity or the
density changes makes no difference: if the impedance changes, the wave is
reflected.

## Three interfaces

The upper layer has a velocity of 2000 m/s and a density of 2000 kg/m³, and the
interface is 500 m deep. Try three lower layers:

| Lower layer | Velocity | Density | R at normal incidence |
| --- | --- | --- | --- |
| velocity only | 2500 | 2000 | 0.111 |
| density only | 2000 | 2500 | 0.111 |
| same impedance | 2500 | 1600 | 0 |

In the third the velocity goes up and the density down, so that
2500 × 1600 equals 2000 × 2000 above.

This needs an equation that takes a density, so use the first-order acoustic
equation from tutorial 15:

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

nz, nx = 140, 500  # 5 m grid
cases = {  # (vp, rho) below
    "velocity": (2500.0, 2000.0),
    "density": (2000.0, 2500.0),
    "same Z": (2500.0, 1600.0),
}
t = np.arange(1000) * 1e-3
w = ricker(t - 0.1, f=15)
src = np.array([[250, 2]])
rx = np.arange(250, 500)  # right side only
rz = np.full(250, 2)
rec = np.stack([rx, rz], 1)[None]
eq = Acoustic1st(backend="torch",
                 device=dev)
prop = PropTorch(eq, dh=5.0, dt=1e-3,
                 shape=(nz, nx), device=dev)
```

Next, write a small function that takes the velocity and the density of the
lower layer and returns one shot:

```python
def shot(v2, r2):
    vp = torch.full((nz, nx), 2000.0,
                    device=dev)
    rho = torch.full((nz, nx), 2000.0,
                     device=dev)
    vp[100:], rho[100:] = v2, r2  # at 500 m
    d = prop(w, src, rec, models=[vp, rho])
    return d[0, :, :, 0].cpu().numpy()

d0 = shot(2000.0, 2000.0)  # no interface
refl = {}
for name, (v2, r2) in cases.items():
    refl[name] = shot(v2, r2) - d0
```

As in [tutorial 10](../ricker-wavelet/index.md), run a model without the
interface and subtract it, so that only the reflection remains.

## Look at the gathers

From top to bottom, the figure at the top shows:

- **Velocity only** and **density only**: equally strong at small offsets, with
  R = 0.111. Farther out the first grows, while the second hardly changes.
- **Same impedance**: almost nothing close to the source, and a reflection that
  slowly appears farther out.

## The coefficient against angle

Measure the reflection on every trace, convert it to a reflection coefficient,
and compare with theory:

<figure class="tut-fig" markdown>
![Reflection coefficient against incidence angle. Density only is constant at 0.111; velocity only rises from 0.111; same impedance rises from about zero. The points follow the theoretical lines and fall slightly below them beyond 35 degrees](fig2_coeff.webp)
<figcaption>Reflection coefficient against incidence angle: theory (lines) and
measured from the records (points). The green points were used to remove the
geometrical spreading, so they match by construction.</figcaption>
</figure>

Why does it depend on the angle? At an angle the coefficient becomes

$$R = \dfrac{Z_2\cos\theta_1 - Z_1\cos\theta_2}{Z_2\cos\theta_1 + Z_1\cos\theta_2}$$

θ₁ is the angle of incidence and θ₂ the angle of the transmitted wave below the
interface. The wave bends as it passes through: sin θ₂ ÷ sin θ₁ = lower velocity
÷ upper velocity. At normal incidence both angles are 0 and this reduces to the
first formula.

- **Velocity only**: the lower layer is faster, so the wave bends away from the
  normal. cos θ₂ falls faster than cos θ₁, and the reflection grows with the
  angle.
- **Density only**: the velocities are equal and the wave does not bend. The two
  cosines are the same and cancel, so R is 0.111 at every angle.
- **Same impedance**: because Z₁ = Z₂, the two terms cancel exactly at normal
  incidence. At an angle the cosines differ, and they no longer cancel.

That is why the density-only amplitudes can be used to remove the loss from
spreading. The other two sets then agree well with theory:

- velocity only, at 40°: 0.222 measured, 0.233 in theory;
- same impedance: about 0.01 near normal incidence, 0.11 at 40°.

At still larger angles the measured values fall below the theory. The formula is
for a plane wave, while a point source sends out a circular one, and the
difference grows towards the critical angle, 53° here.

With equal impedances the record at normal incidence still shows 0.012 rather
than zero. That is numerical error: on a grid twice as fine it drops to 0.005.

## What it is used for

This is the basis of **AVO**, amplitude versus offset, in exploration: near and
far traces change differently, which tells you whether the velocity or the
density changes at an interface. Inverting for velocity and density together, in
a later part, relies on the same effect.

!!! try "Try it"
    - Give the lower layer a velocity of 2500 m/s and a density of 2500 kg/m³.
      In theory R = 0.220 at normal incidence; the record gives 0.219.
    - Keep 2000 m/s and lower the density to 1600. The impedance drops, R
      becomes −0.111, and the reflection reverses polarity.

## Further reading

- [All `PropTorch` arguments](https://sweepx.deepwave.group/solver/user-guide/proptorch-arguments/)
- [Source code on GitHub](https://github.com/DeepWave-KAUST/sweepx)
