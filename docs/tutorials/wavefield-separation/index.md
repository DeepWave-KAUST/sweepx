---
title: Up-going and down-going waves
template: tutorial.html
tutorial: 16
part: Acoustic modelling
summary: >-
  A receiver in a well hears the direct wave from above and the reflection from
  below. One sum and one difference pull them apart.
description: >-
  sweepx tutorial 16: separate up-going and down-going waves in a vertical
  seismic profile from pressure and vertical particle velocity.
hero: fig1_separation.webp
hero_alt: >-
  Borehole records against depth. The pressure shows a V: the direct wave going
  down and the reflection coming up. The two panels below contain one branch
  each.
hero_caption: >-
  A borehole record. Top: pressure. Middle: the down-going wave. Bottom: the
  up-going wave.
runs: CPU, about 5 s
tested: sweep-solver 0.3.8 · sweepx 0.4.3
script: wavefield_separation.py
zh: "https://mp.weixin.qq.com/s?__biz=Mzg3MTg5MjE5OA==&mid=2247484073&idx=1&sn=cfd13319fc0ef598244ee7bcfeb89308"
zh_source: s16_updown
next: >-
  If only the density changes, is there still a reflection?
---

[Tutorial 15](../particle-velocity/index.md) ended with a useful fact: the
pressure tells you how strong a wave is, and the sign of the velocity tells you
where it comes from. That is all you need to separate the waves coming from
above from those coming from below.

## A survey in a well

Put the source at the surface and a string of receivers down a well. This is a
**vertical seismic profile** (VSP). Each receiver hears two waves:

- **Down-going**: from above, such as the direct wave. The deeper the receiver,
  the later it arrives.
- **Up-going**: reflected by an interface below. The deeper the receiver, the
  closer it is to the interface, and the earlier it arrives.

So on the pressure record one event slopes down to the right and the other up to
the right, and together they form a V.

## One sum, one difference

The z axis points down. In a down-going wave, the particles move down wherever
the pressure is positive, so pressure and velocity have the same sign. In an
up-going wave they have opposite signs. With the ratio of tutorial 15, velocity
= pressure ÷ ρc, this gives

down-going = (pressure + ρc × vertical velocity) ÷ 2

up-going = (pressure − ρc × vertical velocity) ÷ 2

and that is all there is to it.

Strictly, the ratio holds only for a plane wave that travels vertically. When a
wave travels at an angle, the vertical velocity is only a part of the velocity.
Close to a source the wavefront is curved, and tutorial 15 measured a mismatch
of 1 to 4%. Either way the sum and the difference no longer cancel exactly. This
tutorial therefore uses a plane wave, to show the principle clearly.

## The model

The model is 3 km wide and 1 km deep with an interface at 800 m. A row of
sources 20 m below the surface fires all at once, and together they make a flat
wavefront that travels straight down. The well is in the middle, with a receiver
every 5 m from 100 to 705 m:

<figure class="tut-fig" markdown>
![The model with a row of sources along the top that get smaller towards both ends, a vertical line of receivers at x = 1.5 km, and an interface at 800 m](fig2_geometry.webp)
<figcaption>The survey. Red dots are the sources, larger where they are
stronger. The white line is the string of receivers in the well.</figcaption>
</figure>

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

nz, nx, dh, dt = 200, 600, 5.0, 5e-4
vp = torch.full((nz, nx), 2000.0,
                device=dev)
rho = torch.full((nz, nx), 1000.0,
                 device=dev)
vp[160:], rho[160:] = 3000.0, 2400.0
t = np.arange(2400) * dt
w = ricker(t - 0.06, f=20)

# a row of sources, fired together
src = np.stack([np.arange(nx),
                np.full(nx, 4)], 1)[None]
amp = np.ones(nx)  # taper 150 at each end
r = np.hanning(300)[:150]
amp[:150], amp[-150:] = r, r[::-1]
wav = amp[:, None] * w  # one row per source

zr = np.arange(20, 142)  # 100-705 m down
xw = np.full(122, 300)   # well at centre
well = np.stack([xw, zr], 1)
eq = Acoustic1st(backend="torch",
                 device=dev)
prop = PropTorch(
    eq, dh=dh, dt=dt, shape=(nz, nx),
    receiver_type=["p", "vz"],
    device=dev)
d = prop(wav, src, well[None],
         models=[vp, rho])
d = d[0].cpu().numpy()
```

The outer 150 sources (750 m) at each end fade out gradually. If all were
equally strong, the outermost ones would have no neighbour to cancel the waves
they send sideways, and each end would produce a diffraction. It is the same
lesson as in [tutorial 11](../custom-wavelets/index.md), where the wavelet has
to start from zero: an abrupt end adds something that was not there.

Now compute the sum and the difference:

```python
v = d[:, :, 1]
# vz sits half a cell above p: 4-point mean
v = (9 * (v[:, 1:-2] + v[:, 2:-1])
     - v[:, :-3] - v[:, 3:]) / 16
# vz is half a step early: 2-step mean
vz = (v[:-1] + v[1:]) / 2
p = d[:-1, 1:-2, 0]
zc = 1000.0 * 2000.0  # impedance rho*c
down = (p + zc * vz) / 2
up = (p - zc * vz) / 2
```

The lines in the middle take care of the grid. As tutorial 15 said, a
first-order equation uses a staggered grid, so vz sits half a cell above the
pressure. It is staggered in time as well: vz is recorded half a step before the
pressure. So first interpolate vz to the depth of the pressure from the 4 points
around it, then average two successive steps to bring it to the same time.

## The result

In the figure at the top, all of the direct wave has gone into the down-going
part and all of the reflection into the up-going part. The V is split cleanly in
two.

At the receiver 400 m deep, only 0.08% of the direct wave leaks into the up-going
part and only 0.1% of the reflection into the down-going part.

Aligning vz with the pressure matters. If you only average two neighbouring
velocities in depth and do nothing in time, 1.8% leaks through, enough to see in
the figure.

A plane wave does not spread, so the reflection should be smaller than the direct
wave by exactly the reflection coefficient of the interface. It is 0.56 times as
large, and the theory gives (2400 × 3000 − 1000 × 2000) ÷
(2400 × 3000 + 1000 × 2000) = 0.565.

## What it is used for

- **In a well**: separating the two is the first step of VSP processing. The
  down-going wave gives the wavelet, the up-going wave gives the image.
- **At sea**: ocean-bottom nodes and dual-sensor streamers record pressure and
  vertical velocity together. The ghost from the sea surface comes from above
  and the useful reflections from below, so the same sum and difference remove
  the ghost. This is called PZ summation. Real waves mostly arrive at an angle,
  and the factor ρc has to be corrected for it.

!!! try "Try it"
    - Skip the average in time: replace the line for `vz` with `vz = v[:-1]`.
      About 1.6% leaks
      through, against 0.1% before.
    - Use a single source 50 m left of the well: replace `wav, src` in the call
      with `w, np.array([[290, 4]])`. The shallow
      receivers leak more: 4.1% of the direct wave at 150 m, against 0.7% at
      650 m. The wavefront is more curved close to the source, and it reaches
      the shallow receivers at a larger angle.

## Further reading

- [All `PropTorch` arguments](https://sweepx.deepwave.group/solver/user-guide/proptorch-arguments/)
- [Source code on GitHub](https://github.com/DeepWave-KAUST/sweepx)
