---
title: Water-layer multiples
template: tutorial.html
tutorial: 8
part: Acoustic modelling
summary: >-
  The sea surface and the seafloor are two facing mirrors. The wave comes back
  every 0.4 s, upside down each time. One argument turns this on.
description: >-
  sweepx tutorial 8: water-layer multiples in a marine shot gather, their
  period, polarity and decay, and what they mean for imaging and FWI.
hero: fig1_gathers.webp
hero_alt: >-
  Two shot gathers. Without a sea surface there is a direct wave and one
  seafloor reflection. With a sea surface the reflection repeats every 0.4 s,
  weaker each time.
hero_caption: >-
  The same shot with an absorbing top, so no sea surface (left), and with a
  free surface (right).
runs: CPU, about 15 s
tested: sweep-solver 0.3.8 · sweepx 0.4.3
script: water_layer_multiples.py
zh: "https://mp.weixin.qq.com/s?__biz=Mzg3MTg5MjE5OA==&mid=2247484032&idx=1&sn=e0599b7610ef8a7d92a74bca86e2cd3d"
zh_source: s08_multiples
next: >-
  Choose absorbing or reflecting for each of the four edges.
---

[Tutorial 7](../free-surface-ghosts/index.md) called the sea surface a mirror.
The seafloor is one too, though a less perfect one.

Put two mirrors face to face and whatever stands between them appears as a row
of images. A wave in the water behaves the same way: it reflects off the
seafloor, travels up, is sent back down by the sea surface, reflects off the
seafloor again, and so on. Every round trip adds another event to the record,
and these events are called **water-layer multiples**.

## Turn the sea surface on

The water is 300 m deep, over a hard seafloor with a velocity of 3500 m/s. The
source and the receivers are all in row 2, close to the surface. Run it once
with an absorbing top and once with a free surface:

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

nz, nx, dh = 300, 400, 5.0
vp = torch.full((nz, nx), 1500.0,
                device=dev)
vp[60:] = 3500.0  # 300 m deep, hard floor
t = np.arange(6000) * 5e-4  # dt 0.5 ms
w = ricker(t - 0.1, f=15)
src = np.array([[200, 2]])
rx = np.arange(nx)
rz = np.full(nx, 2)
rec = np.stack([rx, rz], 1)[None]

gather = {}
for fs in (False, True):
    prop = PropTorch(
        Acoustic(device=dev),
        shape=(nz, nx), dh=dh, dt=5e-4,
        free_surface=fs)
    d = prop(w, src, rec, models=[vp])
    gather[fs] = d[0, :, :, 0].cpu().numpy()
```

The only thing new since the first tutorials is the argument `free_surface`.

## Read the gathers

Without the sea surface (left) the record is simple: the direct wave as an
upside-down V, the seafloor reflection as a hyperbola, and nothing after 0.9 s.

With the sea surface (right), more hyperbolas appear below the seafloor
reflection at 0.5 s: at 0.9, 1.3, 1.7 and 2.1 s. They are 0.4 s apart, the time
a wave takes to cross 300 m of water and come back (600 m ÷ 1500 m/s).

Two more things have changed, and both are caused by the ghosts described in
tutorial 7. The source and the receivers are only about 15 m below the surface
(row 2, plus the 0.9 of a cell explained there):

- **The direct wave is weaker.** It travels along the surface, so its ghost
  arrives almost at the same time with the opposite sign and cancels it. Beyond
  300 m less than a tenth is left.
- **The seafloor reflection is stronger.** It goes down and comes back up. The
  source and the receiver each add a ghost, and near 15 Hz both ghosts
  reinforce the signal. At zero offset the reflection is 2.3 times what it is
  without the sea surface.

## Weaker and upside down, every time

Take the trace recorded at the source position:

<figure class="tut-fig" markdown>
![The zero-offset trace with the sea surface: a strong event at 0.5 s and copies every 0.4 s, smaller each time](fig2_trace.webp)
<figcaption>The zero-offset trace with the sea surface. The dotted lines are
0.4 s apart.</figcaption>
</figure>

Now measure the amplitude of each event:

| Arrival | Amplitude |
| --- | --- |
| 0.5 s (seafloor reflection) | −1.34 |
| 0.9 s | +0.39 |
| 1.3 s | −0.13 |
| 1.7 s | +0.045 |
| 2.1 s | −0.016 |

The seafloor has a positive reflection coefficient, and without the sea surface
its reflection is indeed positive (+0.58). Here it is −1.34, again because of
the ghosts: they follow so closely that they turn the wavelet into several
lobes, and the largest one is negative. The multiples that follow have the same
shape. Only their sign and size change, by two rules:

- **The sign alternates.** Each round trip includes one reflection at the sea
  surface, which flips it.
- **Each one is about 0.3 times the one before.** The seafloor returns (3500 −
  1500) ÷ (3500 + 1500) = 0.4 of the wave. (The density is constant in this
  model, so velocity alone decides; a real seafloor needs the impedance, density
  times velocity.) The rest of the loss is geometrical spreading: the farther
  the wave travels, the more its energy is spread out.

The harder the seafloor, the larger its reflection coefficient and the slower
the multiples decay. In field data over a hard seafloor they can last to the end
of the record and bury the weak deep reflections.

## Are multiples noise?

For conventional imaging they are. A multiple is taken for a primary reflection
and imaged at the wrong depth, so a processing flow puts a lot of effort into
removing it.

Full-waveform inversion is different. With the free surface turned on, the
modelled data contain the multiples too. You can leave them in the field data,
and they even add illumination. The reverse is a problem: if the field data
have multiples and the modelling has no free surface, the two can never match.
For marine data, always turn the free surface on.

!!! try "Try it"
    - Make the seafloor soft: change 3500 to 1800. The reflection coefficient
      falls to 0.09, and the event at 0.9 s is only 7% of the seafloor
      reflection instead of 29%.
    - Double the water depth: change `vp[60:]` to `vp[120:]`. The events are now
      0.8 s apart.

## Further reading

- [All `PropTorch` arguments](https://sweepx.deepwave.group/solver/user-guide/proptorch-arguments/)
- [Source code on GitHub](https://github.com/DeepWave-KAUST/sweepx)
