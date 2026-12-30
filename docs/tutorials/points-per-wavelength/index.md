---
title: Grid points per wavelength
template: tutorial.html
tutorial: 4
part: Acoustic modelling
summary: >-
  How coarse can the grid be? Count the grid points in the shortest wavelength:
  about 4 for 8th-order differences, about 6 for 4th order.
description: >-
  sweepx tutorial 4: choose the grid spacing of a finite-difference model from
  the shortest wavelength, for spatial orders 2, 4 and 8.
hero: fig1_waveforms.webp
hero_alt: >-
  Waveforms 1 km from the source on a 10 m grid. Order 8 lies on the reference,
  order 4 is slightly late, and order 2 is late with a long train of ripples.
hero_caption: >-
  Waveforms 1 km from the source, all on a 10 m grid. The thick grey line is
  the reference, from a very fine grid (2 m, order 8). Each curve is divided by
  its own maximum.
runs: CPU, about 20 s
tested: sweep-solver 0.3.8 · sweepx 0.4.3
script: points_per_wavelength.py
zh: "https://mp.weixin.qq.com/s?__biz=Mzg3MTg5MjE5OA==&mid=2247484008&idx=1&sn=0927b722f648f74295fa5aec0223455c"
zh_source: s04_ppw
next: >-
  The grid is chosen. How large can the time step be?
---

[Tutorial 3](../numerical-dispersion/index.md) showed that a wave slows down and
develops ripples when the grid spacing is too large compared with its
wavelength. How large is too large depends on the order of the differences. In
the figure above only the order changes: with order 2 the main peak is about 13
ms late and followed by strong ripples, while order 8 falls on the reference.

## The shortest wavelength

The highest frequency in the wavelet has the shortest wavelength and is the
first to slow down, so that is the one the grid has to handle:

shortest wavelength = lowest velocity ÷ highest frequency

For a Ricker wavelet, take the highest frequency as 2.5 times the peak
frequency; there is very little energy above it. With a 20 Hz peak and a
lowest velocity of 2000 m/s, the highest frequency is about 50 Hz and the
shortest wavelength about 40 m. A 10 m grid is a quarter of that: 4 grid points
per shortest wavelength.

## Why a higher order is more accurate

A finite difference does two things: it draws a smooth curve through the
neighbouring points, then takes the derivative of that curve at the centre as
the true one. Order 2 has one neighbour on each side. Three points only allow a
parabola, which soon departs from the true wave. Order 8 has four neighbours on
each side, and its curve follows the wave almost everywhere:

<figure class="tut-fig" markdown>
![A sine wave sampled four times per wavelength. The order-2 parabola matches it only near the centre; the order-8 curve matches it over two wavelengths](fig2_orders.webp)
<figcaption>A sine wave (thick grey) with four grid points per wavelength. The
dashed line is the curve the difference draws through the black dots.</figcaption>
</figure>

The more closely the curve fits, the more accurate the wave speed. With four
points per wavelength, order 2 gives a wave that is 10% too slow; order 8 is off
by 0.3%.

## Measure it

In a uniform model, put a receiver 1 km from the source. Change the grid
spacing and the order, and compare every result with a very fine grid (2 m,
order 8):

```python
import numpy as np, torch
from numpy.linalg import norm
from sweep.equations import Acoustic
from sweep.propagator.torch import PropTorch
from sweep.signal import ricker
if torch.cuda.is_available():
    dev = "cuda"
elif torch.backends.mps.is_available():
    dev = "mps"  # Apple GPU
else:
    dev = "cpu"

dt = 2.5e-4
t = np.arange(3000) * dt
w = ricker(t - 0.06, f=20)  # 20 Hz peak
lam = 2000 / (2.5 * 20)  # shortest: 40 m

def trace(dh, order):
    nx = int(1300 / dh) + 1
    nz = int(400 / dh) + 1
    vp = torch.full((nz, nx), 2000.0,
                    device=dev)
    prop = PropTorch(
        Acoustic(spatial_order=order,
                 device=dev),
        shape=(nz, nx), dh=dh, dt=dt,
        device=dev)
    s, z = int(150 / dh), int(200 / dh)
    r = s + int(1000 / dh)
    src = np.array([[s, z]])
    rec = np.array([[[r, z]]])
    d = prop(w, src, rec, models=[vp])
    return d[0, :, 0, 0].cpu().numpy()

ref = trace(2.0, 8)  # the reference
for order in (2, 4, 8):
    for dh in (5, 10, 20):
        d = trace(dh, order)
        d *= (d @ ref) / (d @ d)  # rescale
        e = norm(d - ref) / norm(ref)
        print(order, lam / dh, f"{e:.0%}")
```

Each line prints the order, the number of grid points per shortest wavelength,
and the waveform error.

!!! note
    The line `d *=` fits the amplitude to the reference, so only the shape is
    compared. As tutorial 3 explained, the amplitude changes with the grid
    spacing because of the way sweep adds the source.

## The result

With a few more grid spacings, the errors look like this:

<figure class="tut-fig" markdown>
![Waveform error against grid points per shortest wavelength. Order 8 drops below 5% near 3.5 points, order 4 near 6, and order 2 is still at 11% with 16](fig3_error.webp)
<figcaption>Waveform error against the number of grid points per shortest
wavelength. The dashed line is 5%.</figcaption>
</figure>

| Spatial order | Points per shortest wavelength for an error below 5% |
| --- | --- |
| 2 | more than 16 (the error there is still 11%) |
| 4 (default) | 6 |
| 8 | 4 (error about 1%) |

## Use it

Say the lowest velocity is 1500 m/s and the peak frequency 10 Hz. The highest
frequency is about 25 Hz and the shortest wavelength 60 m. Use a 15 m grid with
order 8, or a 10 m grid with order 4.

The wave in this test travels only about 25 shortest wavelengths. Dispersion
adds up along the way, so leave more margin for a larger model or a longer
record.

!!! try "Try it"
    - Change both the wavelet, `f=20`, and the `20` in the line for `lam`
      to 10. The shortest wavelength is now 80 m, and on the 10 m grid the error
      of order 4 falls from 22% to 2%.
    - Change `dt` to `1e-3`. Every error becomes `nan`: the time step is too
      large for the 2 m reference grid.
      [Tutorial 5](../time-step-stability/index.md) explains the limit.

## Further reading

- [All `PropTorch` arguments](https://sweepx.deepwave.group/solver/user-guide/proptorch-arguments/)
- [Source code on GitHub](https://github.com/DeepWave-KAUST/sweepx)
