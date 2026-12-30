---
title: Sources and receivers off the grid
template: tutorial.html
tutorial: 12
part: Acoustic modelling
summary: >-
  With receivers every 12.5 m on a 10 m grid, most of them miss the grid points.
  Rounding makes arrivals jump; Hicks interpolation brings the error to 0.3%.
description: >-
  sweepx tutorial 12: place sources and receivers between grid points with
  linear or Hicks (windowed sinc) interpolation, and measure the error.
hero: fig1_arrival.webp
hero_alt: >-
  Change in arrival time as the source moves by 0 to 20 m. Rounding gives a
  staircase with 5 ms steps; linear and Hicks interpolation both follow the
  exact straight line.
hero_caption: >-
  Move the source 2.5 m at a time: how much earlier does the direct wave arrive
  800 m away?
runs: CPU, about 15 s
tested: sweep-solver 0.3.8 · sweepx 0.4.3
script: off_grid_positions.py
zh: "https://mp.weixin.qq.com/s?__biz=Mzg3MTg5MjE5OA==&mid=2247484060&idx=1&sn=0628158b7014697bd5c090b1d498c998"
zh_source: s12_offgrid
next: >-
  The source moves, and the receivers move with it: a towed streamer.
---

So far every source and receiver had whole-number coordinates, a column and a
row, so each one sat exactly on a grid point.

Field data are not that tidy. With receivers every 12.5 m on a streamer and a
10 m grid, most receivers fall between two grid points. On land, shots and
receivers can be anywhere.

The easiest way out is to round to the nearest grid point. How much does that
cost?

## Move the source a quarter cell at a time

Take a uniform model on a 10 m grid. The source starts at column 50 and moves
towards the receiver by a quarter of a cell (2.5 m) at a time. The nine
positions are nine shots, computed in one call. Compare rounding, linear
interpolation and Hicks interpolation:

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

vp = torch.full((100, 200), 2000.0,
                device=dev)
t = np.arange(1000) * 1e-3
w = ricker(t - 0.1, f=15)

xs = 50 + np.arange(9) * 0.25  # 9 shots
src = np.stack([xs, np.full(9, 50.0)], 1)
rec = np.tile([[[130, 50]]], (9, 1, 1))

out = {}
for how in (None, "linear", "hicks"):
    prop = PropTorch(
        Acoustic(device=dev),
        shape=(100, 200), dh=10.0, dt=1e-3,
        location_interp=how)
    # without interpolation, round
    s = src if how else np.round(src)
    d = prop(w, s, rec, models=[vp])
    out[how] = d[:, :, 0, 0].cpu().numpy()
```

The argument `location_interp` chooses the interpolation. Without it the
coordinates must be whole numbers, and a fraction raises an error.

## Arrivals that jump

Each move of 2.5 m should bring the direct wave 1.25 ms earlier
(2.5 m ÷ 2000 m/s). The figure at the top shows what each method gives:

- **Rounding (grey)**: several positions end up on the same grid point. The
  arrival time stays put, then jumps by 5 ms, like a staircase.
- **Linear (green squares)** and **Hicks (red dots)**: both on the exact line.

## And the waveform?

The arrival time is right, but is the waveform? Compare each one with the exact
trace:

<figure class="tut-fig" markdown>
![Waveform error against the distance moved. Rounding peaks at 23% halfway between grid points, linear at 3.4%, Hicks stays near 0.3%](fig2_error.webp)
<figcaption>Waveform error of the three methods. The horizontal axis is the
same as in the figure at the top.</figcaption>
</figure>

- Rounding: worst at half a cell, 23%.
- Linear: 3.4% at most.
- Hicks: about 0.3% everywhere.

On the grid points themselves (0, 10 and 20 m) the three are identical.

## How linear and Hicks interpolation differ

Linear interpolation spreads a point source over the 4 surrounding grid points
(8 in 3-D), with weights set by the distance. It is simple, but the source
becomes a little blurred and loses some high frequencies, hence the error of a
few percent.

Hicks interpolation (Hicks, 2002) uses 8 × 8 surrounding points, weighted by a
windowed sinc function. It blurs almost nothing, so the error is much smaller.

Receivers work the same way: the record is a weighted sum of the wavefield at
the surrounding points.

## Which one to use

- Use `"hicks"` by default.
- Very close to a free surface, for example a streamer a few metres deep, the
  8 × 8 points of Hicks can reach beyond the surface. sweep then raises an error
  that names the two ways out: switch to `"linear"`, or narrow the range with
  `hicks_halfwidth` (4 by default, which means 8 points in each direction).
- Coordinates that are whole numbers give the same result with or without
  interpolation.

!!! try "Try it"
    - Raise the peak frequency to 25 Hz (`f=25`). The largest error of linear
      interpolation grows from 3.4% to almost 10%, while Hicks stays near 1%.
    - Add `hicks_halfwidth=2` to the arguments of `PropTorch`. The error of
      Hicks rises to about 4%, no better than linear. Narrow it only when you
      have to.

## Further reading

- Hicks, G. J., 2002, Arbitrary source and receiver positioning in
  finite-difference schemes using Kaiser windowed sinc functions: Geophysics,
  67, 156–166, [doi:10.1190/1.1451454](https://doi.org/10.1190/1.1451454).
- [All `PropTorch` arguments](https://sweepx.deepwave.group/solver/user-guide/proptorch-arguments/)
- [Source code on GitHub](https://github.com/DeepWave-KAUST/sweepx)
