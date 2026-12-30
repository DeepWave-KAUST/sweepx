---
title: Moving acquisition
template: tutorial.html
tutorial: 13
part: Acoustic modelling
summary: >-
  A streamer follows the ship; land and seabed receivers stay where they are.
  In sweep both are the same thing: a set of receiver coordinates per shot.
description: >-
  sweepx tutorial 13: model a towed streamer and a fixed spread with sweep, run
  30 shots in one call, and build a near-offset section over an anticline.
hero: fig1_layout.webp
hero_alt: >-
  Two acquisition layouts with one row per shot. In the streamer layout the
  receivers shift with the source; in the fixed layout every row has the same
  receivers.
hero_caption: >-
  Acquisition layouts, one row per shot, with the source as a red star and the
  receivers as grey ticks. Left: a towed streamer. Right: fixed receivers.
runs: CPU, about 20 s
tested: sweep-solver 0.3.8 · sweepx 0.4.3
script: moving_acquisition.py
zh: "https://mp.weixin.qq.com/s?__biz=Mzg3MTg5MjE5OA==&mid=2247484070&idx=1&sn=09c8b71969c0793fc3ef4b00f3024200"
zh_source: s13_survey
next: >-
  Where velocity models come from: the standard ones, and reading your own.
---

Most examples so far had a single shot. A real survey fires one shot after
another, usually in one of two ways:

- **Streamer**: a ship tows a cable several kilometres long and fires as it
  goes. The receivers move with the ship.
- **Fixed spread**: receivers on land, or ocean-bottom nodes (OBN), stay where
  they were laid. Only the shots move.

The figure above draws both, with one row per shot.

## An anticline

First we need a model: 2000 m/s over 2800 m/s, with an interface that bulges
upwards at x = 1.8 km to form an anticline:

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

nz, nx = 100, 300  # 10 m grid
z = np.arange(nz)[:, None]
x = np.arange(nx)[None, :]
bump = np.exp(-((x - 180) / 50) ** 2)
top = 60 - 25 * bump  # anticline
vp = np.where(z > top, 2800.0, 2000.0)
vp = torch.tensor(vp, dtype=torch.float32,
                  device=dev)
```

<figure class="tut-fig" markdown>
![The velocity model: a flat interface at 0.6 km that rises to 0.35 km at x = 1.8 km, with 30 shots along the top](fig2_model.webp)
<figcaption>The anticline. The red stars are the 30 shots.</figcaption>
</figure>

## A streamer

The shapes sweep expects are

- sources `src`: `(shots, 2)`
- receivers `rec`: `(shots, receivers per shot, 2)`

so **every shot has its own set of receiver coordinates**. For a streamer,
shift the receivers of each shot along with its source:

```python
sx = np.arange(110, 290, 6)  # 30 shots
src = np.stack([sx, np.full(30, 2)], 1)

off = np.arange(10, 101, 2)  # offsets
rx = sx[:, None] - off[None, :]  # behind
rz = np.full_like(rx, 2)
rec = np.stack([rx, rz], -1)
print(src.shape, rec.shape)
```

```text
(30, 2) (30, 46, 2)
```

That is 30 shots, 60 m apart, with 46 traces each. The receivers trail the
source by 100 to 1000 m.

## All 30 shots in one call

Hand all the shots to sweep at once:

```python
t = np.arange(1500) * 1e-3
w = ricker(t - 0.1, f=12)
eq = Acoustic(device=dev)
prop = PropTorch(eq, dh=10.0,
                 dt=1e-3, shape=(nz, nx))
d = prop(w, src, rec, models=[vp])
print(d.shape)
```

```text
torch.Size([30, 1500, 46, 1])
```

The shape is `(shots, time samples, receivers per shot, 1)`. The 30 shots
together take less than 0.1 s on a GPU, and about 20 s on 8 CPU threads.

## Fixed receivers

A fixed spread is simpler still. Every shot gets the same coordinates, so repeat
them 30 times:

```python
gx = np.arange(0, nx, 2)  # the whole line
gz = np.full_like(gx, 2)
fixed = np.stack([gx, gz], -1)
# the same coordinates for every shot
fixed = np.tile(fixed, (30, 1, 1))
print(fixed.shape)
```

```text
(30, 150, 2)
```

The two geometries are written the same way. Only the coordinates differ.

## Look at the records

<figure class="tut-fig" markdown>
![Left: the gather of shot 15 with a straight direct wave and a curved reflection. Right: the nearest trace of every shot side by side, where the reflection follows the shape of the anticline](fig3_gathers.webp)
<figcaption>Left: the gather of shot 15. Right: the trace nearest to the source
from every shot, side by side.</figcaption>
</figure>

On the left is shot 15. The sloping straight line is the direct wave, and the
curve below it the reflection from the interface.

The right side is more interesting. It takes only the nearest trace of each
shot, at an offset of 100 m, and lines them up by position. The flat band at the
top is the direct wave: the offset never changes, so neither does its arrival
time. The reflection below it has the shape of the anticline. It arrives first
over the crest and later and later down the flanks.

This is already a rough image of the subsurface. Its vertical axis is time
rather than depth, and the shape is slightly distorted. Turning it into an
accurate image in depth is the job of migration, in a later part of this series.

Under the anticline there are some very faint arcs. The grid is made of
squares, so a sloping interface becomes a staircase, and every step diffracts a
little. The same problem returns with surface topography.

!!! try "Try it"
    - Put the receivers ahead of the ship: change `- off[None, :]` to
      `+ off[None, :]`. Start the line farther left as well, with
      `sx = np.arange(10, 190, 6)`; otherwise the last receivers leave the
      model and sweep raises an error. The near-offset section now ends at the
      crest of the anticline, so it shows only the left flank.
    - Compute the shots again with `fixed` in place of `rec`. The gather of shot
      15 now has the source in the middle, at x = 2 km, with the direct wave
      running away on both sides.

## Further reading

- [All `PropTorch` arguments](https://sweepx.deepwave.group/solver/user-guide/proptorch-arguments/)
- [Source code on GitHub](https://github.com/DeepWave-KAUST/sweepx)
