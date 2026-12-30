---
title: The free surface and ghosts
template: tutorial.html
tutorial: 7
part: Acoustic modelling
summary: >-
  The sea surface is a mirror. Its echo, the ghost, follows every arrival and
  removes some frequencies. Learn where that mirror sits in the grid.
description: >-
  sweepx tutorial 7: the free surface in sweep, source ghosts and their notch
  frequencies, and the exact depth of the free surface above row 0.
hero: fig1_traces.webp
hero_alt: >-
  Two pairs of traces. With the source in row 4 the ghost merges with the direct
  wave and changes its shape. With the source in row 12 it follows separately,
  43 ms later and upside down.
hero_caption: >-
  Records of a receiver 375 m deep, straight below the source, without a sea
  surface (grey) and with one (blue). The source is in row 4 (top) and in row
  12 (bottom).
runs: CPU, about 10 s
tested: sweep-solver 0.3.8 · sweepx 0.4.3
script: free_surface_ghosts.py
zh: "https://mp.weixin.qq.com/s?__biz=Mzg3MTg5MjE5OA==&mid=2247484031&idx=1&sn=b2de3377d3c9e939de68a46cb74160d9"
zh_source: s07_ghost
next: >-
  Back and forth between the sea surface and the seafloor: multiples.
---

In [tutorial 6](../absorbing-boundaries/index.md), a model without an absorbing
layer sent the wave back unchanged except for its sign. The real sea surface is
that kind of mirror. The pressure in the air is practically zero, so a wave
travelling up is reflected completely when it reaches the surface.

In a marine survey, the airguns and the receivers are a few metres to a few tens
of metres below the surface. The echo from the surface follows closely behind
every signal and is called a **ghost**.

## Isolate the ghost

Take sea water at 1500 m/s on a 2.5 m grid. Put the source in row 4, then in row
12, with the receiver straight below. Run each case twice, with an absorbing top
(no sea surface) and with a free surface. The difference between the two is the
ghost:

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

dh, dt = 2.5, 2.5e-4
vp = torch.full((200, 160), 1500.0,
                device=dev)  # sea water
t = np.arange(2400) * dt
w = ricker(t - 0.04, f=30)

def trace(row, fs):
    prop = PropTorch(
        Acoustic(device=dev),
        shape=(200, 160), dh=dh, dt=dt,
        free_surface=fs)
    src = np.array([[80, row]])    # source
    rec = np.array([[[80, 150]]])  # below
    d = prop(w, src, rec, models=[vp])
    return d[0, :, 0, 0].cpu().numpy()

for row in (4, 12):
    a = trace(row, False)  # no sea surface
    b = trace(row, True)   # sea surface
    ghost = b - a          # only the ghost
    lag = np.argmax(-ghost) - np.argmax(a)
    print(row, f"{lag * dt * 1000:.1f} ms")
```

The output:

```text
4 16.5 ms
12 43.0 ms
```

These are the delays of the ghost relative to the direct wave. The ghost is
upside down, that is, its polarity is reversed, so the code looks for the peak
of `-ghost`.

In the figure at the top:

- **Row 12**: the ghost is well separated, 43 ms later, with the same shape and
  the opposite sign.
- **Row 4**: the ghost comes only 16.5 ms later. It overlaps the direct wave
  and changes the waveform completely.

## Where the extra 2.3 m comes from

The ghost travels up to the surface and back down, so its path is longer by
twice the source depth:

source depth = delay × water velocity ÷ 2

Counting grid cells, row 4 is 4 × 2.5 = 10 m deep. A delay of 16.5 ms gives 12.3
m, which is 2.3 m more. Row 12 shows the same: 30 m by counting cells, 32.3 m
measured.

The reason is that, in the acoustic equation of sweep 0.3.8, the plane where
the pressure vanishes is not row 0. It lies about 0.9 of a cell above it: 0.93
for order 4 and 0.90 for order 8. The true depth of row k is therefore
(k + 0.93) × grid spacing.

The coarser the grid, the more this matters. On a 10 m grid it adds 9 m, and
the ghost comes 12 ms later. Include this distance when you design a marine
geometry or compare with real data.

## Which frequencies the ghost removes

When the direct wave and its ghost add up, they reinforce each other at some
frequencies and cancel at others. Divide the amplitude spectrum with the sea
surface by the one without:

<figure class="tut-fig" markdown>
![Ratio of the two amplitude spectra against frequency. For row 4 it falls to zero at 61 Hz; for row 12 at 23 Hz and its multiples. Both start from zero at 0 Hz](fig2_spectrum.webp)
<figcaption>Ratio of the amplitude spectra with and without the sea surface.
The dotted lines are the notch frequencies computed from the true
depth.</figcaption>
</figure>

- The ratio drops to zero at the **notches**, the multiples of
  water velocity ÷ (2 × depth). A deeper source has its first notch at a lower
  frequency: 61 Hz for row 4, 23 Hz for row 12.
- It also goes to zero towards 0 Hz. The lower the frequency, the more
  completely the ghost cancels the direct wave. Full-waveform inversion needs
  the low frequencies most, and those are the ones the ghost weakens.

Receivers have ghosts too, for the same reason.

!!! try "Try it"
    - Add row 0: `for row in (0, 4, 12)`. There is still a signal, and its ghost
      comes 3 ms later, because row 0 lies 0.93 cells below the surface.
    - Change `Acoustic(device=dev)` to
      `Acoustic(spatial_order=8, device=dev)`. The delay for row 4 becomes
      16.2 ms.

## Further reading

- [All `PropTorch` arguments](https://sweepx.deepwave.group/solver/user-guide/proptorch-arguments/)
- [Source code on GitHub](https://github.com/DeepWave-KAUST/sweepx)
