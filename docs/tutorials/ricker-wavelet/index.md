---
title: The Ricker wavelet
template: tutorial.html
tutorial: 10
part: Acoustic modelling
summary: >-
  What is the f in ricker(t, f=10)? A higher peak frequency separates thinner
  layers, and the cost of the simulation grows much faster.
description: >-
  sweepx tutorial 10: the Ricker wavelet, its peak and highest frequency, thin
  layer resolution, and what a higher frequency costs in 2-D and 3-D.
hero: fig1_ricker.webp
hero_alt: >-
  Ricker wavelets with peak frequencies of 5, 15 and 30 Hz: the higher the
  frequency, the narrower the pulse and the wider the spectrum.
hero_caption: >-
  Ricker wavelets with peak frequencies of 5, 15 and 30 Hz. Top: the waveform.
  Bottom: the amplitude spectrum.
runs: CPU, about 10 s
tested: sweep-solver 0.3.8 · sweepx 0.4.3
script: ricker_wavelet.py
zh: "https://mp.weixin.qq.com/s?__biz=Mzg3MTg5MjE5OA==&mid=2247484034&idx=1&sn=0c65b75e340cebd861c986e4009c92d4"
zh_source: s10_ricker
next: >-
  Why every wavelet is delayed, and how to use one of your own.
---

Every tutorial so far has had a line like this:

`w = ricker(t - 0.1, f=10)`

It makes the source waveform, a **Ricker wavelet**. This tutorial is about `f`:
what it is and how to choose it. The `t - 0.1` is the subject of
[tutorial 11](../custom-wavelets/index.md).

## What it looks like

A Ricker wavelet is easy to recognize: a tall peak with a shallow trough on
each side, like a Mexican hat.

`f` is the **peak frequency**, where the amplitude spectrum is largest. The
higher it is, the narrower the pulse.

The spectrum always has the same shape. It is zero at 0 Hz, rises to the peak
frequency, then falls off slowly. Measure where it has dropped to 5% of its
maximum:

```python
import numpy as np
from sweep.signal import ricker

dt = 5e-4
tw = np.arange(-0.3, 0.3, dt)
fq = np.fft.rfftfreq(len(tw), dt)
for f in (5, 15, 30):
    w = ricker(tw, f=f)
    spec = np.abs(np.fft.rfft(w))
    spec /= spec.max()
    fmax = fq[spec > 0.05].max()
    print(f"{f} Hz → up to {fmax:.0f} Hz")
```

```text
5 Hz → up to 12 Hz
15 Hz → up to 35 Hz
30 Hz → up to 72 Hz
```

One number to remember: **the highest frequency of a Ricker wavelet is about 2.4
times its peak frequency** (tutorial 4 rounded this up to 2.5). That highest
frequency is the one to use when you count grid points per wavelength, as in
[tutorial 4](../points-per-wavelength/index.md).

## How thin a layer can you see?

What does a high frequency buy? Put a 50 m thick layer with a velocity of 2500
m/s in a 2000 m/s background, with its top at a depth of 500 m. Place the source
and the receiver together and run three peak frequencies:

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

vp0 = torch.full((280, 100), 2000.0,
                 device=dev)
vp = vp0.clone()
vp[200:220] = 2500.0  # 50 m thick layer
t = np.arange(2000) * dt
src = np.array([[50, 4]])
rec = np.array([[[50, 4]]])
eq = Acoustic(device=dev)
prop = PropTorch(eq, dh=2.5,
                 dt=dt, shape=(280, 100))
trace = {}
for f in (5, 15, 30):
    w = ricker(t - 0.25, f=f)
    d = prop(w, src, rec, models=[vp])
    d0 = prop(w, src, rec, models=[vp0])
    d = d - d0  # drop the direct wave
    trace[f] = d[0, :, 0, 0].cpu().numpy()
```

The code uses a common trick: it runs the uniform model without the layer as
well and subtracts it. The direct wave cancels and only the reflections of the
layer remain.

<figure class="tut-fig" markdown>
![Reflections of the 50 m layer at 5, 15 and 30 Hz. At 30 Hz there are two separate wavelets, at 15 Hz they run together, at 5 Hz there is a single broad pulse](fig2_thinlayer.webp)
<figcaption>Reflections of a layer 50 m thick. The dotted lines mark the
arrivals from its top and its base.</figcaption>
</figure>

- **30 Hz**: a positive reflection from the top and a negative one from the
  base, two clear wavelets.
- **15 Hz**: the two run together into what looks like one distorted wavelet.
- **5 Hz**: a single broad pulse. Nothing tells you that there is a layer.

As a rule of thumb, the two reflections can no longer be told apart when the
layer is thinner than a quarter of the wavelength inside it. At 2500 m/s and 15
Hz a quarter wavelength is 42 m, close to 50 m, so 15 Hz is a borderline case.

## The price of a high frequency

Higher is not always better, though. If you double the peak frequency, the
highest frequency doubles too, and the grid spacing has to be halved. So does
the time step, as [tutorial 5](../time-step-stability/index.md) showed. In 2-D
that is 4 times the grid points and twice the steps, 8 times the work. In 3-D it
is 16 times.

In practice the data set the modelling frequency: model up to the highest
frequency they contain. Full-waveform inversion also starts from low frequencies
and adds the higher ones step by step, which a later tutorial covers.

!!! try "Try it"
    - Thin the layer to 20 m with `vp[200:208]`. Even at 30 Hz the two
      reflections now merge into a single wavelet: a quarter wavelength there is
      21 m.
    - Add 60 Hz to the list of the second block: `for f in (5, 15, 30, 60)`.
      The shortest wavelength is about 14 m, so the 2.5 m grid gives it 5 to 6
      points, slightly fewer than order 4 needs. The trace differs from an
      order-8 run by about 20%.

## Further reading

- [All `PropTorch` arguments](https://sweepx.deepwave.group/solver/user-guide/proptorch-arguments/)
- [Source code on GitHub](https://github.com/DeepWave-KAUST/sweepx)
