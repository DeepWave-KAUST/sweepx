---
title: Wavelet delay and custom wavelets
template: tutorial.html
tutorial: 11
part: Acoustic modelling
summary: >-
  Without a delay half the wavelet is cut off and the record starts to jitter.
  And since a wavelet is only an array, it can have any shape you like.
description: >-
  sweepx tutorial 11: why a Ricker wavelet needs a delay of one over its peak
  frequency, and how to use your own source wavelet in sweep.
hero: fig1_delay.webp
hero_alt: >-
  Top: three Ricker wavelets delayed by 0, 0.05 and 0.1 s; the first starts at
  its maximum. Bottom: the traces they give 500 m away; the first is only half
  a pulse followed by fine jitter.
hero_caption: >-
  Three delays. Top: the source wavelet. Bottom: the record of a receiver 500 m
  away.
runs: CPU, about 10 s
tested: sweep-solver 0.3.8 · sweepx 0.4.3
script: custom_wavelets.py
zh: "https://mp.weixin.qq.com/s?__biz=Mzg3MTg5MjE5OA==&mid=2247484059&idx=1&sn=20dcc714d5a8d31aab072b6048ec3dbf"
zh_source: s11_wavelet
next: >-
  Sources and receivers that do not fall on a grid point.
---

[Tutorial 10](../ricker-wavelet/index.md) left a question open: why
`ricker(t - 0.1, f=10)` and not simply `ricker(t, f=10)`?

A Ricker wavelet is symmetric about t = 0. A simulation starts at t = 0, so the
half before that is never injected. Unless you shift the wavelet to later times,
half of it is cut off.

## Three delays

Take a two-layer model with the source and the receiver 500 m apart, and delay
the wavelet by 0, 0.05 and 0.1 s:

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

dt = 5e-4
t = np.arange(2000) * dt  # 1 s
vp = torch.full((150, 300), 2000.0,
                device=dev)
vp[120:] = 3000.0  # interface at 600 m
eq = Acoustic(device=dev)
prop = PropTorch(eq, dh=5.0,
                 dt=dt, shape=(150, 300))
src = np.array([[50, 10]])
rec = np.array([[[150, 10]]])  # 500 m away

trace = {}
for t0 in (0.0, 0.05, 0.1):
    w = ricker(t - t0, f=10)
    d = prop(w, src, rec, models=[vp])
    trace[t0] = d[0, :, 0, 0].cpu().numpy()
```

In the figure at the top, the upper panel shows what goes in and the lower one
what is recorded:

- **No delay (red)**: the wavelet starts at its maximum, as if the source had
  been switched on abruptly. The record has only half a pulse, followed by fine
  jitter. Such a sudden start contains very high frequencies that the grid
  cannot represent, and they turn into the numerical dispersion of [tutorial
  3](../numerical-dispersion/index.md).
- **0.05 s (green)**: better, but the wavelet still does not start from zero
  (it starts at −0.33 of the peak), and the recorded waveform is still wrong.
- **0.1 s (blue)**: the wavelet starts from zero and the record is clean.

A good rule: **delay by at least 1 ÷ peak frequency**. The wavelet then starts
at about a thousandth of its peak. That is 0.1 s for 10 Hz and 0.2 s for 5 Hz.

## The side effect

The delay makes every arrival later by the same amount. The blue trace peaks at
about 0.36 s. Of that, 0.25 s is the travel time over 500 m and 0.1 s is the
delay.

Subtract the delay before you read a travel time from a modelled record. Before
you compare modelled and field data, align their time zeros.

## A wavelet of your own

To sweep, a wavelet is an array of length `nt`, and its length sets the number
of time steps. It can hold any shape: a measured airgun signature, a
minimum-phase wavelet, or one you put together yourself.

For example, you can imitate an airgun with a sharp main pulse followed by two
weaker bubble pulses:

```python
w1 = ricker(t - 0.1, f=10)
w2 = ricker(t - 0.04, f=30)  # main pulse
w2 += 0.4 * ricker(t - 0.14, f=20)  # bubble
w2 += 0.2 * ricker(t - 0.24, f=20)

rx = np.arange(300)
rz = np.full(300, 10)
line = np.stack([rx, rz], 1)[None]
g1 = prop(w1, src, line, models=[vp])
g2 = prop(w2, src, line, models=[vp])
```

<figure class="tut-fig" markdown>
![A 10 Hz Ricker wavelet and the airgun-like wavelet with a sharp pulse at 40 ms and two smaller ones at 140 and 240 ms](fig2_wavelets.webp)
<figcaption>The two wavelets.</figcaption>
</figure>

<figure class="tut-fig" markdown>
![Two shot gathers of the same model. With the bubble wavelet the direct wave and the reflection each appear three times](fig3_gathers.webp)
<figcaption>Two shot gathers of the same model, one per wavelet.</figcaption>
</figure>

On the right, the direct wave and the reflection each appear three times, 0.1 s
apart, which is the interval between the bubble pulses.

Every event in a record is a copy of the wavelet, so whatever the wavelet
contains, the record contains too. For the same reason, an inversion must use
the wavelet of the field data. With the wrong one, no change to the model will
make the data fit. A later tutorial shows how to estimate the wavelet from field
data.

Each shot can have its own wavelet: pass an array of shape `(shots, nt)`.

!!! try "Try it"
    - Change the delay of 0.05 to 0.08. The wavelet starts at −0.02 of its peak
      and the jitter is gone.
    - Change `f=10` to `f=5` in the loop and keep the 0.1 s delay. A 5 Hz
      wavelet is twice as long, so it starts at −0.33 of its peak again, like
      the green curve.

## Further reading

- [All `PropTorch` arguments](https://sweepx.deepwave.group/solver/user-guide/proptorch-arguments/)
- [Source code on GitHub](https://github.com/DeepWave-KAUST/sweepx)
