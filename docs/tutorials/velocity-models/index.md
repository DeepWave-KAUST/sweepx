---
title: Where velocity models come from
template: tutorial.html
tutorial: 14
part: Acoustic modelling
summary: >-
  Build your own, use a standard one, or read a file. sweep ships with Marmousi
  and Overthrust; with raw binary files, watch out for the axis order.
description: >-
  sweepx tutorial 14: load Marmousi and Overthrust from sweep.datasets, fire a
  shot, and read NumPy and raw binary velocity models in the right axis order.
hero: fig1_marmousi.webp
hero_alt: >-
  Three versions of the Marmousi velocity model: the true one with faults and
  folded layers, a smoothed one, and one that only increases with depth.
hero_caption: >-
  The Marmousi model: the true, the smooth and the linear version.
runs: CPU, about 30 s
tested: sweep-solver 0.3.8 · sweepx 0.4.3
script: velocity_models.py
zh: "https://mp.weixin.qq.com/s?__biz=Mzg3MTg5MjE5OA==&mid=2247484071&idx=1&sn=73b73dfe9b31dd9ae15bd07123995568"
zh_source: s14_models
next: >-
  Record more than pressure: particle velocity.
---

The models so far were all homemade: uniform, two layers, one anticline. They
are easy to understand, but the subsurface is much more complicated.

To test a method, write a paper or compare results, people use a few well-known
**standard models**. This tutorial shows how to load them, and how to read a
model file of your own.

## Models that come with sweep

```python
from sweep import datasets
for name in datasets.available():
    print(name)
```

```text
('bp-2004', '2d-acoustic')
('bp-2007-tti', '2d-tti')
('chevron-fwi-2014', '2d-elastic-data')
('hess-vti', '2d-vti')
('kentland', '2d-land-data')
('marmousi', '2d-acoustic')
('marmousi', '2d-demo')
('marmousi2', '2d-elastic')
('overthrust', '2d-demo')
('overthrust', '3d-acoustic')
('poland-line-001', '2d-land-data')
('romanche', '2d-marine-data')
('seg-eage-salt', '3d-acoustic')
('subridge', '3d-global-data')
('subridge', '3d-global-model')
('sudbury-ln182', '2d-land-data')
('utah-forge', '2d-land-data')
('utah-forge', '3d-land-data')
('viking', '2d-marine-data')
```

There are two kinds:

- The two marked `2d-demo`, Marmousi and a 2-D slice of Overthrust, are
  installed with sweep. They need no download.
- The others are full-size standard models and open data sets. They are
  downloaded and cached the first time you use them, which needs
  `pip install "sweep-solver[datasets]"`.

The list grows with each release; this is the one in 0.3.8. Every entry comes
with its source and its license; `datasets.info("marmousi")` shows them, so you
know what to cite.

## Load Marmousi

Marmousi is the most widely used of these models. The Institut Français du
Pétrole designed it in 1988, basing it on a basin in West Africa. It has faults,
anticlines, dipping layers and a pocket of slow gas sand. The version in sweep
is the improved Marmousi2,
downsampled:

```python
vp = datasets.load_marmousi("vp_true")
print(vp.shape, vp.min(), vp.max())
smooth = datasets.load_marmousi("vp_smooth")
linear = datasets.load_marmousi("vp_linear")
```

```text
(281, 1361) 1028.0 4700.0
```

281 rows and 1361 columns on a 12.5 m grid make a model 3.5 km deep and 17 km
wide. The lowest velocity, 1028 m/s, is the gas sand.

Besides the true model there are the two other versions in the figure at the
top: the smoothed `vp_smooth`, and `vp_linear`, which only increases with depth.
They serve as starting models for full-waveform inversion in later tutorials.
Density and shear velocity are there too, as `rho_true` and `vs_true`.

## Fire a shot

What you get is a NumPy array, no different from the models you built yourself.
Fire a shot in the middle of the line:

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

nz, nx = vp.shape  # 12.5 m grid
t = np.arange(3000) * 1e-3
w = ricker(t - 0.2, f=5)
src = np.array([[680, 2]])  # mid-line
rx = np.arange(nx)
rec = np.stack([rx, np.full(nx, 2)], 1)
eq = Acoustic(device=dev)
prop = PropTorch(eq, dh=12.5,
                 dt=1e-3, shape=(nz, nx))
v = torch.tensor(vp, device=dev)
d = prop(w, src, rec[None], models=[v])
```

<figure class="tut-fig" markdown>
![A shot gather over Marmousi: a strong direct wave with many curved and crossing reflections and diffractions below it](fig2_shot.webp)
<figcaption>One shot over the Marmousi model.</figcaption>
</figure>

The record is far richer than those of the simple models. Besides the direct
wave it has reflections from layer after layer and diffractions from the faults,
all crossing each other.

## Read your own file

Three formats are common:

- `.npy`: read it with `np.load`.
- Raw binary: just the numbers, with no header to describe them. Read it with
  `np.fromfile` and supply the shape yourself.
- SEG-Y: the industry-standard format, covered in Part 7.

The usual mistake with raw binary is the **axis order**. sweep wants an array of
shape `(nz, nx)`, with depth first and horizontal position second. Many
programs, especially those in Fortran, write a model column by column, so depth
varies fastest. Suppose `vp.bin` holds Marmousi in that order. Read it both ways:

```python
raw = np.fromfile("vp.bin", np.float32)
wrong = raw.reshape(nz, nx)    # swapped
right = raw.reshape(nx, nz).T  # x, then z
print(np.array_equal(right, vp))
```

```text
True
```

The wrong order gives this:

<figure class="tut-fig" markdown>
![The model read with the axes swapped: thin horizontal stripes with no recognizable structure](fig3_wrong.webp)
<figcaption>The model read in the wrong axis order.</figcaption>
</figure>

So **plot a model before you use it**. Check the byte order as well: some old
programs write big-endian numbers, which need `np.fromfile(..., ">f4")`.

!!! try "Try it"
    - Load Overthrust with `datasets.load_overthrust_2d("true")` and fire a shot
      over it. Its grid spacing is 25 m, so set `dh=25.0`, and its middle is
      column 400, so change the 680 in `src` to 400. The model reaches 6000 m/s;
      add `max_vel=6000` to the `prop` call so that the absorbing layer is tuned
      to that velocity.
    - Fire the shot over `vp_smooth` instead of `vp_true`. After 1.5 s, the
      traces near the source are more than 20 times weaker: a smooth model has
      almost nothing to reflect from.

## Further reading

- [All `PropTorch` arguments](https://sweepx.deepwave.group/solver/user-guide/proptorch-arguments/)
- [Source code on GitHub](https://github.com/DeepWave-KAUST/sweepx)
