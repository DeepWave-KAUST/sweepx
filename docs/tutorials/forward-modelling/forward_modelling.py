# sweepx tutorial 1: acoustic forward modelling.
# Every code block of the page, in order, plus the checks and the figure code
# that the page leaves out (between "Not shown on the page" and "End").
# Run: python forward_modelling.py   (writes fig1-3 next to the script)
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

# ===== One shot over two layers =====
# 1500 m/s on top, 2000 m/s below 400 m
nz, nx = 100, 200
vp = torch.full((nz, nx), 1500.0, device=dev)
vp[40:] = 2000.0

prop = PropTorch(
    Acoustic(spatial_order=8, device=dev),
    shape=(nz, nx), device=dev,
    dh=10.0, dt=1e-3)

# 10 Hz Ricker wavelet, 1500 samples (1.5 s)
t = np.arange(1500) * 1e-3
wave = ricker(t - 0.1, f=10)

# Grid indices, in (x, z) order
src = np.array([[100, 2]])
rx = np.arange(nx)
rec = np.stack([rx, np.full(nx, 2)], axis=1)
rec = rec[None]
print(src.shape, rec.shape)
# (1, 2) (1, 200, 2)

d = prop(wave, src, rec, models=[vp])
print(d.shape)
# torch.Size([1, 1500, 200, 1])
# (shots, time samples, receivers, channels)

# ===== Not shown on the page: checks =====
assert tuple(d.shape) == (1, 1500, 200, 1)
print("impl", prop.impl, "dtype", d.dtype)
gather_single = d[0, :, :, 0].detach().cpu().numpy()
# ===== End of the hidden part =====

# ===== Plot the shot gather =====
import matplotlib.pyplot as plt
# Gather of shot 0, shape (nt, receivers)
g = d[0, :, :, 0].cpu().numpy()
c = np.percentile(np.abs(g), 99)
plt.imshow(g, cmap="gray", aspect="auto",
           vmin=-c, vmax=c)
plt.show()

# ===== Several shots in one call =====
sx = np.array([50, 100, 150])
src3 = np.stack([sx, np.full(3, 2)], axis=1)
rec3 = np.repeat(rec, 3, axis=0)
print(src3.shape, rec3.shape)
# (3, 2) (3, 200, 2)
d3 = prop(wave, src3, rec3, models=[vp])
print(d3.shape)
# torch.Size([3, 1500, 200, 1])

# ===== Not shown on the page: a batch equals single shots =====
assert tuple(d3.shape) == (3, 1500, 200, 1)
diff = (d3[1, :, :, 0].cpu().numpy() - gather_single)
print("batch vs single max|diff|", np.abs(diff).max())
# ===== End of the hidden part =====

# ===== Free surface =====
prop_fs = PropTorch(
    Acoustic(spatial_order=8, device=dev),
    shape=(nz, nx), device=dev,
    dh=10.0, dt=1e-3,
    free_surface=True)
d_fs = prop_fs(wave, src, rec, models=[vp])

# ===== Wavefield snapshots: a receiver on every grid point =====
zz, xx = np.meshgrid(np.arange(nz),
                     np.arange(nx),
                     indexing="ij")
rec_all = np.stack([xx.ravel(), zz.ravel()],
                   axis=1)[None]
print(rec_all.shape)
# (1, 20000, 2)
d_all = prop(wave, src, rec_all, models=[vp])
# Snapshot at t = 0.35 s (step 350)
snap = d_all[0, 350, :, 0].reshape(nz, nx)

# ===== Not shown on the page: the snapshot matches the plotted array =====
assert np.array_equal(snap.cpu().numpy(),
                      d_all[0, 350, :, 0].cpu().numpy().reshape(nz, nx))
# ===== Not shown on the page: the figures of the page =====
import matplotlib
matplotlib.use("Agg")
plt.close("all")
plt.rcParams.update({"font.size": 13})
vp_np = vp.cpu().numpy()

# Figure 1: model and geometry, axes in grid indices
fig, ax = plt.subplots(figsize=(6.4, 3.6), constrained_layout=True)
im = ax.imshow(vp_np, cmap="viridis", aspect="auto",
               extent=[-0.5, nx - 0.5, nz - 0.5, -0.5])
ax.plot(rec[0, ::8, 0], rec[0, ::8, 1], "v", color="w", ms=5, mec="k",
        mew=0.5, label="receivers")
ax.plot(src[0, 0], src[0, 1], "*", color="r", ms=16, mec="k", mew=0.6,
        label="source (100, 2)")
ax.set_xlabel("x (grid index)")
ax.set_ylabel("z (grid index)")
ax.legend(loc="center right", fontsize=10, framealpha=0.9)
cb = fig.colorbar(im, ax=ax, pad=0.02)
cb.set_label("vp (m/s)")
fig.savefig("fig1_geometry.png", dpi=220)
plt.close(fig)

# Figure 2: gathers without / with a free surface, one colour scale
g_fs = d_fs[0, :, :, 0].detach().cpu().numpy()
clip = np.percentile(np.abs(gather_single), 99)
fig, axes = plt.subplots(1, 2, figsize=(6.4, 4.6), sharey=True,
                         constrained_layout=True)
for ax, gg, name in zip(axes, [gather_single, g_fs],
                        ["(a) free_surface=False", "(b) free_surface=True"]):
    ax.imshow(gg, cmap="gray", vmin=-clip, vmax=clip, aspect="auto",
              extent=[-0.5, nx - 0.5, 1.5, 0])
    ax.set_title(name, fontsize=12, loc="left")
    ax.set_xlabel("receiver")
axes[0].set_ylabel("t (s)")
fig.savefig("fig2_gathers.png", dpi=220)
plt.close(fig)

# Figure 3: snapshots at three times
all_np = d_all[0, :, :, 0].detach().cpu().numpy()
fig, axes = plt.subplots(3, 1, figsize=(6.4, 7.2), sharex=True,
                         constrained_layout=True)
for ax, it in zip(axes, [200, 350, 500]):
    s = all_np[it].reshape(nz, nx)
    c = np.percentile(np.abs(all_np[200:501]), 99.5)
    ax.imshow(s, cmap="seismic", vmin=-c, vmax=c, aspect="auto",
              extent=[-0.5, nx - 0.5, nz - 0.5, -0.5])
    ax.axhline(39.5, color="k", lw=0.6, ls="--")
    ax.set_title(f"t = {it * 1e-3:.2f} s", fontsize=12, loc="left")
    ax.set_ylabel("z")
axes[-1].set_xlabel("x")
fig.savefig("fig3_snapshots.png", dpi=220)
plt.close(fig)
print("saved figures")
# ===== End of the hidden part =====
