# sweepx tutorial 18: wavefield snapshots and animations.
# Every code block of the page, in order, plus the checks and the figure code
# that the page leaves out (between "Not shown on the page" and "End").
# Run: python wavefield_snapshots.py   (writes the figures next to the script)

# ===== Store snapshots on Marmousi =====
import numpy as np, torch
from sweep import datasets
from sweep.equations import Acoustic
from sweep.propagator.torch import PropTorch
from sweep.signal import ricker
if torch.cuda.is_available():
    dev = "cuda"
elif torch.backends.mps.is_available():
    dev = "mps"  # Apple GPU
else:
    dev = "cpu"

vp = datasets.load_marmousi("vp_true")
vp = vp[:, 400:880]  # a 6 km wide piece
nz, nx = vp.shape
t = np.arange(2500) * 1e-3
w = ricker(t - 0.15, f=8)
src = np.array([[240, 2]])

# a receiver every 3 grid points
zs = np.arange(0, nz, 3)
xs = np.arange(0, nx, 3)
xx, zz = np.meshgrid(xs, zs)
rec = np.stack([xx, zz], -1)
rec = rec.reshape(1, -1, 2)
eq = Acoustic(device=dev)
prop = PropTorch(eq, dh=12.5,
                 dt=1e-3, shape=(nz, nx))
v = torch.tensor(vp, device=dev)
d = prop(w, src, rec, models=[v])
snaps = d[0, :, :, 0].cpu().numpy()
snaps = snaps.reshape(-1, len(zs), len(xs))
print(snaps.shape)
print(snaps.nbytes / 1e6, "MB")

# ===== Make an animation =====
import matplotlib.pyplot as plt
from matplotlib import animation

c = np.abs(snaps[600]).max() * 0.3
ext = [0, 6, 3.5, 0]  # in km
fig, ax = plt.subplots(figsize=(4, 2.6),
                       layout="constrained")
ax.imshow(vp, cmap="gray_r", extent=ext,
          alpha=0.5)  # model underneath
im = ax.imshow(snaps[0], cmap="seismic",
               vmin=-c, vmax=c, extent=ext)
ax.set_xlabel("x (km)")
ax.set_ylabel("z (km)")

def update(k):
    s = snaps[k]
    im.set_data(s)
    # weak = transparent: the model shows
    a = np.clip(np.abs(s) / c, 0, 1)
    im.set_alpha(a)
    return [im]

frames = range(0, 2500, 25)  # 1 frame in 25
ani = animation.FuncAnimation(
    fig, update, frames=frames)
gif = animation.PillowWriter(fps=12)
ani.save("wave.gif", writer=gif, dpi=130)
# ===== Not shown on the page: the figure at the top =====
# Figure style of the series (phone-first: 4-inch figures, 11 pt text)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({
    "font.size": 11, "axes.titlesize": 11.5, "axes.titlelocation": "left",
    "axes.labelsize": 11, "xtick.labelsize": 10, "ytick.labelsize": 10,
    "legend.fontsize": 9.5, "legend.framealpha": 0.9, "lines.linewidth": 1.8,
    "savefig.dpi": 250, "figure.constrained_layout.use": True,
})
W = 4.0


def save(fig, name):
    fig.savefig(name)
    plt.close(fig)
    print("saved", name)


import os
print("gif", f"{os.path.getsize('wave.gif') / 1e6:.1f} MB")

ext = [0, nx * 12.5 / 1000, nz * 12.5 / 1000, 0]
vsub = vp[::3, ::3]
fig, axes = plt.subplots(2, 2, figsize=(W, 2.9), sharex=True, sharey=True)
for ax, ts in zip(axes.flat, (0.6, 1.0, 1.5, 2.2)):
    s = snaps[int(ts / 1e-3)]
    cc = np.abs(s).max() * 0.35
    ax.imshow(vsub, cmap="gray_r", extent=ext, aspect="auto", alpha=0.55)
    a = np.clip(np.abs(s) / cc, 0, 1) ** 0.7
    ax.imshow(s, cmap="seismic", vmin=-cc, vmax=cc, extent=ext, aspect="auto", alpha=a)
    ax.set_title(f"{ts:g} s")
    ax.set_xticks([0, 3, 6]); ax.set_yticks([0, 3])
for ax in axes[1]:
    ax.set_xlabel("x (km)")
for ax in axes[:, 0]:
    ax.set_ylabel("z (km)")
save(fig, "fig1_snapshots.png")
# ===== End of the hidden part =====
