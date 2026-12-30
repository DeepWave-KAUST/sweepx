# sweepx tutorial 14: where velocity models come from.
# Every code block of the page, in order, plus the checks and the figure code
# that the page leaves out (between "Not shown on the page" and "End").
# Run: python velocity_models.py   (writes the figures next to the script)

# ===== The models that come with sweep =====
from sweep import datasets
for name in datasets.available():
    print(name)

# ===== Load Marmousi =====
vp = datasets.load_marmousi("vp_true")
print(vp.shape, vp.min(), vp.max())
smooth = datasets.load_marmousi("vp_smooth")
linear = datasets.load_marmousi("vp_linear")

# ===== Fire a shot =====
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
# ===== Not shown on the page: write a binary file with z varying fastest =====
vp.T.tofile("vp.bin")
# ===== End of the hidden part =====

# ===== Read your own binary file =====
raw = np.fromfile("vp.bin", np.float32)
wrong = raw.reshape(nz, nx)    # swapped
right = raw.reshape(nx, nz).T  # x, then z
print(np.array_equal(right, vp))
# ===== Not shown on the page: figures =====
import os
os.remove("vp.bin")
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
CM_MODEL, CM_GATHER = "viridis", "gray"

def clip(a, q=99.0):
    return float(np.percentile(np.abs(a), q)) or 1.0


def save(fig, name):
    fig.savefig(name)
    plt.close(fig)
    print("saved", name)


ext = [0, nx * 12.5 / 1000, nz * 12.5 / 1000, 0]
fig, axes = plt.subplots(3, 1, figsize=(W, 3.7), sharex=True)
for ax, m, name in zip(axes, (vp, smooth, linear), ("true", "smooth", "linear")):
    im = ax.imshow(m / 1000, cmap=CM_MODEL, vmin=1.5, vmax=4.7, extent=ext, aspect="auto")
    ax.set_title(name)
    ax.set_ylabel("z (km)")
    ax.set_yticks([0, 3])
axes[-1].set_xlabel("x (km)")
cb = fig.colorbar(im, ax=axes, orientation="horizontal", shrink=0.8, pad=0.02, aspect=30)
cb.set_label("vp (km/s)")
save(fig, "fig1_marmousi.png")

g = d[0, :, :, 0].cpu().numpy()
fig, ax = plt.subplots(figsize=(W, 4.0))
cv = clip(g[t > 1.0], 99)
ax.imshow(g, cmap=CM_GATHER, vmin=-cv, vmax=cv, aspect="auto",
          extent=[0, nx * 12.5 / 1000, t[-1], 0])
ax.set_xlabel("x (km)"); ax.set_ylabel("t (s)")
save(fig, "fig2_shot.png")

fig, ax = plt.subplots(figsize=(W, 1.5))
ax.imshow(wrong / 1000, cmap=CM_MODEL, vmin=1.5, vmax=4.7, extent=ext, aspect="auto")
ax.set_title("wrong axis order")
ax.set_yticks([0, 3]); ax.set_ylabel("z (km)"); ax.set_xlabel("x (km)")
save(fig, "fig3_wrong.png")
# ===== End of the hidden part =====
