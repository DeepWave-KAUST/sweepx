# sweepx tutorial 13: moving acquisition.
# Every code block of the page, in order, plus the checks and the figure code
# that the page leaves out (between "Not shown on the page" and "End").
# Run: python moving_acquisition.py   (writes the figures next to the script)

# ===== An anticline =====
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

# ===== A streamer: the receivers move with the ship =====
sx = np.arange(110, 290, 6)  # 30 shots
src = np.stack([sx, np.full(30, 2)], 1)

off = np.arange(10, 101, 2)  # offsets
rx = sx[:, None] - off[None, :]  # behind
rz = np.full_like(rx, 2)
rec = np.stack([rx, rz], -1)
print(src.shape, rec.shape)

# ===== All 30 shots in one call =====
t = np.arange(1500) * 1e-3
w = ricker(t - 0.1, f=12)
eq = Acoustic(device=dev)
prop = PropTorch(eq, dh=10.0,
                 dt=1e-3, shape=(nz, nx))
d = prop(w, src, rec, models=[vp])
print(d.shape)
# ===== Not shown on the page: timing =====
import time
t0 = time.perf_counter(); prop(w, src, rec, models=[vp]); print(f"30 shots {time.perf_counter() - t0:.2f} s")
t0 = time.perf_counter(); prop(w, src[:1], rec[:1], models=[vp]); print(f"1 shot {time.perf_counter() - t0:.2f} s")
# ===== End of the hidden part =====

# ===== Fixed receivers =====
gx = np.arange(0, nx, 2)  # the whole line
gz = np.full_like(gx, 2)
fixed = np.stack([gx, gz], -1)
# the same coordinates for every shot
fixed = np.tile(fixed, (30, 1, 1))
print(fixed.shape)
# ===== Not shown on the page: figures =====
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
C1, C2, CM_MODEL, CM_GATHER = "#1f77b4", "#d62728", "viridis", "gray"

def clip(a, q=99.0):
    return float(np.percentile(np.abs(a), q)) or 1.0


def save(fig, name):
    fig.savefig(name)
    plt.close(fig)
    print("saved", name)


d = d[..., 0].cpu().numpy()   # (30, nt, 46)
# Figure 1: the layout, one row per shot
fig, axes = plt.subplots(1, 2, figsize=(W, 3.6), sharey=True)
for ax, R, name in zip(axes, (rec, fixed), ("streamer", "fixed receivers")):
    for k in range(30):
        ax.plot(R[k, :, 0] * 0.01, np.full(R.shape[1], k), "|", color="0.55", ms=3.5, mew=0.8)
        ax.plot(sx[k] * 0.01, k, "*", color=C2, ms=6)
    ax.set_title(name)
    ax.set_xlabel("x (km)")
    ax.set_xlim(0, 3)
axes[0].set_ylabel("shot number")
axes[0].invert_yaxis()
save(fig, "fig1_layout.png")

# Figures 2 and 3: the model; shot 15 and the near-offset section
fig, ax = plt.subplots(figsize=(W, 1.7))
ax.imshow(vp.cpu().numpy() / 1000, cmap=CM_MODEL, extent=[0, 3, 1, 0], aspect="auto")
ax.plot(sx * 0.01, np.full(30, 0.02), "*", color=C2, ms=5)
ax.set_xlabel("x (km)"); ax.set_ylabel("z (km)")
save(fig, "fig2_model.png")

k = 15
fig, axes = plt.subplots(1, 2, figsize=(W, 3.9), sharey=True)
g = d[k]
cv = clip(g[t > 0.35], 99)
axes[0].imshow(g, cmap=CM_GATHER, vmin=-cv, vmax=cv, aspect="auto",
               extent=[off[0] * 0.01, off[-1] * 0.01, t[-1], 0])
axes[0].set_title(f"shot {k}")
axes[0].set_xlabel("offset (km)")
axes[0].set_ylabel("t (s)")
near = d[:, :, 0].T            # nearest trace of every shot
mid = (sx - off[0] / 2) * 0.01
cv2 = clip(near[t > 0.35], 99)
axes[1].imshow(near, cmap=CM_GATHER, vmin=-cv2, vmax=cv2, aspect="auto",
               extent=[mid[0], mid[-1], t[-1], 0])
axes[1].set_title("nearest trace")
axes[1].set_xlabel("x (km)")
save(fig, "fig3_gathers.png")
# ===== End of the hidden part =====
