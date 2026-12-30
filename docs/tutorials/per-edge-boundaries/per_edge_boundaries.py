# sweepx tutorial 9: a boundary for each edge.
# Every code block of the page, in order, plus the checks and the figure code
# that the page leaves out (between "Not shown on the page" and "End").
# Run: python per_edge_boundaries.py   (writes the figures next to the script)

# ===== Four combinations of edges =====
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

n = 100  # 1 km × 1 km
vp = torch.full((n, n), 2000.0, device=dev)
t = np.arange(2000) * 1e-3
w = ricker(t - 0.1, f=10)
src = np.array([[30, 40]])
xx, zz = np.meshgrid(np.arange(n),
                     np.arange(n))
rec = np.stack([xx, zz], -1)
rec = rec.reshape(1, -1, 2)

cases = {
    "absorbing": False,
    "top": True,
    "top + left": ["top", "left"],
    "closed box": ["top", "bottom",
                   "left", "right"],
}
field = {}
for name, fs in cases.items():
    prop = PropTorch(
        Acoustic(device=dev), shape=(n, n),
        dh=10.0, dt=1e-3, free_surface=fs,
        device=dev)
    d = prop(w, src, rec, models=[vp])
    d = d[0, :, :, 0].cpu().numpy()
    field[name] = d
# ===== Not shown on the page: checks and figures =====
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
C1, C2, C3, CM_WAVE = "#1f77b4", "#d62728", "#2ca02c", "seismic"


def save(fig, name):
    fig.savefig(name)
    plt.close(fig)
    print("saved", name)


f = {k: v.reshape(len(t), n, n) for k, v in field.items()}
it = 500
cv = np.abs(f["absorbing"][it]).max() * 0.8
fig, axes = plt.subplots(2, 2, figsize=(W, 4.3), sharex=True, sharey=True)
for ax, name in zip(axes.flat, cases):
    ax.imshow(f[name][it], cmap=CM_WAVE, vmin=-cv, vmax=cv, extent=[0, 1, 1, 0])
    ax.set_title(name)
    ax.set_xticks([0, 0.5, 1]); ax.set_yticks([0, 0.5, 1])
for ax in axes[1]:
    ax.set_xlabel("x (km)")
for ax in axes[:, 0]:
    ax.set_ylabel("z (km)")
save(fig, "fig1_snapshots.png")

fig, ax = plt.subplots(figsize=(W, 2.9))
cols = {"absorbing": "0.5", "top": C1, "top + left": C3, "closed box": C2}
ref = np.sqrt((f["absorbing"] ** 2).mean(axis=(1, 2))).max()
for name in cases:
    rms = np.sqrt((f[name] ** 2).mean(axis=(1, 2))) / ref
    ax.semilogy(t, rms, color=cols[name], label=name, lw=1.5)
    print(name, " ".join(f"{rms[int(s / 1e-3)]:.1e}" for s in (0.5, 1.0, 1.5, 1.99)))
ax.set_ylim(1e-6, 3)
ax.set_xlim(0, 2)
ax.set_xlabel("t (s)")
ax.set_ylabel("wavefield rms")
ax.legend(loc="lower left", ncol=2, fontsize=9)
save(fig, "fig2_rms.png")
# ===== End of the hidden part =====
