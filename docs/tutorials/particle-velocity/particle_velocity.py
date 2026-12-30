# sweepx tutorial 15: recording particle velocity.
# Every code block of the page, in order, plus the checks and the figure code
# that the page leaves out (between "Not shown on the page" and "End").
# Run: python particle_velocity.py   (writes the figures next to the script)

# ===== First-order acoustic equation, three components =====
import numpy as np, torch
from sweep.equations import Acoustic1st
from sweep.propagator.torch import PropTorch
from sweep.signal import ricker
if torch.cuda.is_available():
    dev = "cuda"
elif torch.backends.mps.is_available():
    dev = "mps"  # Apple GPU
else:
    dev = "cpu"

nz, nx = 100, 200
vp = torch.full((nz, nx), 2000.0,
                device=dev)
rho = torch.full((nz, nx), 1000.0,
                 device=dev)
t = np.arange(600) * 1e-3
w = ricker(t - 0.1, f=10)
src = np.array([[100, 30]])
xx, zz = np.meshgrid(np.arange(nx),
                     np.arange(nz))
rec = np.stack([xx, zz], -1)
rec = rec.reshape(1, -1, 2)

eq = Acoustic1st(backend="torch",
                 device=dev)
kinds = ["p", "vx", "vz"]  # what to record
prop = PropTorch(eq, dh=10.0, dt=1e-3,
                 shape=(nz, nx),
                 receiver_type=kinds,
                 device=dev)
d = prop(w, src, rec, models=[vp, rho])
print(d.shape)

# ===== The ratio of velocity to pressure =====
d = d[0].cpu().numpy()
d = d.reshape(600, nz, nx, 3)
# receiver 400 m below the source
p, vz = d[:, 70, 100, 0], d[:, 70, 100, 2]
print(np.abs(vz).max() * 1000 * 2000
      / np.abs(p).max())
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
C1, C2, CM_WAVE = "#1f77b4", "#d62728", "seismic"


def save(fig, name):
    fig.savefig(name)
    plt.close(fig)
    print("saved", name)


it = 350
fig, axes = plt.subplots(3, 1, figsize=(W, 5.6), sharex=True)
cp = np.abs(d[it, :, :, 0]).max() * 0.8
cv = np.abs(d[it, :, :, 1:]).max() * 0.8
for ax, j, name in zip(axes, range(3), ("pressure p", "velocity vx", "velocity vz")):
    c = cp if j == 0 else cv
    ax.imshow(d[it, :, :, j], cmap=CM_WAVE, vmin=-c, vmax=c, extent=[0, 2, 1, 0])
    ax.plot(1.0, 0.3, "*", color="k", ms=8)
    ax.set_title(name)
    ax.set_ylabel("z (km)")
    ax.set_yticks([0, 0.5, 1])
axes[-1].set_xlabel("x (km)")
save(fig, "fig1_snapshots.png")

zc = 1000 * 2000
spots = [("below", 70, 100, 2, "vz"), ("right", 30, 140, 1, "vx"), ("left", 30, 60, 1, "vx")]
fig, axes = plt.subplots(3, 1, figsize=(W, 4.4), sharex=True, sharey=True)
s = np.abs(d[:, 70, 100, 0]).max()
for ax, (lab, iz, ix, j, comp) in zip(axes, spots):
    ax.plot(t * 1000, d[:, iz, ix, 0] / s, color="0.7", lw=3.2, label="p")
    ax.plot(t * 1000, d[:, iz, ix, j] * zc / s, color=C1 if lab != "left" else C2, lw=1.5,
            label=f"{comp} × ρc")
    ax.set_title(f"{lab}, 400 m")
    ax.set_yticks([0])
    ax.legend(loc="upper right", fontsize=8.5)
axes[-1].set_xlim(150, 450)
axes[-1].set_xlabel("t (ms)")
save(fig, "fig2_traces.png")
for lab, iz, ix, j, comp in spots:
    print(lab, comp, f"{d[:, iz, ix, j][np.abs(d[:, iz, ix, j]).argmax()] * zc / np.abs(d[:, iz, ix, 0]).max():+.3f}")
# ===== End of the hidden part =====
