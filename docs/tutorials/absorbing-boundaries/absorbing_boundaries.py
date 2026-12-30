# sweepx tutorial 6: absorbing boundaries.
# Every code block of the page, in order, plus the checks and the figure code
# that the page leaves out (between "Not shown on the page" and "End").
# Run: python absorbing_boundaries.py   (writes the figures next to the script)

# ===== Three absorbing-layer thicknesses =====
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

nz, nx = 100, 200
vp = torch.full((nz, nx), 2000.0,
                device=dev)
t = np.arange(500) * 1e-3
w = ricker(t - 0.1, f=10)
src = np.array([[100, 50]])  # the centre

xx, zz = np.meshgrid(np.arange(nx),
                     np.arange(nz))
rec = np.stack([xx, zz], -1)
rec = rec.reshape(1, -1, 2)

snap = {}
for n in (0, 5, 50):  # absorbing layers
    eq = Acoustic(device=dev)
    prop = PropTorch(eq, abcn=n,
                     shape=(nz, nx),
                     dh=10.0, dt=1e-3)
    d = prop(w, src, rec, models=[vp])
    d = d[0, 450, :, 0]  # field at 0.45 s
    d = d.cpu().numpy()
    snap[n] = d.reshape(nz, nx)
# ===== Not shown on the page: size of the reflection and run time =====
import time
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


t = np.arange(800) * 1e-3
w = ricker(t - 0.1, f=10)
line = np.stack([np.arange(nx), np.full(nx, 50)], 1)[None]   # a line through the source
P = 200
vp_big = torch.full((nz + 2 * P, nx + 2 * P), 2000.0, device=dev)
ref = PropTorch(Acoustic(device=dev), shape=vp_big.shape, dh=10.0, dt=1e-3, device=dev)(
    w, src + P, line + P, models=[vp_big])[0, :, :, 0].cpu().numpy()
amp = np.abs(ref[:, :20]).max()          # direct wave near the left edge
refl, cost = {}, {}
for n in (0, 5, 10, 15, 20, 30, 50):
    prop = PropTorch(Acoustic(device=dev), shape=(nz, nx), dh=10.0, dt=1e-3, abcn=n, device=dev)
    d = prop(w, src, line, models=[vp])[0, :, :, 0].cpu().numpy()
    refl[n] = np.abs(d - ref)[:, :20].max() / amp   # reflection at the same place
    t0 = time.perf_counter()
    for _ in range(5):
        prop(w, src, line, models=[vp])
    cost[n] = (time.perf_counter() - t0) / 5
    print(n, f"reflection {refl[n]:.3e}  time {cost[n]:.3f} s")

# Figure 1: wavefield at 0.45 s for the three thicknesses
fig, axes = plt.subplots(3, 1, figsize=(W, 5.6), sharex=True)
cv = np.abs(snap[50]).max() * 0.7
for ax, n in zip(axes, (0, 5, 50)):
    ax.imshow(snap[n], cmap=CM_WAVE, vmin=-cv, vmax=cv, extent=[0, 2, 1, 0])
    ax.set_title("no absorbing layer" if n == 0 else f"{n} layers")
    ax.set_ylabel("z (km)")
    ax.set_yticks([0, 0.5, 1])
axes[-1].set_xlabel("x (km)")
save(fig, "fig1_snapshots.png")

# Figure 2: edge reflection against thickness
ns = sorted(refl)
fig, ax = plt.subplots(figsize=(W, 2.8))
ax.semilogy(ns, [100 * refl[n] for n in ns], "o-", color=C1)
ax.set_xlabel("absorbing layers (grid points)")
ax.set_ylabel("reflection (%)")
ax.set_xticks([0, 10, 20, 30, 40, 50])
save(fig, "fig2_reflection.png")
# ===== End of the hidden part =====
