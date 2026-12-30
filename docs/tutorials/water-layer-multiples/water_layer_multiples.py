# sweepx tutorial 8: water-layer multiples.
# Every code block of the page, in order, plus the checks and the figure code
# that the page leaves out (between "Not shown on the page" and "End").
# Run: python water_layer_multiples.py   (writes the figures next to the script)

# ===== The sea surface off and on =====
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

nz, nx, dh = 300, 400, 5.0
vp = torch.full((nz, nx), 1500.0,
                device=dev)
vp[60:] = 3500.0  # 300 m deep, hard floor
t = np.arange(6000) * 5e-4  # dt 0.5 ms
w = ricker(t - 0.1, f=15)
src = np.array([[200, 2]])
rx = np.arange(nx)
rz = np.full(nx, 2)
rec = np.stack([rx, rz], 1)[None]

gather = {}
for fs in (False, True):
    prop = PropTorch(
        Acoustic(device=dev),
        shape=(nz, nx), dh=dh, dt=5e-4,
        free_surface=fs)
    d = prop(w, src, rec, models=[vp])
    gather[fs] = d[0, :, :, 0].cpu().numpy()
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
C1, CM_GATHER = "#1f77b4", "gray"

def clip(a, q=99.0):
    return float(np.percentile(np.abs(a), q)) or 1.0


def save(fig, name):
    fig.savefig(name)
    plt.close(fig)
    print("saved", name)


g0, g1 = gather[False], gather[True]
# Multiples on the zero-offset trace: peaks near 0.5, 0.9, 1.3 ... s
tr = g1[:, 200]
for k in range(1, 6):
    tc = 0.1 + k * 0.4
    win = (t > tc - 0.08) & (t < tc + 0.08)
    i = np.argmax(np.abs(tr * win))
    print(k, f"t={t[i]:.3f}s amp={tr[i]:+.4f}")

x_km = rx * dh / 1000
cv = clip(g1[t > 0.7], 99.5)
fig, axes = plt.subplots(1, 2, figsize=(W, 4.6), sharey=True)
for ax, (fs, name) in zip(axes, [(False, "no sea surface"), (True, "with sea surface")]):
    ax.imshow(gather[fs], cmap=CM_GATHER, vmin=-cv, vmax=cv, aspect="auto",
              extent=[0, x_km[-1], t[-1], 0])
    ax.set_title(name)
    ax.set_xlabel("x (km)")
    ax.set_xticks([0, 1, 2])
axes[0].set_ylabel("t (s)")
save(fig, "fig1_gathers.png")

fig, ax = plt.subplots(figsize=(W, 2.7))
ax.plot(t, tr / np.abs(tr[t > 0.3]).max(), color=C1, lw=1.4)
for k in range(1, 7):
    ax.axvline(0.1 + k * 0.4, color="0.75", ls=":", lw=1, zorder=0)
ax.set_xlim(0.3, 2.8); ax.set_ylim(-1.1, 1.1)
ax.set_yticks([])
ax.set_xlabel("t (s)")
ax.set_title("zero-offset trace, with sea surface")
save(fig, "fig2_trace.png")
# ===== End of the hidden part =====
