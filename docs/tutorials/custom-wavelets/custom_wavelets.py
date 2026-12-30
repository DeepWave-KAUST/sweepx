# sweepx tutorial 11: wavelet delay and custom wavelets.
# Every code block of the page, in order, plus the checks and the figure code
# that the page leaves out (between "Not shown on the page" and "End").
# Run: python custom_wavelets.py   (writes the figures next to the script)

# ===== Three delays =====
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

# ===== A wavelet of your own =====
w1 = ricker(t - 0.1, f=10)
w2 = ricker(t - 0.04, f=30)  # main pulse
w2 += 0.4 * ricker(t - 0.14, f=20)  # bubble
w2 += 0.2 * ricker(t - 0.24, f=20)

rx = np.arange(300)
rz = np.full(300, 10)
line = np.stack([rx, rz], 1)[None]
g1 = prop(w1, src, line, models=[vp])
g2 = prop(w2, src, line, models=[vp])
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
C1, C2, C3, CM_GATHER = "#1f77b4", "#d62728", "#2ca02c", "gray"

def clip(a, q=99.0):
    return float(np.percentile(np.abs(a), q)) or 1.0


def save(fig, name):
    fig.savefig(name)
    plt.close(fig)
    print("saved", name)


cols = {0.0: C2, 0.05: C3, 0.1: C1}
fig, axes = plt.subplots(2, 1, figsize=(W, 4.4))
for t0 in (0.0, 0.05, 0.1):
    w = ricker(t - t0, f=10)
    axes[0].plot(t * 1000, w, color=cols[t0], label=f"t - {t0:g}")
    y = trace[t0]
    axes[1].plot(t * 1000, y / np.abs(trace[0.1]).max(), color=cols[t0])
axes[0].set_xlim(0, 300); axes[0].set_title("source wavelet")
axes[0].legend(loc="upper right", fontsize=9)
axes[0].set_xlabel("t (ms)")
axes[1].set_xlim(0, 700); axes[1].set_title("recorded 500 m away")
axes[1].set_xlabel("t (ms)")
for ax in axes:
    ax.set_yticks([0])
save(fig, "fig1_delay.png")
for t0 in (0.0, 0.05, 0.1):
    y = trace[t0]
    print(t0, "peak", f"{np.abs(y).max():.3f}", "tail mean(0.8-1s)", f"{y[t > 0.8].mean():+.4f}")

d1 = g1[0, :, :, 0].cpu().numpy(); d2 = g2[0, :, :, 0].cpu().numpy()
fig, axes = plt.subplots(1, 2, figsize=(W, 4.4), sharey=True)
for ax, d, name in zip(axes, (d1, d2), ("Ricker 10 Hz", "with bubbles")):
    cv = clip(d[t > 0.45], 99.5)
    ax.imshow(d, cmap=CM_GATHER, vmin=-cv, vmax=cv, aspect="auto", extent=[0, 1.5, t[-1], 0])
    ax.set_title(name)
    ax.set_xlabel("x (km)")
axes[0].set_ylabel("t (s)")
save(fig, "fig3_gathers.png")

fig, ax = plt.subplots(figsize=(W, 1.9))
ax.plot(t * 1000, w1, color="0.6", label="Ricker 10 Hz")
ax.plot(t * 1000, w2, color=C1, label="with bubbles")
ax.set_xlim(0, 350); ax.set_yticks([0]); ax.set_xlabel("t (ms)")
ax.legend(loc="upper right", fontsize=9)
save(fig, "fig2_wavelets.png")
# ===== End of the hidden part =====
