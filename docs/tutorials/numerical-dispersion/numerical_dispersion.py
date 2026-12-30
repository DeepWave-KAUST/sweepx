# sweepx tutorial 3: what numerical dispersion looks like.
# Every code block of the page, in order, plus the checks and the figure code
# that the page leaves out (between "Not shown on the page" and "End").
# Run: python numerical_dispersion.py   (writes the figures next to the script)

# ===== The same problem on three grids =====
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

dt, nt = 1e-3, 300
t = np.arange(nt) * dt
w = ricker(t - 0.06, f=20)  # 20 Hz peak

def run(dh):
    n = int(1200 / dh) + 1   # 1200 m square
    vp = torch.full((n, n), 2000.0,
                    device=dev)
    eq = Acoustic(device=dev)
    prop = PropTorch(eq, dh=dh,
                     shape=(n, n), dt=dt)
    c = n // 2               # centre point
    g = np.arange(n)
    xx, zz = np.meshgrid(g, g)
    rec = np.stack([xx, zz], -1)  # receiver
    rec = rec.reshape(1, -1, 2)   # per node
    d = prop(w, np.array([[c, c]]), rec,
             models=[vp])
    d = d[0, :, :, 0].cpu().numpy()
    return d.reshape(nt, n, n)  # (t, z, x)

wf = {dh: run(dh) for dh in (5, 10, 20)}
# ===== Not shown on the page: checks and figures =====
import time
for dh, a in wf.items():
    assert np.isfinite(a).all(), dh
t0 = time.perf_counter(); [run(k) for k in (5, 10, 20)]
print(f"all three {time.perf_counter() - t0:.2f} s")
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


# Figure 1: wavefield at 0.3 s on the 5 m and 20 m grids, one quarter of it
fig, axes = plt.subplots(1, 2, figsize=(W, 2.3), sharey=True)
for ax, dh in zip(axes, (5, 20)):
    a = wf[dh][-1]
    n = a.shape[0]; c = n // 2
    q = a[: c + 1, c:]
    cv = np.abs(a).max() * 0.6       # each grid scaled by its own maximum
    ax.imshow(q, cmap=CM_WAVE, vmin=-cv, vmax=cv, extent=[0, 600, 0, 600],
              interpolation="nearest")
    ax.set_title(f"dh = {dh} m")
    ax.set_xticks([0, 300, 600]); ax.set_yticks([0, 300, 600])
axes[0].set_ylabel("up (m)")
fig.supxlabel("right of the source (m)", fontsize=11)
save(fig, "fig1_snapshots.png")

# Figure 2: traces 300 m from the source
cols = {5: C1, 10: C3, 20: C2}
fig, ax = plt.subplots(figsize=(W, 2.8))
pk = {}
for dh in (5, 10, 20):
    a = wf[dh]; c = a.shape[1] // 2
    tr = a[:, c, c + int(300 / dh)]
    pk[dh] = t[np.argmax(tr)]
    ax.plot(t, tr / np.abs(tr).max(), color=cols[dh], lw=2.6 if dh == 5 else 1.6,
            label=f"{dh} m")
ax.set_xlim(0.15, 0.30)
ax.set_xticks([0.15, 0.20, 0.25, 0.30])
ax.set_yticks([])
ax.set_xlabel("t (s)")
ax.legend(loc="upper right", title="dh")
save(fig, "fig2_traces.png")
print("peak times", pk)

# Figure 3: one wave on two grids, spacing 1/10 and 1/3 of the wavelength
lam = 1.0
xf = np.linspace(0, 2 * lam, 1000)
def wave(x):
    return np.cos(2 * np.pi * (x - lam) / lam)
fig, axes = plt.subplots(2, 1, figsize=(W, 3.4), sharex=True, sharey=True)
for ax, N, tag in zip(axes, (10, 3), ("a", "b")):
    xg = np.arange(0, 2 * N + 1) * lam / N   # grid points; crest at x = lam
    for xv in xg:                             # grid lines
        ax.axvline(xv, color="0.85", lw=0.8, zorder=0)
    ax.plot(xf, wave(xf), color="0.75", lw=3.0, zorder=1)
    ax.plot(xg, wave(xg), "o", color="k", ms=4.5, zorder=3)
    ax.set_title(f"({tag}) dh = λ/{N}")
    ax.set_ylim(-1.3, 1.3)
    ax.set_yticks([])
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
axes[1].set_xticks([0, lam, 2 * lam])
axes[1].set_xticklabels(["0", "1", "2"])
axes[1].set_xlabel("distance (wavelengths)")
save(fig, "fig3_sampling.png")

# Check: the coarser the grid, the smaller the estimated curvature, the slower the wave
for N in (10, 3, 2):
    th = 2 * np.pi / N
    r2 = (2 - 2 * np.cos(th)) / th**2
    r4 = (5 / 2 - 8 / 3 * np.cos(th) + 1 / 6 * np.cos(2 * th)) / th**2
    print(f"N={N}: order 2 curvature {r2:.1%} speed {np.sqrt(r2):.1%}; "
          f"order 4 curvature {r4:.1%} speed {np.sqrt(r4):.1%}")
# Ricker amplitude relative to the peak, and points per wavelength on the 20 m grid
for f in (10, 30, 50):
    r = (f / 20) ** 2
    print(f"{f} Hz: Ricker amp {r * np.exp(1 - r):.0%}, wavelength {2000 / f:.0f} m, "
          f"{2000 / f / 20:.1f} points on the 20 m grid")
# ===== End of the hidden part =====
