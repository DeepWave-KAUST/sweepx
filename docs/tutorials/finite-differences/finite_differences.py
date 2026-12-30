# sweepx tutorial 2: finite differences from scratch.
# Every code block of the page, in order, plus the checks and the figure code
# that the page leaves out (between "Not shown on the page" and "End").
# Run: python finite_differences.py   (writes fig1-3 next to the script)

# ===== A finite-difference loop in NumPy =====
import numpy as np
from sweep.signal import ricker

nz, nx = 201, 201
dh, dt, nt = 10.0, 1e-3, 400
v = 2000.0                   # uniform model
t = np.arange(nt) * dt
w = ricker(t - 0.1, f=10)
# ===== Not shown on the page: start the clock =====
import time
t0 = time.perf_counter()
# ===== End of the hidden part =====

c = (v * dt / dh) ** 2
p0 = np.zeros((nz, nx))      # previous step
p1 = np.zeros((nz, nx))      # current step
trace = np.zeros(nt)
snaps = {}
for n in range(nt):
    # 4 neighbours minus 4x the point
    L = -4 * p1
    L[1:] += p1[:-1]
    L[:-1] += p1[1:]
    L[:, 1:] += p1[:, :-1]
    L[:, :-1] += p1[:, 1:]
    p2 = 2 * p1 - p0 + c * L
    p2[100, 100] += w[n]  # source at centre
    p0, p1 = p1, p2
    trace[n] = p1[100, 130]  # receiver
    if (n + 1) % 100 == 0:
        snaps[n + 1] = p1.copy()  # snapshot
# ===== Not shown on the page: stop the clock =====
t_numpy = time.perf_counter() - t0
# ===== End of the hidden part =====

# ===== The same problem in sweep =====
import torch
from sweep.equations import Acoustic
from sweep.propagator.torch import PropTorch
if torch.cuda.is_available():
    dev = "cuda"
elif torch.backends.mps.is_available():
    dev = "mps"  # Apple GPU
else:
    dev = "cpu"

vp = torch.full((nz, nx), v, device=dev)
prop = PropTorch(
    Acoustic(spatial_order=2, device=dev),
    shape=(nz, nx), device=dev,
    dh=dh, dt=dt)
src = np.array([[100, 100]])
rec = np.array([[[130, 100]]])
d = prop(w, src, rec, models=[vp])
d = d[0, :, 0, 0].cpu().numpy()
err = np.abs(d - trace).max()
print(f"{err / np.abs(trace).max():.0e}")
# 2e-06
# ===== Not shown on the page: checks, timing and the figures =====
rel = float(err / np.abs(trace).max())
assert rel < 1e-5, rel
t1 = time.perf_counter()
for _ in range(3):
    prop(w, src, rec, models=[vp])
t_sweep = (time.perf_counter() - t1) / 3
print(f"numpy loop {t_numpy:.2f} s, sweep {t_sweep:.3f} s, impl {prop.impl}")

# Try it: with dt = 4 ms the NumPy loop blows up (tutorial 5 explains why)
c4 = (v * 4e-3 / dh) ** 2
q0 = np.zeros((nz, nx)); q1 = np.zeros((nz, nx))
w4 = ricker(np.arange(100) * 4e-3 - 0.1, f=10)
for n in range(100):
    L = -4 * q1
    L[1:] += q1[:-1]; L[:-1] += q1[1:]
    L[:, 1:] += q1[:, :-1]; L[:, :-1] += q1[:, 1:]
    q2 = 2 * q1 - q0 + c4 * L
    q2[100, 100] += w4[n]
    q0, q1 = q1, q2
print("dt=4ms max|p| after 0.4 s:", np.abs(q1).max())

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
C1, C2 = "#1f77b4", "#d62728"


def clip(a, q=99.0):
    return float(np.percentile(np.abs(a), q)) or 1.0


def save(fig, name):
    fig.savefig(name)
    plt.close(fig)
    print("saved", name)


x_km = np.arange(nx) * dh / 1000
ext = [0, x_km[-1], x_km[-1], 0]

# Figure 1 (top of the page): four snapshots, 2 x 2
cv = clip(snaps[200], 99.5)
fig, axes = plt.subplots(2, 2, figsize=(W, 4.0), sharex=True, sharey=True)
for ax, k in zip(axes.flat, sorted(snaps)):
    ax.imshow(snaps[k], cmap="seismic", vmin=-cv, vmax=cv, extent=ext)
    ax.set_title(f"t = {k * dt:.1f} s")
    ax.plot(1.3, 1.0, "v", color="k", ms=6)
    ax.set_xticks([0, 1, 2]); ax.set_yticks([0, 1, 2])
for ax in axes[:, 0]:
    ax.set_ylabel("z (km)")
for ax in axes[1]:
    ax.set_xlabel("x (km)")
save(fig, "fig1_snapshots.png")

# Figure 2: stencils of order 2 and 8
fig, axes = plt.subplots(1, 2, figsize=(W, 2.2))
for ax, (k, name) in zip(axes, [(1, "order 2"), (4, "order 8")]):
    g = np.arange(-4, 5)
    X, Z = np.meshgrid(g, g)
    ax.plot(X, Z, ".", color="0.8", ms=4)
    s_ = np.arange(-k, k + 1)
    s_ = s_[s_ != 0]
    ax.plot(s_, 0 * s_, "o", color=C1, ms=6.5)
    ax.plot(0 * s_, s_, "o", color=C1, ms=6.5)
    ax.plot(0, 0, "o", color=C2, ms=8.5)
    ax.set_title(name)
    ax.set_aspect("equal")
    ax.set_xlim(-4.6, 4.6); ax.set_ylim(-4.6, 4.6)
    ax.axis("off")
save(fig, "fig2_stencil.png")

# Figure 3: the NumPy loop against sweep
fig, axes = plt.subplots(2, 1, figsize=(W, 3.6), sharex=True,
                         gridspec_kw={"height_ratios": [2, 1]})
axes[0].plot(t, trace, color=C1, lw=3.0, label="NumPy")
axes[0].plot(t, d, "--", color=C2, lw=1.5, label="sweep")
axes[0].legend(loc="upper left")
axes[0].set_yticks([])
axes[0].set_title("(a) waveforms")
axes[1].plot(t, (d - trace) / np.abs(trace).max() * 1e6, color="k", lw=1.2)
axes[1].set_title("(b) difference (x 1e-6)")
axes[1].set_xlabel("t (s)")
save(fig, "fig3_compare.png")
# ===== End of the hidden part =====
