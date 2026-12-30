# sweepx tutorial 5: time step and stability.
# Every code block of the page, in order, plus the checks and the figure code
# that the page leaves out (between "Not shown on the page" and "End").
# Run: python time_step_stability.py   (writes the figures next to the script)

# ===== Raise the time step =====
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

nz, nx, dh = 100, 100, 10.0
vp = torch.full((nz, nx), 1500.0,
                device=dev)
vp[50:] = 3000.0  # twice as fast below

def run(dt, rec):
    nt = int(2.0 / dt)  # run for 2 s
    t = np.arange(nt) * dt
    w = ricker(t - 0.1, f=10)
    eq = Acoustic(device=dev)
    prop = PropTorch(eq, dh=dh,
                     shape=(nz, nx), dt=dt)
    src = np.array([[50, 20]])
    return prop(w, src, rec, models=[vp])

rec = np.array([[[50, 80]]])  # lower layer
for C in (0.5, 0.6, 0.62, 0.65):
    dt = C * dh / 3000  # C from top speed
    d = run(dt, rec)
    print(C, d.abs().max().item())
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


from sweep.scalars import fd_coefficients

# Table of limits: second order in time needs C^2 * ndim * S <= 4, where S is the size
# of the difference operator at the shortest wavelength. Rounded down to 3 decimals.
for order in (2, 4, 8):
    a = np.asarray(fd_coefficients(2, order))  # coefficients on one side
    j = np.arange(1, a.size + 1)
    S = abs(-2 * a.sum() + 2 * (a * (-1.0) ** j).sum())
    lim = [2 / np.sqrt(D * S) for D in (2, 3)]
    print("order", order, "limit 2-D/3-D",
          " ".join(f"{np.floor(x * 1000) / 1000:.3f}" for x in lim))

# Figure 2: amplitude at the receiver against time, log scale
cols = {0.50: C1, 0.60: C3, 0.62: "#ff7f0e", 0.65: C2}
fig, ax = plt.subplots(figsize=(W, 3.0))
for C, col in cols.items():
    dt = C * dh / 3000
    a = run(dt, rec)[0, :, 0, 0].abs().cpu().numpy()
    tt = np.arange(a.size) * dt
    a = np.where(np.isfinite(a), a, np.nan)
    env = np.maximum.accumulate(np.nan_to_num(a, nan=1e30))
    env[~np.isfinite(a)] = np.nan
    ax.semilogy(tt, np.maximum(env, 1e-6), color=col, label=f"C = {C:.2f}")
ax.set_ylim(1e-2, 1e12); ax.set_xlim(0, 1.0)
ax.set_xlabel("t (s)"); ax.set_ylabel("amplitude at receiver")
ax.legend(loc="upper left")
save(fig, "fig2_growth.png")

# Figure 1: wavefield at the same time, C = 0.60 and 0.62
g = np.arange(nx); xx, zz = np.meshgrid(g, g)
rec_all = np.stack([xx, zz], -1).reshape(1, -1, 2)
T_snap = 0.42
fig, axes = plt.subplots(1, 2, figsize=(W, 2.35), sharey=True)
for ax, C in zip(axes, (0.60, 0.62)):
    dt = C * dh / 3000
    d = run(dt, rec_all)[0, :, :, 0].cpu().numpy()
    s = d[int(round(T_snap / dt))].reshape(nz, nx)
    print(C, "snapshot max", np.abs(s).max(), "finite", np.isfinite(s).all())
    cv = np.abs(s).max() * 0.5
    ax.imshow(s, cmap=CM_WAVE, vmin=-cv, vmax=cv, extent=[0, 1, 1, 0],
              interpolation="nearest")
    ax.axhline(0.5, color="k", ls="--", lw=0.8)
    ax.set_title(f"C = {C:.2f}")
    ax.set_xticks([0, 0.5, 1]); ax.set_yticks([0, 0.5, 1])
axes[0].set_ylabel("z (km)")
fig.supxlabel("x (km)", fontsize=11)
save(fig, "fig1_snapshots.png")
# ===== End of the hidden part =====
