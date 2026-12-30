# sweepx tutorial 17: density reflects too.
# Every code block of the page, in order, plus the checks and the figure code
# that the page leaves out (between "Not shown on the page" and "End").
# Run: python density_reflections.py   (writes the figures next to the script)

# ===== Three interfaces =====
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

nz, nx = 140, 500  # 5 m grid
cases = {  # (vp, rho) below
    "velocity": (2500.0, 2000.0),
    "density": (2000.0, 2500.0),
    "same Z": (2500.0, 1600.0),
}
t = np.arange(1000) * 1e-3
w = ricker(t - 0.1, f=15)
src = np.array([[250, 2]])
rx = np.arange(250, 500)  # right side only
rz = np.full(250, 2)
rec = np.stack([rx, rz], 1)[None]
eq = Acoustic1st(backend="torch",
                 device=dev)
prop = PropTorch(eq, dh=5.0, dt=1e-3,
                 shape=(nz, nx), device=dev)

def shot(v2, r2):
    vp = torch.full((nz, nx), 2000.0,
                    device=dev)
    rho = torch.full((nz, nx), 2000.0,
                     device=dev)
    vp[100:], rho[100:] = v2, r2  # at 500 m
    d = prop(w, src, rec, models=[vp, rho])
    return d[0, :, :, 0].cpu().numpy()

d0 = shot(2000.0, 2000.0)  # no interface
refl = {}
for name, (v2, r2) in cases.items():
    refl[name] = shot(v2, r2) - d0
# ===== Not shown on the page: measure the reflections and compare with theory =====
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


def save(fig, name):
    fig.savefig(name)
    plt.close(fig)
    print("saved", name)


off = (rx - 250) * 5.0
h = (100 - 2) * 5.0                      # receivers to interface (row 100)
tr = 0.1 + 2 * np.sqrt((off / 2) ** 2 + h ** 2) / 2000
ang = np.degrees(np.arctan(off / 2 / h))
amp = {}
for name, r in refl.items():
    a = np.empty(len(off))
    for k in range(len(off)):
        win = np.abs(t - tr[k]) < 0.04
        a[k] = np.abs(r[win, k]).max()
    amp[name] = a

def R(v2, r2, th):                       # plane-wave coefficient, fluid over fluid
    z1, z2 = 2000.0 * 2000.0, v2 * r2
    s2 = v2 / 2000.0 * np.sin(th)
    c1, c2 = np.cos(th), np.sqrt(np.maximum(0, 1 - s2 ** 2))
    return (z2 * c1 - z1 * c2) / (z2 * c1 + z1 * c2)

rb = R(2000.0, 2500.0, 0.0)              # density only: the same at every angle
scale = rb / amp["density"]              # density-only amplitudes remove the spreading
for name, (v2, r2) in cases.items():
    est = amp[name] * scale
    print(name, "R(0) theory", f"{R(v2, r2, 0.0):+.3f}",
          "| est at 0/20/40 deg", " ".join(f"{est[np.argmin(np.abs(ang - a))]:.3f}" for a in (0, 20, 40)),
          "| theory", " ".join(f"{R(v2, r2, np.radians(a)):.3f}" for a in (0, 20, 40)))

fig, axes = plt.subplots(3, 1, figsize=(W, 5.0), sharex=True)
cv = np.abs(refl["velocity"][t > 0.4]).max() * 0.5
for ax, name in zip(axes, cases):
    ax.imshow(refl[name], cmap=CM_GATHER, vmin=-cv, vmax=cv, aspect="auto",
              extent=[0, off[-1] / 1000, t[-1], 0])
    ax.set_ylim(0.95, 0.55)
    ax.set_title({"velocity": "velocity only", "density": "density only", "same Z": "same impedance"}[name])
    ax.set_ylabel("t (s)")
axes[-1].set_xlabel("offset (km)")
save(fig, "fig1_gathers.png")

fig, ax = plt.subplots(figsize=(W, 3.0))
th = np.radians(np.linspace(0, 45, 100))
cols = {"velocity": C1, "density": C3, "same Z": C2}
labs = {"velocity": "velocity only", "density": "density only", "same Z": "same impedance"}
keep = ang <= 45
for name, (v2, r2) in cases.items():
    ax.plot(np.degrees(th), R(v2, r2, th), color=cols[name], lw=1.4)
    ax.plot(ang[keep][::12], (amp[name] * scale)[keep][::12], "o", color=cols[name], ms=4.5, label=labs[name])
ax.set_xlabel("incidence angle (deg)")
ax.set_ylabel("reflection coefficient")
ax.set_xlim(0, 45); ax.set_ylim(0, 0.32)
ax.legend(loc="upper left", fontsize=9)
save(fig, "fig2_coeff.png")
# ===== End of the hidden part =====
