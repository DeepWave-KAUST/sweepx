# sweepx tutorial 16: up-going and down-going waves.
# Every code block of the page, in order, plus the checks and the figure code
# that the page leaves out (between "Not shown on the page" and "End").
# Run: python wavefield_separation.py   (writes the figures next to the script)

# ===== A borehole survey with a plane wave =====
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

nz, nx, dh, dt = 200, 600, 5.0, 5e-4
vp = torch.full((nz, nx), 2000.0,
                device=dev)
rho = torch.full((nz, nx), 1000.0,
                 device=dev)
vp[160:], rho[160:] = 3000.0, 2400.0
t = np.arange(2400) * dt
w = ricker(t - 0.06, f=20)

# a row of sources, fired together
src = np.stack([np.arange(nx),
                np.full(nx, 4)], 1)[None]
amp = np.ones(nx)  # taper 150 at each end
r = np.hanning(300)[:150]
amp[:150], amp[-150:] = r, r[::-1]
wav = amp[:, None] * w  # one row per source

zr = np.arange(20, 142)  # 100-705 m down
xw = np.full(122, 300)   # well at centre
well = np.stack([xw, zr], 1)
eq = Acoustic1st(backend="torch",
                 device=dev)
prop = PropTorch(
    eq, dh=dh, dt=dt, shape=(nz, nx),
    receiver_type=["p", "vz"],
    device=dev)
d = prop(wav, src, well[None],
         models=[vp, rho])
d = d[0].cpu().numpy()

# ===== The separation =====
v = d[:, :, 1]
# vz sits half a cell above p: 4-point mean
v = (9 * (v[:, 1:-2] + v[:, 2:-1])
     - v[:, :-3] - v[:, 3:]) / 16
# vz is half a step early: 2-step mean
vz = (v[:-1] + v[1:]) / 2
p = d[:-1, 1:-2, 0]
zc = 1000.0 * 2000.0  # impedance rho*c
down = (p + zc * vz) / 2
up = (p - zc * vz) / 2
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
C1, C2, CM_MODEL, CM_GATHER = "#1f77b4", "#d62728", "viridis", "gray"

def clip(a, q=99.0):
    return float(np.percentile(np.abs(a), q)) or 1.0


def save(fig, name):
    fig.savefig(name)
    plt.close(fig)
    print("saved", name)


tt = t[:-1]
depth = zr[1:-2] * dh


def leaks(p, up, down, tt, depth, offset=0.0):
    """Leak of the direct wave into up and of the reflection into down, per depth."""
    out = {}
    for z in (150, 400, 650):
        j = np.argmin(np.abs(depth - z))
        tdir = 0.06 + np.hypot(z - 20, offset) / 2000
        trf = 0.06 + np.hypot(1580 - z, offset) / 2000
        wd, wr = np.abs(tt - tdir) < 0.06, np.abs(tt - trf) < 0.06
        out[z] = (np.abs(up[wd, j]).max() / np.abs(p[wd, j]).max(),
                  np.abs(down[wr, j]).max() / np.abs(p[wr, j]).max())
    return out


def report(name, lk):
    print(name, "  ".join(f"{z} m: direct->up {a * 100:.2f}% refl->down {b * 100:.2f}%"
                          for z, (a, b) in lk.items()))


report("plane wave, article:", leaks(p, up, down, tt, depth))
j = np.argmin(np.abs(depth - 400))
late = np.abs(tt - (0.06 + 1180 / 2000)) < 0.06
early = np.abs(tt - (0.06 + 380 / 2000)) < 0.06
print("reflection/direct amplitude at 400 m:", f"{np.abs(p[late, j]).max() / np.abs(p[early, j]).max():.3f}")

# For comparison: 2-point mean in depth, nothing in time
va = (d[:, :-1, 1] + d[:, 1:, 1]) / 2
pa = d[:, :-1, 0]
report("plane wave, 2-point depth average only:",
       leaks(pa, (pa - zc * va) / 2, (pa + zc * va) / 2, t, zr[:-1] * dh))
# Try it 1: no mean in time
v0 = v[:-1]
report("try 1, no time average:", leaks(p, (p - zc * v0) / 2, (p + zc * v0) / 2, tt, depth))
# Try it 2: a single source 50 m left of the well
d1 = prop(w, np.array([[290, 4]]), well[None], models=[vp, rho])[0].cpu().numpy()
v1 = d1[:, :, 1]
v1 = (9 * (v1[:, 1:-2] + v1[:, 2:-1]) - v1[:, :-3] - v1[:, 3:]) / 16
v1 = (v1[:-1] + v1[1:]) / 2
p1 = d1[:-1, 1:-2, 0]
report("try 2, single point source:", leaks(p1, (p1 - zc * v1) / 2, (p1 + zc * v1) / 2, tt, depth, offset=50.0))

cv = clip(p, 99.5) * 0.6
fig, axes = plt.subplots(3, 1, figsize=(W, 5.4), sharex=True)
for ax, a, name in zip(axes, (p, down, up), ("pressure p", "down-going", "up-going")):
    ax.imshow(a.T, cmap=CM_GATHER, vmin=-cv, vmax=cv, aspect="auto",
              extent=[0, tt[-1], depth[-1], depth[0]])
    ax.set_title(name)
    ax.set_ylabel("depth (m)")
    ax.set_yticks([200, 400, 600])
axes[-1].set_xlim(0, 1.0)
axes[-1].set_xlabel("t (s)")
save(fig, "fig1_separation.png")

fig, ax = plt.subplots(figsize=(W, 2.3))
ax.imshow(vp.cpu().numpy() / 1000, cmap=CM_MODEL, extent=[0, nx * dh / 1000, nz * dh, 0],
          aspect="auto", vmin=1.5, vmax=3.2)
k = np.arange(0, nx, 15)
ax.scatter(k * dh / 1000, np.full(len(k), 4 * dh), s=30 * amp[k] + 1, color=C2, zorder=3, clip_on=False)
ax.plot(np.full(len(zr), 300 * dh / 1000), zr * dh, "v", color="w", ms=2.5)
ax.set_xlabel("x (km)"); ax.set_ylabel("z (m)")
ax.text(300 * dh / 1000 + 0.06, 420, "well", color="w", fontsize=10)
save(fig, "fig2_geometry.png")
# ===== End of the hidden part =====
