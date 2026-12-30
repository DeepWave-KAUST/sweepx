# sweepx tutorial 4: grid points per wavelength.
# Every code block of the page, in order, plus the checks and the figure code
# that the page leaves out (between "Not shown on the page" and "End").
# Run: python points_per_wavelength.py   (writes the figures next to the script)

# ===== Error against a very fine grid =====
import numpy as np, torch
from numpy.linalg import norm
from sweep.equations import Acoustic
from sweep.propagator.torch import PropTorch
from sweep.signal import ricker
if torch.cuda.is_available():
    dev = "cuda"
elif torch.backends.mps.is_available():
    dev = "mps"  # Apple GPU
else:
    dev = "cpu"

dt = 2.5e-4
t = np.arange(3000) * dt
w = ricker(t - 0.06, f=20)  # 20 Hz peak
lam = 2000 / (2.5 * 20)  # shortest: 40 m

def trace(dh, order):
    nx = int(1300 / dh) + 1
    nz = int(400 / dh) + 1
    vp = torch.full((nz, nx), 2000.0,
                    device=dev)
    prop = PropTorch(
        Acoustic(spatial_order=order,
                 device=dev),
        shape=(nz, nx), dh=dh, dt=dt,
        device=dev)
    s, z = int(150 / dh), int(200 / dh)
    r = s + int(1000 / dh)
    src = np.array([[s, z]])
    rec = np.array([[[r, z]]])
    d = prop(w, src, rec, models=[vp])
    return d[0, :, 0, 0].cpu().numpy()

ref = trace(2.0, 8)  # the reference
for order in (2, 4, 8):
    for dh in (5, 10, 20):
        d = trace(dh, order)
        d *= (d @ ref) / (d @ d)  # rescale
        e = norm(d - ref) / norm(ref)
        print(order, lam / dh, f"{e:.0%}")
# ===== Not shown on the page: the full curves and the figures =====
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
C1, C2, C3 = "#1f77b4", "#d62728", "#2ca02c"


def save(fig, name):
    fig.savefig(name)
    plt.close(fig)
    print("saved", name)


dhs = [2.5, 4, 5, 6.25, 8, 10, 12.5, 20, 25]
err, wav = {}, {}
for order in (2, 4, 8):
    for dh in dhs:
        d = trace(dh, order)
        d *= (d @ ref) / (d @ d)
        err[order, dh] = norm(d - ref) / norm(ref)
        if dh == 10:
            wav[order] = d
for k, e in err.items():
    print(k, f"G={lam / k[1]:.1f}", f"{e:.1%}")
cols = {2: C2, 4: C3, 8: C1}

# Figure 3: error against grid points per shortest wavelength
fig, ax = plt.subplots(figsize=(W, 3.0))
G = [lam / dh for dh in dhs]
for order in (2, 4, 8):
    ax.plot(G, [100 * err[order, dh] for dh in dhs], "o-", color=cols[order],
            ms=4, label=f"order {order}")
ax.axhline(5, color="0.4", ls="--", lw=1)
ax.text(15.8, 6.5, "5%", ha="right", color="0.3")
ax.set_xlabel("grid points per shortest wavelength")
ax.set_ylabel("waveform error (%)")
ax.set_ylim(0, 60); ax.set_xlim(1.5, 16.5)
ax.set_xticks([2, 4, 6, 8, 10, 12, 14, 16])
ax.legend(loc="upper right")
save(fig, "fig3_error.png")

# Figure 1: the three orders at dh = 10 m, a quarter of the shortest wavelength.
# Each curve is divided by its own maximum; the errors in the legend use the
# least-squares scaling of the page.
win = (t > 0.48) & (t < 0.68)
fig, ax = plt.subplots(figsize=(W, 3.3))
ax.plot(t[win], ref[win] / np.abs(ref).max(), color="0.7", lw=3.5, label="reference")
for order in (2, 4, 8):
    d = wav[order]
    ax.plot(t[win], d[win] / np.abs(d).max(), color=cols[order], lw=1.5,
            label=f"order {order}: error {err[order, 10]:.0%}")
ax.set_yticks([])
ax.set_xticks([0.50, 0.55, 0.60, 0.65])
ax.set_xlabel("t (s)")
ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncols=2, frameon=False)
save(fig, "fig1_waveforms.png")

# Figure 2: a finite difference = the second derivative, at the centre point, of a
# polynomial through the neighbours: 3 points for order 2, 9 for order 8. The wave
# speeds in the titles come from the same curves.
N = 4
xs_all = np.arange(-4, 5)                     # grid points, in units of dh
wave = lambda x: np.cos(2 * np.pi * x / N)
true_d2 = -(2 * np.pi / N) ** 2
speed = {}
for order in (2, 4, 8):
    m = order // 2
    p = np.polyfit(xs_all[4 - m:5 + m], wave(xs_all[4 - m:5 + m]), 2 * m)
    speed[order] = np.sqrt(np.polyval(np.polyder(p, 2), 0) / true_d2)
    print(f"dh = lambda/{N}, order {order}: wave speed {speed[order]:.3f}")
xf = np.linspace(-4.4, 4.4, 1000)
fig, axes = plt.subplots(2, 1, figsize=(W, 3.6), sharex=True, sharey=True)
for ax, order, col, tag in zip(axes, (2, 8), (C2, C1), "ab"):
    m = order // 2
    used = np.abs(xs_all) <= m
    p = np.polyfit(xs_all[used], wave(xs_all[used]), 2 * m)
    ext = 0.8 if m == 1 else 0.2
    xc = np.linspace(-(m + ext), m + ext, 400)
    for xv in xs_all:
        ax.axvline(xv / N, color="0.85", lw=0.8, zorder=0)
    ax.plot(xf / N, wave(xf), color="0.75", lw=3.0, zorder=1)
    ax.plot(xc / N, np.polyval(p, xc), "--", color=col, lw=1.8, zorder=2)
    ax.plot(xs_all[~used] / N, wave(xs_all[~used]), "o", color="0.7", ms=4, zorder=3)
    ax.plot(xs_all[used] / N, wave(xs_all[used]), "o", color="k", ms=4.5, zorder=4)
    ax.set_title(f"({tag}) order {order}: wave speed {speed[order]:.1%}")
    ax.set_ylim(-1.6, 1.4)
    ax.set_yticks([])
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
axes[1].set_xticks([-1, 0, 1])
axes[1].set_xlabel("distance (wavelengths)")
save(fig, "fig2_orders.png")
# ===== End of the hidden part =====
