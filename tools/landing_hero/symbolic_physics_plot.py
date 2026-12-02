"""Draw the symbolic-PDE spotlight image from symbolic_physics.npz: four
non-seismic wavefields in a 2 x 2 grid, each drawn the way its own field
draws it, so it reads at a glance:

- radar: Ey in black and white over the soil (dry sand over wet clay, the
  buried object dark), as GPR snapshots are shown;
- tsunami: the sea-surface height in red (crest) and blue (trough) over the
  bathymetry, as tsunami travel maps are shown;
- MHD: the pressure in red-blue across the background field lines B0;
- plate: the deflection as a lit 3-D surface (fourth derivatives in space).

    python symbolic_physics_plot.py [out.png] [k_maxwell k_shallow k_mhd k_flexural]

The k's pick the snapshot of each field (indices into the saved steps).
"""
import pathlib
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LightSource, LinearSegmentedColormap, to_rgb

HERE = pathlib.Path(__file__).parent
d = np.load(HERE / "symbolic_physics.npz")
out = sys.argv[1] if len(sys.argv) > 1 else str(HERE / "symbolic_physics.png")
ks = [int(k) for k in sys.argv[2:6]] if len(sys.argv) > 5 else [3, 1, 6, 4]

CARD, INK = "#DDD8CD", "#1D1D1F"


def field(key, k, rows=slice(None), cols=slice(None), clip=99.6):
    w = d[f"{key}_w"][k][rows, cols].astype(float)
    return w / (np.percentile(np.abs(w), clip) or 1.0)


def overlay(base_rgb, w, pos, neg, gamma=0.8, floor=0.0):
    """Blend a signed field over an RGB background: pos where w > 0, neg where w < 0;
    amplitudes below `floor` leave the background as it is."""
    a = (np.clip((np.abs(w) - floor) / (1 - floor), 0, 1)[..., None]) ** gamma
    col = np.where(w[..., None] > 0, np.array(to_rgb(pos)), np.array(to_rgb(neg)))
    return base_rgb * (1 - a) + col * a


def label(ax, text, color=INK, three_d=False):
    kw = dict(transform=ax.transAxes, family="monospace", fontsize=25, color=color, alpha=0.85)
    (ax.text2D if three_d else ax.text)(0.03, 0.05, text, **kw)


def radar(ax, k):
    w = field("maxwell", k)
    er = d["maxwell_model"]
    soil = np.zeros(er.shape + (3,))
    soil[:] = to_rgb("#E9D9B6")                        # dry sand, eps_r 4
    soil[er == 12.0] = to_rgb("#A98A64")               # wet clay, eps_r 12
    soil[er == 30.0] = to_rgb("#4A3B2C")               # the buried object, eps_r 30
    ax.imshow(overlay(soil, w, "#FFFFFF", "#111111"), interpolation="bilinear", aspect="auto")
    label(ax, "radar · Maxwell TM", color="#2B2118")


def tsunami(ax, k):
    w = field("shallow", k)
    depth = d["shallow_model"]
    ocean = LinearSegmentedColormap.from_list("ocean", ["#BFE3EE", "#5FA8CC", "#1F5F8F", "#0C2F55"])
    base = ocean((depth - 150.0) / (4000.0 - 150.0))[..., :3]
    ax.imshow(overlay(base, w, "#FF3B1F", "#3FD3FF", gamma=0.9, floor=0.06), interpolation="bilinear",
              aspect="auto")
    ax.contour(depth, levels=[500.0, 1500.0, 3000.0], colors="white", linewidths=0.9, alpha=0.45)
    label(ax, "tsunami · shallow water", color="white")


def mhd(ax, k):
    w = field("mhd", k, slice(40, 201))
    ax.imshow(w, cmap="RdBu_r", vmin=-1, vmax=1, interpolation="bilinear", aspect="auto")
    for x in np.linspace(12, w.shape[1] - 12, 11):     # B0 points along z: vertical field lines
        ax.axvline(x, color=INK, lw=0.9, alpha=0.28)
    ax.annotate("", xy=(w.shape[1] - 18, 18), xytext=(w.shape[1] - 18, 58),
                arrowprops=dict(arrowstyle="-|>", color=INK, lw=1.6, alpha=0.7))
    ax.text(w.shape[1] - 30, 40, "B0", family="monospace", fontsize=22, color=INK, alpha=0.75,
            ha="right", va="center")
    label(ax, "plasma · linear MHD")


def plate(fig, rect, k):
    u = field("flexural", k, slice(45, 196), slice(45, 196), clip=99.9)
    ax = fig.add_axes(rect, projection="3d")
    ax.set_facecolor("#F4F1EA")
    n = u.shape[0]
    X, Y = np.meshgrid(np.arange(n), np.arange(n))
    rgb = LightSource(azdeg=315, altdeg=45).shade(u, cmap=plt.cm.viridis, vert_exag=40,
                                                  blend_mode="soft", vmin=-1.1, vmax=1.1)
    ax.plot_surface(X, Y, u, facecolors=rgb, rstride=2, cstride=2, linewidth=0, antialiased=False,
                    shade=False)
    ax.set_zlim(-1.8, 1.8)
    ax.view_init(elev=34, azim=-58)
    ax.set_box_aspect((1, 1, 0.42), zoom=1.95)
    ax.set_axis_off()
    label(ax, "plate · flexural waves", three_d=True)


W_IN, GAP = 12.0, 0.018
fig = plt.figure(figsize=(W_IN, W_IN * (2 / 3) * (1 + GAP)), dpi=100)
fig.patch.set_facecolor(CARD)                         # the gaps between the panels
pw, ph = (1 - GAP) / 2, (1 - GAP) / 2
rects = [[c * (pw + GAP), (1 - r) * (ph + GAP), pw, ph] for r in (0, 1) for c in (0, 1)]
for rect, draw, k in zip(rects[:3], (radar, tsunami, mhd), ks[:3]):
    ax = fig.add_axes(rect)
    draw(ax, k)
    ax.set_axis_off()
bg = fig.add_axes(rects[3])                            # the 3-D panel's paper
bg.set_facecolor("#F4F1EA")
bg.set_xticks([])
bg.set_yticks([])
for s in bg.spines.values():
    s.set_visible(False)
plate(fig, rects[3], ks[3])
fig.savefig(out, facecolor=CARD)
print("->", out)
