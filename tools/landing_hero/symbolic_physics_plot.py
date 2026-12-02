"""Draw the symbolic-PDE spotlight image from symbolic_physics.npz: four
non-seismic wavefields in a 2 x 2 grid, in the site palette.

    python symbolic_physics_plot.py [out.png] [k_maxwell k_shallow k_mhd k_flexural]

The k's pick the snapshot of each field (indices into the saved steps).
"""
import pathlib
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

HERE = pathlib.Path(__file__).parent
d = np.load(HERE / "symbolic_physics.npz")
out = sys.argv[1] if len(sys.argv) > 1 else str(HERE / "symbolic_physics.png")
ks = [int(k) for k in sys.argv[2:6]] if len(sys.argv) > 5 else [3, 2, 6, 6]

PAPER, CARD, INK = "#F0ECE4", "#DDD8CD", "#1D1D1F"
cmap = LinearSegmentedColormap.from_list(
    "site", ["#0B5E52", "#1AA690", "#A9D9CF", PAPER, "#F5C99A", "#ED8B2E", "#A84E0E"],
    N=257)                              # odd, so that zero is exactly the paper colour

# (key, label, rows, cols): every panel is cropped to 2:3
PANELS = [
    ("maxwell", "radar · Maxwell TM", slice(0, 200), slice(0, 300)),
    ("shallow", "tsunami · shallow water", slice(0, 200), slice(0, 300)),
    ("mhd", "plasma · linear MHD", slice(40, 201), slice(0, 241)),
    ("flexural", "plate · fourth derivatives", slice(40, 201), slice(0, 241)),
]

W_IN, GAP = 12.0, 0.018
fig = plt.figure(figsize=(W_IN, W_IN * (2 / 3) * (1 + GAP)), dpi=100)
fig.patch.set_facecolor(CARD)                         # the gaps between the panels
pw, ph = (1 - GAP) / 2, (1 - GAP) / 2
for i, ((key, label, rows, cols), k) in enumerate(zip(PANELS, ks)):
    r, c = divmod(i, 2)
    ax = fig.add_axes([c * (pw + GAP), (1 - r) * (ph + GAP), pw, ph])
    w = d[f"{key}_w"][k][rows, cols].astype(float)
    w /= np.percentile(np.abs(w), 99.6) or 1.0
    ax.imshow(w, cmap=cmap, vmin=-1, vmax=1, interpolation="bilinear", aspect="auto")
    if f"{key}_model" in d:
        m = d[f"{key}_model"][rows, cols]
        levels = {"maxwell": [8.0, 21.0], "shallow": [1000.0, 2500.0, 3800.0], "flexural": [0.5]}[key]
        ax.contour(m, levels=levels, colors=INK, linewidths=1.1, alpha=0.35)
    ax.text(0.03, 0.05, label, transform=ax.transAxes, family="monospace", fontsize=25,
            color=INK, alpha=0.75)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_xticks([])
    ax.set_yticks([])
fig.savefig(out, facecolor=CARD)
print("->", out)
