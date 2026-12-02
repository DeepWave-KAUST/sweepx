"""Draw the Apple-silicon spotlight image from apple_silicon.json: warm-call
times on the Apple GPU (MPS) and the CPU, eager and compiled, in the site
palette, on a log axis.

    python apple_silicon_plot.py [out.png]
"""
import json
import pathlib
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = pathlib.Path(__file__).parent
d = json.loads((HERE / "apple_silicon.json").read_text())
out = sys.argv[1] if len(sys.argv) > 1 else str(HERE / "apple_silicon.png")

PAPER, INK, MUTED = "#F0ECE4", "#1D1D1F", "#6E6A63"
TEAL, ORANGE = "#1AA690", "#ED8B2E"
ROWS = [("mps compiled", "GPU · compiled", ORANGE), ("mps eager", "GPU · eager", "#F5C99A"),
        ("cpu compiled", "CPU · compiled", TEAL), ("cpu eager", "CPU · eager", "#A9D9CF")]

plt.rcParams.update({"font.family": "monospace", "font.size": 26})
fig = plt.figure(figsize=(12.0, 8.14), dpi=100)
fig.patch.set_facecolor(PAPER)
ax = fig.add_axes([0.36, 0.17, 0.57, 0.8])
ax.set_facecolor(PAPER)
secs = [d["seconds"][k] for k, _, _ in ROWS]
y = range(len(ROWS))
ax.barh(y, secs, height=0.62, color=[c for _, _, c in ROWS], zorder=2)
for i, ((_, label, _), s) in enumerate(zip(ROWS, secs)):
    ax.text(s * 1.12, i, f"{s:.2f} s", va="center", ha="left", color=INK, fontsize=34, weight="bold")
ax.set_xscale("log")
ax.set_xlim(0.03, max(secs) * 5)
ax.invert_yaxis()
ax.set_yticks(list(y), [label for _, label, _ in ROWS], fontsize=28, color=INK)
ax.tick_params(axis="y", length=0, pad=14)
for s in ("top", "right", "left"):
    ax.spines[s].set_visible(False)
ax.spines["bottom"].set_color(MUTED)
ax.tick_params(axis="x", colors=MUTED, labelsize=24)
ax.grid(axis="x", color=MUTED, alpha=0.18, zorder=0)
ax.set_xlabel("forward + gradient (s)", color=MUTED, fontsize=24, labelpad=10)
fig.savefig(out, facecolor=PAPER)
print("->", out)
