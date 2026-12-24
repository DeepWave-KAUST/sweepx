"""Draw the three spotlight images of the 0.3.8 additions, in the site palette,
from datasets.npz (datasets_data.py), sem_specfem.npz and sem_doubling.npz
(sem_mesh_specfem.py):

    python new_038_plot.py

writes new_038_datasets.png, new_038_datasets_narrow.png, new_038_specfem.png
and new_038_doubling.png.
"""
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap
from scipy.ndimage import uniform_filter1d

HERE = pathlib.Path(__file__).parent
CARD, PAPER, INK, ORANGE = "#DDD8CD", "#F4F1EA", "#1D1D1F", "#ED8B2E"
# the models' colours: slow to fast, the site's lime-teal-navy the other way round
MODEL = LinearSegmentedColormap.from_list(
    "model", ["#F6F1C9", "#BCC83C", "#22B889", "#1AA690", "#16708A", "#123B5D"])


def label(ax, text, size, color=INK, x=0.03, y=0.05):
    ax.text(x, y, text, transform=ax.transAxes, family="monospace", fontsize=size, color=color,
            bbox=dict(boxstyle="square,pad=0.28", fc=PAPER, ec="none", alpha=0.86))


def bare(ax):
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)


def model(ax, d, key):
    v = d[key]
    ax.imshow(v, cmap=MODEL, aspect="auto", interpolation="bilinear",
              vmin=np.percentile(v, 1), vmax=np.percentile(v, 99.5))


def gather(ax, d, key, tmax, near=None, tmin=0.0, clip=2.2):
    w, off, dt = d[key].astype(float), d[key + "_offset"], float(d[key + "_dt"])
    if near:
        keep = np.abs(off) <= near
        w, off = w[:, keep], off[keep]
    w = w[int(tmin / dt):int(tmax / dt)]
    env = uniform_filter1d(np.abs(w), int(0.6 / dt), axis=0)    # gain along each trace
    w = w / (env + 0.15 * env.max(0) + 1e-30)
    w = w / (np.sqrt((w ** 2).mean(0)) + 1e-30)                    # each trace by its rms
    ax.imshow(w, cmap="gray_r", aspect="auto", vmin=-clip, vmax=clip, interpolation="antialiased")


def datasets(out, size, grid, fontsize):
    d = np.load(HERE / "datasets.npz")
    panels = [(model, dict(key="marmousi2"), "Marmousi2"),
              (model, dict(key="salt"), "SEG/EAGE Salt"),
              (model, dict(key="overthrust"), "Overthrust"),
              (gather, dict(key="romanche", tmin=4.2, tmax=10.0, clip=1.7), "Romanche · marine"),
              (gather, dict(key="sudbury", tmax=0.9, near=1.5), "Sudbury · land"),
              (model, dict(key="subridge"), "SubRidge · global")]
    rows, cols = grid
    fig = plt.figure(figsize=(size[0] / 100, size[1] / 100), dpi=100, facecolor=CARD)
    gx, gy = 14 / size[0], 14 / size[1]
    w, h = (1 - (cols - 1) * gx) / cols, (1 - (rows - 1) * gy) / rows
    for i, (draw, kw, text) in enumerate(panels):
        r, c = divmod(i, cols)
        ax = fig.add_axes([c * (w + gx), 1 - h - r * (h + gy), w, h])
        draw(ax, d, **kw)
        bare(ax)
        label(ax, text, fontsize)
    fig.savefig(HERE / out, facecolor=CARD)
    plt.close(fig)


def specfem(out):
    d = np.load(HERE / "sem_specfem.npz")
    fig = plt.figure(figsize=(12, 8.14), dpi=100, facecolor=PAPER)
    ax = fig.add_axes([0.03, 0.47, 0.94, 0.49])
    for e in range(len(d["vp"])):
        ax.pcolormesh(d["x"][e], d["z"][e], d["vp"][e], shading="gouraud", cmap=MODEL,
                      vmin=d["vp"].min() - 150, vmax=d["vp"].max() + 250)
    ax.add_collection(LineCollection(d["sides"], colors=INK, linewidths=0.9, alpha=0.45))
    ax.plot(*d["sources"].T, "*", color=ORANGE, ms=30, mec="white", mew=1.6)
    ax.plot(*d["receivers"].T, "v", color="white", ms=15, mec=INK, mew=1.4)
    ax.set_xlim(d["x"].min(), d["x"].max())
    ax.set_ylim(d["z"].max(), d["z"].min() - 130)
    ax.set_facecolor(PAPER)
    bare(ax)
    ax = fig.add_axes([0.03, 0.02, 0.94, 0.42], facecolor=PAPER)
    t, ours, theirs = d["t"], d["ours"], d["theirs"]
    picks = [2, 4, 7, 9]
    for i, r in enumerate(picks):
        s = 0.44 / np.abs(theirs[:, r]).max()
        ax.plot(t, -i + s * ours[:, r], color="#1AA690", lw=8, alpha=0.55, solid_capstyle="round",
                label="sweep" if i == 0 else None)
        ax.plot(t, -i + s * theirs[:, r], color=INK, lw=2.0, ls=(0, (4, 2.2)),
                label="SPECFEM2D" if i == 0 else None)
    ax.set_xlim(t[0], t[-1])
    ax.set_ylim(-len(picks) + 0.4, 1.6)
    bare(ax)
    ax.legend(loc="upper center", ncol=2, frameon=False, handlelength=1.8, columnspacing=2.5,
              prop=dict(family="monospace", size=25))
    fig.savefig(HERE / out, facecolor=PAPER)
    plt.close(fig)


def doubling(out):
    d = np.load(HERE / "sem_doubling.npz")
    vp, dh = d["vp"], float(d["dh"])
    fig = plt.figure(figsize=(12, 8.14), dpi=100, facecolor=PAPER)
    for i, name in enumerate(("uniform", "doubled")):
        ax = fig.add_axes([0.503 * i, 0.13, 0.497, 0.87])
        ax.imshow(vp, cmap=MODEL, aspect="auto", interpolation="bilinear", vmin=1300, vmax=6900,
                  extent=(0, (vp.shape[1] - 1) * dh, (vp.shape[0] - 1) * dh, 0))
        ax.add_collection(LineCollection(d[name], colors="white", linewidths=1.5, alpha=0.9))
        ax.set_xlim(2200, 3800)
        ax.set_ylim((vp.shape[0] - 1) * dh, 0)
        bare(ax)
        fig.text(0.503 * i + 0.2485, 0.063, f"{int(d[name + '_n'])} elements", ha="center", va="center",
                 family="monospace", fontsize=33, color=INK, weight="bold" if i else "normal")
    fig.savefig(HERE / out, facecolor=PAPER)
    plt.close(fig)


datasets("new_038_datasets.png", (1392, 732), (2, 3), 21)
datasets("new_038_datasets_narrow.png", (868, 868), (3, 2), 21)
specfem("new_038_specfem.png")
doubling("new_038_doubling.png")
