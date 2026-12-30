# sweepx tutorial 12: sources and receivers off the grid.
# Every code block of the page, in order, plus the checks and the figure code
# that the page leaves out (between "Not shown on the page" and "End").
# Run: python off_grid_positions.py   (writes the figures next to the script)

# ===== Move the source a quarter cell at a time =====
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

vp = torch.full((100, 200), 2000.0,
                device=dev)
t = np.arange(1000) * 1e-3
w = ricker(t - 0.1, f=15)

xs = 50 + np.arange(9) * 0.25  # 9 shots
src = np.stack([xs, np.full(9, 50.0)], 1)
rec = np.tile([[[130, 50]]], (9, 1, 1))

out = {}
for how in (None, "linear", "hicks"):
    prop = PropTorch(
        Acoustic(device=dev),
        shape=(100, 200), dh=10.0, dt=1e-3,
        location_interp=how)
    # without interpolation, round
    s = src if how else np.round(src)
    d = prop(w, s, rec, models=[vp])
    out[how] = d[:, :, 0, 0].cpu().numpy()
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
C1, C2, C3 = "#1f77b4", "#d62728", "#2ca02c"


def save(fig, name):
    fig.savefig(name)
    plt.close(fig)
    print("saved", name)


shift_m = (xs - 50) * 10.0
ref = out[None][0].astype(float)
nf = 16 * len(t)
f = np.fft.rfftfreq(nf, 1e-3)
R = np.fft.rfft(ref, nf)

def shifted(tau):                      # ref advanced by tau seconds: the exact trace
    return np.fft.irfft(R * np.exp(2j * np.pi * f * tau), nf)[: len(t)]

def lag(y):                            # advance relative to ref, by cross-correlation
    Y = np.fft.rfft(y.astype(float), nf)
    cc = np.fft.irfft(Y * np.conj(R), nf * 8)
    k = np.argmax(np.r_[cc[-nf * 2:], cc[: nf * 2]]) - nf * 2
    return -k / 8 * 1e-3

labels = {None: "round", "linear": "linear", "hicks": "hicks"}
cols = {None: "0.55", "linear": C3, "hicks": C2}
adv, err = {}, {}
for how in (None, "linear", "hicks"):
    adv[how] = np.array([lag(out[how][k]) for k in range(9)]) * 1000
    e = []
    for k in range(9):
        r = 800.0 - shift_m[k]
        truth = shifted(shift_m[k] / 2000) * np.sqrt(800.0 / r)
        e.append(np.linalg.norm(out[how][k] - truth) / np.linalg.norm(truth))
    err[how] = np.array(e)
    print(labels[how], "advance ms", np.round(adv[how], 2), "err %", np.round(100 * err[how], 2))

fig, ax = plt.subplots(figsize=(W, 3.2))
ax.plot(shift_m, shift_m / 2000 * 1000, color=C1, lw=7, alpha=0.3, label="exact")
ax.plot(shift_m, adv[None], "o-", color=cols[None], label="round", ms=4.5, lw=2)
ax.plot(shift_m, adv["linear"], "s", color=C3, mfc="none", ms=8, mew=1.6, label="linear")
ax.plot(shift_m, adv["hicks"], "o", color=C2, ms=4, label="hicks")
ax.set_xlabel("source moved (m)")
ax.set_ylabel("arrival earlier (ms)")
ax.set_xticks([0, 5, 10, 15, 20])
ax.legend(loc="upper left", fontsize=9)
save(fig, "fig1_arrival.png")

fig, ax = plt.subplots(figsize=(W, 2.8))
for how in (None, "linear", "hicks"):
    ax.plot(shift_m, 100 * err[how], "o-", color=cols[how], label=labels[how], ms=4.5)
ax.set_xlabel("source moved (m)")
ax.set_ylabel("waveform error (%)")
ax.set_xticks([0, 5, 10, 15, 20])
ax.legend(loc="upper right", fontsize=9)
save(fig, "fig2_error.png")
# ===== End of the hidden part =====
