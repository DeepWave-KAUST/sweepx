# sweepx tutorial 7: the free surface and ghosts.
# Every code block of the page, in order, plus the checks and the figure code
# that the page leaves out (between "Not shown on the page" and "End").
# Run: python free_surface_ghosts.py   (writes the figures next to the script)

# ===== With and without the sea surface =====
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

dh, dt = 2.5, 2.5e-4
vp = torch.full((200, 160), 1500.0,
                device=dev)  # sea water
t = np.arange(2400) * dt
w = ricker(t - 0.04, f=30)

def trace(row, fs):
    prop = PropTorch(
        Acoustic(device=dev),
        shape=(200, 160), dh=dh, dt=dt,
        free_surface=fs)
    src = np.array([[80, row]])    # source
    rec = np.array([[[80, 150]]])  # below
    d = prop(w, src, rec, models=[vp])
    return d[0, :, 0, 0].cpu().numpy()

for row in (4, 12):
    a = trace(row, False)  # no sea surface
    b = trace(row, True)   # sea surface
    ghost = b - a          # only the ghost
    lag = np.argmax(-ghost) - np.argmax(a)
    print(row, f"{lag * dt * 1000:.1f} ms")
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
C1, C2 = "#1f77b4", "#d62728"


def save(fig, name):
    fig.savefig(name)
    plt.close(fig)
    print("saved", name)


res = {row: (trace(row, False), trace(row, True)) for row in (4, 12)}
# Figure 1: the receiver below the source, two source depths
fig, axes = plt.subplots(2, 1, figsize=(W, 3.9), sharex=True, sharey=True)
for ax, row in zip(axes, (4, 12)):
    a, b = res[row]
    s = np.abs(a).max()
    ax.plot(t * 1000, a / s, color="0.7", lw=3.0, label="no sea surface")
    ax.plot(t * 1000, b / s, color=C1, lw=1.5, label="with sea surface")
    ax.set_title(f"source in row {row}")
    ax.set_yticks([])
axes[0].legend(loc="upper right", fontsize=9)
axes[-1].set_xlim(220, 340)
axes[-1].set_xlabel("t (ms)")
save(fig, "fig1_traces.png")

# Figure 2: ratio of the amplitude spectra
fig, ax = plt.subplots(figsize=(W, 2.9))
nf = 8 * len(t)
f = np.fft.rfftfreq(nf, dt)
cols = {4: C1, 12: C2}
for row in (4, 12):
    a, b = res[row]
    ratio = np.abs(np.fft.rfft(b, nf)) / (np.abs(np.fft.rfft(a, nf)) + 1e-12)
    keep = f <= 100
    ax.plot(f[keep], ratio[keep], color=cols[row], label=f"row {row}")
    depth = (row + 0.93) * dh
    for m in (1, 2, 3, 4):
        fn = m * 1500 / (2 * depth)
        if fn < 100:
            ax.axvline(fn, color=cols[row], ls=":", lw=1)
ax.set_xlabel("frequency (Hz)")
ax.set_ylabel("amplitude ratio")
ax.set_xlim(0, 100); ax.set_ylim(0, 2.2)
ax.legend(loc="lower center", ncol=2, bbox_to_anchor=(0.5, 1.0))
save(fig, "fig2_spectrum.png")
# ===== End of the hidden part =====
