# sweepx tutorial 10: the Ricker wavelet.
# Every code block of the page, in order, plus the checks and the figure code
# that the page leaves out (between "Not shown on the page" and "End").
# Run: python ricker_wavelet.py   (writes the figures next to the script)

# ===== Ricker wavelets at three peak frequencies =====
import numpy as np
from sweep.signal import ricker

dt = 5e-4
tw = np.arange(-0.3, 0.3, dt)
fq = np.fft.rfftfreq(len(tw), dt)
for f in (5, 15, 30):
    w = ricker(tw, f=f)
    spec = np.abs(np.fft.rfft(w))
    spec /= spec.max()
    fmax = fq[spec > 0.05].max()
    print(f"{f} Hz → up to {fmax:.0f} Hz")

# ===== A thin layer =====
import torch
from sweep.equations import Acoustic
from sweep.propagator.torch import PropTorch
if torch.cuda.is_available():
    dev = "cuda"
elif torch.backends.mps.is_available():
    dev = "mps"  # Apple GPU
else:
    dev = "cpu"

vp0 = torch.full((280, 100), 2000.0,
                 device=dev)
vp = vp0.clone()
vp[200:220] = 2500.0  # 50 m thick layer
t = np.arange(2000) * dt
src = np.array([[50, 4]])
rec = np.array([[[50, 4]]])
eq = Acoustic(device=dev)
prop = PropTorch(eq, dh=2.5,
                 dt=dt, shape=(280, 100))
trace = {}
for f in (5, 15, 30):
    w = ricker(t - 0.25, f=f)
    d = prop(w, src, rec, models=[vp])
    d0 = prop(w, src, rec, models=[vp0])
    d = d - d0  # drop the direct wave
    trace[f] = d[0, :, 0, 0].cpu().numpy()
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


cols = {5: C1, 15: C3, 30: C2}
fig, axes = plt.subplots(2, 1, figsize=(W, 4.6))
nfft = 8 * len(tw)
fq8 = np.fft.rfftfreq(nfft, dt)
for f in (5, 15, 30):
    w = ricker(tw, f=f)
    axes[0].plot(tw * 1000, w, color=cols[f], label=f"{f} Hz")
    s = np.abs(np.fft.rfft(w, nfft)); s /= s.max()
    axes[1].plot(fq8, s, color=cols[f], label=f"{f} Hz")
axes[0].set_xlim(-250, 250)
axes[0].set_xlabel("t (ms)")
axes[0].set_yticks([0, 1])
axes[0].set_title("waveform")
axes[0].legend(loc="upper right", fontsize=9)
axes[1].set_xlim(0, 100)
axes[1].set_ylim(0, 1.08)
axes[1].set_xlabel("frequency (Hz)")
axes[1].set_title("amplitude spectrum")
save(fig, "fig1_ricker.png")

fig, ax = plt.subplots(figsize=(W, 3.2))
tt = 0.25 + 2 * (500 - 10) / 2000          # arrival from the top of the layer
tb = tt + 2 * 50 / 2500                    # arrival from its base
win = (t > 0.55) & (t < 0.99)
for k, f in enumerate((5, 15, 30)):
    y = trace[f]
    ax.plot(t[win] * 1000, y[win] / np.abs(y[win]).max() * 0.45 - k, color=cols[f])
    ax.text(565, -k + 0.2, f"{f} Hz", color=cols[f], fontsize=10)
for x in (tt, tb):
    ax.axvline(x * 1000, color="0.6", ls=":", lw=1, zorder=0)
ax.set_yticks([])
ax.set_xlim(550, 1000)
ax.set_xlabel("t (ms)")
save(fig, "fig2_thinlayer.png")
for f in (5, 15, 30):
    y = trace[f]
    print(f, "direct", f"{np.abs(y[t < 0.55]).max():.3g}", "refl", f"{np.abs(y[win]).max():.3g}")
# ===== End of the hidden part =====
