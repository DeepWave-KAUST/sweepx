"""Apple-silicon timings for the home-page spotlight: one acoustic forward and
gradient (200 x 300 grid, 600 steps, notebook 103's setup with the built-in
Acoustic) on the Apple GPU (MPS) and on the CPU, eager and torch.compile'd.
Run it on the Mac the tile quotes.

Writes apple_silicon.json next to this file (warm-call seconds, the machine,
torch, sweep, and each run's distance to the CPU eager record and gradient);
apple_silicon_plot.py draws the tile.
"""
import json
import pathlib
import platform
import subprocess
import time

import numpy as np
import torch

import sweep
from sweep.equations import Acoustic
from sweep.propagator.options import EagerOptions, Full
from sweep.propagator.torch import PropTorch

OUT = pathlib.Path(__file__).with_name("apple_silicon.json")
NZ, NX, DH, DT, NT = 200, 300, 10.0, 1e-3, 600

z, x = np.mgrid[0:NZ, 0:NX]
VEL = torch.tensor(np.where(z > 80 + 12 * np.sin(2 * np.pi * x / NX), 2600.0, 1800.0), dtype=torch.float32)
a = (np.pi * 12.0 * (np.arange(NT) * DT - 1.5 / 12.0)) ** 2
WAVELET = torch.tensor((1 - 2 * a) * np.exp(-a), dtype=torch.float32)
SRC = np.array([[150, 10]])
REC = np.array([[[ix, 5] for ix in range(0, NX, 3)]])


def sync(dev):
    if dev == "mps":
        torch.mps.synchronize()


def run(dev, compile, repeats=3):
    solver = PropTorch(Acoustic(device=dev), shape=(NZ, NX), dh=DH, dt=DT, nt=NT, dev=dev, impl="eager",
                       memory=Full(), abcn=20, eager_options=EagerOptions(use_compile=compile))
    model = VEL.to(dev).requires_grad_(True)
    best = float("inf")
    for _ in range(repeats):                    # the first call compiles; keep the best warm one
        model.grad = None
        sync(dev)
        t0 = time.perf_counter()
        d = solver(WAVELET, SRC, REC, models=[model])
        d.square().sum().backward()
        sync(dev)
        best = min(best, time.perf_counter() - t0)
    return d.detach().cpu(), model.grad.cpu(), best


if __name__ == "__main__":
    runs = {}
    for dev in ("mps", "cpu"):
        for compile in (False, True):
            runs[f"{dev} {'compiled' if compile else 'eager'}"] = run(dev, compile)
    ref_d, ref_g, _ = runs["cpu eager"]
    rel = lambda a, b: float((a - b).norm() / b.norm())
    chip = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True).stdout.strip()
    mem = int(subprocess.run(["sysctl", "-n", "hw.memsize"], capture_output=True, text=True).stdout) // 2**30
    out = {"machine": f"{chip}, {mem} GB", "macos": platform.mac_ver()[0], "torch": torch.__version__,
           "sweep": sweep.__version__, "threads": torch.get_num_threads(),
           "setup": f"Acoustic, {NZ}x{NX} grid, {NT} steps, forward + gradient",
           "seconds": {k: v[2] for k, v in runs.items()},
           "rel_record": {k: rel(v[0], ref_d) for k, v in runs.items() if k != "cpu eager"},
           "rel_gradient": {k: rel(v[1], ref_g) for k, v in runs.items() if k != "cpu eager"}}
    OUT.write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))
