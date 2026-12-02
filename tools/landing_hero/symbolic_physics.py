"""Symbolic-PDE image for the home-page spotlight: four equations that are not
seismic, each written with sweep.symbolic and run by PropTorch -- a radar
pulse (2-D Maxwell, TM mode), a tsunami over a shelf (linear shallow water),
linear MHD and a flexural plate (fourth derivatives).  The setups are those of
the solver's symbolic notebooks 90, 94, 95 and 96.

Writes symbolic_physics.npz next to this file (one field and its model outline
per equation, a few snapshots each); symbolic_physics_plot.py draws the tile.
Needs a sweep with sweep.symbolic (0.3.7 or later).
"""
import pathlib

import numpy as np
import torch

from sweep.propagator.options import EagerOptions, Full
from sweep.propagator.torch import PropTorch
from sweep.symbolic import PDE, Coefficient, Eq, Field, Model

OUT = pathlib.Path(__file__).with_name("symbolic_physics.npz")
DEV = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
torch.backends.cudnn.allow_tf32 = False
OPTS = EagerOptions(use_compile=False)


def ricker(nt, dt, f0):
    a = (np.pi * f0 * (np.arange(nt) * dt - 1.5 / f0)) ** 2
    return torch.tensor((1 - 2 * a) * np.exp(-a), dtype=torch.float32)


def snapshots(solver, wavelet, src, rec, models, steps, field, **kw):
    """The named field at the given steps, cropped to the model: (len(steps), nz, nx)."""
    with torch.no_grad():
        _, snap = solver(wavelet, src, rec, models=models, return_wavefield=True,
                         snapshot_times=list(steps), **kw)
    nz, nx = models[0].shape[-2:]
    x0, _, z0, _ = solver._runtime_padding()
    if snap.shape[-2] - nz < z0 or snap.shape[-1] - nx < x0:
        z0, x0 = (snap.shape[-2] - nz) // 2, (snap.shape[-1] - nx) // 2
    snap = snap[..., z0:z0 + nz, x0:x0 + nx]
    names = [f.name for f in solver.equation.field_specs]
    return snap[:, names.index(field), :, 0][:, 0].float().cpu().numpy()   # (step, shot, ...) -> shot 0


def maxwell():
    eps0, mu0 = 8.8541878128e-12, 1.25663706212e-6
    eps_r, mu_r = Model("eps_r"), Model("mu_r")
    inv_eps = Coefficient("inv_eps", 1 / (eps0 * eps_r))
    inv_mu = Coefficient("inv_mu", 1 / (mu0 * mu_r))
    ey = Field("Ey", time_order=1, source=True, receiver=True)
    hx = Field("Hx", time_order=1, stagger="z", receiver=True)
    hz = Field("Hz", time_order=1, stagger="x", receiver=True)
    eq = PDE([Eq(hx.dt, inv_mu * ey.dz), Eq(hz.dt, -inv_mu * ey.dx),
              Eq(ey.dt, inv_eps * (hx.dz - hz.dx))], name="MaxwellTM").build(ndim=2)
    nz, nx, h, f0 = 200, 300, 0.01, 4e8
    z, x = np.mgrid[0:nz, 0:nx]
    er = np.where(z > 130, 12.0, 4.0)
    er[(z - 80) ** 2 + (x - 190) ** 2 <= 10**2] = 30.0
    cmax = 1 / np.sqrt(eps0 * mu0 * er.min())
    dt, nt = 0.35 * h / cmax, 900
    models = [torch.tensor(er, dtype=torch.float32, device=DEV), torch.ones(nz, nx, device=DEV)]
    solver = PropTorch(eq(8, device=DEV), shape=(nz, nx), dh=h, dt=dt, nt=nt, dev=DEV, impl="eager",
                       memory=Full(), source_type=["Ey"], receiver_type=["Ey"], eager_options=OPTS)
    steps = list(range(479, 680, 20))
    w = snapshots(solver, ricker(nt, dt, f0), np.array([[100, 10]]),
                  np.array([[[ix, 10] for ix in range(nx)]]), models, steps, "Ey",
                  max_vel=cmax, pml_freq=f0)
    return w, er, (np.array(steps) + 1) * dt


def shallow_water():
    g = 9.81
    depth = Model("depth", unit="m")
    gh = Coefficient("gh", g * depth)
    eta = Field("eta", time_order=1, source=True, receiver=True)
    m = Field("M", time_order=1, stagger="x", receiver=True)
    n = Field("N", time_order=1, stagger="z", receiver=True)
    eq = PDE([Eq(n.dt, -gh * eta.dz), Eq(m.dt, -gh * eta.dx),
              Eq(eta.dt, -(m.dx + n.dz))], name="ShallowWater").build(ndim=2)
    ny, nx, h, dt, nt, f0 = 200, 300, 2000.0, 3.0, 1800, 1.2e-3
    y, x = np.mgrid[0:ny, 0:nx]
    d = 200.0 + 3800.0 / (1 + np.exp((x - 200) / 8.0))
    d = d - 150.0 * np.exp(-((y - 120) ** 2 + (x - 250) ** 2) / (2 * 12.0**2))
    solver = PropTorch(eq(8, device=DEV), shape=(ny, nx), dh=h, dt=dt, nt=nt, dev=DEV, impl="eager",
                       memory=Full(), source_type=["eta"], receiver_type=["eta"], eager_options=OPTS)
    steps = list(range(899, 1300, 40))
    w = snapshots(solver, ricker(nt, dt, f0), np.array([[60, 80]]),
                  np.array([[[ix, 80] for ix in range(nx)]]),
                  [torch.tensor(d, dtype=torch.float32, device=DEV)], steps, "eta",
                  max_vel=200.0, pml_freq=f0)
    return w, d, (np.array(steps) + 1) * dt


def mhd():
    rho, cs, b0 = Model("rho"), Model("cs"), Model("B0")
    inv_rho = Coefficient("inv_rho", 1 / rho)
    b0_rho = Coefficient("b0_rho", b0 / rho)
    kappa = Coefficient("kappa", rho * cs**2)
    vx = Field("vx", time_order=1, stagger="x", receiver=True)
    vz = Field("vz", time_order=1, stagger="z", receiver=True)
    p = Field("p", time_order=1, source=True, receiver=True)
    bx = Field("bx", time_order=1, stagger=("z", "x"), receiver=True)
    bz = Field("bz", time_order=1, receiver=True)
    eq = PDE([Eq(vx.dt, -inv_rho * p.dx + b0_rho * (bx.dz - bz.dx)), Eq(vz.dt, -inv_rho * p.dz),
              Eq(bx.dt, b0 * vx.dz), Eq(bz.dt, -b0 * vx.dx),
              Eq(p.dt, -kappa * (vx.dx + vz.dz))], name="MHD2D").build(ndim=2)
    n, h, f0 = 241, 1.0, 0.04
    cmax = np.sqrt(1 + 0.8**2)
    dt, nt = 0.35 * h / cmax, 420
    models = [torch.ones(n, n, device=DEV), torch.ones(n, n, device=DEV),
              torch.full((n, n), 0.8, device=DEV)]
    solver = PropTorch(eq(8, device=DEV), shape=(n, n), dh=h, dt=dt, nt=nt, dev=DEV, impl="eager",
                       memory=Full(), source_type=["p"], receiver_type=["p"], eager_options=OPTS)
    steps = list(range(199, 340, 12))
    w = snapshots(solver, ricker(nt, dt, f0), np.array([[n // 2, n // 2]]),
                  np.array([[[n // 2, n // 2]]]), models, steps, "p", max_vel=cmax, pml_freq=f0)
    return w, None, (np.array(steps) + 1) * dt


def flexural():
    kappa = Model("kappa")
    u = Field("u", source=True, receiver=True)
    eq = PDE([Eq(u.dt2, -kappa * (u.dx4 + u.dz4))], name="Flexural").build(ndim=2)
    n, h, dt, nt, f0 = 241, 1.0, 0.1, 1950, 0.02
    z, x = np.mgrid[0:n, 0:n]
    disk = ((z - 120) ** 2 + (x - 165) ** 2 < 22**2).astype(np.float32)
    kap = torch.tensor(1.0 + 2.0 * disk, device=DEV)
    solver = PropTorch(eq(8, device=DEV), shape=(n, n), dh=h, dt=dt, nt=nt, dev=DEV, impl="eager",
                       memory=Full(), eager_options=OPTS)
    steps = list(range(899, 1400, 50))
    w = snapshots(solver, ricker(nt, dt, f0), np.array([[n // 2, n // 2]]),
                  np.array([[[n // 2, n // 2]]]), [kap], steps, "u", max_vel=1.0, pml_freq=f0)
    return w, disk, (np.array(steps) + 1) * dt


if __name__ == "__main__":
    out = {}
    for name, fn in (("maxwell", maxwell), ("shallow", shallow_water), ("mhd", mhd), ("flexural", flexural)):
        w, model, t = fn()
        assert np.isfinite(w).all(), name
        out[f"{name}_w"], out[f"{name}_t"] = w.astype(np.float32), t
        if model is not None:
            out[f"{name}_model"] = np.asarray(model, dtype=np.float32)
        print(f"{name:9s} {w.shape} on {DEV}")
    np.savez_compressed(OUT, **out)
    print("->", OUT)
