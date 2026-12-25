"""Compute the two spectral-element spotlight images' data, on the CPU:

- sem_doubling.npz: the model of the solver's notebook 63 and the element
  sides of its uniform and doubled meshes;
- sem_specfem.npz: the SPECFEM2D case of notebook 64 (topography, a fluid
  layer, a solid block), its mesh, and sweep's and SPECFEM2D's records.

    python sem_mesh_specfem.py <sweep checkout>
"""
import pathlib
import sys

import numpy as np
import torch

from sweep.sem import AcousticPotentialSEM2D, PropSEM, suggest_grading
from sweep.sem.io import read_specfem2d

HERE = pathlib.Path(__file__).parent


def sides(control_xy):
    """Each element's four sides through its nine control nodes, (4 E, 3, 2)."""
    c = np.asarray(control_xy)
    return np.concatenate([c[:, 0, :], c[:, 2, :], c[:, :, 0], c[:, :, 2]])


def doubling():
    nz, nx, dh = 161, 625, 10.0
    zz, xx = np.meshgrid(np.arange(nz) * dh, np.arange(nx) * dh, indexing="ij")
    vp = np.where(zz < 400, 1500.0 + 1.5 * zz, np.where(zz < 1000, 3000.0 + (zz - 400), 6000.0))
    vp = vp + 400.0 * np.exp(-((zz - 700.0) ** 2 + (xx - 3000.0) ** 2) / 200.0 ** 2)
    vp = torch.tensor(vp, dtype=torch.float32)
    grading = suggest_grading(vp, dh, coarsen=True)
    common = dict(shape=(nz, nx), dh=dh, dt=6e-4, free_surface=True, f_dominant=6.0, device="cpu")
    out = {"vp": vp.numpy(), "dh": dh}
    for name, kw in (("uniform", {}), ("doubled", grading.kwargs)):
        solver = PropSEM(AcousticPotentialSEM2D, **common, **kw)
        shift = np.array([solver._pad0[-1], solver._pad0[0]]) * dh
        out[name] = sides(solver.mesh.control_xy.cpu().numpy() - shift)
        out[name + "_n"] = solver.mesh.n_elements
    np.savez(HERE / "sem_doubling.npz", **out)
    print("elements", out["uniform_n"], "->", out["doubled_n"])


def specfem(sweep_root):
    case = pathlib.Path(sweep_root) / "test/sem/specfem_compare/import_cases/internal"
    run = read_specfem2d(case).to_sweep()
    t, rec = run.seismograms(impl="eager", dtype=torch.float64, device="cpu",
                             eager_options={"use_compile": False})
    ref = np.load(case / "specfem_ref.npz")
    name = "BXZ_d"
    theirs, keep = ref[name], int(ref["keep"])            # the reference keeps every keep-th sample
    ours, t = np.asarray(rec[name])[::keep][:len(theirs)], np.asarray(t)[::keep][:len(theirs)]
    assert ours.shape == theirs.shape, (ours.shape, theirs.shape)
    print("max difference / peak", np.abs(ours - theirs).max() / np.abs(theirs).max())
    np.savez(HERE / "sem_specfem.npz", sides=sides(run.mesh.control_xy.cpu().numpy()),
             x=run.mesh.x_e.numpy(), z=run.mesh.z_e.numpy(),
             vp=run.models[run.model_names.index("vp")].numpy(), t=t,
             ours=ours, theirs=theirs, sources=np.asarray(run.sources[0]),
             receivers=np.asarray(run.receivers[0]))


doubling()
specfem(sys.argv[1])
