"""End-to-end smoke for illumination preconditioning (§3.5).

Verifies:
* the new ``illumination_precondition`` spec parses through the FWISpec
* a grid-mode FWI run completes without crashing when the flag is on
* the gradient applied to vp differs from the un-preconditioned baseline
  (i.e. the precondition actually fires; not a silent no-op)
* the reparam two-pass-full path also runs with the flag on

Synthetic 2-D problem on the eager backend (small + cheap; the wiring
is dim-agnostic, so verifying the wiring on 2-D exercises the same
runner branches as the 3-D OBN production case).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

from sweepx.tasks import TaskRunner, load_task


def _write(spec_dict, path: Path) -> Path:
    path.write_text(yaml.safe_dump(spec_dict, sort_keys=False))
    return path


def _baseline_fwi_spec(tmp_path: Path) -> dict:
    shape = (48, 48)
    init_vp = np.full(shape, 2500.0, dtype=np.float32)
    true_vp = (2200.0 + 600.0 * np.linspace(0, 1, shape[0])[:, None]
               * np.ones(shape)).astype(np.float32)
    init_path = tmp_path / "init.npy"
    true_path = tmp_path / "true.npy"
    np.save(init_path, init_vp)
    np.save(true_path, true_vp)
    return {
        "task_type": "fwi",
        "output_dir": str(tmp_path / "tasks"),
        "grid": {"dh": 10.0},
        # 0.125 s: the 12 Hz wavelet (peak at 0.08 s) and the near-offset
        # direct arrivals are in the window.
        "time": {"dt": 0.001, "nt": 125},
        "wavelet": {"kind": "ricker", "fm": 12.0, "delay": 0.08, "scale": 1.0},
        "geometry": {
            "kind": "line",
            "sources": {"step": 8, "depth": 2, "start": 6, "stop": 42},
            "receivers": {"step": 2, "depth": 4, "start": 4, "stop": 44},
        },
        "physics": {
            "equation": "Acoustic", "spatial_order": 8, "abcn": 12,
            "free_surface": False, "pml_type": "cpmlr",
            "source_type": ["h1"], "receiver_type": ["h1"],
        },
        # Uncompiled eager: Inductor would compile a new step graph per
        # propagator, which costs far more than these small runs; what is
        # tested here does not depend on it.
        "backend": {"impl": "eager", "use_ckpt": False,
                    "eager_options": {"use_compile": False}},
        "init_model": {"name": "vp", "path": str(init_path)},
        "obs": {"synthetic_from": {"name": "vp", "path": str(true_path)}},
        "optimizer": {"kind": "adam", "lr": 5.0, "eps": 1.0e-22},
        "epochs": 2, "batchsize": 2, "show_every": 1,
    }


def test_illumination_precondition_grid_mode_runs(tmp_path):
    spec_dict = _baseline_fwi_spec(tmp_path)
    spec_dict["epochs"] = 1   # the precondition runs in every train step
    spec_dict["illumination_precondition"] = {
        "enabled": True, "epsilon": 1.0e-6, "exponent": 0.5,
    }
    result = TaskRunner().run(load_task(_write(spec_dict, tmp_path / "fwi.yaml")))
    assert result.status.state == "success", result.status.error


def test_illumination_precondition_reparam_two_pass_runs(tmp_path):
    spec_dict = _baseline_fwi_spec(tmp_path)
    spec_dict["epochs"] = 1   # the precondition runs in every train step
    spec_dict["illumination_precondition"] = {
        "enabled": True, "epsilon": 1.0e-6, "exponent": 0.5,
    }
    spec_dict["reparam"] = {
        "kind": "velocity_inr",
        "hidden_features": 32, "hidden_layers": 2,
        "first_omega0": 10.0, "hidden_omega0": 10.0,
        "vp_mean": 0.0, "vp_std": 50.0,
        "lr": 1.0e-4,
        "backward_mode": "two_pass_full",
        "hash": {"enabled": False},
    }
    result = TaskRunner().run(load_task(_write(spec_dict, tmp_path / "fwi_rp.yaml")))
    assert result.status.state == "success", result.status.error


def test_illumination_eager_warning_then_noop(tmp_path, capsys):
    """The eager backend does not populate ``solver.{source,receiver}_illumination``
    so the precondition silently falls back to a no-op.

    The runner must emit a clear WARN line so users on the eager smoke
    backend don't think they're actually running with illumination
    preconditioning. Numerical correctness of the precondition is
    validated end-to-end in the C-backend integration tests / the
    legacy 3-D OBN comparison runs (out of scope for this 2-D unit test).
    """
    base_spec = _baseline_fwi_spec(tmp_path)
    base_spec["seed"] = 7
    base_spec["epochs"] = 2
    on_spec = dict(base_spec)
    on_spec["illumination_precondition"] = {
        "enabled": True, "epsilon": 1.0e-6, "exponent": 0.5,
    }
    r_off = TaskRunner().run(load_task(_write(base_spec, tmp_path / "off.yaml")))
    capsys.readouterr()  # drop the off-run captures
    r_on = TaskRunner().run(load_task(_write(on_spec, tmp_path / "on.yaml")))
    on_out = capsys.readouterr().out
    assert r_off.status.state == "success" and r_on.status.state == "success"
    assert "[illum] WARN" in on_out
    # Eager loss trajectory is identical with vs without illum (no-op).
    loss_off = np.load(r_off.task_dir / "output" / "loss.npy")
    loss_on = np.load(r_on.task_dir / "output" / "loss.npy")
    np.testing.assert_allclose(loss_off, loss_on)


def test_illumination_with_local_window_rejected(tmp_path):
    spec_dict = _baseline_fwi_spec(tmp_path)
    spec_dict["local_model_window"] = True
    spec_dict["illumination_precondition"] = {
        "enabled": True, "epsilon": 1.0e-6, "exponent": 0.5,
    }
    result = TaskRunner().run(load_task(_write(spec_dict, tmp_path / "bad.yaml")))
    assert result.status.state == "failed"
    err = (result.status.error or "").lower()
    assert "local_model_window" in err and "illumination" in err


def _run(tmp_path, name, **changes):
    spec = {**_baseline_fwi_spec(tmp_path), "seed": 7, **changes}
    result = TaskRunner().run(load_task(_write(spec, tmp_path / f"{name}.yaml")))
    assert result.status.state == "success", result.status.error
    return result.task_dir / "output"


def _on_the_compiled_backend(tmp_path, capsys, name, **changes):
    """The run's model, on a GPU or the CPU host core; skips without either."""
    out = _run(tmp_path, name, backend={"impl": "c", "use_ckpt": False},
               device="cuda" if torch.cuda.is_available() else "cpu", **changes)
    text = capsys.readouterr().out
    if "runs impl='eager'" in text:
        pytest.skip("no compiled sweep core for this device")
    return np.load(out / "inverted_vp.npy"), text


_ON = {"illumination_precondition": {"enabled": True, "relative_epsilon": 1.0e-3}}


_REPARAM = {"kind": "velocity_inr", "hidden_features": 16, "hidden_layers": 1,
            "vp_mean": 0.0, "vp_std": 50.0, "lr": 1.0e-4,
            "backward_mode": "two_pass_full", "hash": {"enabled": False}}


@pytest.mark.parametrize("mode", ["grid", "two_pass_full", "two_pass_chunked"])
def test_the_solver_is_asked_for_illumination(tmp_path, monkeypatch, mode):
    """The compiled backend computes illumination only when asked. The two-pass
    step and then the grid path each went without asking, and did not say so."""
    from sweepx.tasks.tasks import fwi

    asked = []
    accumulate = fwi._accumulate_illumination
    monkeypatch.setattr(fwi, "_accumulate_illumination", lambda solver, *sums: (
        asked.append(getattr(solver, "compute_illumination", False)),
        accumulate(solver, *sums))[1])
    changes = {} if mode == "grid" else {
        "reparam": {**_REPARAM, "backward_mode": mode}}
    _run(tmp_path, "fwi", epochs=1, **_ON, **changes)
    assert asked and all(asked)


def test_grid_mode_preconditions_on_the_compiled_backend(tmp_path, capsys):
    """On and off give different models (they were the same to the bit)."""
    on, text = _on_the_compiled_backend(tmp_path, capsys, "on", **_ON)
    off, _ = _on_the_compiled_backend(tmp_path, capsys, "off")
    assert "[illum] WARN" not in text
    assert np.isfinite(on).all() and np.abs(on - off).max() > 0.5     # m/s


def test_an_equation_without_illumination_warns_once(tmp_path, capsys):
    """The compiled core returns zeros for Acoustic1st: the gradient is left
    alone (1/sqrt(eps) would scale it against the smoothing prior)."""
    physics = {**_baseline_fwi_spec(tmp_path)["physics"], "equation": "Acoustic1st",
               "pml_type": "cpmls",
               "source_type": ["p"], "receiver_type": ["p"]}
    rho = {"name": "rho", "constant": 2000.0, "shape": [48, 48]}
    models = {"physics": physics, "init_model": None,
              "init_models": [{"name": "vp", "path": str(tmp_path / "init.npy")}, rho],
              "obs": {"synthetic_from_models": [
                  {"name": "vp", "path": str(tmp_path / "true.npy")}, rho]}}
    on, text = _on_the_compiled_backend(
        tmp_path, capsys, "on", illumination_precondition={"enabled": True}, **models)
    off, _ = _on_the_compiled_backend(tmp_path, capsys, "off", **models)
    assert text.count("is NOT preconditioned: the solver returned no") == 1
    np.testing.assert_array_equal(on, off)


def test_lbfgs_says_it_does_not_precondition(tmp_path, capsys):
    _run(tmp_path, "fwi", epochs=1, batchsize=5,
         optimizer={"kind": "lbfgs", "lr": 1.0}, **_ON)
    assert "is NOT preconditioned: L-BFGS" in capsys.readouterr().out


def test_no_illumination_leaves_the_gradient_alone():
    from sweepx.tasks._helpers.illumination import _apply_illumination_precond

    zero, one = torch.zeros(3), torch.ones(3)
    for sums in ((None, None), (zero, one)):
        for relative in (None, 1.0e-3):
            grad = torch.tensor([1.0, 2.0, 3.0])
            assert not _apply_illumination_precond(
                grad, *sums, eps=1.0e-6, exponent=0.5, relative_epsilon=relative)
            assert grad.tolist() == [1.0, 2.0, 3.0]
    grad = torch.tensor([1.0, 2.0, 3.0])
    assert _apply_illumination_precond(grad, 4 * one, one, eps=1.0e-12, exponent=0.5)
    torch.testing.assert_close(grad, torch.tensor([0.5, 1.0, 1.5]))


@pytest.mark.parametrize("reparam", [None, _REPARAM], ids=["grid", "two_pass"])
def test_smoothing_beside_illumination_warns_once(tmp_path, capsys, reparam):
    """The data gradient is divided, the smoothing gradient is not."""
    said = "smooth_regularization is not scaled by the illumination"
    smooth = {"smooth_regularization": {"weight": 0.1}, "reparam": reparam}
    _, both = _on_the_compiled_backend(tmp_path, capsys, "both", **_ON, **smooth)
    assert both.count(said) == 1
    _, only = _on_the_compiled_backend(tmp_path, capsys, "only", reparam=reparam, **_ON)
    _, none = _on_the_compiled_backend(tmp_path, capsys, "none", **smooth)
    assert said not in only and said not in none
