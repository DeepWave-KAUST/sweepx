"""Schema + dispatch smoke tests for the new ``task_type: rtm``.

Covers:
  * RTMSpec parses a minimal YAML and round-trips through dump/load.
  * The TaskRunner dispatcher table includes ``"rtm"`` and routes it to
    ``_run_rtm``.

No end-to-end runner exercise — RTM needs the c-backend's ``solver.rtm``
which requires a CUDA-capable build; that path is validated by the
ibex smoke run, not here.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from sweepx.tasks import (
    RTMImagingSpec,
    RTMSpec,
    TaskRunner,
    dump_task,
    load_task,
    load_task_from_dict,
    new_template,
)

# RTM always snapshots solver.source_illumination, which only the compiled
# backend populates — so the end-to-end RTM test needs a real CUDA build.
_CUDA = pytest.importorskip('torch').cuda.is_available()


def _minimal_rtm_dict(tmp_path: Path) -> dict:
    # The path doesn't need to point at a real file for schema validation —
    # the loader just resolves it. We use a tmp path so YAML round-trips
    # produce a consistent absolute string.
    vp_path = tmp_path / "inverted_vp.npy"
    vp_path.write_bytes(b"placeholder")
    plan_path = tmp_path / "plan.npz"
    plan_path.write_bytes(b"placeholder")
    return {
        "task_type": "rtm",
        "output_dir": str(tmp_path / "rtm_runs"),
        "device": "cpu",
        "grid": {"dh": 12.5, "shape": [401, 2305]},
        "time": {"dt": 0.001, "nt": 6000},
        "wavelet": {"kind": "ricker", "fm": 8.0, "delay": 0.18, "scale": 1.0},
        "geometry": {
            "kind": "from_plan",
            "plan_path": str(plan_path),
            "dedupe": True,
        },
        "obs": {
            "plan": {"plan_path": str(plan_path), "cache_all": True},
        },
        "physics": {
            "equation": "Acoustic",
            "spatial_order": 8,
            "abcn": 20,
            "free_surface": True,
            "pml_type": "cpmlr",
            "source_type": ["h1"],
            "receiver_type": ["h1"],
        },
        "backend": {"impl": "c", "use_ckpt": False},
        "velocity_model": {"name": "vp", "path": str(vp_path)},
        "loss": {"kind": "trace_cosine", "trace_cosine_demean": True},
        "imaging": {
            "shots_per_batch": 1,
            "filter_lowcut_hz": 3.0,
            "filter_highcut_hz": 25.0,
            "filter_order": 4,
            "filter_padtype": "odd",
            "illumination_epsilon": 1.0e-6,
            "normalize_by_illumination": True,
            "save_per_shot": False,
            "live_update_every_batches": 20,
            "loss_kind": "trace_cosine",
            "trace_cosine_demean": True,
        },
    }


def test_rtm_minimal_dict_parses(tmp_path):
    spec_dict = _minimal_rtm_dict(tmp_path)
    spec = load_task_from_dict(spec_dict, base_dir=tmp_path)
    assert isinstance(spec, RTMSpec)
    assert spec.task_type == "rtm"
    assert spec.imaging.shots_per_batch == 1
    assert spec.imaging.loss_kind == "trace_cosine"
    assert spec.velocity_model.name == "vp"
    assert spec.local_model_window is None


def test_rtm_yaml_round_trip(tmp_path):
    spec_dict = _minimal_rtm_dict(tmp_path)
    yaml_path = tmp_path / "rtm.yaml"
    yaml_path.write_text(yaml.safe_dump(spec_dict, sort_keys=False))

    spec = load_task(yaml_path)
    assert isinstance(spec, RTMSpec)

    dumped_path = tmp_path / "rtm_dumped.yaml"
    dump_task(spec, dumped_path)
    spec2 = load_task(dumped_path)
    assert type(spec) is type(spec2)
    assert spec.task_type == spec2.task_type == "rtm"
    assert spec.imaging.filter_lowcut_hz == spec2.imaging.filter_lowcut_hz
    assert spec.imaging.shots_per_batch == spec2.imaging.shots_per_batch


def test_rtm_template_round_trip(tmp_path):
    """The shipped ``new_template('rtm')`` validates."""
    template = new_template("rtm")
    yaml_path = tmp_path / "rtm_template.yaml"
    yaml_path.write_text(yaml.safe_dump(template, sort_keys=False))
    spec = load_task(yaml_path)
    assert isinstance(spec, RTMSpec)
    assert spec.task_type == "rtm"


def test_rtm_dispatcher_registered(tmp_path):
    """The TaskRunner.run() dispatcher must include 'rtm' → _run_rtm.

    We can't exercise _run_rtm end-to-end without a GPU + plan files, so the
    test inspects the dispatcher contract directly. This mirrors how the FWI
    smoke + e2e tests are split.
    """
    runner = TaskRunner()
    # The dispatcher is built inside .run(); we test it indirectly by asserting
    # the bound method exists on the runner.
    assert hasattr(runner, "_run_rtm"), (
        "TaskRunner._run_rtm is missing — dispatcher will fail at run-time."
    )
    # Touch the underlying helper too so a typo would surface here, not in
    # an end-to-end run.
    from sweepx.tasks._helpers.plotting import (
        _crop_padded_volume_to_model, _save_rtm_qc_pngs,
    )
    assert callable(_crop_padded_volume_to_model)
    assert callable(_save_rtm_qc_pngs)

    # Also exercise the registry path that the runner uses to look up the spec
    # class: it must include "rtm" mapped to RTMSpec.
    from sweepx.tasks.registry import TASK_TYPES
    assert TASK_TYPES["rtm"] is RTMSpec


def test_rtm_velocity_model_required(tmp_path):
    spec_dict = _minimal_rtm_dict(tmp_path)
    spec_dict.pop("velocity_model")
    with pytest.raises(ValidationError):
        load_task_from_dict(spec_dict, base_dir=tmp_path)


def test_rtm_imaging_defaults():
    """RTMImagingSpec's defaults survive a no-args construction."""
    spec = RTMImagingSpec()
    assert spec.shots_per_batch == 1
    assert spec.filter_lowcut_hz is None
    assert spec.filter_highcut_hz is None
    assert spec.illumination_epsilon == 1.0e-6
    assert spec.normalize_by_illumination is True
    assert spec.save_per_shot is False
    assert spec.live_update_every_batches == 10
    assert spec.loss_kind == "trace_cosine"


def test_rtm_local_window_shorthand(tmp_path):
    """The ``true`` / ``false`` shorthand for local_model_window mirrors FWI."""
    spec_dict = _minimal_rtm_dict(tmp_path)
    spec_dict["local_model_window"] = True
    spec = load_task_from_dict(spec_dict, base_dir=tmp_path)
    assert spec.local_model_window is not None
    assert spec.local_model_window.enabled is True

    spec_dict["local_model_window"] = False
    spec2 = load_task_from_dict(spec_dict, base_dir=tmp_path)
    assert spec2.local_model_window is None


@pytest.mark.skipif(not _CUDA, reason="RTM needs the compiled backend (impl='c')")
def test_rtm_runs_end_to_end_with_synthetic_obs(tmp_path):
    """RTM against `obs.synthetic_from` must actually run.

    Regression: `_fwi_generate_obs` is shared with the RTM runner but read
    `spec.model_plan` as an attribute, and `RTMSpec` has no such field — so
    every RTM run whose obs was NOT a plan died with
    `AttributeError: 'RTMSpec' object has no attribute 'model_plan'`.
    Nothing caught it because the other RTM tests stop at schema parsing and
    all of them use `obs.plan`.
    """
    import numpy as np
    import yaml as _yaml

    from sweepx.tasks import TaskRunner, load_task

    shape = (48, 48)
    true_vp = (2200 + 600 * np.linspace(0, 1, shape[0])[:, None]
               * np.ones(shape)).astype(np.float32)
    smooth_vp = np.full(shape, 2500.0, dtype=np.float32)
    true_path, smooth_path = tmp_path / "true.npy", tmp_path / "smooth.npy"
    np.save(true_path, true_vp)
    np.save(smooth_path, smooth_vp)

    spec_dict = {
        "task_type": "rtm",
        "output_dir": str(tmp_path / "tasks"),
        "grid": {"dh": 10.0},
        "time": {"dt": 0.001, "nt": 200},
        "wavelet": {"kind": "ricker", "fm": 15.0, "delay": 0.08, "scale": 1.0},
        "geometry": {
            "kind": "line",
            "sources": {"step": 12, "depth": 2, "start": 6, "stop": 42},
            "receivers": {"step": 2, "depth": 4, "start": 4, "stop": 44},
        },
        "physics": {"equation": "Acoustic", "spatial_order": 8, "abcn": 12,
                    "free_surface": False, "pml_type": "cpmlr",
                    "source_type": ["h1"], "receiver_type": ["h1"]},
        "backend": {"impl": "c"},
        "velocity_model": {"name": "vp", "path": str(smooth_path)},
        "obs": {"synthetic_from": {"name": "vp", "path": str(true_path)}},
        "imaging": {"shots_per_batch": 2},
    }
    yaml_path = tmp_path / "rtm_synth.yaml"
    yaml_path.write_text(_yaml.safe_dump(spec_dict, sort_keys=False))

    result = TaskRunner().run(load_task(yaml_path))
    assert result.status.state == "success", result.status.error
    image = np.load(result.task_dir / "output" / "rtm_image.npy")
    assert image.shape == shape
    assert np.all(np.isfinite(image)) and np.abs(image).max() > 0


# ---------- failure handling: shape mismatch, failed batches --------------

def _tiny_rtm_dict(tmp_path: Path, *, grid_shape=None, true_path=None) -> dict:
    """A CPU / eager RTM small enough to set up in a second."""
    import numpy as np

    shape = (24, 36)
    vp_path = tmp_path / "vp.npy"
    np.save(vp_path, np.full(shape, 2000.0, dtype=np.float32))
    if true_path is None:
        true_path = tmp_path / "true.npy"
        true = np.full(shape, 2000.0, dtype=np.float32)
        true[12:] = 2600.0
        np.save(true_path, true)
    grid = {"dh": 10.0}
    if grid_shape is not None:
        grid["shape"] = list(grid_shape)
    return {
        "task_type": "rtm",
        "output_dir": str(tmp_path / "runs"),
        "device": "cpu",
        "grid": grid,
        "time": {"dt": 0.001, "nt": 120},
        "wavelet": {"kind": "ricker", "fm": 15.0, "delay": 0.06},
        "geometry": {"kind": "line",
                     "sources": {"step": 10, "depth": 2, "start": 6, "stop": 32},
                     "receivers": {"step": 2, "depth": 2}},
        "physics": {"equation": "Acoustic", "abcn": 8, "free_surface": False},
        # Uncompiled: the forward that synthesises obs is all that runs here
        # (the batches are monkeypatched), and Inductor would spend far longer
        # compiling its step than the 120 steps take.
        "backend": {"impl": "eager", "use_ckpt": False,
                    "eager_options": {"use_compile": False}},
        "velocity_model": {"name": "vp", "path": str(vp_path)},
        "obs": {"synthetic_from": {"name": "vp", "path": str(true_path)}},
        "imaging": {"shots_per_batch": 1},
    }


def test_rtm_refuses_a_grid_shape_that_is_not_the_model_shape(tmp_path):
    """grid.shape [401, 2305] against a [320, 2285] model used to fail inside
    every batch (CPML aux tensor mismatch), each failure swallowed. It is now
    refused before any data is read: the true model here does not even exist."""
    spec = load_task_from_dict(
        _tiny_rtm_dict(tmp_path, grid_shape=(30, 36), true_path=tmp_path / "absent.npy"),
        base_dir=tmp_path)
    result = TaskRunner().run(spec)
    assert result.status.state == "failed"
    assert "ValueError" in result.status.error
    assert "[30, 36]" in result.status.error and "[24, 36]" in result.status.error


def test_rtm_with_every_batch_failing_is_a_failed_run(tmp_path, monkeypatch):
    def _boom(self, **kw):
        raise RuntimeError(f"boom in batch {kw['global_batch_index']}")

    monkeypatch.setattr(TaskRunner, "_rtm_process_batch", _boom)
    result = TaskRunner().run(load_task_from_dict(_tiny_rtm_dict(tmp_path),
                                                  base_dir=tmp_path))
    assert result.status.state == "failed"
    assert "all 3 shot batches failed" in result.status.error
    assert "boom in batch 0" in result.status.error
    assert not (result.task_dir / "output" / "rtm_image.npy").exists()


def test_rtm_counts_and_reports_a_partial_failure(tmp_path, monkeypatch, capsys):
    def _first_fails(self, **kw):
        if kw["global_batch_index"] == 0:
            raise RuntimeError("boom")

    monkeypatch.setattr(TaskRunner, "_rtm_process_batch", _first_fails)
    result = TaskRunner().run(load_task_from_dict(_tiny_rtm_dict(tmp_path),
                                                  base_dir=tmp_path))
    assert result.status.state == "success", result.status.error
    assert result.status.summary["n_failed"] == 1
    assert result.status.summary["n_batches"] == 3
    assert "WARNING: 1 of 3 shot batches FAILED" in capsys.readouterr().out


def test_rtm_on_eager_writes_an_unnormalised_image(tmp_path):
    """impl='eager' computes no illumination (only the compiled core does), which
    is the only backend on a Mac. RTM used to fail every batch on it ("backend did
    not expose solver.source_illumination"); it now writes the image, marks it
    unnormalised, and writes no illumination files."""
    import numpy as np
    import yaml as _yaml

    yaml_path = tmp_path / "rtm_eager.yaml"
    yaml_path.write_text(_yaml.safe_dump(_tiny_rtm_dict(tmp_path), sort_keys=False))
    result = TaskRunner().run(load_task(yaml_path))
    assert result.status.state == "success", result.status.error
    out = result.task_dir / "output"
    image = np.load(out / "rtm_image.npy")
    assert np.all(np.isfinite(image)) and np.abs(image).max() > 0
    assert not (out / "source_illumination.npy").exists()
    assert not (out / "receiver_illumination.npy").exists()
    np.testing.assert_array_equal(np.load(out / "rtm_image_normalised.npy"), image)
    with np.load(out / "rtm_result.npz") as z:
        assert not bool(z["illumination_available"])
        assert "source_illumination" not in z.files
    qc = result.task_dir / "qc"
    assert (qc / "rtm_image.png").exists()
    assert not (qc / "illumination.png").exists()
    assert not (qc / "rtm_image_per_shot_normalised.png").exists()


def test_rtm_synthetic_obs_is_chunked_by_shots_per_batch(tmp_path, monkeypatch):
    """RTMSpec has no ``batchsize``, so the shared obs generator used to fall
    back to one forward over EVERY shot (the 04 Marmousi example: a 6 GB record,
    out of memory on a laptop GPU). It now chunks by imaging.shots_per_batch."""
    import torch
    import yaml as _yaml
    from sweep.propagator.torch import PropTorch

    no_grad_batches = []
    forward = PropTorch.forward

    def spy(self, wavelet, sources, *a, **k):
        if not torch.is_grad_enabled():
            no_grad_batches.append(int(len(sources)))
        return forward(self, wavelet, sources, *a, **k)

    monkeypatch.setattr(PropTorch, "forward", spy)
    spec = _tiny_rtm_dict(tmp_path)
    spec["imaging"]["shots_per_batch"] = 1
    yaml_path = tmp_path / "rtm_chunk.yaml"
    yaml_path.write_text(_yaml.safe_dump(spec, sort_keys=False))
    result = TaskRunner().run(load_task(yaml_path))
    assert result.status.state == "success", result.status.error
    assert len(no_grad_batches) >= 3 and max(no_grad_batches) == 1, no_grad_batches
