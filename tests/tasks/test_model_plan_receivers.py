"""model_plan with receivers outside the crop window (conventional FWI path).

sweep refuses a source or receiver outside the model, its absorbing pad
included. So a receiver outside the window raises by default, and with
``drop_outside_receivers: true`` it is dropped and the observed data lose the
same receivers. The line below has 6 shots at x = 60..360 m and 20 receivers
at x = 40..420 m on a 48 x 48 model (dh 10 m); the window x = 100..300 m keeps
the shots at 120..300 m (4) and the receivers at 100..300 m (11).
"""

from pathlib import Path

import numpy as np
import yaml

from sweepx.tasks import TaskRunner, load_task

NT = 120
KEPT_SHOTS = [1, 2, 3, 4]
KEPT_RECEIVERS = list(range(3, 14))


def _write(spec_dict, path: Path) -> Path:
    path.write_text(yaml.safe_dump(spec_dict, sort_keys=False))
    return path


def _spec(tmp_path, **overrides):
    true_vp = (2200 + 600 * np.linspace(0, 1, 48)[:, None] * np.ones((48, 48))).astype(np.float32)
    np.save(tmp_path / "true.npy", true_vp)
    np.save(tmp_path / "init.npy", np.full((48, 48), 2500.0, np.float32))
    spec = {
        "task_type": "fwi", "output_dir": str(tmp_path / "tasks"), "device": "cpu",
        "grid": {"dh": 10.0}, "time": {"dt": 0.001, "nt": NT},
        "wavelet": {"kind": "ricker", "fm": 15.0, "delay": 0.05, "scale": 1.0},
        "geometry": {"kind": "line",
                     "sources": {"step": 6, "depth": 2, "start": 6, "stop": 42},
                     "receivers": {"step": 2, "depth": 4, "start": 4, "stop": 44}},
        "physics": {"equation": "Acoustic", "spatial_order": 4, "abcn": 10,
                    "free_surface": False, "pml_type": "cpmlr",
                    "source_type": ["h1"], "receiver_type": ["h1"]},
        # uncompiled: the crop is a grid of its own, and the step is not checked
        "backend": {"impl": "eager", "use_ckpt": False,
                    "eager_options": {"use_compile": False}},
        "init_model": {"name": "vp", "path": str(tmp_path / "init.npy")},
        "obs": {"synthetic_from": {"name": "vp", "path": str(tmp_path / "true.npy")}},
        "optimizer": {"kind": "adam", "lr": 5.0, "eps": 1.0e-22},
        "epochs": 1, "batchsize": 4, "show_every": 1,
        "model_plan": {"x_window_m": [100.0, 300.0], "drop_outside_receivers": True},
    }
    spec.update(overrides)
    return spec


def _spy_train_steps(monkeypatch):
    """Record the geometry and obs each training step is handed."""
    from sweepx.tasks.tasks.fwi import FWIRunnerMixin

    seen = []
    original = FWIRunnerMixin._fwi_train_step

    def _spy(self, spec_, solver, wavelet, sources, receivers, inv_in_order,
             inv_by_name, obs, *args, **kwargs):
        seen.append({"sources": np.asarray(sources).copy(),
                     "receivers": np.asarray(receivers).copy(),
                     "obs": obs.detach().cpu().numpy().copy(),
                     "vp_shape": tuple(inv_by_name["vp"].shape)})
        return original(self, spec_, solver, wavelet, sources, receivers,
                        inv_in_order, inv_by_name, obs, *args, **kwargs)

    monkeypatch.setattr(FWIRunnerMixin, "_fwi_train_step", _spy)
    return seen


def _labelled_obs(nshots, nrec):
    """(nshots, NT, nrec, 1) obs whose every sample says its trace: 100 * shot + receiver."""
    lab = 100.0 * np.arange(nshots)[:, None] + np.arange(nrec)[None, :]
    return np.broadcast_to(lab[:, None, :, None], (nshots, NT, nrec, 1)).astype(np.float32)


def test_receivers_outside_the_window_are_refused_by_default(tmp_path):
    spec = _spec(tmp_path, model_plan={"x_window_m": [100.0, 300.0]})
    res = TaskRunner().run(load_task(_write(spec, tmp_path / "refuse.yaml")))
    assert res.status.state == "failed"
    assert "36 receiver(s) in 4 of 4 kept shot(s) lie outside the kept model" in res.status.error
    assert "drop_outside_receivers=True" in res.status.error


def test_dropped_receivers_leave_synthetic_obs_on_the_kept_geometry(tmp_path, monkeypatch):
    seen = _spy_train_steps(monkeypatch)
    res = TaskRunner().run(load_task(_write(_spec(tmp_path), tmp_path / "drop.yaml")))
    assert res.status.state == "success", res.status.error
    step = seen[0]
    assert step["vp_shape"] == (48, 21)
    np.testing.assert_array_equal(step["sources"][:, 0], [2, 8, 14, 20])
    assert step["receivers"].shape == (4, 11, 2)
    np.testing.assert_array_equal(step["receivers"][0, :, 0], np.arange(0, 21, 2))
    assert step["obs"].shape[2] == 11


def test_dropped_receivers_are_cut_out_of_npy_obs(tmp_path, monkeypatch):
    np.save(tmp_path / "obs.npy", _labelled_obs(6, 20))
    seen = _spy_train_steps(monkeypatch)
    spec = _spec(tmp_path, obs={"npy_path": str(tmp_path / "obs.npy")})
    res = TaskRunner().run(load_task(_write(spec, tmp_path / "npy.yaml")))
    assert res.status.state == "success", res.status.error
    np.testing.assert_array_equal(seen[0]["obs"][:, 0, :, 0],
                                  _labelled_obs(6, 20)[KEPT_SHOTS][:, 0][:, KEPT_RECEIVERS, 0])


def _write_labelled_segy(path, *, nshots, nrec, sx_m, rx_m):
    """A SEG-Y whose trace (shot s, receiver r) holds 100 * s + r everywhere."""
    import struct

    from sweepx.io.segy import (FORMAT_IEEE_FLOAT32, SEGY_BIN_HEADER_SIZE,
                                SEGY_TEXT_HEADER_SIZE, SEGY_TRACE_HEADER_SIZE,
                                write_segy_minimal)
    from sweepx.io.segy_index import SEGY_REV1_BYTES as BM

    lab = (100.0 * np.arange(nshots)[:, None] + np.arange(nrec)[None, :]).reshape(-1)
    data = np.repeat(lab[:, None], NT, axis=1).astype("float32")
    write_segy_minimal(path, data, dt=0.001, sample_format=FORMAT_IEEE_FLOAT32)
    trace_total = SEGY_TRACE_HEADER_SIZE + NT * 4
    base = SEGY_TEXT_HEADER_SIZE + SEGY_BIN_HEADER_SIZE
    with open(path, "r+b") as f:
        for s in range(nshots):
            for r in range(nrec):
                i = s * nrec + r
                f.seek(base + i * trace_total)
                hdr = bytearray(f.read(SEGY_TRACE_HEADER_SIZE))
                for key, val in (("shot", s + 1), ("trace_in_shot", r), ("sx", int(sx_m[s])),
                                 ("sy", 0), ("rx", int(rx_m[r])), ("ry", 0)):
                    struct.pack_into(">i", hdr, BM[key], val)
                struct.pack_into(">h", hdr, BM["coord_scalar"], 1)
                f.seek(base + i * trace_total)
                f.write(bytes(hdr))


def test_dropped_receivers_are_cut_out_of_segy_obs(tmp_path, monkeypatch):
    """SEG-Y geometry and obs: the kept traces reach the step, on the cropped
    grid -- also through the stage re-snap from the SEG-Y positions."""
    segy = tmp_path / "line.segy"
    _write_labelled_segy(segy, nshots=6, nrec=20, sx_m=60.0 + 60.0 * np.arange(6),
                         rx_m=40.0 + 20.0 * np.arange(20))
    depths = {"source_depth_m_override": 20.0, "receiver_depth_m_override": 40.0}
    spec = _spec(tmp_path,
                 geometry={"kind": "from_segy_headers", "path": str(segy), **depths},
                 obs={"segy": {"path": str(segy), **depths}})
    seen = _spy_train_steps(monkeypatch)
    res = TaskRunner().run(load_task(_write(spec, tmp_path / "segy.yaml")))
    assert res.status.state == "success", res.status.error
    step = seen[0]
    np.testing.assert_array_equal(step["sources"][:, 0], [2, 8, 14, 20])
    np.testing.assert_array_equal(step["receivers"][0, :, 0], np.arange(0, 21, 2))
    np.testing.assert_array_equal(step["obs"][:, 0, :, 0],
                                  _labelled_obs(6, 20)[KEPT_SHOTS][:, 0][:, KEPT_RECEIVERS, 0])
