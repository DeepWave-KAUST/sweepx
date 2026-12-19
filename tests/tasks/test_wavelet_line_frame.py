"""Geometry of ``estimate-wavelet`` on a 2-D line that does not run east-west.

* ``line_frame`` projects easting / northing onto the line, so model offsets are the
  true offsets (without it model x is the easting and every offset shrinks by cos(azimuth)).
* With a free surface the top grid row is the sea surface, so a source 12.5 m deep sits
  one 12.5 m cell below it whatever ``z_padding_m`` is.
"""

from __future__ import annotations

import json

import numpy as np
import pytest

from sweepx.io.geometry import RotatedFrame
from sweepx.io.segy import write_segy_shots
from sweepx.io.segy_index import build_segy_index
from sweepx.io.seismic_plan import build_seismic_plan

AZ = 30.0
ORIGIN = np.array([500000.0, 5000000.0])
NT, DT = 200, 0.002


def _plan(tmp_path):
    u = np.array([np.cos(np.deg2rad(AZ)), np.sin(np.deg2rad(AZ))])
    sx = np.array([200.0, 250.0])
    rx = sx[:, None] + 150.0 + 25.0 * np.arange(6)[None, :]
    rng = np.random.default_rng(0)
    path = tmp_path / "line.sgy"
    write_segy_shots(path, rng.standard_normal((2, 6, NT)).astype(np.float32), dt=DT,
                     sources_xy_m=ORIGIN + sx[:, None] * u, receivers_xy_m=ORIGIN + rx[..., None] * u,
                     source_depth_m=12.5, receiver_depth_m=12.5)
    idx = build_segy_index([path], num_workers=1)
    plan = build_seismic_plan(idx, grouping="csg", receiver_quantize_m=1.0)
    plan_path = tmp_path / "plan.npz"
    plan.save(plan_path)
    frame_path = tmp_path / "line_frame.json"
    frame_path.write_text(json.dumps(RotatedFrame.from_rotation_deg(origin_xy_utm=ORIGIN, rotation_deg=AZ).to_dict()))
    return plan_path, frame_path, rx - sx[:, None]


def _prepare(tmp_path, plan_path, **kw):
    from sweepx.tasks.wavelet.sweep_torch import WaveletInversionConfig, prepare_wavelet_inversion_data
    cfg = WaveletInversionConfig(plan_path=plan_path, output_dir=tmp_path / "out", shot_start=1, shot_stop=2,
                                 tmax_s=0.3, velocity_m_s=1500.0, dx_m=12.5, dz_m=12.5, x_padding_m=100.0,
                                 model_depth_m=200.0, nearest_receivers=6, backend="cuda", mode="discrete", **kw)
    return prepare_wavelet_inversion_data(cfg)


def test_line_frame_gives_true_offsets(tmp_path):
    plan_path, frame_path, offsets = _plan(tmp_path)
    d = _prepare(tmp_path, plan_path, line_frame=frame_path)
    model_off = (d.receivers[..., 0] - d.sources[:, None, 0]) * 12.5
    np.testing.assert_allclose(np.sort(model_off, axis=1), offsets, atol=12.5)
    d0 = _prepare(tmp_path, plan_path)                       # easting only: offsets shrink by cos(30)
    off0 = np.sort((d0.receivers[..., 0] - d0.sources[:, None, 0]) * 12.5, axis=1)
    assert np.abs(off0 - offsets * np.cos(np.deg2rad(AZ))).max() <= 12.5
    assert np.abs(off0 - offsets).max() > 30.0                # 275 m * (1 - cos 30) = 37 m


@pytest.mark.parametrize("pad", [0.0, 100.0])
def test_free_surface_top_row_is_sea_surface(tmp_path, pad):
    plan_path, frame_path, _ = _plan(tmp_path)
    d = _prepare(tmp_path, plan_path, line_frame=frame_path, free_surface=True, z_padding_m=pad)
    assert (d.sources[:, 1] == 1).all() and (d.receivers[..., 1] == 1).all()


def test_no_free_surface_keeps_top_padding(tmp_path):
    plan_path, frame_path, _ = _plan(tmp_path)
    d = _prepare(tmp_path, plan_path, line_frame=frame_path, free_surface=False, z_padding_m=100.0)
    assert (d.sources[:, 1] == 9).all()


def test_line_frame_rejected_in_3d(tmp_path):
    plan_path, frame_path, _ = _plan(tmp_path)
    with pytest.raises(ValueError, match="2-D line"):
        _prepare(tmp_path, plan_path, line_frame=frame_path, equation="Acoustic3D")


def test_trace_cosine_loss_zero_traces_have_finite_gradient():
    """Far traces with nothing inside the window must not turn the wavelet into NaN."""
    import torch
    from sweepx.tasks.wavelet.sweep_torch import trace_cosine_loss
    g = torch.Generator().manual_seed(0)
    syn = torch.randn(2, 5, 64, generator=g)
    syn[:, 3:] = 0.0                                    # dead in syn
    obs = torch.randn(2, 5, 64, generator=g)
    obs[:, 4] = 0.0                                     # dead in obs
    syn.requires_grad_(True)
    loss = trace_cosine_loss(syn, obs)
    loss.backward()
    assert torch.isfinite(loss) and torch.isfinite(syn.grad).all()
    assert (syn.grad[:, 3:] == 0).all()
    live = trace_cosine_loss(syn.detach()[:, :3], obs[:, :3])        # live traces unchanged
    s, o = syn.detach()[:, :3], obs[:, :3]
    s, o = s - s.mean(-1, keepdim=True), o - o.mean(-1, keepdim=True)
    ref = 1 - ((s * o).sum(-1) / (s.norm(dim=-1) * o.norm(dim=-1))).mean()
    torch.testing.assert_close(live, ref)


def test_trace_cosine_loss_ignores_traces_dead_in_obs():
    """A perfect fit scores 0 however many traces have no observed signal in the window."""
    import torch
    from sweepx.tasks.wavelet.sweep_torch import trace_cosine_loss
    g = torch.Generator().manual_seed(1)
    obs = torch.randn(3, 8, 64, generator=g)
    obs[:, 5:] = 0.0
    syn = 2.5 * obs.clone()
    syn[:, 5:] = torch.randn(3, 3, 64, generator=g)     # what the model puts on dead traces does not count
    torch.testing.assert_close(trace_cosine_loss(syn, obs), torch.tensor(0.0), atol=1e-6, rtol=0)
    assert trace_cosine_loss(syn, torch.zeros_like(obs)) == 1.0
