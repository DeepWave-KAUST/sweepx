"""Single-file SEG-Y reading: line_frame projects a UTM line onto model x."""
import json

import numpy as np
import pytest

from sweepx.io.geometry import RotatedFrame
from sweepx.io.segy import write_segy_shots
from sweepx.tasks._helpers.data_loading import _load_segy_single_file_payload
from sweepx.tasks.schemas import FromSegyGeometry, ObsSegyConfig


def _write(tmp_path, az_deg=30.0, nshots=3, nrec=5, nt=40):
    u = np.array([np.cos(np.deg2rad(az_deg)), np.sin(np.deg2rad(az_deg))])
    o = np.array([500000.0, 5000000.0])
    s_in = 500.0 + 50.0 * np.arange(nshots)
    r_in = s_in[:, None] + 100.0 + 25.0 * np.arange(nrec)[None, :]
    data = np.arange(nshots * nrec * nt, dtype=np.float32).reshape(nshots, nrec, nt) + 1.0
    p = tmp_path / "line.sgy"
    write_segy_shots(p, data, dt=0.004, sources_xy_m=o + s_in[:, None] * u,
                     receivers_xy_m=o + r_in[..., None] * u, source_depth_m=6.0, receiver_depth_m=8.0,
                     ffid=[11, 12, 13][:nshots])
    return p, data, s_in, r_in, o + s_in[:, None] * u


def _load(p, **kw):
    base = dict(byte_map=None, source_depth_m_override=None, receiver_depth_m_override=None,
                coord_scalar_override=None)
    base.update(kw)
    return _load_segy_single_file_payload(p, **base)


def test_defaults_unchanged(tmp_path):
    p, data, *_ = _write(tmp_path)
    pay = _load(p)
    np.testing.assert_array_equal(pay["obs"], data)
    assert pay["dt_s"] == pytest.approx(0.004)
    np.testing.assert_array_equal(pay["channels"], np.tile(np.arange(1, 6), (3, 1)))


def test_line_frame_projects_onto_inline(tmp_path):
    p, _, s_in, r_in, src_utm = _write(tmp_path)
    fr = RotatedFrame.fit(src_utm, shift_inline_to_zero=True)
    fp = tmp_path / "frame.json"
    fp.write_text(json.dumps(fr.to_dict()))
    pg = _load(p, line_frame=fp)["physical_geometry"]
    np.testing.assert_allclose(pg.sources_xyz_m[:, 0], s_in - s_in[0], atol=0.02)
    np.testing.assert_allclose(pg.receivers_xyz_m[..., 0], r_in - s_in[0], atol=0.02)
    np.testing.assert_allclose(pg.sources_xyz_m[:, 1], 6.0)
    np.testing.assert_allclose(pg.receivers_xyz_m[..., 1], 8.0)
    assert pg.meta["max_abs_crossline_m"] < 0.05


def test_cache_key_includes_line_frame(tmp_path):
    p, _, _, _, src_utm = _write(tmp_path)
    fp = tmp_path / "frame.json"
    fp.write_text(json.dumps(RotatedFrame.fit(src_utm, shift_inline_to_zero=True).to_dict()))
    cache = {}
    a = _load(p, cache=cache)
    b = _load(p, line_frame=fp, cache=cache)
    assert a is not b and len(cache) == 2
    assert _load(p, line_frame=fp, cache=cache) is b


def test_schema_fields():
    g = FromSegyGeometry(path="x.sgy", line_frame="f.json")
    o = ObsSegyConfig(path="x.sgy", line_frame="f.json")
    assert str(g.line_frame) == str(o.line_frame) == "f.json"


# byte_map is 0-based with the SEGY_REV1_BYTES keys. The sweep-tasks templates
# used to show {sx: 73, sy: 77, gx: 81, gy: 85}: sx/sy read misaligned bytes
# (shots ~1e7 m away, all-zero synthetics) and gx/gy were dropped silently.


@pytest.mark.parametrize("bm, match", [
    ({"gx": 80}, "did you mean 'rx'"),
    ({"sx": 73}, "1-based SEG-Y byte number"),
    ({"coord_scalar": 71}, "1-based SEG-Y byte number"),
    ({"ry": 237}, "does not fit"),
    ({"sx": 72.5}, "integer"),
])
def test_bad_byte_map_rejected_by_schema(bm, match):
    for cls in (FromSegyGeometry, ObsSegyConfig):
        with pytest.raises(ValueError, match=match):
            cls(path="x.sgy", byte_map=bm)


def test_good_byte_map_accepted():
    g = FromSegyGeometry(path="x.sgy", byte_map={"sx": 72, "rx": 80, "source_depth": 44})
    assert g.byte_map == {"sx": 72, "rx": 80, "source_depth": 44}


def test_bad_byte_map_rejected_by_reader(tmp_path):
    p, *_ = _write(tmp_path)
    with pytest.raises(ValueError, match="1-based"):
        _load(p, byte_map={"sx": 73, "sy": 77})


def test_shots_outside_grid_raise(tmp_path):
    from sweepx.tasks._helpers.geometry import _build_geometry
    p, _, _, _, src_utm = _write(tmp_path)
    fp = tmp_path / "frame.json"
    fp.write_text(json.dumps(RotatedFrame.fit(src_utm, shift_inline_to_zero=True).to_dict()))
    inside = FromSegyGeometry(path=p, line_frame=fp)
    s, r = _build_geometry(inside, (20, 40), dh=10.0, segy_cache={})
    assert s.shape == (3, 2) and r.shape == (3, 5, 2)
    with pytest.raises(ValueError, match="receiver positions .* fall outside the model grid"):
        _build_geometry(inside, (20, 20), dh=10.0, segy_cache={})      # 190 m wide: receivers out
    no_frame = FromSegyGeometry(path=p)                                  # UTM easting as model x
    with pytest.raises(ValueError, match="Without geometry.line_frame"):
        _build_geometry(no_frame, (20, 40), dh=10.0, segy_cache={})
