"""write_segy_shots: headers round-trip through build_segy_index and SEGYReader."""
import struct

import numpy as np
import pytest

from sweepx.io.segy import SEGYReader, SEGY_TEXT_HEADER_SIZE, write_segy_shots
from sweepx.io.segy_index import build_segy_index


def _line(nshots=4, nrec=6, nt=50, az_deg=30.0, e0=500000.0, n0=5000000.0):
    """A straight 2-D line at azimuth az_deg: source every 50 m, receivers 100 m + 25 m behind."""
    u = np.array([np.cos(np.deg2rad(az_deg)), np.sin(np.deg2rad(az_deg))])
    s_in = 1000.0 + 50.0 * np.arange(nshots)
    r_in = s_in[:, None] + 100.0 + 25.0 * np.arange(nrec)[None, :]
    src = np.array([e0, n0]) + s_in[:, None] * u
    rec = np.array([e0, n0]) + r_in[..., None] * u
    data = np.random.default_rng(0).standard_normal((nshots, nrec, nt)).astype(np.float32)
    return data, src, rec, s_in, r_in


@pytest.mark.parametrize("fmt", [1, 5])
def test_roundtrip_geometry_and_samples(tmp_path, fmt):
    data, src, rec, _, _ = _line()
    p = tmp_path / "line.sgy"
    write_segy_shots(p, data, dt=0.004, sources_xy_m=src, receivers_xy_m=rec, source_depth_m=6.0,
                     receiver_depth_m=8.0, ffid=[101, 102, 103, 104], sample_format=fmt,
                     text_header="SYNTHETIC LINE\nCOORDINATES IN METRES")
    idx = build_segy_index([p], num_workers=1)
    assert idx.dt_s == pytest.approx(0.004) and idx.n_samples == 50
    assert sorted(set(idx.shot_ids.tolist())) == [101, 102, 103, 104]
    sl = idx.lookup_shot(102)
    np.testing.assert_allclose(sl["sx_m"], src[1, 0], atol=0.006)
    np.testing.assert_allclose(sl["ry_m"], rec[1, :, 1], atol=0.006)
    np.testing.assert_allclose(sl["sz_m"], 6.0, atol=1e-9)
    np.testing.assert_allclose(sl["rz_m"], 8.0, atol=1e-9)
    np.testing.assert_array_equal(sl["receiver_id"], np.arange(1, 7))
    r = SEGYReader(p)
    got = r.read_trace_data(sl["byte_offset"])
    r.close()
    tol = 0 if fmt == 5 else 1e-6
    np.testing.assert_allclose(got, data[1], rtol=tol, atol=tol)
    with open(p, "rb") as f:
        txt = f.read(SEGY_TEXT_HEADER_SIZE).decode("cp037")
    assert txt.startswith("C 1 SYNTHETIC LINE")


def test_byte_map_relocates_and_overrides(tmp_path):
    data, src, rec, _, _ = _line(nshots=2, nrec=3, nt=10)
    p = tmp_path / "moved.sgy"
    write_segy_shots(p, data, dt=0.002, sources_xy_m=src, receivers_xy_m=rec,
                     byte_map={"sx": 188, "sy": 192}, binary_dt_us=4000,
                     header_overrides={200: (">i", 7)})
    with open(p, "rb") as f:
        raw = f.read()
    bh = raw[SEGY_TEXT_HEADER_SIZE:SEGY_TEXT_HEADER_SIZE + 400]
    assert struct.unpack(">H", bh[16:18])[0] == 4000
    th = raw[3600:3840]
    assert struct.unpack(">i", th[72:76])[0] == 0                     # standard slot left empty
    assert struct.unpack(">i", th[188:192])[0] == round(src[0, 0] * 100)
    assert struct.unpack(">H", th[116:118])[0] == 2000                 # trace header keeps dt
    assert struct.unpack(">i", th[200:204])[0] == 7


def test_rejects_bad_shapes(tmp_path):
    data, src, rec, _, _ = _line(nshots=2, nrec=3, nt=10)
    with pytest.raises(ValueError):
        write_segy_shots(tmp_path / "x.sgy", data[0], dt=0.002, sources_xy_m=src, receivers_xy_m=rec)
    with pytest.raises(ValueError):
        write_segy_shots(tmp_path / "x.sgy", data, dt=0.002, sources_xy_m=src[:1], receivers_xy_m=rec)
    with pytest.raises(ValueError):
        write_segy_shots(tmp_path / "x.sgy", data, dt=0.002, sources_xy_m=src, receivers_xy_m=rec,
                         byte_map={"nonsense": 4})


@pytest.mark.parametrize("enc,codec", [("ebcdic", "cp037"), ("ascii", "ascii")])
def test_text_header_cards(tmp_path, enc, codec):
    data, src, rec, _, _ = _line()
    p = tmp_path / "t.sgy"
    write_segy_shots(p, data, dt=0.002, sources_xy_m=src, receivers_xy_m=rec, text_encoding=enc,
                     text_header="LINE ONE\nCOORDINATES: UTM\nC 3 ALREADY A CARD")
    cards = p.read_bytes()[:SEGY_TEXT_HEADER_SIZE].decode(codec)
    cards = [cards[i:i + 80] for i in range(0, 3200, 80)]
    assert cards[0].startswith("C 1 LINE ONE")
    assert cards[1].startswith("C 2 COORDINATES: UTM")
    assert cards[2].startswith("C 3 ALREADY A CARD") and not cards[2].startswith("C 3 C 3")
    assert cards[39].rstrip() == "C40"
