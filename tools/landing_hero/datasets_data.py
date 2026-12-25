"""Load six of the solver's open data sets for the data-set spotlight image and
save the part that is drawn to datasets.npz (the first run downloads about
200 MB):

    python datasets_data.py
"""
import pathlib

import numpy as np

from sweep import datasets

HERE = pathlib.Path(__file__).parent
out = {}


def keep(name, image, extent):
    out[name] = np.asarray(image, np.float32)
    out[name + "_extent"] = np.asarray(extent, float)      # left, right, bottom, top


d = datasets.load("marmousi2")
keep("marmousi2", d["vp"][::8, ::8], (0, 17, 3.5, 0))
v = datasets.load("seg-eage-salt")["vp"]
keep("salt", v[:, v.shape[1] // 2], (0, 13.5, 4.2, 0))
v = datasets.load("overthrust", "3d-acoustic")["vp"]
keep("overthrust", v[:, v.shape[1] // 2], (0, 20, 4.65, 0))
m = datasets.load("subridge", resolution="low")
top = np.argsort(m["depth"])                            # shallow first
keep("subridge", m["c"][m["c_names"].index("C44")][top][:, len(m["lat"]) // 2],
     (m["lon"][0], m["lon"][-1], m["depth"].max(), m["depth"].min()))
for name, key, shot in (("romanche", "romanche", 1800), ("sudbury", "sudbury-ln182", 250)):
    d = datasets.load(key, shots=[shot])
    g = d["geometry"]
    along = g["receiver_y"][0] - g["source_y"][0] if name == "sudbury" else None
    off = np.hypot(g["receiver_x"][0] - g["source_x"][0], g["receiver_y"][0] - g["source_y"][0])
    if along is not None:
        off = off * np.sign(along)
    order = np.argsort(np.where(np.isnan(off), np.inf, off))
    order = order[: int(np.isfinite(off).sum())]
    out[name], out[name + "_offset"], out[name + "_dt"] = d["data"][0][:, order], off[order] / 1e3, d["dt"]
np.savez(HERE / "datasets.npz", **out)
