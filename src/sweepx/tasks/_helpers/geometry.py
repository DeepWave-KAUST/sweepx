"""Acquisition-geometry construction (line/explicit/from-file/plan). Verbatim from runner.py."""
import numpy as np

from sweepx.tasks.schemas import LineSet
from sweepx.tasks._helpers.data_loading import (
    _load_segy_index_payload,
    _load_segy_single_file_payload,
    _load_seismic_plan_payload,
)

def _surface_rows(topography) -> "np.ndarray | None":
    """Surface row of each column of ``physics.topography`` (a path to a 1-D
    .npy, or None), rounded up into the medium; None without a topography."""
    if topography is None:
        return None
    topo = np.asarray(np.load(topography), dtype=np.float64)
    if topo.ndim != 1:
        raise ValueError(
            f"physics.topography must be a 1-D array (one surface row per "
            f"column); got shape {topo.shape}."
        )
    return np.ceil(topo - 1e-9).astype(np.int64)


def _line_array(line: LineSet, fallback_stop: int,
                surface: "np.ndarray | None" = None) -> "np.ndarray":
    stop = line.stop if line.stop is not None else fallback_stop
    if stop <= line.start:
        raise ValueError(
            f"LineSet stop ({stop}) must be greater than start ({line.start})."
        )
    xs = np.arange(line.start, stop, line.step, dtype=np.int64).reshape(-1, 1)
    zs = np.full_like(xs, line.depth)
    if surface is not None:
        # Under topography a line follows the surface: sweep takes physical
        # rows, so ``depth`` rows below the surface is row surface[x] + depth.
        if int(xs.max()) >= surface.size:
            raise ValueError(
                f"LineSet reaches column {int(xs.max())}, but physics.topography "
                f"has {surface.size} columns."
            )
        zs = zs + surface[xs]
    return np.concatenate([xs, zs], axis=1)


def _grid_array(gset, fallback_nx: int, fallback_ny: int) -> "np.ndarray":
    """(npts, 3) int64 (x, y, z) for the x-by-y patch at ``gset.depth``."""
    out = []
    for axis, fallback, tag in ((gset.x, fallback_nx, "x"),
                                (gset.y, fallback_ny, "y")):
        stop = axis.stop if axis.stop is not None else fallback
        if stop <= axis.start:
            raise ValueError(
                f"GridSet.{tag} stop ({stop}) must be greater than start "
                f"({axis.start})."
            )
        out.append(np.arange(axis.start, stop, axis.step, dtype=np.int64))
    xs, ys = out
    gx, gy = np.meshgrid(xs, ys, indexing="ij")     # x-major, y fastest-varying
    return np.stack([gx.ravel(), gy.ravel(),
                     np.full(gx.size, gset.depth, dtype=np.int64)], axis=1)


def _build_geometry(
    geometry,
    shape: tuple[int, ...],
    *,
    dh: float | None = None,
    segy_cache: dict | None = None,
    topography=None,
) -> tuple["np.ndarray", "np.ndarray"]:
    """Dispatch on geometry.kind and return (sources, receivers) numpy arrays.

    Output shapes are always sources=(nshots, ndim) and receivers=(nshots, nrec, ndim).
    ``ndim`` is 2 when ``shape`` is ``(nz, nx)`` and 3 when ``shape`` is
    ``(nz, ny, nx)``. ``explicit`` / ``from_file`` accept either; ``line``
    is 2-D-only and ``grid`` is its 3-D-only counterpart; the SEG-Y kinds
    are 2-D-only because their header-derived geometry is built around
    ``(x, z)`` only.

    ``topography`` is ``physics.topography``. With one, a ``line``'s depth
    counts down from the surface of each column; every other kind gives
    physical rows, as sweep takes them.

    ``dh`` and ``segy_cache`` are only used by the SEG-Y-backed kinds
    (``from_segy_headers`` / ``from_segy_index``). The cache lets the runner
    share a single SEG-Y scan between the geometry resolver and the obs
    loader when both point at the same file / same index.
    """

    kind = getattr(geometry, "kind", None)
    grid_ndim = len(shape)
    if kind == "line":
        if grid_ndim != 2:
            raise ValueError(
                f"LineGeometry only supports 2-D grids (shape ndim=2); "
                f"got shape={shape}. Use ExplicitGeometry / FromFileGeometry "
                f"for 3-D."
            )
        nx = int(shape[-1])
        surface = _surface_rows(topography)
        sources = _line_array(geometry.sources, nx, surface)
        rec = _line_array(geometry.receivers, nx, surface)
        receivers = rec[None, ...].repeat(sources.shape[0], axis=0)
        return sources, receivers
    if kind == "grid":
        if grid_ndim != 3:
            raise ValueError(
                f"GridGeometry only supports 3-D grids (shape ndim=3); "
                f"got shape={shape}. Use `kind: line` for 2-D."
            )
        nx, ny = int(shape[-1]), int(shape[-2])
        sources = _grid_array(geometry.sources, nx, ny)
        rec = _grid_array(geometry.receivers, nx, ny)
        receivers = rec[None, ...].repeat(sources.shape[0], axis=0)
        return sources, receivers
    if kind == "explicit":
        sources, receivers = _explicit_geometry_arrays(geometry)
        if sources.shape[1] != grid_ndim:
            raise ValueError(
                f"ExplicitGeometry ndim={sources.shape[1]} does not match grid "
                f"ndim={grid_ndim} (shape={shape})."
            )
        return sources, receivers
    if kind == "from_file":
        sources, receivers = _from_file_geometry_arrays(geometry)
        if sources.shape[1] != grid_ndim:
            raise ValueError(
                f"FromFileGeometry ndim={sources.shape[1]} does not match grid "
                f"ndim={grid_ndim} (shape={shape})."
            )
        return sources, receivers
    if kind == "from_segy_headers":
        if grid_ndim != 2:
            raise ValueError(
                f"from_segy_headers geometry is 2-D-only; got grid shape={shape}. "
                f"For 3-D OBN data use the CRG-plan geometry adapter instead."
            )
        if dh is None:
            raise ValueError("from_segy_headers requires `dh` (spec.grid.dh).")
        payload = _load_segy_single_file_payload(
            geometry.path,
            byte_map=geometry.byte_map,
            source_depth_m_override=geometry.source_depth_m_override,
            receiver_depth_m_override=geometry.receiver_depth_m_override,
            coord_scalar_override=geometry.coord_scalar_override,
            line_frame=geometry.line_frame,
            cache=segy_cache,
        )
        # Initial parse always keeps ALL receivers (dedupe=False internally).
        # Per-stage dedupe (when ``geometry.dedupe=True``) happens inside
        # ``_prepare_stage`` against the pristine 120-receiver geometry, so
        # finer stages can recover the full receiver count even if a coarser
        # stage drops some.
        sources_idx, receivers_idx, _obs_aligned = _segy_geometry_to_grid_indices(
            payload, float(dh),
            dedupe=False, dedup_method=geometry.dedup_method,
        )
        _check_inside_grid(sources_idx, receivers_idx, shape, float(dh), kind,
                           line_frame=geometry.line_frame)
        return sources_idx, receivers_idx
    if kind == "from_segy_index":
        if grid_ndim != 2:
            raise ValueError(
                f"from_segy_index geometry is 2-D-only; got grid shape={shape}."
            )
        if dh is None:
            raise ValueError("from_segy_index requires `dh` (spec.grid.dh).")
        payload = _load_segy_index_payload(
            geometry.index_path, shot_ids=geometry.shot_ids,
            cache=segy_cache,
        )
        # Initial parse always keeps ALL receivers (dedupe=False internally).
        # Per-stage dedupe (when ``geometry.dedupe=True``) happens inside
        # ``_prepare_stage`` against the pristine 120-receiver geometry, so
        # finer stages can recover the full receiver count even if a coarser
        # stage drops some.
        sources_idx, receivers_idx, _obs_aligned = _segy_geometry_to_grid_indices(
            payload, float(dh),
            dedupe=False, dedup_method=geometry.dedup_method,
        )
        _check_inside_grid(sources_idx, receivers_idx, shape, float(dh), kind)
        return sources_idx, receivers_idx
    if kind == "from_plan":
        if dh is None:
            raise ValueError("from_plan requires `dh` (spec.grid.dh).")
        if grid_ndim not in (2, 3):
            raise ValueError(
                f"from_plan: grid ndim must be 2 or 3 (shape={shape})."
            )
        payload = _load_seismic_plan_payload(
            geometry.plan_path,
            cache_all=False,
            grid_ndim=grid_ndim,
            cache=segy_cache,
            geometry_only=True,        # don't read traces just to compute geometry
        )
        sources_idx, receivers_idx, _obs_aligned = _segy_geometry_to_grid_indices(
            payload, float(dh),
            dedupe=False, dedup_method=geometry.dedup_method,
        )
        return sources_idx, receivers_idx
    raise ValueError(f"Unknown geometry.kind '{kind}'.")


# Back-compat alias: callers that imported the old 2-D-only name keep working.
# The new dispatcher handles both 2-D and 3-D based on the ``shape`` arg.
_build_geometry_2d = _build_geometry


def _explicit_geometry_arrays(geometry) -> tuple["np.ndarray", "np.ndarray"]:
    sources = np.asarray(geometry.sources, dtype=np.int64)
    rec_raw = geometry.receivers
    first = rec_raw[0]
    is_per_shot = bool(first) and isinstance(first[0], list)
    if is_per_shot:
        receivers = np.asarray(rec_raw, dtype=np.int64)
        if receivers.shape[0] != sources.shape[0]:
            raise ValueError(
                f"Explicit per-shot receivers shape {receivers.shape} first axis must equal "
                f"nshots {sources.shape[0]}."
            )
    else:
        receivers_2d = np.asarray(rec_raw, dtype=np.int64)
        receivers = receivers_2d[None, ...].repeat(sources.shape[0], axis=0)
    return sources, receivers


def _check_inside_grid(sources_idx, receivers_idx, shape, dh: float, kind: str,
                       line_frame=None) -> None:
    """Raise if any shot or receiver from SEG-Y headers lands outside the model grid.

    The propagator injects nothing at a source outside the grid and records
    nothing at a receiver outside it, so such a geometry runs without error and
    gives all-zero synthetics for those traces. Indices are in sweep order
    ``(x, z)`` / ``(x, y, z)``, the reverse of the model axes ``shape``.
    """
    bounds = np.asarray(tuple(shape)[::-1], dtype=np.int64)
    axes = ("x", "z") if len(bounds) == 2 else ("x", "y", "z")
    problems = []
    for what, idx in (("shot", sources_idx), ("receiver", receivers_idx)):
        a = np.asarray(idx, dtype=np.int64).reshape(-1, len(bounds))
        out = ~np.all((a >= 0) & (a < bounds), axis=-1)
        if out.any():
            rng = ", ".join(
                f"{ax} {a[:, k].min() * dh:.6g}..{a[:, k].max() * dh:.6g} m"
                for k, ax in enumerate(axes))
            problems.append(f"{int(out.sum())} of {len(a)} {what} positions ({rng})")
    if problems:
        extent = ", ".join(f"{ax} 0..{(n - 1) * dh:.6g} m" for ax, n in zip(axes, bounds))
        frame = ("" if line_frame is not None or kind != "from_segy_headers" else
                 " Without geometry.line_frame the header x is model x as it is"
                 " (a UTM easting is far outside the model).")
        raise ValueError(
            f"geometry {kind}: " + "; ".join(problems) + f" fall outside the model grid "
            f"({extent}, dh={dh:g} m). Such shots inject nothing and such receivers "
            f"record nothing. Check byte_map (0-based offsets: sx 72, sy 76, rx 80, "
            f"ry 84), coord_scalar_override and the line_frame.{frame}")


def _segy_geometry_to_grid_indices(payload, dh: float, *, dedupe: bool, dedup_method: str):
    """Snap a SEG-Y-derived PhysicalGeometry to integer grid indices.

    Returns ``(sources_idx, receivers_idx, obs_aligned)`` — all rectangular
    ``(nshots, ...)`` tensors. Two modes:

    * **Uniform-mask path** (``dedupe=False`` or the dedup mask is identical
      across all shots): obs is sliced once with the shared keep_idx and the
      receivers_idx is returned post-slice. This is the fast path used by
      symmetric layouts (a stationary land array, streamer where source
      offsets are integer multiples of dh, etc.).

    * **Non-uniform-mask path** (``dedupe=True`` and shots disagree on which
      receivers survive — typical for streamer acquisition where the source
      shift per shot is not a multiple of dh): build per-shot keep_idx
      arrays, truncate to the minimum keep-count, and fancy-index obs
      per shot to a rectangular ``(nshots, n_common, nt)`` tensor.
    """
    pg = payload["physical_geometry"]
    obs = payload["obs"]
    gg, mask = pg.to_grid(dh=dh, dedupe=dedupe, dedup_method=dedup_method)
    uniform = bool(np.all(mask == mask[0:1]))
    if not dedupe or uniform:
        keep = np.flatnonzero(mask[0])
        if keep.size != obs.shape[1]:
            obs = np.ascontiguousarray(obs[:, keep, :])
            receivers_idx = gg.receivers[:, keep, :]
        else:
            receivers_idx = gg.receivers
        return gg.sources.astype(np.int64), receivers_idx.astype(np.int64), obs

    # Non-uniform path: per-shot keep_idx, truncate to common min.
    per_shot_keep = [np.flatnonzero(mask[s]) for s in range(mask.shape[0])]
    counts = np.asarray([k.size for k in per_shot_keep])
    n_common = int(counts.min())
    if n_common <= 0:
        raise ValueError("dedupe removed all receivers in at least one shot")
    truncated = np.stack(
        [k[:n_common].astype(np.int64) for k in per_shot_keep], axis=0
    )
    nshots = mask.shape[0]
    rec_out = np.empty((nshots, n_common, gg.receivers.shape[-1]), dtype=np.int64)
    obs_out = np.empty((nshots, n_common, obs.shape[-1]), dtype=obs.dtype)
    for s in range(nshots):
        rec_out[s] = gg.receivers[s, truncated[s], :].astype(np.int64)
        obs_out[s] = obs[s, truncated[s], :]
    return gg.sources.astype(np.int64), rec_out, np.ascontiguousarray(obs_out)


def _from_file_geometry_arrays(geometry) -> tuple["np.ndarray", "np.ndarray"]:
    sources = np.load(geometry.sources_file).astype(np.int64)
    receivers = np.load(geometry.receivers_file).astype(np.int64)
    if sources.ndim != 2:
        raise ValueError(
            f"sources_file array must be 2D (nshots, ndim), got shape {sources.shape}."
        )
    if receivers.ndim == 2:
        receivers = receivers[None, ...].repeat(sources.shape[0], axis=0)
    elif receivers.ndim == 3:
        if receivers.shape[0] != sources.shape[0]:
            raise ValueError(
                f"receivers_file first axis {receivers.shape[0]} must equal nshots "
                f"{sources.shape[0]}."
            )
    else:
        raise ValueError(
            f"receivers_file array must be 2D or 3D, got shape {receivers.shape}."
        )
    return sources, receivers
