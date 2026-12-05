"""Solver construction + CFL check + modeling-input resolution. Verbatim from runner.py."""
from pathlib import Path
from typing import Any

import numpy as np
import torch

from sweepx.tasks.schemas import ModelRef, PhysicsSpec
from sweepx.tasks.introspect import CFL_RAISE, CFL_WARN, cfl_number
from sweepx.tasks._helpers.dd import (
    _compute_local_window,
    _rebase_geometry_to_window,
)
from sweepx.tasks._helpers.geometry import _build_geometry_2d
from sweepx.tasks._helpers.model import (
    _get_equation_class,
    _model_array,
    _load_model_tensor,
    _model_names_for_equation,
)
from sweepx.tasks._helpers.wavelet_build import _build_wavelet

def _resolve_modeling_inputs(spec, base_wavelet, base_sources, base_receivers, shape):
    """If spec.modeling_override is set, build wavelet/geometry overrides used only
    for the obs-synthesis forward pass. Validates shot/receiver count compatibility.
    """

    mod_override = getattr(spec, "modeling_override", None)
    if mod_override is None:
        return base_wavelet, base_sources, base_receivers, False

    wavelet = base_wavelet
    sources = base_sources
    receivers = base_receivers
    if mod_override.wavelet is not None:
        wavelet = _build_wavelet(mod_override.wavelet, spec.time)
    if mod_override.geometry is not None:
        sources, receivers = _build_geometry_2d(mod_override.geometry, shape)
        if sources.shape[0] != base_sources.shape[0]:
            raise ValueError(
                f"modeling_override.geometry produced {sources.shape[0]} shots but "
                f"inversion expects {base_sources.shape[0]}. Shot count must match "
                "so obs[shot_idx] aligns with the inversion shot indexing."
            )
        if receivers.shape[1] != base_receivers.shape[1]:
            raise ValueError(
                f"modeling_override.geometry produced {receivers.shape[1]} receivers per "
                f"shot but inversion expects {base_receivers.shape[1]}. Receiver count "
                "must match so the (syn - obs) residual is well-defined."
            )
    return wavelet, sources, receivers, True


def _cfl_check(vmax_m_s: float, dh_m: float, dt_s: float, *, threshold: float = CFL_WARN) -> None:
    """Warn / raise if the FD time step violates the Courant condition.

    For 8th-order acoustic FD in 2D the practical safe range is roughly
    ``vmax * dt / dh ≤ 0.5–0.6``. We warn at 0.85 and raise above 1.0
    because anything above 1.0 will produce NaNs on the first step. The
    number and both limits live in :mod:`sweepx.tasks.introspect`, so tools
    that pre-check a spec apply this same rule.
    """
    cfl = cfl_number(vmax_m_s, dh_m, dt_s)
    if cfl > CFL_RAISE:
        raise ValueError(
            f"CFL violation: vmax({vmax_m_s:.0f}) * dt({dt_s}) / dh({dh_m}) = "
            f"{cfl:.3f} > {CFL_RAISE} — the forward propagator will produce NaNs. "
            f"Lower `time.dt` (try {0.6 * dh_m / vmax_m_s:.4f}s) or coarsen "
            f"`grid.dh`."
        )
    if cfl > threshold:
        print(
            f"[cfl] WARNING: vmax * dt / dh = {cfl:.3f} > {threshold:.2f}. "
            f"Stable forward modeling is not guaranteed; consider dt <= "
            f"{0.6 * dh_m / vmax_m_s:.4f}s for vmax={vmax_m_s:.0f} m/s."
        )


def _memory_strategy(backend):
    """The gradient-memory mode of ``backend`` as sweep takes it.

    ``backend.cuda_options.memory`` (impl='c') names the mode and its options.
    The legacy ``backend.use_ckpt`` flag selects checkpointing in
    ``ckpt_chunks`` chunks; with a ``memory`` block that also says ``ckpt``,
    the block's options are the ones used. Everything else -- impl='eager'
    without ``use_ckpt``, ``strategy: full`` -- keeps the whole forward.
    """
    from sweep.propagator.options import Ckpt, Full

    mem = getattr(getattr(backend, "cuda_options", None), "memory", None)
    if backend.use_ckpt:
        if mem is not None and mem.strategy == "boundary":
            raise ValueError(
                "Conflicting gradient-memory mode requests: "
                "backend.cuda_options.memory.strategy='boundary' and "
                "backend.use_ckpt=true (checkpointing). The mode is a three-way "
                "choice (full/boundary/ckpt); set exactly one.")
        if mem is not None and mem.strategy == "ckpt":
            return mem.to_dataclass()
        return Ckpt(chunks=backend.ckpt_chunks)
    if mem is None:
        return Full()
    return mem.to_dataclass()


def _cfl_precheck(ref, dh: float, dt: float, dist_info) -> None:
    """CFL check on the vmax of the model ``ref`` (cheap mmap peek); skipped
    when the model file is not there yet."""
    try:
        if ref.constant is not None:
            vmax_estimate = float(ref.constant)
        else:
            vmax_estimate = float(_model_array(ref, mmap=True).max())
        if vmax_estimate > 0 and dist_info.is_root:
            _cfl_check(vmax_estimate, dh, dt)
    except FileNotFoundError:
        pass


def _solver_time_axis(spec, dist_info, *, tag: str = "fwi", arrow: str = "→"):
    """``(dt, nt)`` the solver runs at: ``time.dt`` / ``time.nt``, or
    ``data_plan.dt_target_s`` over the same total time when the obs is
    resampled to it. ``tag`` / ``arrow`` spell the task's log line."""
    effective_dt = float(spec.time.dt)
    effective_nt = int(spec.time.nt)
    if spec.data_plan is not None and spec.data_plan.dt_target_s is not None:
        target_dt = float(spec.data_plan.dt_target_s)
        if abs(target_dt - effective_dt) > 1e-12:
            new_nt = int(round(effective_dt * effective_nt / target_dt))
            if dist_info.is_root:
                print(f"[{tag}] data_plan.dt_target_s={target_dt}s {arrow} auto-sync "
                      f"solver: dt {effective_dt} -> {target_dt}, nt "
                      f"{effective_nt} -> {new_nt}")
            effective_dt = target_dt
            effective_nt = new_nt
    return effective_dt, effective_nt


def _build_solver(physics: PhysicsSpec, backend, shape: tuple[int, ...], dh: float, dt: float,
                  nt: int, dev: "torch.device") -> "Any":
    from sweep.propagator.torch import PropTorch

    equation_cls = _get_equation_class(physics.equation)
    equation = equation_cls(
        spatial_order=physics.spatial_order,
        device=dev,
        backend="torch",
    )

    prop_kwargs: dict[str, Any] = dict(
        shape=tuple(shape),
        dev=dev,
        dh=dh,
        dt=dt,
        nt=nt,
        abcn=physics.abcn,
        free_surface=physics.free_surface,
        pml_type=physics.pml_type,
        source_type=list(physics.source_type),
        receiver_type=list(physics.receiver_type),
    )
    # Gradient-memory mode: one of sweep's Full() / BoundarySaving(...) /
    # Ckpt(...), for either impl.
    prop_kwargs["memory"] = _memory_strategy(backend)

    # Irregular free-surface topography → boundary-fitted curvilinear grid.
    # PropTorch builds the metric tensors from the 1-D surface-row array.
    if getattr(physics, "topography", None) is not None:
        prop_kwargs["topography"] = np.load(physics.topography)

    if backend.impl == "eager":
        eager = (backend.eager_options.to_dataclass()
                 if backend.eager_options is not None
                 else None)
        return PropTorch(
            equation,
            **prop_kwargs,
            backend="torch",
            impl="eager",
            eager_options=eager,
        )

    return PropTorch(
        equation,
        **prop_kwargs,
        backend="torch",
        impl="c",
    )


def _solver_models_in_order(equation_cls: type, refs: list[ModelRef], base_dir: Path | None,
                            dev: "torch.device") -> list["torch.Tensor"]:
    """Return tensors in the order the equation declares its MODEL_SPECS."""

    required = _model_names_for_equation(equation_cls)
    by_name = {r.name: r for r in refs}
    missing = set(required) - set(by_name)
    if missing:
        raise ValueError(
            f"Equation '{equation_cls.__name__}' requires models {required}; "
            f"missing: {sorted(missing)}"
        )
    extra = set(by_name) - set(required)
    if extra:
        raise ValueError(
            f"Equation '{equation_cls.__name__}' does not use model(s) {sorted(extra)}."
        )
    return [_load_model_tensor(by_name[name], base_dir).to(dev) for name in required]


def _validate_single_model(equation_cls: type, ref: ModelRef) -> None:
    required = _model_names_for_equation(equation_cls)
    if len(required) != 1:
        raise ValueError(
            f"Equation '{equation_cls.__name__}' expects models {required}, "
            "but this task type only supports single-model equations (e.g. Acoustic)."
        )
    if ref.name != required[0]:
        raise ValueError(
            f"ModelRef name '{ref.name}' does not match equation's required model '{required[0]}'."
        )


# ---------- FWI / LSRTM training helpers ---------------------------------


# Local-window solvers kept per window shape (least recently used out first):
# each c-backend solver pins GPU memory for its wavefield + PML buffers.
_LOCAL_SOLVER_CACHE_CAP = 4


def _local_window_solver(ctx, chunk_src, chunk_rec, physics, backend, dev):
    """The local model window of one shot chunk.

    Returns ``(window, model_slice, local_solver, local_src, local_rec)``: the
    window bounds -- ``(z0, z1, x0, x1)`` or ``(z0, z1, y0, y1, x0, x1)`` --
    the slice that cuts it out of a full-grid model, a solver of the window's
    shape (cached per shape in ``ctx["solver_cache"]``) and the chunk's geometry
    in window indices. ``ctx`` is the task's local-window context: the
    ``local_model_window`` spec and the full grid's shape / dh / dt / nt.
    """
    win_spec = ctx["spec"]
    full_shape = ctx["shape"]
    dh = ctx["dh"]
    window = _compute_local_window(
        chunk_src, chunk_rec, full_shape, dh, win_spec,
    )
    if len(window) == 4:
        z0, z1, x0, x1 = window
        local_shape = (z1 - z0, x1 - x0)
        rebase_kwargs = {"z0": z0, "x0": x0}
        model_slice = (slice(z0, z1), slice(x0, x1))
    else:
        z0, z1, y0, y1, x0, x1 = window
        local_shape = (z1 - z0, y1 - y0, x1 - x0)
        rebase_kwargs = {"z0": z0, "x0": x0, "y0": y0}
        model_slice = (slice(z0, z1), slice(y0, y1), slice(x0, x1))
    cache = ctx["solver_cache"]
    cache_key = local_shape
    if cache_key not in cache:
        # Bound the cache so randomly varying windows don't accumulate
        # solvers indefinitely. Evict the least-recently-used entry when
        # over the cap.
        if len(cache) >= _LOCAL_SOLVER_CACHE_CAP:
            # dict insertion-ordered: drop the oldest entry.
            oldest = next(iter(cache))
            del cache[oldest]
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        cache[cache_key] = _build_solver(
            physics, backend, local_shape,
            dh, ctx["dt"], ctx["nt"], dev,
        )
    else:
        # Move-to-end so this entry is "most recently used".
        cache[cache_key] = cache.pop(cache_key)
    local_solver = cache[cache_key]
    local_src, local_rec = _rebase_geometry_to_window(chunk_src, chunk_rec, **rebase_kwargs)
    return window, model_slice, local_solver, local_src, local_rec
