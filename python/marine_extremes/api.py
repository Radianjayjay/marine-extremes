"""High-level public API for ``marine-extremes``: ``compute_climatology`` and ``detect``."""

from __future__ import annotations

import json
import logging
import math
import sys
import time as time_mod
import warnings
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

import numpy as np
import xarray as xr

from marine_extremes import _core
from marine_extremes.baselines import (
    BaselineSpec,
    ExternalClimatology,
    FixedBaseline,
    FixedThreshold,
    MovingBaseline,
    RunContext,
    normalize_baseline,
    prepare_baseline,
    run_climatology_only,
)
from marine_extremes.calendar import datetime64_resolution, effective_feb29_mode, encode_time_axis
from marine_extremes.cf import warn_if_units_mismatch
from marine_extremes.compat import CompatProfile, resolve_compat
from marine_extremes.io import (
    GRID_CAPABLE_FORMATS,
    ClimSideWriter,
    MatLayout,
    OutFormat,
    OutputSpec,
    align_out_suffix,
    create_result_sink,
    resolve_out_format,
)
from marine_extremes.masking import (
    LazyMask,
    attach_lazy_mask_spec,
    get_lazy_mask_spec,
    normalize_mask,
    slice_mask_for_region,
)
from marine_extremes.result import DetectResult
from marine_extremes.runtime import configure_runtime_threads, parse_memory_limit, resolve_spool_root
from marine_extremes.sharding import (
    ShardBounds,
    ShardSpec,
    _paths_overlap,
    compute_shard_config_hash,
    compute_shard_spatial_bounds,
    parse_shard,
    shard_metadata_dict,
    shard_output_path,
    validate_zarr_region_store,
    zarr_region_events_path,
)
from marine_extremes.spool import SpoolHandle, TileSpoolStore, check_spool_disk_space
from marine_extremes.streaming import (
    detect_compressed_fullframe_netcdf,
    estimate_max_tile_pixels,
    iter_shard_tiles,
    iter_spatial_tiles,
    open_data_input,
    preread_time_batched,
    resolve_config_input_paths,
    resolve_region_dim,
    resolve_working_dtype,
    slice_region,
    validate_output_path,
)

CATEGORY_MISSING: int = int(_core.CATEGORY_MISSING)
_logger = logging.getLogger("marine_extremes")
_IO_STRATEGIES: frozenset[str] = frozenset({"auto", "tile", "preread", "transpose_spool"})


def _resolve_float_dtype(value: str, name: str) -> np.dtype:
    """Validate and map float output dtype ('float64' or 'float32')."""
    if value == "float64":
        return np.dtype(np.float64)
    if value == "float32":
        return np.dtype(np.float32)
    raise ValueError(f"{name} must be 'float64' or 'float32', got '{value}'")


def _normalize_percentile(p: float | None, name: str) -> float:
    """Accept either [0, 1] (m_mhw style) or (1, 100] (heatwaveR/marineHeatWaves style)."""
    if p is None:
        return float("nan")
    val = float(p)
    if 1.0 < val <= 100.0:
        val /= 100.0
    if not (0.0 <= val <= 1.0):
        raise ValueError(f"{name} must be in [0, 1] or [0, 100], got {p!r}")
    return val


def _normalize_threshold_method(method: str) -> Literal["percentile", "std"]:
    m = str(method).strip().lower()
    if m in ("percentile", "std"):
        return m  # type: ignore[return-value]
    raise ValueError(f"threshold_method must be 'percentile' or 'std', got {method!r}")


def _normalize_std_multiplier(k: float | None, name: str) -> float:
    if k is None:
        return float("nan")
    val = float(k)
    if not math.isfinite(val) or val <= 0.0:
        raise ValueError(f"{name} must be finite and > 0, got {k!r}")
    return val


def _normalize_event_mode(event: str) -> Literal["high", "low", "both"]:
    """Map user-facing aliases ('mhw'/'mcs'/'high'/'low'/'both') to canonical modes."""
    e = str(event).lower()
    if e in ("high", "mhw"):
        return "high"
    if e in ("low", "mcs"):
        return "low"
    if e == "both":
        return "both"
    raise ValueError(
        f"Unsupported event='{event}'. Expected 'high', 'low', 'both', 'mhw', or 'mcs'."
    )


def _resolve_freq_defaults(
    freq: Literal["daily", "monthly"],
    window_half_width: int | None,
    smooth_width: int | None,
    min_duration: int | None,
    max_gap: int | None,
) -> tuple[int, int, int, int]:
    """Apply Hobday (2016) daily or Jacox (2020) monthly defaults for unset parameters."""
    if freq == "daily":
        return (
            5 if window_half_width is None else int(window_half_width),
            31 if smooth_width is None else int(smooth_width),
            5 if min_duration is None else int(min_duration),
            2 if max_gap is None else int(max_gap),
        )
    if freq == "monthly":
        return (
            0 if window_half_width is None else int(window_half_width),
            1 if smooth_width is None else int(smooth_width),
            1 if min_duration is None else int(min_duration),
            0 if max_gap is None else int(max_gap),
        )
    raise ValueError(f"freq must be 'daily' or 'monthly', got '{freq}'")


def _validate_common_params(
    *,
    min_valid_fraction: float,
    min_valid_count: int = 0,
    window_half_width: int,
    smooth_width: int,
    min_duration: int | None = None,
    max_gap: int | None = None,
    max_pad_length: int | None = None,
    lower_bound: float | None = None,
) -> None:
    """Validate scalar numeric bounds eagerly before opening files or compiling plans."""
    mvf = float(min_valid_fraction)
    if not math.isfinite(mvf) or not (0.0 <= mvf <= 1.0):
        raise ValueError(f"min_valid_fraction must be in [0.0, 1.0], got {min_valid_fraction!r}")
    if isinstance(min_valid_count, (bool, np.bool_)) or not isinstance(min_valid_count, (int, np.integer)) or int(min_valid_count) < 0:
        raise ValueError(f"min_valid_count must be an integer >= 0, got {min_valid_count!r}")
    if window_half_width < 0:
        raise ValueError(f"window_half_width must be >= 0, got {window_half_width!r}")
    if smooth_width < 1:
        raise ValueError(f"smooth_width must be >= 1, got {smooth_width!r}")
    if min_duration is not None and min_duration < 1:
        raise ValueError(f"min_duration must be >= 1, got {min_duration!r}")
    if max_gap is not None and max_gap < 0:
        raise ValueError(f"max_gap must be >= 0, got {max_gap!r}")
    if max_pad_length is not None and max_pad_length < 0:
        raise ValueError(f"max_pad_length must be >= 0, got {max_pad_length!r}")
    if lower_bound is not None and not math.isfinite(float(lower_bound)):
        raise ValueError(f"lower_bound must be finite or None, got {lower_bound!r}")


_OPEN_SPOOL_STRIP_MAX_BYTES = 1 * 1024**3


def _warn_if_network_spool(spool_root: Path, is_net: bool, fs_type: str | None) -> None:
    if is_net:
        warnings.warn(
            f"Spool directory '{spool_root}' is on network filesystem ({fs_type}); "
            "pass spool_dir=... on local disk (e.g. /tmp or $TMPDIR) for faster I/O.",
            UserWarning,
            stacklevel=3,
        )


def _collect_source_paths(obj: Any) -> list[Path]:
    if obj is None:
        return []
    if isinstance(obj, SpoolHandle):
        return list(obj.source_paths)
    if isinstance(obj, (str, Path)) or (
        isinstance(obj, Sequence)
        and not isinstance(obj, (bytes, bytearray))
        and len(obj) > 0
        and isinstance(obj[0], (str, Path))
    ):
        try:
            return resolve_config_input_paths(obj)
        except FileNotFoundError:
            return [Path(obj)] if isinstance(obj, (str, Path)) else [Path(x) for x in obj]
    if isinstance(obj, LazyMask):
        out_paths: list[Path] = []
        for comp in (obj._mask_arr, obj._aux_arr, obj._data_arr):
            out_paths.extend(_collect_source_paths(comp))
        return out_paths
    if isinstance(obj, xr.Dataset):
        sources = [obj.encoding.get("source")] + [v.encoding.get("source") for v in obj.data_vars.values()]
        return [Path(s) for s in sources if s]
    if isinstance(obj, xr.DataArray):
        found = [Path(obj.encoding["source"])] if obj.encoding.get("source") else []
        spec = get_lazy_mask_spec(obj)
        if spec is not None:
            found.extend(_collect_source_paths(spec))
        return found
    return []


def _apply_region(opened: Any, region: dict[str, list[float]], mask: Any) -> Any:
    """Slice ``opened`` (and optional ``mask``) in place to the requested spatial/time region."""
    resolved_region: dict[str, list[float]] = {}
    raw_to_target: dict[str, str] = {}
    for raw_d, b in region.items():
        if raw_d == opened.time_dim:
            resolved_region[raw_d] = b
        else:
            target_d = str(resolve_region_dim(opened.da, raw_d, time_dim=opened.time_dim))
            resolved_region[target_d] = b
            raw_to_target[raw_d] = target_d
    opened.da = slice_region(opened.da, resolved_region, time_dim=opened.time_dim)
    if mask is not None:
        mask = slice_mask_for_region(mask, region, opened.da, opened.time_dim, raw_to_target)
    opened.spatial_dims = tuple(d for d in opened.da.dims if d != opened.time_dim)
    opened.spatial_shape = tuple(int(opened.da.sizes[d]) for d in opened.spatial_dims)
    opened.spatial_coords = {
        d: np.asarray(opened.da.coords[d].values)
        if d in opened.da.coords and opened.da.coords[d].dims == (d,)
        else np.arange(opened.da.sizes[d], dtype=np.int64)
        for d in opened.spatial_dims
    }
    return mask


def _coords_match_1d(a: np.ndarray, b: np.ndarray) -> bool:
    if a.shape != b.shape:
        return False
    if np.issubdtype(a.dtype, np.floating) and np.issubdtype(b.dtype, np.floating):
        return bool(np.allclose(a, b, rtol=1e-6, atol=1e-5, equal_nan=True))
    return bool(np.array_equal(a, b))


def _resolve_outer_slice_for_da(
    arr: xr.DataArray,
    outer_dim: str,
    outer_sl: slice,
    ref_coord: np.ndarray | None,
) -> slice:
    """Return ``outer_sl``, flipping to the complementary end slice if ``arr`` reverses ``ref_coord``."""
    if ref_coord is None or outer_dim not in arr.coords or arr.coords[outer_dim].dims != (outer_dim,):
        return outer_sl
    m_coord = np.asarray(arr.coords[outer_dim].values)
    if m_coord.shape != ref_coord.shape or m_coord.size <= 1:
        return outer_sl
    if _coords_match_1d(m_coord, ref_coord):
        return outer_sl
    if _coords_match_1d(m_coord[::-1], ref_coord):
        n = int(ref_coord.size)
        return slice(n - int(outer_sl.stop), n - int(outer_sl.start))
    return outer_sl


def _slice_mask_outer(
    mask: Any,
    outer_dim: str,
    outer_sl: slice,
    opened_da_dims: tuple[str, ...],
    opened_da_shape: tuple[int, ...],
    spatial_shape: tuple[int, ...],
    time_dim: str,
    ref_coord: np.ndarray | None = None,
) -> Any:
    """Slice ``mask`` along ``outer_dim`` by integer ``slice(outer_start, outer_end)`` for outer-aligned sharding."""
    if mask is None:
        return None
    expected_outer = spatial_shape[0]

    def _slice_da(arr: xr.DataArray) -> xr.DataArray:
        if outer_dim not in arr.dims:
            return arr
        return arr.isel({outer_dim: _resolve_outer_slice_for_da(arr, outer_dim, outer_sl, ref_coord)})

    if isinstance(mask, LazyMask):
        if outer_dim in mask.sizes and int(mask.sizes[outer_dim]) != expected_outer:
            raise ValueError(
                f"Mask dim '{outer_dim}' has length {mask.sizes[outer_dim]}, expected {expected_outer}."
            )
        return mask._apply_op(_slice_da)
    if isinstance(mask, xr.DataArray):
        if outer_dim in mask.dims and int(mask.sizes[outer_dim]) != expected_outer:
            raise ValueError(
                f"Mask DataArray dim '{outer_dim}' has length {mask.sizes[outer_dim]}, expected {expected_outer}."
            )
        spec = get_lazy_mask_spec(mask)
        if spec is not None and outer_dim in spec.sizes and int(spec.sizes[outer_dim]) != expected_outer:
            raise ValueError(
                f"Mask dim '{outer_dim}' has length {spec.sizes[outer_dim]}, expected {expected_outer}."
            )
        out_m = _slice_da(mask)
        if spec is not None:
            attach_lazy_mask_spec(out_m, spec._apply_op(_slice_da))
        return out_m
    arr = np.asarray(mask)
    n_time = opened_da_shape[opened_da_dims.index(time_dim)]
    if arr.shape == opened_da_shape:
        ax = opened_da_dims.index(outer_dim)
        return arr[tuple(outer_sl if i == ax else slice(None) for i in range(arr.ndim))]
    if arr.shape == spatial_shape:
        return arr[outer_sl]
    if arr.shape == (n_time, *spatial_shape):
        return arr[:, outer_sl, ...]
    if arr.shape == (*spatial_shape, n_time):
        return arr[outer_sl, ...]
    return mask


def _apply_shard_outer_slice(
    opened: Any,
    bounds: ShardBounds,
    mask: Any,
) -> tuple[Any, tuple[str, slice]]:
    """Slice ``opened`` and optional ``mask`` in place along the outermost spatial dimension."""
    assert bounds.is_outer_aligned and bounds.outer_start is not None and bounds.outer_end is not None
    outer_dim = opened.spatial_dims[0]
    outer_sl = slice(bounds.outer_start, bounds.outer_end)
    da_dims = tuple(str(d) for d in opened.da.dims)
    da_shape = tuple(int(s) for s in opened.da.shape)
    sp_shape = tuple(opened.spatial_shape)
    ref_coord = (
        np.asarray(opened.da.coords[outer_dim].values)
        if outer_dim in opened.da.coords and opened.da.coords[outer_dim].dims == (outer_dim,)
        else None
    )
    mask = _slice_mask_outer(mask, outer_dim, outer_sl, da_dims, da_shape, sp_shape, opened.time_dim, ref_coord)
    opened.da = opened.da.isel({outer_dim: outer_sl})
    opened.spatial_shape = tuple(int(opened.da.sizes[d]) for d in opened.spatial_dims)
    opened.spatial_coords = {
        d: np.asarray(opened.da.coords[d].values)
        if d in opened.da.coords and opened.da.coords[d].dims == (d,)
        else np.arange(opened.da.sizes[d], dtype=np.int64)
        for d in opened.spatial_dims
    }
    return mask, (outer_dim, outer_sl)


def _baseline_hash_descriptor(base: BaselineSpec) -> Any:
    """Return a shard-invariant hash descriptor for ``base`` (independent of per-shard SpoolHandle sizes)."""
    if isinstance(base, (FixedBaseline, MovingBaseline)) and isinstance(base.clim_data, SpoolHandle):
        sp = base.clim_data
        full_sh = sp.shard_bounds.full_spatial_shape if sp.shard_bounds is not None else sp.spatial_shape
        spool_desc = ("SpoolHandle", list(full_sh), list(sp.spatial_dims), str(sp.tile_dtype))
        if isinstance(base, FixedBaseline):
            return ("FixedBaseline", base.start, base.end, spool_desc, base.clim_time, base.clim_var)
        return (
            "MovingBaseline",
            base.window_years,
            base.center,
            base.boundary,
            spool_desc,
            base.clim_time,
            base.clim_var,
        )
    return repr(base)


def open_spool(
    data: Any,
    *,
    var: str | None = None,
    time: Any | None = None,
    time_dim: str | None = "auto",
    squeeze_singleton: bool | str | Sequence[str] = False,
    mask: xr.DataArray | np.ndarray | LazyMask | None = None,
    align_time: Literal["exact", "date"] = "exact",
    region: dict[str, list[float]] | None = None,
    working_dtype: Literal["auto", "float32", "float64"] = "auto",
    memory_limit: str | int = "auto",
    spool_dir: str | Path | None = None,
    progress: bool = False,
    shard: str | tuple[int, int] | ShardSpec | None = None,
) -> SpoolHandle:
    """Read and mask ``data`` once into a reusable on-disk transpose spool for multi-baseline runs.

    Use as a context manager and pass the returned ``SpoolHandle`` as ``data`` to multiple
    ``detect()`` / ``compute_climatology()`` calls (e.g. ``FixedBaseline`` + ``MovingBaseline``)
    so compressed NetCDF inputs are decompressed only once.
    """
    if isinstance(data, SpoolHandle):
        raise TypeError("data is already a SpoolHandle.")
    configure_runtime_threads()
    shard_spec = parse_shard(shard)
    source_paths = _collect_source_paths(data)
    if mask is not None:
        source_paths.extend(_collect_source_paths(mask))
    mem_bytes = parse_memory_limit(memory_limit)
    opened = open_data_input(
        data, var=var, time=time, time_dim=time_dim, squeeze_singleton=squeeze_singleton
    )
    spool: TileSpoolStore | None = None
    try:
        if region is not None:
            mask = _apply_region(opened, region, mask)
        shard_bounds: ShardBounds | None = None
        full_spatial_coords: dict[str, np.ndarray] | None = None
        if shard_spec is not None:
            full_spatial_coords = {k: np.asarray(v) for k, v in opened.spatial_coords.items()}
            shard_bounds = compute_shard_spatial_bounds(opened.spatial_shape, shard_spec)
            if shard_bounds.is_outer_aligned:
                mask, _ = _apply_shard_outer_slice(opened, shard_bounds, mask)
        opened.mask = normalize_mask(
            mask, opened, squeeze_singleton=squeeze_singleton, mem_bytes=mem_bytes, align_time=align_time
        )
        tile_dtype = resolve_working_dtype(opened.da, working_dtype)
        n_time_full = int(opened.da.sizes[opened.time_dim])
        total_pixels = int(math.prod(opened.spatial_shape)) if opened.spatial_shape else 1
        is_flat_shard = shard_bounds is not None and not shard_bounds.is_outer_aligned
        spooled_pixels = shard_bounds.n_pixels if is_flat_shard else total_pixels
        arr_mem_bytes = spooled_pixels * n_time_full * tile_dtype.itemsize

        spool_root, is_net, fs_type = resolve_spool_root(spool_dir, None, arr_mem_bytes)
        ok, req_b, free_b = check_spool_disk_space(spool_root, arr_mem_bytes)
        if not ok:
            raise OSError(
                f"Insufficient free disk space in '{spool_root}' for open_spool: "
                f"need ~{req_b / (1024**2):.1f} MiB, available {free_b / (1024**2):.1f} MiB."
            )
        _warn_if_network_spool(spool_root, is_net, fs_type)

        max_tile = estimate_max_tile_pixels(
            mem_bytes,
            n_time_full,
            n_time_full,
            return_clim=False,
            return_intensity_ts=False,
            return_daily_category_ts=False,
            return_event_category_ts=False,
            input_itemsize=tile_dtype.itemsize,
            n_input_time=n_time_full,
        )
        # Balance fewer sequential extents on HDD/NFS against bounded per-strip read RAM.
        strip_bytes_cap = min(_OPEN_SPOOL_STRIP_MAX_BYTES, max(64 * 1024**2, mem_bytes // 12))
        strip_cap = max(1, strip_bytes_cap // max(1, n_time_full * tile_dtype.itemsize))
        tile_cap = min(max_tile, strip_cap)
        if is_flat_shard:
            assert shard_bounds is not None
            tiles = list(
                iter_shard_tiles(
                    opened.spatial_dims,
                    opened.spatial_shape,
                    tile_cap,
                    shard_bounds.flat_start,
                    shard_bounds.flat_end,
                )
            )
        else:
            tiles = list(iter_spatial_tiles(opened.spatial_dims, opened.spatial_shape, tile_cap))

        def _emit_spool(msg: str) -> None:
            _logger.info(msg)
            if progress:
                print(msg, file=sys.stderr, flush=True)

        t0 = time_mod.perf_counter()
        spool = TileSpoolStore(opened, tiles, tile_dtype, mem_bytes, spool_root, progress_cb=_emit_spool)
        preread_sec = time_mod.perf_counter() - t0

        # Materialize lightweight 1D coords and zero-byte broadcast shell so input files close immediately.
        meta_dims = (*opened.spatial_dims, opened.time_dim)
        meta_shape = (*opened.spatial_shape, n_time_full)
        meta_coords: dict[str, Any] = {}
        for d in opened.spatial_dims:
            if d in opened.da.coords and opened.da.coords[d].dims == (d,):
                c_da = opened.da.coords[d]
                meta_coords[d] = xr.DataArray(np.asarray(c_da.values), dims=(d,), attrs=dict(c_da.attrs))
        if opened.time_dim in opened.da.coords:
            t_da = opened.da.coords[opened.time_dim]
            t_copy = xr.DataArray(np.asarray(t_da.values), dims=t_da.dims, attrs=dict(t_da.attrs))
            if t_da.encoding:
                t_copy.encoding.update(t_da.encoding)
            meta_coords[opened.time_dim] = t_copy
        da_meta = xr.DataArray(
            np.broadcast_to(np.zeros((), dtype=tile_dtype), meta_shape),
            dims=meta_dims,
            coords=meta_coords,
            name=opened.da.name,
            attrs=dict(opened.da.attrs),
        )
        handle = SpoolHandle(
            da_meta=da_meta,
            time_dim=opened.time_dim,
            spatial_dims=opened.spatial_dims,
            spatial_shape=opened.spatial_shape,
            spatial_coords={k: np.asarray(v) for k, v in opened.spatial_coords.items()},
            tile_dtype=tile_dtype,
            spool=spool,
            n_bytes=arr_mem_bytes,
            preread_sec=preread_sec,
            source_paths=source_paths,
            shard_bounds=shard_bounds,
            full_spatial_coords=full_spatial_coords,
        )
        spool = None
        return handle
    except BaseException:
        if spool is not None:
            spool.close()
        raise
    finally:
        opened.close()


def compute_climatology(
    data: Any,
    *,
    var: str | None = None,
    time: Any | None = None,
    time_dim: str | None = "auto",
    squeeze_singleton: bool | str | Sequence[str] = False,
    baseline: BaselineSpec | tuple[Any, Any] | None = None,
    pctile_high: float | None = 0.90,
    pctile_low: float | None = 0.10,
    threshold_method: Literal["percentile", "std"] = "percentile",
    std_high: float | None = 1.0,
    std_low: float | None = 1.0,
    freq: Literal["daily", "monthly"] = "daily",
    window_half_width: int | None = None,
    smooth_width: int | None = None,
    min_valid_fraction: float = 0.0,
    min_valid_count: int = 0,
    return_valid_count: bool = False,
    mask: xr.DataArray | np.ndarray | LazyMask | None = None,
    align_time: Literal["exact", "date"] = "exact",
    compat: str | CompatProfile = "standard",
    calendar: str | None = None,
    working_dtype: Literal["auto", "float32", "float64"] = "auto",
    memory_limit: str | int = "auto",
    shard: str | tuple[int, int] | ShardSpec | None = None,
) -> xr.Dataset:
    """Compute seasonal climatology and upper/lower thresholds without running event detection."""
    configure_runtime_threads()
    shard_spec = parse_shard(shard)
    base = normalize_baseline(baseline)
    if isinstance(base, (FixedThreshold, ExternalClimatology)):
        raise TypeError("compute_climatology requires FixedBaseline, DetrendedBaseline, or MovingBaseline.")

    prof = resolve_compat(compat)
    tm = _normalize_threshold_method(threshold_method)
    w_half, sm_w, _, _ = _resolve_freq_defaults(freq, window_half_width, smooth_width, None, None)
    _validate_common_params(
        min_valid_fraction=min_valid_fraction,
        min_valid_count=min_valid_count,
        window_half_width=w_half,
        smooth_width=sm_w,
    )
    if tm == "std":
        p_hi = _normalize_std_multiplier(std_high, "std_high")
        p_lo = _normalize_std_multiplier(std_low, "std_low")
    else:
        p_hi = _normalize_percentile(pctile_high, "pctile_high")
        p_lo = _normalize_percentile(pctile_low, "pctile_low")
    mem_bytes = parse_memory_limit(memory_limit)

    if isinstance(base, (FixedBaseline, MovingBaseline)) and base.clim_data is not None:
        opened = open_data_input(
            base.clim_data,
            var=base.clim_var or var,
            time=base.clim_time,
            time_dim=time_dim,
            squeeze_singleton=squeeze_singleton,
        )
    else:
        opened = open_data_input(
            data, var=var, time=time, time_dim=time_dim, squeeze_singleton=squeeze_singleton
        )
    try:
        if opened.spool is not None and mask is not None:
            raise ValueError(
                "Cannot pass mask=... when data is already a SpoolHandle; pass mask to mx.open_spool(...) instead."
            )
        shard_bounds: ShardBounds | None = None
        flat_range: tuple[int, int] | None = None
        spool_src = base.clim_data if (isinstance(base, (FixedBaseline, MovingBaseline)) and base.clim_data is not None) else data
        if isinstance(spool_src, SpoolHandle) and spool_src.shard_bounds is not None:
            if shard_spec is not None and shard_spec != spool_src.shard_bounds.shard:
                raise ValueError(
                    f"SpoolHandle was opened for shard {spool_src.shard_bounds.shard}, "
                    f"cannot run with conflicting shard {shard_spec}."
                )
            shard_bounds = spool_src.shard_bounds
            if not shard_bounds.is_outer_aligned:
                flat_range = (shard_bounds.flat_start, shard_bounds.flat_end)
        elif shard_spec is not None:
            shard_bounds = compute_shard_spatial_bounds(
                opened.spatial_shape, shard_spec, allow_outer_split=(opened.spool is None)
            )
            if shard_bounds.is_outer_aligned:
                mask, _ = _apply_shard_outer_slice(opened, shard_bounds, mask)
            else:
                flat_range = (shard_bounds.flat_start, shard_bounds.flat_end)
        opened.mask = normalize_mask(
            mask, opened, squeeze_singleton=squeeze_singleton, mem_bytes=mem_bytes, align_time=align_time
        )
        tile_dtype = resolve_working_dtype(opened.da, working_dtype)
        cal = encode_time_axis(opened.da.coords[opened.time_dim], freq=freq, calendar=calendar)
        ds_out = run_climatology_only(
            base,
            opened,
            tile_dtype=tile_dtype,
            cal=cal,
            prof=prof,
            p_hi=p_hi,
            p_lo=p_lo,
            threshold_method=tm,
            w_half=w_half,
            sm_w=sm_w,
            min_valid_fraction=min_valid_fraction,
            min_valid_count=int(min_valid_count),
            return_valid_count=bool(return_valid_count),
            freq=freq,
            mem_bytes=mem_bytes,
            flat_range=flat_range,
        )
        if shard_bounds is not None:
            cfg_hash = compute_shard_config_hash(
                {
                    "baseline": _baseline_hash_descriptor(base),
                    "compat": repr(prof),
                    "calendar": cal.calendar,
                    "freq": freq,
                    "threshold_method": tm,
                    "p_hi": p_hi,
                    "p_lo": p_lo,
                    "window_half_width": w_half,
                    "smooth_width": sm_w,
                    "min_valid_fraction": float(min_valid_fraction),
                    "min_valid_count": int(min_valid_count),
                    "return_valid_count": bool(return_valid_count),
                    "spatial_dims": list(opened.spatial_dims),
                    "full_spatial_shape": list(shard_bounds.full_spatial_shape),
                }
            )
            for mk, mv in shard_metadata_dict(shard_bounds, opened.spatial_dims, cfg_hash).items():
                if mv is not None:
                    ds_out.attrs[mk] = mv if isinstance(mv, (str, int, float, bool)) else json.dumps(mv)
        return ds_out
    finally:
        opened.close()


def detect(
    data: Any,
    *,
    var: str | None = None,
    time: Any | None = None,
    time_dim: str | None = "auto",
    squeeze_singleton: bool | str | Sequence[str] = False,
    event: str = "high",
    baseline: BaselineSpec | tuple[Any, Any] | None = None,
    detect_period: tuple[Any | None, Any | None] | None = None,
    pctile_high: float | None = 0.90,
    pctile_low: float | None = 0.10,
    threshold_method: Literal["percentile", "std"] = "percentile",
    std_high: float | None = 1.0,
    std_low: float | None = 1.0,
    freq: Literal["daily", "monthly"] = "daily",
    window_half_width: int | None = None,
    smooth_width: int | None = None,
    min_duration: int | None = None,
    max_gap: int | None = None,
    max_pad_length: int = 0,
    min_valid_fraction: float = 0.0,
    min_valid_count: int = 0,
    lower_bound: float | None = None,
    bound_policy: Literal["flag", "mask", "floor"] = "flag",
    mask: xr.DataArray | np.ndarray | LazyMask | None = None,
    align_time: Literal["exact", "date"] = "exact",
    region: dict[str, list[float]] | None = None,
    compat: str | CompatProfile = "standard",
    calendar: str | None = None,
    return_clim: bool = True,
    return_valid_count: bool = False,
    return_intensity_ts: bool = True,
    return_daily_category_ts: bool = True,
    return_event_category_ts: bool = False,
    working_dtype: Literal["auto", "float32", "float64"] = "auto",
    clim_dtype: Literal["float64", "float32"] = "float64",
    intensity_dtype: Literal["float64", "float32"] = "float64",
    events_dtype: Literal["float64", "float32"] = "float64",
    memory_limit: str | int = "auto",
    out: str | Path | None = None,
    out_format: OutFormat | str | None = None,
    mat_layout: MatLayout | str = "v73",
    clim_out: str | Path | None = None,
    progress: bool = False,
    io_strategy: Literal["auto", "tile", "preread", "transpose_spool"] = "auto",
    spool_dir: str | Path | None = None,
    shard: str | tuple[int, int] | ShardSpec | None = None,
    zarr_region: bool = False,
) -> DetectResult:
    """Detect marine heatwaves, marine cold spells, or general marine extremes across 1D-4D data."""
    t_total_start = time_mod.perf_counter()
    configure_runtime_threads()
    shard_spec = parse_shard(shard)
    if isinstance(data, SpoolHandle) and data.shard_bounds is not None:
        if shard_spec is None:
            shard_spec = data.shard_bounds.shard
        elif shard_spec != data.shard_bounds.shard:
            raise ValueError(
                f"SpoolHandle was opened for shard {data.shard_bounds.shard}, "
                f"cannot run detect() with conflicting shard {shard_spec}."
            )
    if zarr_region and shard_spec is None:
        raise ValueError("zarr_region=True requires shard=... (e.g. shard='auto' or shard='0/16').")
    ev_mode = _normalize_event_mode(event)
    base = normalize_baseline(baseline)
    prof = resolve_compat(compat)
    if io_strategy not in _IO_STRATEGIES:
        raise ValueError(
            f"io_strategy must be one of {sorted(_IO_STRATEGIES)}, got {io_strategy!r}."
        )
    if isinstance(base, (FixedThreshold, ExternalClimatology)):
        if clim_out is not None:
            raise ValueError(
                "clim_out requires a climatology-producing baseline "
                "(FixedBaseline, DetrendedBaseline, or MovingBaseline)."
            )
        if return_valid_count:
            raise ValueError(
                "return_valid_count=True requires a climatology-producing baseline "
                "(FixedBaseline, DetrendedBaseline, or MovingBaseline)."
            )
    out_path = Path(out) if out is not None else None
    clim_out_path = Path(clim_out) if clim_out is not None else None

    input_paths: list[Path] = []
    if out_path is not None or clim_out_path is not None:
        input_paths = _collect_source_paths(data)
        if mask is not None:
            input_paths.extend(_collect_source_paths(mask))
        if isinstance(base, (FixedBaseline, MovingBaseline)) and base.clim_data is not None:
            input_paths.extend(_collect_source_paths(base.clim_data))
        elif isinstance(base, ExternalClimatology):
            for ext_src in (base.seas, base.thresh_high, base.thresh_low):
                input_paths.extend(_collect_source_paths(ext_src))
        if out_path is not None and out_format is None and not (shard_spec is not None and not zarr_region):
            validate_output_path(out_path, input_paths)
    resolved_fmt = resolve_out_format(out_path, out_format=out_format, mat_layout=mat_layout) if out_path is not None else None
    if zarr_region:
        if out_path is None or resolved_fmt != "zarr":
            raise ValueError("zarr_region=True requires a .zarr output path (out='...zarr').")
    if out_path is not None:
        assert resolved_fmt is not None
        out_path = align_out_suffix(out_path, resolved_fmt, out_format)
        if shard_spec is not None and not zarr_region:
            out_path = shard_output_path(out_path, shard_spec)
            validate_output_path(out_path, input_paths)
        elif out_format is not None:
            validate_output_path(out_path, input_paths)
    if clim_out_path is not None:
        if clim_out_path.suffix.lower() not in (".nc", ".nc4", ".cdf", ".zarr"):
            raise ValueError(
                f"clim_out must end with .nc, .nc4, .cdf, or .zarr, got '{clim_out_path}'."
            )
        if shard_spec is not None:
            clim_out_path = shard_output_path(clim_out_path, shard_spec)
        validate_output_path(clim_out_path, input_paths)
        if out_path is not None and _paths_overlap(clim_out_path, out_path):
            raise ValueError(
                f"clim_out '{clim_out_path}' must not overlap primary output path '{out_path}'."
            )
    writes_grids = (resolved_fmt in GRID_CAPABLE_FORMATS) if resolved_fmt is not None else True

    w_half, sm_w, min_dur, mgap = _resolve_freq_defaults(
        freq, window_half_width, smooth_width, min_duration, max_gap
    )
    _validate_common_params(
        min_valid_fraction=min_valid_fraction,
        min_valid_count=min_valid_count,
        window_half_width=w_half,
        smooth_width=sm_w,
        min_duration=min_dur,
        max_gap=mgap,
        max_pad_length=int(max_pad_length),
        lower_bound=lower_bound,
    )
    tm = _normalize_threshold_method(threshold_method)
    if tm == "std":
        p_hi = _normalize_std_multiplier(std_high, "std_high") if ev_mode in ("high", "both") else float("nan")
        p_lo = _normalize_std_multiplier(std_low, "std_low") if ev_mode in ("low", "both") else float("nan")
    else:
        p_hi = _normalize_percentile(pctile_high, "pctile_high") if ev_mode in ("high", "both") else float("nan")
        p_lo = _normalize_percentile(pctile_low, "pctile_low") if ev_mode in ("low", "both") else float("nan")
    mem_bytes = parse_memory_limit(memory_limit)
    clim_out_dtype = _resolve_float_dtype(clim_dtype, "clim_dtype")
    int_out_dtype = _resolve_float_dtype(intensity_dtype, "intensity_dtype")
    ev_out_dtype = _resolve_float_dtype(events_dtype, "events_dtype")

    opened = open_data_input(
        data, var=var, time=time, time_dim=time_dim, squeeze_singleton=squeeze_singleton
    )
    prepared = None
    sink = None
    clim_writer: ClimSideWriter | None = None
    try:
        if opened.spool is not None:
            if region is not None:
                raise ValueError(
                    "Cannot pass region=... when data is already a SpoolHandle; pass region to mx.open_spool(...) instead."
                )
            if mask is not None:
                raise ValueError(
                    "Cannot pass mask=... when data is already a SpoolHandle; pass mask to mx.open_spool(...) instead."
                )
        if region is not None:
            mask = _apply_region(opened, region, mask)

        shard_bounds: ShardBounds | None = None
        shard_outer_slice: tuple[str, slice] | None = None
        full_spatial_coords: dict[str, np.ndarray] = {k: np.asarray(v) for k, v in opened.spatial_coords.items()}
        full_spatial_shape: tuple[int, ...] = tuple(opened.spatial_shape)
        shard_flat_filter: tuple[int, int] | None = None
        if isinstance(data, SpoolHandle) and data.shard_bounds is not None:
            shard_bounds = data.shard_bounds
            full_spatial_shape = shard_bounds.full_spatial_shape
            if data.full_spatial_coords is not None:
                full_spatial_coords = {k: np.asarray(v) for k, v in data.full_spatial_coords.items()}
            if shard_bounds.is_outer_aligned and shard_bounds.outer_start is not None and shard_bounds.outer_end is not None:
                shard_outer_slice = (opened.spatial_dims[0], slice(shard_bounds.outer_start, shard_bounds.outer_end))
            else:
                shard_flat_filter = (shard_bounds.flat_start, shard_bounds.flat_end)
        elif shard_spec is not None:
            shard_bounds = compute_shard_spatial_bounds(
                opened.spatial_shape, shard_spec, allow_outer_split=(opened.spool is None)
            )
            if shard_bounds.is_outer_aligned:
                mask, shard_outer_slice = _apply_shard_outer_slice(opened, shard_bounds, mask)
            else:
                shard_flat_filter = (shard_bounds.flat_start, shard_bounds.flat_end)

        if zarr_region:
            assert shard_bounds is not None
            if not shard_bounds.is_outer_aligned or shard_bounds.outer_start is None:
                raise ValueError(
                    "zarr_region=True requires outer-dimension aligned sharding (outer spatial dimension >= shard count)."
                )

        opened.mask = normalize_mask(
            mask, opened, squeeze_singleton=squeeze_singleton, mem_bytes=mem_bytes, align_time=align_time
        )
        warn_if_units_mismatch(opened.da, lower_bound, stacklevel=3)
        tile_dtype = resolve_working_dtype(opened.da, working_dtype)
        cal_full = encode_time_axis(opened.da.coords[opened.time_dim], freq=freq, calendar=calendar)
        det_start, det_end = detect_period if detect_period is not None else (None, None)
        det_slice = cal_full.extract_period_slice(det_start, det_end)
        cal_det = cal_full.slice(det_slice)

        eff_return_clim = return_clim and writes_grids
        eff_return_n_valid = bool(return_valid_count) and (writes_grids or clim_out_path is not None)
        eff_return_int = return_intensity_ts and writes_grids
        eff_return_int_hi = eff_return_int and ev_mode in ("high", "both")
        eff_return_int_lo = eff_return_int and ev_mode in ("low", "both")
        n_int_arrays = 3 if (eff_return_int and ev_mode == "both") else (1 if eff_return_int else 0)
        eff_return_dcat = return_daily_category_ts and writes_grids
        eff_return_ecat = return_event_category_ts and writes_grids

        ctx = RunContext(
            opened=opened,
            cal_full=cal_full,
            cal_det=cal_det,
            det_slice=det_slice,
            tile_dtype=tile_dtype,
            prof=prof,
            feb29=effective_feb29_mode(cal_full, prof.feb29_mode),
            freq=freq,
            calendar=calendar,
            var=var,
            time_dim=time_dim,
            squeeze_singleton=squeeze_singleton,
            ev_mode=ev_mode,
            event_raw=event,
            p_hi=p_hi,
            p_lo=p_lo,
            threshold_method=tm,
            w_half=w_half,
            sm_w=sm_w,
            min_dur=min_dur,
            mgap=mgap,
            max_pad_length=int(max_pad_length),
            min_valid_fraction=float(min_valid_fraction),
            min_valid_count=int(min_valid_count),
            lower_bound=lower_bound,
            bound_policy=bound_policy,
            eff_return_clim=eff_return_clim,
            eff_return_int=eff_return_int,
            eff_return_dcat=eff_return_dcat,
            eff_return_ecat=eff_return_ecat,
            writes_grids=writes_grids,
            eff_return_n_valid=eff_return_n_valid,
            has_clim_out=clim_out_path is not None,
            shard_outer_slice=shard_outer_slice,
            full_spatial_shape=full_spatial_shape,
            shard_bounds=shard_bounds,
        )
        # 1. Compile baseline execution plan once for all spatial tiles.
        prepared = prepare_baseline(base, ctx)

        # 2. Size tiles to stay within memory_limit and choose I/O strategy (tile / preread / transpose_spool).
        moving_n_yrs = (
            int(prepared.moving_years.size)
            if (prepared.moving_years is not None and (prepared.want_clim_out or prepared.want_n_valid_out))
            else 0
        )
        budget_kw: dict[str, Any] = {
            "return_clim": prepared.want_clim_out,
            "return_valid_count": prepared.want_n_valid_out,
            "return_intensity_ts": eff_return_int,
            "return_daily_category_ts": eff_return_dcat,
            "return_event_category_ts": eff_return_ecat,
            "moving_n_years": moving_n_yrs,
            "year_len": cal_full.year_len,
            "input_itemsize": tile_dtype.itemsize,
            "clim_itemsize": clim_out_dtype.itemsize,
            "intensity_itemsize": int_out_dtype.itemsize,
            "n_intensity_arrays": n_int_arrays,
            "extra_curves_count": prepared.extra_curves_count,
            "n_input_time": prepared.n_input_eff,
        }

        def _build_tiles(cap: int) -> list[Any]:
            if shard_flat_filter is not None:
                return list(
                    iter_shard_tiles(
                        opened.spatial_dims, opened.spatial_shape, cap, shard_flat_filter[0], shard_flat_filter[1]
                    )
                )
            return list(iter_spatial_tiles(opened.spatial_dims, opened.spatial_shape, cap))

        max_tile = estimate_max_tile_pixels(mem_bytes, prepared.n_clim_eff, int(cal_det.years.size), **budget_kw)
        tiles = _build_tiles(max_tile)

        total_pixels = int(math.prod(opened.spatial_shape)) if opened.spatial_shape else 1
        n_time_full = int(opened.da.sizes[opened.time_dim])
        arr_mem_bytes = total_pixels * n_time_full * tile_dtype.itemsize
        spool_bytes = sum(t.n_pixels for t in tiles) * n_time_full * tile_dtype.itemsize
        pre_read_bytes = 0
        preread_sec = 0.0
        active_io_strategy: Literal["tile", "preread", "transpose_spool"] = (
            "transpose_spool" if opened.spool is not None else "tile"
        )

        def _emit_progress(msg: str) -> None:
            _logger.info(msg)
            if progress:
                print(msg, file=sys.stderr, flush=True)

        if opened.spool is not None or not tiles:
            pass
        elif io_strategy == "preread":
            if opened.spatial_dims:
                if arr_mem_bytes > int(mem_bytes * 0.85):
                    raise MemoryError(
                        f"io_strategy='preread' requires ~{arr_mem_bytes / (1024**2):.1f} MiB in RAM, "
                        f"exceeding 85% of memory_limit ({mem_bytes / (1024**2):.1f} MiB). "
                        "Use io_strategy='transpose_spool', io_strategy='tile', or raise memory_limit."
                    )
                t_pre = time_mod.perf_counter()
                pre_read_bytes = preread_time_batched(opened, tile_dtype, mem_bytes)
                preread_sec = time_mod.perf_counter() - t_pre
                active_io_strategy = "preread"
                max_tile = estimate_max_tile_pixels(
                    max(mem_bytes - pre_read_bytes, mem_bytes // 4),
                    prepared.n_clim_eff,
                    int(cal_det.years.size),
                    **budget_kw,
                )
                tiles = _build_tiles(max_tile)
        elif io_strategy == "transpose_spool":
            spool_root, is_net, fs_type = resolve_spool_root(spool_dir, out_path, spool_bytes)
            ok, req_b, free_b = check_spool_disk_space(spool_root, spool_bytes)
            if not ok:
                raise OSError(
                    f"Insufficient free disk space in '{spool_root}' for io_strategy='transpose_spool': "
                    f"need ~{req_b / (1024**2):.1f} MiB, available {free_b / (1024**2):.1f} MiB. "
                    "Pass spool_dir=... on a larger filesystem or use io_strategy='tile'."
                )
            _warn_if_network_spool(spool_root, is_net, fs_type)
            t_pre = time_mod.perf_counter()
            opened.spool = TileSpoolStore(opened, tiles, tile_dtype, mem_bytes, spool_root, progress_cb=_emit_progress)
            opened.mask = None
            preread_sec = time_mod.perf_counter() - t_pre
            active_io_strategy = "transpose_spool"
        elif io_strategy == "auto" and (not opened.da._in_memory) and opened.spatial_dims and total_pixels > max_tile:
            # Skip auto preread for archive formats that buffer all output grids in RAM.
            can_auto_preread = resolved_fmt not in ("npz", "mat_detectc")
            if can_auto_preread and arr_mem_bytes <= int(mem_bytes * 0.50):
                t_pre = time_mod.perf_counter()
                pre_read_bytes = preread_time_batched(opened, tile_dtype, mem_bytes)
                preread_sec = time_mod.perf_counter() - t_pre
                active_io_strategy = "preread"
                max_tile = estimate_max_tile_pixels(
                    max(mem_bytes - pre_read_bytes, mem_bytes // 4),
                    prepared.n_clim_eff,
                    int(cal_det.years.size),
                    **budget_kw,
                )
                tiles = _build_tiles(max_tile)
            elif len(tiles) >= 4 and detect_compressed_fullframe_netcdf(opened.da, opened.time_dim):
                spool_root: Path | None = None
                is_net = False
                fs_type: str | None = None
                try:
                    spool_root, is_net, fs_type = resolve_spool_root(spool_dir, out_path, spool_bytes)
                    ok, req_b, free_b = check_spool_disk_space(spool_root, spool_bytes)
                except OSError as exc:
                    loc = f"'{spool_root}'" if spool_root is not None else "spool directory"
                    warnings.warn(
                        f"Compressed full-frame NetCDF detected ({len(tiles)} tiles) but checking {loc} "
                        f"failed ({exc}); falling back to io_strategy='tile'. "
                        "Pass spool_dir=... on an accessible local disk to avoid repeated decompression.",
                        UserWarning,
                        stacklevel=2,
                    )
                    ok, req_b, free_b = False, 0, -1
                if ok and spool_root is not None:
                    _warn_if_network_spool(spool_root, is_net, fs_type)
                    t_pre = time_mod.perf_counter()
                    opened.spool = TileSpoolStore(
                        opened, tiles, tile_dtype, mem_bytes, spool_root, progress_cb=_emit_progress
                    )
                    opened.mask = None
                    preread_sec = time_mod.perf_counter() - t_pre
                    active_io_strategy = "transpose_spool"
                elif free_b >= 0:
                    warnings.warn(
                        f"Compressed full-frame NetCDF detected ({len(tiles)} tiles) but free disk space in "
                        f"'{spool_root}' ({free_b / (1024**2):.1f} MiB) is below ~{req_b / (1024**2):.1f} MiB "
                        "required for transpose_spool; falling back to io_strategy='tile'. "
                        "Pass spool_dir=... on a larger disk to avoid repeated decompression.",
                        UserWarning,
                        stacklevel=2,
                    )

        n_tiles = len(tiles)

        _emit_progress(
            f"[marine_extremes] io_strategy={active_io_strategy} n_tiles={n_tiles} preread={preread_sec:.2f}s"
        )

        metadata: dict[str, Any] = {
            "variable": opened.da.name or var or "value",
            "units": str(opened.da.attrs.get("units", "")),
            "event": ev_mode,
            "baseline": repr(base),
            "compat": prof.name,
            "calendar": cal_full.calendar,
            "date_resolution": datetime64_resolution(cal_det.raw_time, cal_det.is_cftime),
            "freq": freq,
            "threshold_method": tm,
            "working_dtype": str(tile_dtype),
            "clim_dtype": str(clim_out_dtype),
            "intensity_dtype": str(int_out_dtype),
            "events_dtype": str(ev_out_dtype),
            "window_half_width": w_half,
            "smooth_width": sm_w,
            "min_duration": min_dur,
            "max_gap": mgap,
            "max_pad_length": int(max_pad_length),
            "min_valid_fraction": float(min_valid_fraction),
            "min_valid_count": int(min_valid_count),
            "lower_bound": lower_bound,
            "bound_policy": bound_policy,
        }
        if tm == "std":
            metadata["std_high"] = std_high if ev_mode in ("high", "both") else None
            metadata["std_low"] = std_low if ev_mode in ("low", "both") else None
        if resolved_fmt is not None:
            metadata["out_format"] = resolved_fmt
        if clim_out_path is not None:
            metadata["clim_out"] = str(clim_out_path)

        shard_meta: dict[str, Any] = {}
        if shard_bounds is not None:
            cfg_hash = compute_shard_config_hash(
                {
                    "variable": metadata["variable"],
                    "event": ev_mode,
                    "baseline": _baseline_hash_descriptor(base),
                    "compat": repr(prof),
                    "calendar": cal_full.calendar,
                    "freq": freq,
                    "threshold_method": tm,
                    "pctile_high": p_hi,
                    "pctile_low": p_lo,
                    "std_high": std_high if tm == "std" else None,
                    "std_low": std_low if tm == "std" else None,
                    "window_half_width": w_half,
                    "smooth_width": sm_w,
                    "min_duration": min_dur,
                    "max_gap": mgap,
                    "max_pad_length": int(max_pad_length),
                    "min_valid_fraction": float(min_valid_fraction),
                    "min_valid_count": int(min_valid_count),
                    "lower_bound": lower_bound,
                    "bound_policy": bound_policy,
                    "working_dtype": str(tile_dtype),
                    "clim_dtype": str(clim_out_dtype),
                    "intensity_dtype": str(int_out_dtype),
                    "events_dtype": str(ev_out_dtype),
                    "return_clim": bool(return_clim),
                    "return_valid_count": bool(return_valid_count),
                    "return_intensity_ts": bool(return_intensity_ts),
                    "return_daily_category_ts": bool(return_daily_category_ts),
                    "return_event_category_ts": bool(return_event_category_ts),
                    "spatial_dims": list(opened.spatial_dims),
                    "full_spatial_shape": list(full_spatial_shape),
                    "det_time_len": int(cal_det.raw_time.shape[0]),
                    "det_time_start": str(cal_det.raw_time[0]) if cal_det.raw_time.size else None,
                    "det_time_end": str(cal_det.raw_time[-1]) if cal_det.raw_time.size else None,
                    "out_format": resolved_fmt,
                }
            )
            shard_meta = shard_metadata_dict(shard_bounds, opened.spatial_dims, cfg_hash)
            metadata.update(shard_meta)

        primary_write_clim = return_clim and writes_grids and prepared.produces_clim
        primary_write_nv = bool(return_valid_count) and writes_grids and prepared.produces_clim
        event_pixel_base = (
            int(shard_bounds.flat_start)
            if (shard_bounds is not None and shard_outer_slice is not None)
            else 0
        )
        zarr_ev_path: Path | None = None
        if zarr_region:
            assert out_path is not None and shard_bounds is not None
            zarr_ev_path = zarr_region_events_path(out_path, shard_bounds.shard)
            validate_output_path(zarr_ev_path, input_paths)
            if clim_out_path is not None and _paths_overlap(clim_out_path, zarr_ev_path):
                raise ValueError(
                    f"clim_out '{clim_out_path}' must not overlap zarr_region events path '{zarr_ev_path}'."
                )
            metadata["zarr_region_events_path"] = str(zarr_ev_path)
        spec = OutputSpec(
            spatial_dims=opened.spatial_dims,
            spatial_shape=opened.spatial_shape,
            spatial_coords=opened.spatial_coords,
            det_time=cal_det.raw_time,
            time_dim=opened.time_dim,
            year_len=cal_full.year_len,
            moving_years=prepared.moving_years,
            write_clim=primary_write_clim,
            write_thresh_high=primary_write_clim and ev_mode in ("high", "both"),
            write_thresh_low=primary_write_clim and ev_mode in ("low", "both"),
            write_n_valid=primary_write_nv,
            clim_dtype=clim_out_dtype,
            write_intensity_ts=eff_return_int,
            write_intensity_high_ts=eff_return_int_hi,
            write_intensity_low_ts=eff_return_int_lo,
            intensity_dtype=int_out_dtype,
            write_daily_category_ts=eff_return_dcat,
            write_event_category_ts=eff_return_ecat,
            write_trend=writes_grids and prepared.produces_trend,
            write_events=True,
            events_dtype=ev_out_dtype,
            attrs=metadata,
            event_pixel_base=event_pixel_base,
            event_spatial_shape=full_spatial_shape if shard_outer_slice is not None else None,
            event_spatial_coords=full_spatial_coords if shard_outer_slice is not None else None,
            zarr_region_outer_start=(
                int(shard_bounds.outer_start)
                if (zarr_region and shard_bounds is not None and shard_bounds.outer_start is not None)
                else None
            ),
            zarr_region_events_path=zarr_ev_path,
        )
        if zarr_region:
            assert out_path is not None and shard_bounds is not None
            full_n0 = shard_bounds.full_spatial_shape[0]
            expected_var_specs = [
                (name, (full_n0, *sh[1:]) if sh else (), dt)
                for name, _, sh, dt, _ in spec.grid_var_specs()
            ]
            validate_zarr_region_store(
                out_path,
                shard_bounds,
                opened.spatial_dims,
                expected_var_specs,
                spatial_coords=opened.spatial_coords,
                time_dim=opened.time_dim,
                det_time=cal_det.raw_time,
                moving_years=prepared.moving_years,
            )
        sink = create_result_sink(out_path, resolved_fmt, spec, mem_bytes=max(mem_bytes - pre_read_bytes, 0))
        if clim_out_path is not None:
            clim_attrs: dict[str, Any] = {
                "variable": metadata["variable"],
                "units": metadata["units"],
                "baseline": metadata["baseline"],
                "compat": metadata["compat"],
                "calendar": metadata["calendar"],
                "freq": metadata["freq"],
                "threshold_method": metadata["threshold_method"],
                "min_valid_fraction": metadata["min_valid_fraction"],
                "min_valid_count": metadata["min_valid_count"],
            }
            if shard_meta:
                clim_attrs.update(shard_meta)
            clim_writer = ClimSideWriter(
                clim_out_path,
                spatial_dims=opened.spatial_dims,
                spatial_shape=opened.spatial_shape,
                spatial_coords=opened.spatial_coords,
                year_len=cal_full.year_len,
                moving_years=prepared.moving_years,
                write_thresh_high=ev_mode in ("high", "both"),
                write_thresh_low=ev_mode in ("low", "both"),
                write_n_valid=bool(return_valid_count),
                write_trend=prepared.produces_trend,
                clim_dtype=clim_out_dtype,
                attrs=clim_attrs,
            )

        # 3. Stream contiguous spatial tiles through Rust and assemble results.
        crossed_steps = 0
        degenerate_steps = 0
        io_sec = 0.0
        prep_sec = 0.0
        compute_sec = 0.0
        write_sec = 0.0
        t_loop_start = time_mod.perf_counter()
        last_log_t = t_loop_start
        for tile_i, tile in enumerate(tiles, 1):
            active_local, res_core = prepared.run_tile(tile)
            io_sec += prepared.last_tile_io_sec
            prep_sec += prepared.last_tile_prep_sec
            compute_sec += prepared.last_tile_compute_sec
            if opened.spool is not None and opened.owns_spool:
                opened.spool.release_tile(tile.flat_start)

            tw0 = time_mod.perf_counter()
            if res_core is None:
                sink.record_tile(tile, active_local, cal_det)
                if clim_writer is not None:
                    clim_writer.record_tile(tile, active_local)
            else:
                crossed_steps += int(res_core.pop("crossed_threshold_steps", 0))
                degenerate_steps += int(res_core.pop("degenerate_threshold_steps", 0))
                clim_arr = res_core.pop("clim", None)
                hi_arr = res_core.pop("thresh_high", None)
                lo_arr = res_core.pop("thresh_low", None)
                nv_arr = res_core.pop("n_valid", None)
                trend_arr = res_core.pop("trend", None)
                sink.record_tile(
                    tile,
                    active_local,
                    cal_det,
                    raw_events=res_core.pop("events"),
                    tile_summary=res_core.pop("tile_summary", None),
                    clim=clim_arr,
                    thresh_high=hi_arr,
                    thresh_low=lo_arr,
                    n_valid=nv_arr,
                    intensity_ts=res_core.pop("intensity_ts", None),
                    intensity_high_ts=res_core.pop("intensity_high_ts", None),
                    intensity_low_ts=res_core.pop("intensity_low_ts", None),
                    daily_category_ts=res_core.pop("daily_category_ts", None),
                    event_category_ts=res_core.pop("event_category_ts", None),
                    trend=trend_arr,
                )
                if clim_writer is not None:
                    clim_writer.record_tile(
                        tile,
                        active_local,
                        clim=clim_arr,
                        thresh_high=hi_arr,
                        thresh_low=lo_arr,
                        n_valid=nv_arr,
                        trend=trend_arr,
                    )
                del clim_arr, hi_arr, lo_arr, nv_arr, trend_arr
            del res_core
            write_sec += time_mod.perf_counter() - tw0

            now = time_mod.perf_counter()
            if tile_i == 1 or tile_i == n_tiles or (now - last_log_t) >= 1.0:
                elapsed_loop = now - t_loop_start
                eta = (elapsed_loop / tile_i) * (n_tiles - tile_i) if tile_i < n_tiles else 0.0
                _emit_progress(
                    f"[marine_extremes] tile {tile_i}/{n_tiles} ({100.0 * tile_i / n_tiles:.1f}%) "
                    f"elapsed={now - t_total_start:.2f}s eta={eta:.2f}s "
                    f"io={io_sec:.2f}s prep={prep_sec:.2f}s compute={compute_sec:.2f}s write={write_sec:.2f}s"
                )
                last_log_t = now

        if crossed_steps > 0:
            metadata["crossed_threshold_steps"] = crossed_steps
            warnings.warn(
                f"Suppressed exceedance on {crossed_steps} pixel-step(s) where thresh_high < thresh_low.",
                UserWarning,
                stacklevel=2,
            )
        if degenerate_steps > 0:
            metadata["degenerate_threshold_steps"] = degenerate_steps

        tw_fin = time_mod.perf_counter()
        if clim_writer is not None:
            clim_writer.finalize()
            clim_writer = None
        write_sec += time_mod.perf_counter() - tw_fin

        timing_breakdown: dict[str, Any] = {
            "io_strategy": active_io_strategy,
            "n_tiles": n_tiles,
            "preread_sec": round(preread_sec, 4),
            "io_sec": round(io_sec, 4),
            "prep_sec": round(prep_sec, 4),
            "compute_sec": round(compute_sec, 4),
            "write_sec": round(write_sec, 4),
            "total_sec": round(time_mod.perf_counter() - t_total_start, 4),
        }
        metadata["timing_breakdown"] = timing_breakdown

        tw_sink = time_mod.perf_counter()
        result = sink.finalize(cal_det)
        write_sec += time_mod.perf_counter() - tw_sink
        total_sec = time_mod.perf_counter() - t_total_start
        timing_breakdown["write_sec"] = round(write_sec, 4)
        timing_breakdown["total_sec"] = round(total_sec, 4)
        result.metadata["timing_breakdown"] = dict(timing_breakdown)
        if crossed_steps > 0:
            result.metadata["crossed_threshold_steps"] = crossed_steps
        if degenerate_steps > 0:
            result.metadata["degenerate_threshold_steps"] = degenerate_steps
        sink = None
        _emit_progress(
            f"[marine_extremes] done total={total_sec:.2f}s "
            f"(preread={preread_sec:.2f}s io={io_sec:.2f}s prep={prep_sec:.2f}s compute={compute_sec:.2f}s write={write_sec:.2f}s)"
        )
        return result
    finally:
        if clim_writer is not None:
            clim_writer.close()
        if sink is not None:
            sink.close()
        if prepared is not None:
            prepared.close()
        opened.close()
