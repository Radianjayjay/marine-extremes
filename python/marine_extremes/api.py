"""High-level public API for ``marine-extremes``: ``compute_climatology`` and ``detect``."""

from __future__ import annotations

import dataclasses
import json
import logging
import math
import sys
import time as time_mod
from collections.abc import Sequence
from contextlib import ExitStack
from pathlib import Path
from typing import Any, Literal

import numpy as np
import xarray as xr

from marine_extremes import _core, geography
from marine_extremes.baselines import (
    BaselineSpec,
    ClimSideWriter,
    ExternalClimatology,
    FixedBaseline,
    FixedThreshold,
    MovingBaseline,
    RunContext,
    _check_reference_calendar,
    normalize_baseline,
    prepare_baseline,
    reference_calendar,
    reference_dtype,
    run_climatology_only,
)
from marine_extremes.calendar import effective_feb29_mode, encode_time_axis
from marine_extremes.cf import check_temperature_units, warn_if_units_mismatch
from marine_extremes.compat import CompatProfile, _normalize_event_mode, _resolve_float_dtype, resolve_compat
from marine_extremes.execution import (
    _TileLayout,
    available_spool_root,
    choose_io_strategy,
    float32_spool_hint,
    prepare_output,
    run_tiles,
    warn_if_network_spool,
)
from marine_extremes.io import (
    GRID_CAPABLE_FORMATS,
    MatLayout,
    OutFormat,
    align_out_suffix,
    create_result_sink,
    resolve_out_format,
)
from marine_extremes.io.common import (
    _cleanup_path,
    _output_lock,
    _StageLock,
    _staging_path,
    publish_staged_outputs,
    validate_save_target,
)
from marine_extremes.masking import (
    LazyMask,
    _check_selected_coords,
    attach_lazy_mask_spec,
    get_lazy_mask_spec,
    normalize_mask,
)
from marine_extremes.parameters import (
    _detection_params,
    _experiment_metadata,
    _normalize_threshold_method,
    _output_metadata,
    _resolve_freq_defaults,
    _thresholds,
    _validate_common_params,
)
from marine_extremes.result import DetectResult
from marine_extremes.runtime import configure_runtime_threads, parse_memory_limit, resolve_spool_root
from marine_extremes.sharding import (
    ShardBounds,
    ShardSpec,
    compute_shard_config_hash,
    compute_shard_spatial_bounds,
    parse_shard,
    shard_metadata_dict,
    shard_output_path,
    zarr_region_events_path,
)
from marine_extremes.spool import SpoolHandle, TileSpoolStore, check_spool_disk_space
from marine_extremes.spool_cache import cache_identity, input_identity
from marine_extremes.streaming import (
    OpenedInput,
    _apply_region,
    _collect_source_paths,
    _paths_overlap,
    detection_input_paths,
    estimate_max_tile_pixels,
    iter_shard_tiles,
    iter_spatial_tiles,
    open_data_input,
    preread_time_batched,
    resolve_region_dim,
    resolve_working_dtype,
    validate_output_path,
)

CATEGORY_MISSING: int = int(_core.CATEGORY_MISSING)
_logger = logging.getLogger("marine_extremes")
_IO_STRATEGIES: frozenset[str] = frozenset({"auto", "tile", "preread", "transpose_spool"})

_OPEN_SPOOL_STRIP_MAX_BYTES = 1 * 1024**3

def _coords_match_1d(a: np.ndarray, b: np.ndarray) -> bool:
    if a.shape != b.shape:
        return False
    if np.issubdtype(a.dtype, np.floating) and np.issubdtype(b.dtype, np.floating):
        return bool(np.allclose(a, b, rtol=1e-6, atol=1e-5, equal_nan=True))
    return bool(np.array_equal(a, b))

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
        if ref_coord is not None and outer_dim in arr.coords and arr.coords[outer_dim].dims == (outer_dim,):
            m_coord = np.asarray(arr.coords[outer_dim].values)
            if m_coord.shape == ref_coord.shape and m_coord.size > 1:
                if _coords_match_1d(m_coord, ref_coord):
                    return arr.isel({outer_dim: outer_sl})
                if _coords_match_1d(m_coord[::-1], ref_coord):
                    n = int(ref_coord.size)
                    return arr.isel({outer_dim: slice(n - int(outer_sl.stop), n - int(outer_sl.start))})
                try:
                    return arr.sel({outer_dim: ref_coord[outer_sl]})
                except KeyError:
                    pass
        return arr.isel({outer_dim: outer_sl})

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

def _input_shard(data: Any, shard: ShardSpec | None) -> ShardSpec | None:
    if isinstance(data, SpoolHandle) and data.shard_bounds is not None:
        actual = data.shard_bounds.shard
        if shard is not None and shard != actual:
            raise ValueError(f"SpoolHandle was opened for shard {actual}, cannot run with conflicting shard {shard}.")
        return actual
    return shard

def _partition_input(opened: OpenedInput, data: Any, shard: ShardSpec | None, mask: Any) -> tuple[ShardBounds | None, Any]:
    """Apply the same partition to raw data, cached data and standalone climatology."""
    if shard is None:
        return None, mask
    if isinstance(data, SpoolHandle) and data.shard_bounds is not None:
        return data.shard_bounds, mask  # Already sliced by open_spool.
    bounds = compute_shard_spatial_bounds(
        opened.spatial_shape, shard, allow_outer_split=(opened.spool is None or opened.spool.cache_path is not None)
    )
    if not bounds.is_outer_aligned:
        return bounds, mask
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
    opened.slice_outer(outer_sl)
    return bounds, mask

def _validate_cache_dir(root: Path, paths: list[Path]) -> None:
    if any(root.resolve().is_relative_to(path.resolve()) for path in paths):
        raise ValueError("cache_dir must not be inside a source dataset")

def _region_squeeze(opened, region, squeeze):
    """Translate named region keys to this input's dimensions before dropping axes."""
    if not squeeze or squeeze is True:
        return squeeze
    names = (squeeze,) if isinstance(squeeze, str) else squeeze
    return tuple(
        resolve_region_dim(opened.da, d, time_dim=opened.time_dim) if d in region else d
        for d in names
    )


def open_spool(
    data: Any, *, var: str | None = None, time: Any | None = None, time_dim: str | None = "auto",
    squeeze_singleton: bool | str | Sequence[str] = False, mask: xr.DataArray | np.ndarray | LazyMask | None = None,
    align_time: Literal["exact", "date"] = "exact", region: dict[str, list[float]] | None = None,
    working_dtype: Literal["auto", "float32", "float64"] = "float32", memory_limit: str | int = "auto",
    spool_dir: str | Path | None = None, cache_dir: str | Path | None = None, progress: bool = False,
    shard: str | tuple[int, int] | ShardSpec | None = None,
) -> SpoolHandle:
    """Read and mask ``data`` once into a reusable on-disk transpose spool for multi-baseline runs (context manager)."""
    if cache_dir is not None and spool_dir is not None:
        raise ValueError("Use either cache_dir or spool_dir")
    if isinstance(data, SpoolHandle):
        raise TypeError("data is already a SpoolHandle.")
    configure_runtime_threads()
    shard_spec = parse_shard(shard)
    source_paths = _collect_source_paths(data)
    if mask is not None:
        source_paths.extend(_collect_source_paths(mask))
    mem_bytes = parse_memory_limit(memory_limit)
    opened = open_data_input(
        data, var=var, time=time, time_dim=time_dim,
        squeeze_singleton=False if region is not None else squeeze_singleton,
    )
    spool: TileSpoolStore | None = None
    try:
        input_hash = input_identity(opened, data, mask, align_time, region, working_dtype="auto")
        if region is not None:
            squeeze_singleton = _region_squeeze(opened, region, squeeze_singleton)
            mask = _apply_region(opened, region, mask, squeeze_singleton)
        full_spatial_coords = dict(opened.spatial_coords) if shard_spec is not None else None
        shard_bounds, mask = _partition_input(opened, data, shard_spec, mask)
        opened.mask = normalize_mask(
            mask, opened, squeeze_singleton=squeeze_singleton, mem_bytes=mem_bytes, align_time=align_time
        )
        tile_dtype = resolve_working_dtype(opened.da, working_dtype)
        n_time_full = int(opened.da.sizes[opened.time_dim])
        total_pixels = int(math.prod(opened.spatial_shape)) if opened.spatial_shape else 1
        is_flat_shard = shard_bounds is not None and not shard_bounds.is_outer_aligned
        spooled_pixels = shard_bounds.n_pixels if is_flat_shard else total_pixels
        arr_mem_bytes = spooled_pixels * n_time_full * tile_dtype.itemsize

        if cache_dir is not None:
            spool_root = Path(cache_dir)
            _validate_cache_dir(spool_root, source_paths)
        else:
            spool_root, is_net, fs_type = resolve_spool_root(spool_dir, None, arr_mem_bytes)
            ok, req_b, free_b = check_spool_disk_space(spool_root, arr_mem_bytes)
            if not ok:
                raise OSError(f"Insufficient free disk space in '{spool_root}' for open_spool: need ~{req_b / (1024**2):.1f} MiB, available {free_b / (1024**2):.1f} MiB.")
            warn_if_network_spool(spool_root, is_net, fs_type)

        max_tile = estimate_max_tile_pixels(
            mem_bytes, n_time_full, n_time_full, return_clim=False, return_intensity_ts=False,
            return_daily_category_ts=False, return_event_category_ts=False,
            input_itemsize=tile_dtype.itemsize, n_input_time=n_time_full,
        )
        # Balance fewer sequential extents on HDD/NFS against bounded per-strip read RAM.
        strip_bytes_cap = min(_OPEN_SPOOL_STRIP_MAX_BYTES, max(64 * 1024**2, mem_bytes // 12))
        strip_cap = max(1, strip_bytes_cap // max(1, n_time_full * tile_dtype.itemsize))
        tile_cap = min(max_tile, strip_cap)
        if is_flat_shard:
            assert shard_bounds is not None
            tiles = list(iter_shard_tiles(opened.spatial_dims, opened.spatial_shape, tile_cap, shard_bounds.flat_start, shard_bounds.flat_end))
        else:
            tiles = list(iter_spatial_tiles(opened.spatial_dims, opened.spatial_shape, tile_cap))

        def _emit_spool(msg: str) -> None:
            _logger.info(msg)
            if progress:
                print(msg, file=sys.stderr, flush=True)

        t0 = time_mod.perf_counter()
        spool = TileSpoolStore(
            opened, tiles, tile_dtype, mem_bytes, spool_root, progress_cb=_emit_spool,
            cache_key=(lambda: cache_identity(opened, data, tile_dtype, region, shard_spec)) if cache_dir is not None else None,
        )
        if spool.cache_path is not None:
            source_paths.append(spool.cache_path)
        preread_sec = time_mod.perf_counter() - t0

        # Materialize lightweight 1D coords and zero-byte broadcast shell so input files close immediately.
        meta_dims = (*opened.spatial_dims, opened.time_dim)
        meta_shape = (*opened.spatial_shape, n_time_full)
        meta_coords = geography.named_coords(geography.geographic_coords(opened.da, opened.spatial_dims), opened.spatial_dims)
        meta_coords.update({d: c.variable.compute() for d, c in opened.da.coords.items() if c.ndim == 0})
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
            np.broadcast_to(np.zeros((), dtype=tile_dtype), meta_shape), dims=meta_dims, coords=meta_coords,
            name=opened.da.name, attrs=dict(opened.da.attrs),
        )
        handle = SpoolHandle(
            da_meta=da_meta, time_dim=opened.time_dim, spatial_dims=opened.spatial_dims, spatial_shape=opened.spatial_shape,
            spatial_coords={k: np.asarray(v) for k, v in opened.spatial_coords.items()}, tile_dtype=tile_dtype,
            spool=spool, n_bytes=arr_mem_bytes, preread_sec=preread_sec, input_hash=input_hash,
            source_dtype=opened.da.dtype, source_paths=source_paths,
            forced_float32=tile_dtype == np.float32 and resolve_working_dtype(opened.da, "auto") != np.float32,
            shard_bounds=shard_bounds,
            full_spatial_coords=full_spatial_coords, spatial_selection=opened.spatial_selection(),
            original_grid=opened.original_grid,
            region_axes=opened.region_axes, region_squeeze=opened.region_squeeze,
            squeezed_coords=opened.squeezed_coords,
        )
        spool = None
        return handle
    except BaseException:
        if spool is not None:
            spool.close()
        raise
    finally:
        opened.close()

def _open_and_prepare_input(
    data: Any, *, var: str | None, time: Any, time_dim: str | None, squeeze_singleton: bool | str | Sequence[str],
    mask: Any, align_time: Literal["exact", "date"], working_dtype: Literal["auto", "float32", "float64"],
    mem_bytes: int, shard_spec: ShardSpec | None, region: dict[str, list[float]] | None = None,
    compute_hash: bool = False, include_zarr_chunks: bool = True, lower_bound: float | None = None, warn_units: bool = False,
) -> tuple[OpenedInput, str | None, ShardBounds | None, np.dtype, dict[str, np.ndarray]]:
    opened = open_data_input(
        data, var=var, time=time, time_dim=time_dim,
        squeeze_singleton=False if region is not None else squeeze_singleton,
    )
    try:
        input_hash = (
            input_identity(opened, data, mask, align_time, region, working_dtype=working_dtype,
                           include_zarr_chunks=include_zarr_chunks)
            if compute_hash
            else None
        )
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
            squeeze_singleton = _region_squeeze(opened, region, squeeze_singleton)
            mask = _apply_region(opened, region, mask, squeeze_singleton)
        full_spatial_coords = dict(opened.spatial_coords)
        if isinstance(data, SpoolHandle) and data.full_spatial_coords is not None:
            full_spatial_coords = data.full_spatial_coords
        shard_spec = _input_shard(data, shard_spec)
        shard_bounds, mask = _partition_input(opened, data, shard_spec, mask)
        opened.mask = normalize_mask(
            mask, opened, squeeze_singleton=squeeze_singleton, mem_bytes=mem_bytes, align_time=align_time
        )
        if warn_units:
            warn_if_units_mismatch(opened.da, lower_bound, stacklevel=4)
        tile_dtype = resolve_working_dtype(opened.da, working_dtype)
        return opened, input_hash, shard_bounds, tile_dtype, full_spatial_coords
    except BaseException:
        opened.close()
        raise

def _shard_config_hash(experiment_hash: str, **fields: Any) -> str:
    return compute_shard_config_hash({"experiment_hash": experiment_hash, **fields})

def compute_climatology(
    data: Any, *, var: str | None = None, time: Any | None = None, time_dim: str | None = "auto",
    squeeze_singleton: bool | str | Sequence[str] = False, baseline: BaselineSpec | tuple[Any, Any] | None = None,
    pctile_high: float | None = 0.90, pctile_low: float | None = 0.10,
    threshold_method: Literal["percentile", "std"] = "percentile", std_high: float | None = 1.0,
    std_low: float | None = 1.0, freq: Literal["daily", "monthly"] = "daily", window_half_width: int | None = None,
    smooth_width: int | None = None, min_valid_fraction: float = 0.0, min_valid_count: int = 0,
    region: dict[str, list[float]] | None = None,
    return_valid_count: bool = False, mask: xr.DataArray | np.ndarray | LazyMask | None = None,
    align_time: Literal["exact", "date"] = "exact", compat: str | CompatProfile = "standard",
    calendar: str | None = None, working_dtype: Literal["auto", "float32", "float64"] = "float32",
    memory_limit: str | int = "auto", shard: str | tuple[int, int] | ShardSpec | None = None,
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
    _validate_common_params(min_valid_fraction=min_valid_fraction, min_valid_count=min_valid_count, window_half_width=w_half, smooth_width=sm_w)
    thresholds = _thresholds("both", tm, pctile_high, pctile_low, std_high, std_low)
    key = "std" if tm == "std" else "pctile"
    p_hi, p_lo = thresholds[key + "_high"], thresholds[key + "_low"]
    mem_bytes = parse_memory_limit(memory_limit)

    use_clim = isinstance(base, (FixedBaseline, MovingBaseline)) and base.clim_data is not None
    opened, input_hash, shard_bounds, tile_dtype, _ = _open_and_prepare_input(
        base.clim_data if use_clim else data, var=(base.clim_var or var) if use_clim else var,
        time=base.clim_time if use_clim else time, time_dim=time_dim, squeeze_singleton=squeeze_singleton,
        mask=mask, align_time=align_time, working_dtype=working_dtype, mem_bytes=mem_bytes, shard_spec=shard_spec,
        compute_hash=True, region=region,
    )
    try:
        target_cal = None
        if use_clim and data is not None and data is not base.clim_data:
            cal = reference_calendar(opened, freq, calendar)
            target, *_ = _open_and_prepare_input(
                data, var=var, time=time, time_dim=time_dim, squeeze_singleton=squeeze_singleton,
                mask=None, align_time=align_time, working_dtype=working_dtype, mem_bytes=mem_bytes,
                shard_spec=shard_spec, region=region,
            )
            try:
                check_temperature_units(target.da, opened.da)
                _check_selected_coords(target, opened.da, "Baseline", opened.squeezed_coords)
                target_cal = encode_time_axis(target.da[target.time_dim], freq=freq, calendar=calendar)
                _check_reference_calendar(target_cal, cal.calendar)
                if working_dtype == "auto":
                    tile_dtype = reference_dtype(tile_dtype, target.da, opened.da)
            finally:
                target.close()
        else:
            cal = encode_time_axis(opened.da.coords[opened.time_dim], freq=freq, calendar=calendar)
        ds_out = run_climatology_only(
            base, opened, tile_dtype=tile_dtype, cal=cal, prof=prof, p_hi=p_hi, p_lo=p_lo, threshold_method=tm,
            w_half=w_half, sm_w=sm_w, min_valid_fraction=min_valid_fraction, min_valid_count=int(min_valid_count),
            return_valid_count=bool(return_valid_count), freq=freq, mem_bytes=mem_bytes,
            flat_range=shard_bounds.flat_filter if shard_bounds else None,
            cal_target=target_cal,
        )
        science = _experiment_metadata(
            {"freq": freq, "compat_profile": repr(prof), "threshold_method": tm, **thresholds,
             "decode_policy": opened.decode_policy,
             "window_half_width": w_half, "smooth_width": sm_w, "min_valid_fraction": float(min_valid_fraction),
             "min_valid_count": int(min_valid_count)}, base, input_hash, cal, tile_dtype,
            var=var, time_dim=time_dim,
        )
        ds_out.attrs.update(science, decoded_dtype=opened.decoded_dtype, clim_dtype="float64")
        ds_out.attrs["input_period"] = json.dumps(ds_out.attrs.pop("detect_period"))
        ds_out.attrs["variable"] = opened.da.name or var or "value"
        if shard_bounds is not None:
            cfg_hash = _shard_config_hash(
                science["experiment_hash"], return_valid_count=bool(return_valid_count),
                spatial_dims=opened.spatial_dims, full_spatial_shape=shard_bounds.full_spatial_shape,
            )
            for mk, mv in shard_metadata_dict(shard_bounds, opened.spatial_dims, cfg_hash).items():
                if mv is not None:
                    ds_out.attrs[mk] = mv if isinstance(mv, (str, int, float, bool)) else json.dumps(mv)
        geo = geography.geographic_coords(opened.da, opened.spatial_dims)
        return ds_out.assign_coords(geography.named_coords(geo, opened.spatial_dims))
    finally:
        opened.close()

def detect(
    data: Any, *, var: str | None = None, time: Any | None = None, time_dim: str | None = "auto",
    squeeze_singleton: bool | str | Sequence[str] = False, event: str = "high",
    baseline: BaselineSpec | tuple[Any, Any] | None = None, detect_period: tuple[Any | None, Any | None] | None = None,
    pctile_high: float | None = 0.90, pctile_low: float | None = 0.10,
    threshold_method: Literal["percentile", "std"] = "percentile", std_high: float | None = 1.0,
    std_low: float | None = 1.0, freq: Literal["daily", "monthly"] = "daily", window_half_width: int | None = None,
    smooth_width: int | None = None, min_duration: int | None = None, max_gap: int | None = None,
    max_pad_length: int = 0, min_valid_fraction: float = 0.0, min_valid_count: int = 0,
    lower_bound: float | None = None, bound_policy: Literal["flag", "mask", "floor"] = "flag",
    mask: xr.DataArray | np.ndarray | LazyMask | None = None, align_time: Literal["exact", "date"] = "exact",
    region: dict[str, list[float]] | None = None, compat: str | CompatProfile = "standard",
    calendar: str | None = None, return_clim: bool = True, return_valid_count: bool = False,
    return_intensity_ts: bool = True, return_daily_category_ts: bool = True,
    return_event_category_ts: bool = False, return_diagnostics: bool = False,
    working_dtype: Literal["auto", "float32", "float64"] = "float32",
    clim_dtype: Literal["float64", "float32"] = "float64", intensity_dtype: Literal["float64", "float32"] = "float64",
    events_dtype: Literal["float64", "float32"] = "float64", memory_limit: str | int = "auto",
    out: str | Path | None = None, out_format: OutFormat | str | None = None, mat_layout: MatLayout | str = "v73",
    clim_out: str | Path | None = None, progress: bool = False,
    io_strategy: Literal["auto", "tile", "preread", "transpose_spool"] = "auto",
    spool_dir: str | Path | None = None, cache_dir: str | Path | None = None,
    shard: str | tuple[int, int] | ShardSpec | None = None, zarr_region: bool = False,
    provenance: Literal["full", "minimal", "off"] = "full", resume: bool = False,
    output_layout: str = "single", lat_chunk_size: int | None = None,
) -> DetectResult:
    """Detect marine heatwaves, marine cold spells, or general marine extremes across 1D-4D data."""
    t_total_start = time_mod.perf_counter()
    configure_runtime_threads()
    shard_spec = _input_shard(data, parse_shard(shard))
    if zarr_region and shard_spec is None:
        raise ValueError("zarr_region=True requires shard=... (e.g. shard='auto' or shard='0/16').")
    ev_mode = _normalize_event_mode(event)
    base = normalize_baseline(baseline)
    if provenance not in ("full", "minimal", "off"):
        raise ValueError("provenance must be 'full', 'minimal', or 'off'.")
    if resume and (shard_spec is None or out is None):
        raise ValueError("resume=True requires both shard=... and a sharded out=... target.")
    if provenance == "off" and (shard_spec is not None or zarr_region or resume):
        raise ValueError("Sharded/resumed detection requires experiment provenance; use provenance='full' or 'minimal'.")
    prof = resolve_compat(compat)
    if cache_dir is not None:
        if isinstance(data, SpoolHandle) or spool_dir is not None or io_strategy not in ("auto", "transpose_spool"):
            raise ValueError("cache_dir requires raw input, no spool_dir and io_strategy='auto' or 'transpose_spool'")
        _validate_cache_dir(Path(cache_dir), _collect_source_paths(data) + _collect_source_paths(mask))
    if io_strategy not in _IO_STRATEGIES:
        raise ValueError(f"io_strategy must be one of {sorted(_IO_STRATEGIES)}, got {io_strategy!r}.")
    if isinstance(base, (FixedThreshold, ExternalClimatology)):
        if clim_out is not None:
            raise ValueError("clim_out requires a climatology-producing baseline (FixedBaseline, DetrendedBaseline, or MovingBaseline).")
        if return_valid_count:
            raise ValueError("return_valid_count=True requires a climatology-producing baseline (FixedBaseline, DetrendedBaseline, or MovingBaseline).")
    out_path = Path(out) if out is not None else None
    clim_out_path = Path(clim_out) if clim_out is not None else None

    input_paths: list[Path] = []
    if out_path is not None or clim_out_path is not None:
        input_paths = detection_input_paths(data, mask, base)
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
            raise ValueError(f"clim_out must end with .nc, .nc4, .cdf, or .zarr, got '{clim_out_path}'.")
        if shard_spec is not None:
            clim_out_path = shard_output_path(clim_out_path, shard_spec)
        validate_output_path(clim_out_path, input_paths)
        if out_path is not None and _paths_overlap(clim_out_path, out_path):
            raise ValueError(f"clim_out '{clim_out_path}' must not overlap primary output path '{out_path}'.")
    writes_grids = (resolved_fmt in GRID_CAPABLE_FORMATS) if resolved_fmt is not None else True

    if return_diagnostics and (not writes_grids or resolved_fmt == "mat_detectc"):
        raise ValueError("return_diagnostics requires in-memory, NetCDF, Zarr, NPZ or MATLAB v7.3 grid output.")
    params = _detection_params(
        freq, ev_mode, compat=prof, threshold_method=threshold_method, pctile_high=pctile_high,
        pctile_low=pctile_low, std_high=std_high, std_low=std_low, window_half_width=window_half_width,
        smooth_width=smooth_width, min_duration=min_duration, max_gap=max_gap, max_pad_length=max_pad_length,
        min_valid_fraction=min_valid_fraction, min_valid_count=min_valid_count,
        lower_bound=lower_bound, bound_policy=bound_policy,
    )
    w_half, sm_w = params["window_half_width"], params["smooth_width"]
    min_dur, mgap = params["min_duration"], params["max_gap"]
    tm = params["threshold_method"]
    key = "std" if tm == "std" else "pctile"
    p_hi = params.get(key + "_high", float("nan"))
    p_lo = params.get(key + "_low", float("nan"))
    mem_bytes = parse_memory_limit(memory_limit)
    clim_out_dtype = _resolve_float_dtype(clim_dtype, "clim_dtype")
    int_out_dtype = _resolve_float_dtype(intensity_dtype, "intensity_dtype")
    ev_out_dtype = _resolve_float_dtype(events_dtype, "events_dtype")

    opened, input_hash, shard_bounds, tile_dtype, full_spatial_coords = _open_and_prepare_input(
        data, var=var, time=time, time_dim=time_dim, squeeze_singleton=squeeze_singleton, mask=mask,
        align_time=align_time, region=region, working_dtype=working_dtype, mem_bytes=mem_bytes, shard_spec=shard_spec,
        include_zarr_chunks=provenance == "full",
        compute_hash=provenance == "full" or (provenance == "minimal" and shard_spec is not None),
        lower_bound=lower_bound, warn_units=True,
    )
    prepared = None
    sink = None
    clim_writer: ClimSideWriter | None = None
    staged_pairs: list[tuple[Path, Path]] = []
    region_resources = ExitStack()
    try:
        full_spatial_shape = shard_bounds.full_spatial_shape if shard_bounds else opened.spatial_shape
        shard_flat_filter = shard_bounds.flat_filter if shard_bounds else None
        shard_outer_slice = None
        if shard_bounds and shard_bounds.is_outer_aligned:
            shard_outer_slice = (opened.spatial_dims[0], slice(shard_bounds.outer_start, shard_bounds.outer_end))

        if zarr_region:
            assert shard_bounds is not None
            if not shard_bounds.is_outer_aligned or shard_bounds.outer_start is None:
                raise ValueError("zarr_region=True requires outer-dimension aligned sharding (outer spatial dimension >= shard count).")

        cal_full = encode_time_axis(opened.da.coords[opened.time_dim], freq=freq, calendar=calendar)
        det_start, det_end = detect_period if detect_period is not None else (None, None)
        det_slice = cal_full.extract_period_slice(det_start, det_end)
        cal_det = cal_full.slice(det_slice)

        eff_return_clim = return_clim and writes_grids
        eff_return_n_valid = bool(return_valid_count) and (writes_grids or clim_out_path is not None)
        eff_return_int = return_intensity_ts and writes_grids
        n_int_arrays = 3 if (eff_return_int and ev_mode == "both") else (1 if eff_return_int else 0)
        eff_return_dcat = return_daily_category_ts and writes_grids
        eff_return_ecat = return_event_category_ts and writes_grids

        ctx = RunContext(
            opened=opened, cal_full=cal_full, cal_det=cal_det, det_slice=det_slice, tile_dtype=tile_dtype,
            prof=prof, feb29=effective_feb29_mode(cal_full, prof.feb29_mode), freq=freq, calendar=calendar,
            var=var, time_dim=time_dim, squeeze_singleton=squeeze_singleton, ev_mode=ev_mode, event_raw=event,
            p_hi=p_hi, p_lo=p_lo, threshold_method=tm, w_half=w_half, sm_w=sm_w, min_dur=min_dur, mgap=mgap,
            max_pad_length=int(max_pad_length), min_valid_fraction=float(min_valid_fraction),
            min_valid_count=int(min_valid_count), lower_bound=lower_bound, bound_policy=bound_policy,
            eff_return_clim=eff_return_clim, eff_return_int=eff_return_int, eff_return_dcat=eff_return_dcat,
            eff_return_ecat=eff_return_ecat, return_diagnostics=return_diagnostics, writes_grids=writes_grids,
            eff_return_n_valid=eff_return_n_valid, has_clim_out=clim_out_path is not None,
            full_spatial_coords=full_spatial_coords, auto_dtype=working_dtype == "auto",
            shard_outer_slice=shard_outer_slice, full_spatial_shape=full_spatial_shape, shard_bounds=shard_bounds,
            memory_limit=mem_bytes,
        )
        from marine_extremes.io.layout import output_parts

        parts = output_parts(output_layout, lat_chunk_size, out_path, resolved_fmt, shard_spec, ctx,
                             input_paths + ([clim_out_path] if clim_out_path else []))
        # 1. Compile baseline execution plan once for all spatial tiles.
        prepared = prepare_baseline(base, ctx)
        mem_bytes -= prepared.schedule_bytes
        # Region manifests fingerprint the target dtype and the reference separately.
        # Workers must use that same identity, then report and budget the joint precision.
        identity_dtype = tile_dtype if zarr_region else prepared.ctx.tile_dtype
        if isinstance(data, SpoolHandle) and working_dtype == "auto":
            input_hash = input_identity(
                opened, data, mask, align_time, region,
                working_dtype=working_dtype, effective_dtype=identity_dtype,
            )
        tile_dtype = prepared.ctx.tile_dtype
        science = _experiment_metadata(
            params, base, input_hash, cal_det, identity_dtype,
            var=var, time_dim=time_dim, include_zarr_chunks=provenance == "full",
        )
        science.update(
            working_dtype=str(tile_dtype),
            decode_policy=opened.decode_policy,
            provenance_mode=provenance,
            hash_algorithm="sha256",
            **prepared.science_attrs,
        )
        if provenance == "minimal":
            science.setdefault("experiment_hash", None)
            science.update(input_hash=None, baseline_hash=None)
            if science.get("experiment_hash") is not None:
                science["hash_skipped_reason"] = (
                    "provenance='minimal': input_hash and baseline_hash omitted "
                    "(derived transiently for shard experiment_hash)"
                )
            else:
                science["hash_skipped_reason"] = "provenance='minimal': input and baseline hashes were not computed"
        elif provenance == "off":
            science.update(input_hash=None, baseline_hash=None, experiment_hash=None)
            science["hash_skipped_reason"] = "provenance='off': provenance hashing was disabled"

        if out_path is not None:
            companion = zarr_region_events_path(out_path, shard_spec) if zarr_region else None
            validate_save_target(
                out_path,
                fmt=resolved_fmt,
                protected_paths=input_paths,
                companion_paths=() if companion is None else (companion,),
                allow_region_store=zarr_region,
            )
        if clim_out_path is not None:
            validate_save_target(clim_out_path, protected_paths=input_paths)

        metadata: dict[str, Any] = {
            **science,
            **geography.pack_coord_roles(geography.coord_roles_from_da(opened.da, opened.spatial_dims)),
            **_output_metadata(
                opened, var, base, cal_det, clim_out_dtype, int_out_dtype, ev_out_dtype, return_diagnostics,
            ),
        }
        if resolved_fmt is not None:
            metadata["out_format"] = resolved_fmt
        if clim_out_path is not None:
            metadata["clim_out"] = str(clim_out_path)
            # Region writers use clim_out as the publication target until their Parquet footer is written.
            if shard_bounds is not None and out_path is not None and not zarr_region:
                from marine_extremes.sharding.validation import _record_clim_path

                _record_clim_path(metadata, out_path, clim_out_path)

        if shard_bounds is not None:
            cfg_hash = _shard_config_hash(
                metadata["experiment_hash"],
                clim_dtype=str(clim_out_dtype),
                intensity_dtype=str(int_out_dtype),
                events_dtype=str(ev_out_dtype),
                return_clim=bool(return_clim and prepared.produces_clim),
                return_valid_count=bool(return_valid_count),
                return_intensity_ts=bool(return_intensity_ts),
                return_daily_category_ts=bool(return_daily_category_ts),
                return_event_category_ts=bool(return_event_category_ts),
                return_diagnostics=bool(return_diagnostics),
                spatial_dims=opened.spatial_dims,
                full_spatial_shape=full_spatial_shape,
                out_format=resolved_fmt, mat_layout=mat_layout,
                clim_out_format=clim_out_path.suffix.lower() if clim_out_path is not None else None,
            )
            metadata.update(shard_metadata_dict(shard_bounds, opened.spatial_dims, cfg_hash))

        if zarr_region:
            import zarr

            from marine_extremes.io.zarr import region_plan

            region_resources.enter_context(_output_lock(out_path.resolve().with_suffix(".region"), shared=True))
            if not out_path.is_dir():
                raise FileNotFoundError(f"zarr_region=True requires a pre-initialized Zarr store at '{out_path}'.")
            root = zarr.open_group(str(out_path), mode="r")
            region_plan(root)
            metadata["run_id"] = root.attrs["run_id"]

        if resume:
            from marine_extremes.sharding.validation import open_verified_shard

            expected = prepare_output(
                prepared, metadata.copy(), full_spatial_coords, clim_out_dtype, int_out_dtype, ev_out_dtype,
                zarr_region=zarr_region, out_path=out_path, clim_out_path=clim_out_path, input_paths=input_paths,
            )
            resumed = open_verified_shard(
                out_path,
                shard_bounds,
                expected,
                clim_out=clim_out_path,
                zarr_region=zarr_region,
                expect_n_valid=bool(return_valid_count),
                expect_trend=prepared.produces_trend,
            )
            if resumed is not None:
                return resumed

        # 2. Size tiles to stay within memory_limit and choose I/O strategy (tile / preread / transpose_spool).
        moving_n_yrs = (
            int(prepared.moving_years.size)
            if (prepared.moving_years is not None and (prepared.want_clim_out or prepared.want_n_valid_out))
            else 0
        )
        budget_kw: dict[str, Any] = {
            "return_clim": prepared.want_clim_out, "return_valid_count": prepared.want_n_valid_out,
            "return_intensity_ts": eff_return_int, "return_daily_category_ts": eff_return_dcat,
            "return_event_category_ts": eff_return_ecat, "return_diagnostics": return_diagnostics,
            "moving_n_years": moving_n_yrs, "year_len": cal_full.year_len, "input_itemsize": tile_dtype.itemsize,
            "clim_itemsize": clim_out_dtype.itemsize, "intensity_itemsize": int_out_dtype.itemsize,
            "n_intensity_arrays": n_int_arrays, "extra_curves_count": prepared.extra_curves_count,
            "n_input_time": prepared.n_input_eff,
            "min_duration": min_dur, "n_event_dirs": 2 if ev_mode == "both" else 1,
        }

        def _build_tiles(cap: int) -> _TileLayout:
            return _TileLayout(opened, cap, shard_flat_filter)

        max_tile = estimate_max_tile_pixels(mem_bytes, prepared.n_clim_eff, int(cal_det.years.size), **budget_kw)
        tiles = _build_tiles(max_tile)

        from marine_extremes.streaming import _bounding_rows_tile

        read_tile, _, _ = _bounding_rows_tile(opened, shard_flat_filter)
        n_time_full = int(opened.da.sizes[opened.time_dim])
        arr_mem_bytes = read_tile.n_pixels * n_time_full * tile_dtype.itemsize
        spool_bytes = (tiles.stop - tiles.start) * n_time_full * tile_dtype.itemsize
        pre_read_bytes = 0
        preread_sec = 0.0
        active_io_strategy: Literal["tile", "preread", "transpose_spool"] = (
            "transpose_spool" if opened.spool is not None else "tile"
        )

        def _emit_progress(msg: str) -> None:
            _logger.info(msg)
            if progress:
                print(msg, file=sys.stderr, flush=True)

        if cache_dir is not None:
            strategy, reason = "transpose_spool", "persistent cache requested"
        else:
            strategy, reason = choose_io_strategy(
                opened, io_strategy, resolved_fmt, mem_bytes, arr_mem_bytes, tiles
            )
        if strategy == "preread":
            t_pre = time_mod.perf_counter()
            pre_read_bytes = preread_time_batched(opened, tile_dtype, mem_bytes, flat_bounds=shard_flat_filter)
            preread_sec = time_mod.perf_counter() - t_pre
            active_io_strategy = "preread"
            max_tile = estimate_max_tile_pixels(
                mem_bytes - pre_read_bytes,
                prepared.n_clim_eff,
                int(cal_det.years.size),
                **budget_kw,
            )
            tiles = _build_tiles(max_tile)
        elif strategy == "transpose_spool":
            spool_root = Path(cache_dir) if cache_dir is not None else available_spool_root(
                spool_dir,
                out_path,
                spool_bytes,
                io_strategy == "auto",
                len(tiles),
                source_file_count=opened.source_file_count,
                f32_hint=float32_spool_hint(opened, tile_dtype),
            )
            if spool_root is None:
                reason = "spool directory inaccessible or insufficient disk space"
            else:
                t_pre = time_mod.perf_counter()
                opened.spool = TileSpoolStore(
                    opened, tiles, tile_dtype, mem_bytes, spool_root, progress_cb=_emit_progress,
                    cache_key=(lambda: cache_identity(opened, data, tile_dtype, region, shard_spec))
                    if cache_dir is not None else None,
                )
                opened.finish_preload()
                preread_sec = time_mod.perf_counter() - t_pre
                active_io_strategy = "transpose_spool"
                if opened.spool.cache_path is not None:
                    for path in (out_path, clim_out_path):
                        if path and _paths_overlap(path, opened.spool.cache_path):
                            raise ValueError("Output path overlaps persistent cache")
                    input_paths.append(opened.spool.cache_path)

        n_tiles = len(tiles)

        _emit_progress(
            f"[marine_extremes] io_strategy={active_io_strategy} n_tiles={n_tiles} preread={preread_sec:.2f}s reason={reason}"
        )

        metadata["io_reason"] = reason
        if opened.spool is not None and opened.spool.cache_path is not None:
            metadata["cache_hit"] = opened.spool.cache_hit
        spec = prepare_output(
            prepared, metadata, full_spatial_coords, clim_out_dtype, int_out_dtype, ev_out_dtype,
            zarr_region=zarr_region, out_path=out_path, clim_out_path=clim_out_path, input_paths=input_paths,
        )
        paired_publish = out_path is not None and clim_out_path is not None and not zarr_region
        if zarr_region and clim_out_path is not None:
            stage = _staging_path(clim_out_path, spec)
            region_resources.callback(_cleanup_path, stage)
            spec = dataclasses.replace(spec, staged_clim=stage)
        if paired_publish or parts:
            spec = dataclasses.replace(spec, defer_publish=True)
        sink = create_result_sink(out_path, resolved_fmt, spec, mem_bytes=max(mem_bytes - pre_read_bytes, 0))
        if parts:
            import weakref

            combined = sink._staged_path
            scratch_guard = region_resources.enter_context(ExitStack())
            scratch_guard.callback(_cleanup_path, combined)
        elif paired_publish:
            assert sink._staged_path is not None
            staged_pairs.append((sink._staged_path, out_path))
        if clim_out_path is not None:
            clim_write_path = _staging_path(clim_out_path, sink) if paired_publish else (spec.staged_clim or clim_out_path)
            if paired_publish:
                staged_pairs.append((clim_write_path, clim_out_path))
            clim_attrs = {
                k: v for k, v in metadata.items()
                if k not in ("clim_out", "clim_out_base", "out_format", "zarr_region_events_path")
            }
            clim_writer = ClimSideWriter(
                clim_write_path,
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

        io_sec, prep_sec, compute_sec, write_sec = run_tiles(
            prepared, tiles, sink, clim_writer, metadata, t_total_start, _emit_progress
        )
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
        result: DetectResult | None = None
        try:
            result = sink.finalize(cal_det)
            write_sec += time_mod.perf_counter() - tw_sink
            if parts:
                import netCDF4

                from marine_extremes.io.layout import export_parts

                scratch_guard.callback(_StageLock(combined).release)
                export_start = time_mod.perf_counter()
                schema = sink._resolve_empty_schema(cal_det)
                batch_pairs = [(_staging_path(part.path, sink), part) for part in parts]
                staged_pairs.extend((stage, part.path) for stage, part in batch_pairs)
                with netCDF4.Dataset(combined) as source:
                    source.set_auto_maskandscale(False)
                    source.set_auto_chartostring(False)
                    export_parts(source, batch_pairs, spec, schema, output_layout, cal_det)
                for stage, _ in staged_pairs:
                    DetectResult.open(stage).close()
                publish_staged_outputs(staged_pairs, exclusive=(part.path for part in parts))
                result.out_path = None
                result.metadata["output_paths"] = [str(part.path) for part in parts]
                # The returned lazy catalog still reads the complete staging file.
                scratch = scratch_guard.pop_all()
                weakref.finalize(result, scratch.close)
                result._closers.append(scratch)
                write_sec += time_mod.perf_counter() - export_start
            elif staged_pairs:
                # The primary result was opened from its closed staging artifact.
                # Verify the companion independently before replacing either original.
                staged_clim = DetectResult.open(staged_pairs[1][0])
                staged_clim.close()
                reopen_result = resolved_fmt not in ("csv", "csv_entries")
                if reopen_result:
                    # Readers opened for verification must not pin staged paths or
                    # hold HDF5/NetCDF handles across atomic publication.
                    result.close()
                def verify_published_pair() -> None:
                    for published_path in (out_path, clim_out_path):
                        checked = DetectResult.open(published_path)
                        checked.close()

                publish_staged_outputs(staged_pairs, verify=verify_published_pair)
                if reopen_result:
                    result = DetectResult.open(out_path, events_in_memory=False)
                result.out_path = out_path
        except BaseException:
            if result is not None:
                result.close()
            raise
        total_sec = time_mod.perf_counter() - t_total_start
        timing_breakdown["write_sec"] = round(write_sec, 4)
        timing_breakdown["total_sec"] = round(total_sec, 4)
        result.metadata["timing_breakdown"] = dict(timing_breakdown)
        for key in ("crossed_threshold_steps", "degenerate_threshold_steps"):
            if key in metadata:
                result.metadata[key] = metadata[key]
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
        region_resources.close()
        for staged_path, _ in staged_pairs:
            _cleanup_path(staged_path)
        if prepared is not None:
            prepared.close()
        opened.close()
