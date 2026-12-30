"""Initialize and validate disjoint Zarr region writes."""

from __future__ import annotations

import json
import math
import warnings
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

import numpy as np
import xarray as xr

from marine_extremes import geography
from marine_extremes.calendar import format_year
from marine_extremes.catalog import is_str_dtype, to_str_list
from marine_extremes.compat import _normalize_event_mode, _resolve_float_dtype
from marine_extremes.io.common import (
    ALL_GRID_VAR_NAMES,
    DIAGNOSTIC_NAMES,
    OutputSpec,
    _cleanup_path,
    _common_meta_attrs,
    _compute_bounded_chunks,
    _deserialize_spatial_coords,
    _staging_path,
    grid_var_attrs,
    resolve_out_format,
    validate_save_target,
)
from marine_extremes.io.zarr import _create_zarr_grid_shell
from marine_extremes.streaming import (
    _apply_region,
    detection_input_paths,
    open_data_input,
    resolve_working_dtype,
    validate_output_path,
)

from .partition import (
    ShardBounds,
    ShardSpec,
    compute_shard_spatial_bounds,
)
from .validation import _coords_equal


def _largest_bounded_divisor(n: int, cap: int) -> int:
    limit = max(1, min(int(n), int(cap)))
    for d in range(limit, 0, -1):
        if n % d == 0:
            return d
    return 1


def _shard_aligned_zarr_chunks(
    shape: tuple[int, ...],
    itemsize: int,
    outer_gcd: int,
) -> tuple[int, ...]:
    base = list(_compute_bounded_chunks(shape, itemsize))
    if not base:
        return ()
    base[0] = _largest_bounded_divisor(outer_gcd, base[0])
    return tuple(base)


def init_zarr_output(
    data: Any,
    out: str | Path,
    *,
    shard_count: int,
    var: str | None = None,
    time: Any | None = None,
    time_dim: str | None = "auto",
    squeeze_singleton: bool | str | Sequence[str] = False,
    event: str = "high",
    baseline: Any | None = None,
    detect_period: tuple[Any | None, Any | None] | None = None,
    freq: Literal["daily", "monthly"] = "daily",
    region: dict[str, list[float]] | None = None,
    calendar: str | None = None,
    return_clim: bool = True,
    return_valid_count: bool = False,
    return_intensity_ts: bool = True,
    return_daily_category_ts: bool = True,
    return_event_category_ts: bool = False,
    return_diagnostics: bool = False,
    clim_dtype: Literal["float64", "float32"] = "float64",
    intensity_dtype: Literal["float64", "float32"] = "float64",
    events_dtype: Literal["float64", "float32"] = "float64",
    mask: Any = None,
    align_time: str = "exact",
    working_dtype: Literal["auto", "float64", "float32"] = "float32",
    resume: bool = False,
    reinitialize: bool = False,
    **detection_options: Any,
) -> Path:
    """Pre-initialize a full-grid ``.zarr`` store with chunk boundaries strictly aligned to ``shard_count`` shards.

    Each shard launched with ``detect(..., out=out, shard=..., zarr_region=True)`` writes directly into
    its exclusive spatial region without chunk sharing or post-merge copying.
    A coordinator may use resume=True to reuse a matching plan or rotate changed science.
    Use reinitialize=True to change shard count, event or frequency.
    """
    from marine_extremes.baselines import (
        DetrendedBaseline,
        ExternalClimatology,
        FixedThreshold,
        MovingBaseline,
        normalize_baseline,
        resolve_baseline_working_dtype,
    )
    from marine_extremes.calendar import coerce_time_for_zarr, encode_time_axis
    from marine_extremes.parameters import _detection_params, _experiment_metadata, _output_metadata
    from marine_extremes.spool_cache import input_identity

    if isinstance(shard_count, bool) or not isinstance(shard_count, int) or shard_count < 1:
        raise ValueError(f"shard_count must be an integer >= 1, got {shard_count!r}.")

    out_path = Path(out)
    fmt = resolve_out_format(out_path)
    if fmt != "zarr":
        raise ValueError(f"init_zarr_output requires a .zarr output path, got '{out_path}'.")

    ev_mode = _normalize_event_mode(event)
    base = normalize_baseline(baseline)
    validate_output_path(out_path, detection_input_paths(data, mask, base))
    from marine_extremes.sharding.zarr_init import publish_region

    out_path = validate_save_target(out_path, fmt="zarr", overwrite=resume or reinitialize, allow_region_store=True)
    provenance = detection_options.pop("provenance", "full")
    if provenance not in ("full", "minimal"):
        raise ValueError("Sharded detection requires provenance='full' or 'minimal'.")
    params = _detection_params(freq, ev_mode, **detection_options)
    if return_valid_count and isinstance(base, (FixedThreshold, ExternalClimatology)):
        raise ValueError(
            "return_valid_count=True requires a climatology-producing baseline "
            "(FixedBaseline, DetrendedBaseline, or MovingBaseline)."
        )
    clim_out_dtype = _resolve_float_dtype(clim_dtype, "clim_dtype")
    int_out_dtype = _resolve_float_dtype(intensity_dtype, "intensity_dtype")
    ev_out_dtype = _resolve_float_dtype(events_dtype, "events_dtype")

    opened = open_data_input(
        data, var=var, time=time, time_dim=time_dim,
        squeeze_singleton=False if region is not None else squeeze_singleton,
    )
    tmp_path = _staging_path(out_path, object())
    try:
        input_hash = input_identity(opened, data, mask, align_time, region, working_dtype=working_dtype,
                                    include_zarr_chunks=provenance == "full")
        if region is not None:
            from marine_extremes.api import _region_squeeze

            squeeze_singleton = _region_squeeze(opened, region, squeeze_singleton)
            _apply_region(opened, region, None, squeeze_singleton)
        if not opened.spatial_dims or opened.spatial_shape[0] < shard_count:
            raise ValueError(
                f"init_zarr_output requires outer spatial dimension size >= shard_count ({shard_count}); "
                f"got spatial_shape={opened.spatial_shape}."
            )

        cal_full = encode_time_axis(opened.da.coords[opened.time_dim], freq=freq, calendar=calendar)
        det_start, det_end = detect_period if detect_period is not None else (None, None)
        det_slice = cal_full.extract_period_slice(det_start, det_end)
        cal_det = cal_full.slice(det_slice)

        produces_clim = not isinstance(base, (FixedThreshold, ExternalClimatology))
        produces_trend = isinstance(base, DetrendedBaseline)
        moving_years = np.unique(cal_det.years).astype(np.int32) if isinstance(base, MovingBaseline) else None

        primary_write_clim = bool(return_clim) and produces_clim
        primary_write_nv = bool(return_valid_count) and produces_clim
        eff_return_int = bool(return_intensity_ts)
        target_dtype = resolve_working_dtype(opened.da, working_dtype)
        metadata: dict[str, Any] = {
            **_experiment_metadata(params, base, input_hash, cal_det, target_dtype,
                                   var=var, time_dim=time_dim, include_zarr_chunks=provenance == "full"),
            **geography.pack_coord_roles(geography.coord_roles_from_da(opened.da, opened.spatial_dims)),
            **_output_metadata(
                opened, var, base, cal_det, clim_out_dtype, int_out_dtype, ev_out_dtype, return_diagnostics,
            ),
            "out_format": "zarr",
            "zarr_region_init": True,
            "zarr_shard_count": shard_count,
        }
        if provenance == "minimal":
            metadata.update(input_hash=None, baseline_hash=None, provenance_mode=provenance)
        if working_dtype == "auto":
            metadata["working_dtype"] = str(
                resolve_baseline_working_dtype(
                    base,
                    opened.da,
                    target_dtype,
                    auto_dtype=True,
                    var=var,
                    time_dim=time_dim,
                    region=region,
                    squeeze_singleton=squeeze_singleton,
                )
            )
        spec = OutputSpec(
            spatial_dims=opened.spatial_dims,
            spatial_shape=opened.spatial_shape,
            spatial_coords=opened.spatial_coords,
            det_time=cal_det.raw_time,
            time_dim=opened.time_dim,
            year_len=cal_full.year_len,
            moving_years=moving_years,
            write_clim=primary_write_clim,
            write_thresh_high=primary_write_clim and ev_mode in ("high", "both"),
            write_thresh_low=primary_write_clim and ev_mode in ("low", "both"),
            write_n_valid=primary_write_nv,
            clim_dtype=clim_out_dtype,
            write_intensity_ts=eff_return_int,
            write_intensity_high_ts=eff_return_int and ev_mode in ("high", "both"),
            write_intensity_low_ts=eff_return_int and ev_mode in ("low", "both"),
            intensity_dtype=int_out_dtype,
            write_daily_category_ts=bool(return_daily_category_ts),
            write_event_category_ts=bool(return_event_category_ts),
            diagnostic_names=DIAGNOSTIC_NAMES if return_diagnostics else (),
            write_trend=produces_trend,
            write_events=False,
            events_dtype=ev_out_dtype,
            attrs=metadata,
        )
        if not spec.has_grids:
            raise ValueError(
                "init_zarr_output requires at least one grid output variable "
                "(enable return_clim, return_intensity_ts, return_daily_category_ts, return_event_category_ts, or DetrendedBaseline)."
            )

        # Compute GCD of all shard outer-dimension widths so NO two shards ever share a Zarr chunk file.
        all_bounds = [
            compute_shard_spatial_bounds(opened.spatial_shape, ShardSpec(i, shard_count)) for i in range(shard_count)
        ]
        outer_widths = [
            int(b.outer_end) - int(b.outer_start)
            for b in all_bounds
            if b.outer_start is not None and b.outer_end is not None
        ]
        outer_gcd = math.gcd(*outer_widths) if outer_widths else 1
        if outer_gcd == 1 and shard_count > 1 and opened.spatial_shape[0] >= 64:
            warnings.warn(
                f"Outer dimension '{opened.spatial_dims[0]}' size ({opened.spatial_shape[0]}) is not divisible by "
                f"shard_count ({shard_count}); Zarr outer chunk size falls back to 1 row to keep shards disjoint. "
                "Consider choosing shard_count dividing the outer dimension for larger Zarr chunks.",
                UserWarning,
                stacklevel=2,
            )

        safe_attrs: dict[str, Any] = {
            k: (v if isinstance(v, (str, int, float, bool)) else json.dumps(v, default=str))
            for k, v in spec.attrs.items()
            if v is not None
        }
        safe_attrs.update(_common_meta_attrs(spec, "zarr"))
        safe_attrs["marine_extremes_zarr_region_init"] = True
        safe_attrs["marine_extremes_shard_count"] = int(shard_count)

        coords: dict[str, Any] = {}
        for d in spec.spatial_dims:
            cvals = np.asarray(spec.spatial_coords[d])
            coords[d] = np.asarray(to_str_list(cvals.tolist()), dtype=str) if is_str_dtype(cvals.dtype) else cvals
        if spec.has_clim:
            coords["doy"] = np.arange(1, spec.year_len + 1, dtype=np.int32)
            if spec.moving_years is not None:
                coords["year"] = spec.moving_years.astype(np.int32)
        if spec.has_ts:
            coords[spec.time_dim] = coerce_time_for_zarr(spec.det_time)

        units_str = str(spec.attrs.get("units", "")).strip()
        var_items = [
            (name, dims, shape, dt, fill, grid_var_attrs(name, units_str))
            for name, dims, shape, dt, fill in spec.grid_var_specs()
        ]

        out_path.parent.mkdir(parents=True, exist_ok=True)
        _create_zarr_grid_shell(
            tmp_path,
            var_items,
            coords,
            safe_attrs,
            chunk_fn=lambda sh, sz: _shard_aligned_zarr_chunks(sh, sz, outer_gcd),
            precreate_chunk_dirs=True,
        )
        publish_region(tmp_path, out_path, all_bounds, resume, reinitialize)
        return out_path
    finally:
        _cleanup_path(tmp_path)
        opened.close()


def _format_time_iso_seconds(arr: np.ndarray) -> list[str]:
    if np.issubdtype(arr.dtype, np.datetime64):
        unit_code = np.datetime_data(arr.dtype)[0]
        dt_s = arr.astype("datetime64[s]")
        has_subsec = unit_code not in ("Y", "M", "W", "D", "h", "m", "s") and not bool(np.array_equal(arr, dt_s))
        if has_subsec:
            str_unit = unit_code if unit_code in ("ms", "us", "ns") else "ns"
            raw = np.datetime_as_string(arr, unit=str_unit).tolist()
        else:
            raw = np.datetime_as_string(dt_s, unit="s").tolist()
        out_dt: list[str] = []
        for s in raw:
            if "." in s:
                s = s.rstrip("0").rstrip(".")
            if s.startswith("-"):
                y_str, rest = s[1:].split("-", 1)
                out_dt.append(f"{format_year(-int(y_str))}-{rest}")
            else:
                out_dt.append(s)
        return out_dt
    out: list[str] = []
    for item in arr.tolist():
        if hasattr(item, "year") and hasattr(item, "month") and hasattr(item, "day"):
            h = int(getattr(item, "hour", 0))
            mi = int(getattr(item, "minute", 0))
            s = int(getattr(item, "second", 0))
            us = int(getattr(item, "microsecond", 0))
            base = f"{format_year(int(item.year))}-{int(item.month):02d}-{int(item.day):02d}T{h:02d}:{mi:02d}:{s:02d}"
            if us:
                base += f".{us:06d}".rstrip("0")
            out.append(base)
        else:
            out.append(str(item))
    return out


def _time_coords_equal(a: np.ndarray, b: np.ndarray) -> bool:
    if a.shape != b.shape:
        return False
    if np.issubdtype(a.dtype, np.datetime64) and np.issubdtype(b.dtype, np.datetime64):
        if a.dtype == b.dtype:
            return bool(np.array_equal(a, b))
        return _format_time_iso_seconds(a) == _format_time_iso_seconds(b)
    if (
        np.issubdtype(a.dtype, np.datetime64)
        or np.issubdtype(b.dtype, np.datetime64)
        or a.dtype == object
        or b.dtype == object
    ):
        return _format_time_iso_seconds(a) == _format_time_iso_seconds(b)
    return _coords_equal(a, b)


def validate_zarr_region_store(
    zarr_path: Path,
    bounds: ShardBounds,
    spatial_dims: tuple[str, ...],
    expected_var_specs: Sequence[tuple[str, tuple[int, ...], np.dtype]],
    *,
    experiment_hash: str,
    output_dtypes: dict[str, str],
    spatial_coords: dict[str, np.ndarray] | None = None,
    time_dim: str | None = None,
    det_time: np.ndarray | None = None,
    moving_years: np.ndarray | None = None,
    calendar: str | None = None,
) -> None:
    """Verify a pre-initialized ``.zarr`` store matches shard grid shape, coords, variable shapes/dtypes, and chunk alignment."""
    import zarr

    if not zarr_path.exists() or not zarr_path.is_dir():
        raise FileNotFoundError(
            f"zarr_region=True requires a pre-initialized Zarr store at '{zarr_path}'; "
            "run mx.init_zarr_output(...) or `marine-extremes-run config.yaml --init-zarr --shards N` first."
        )
    if not bounds.is_outer_aligned or bounds.outer_start is None or bounds.outer_end is None:
        raise ValueError(
            "zarr_region=True requires outer-dimension aligned sharding (outer spatial dimension >= shard count)."
        )
    if not expected_var_specs:
        raise ValueError("zarr_region=True requires at least one grid output variable to write.")
    root = zarr.open_group(str(zarr_path), mode="r")
    if not bool(root.attrs.get("marine_extremes_zarr_region_init")):
        raise ValueError(
            f"Zarr store '{zarr_path}' was not initialized for zarr_region writes; "
            "run mx.init_zarr_output(...) or `marine-extremes-run config.yaml --init-zarr --shards N` first."
        )
    store_dims = tuple(json.loads(root.attrs.get("marine_extremes_spatial_dims", "[]")))
    store_shape = tuple(json.loads(root.attrs.get("marine_extremes_spatial_shape", "[]")))
    if store_dims != spatial_dims or store_shape != bounds.full_spatial_shape:
        raise ValueError(
            f"Initialized Zarr store grid {dict(zip(store_dims, store_shape, strict=False))} "
            f"does not match data grid {dict(zip(spatial_dims, bounds.full_spatial_shape, strict=False))}."
        )
    store_shards = root.attrs.get("marine_extremes_shard_count")
    if store_shards is None or int(store_shards) != bounds.shard.count:
        raise ValueError(f"Initialized Zarr store expects {store_shards} shards, but got shard {bounds.shard}.")
    if calendar is not None and root.attrs.get("calendar") is not None and str(root.attrs["calendar"]) != str(calendar):
        raise ValueError(
            f"Initialized Zarr store calendar '{root.attrs['calendar']}' does not match shard calendar '{calendar}'."
        )
    store_grid_vars = {k for k in root.array_keys() if k in ALL_GRID_VAR_NAMES}
    exp_grid_vars = {vname for vname, _, _ in expected_var_specs}
    extra_vars = sorted(store_grid_vars - exp_grid_vars)
    if extra_vars:
        raise ValueError(
            f"Initialized Zarr store '{zarr_path}' contains grid variable(s) {extra_vars} not produced by this shard "
            "(ensure event/baseline/return_* flags match init_zarr_output)."
        )
    full_n0 = bounds.full_spatial_shape[0]
    for vname, exp_shape, exp_dtype in expected_var_specs:
        if vname not in root:
            raise ValueError(f"Initialized Zarr store '{zarr_path}' is missing expected grid variable '{vname}'.")
        arr = root[vname]
        if tuple(arr.shape) != tuple(exp_shape):
            raise ValueError(
                f"Initialized Zarr variable '{vname}' has shape {tuple(arr.shape)}, expected {tuple(exp_shape)}."
            )
        if np.dtype(arr.dtype) != np.dtype(exp_dtype):
            raise ValueError(
                f"Initialized Zarr variable '{vname}' has dtype {np.dtype(arr.dtype)}, expected {np.dtype(exp_dtype)}."
            )
        outer_chunk = int(arr.chunks[0])
        if bounds.outer_start % outer_chunk != 0 or (
            bounds.outer_end < full_n0 and bounds.outer_end % outer_chunk != 0
        ):
            raise ValueError(
                f"Zarr variable '{vname}' outer chunk size {outer_chunk} is not aligned to shard "
                f"{bounds.shard} row range [{bounds.outer_start}, {bounds.outer_end}); "
                "re-initialize with mx.init_zarr_output(..., shard_count=...)."
            )
    if spatial_coords is not None:
        saved_coords = (
            _deserialize_spatial_coords(json.loads(root.attrs["marine_extremes_spatial_coords_json"]))
            if "marine_extremes_spatial_coords_json" in root.attrs
            else {}
        )
        for idx_d, d in enumerate(spatial_dims):
            if d not in spatial_coords:
                continue
            if d in root:
                store_c = np.asarray(root[d][:])
            elif d in saved_coords:
                store_c = np.asarray(saved_coords[d])
            else:
                continue
            exp_slice = store_c[bounds.outer_start : bounds.outer_end] if idx_d == 0 else store_c
            if not _coords_equal(exp_slice, np.asarray(spatial_coords[d])):
                raise ValueError(
                    f"Initialized Zarr store coordinate '{d}' does not match shard coordinate values "
                    "(check region= or input dataset)."
                )
    if moving_years is not None and "year" in root:
        store_yrs = np.asarray(root["year"][:], dtype=np.int32)
        if not _coords_equal(store_yrs, np.asarray(moving_years, dtype=np.int32)):
            raise ValueError(
                "Initialized Zarr store moving baseline 'year' coordinate does not match detect_period years."
            )
    if time_dim != root.attrs.get("marine_extremes_time_dim"):
        raise ValueError("Initialized Zarr time dimension does not match the shard.")
    if time_dim is not None and det_time is not None and time_dim in root:
        with xr.open_zarr(zarr_path, consolidated=False) as ds_check:
            store_time = np.asarray(ds_check[time_dim].values)
        if not _time_coords_equal(store_time, np.asarray(det_time)):
            raise ValueError(f"Initialized Zarr store '{time_dim}' coordinate values do not match detect_period.")
    if root.attrs.get("experiment_hash") != experiment_hash:
        raise ValueError("Initialized Zarr experiment mismatch. Check input, mask, baseline, detect_period and detection parameters.")
    for name, dtype in output_dtypes.items():
        if root.attrs.get(name) != dtype:
            raise ValueError(f"Shard {name} must match init_zarr_output.")
