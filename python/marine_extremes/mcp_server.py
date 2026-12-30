"""Optional lightweight stdio MCP server exposing marine-extremes tools to AI clients."""

from __future__ import annotations

import argparse
import atexit
import datetime as dt
import functools
import glob
import math
import multiprocessing as mp
import os
import threading
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from pathlib import Path
from typing import Annotated, Any, Literal

import numpy as np
import pandas as pd
import xarray as xr

import marine_extremes as mx
from marine_extremes.calendar import CalendarInfo, _is_cftime_obj, date_to_ymd_key, encode_time_axis, format_year
from marine_extremes.catalog import _filter_events_df
from marine_extremes.cf import cf_auxiliary_vars, is_kelvin_units, resolve_time_dim, select_dataset_var
from marine_extremes.compat import _normalize_event_mode
from marine_extremes.inputs.paths import output_check
from marine_extremes.streaming import open_path_dataset

try:
    from pydantic import Field as _Field
except ImportError:  # pragma: no cover

    def _Field(*, description: str = "", **kwargs: Any) -> Any:
        return description


# MCP SDK v2 dispatches sync tools on anyio worker threads; serialize file I/O and warnings.catch_warnings.
_MCP_IO_LOCK = threading.RLock()
_MCP_READ_WORKER = threading.Lock()
_READ_POOL: ProcessPoolExecutor | None = None


@atexit.register
def _close_read_pool(*, kill: bool = False) -> None:
    global _READ_POOL
    pool, _READ_POOL = _READ_POOL, None
    if pool is None:
        return
    if kill:
        if hasattr(pool, "kill_workers"):
            pool.kill_workers()
            return
        # Python 3.11–3.13: shutdown alone leaves a running read alive.
        for worker in list(pool._processes.values()):
            worker.kill()
    pool.shutdown(wait=False, cancel_futures=True)


def _read_in_worker(fn, *args, **kwargs):
    global _READ_POOL
    timeout = float(os.getenv("MX_MCP_READ_TIMEOUT", "60"))
    if not 0 < timeout <= threading.TIMEOUT_MAX:
        raise ValueError("MX_MCP_READ_TIMEOUT must be a positive timeout in seconds.")
    deadline = time.monotonic() + timeout
    if not _MCP_READ_WORKER.acquire(timeout=timeout):
        raise TimeoutError("Timed out waiting for the MCP read worker.")
    try:
        for attempt in range(2):
            if _READ_POOL is None:
                _READ_POOL = ProcessPoolExecutor(max_workers=1, mp_context=mp.get_context("spawn"))
            try:
                future = _READ_POOL.submit(fn, *args, **kwargs)
                return future.result(timeout=deadline - time.monotonic())
            except TimeoutError as exc:
                _close_read_pool(kill=True)
                raise TimeoutError(f"MCP read worker timed out after {timeout:g} seconds.") from exc
            except BrokenProcessPool as exc:
                _close_read_pool()
                if attempt:
                    raise OSError("MCP read worker failed after one retry.") from exc
    finally:
        _MCP_READ_WORKER.release()


def _check_paths(*values) -> tuple:
    """Pass the same expanded paths to the allowlist and the reader."""
    roots = [Path(r).expanduser().resolve() for r in os.getenv("MX_MCP_ALLOWED_ROOTS", "").split(os.pathsep) if r]

    def check(path):
        resolved = Path(path).expanduser().resolve()
        if not any(resolved.is_relative_to(root) for root in roots):
            raise PermissionError(f"Path outside allowed MCP roots: {path}")

    def checked(item):
        if isinstance(item, (list, tuple)):
            return type(item)(checked(v) for v in item)
        if not isinstance(item, (str, Path)):
            return item
        if str(item).startswith("~"):
            item = str(Path(item).expanduser())
        if not roots:
            return item
        path = Path(item)
        check(path.absolute())
        if glob.has_magic(str(item)) and not path.exists():
            prefix = Path.cwd()
            for part in path.parts:
                if glob.has_magic(part):
                    break
                prefix /= part
            check(prefix)
            for match in glob.iglob(str(item)):
                check(Path(match).absolute())
        return item

    return tuple(checked(value) for value in values)


def _to_jsonable(val: Any) -> Any:
    """Convert NumPy, Pandas, datetime, cftime, bytes, and Path values into strict JSON primitives."""
    if val is None or val is pd.NaT or val is pd.NA:
        return None
    if isinstance(val, (bytes, bytearray, np.bytes_)):
        return bytes(val).decode("utf-8", errors="replace")
    if isinstance(val, (bool, str)):
        return val
    if isinstance(val, np.bool_):
        return bool(val)
    if isinstance(val, np.timedelta64):
        return None if np.isnat(val) else str(val)
    if isinstance(val, (int, np.integer)):
        return int(val)
    if isinstance(val, (float, np.floating)):
        return float(val) if math.isfinite(float(val)) else None
    if isinstance(val, Path):
        return str(val)
    if isinstance(val, np.datetime64):
        return None if np.isnat(val) else str(np.datetime_as_string(val, unit="D"))
    if isinstance(val, (dt.date, dt.datetime)) or _is_cftime_obj(val):
        return f"{format_year(val.year)}-{val.month:02d}-{val.day:02d}"
    if isinstance(val, dict):
        return {str(k): _to_jsonable(v) for k, v in val.items()}
    if isinstance(val, (list, tuple)):
        return [_to_jsonable(x) for x in val]
    if isinstance(val, np.ndarray):
        if np.issubdtype(val.dtype, np.datetime64) or np.issubdtype(val.dtype, np.timedelta64):
            return _to_jsonable(val[()]) if val.ndim == 0 else [_to_jsonable(x) for x in val]
        return _to_jsonable(val.tolist())
    return str(val)


def _inspect_time_axis(coord: xr.DataArray) -> tuple[CalendarInfo, str | None, str | None]:
    """Use the detector's calendar rules, retaining coverage for irregular axes."""
    for freq in ("daily", "monthly"):
        try:
            cal = encode_time_axis(coord, freq=freq)
        except ValueError:
            continue
        if cal.raw_time.size < 3:
            return cal, None, "Too few timestamps to recommend a frequency. Confirm daily or monthly sampling."
        note = "Monthly steps detected. Pass freq='monthly'." if freq == "monthly" else None
        return cal, freq, note

    cal = encode_time_axis(coord, check_freq_unique=False)
    if np.any(np.diff(cal.ymd_keys) == 0):
        return cal, None, "Multiple timestamps per day. Aggregate sub-daily data before daily detection."
    return cal, None, "Time axis has missing calendar days or months. Check the intended frequency before reindexing with NaN fill."


def inspect_dataset(
    path: Annotated[str, _Field(description="Path, Zarr directory, or glob pattern to inspect.")],
    var: Annotated[str | None, _Field(description="Optional variable name, CF standard_name, or marine alias.")] = None,
    time_dim: Annotated[str | None, _Field(description="Time dimension name or 'auto' for CF inference.")] = "auto",
) -> dict[str, Any]:
    """Read NetCDF/Zarr metadata and coordinates without running detection.

    Check data_vars for units and notes for gaps or ambiguous variables.
    recommended_freq suggests a compatible daily/monthly axis from at least three
    timestamps. A null recommendation needs review. A glob can open many files.
    """
    with _MCP_IO_LOCK:
        (path,) = _check_paths(path)
        ds, input_paths = open_path_dataset(path, time_dim=time_dim)
        try:
            aux = cf_auxiliary_vars(ds)
            data_vars = [
                {
                    "name": str(v),
                    "dims": [str(d) for d in da.dims],
                    "shape": [int(s) for s in da.shape],
                    "dtype": str(da.dtype),
                    "units": _to_jsonable(da.attrs.get("units", "")),
                    "standard_name": _to_jsonable(da.attrs.get("standard_name", "")),
                    "long_name": _to_jsonable(da.attrs.get("long_name", "")),
                    "is_auxiliary": str(v) in aux,
                }
                for v, da in ds.data_vars.items()
            ]

            da_sel: xr.DataArray | None = None
            tips: list[str] = []
            try:
                da_sel = select_dataset_var(ds, var, time_dim=time_dim)
                rec_var: str | None = str(da_sel.name)
            except (ValueError, KeyError) as exc:
                rec_var = None
                tips.append(str(exc))

            target = da_sel if da_sel is not None else ds
            resolved_t: str | None = None
            t_obj: Any = None
            try:
                t_obj = resolve_time_dim(target, time_dim)
                resolved_t = str(t_obj)
            except ValueError as exc:
                if str(exc) not in tips:
                    tips.append(str(exc))

            time_range: dict[str, Any] | None = None
            recommended_freq = None
            if t_obj is not None and t_obj not in target.coords:
                tips.append(f"Time dimension '{resolved_t}' has no coordinate. Supply dates before detection.")
            elif t_obj is not None:
                try:
                    cal, recommended_freq, note = _inspect_time_axis(target.coords[t_obj])
                    if note:
                        tips.append(note)
                    time_range = {
                        "start": _to_jsonable(cal.raw_time[0]) if cal.raw_time.size > 0 else None,
                        "end": _to_jsonable(cal.raw_time[-1]) if cal.raw_time.size > 0 else None,
                        "n_steps": int(cal.raw_time.size),
                        "calendar": cal.calendar,
                    }
                except Exception as exc:
                    time_range = {"n_steps": int(ds.sizes[t_obj])}
                    tips.append(f"Time coordinate '{resolved_t}' could not be decoded as calendar dates: {exc}")

            singleton_dims = [str(d) for d in target.dims if str(d) != resolved_t and int(ds.sizes[d]) == 1]
            spatial_coords: dict[str, Any] = {}
            curvilinear: list[str] = []
            for d, c in ds.coords.items():
                if str(d) == resolved_t:
                    continue
                if c.dims == (d,):
                    arr = np.asarray(c.values)
                    if arr.dtype.kind in ("i", "u", "f"):
                        fin = arr[np.isfinite(arr)]
                        spatial_coords[str(d)] = {
                            "size": int(arr.size),
                            "min": _to_jsonable(np.min(fin)) if fin.size > 0 else None,
                            "max": _to_jsonable(np.max(fin)) if fin.size > 0 else None,
                        }
                    else:
                        spatial_coords[str(d)] = {"size": int(arr.size), "dtype": str(arr.dtype)}
                elif len(c.dims) >= 2:
                    curvilinear.append(str(d))

            if curvilinear:
                tips.append(f"Multidimensional coordinates {curvilinear} found. Paired auxiliary latitude/longitude bounds mask cells in place.")
            if da_sel is not None and is_kelvin_units(raw_u := da_sel.attrs.get("units")):
                tips.append(
                    f"Variable '{rec_var}' has units='{_to_jsonable(raw_u)}' (Kelvin); use Kelvin lower_bound (e.g., 271.35) or convert to degC."
                )
            if singleton_dims:
                tips.append(f"Singleton dims {singleton_dims} found; pass squeeze_singleton=True or dim name to detect_extremes.")

            return {
                "path": path,
                "n_files": len(input_paths),
                "dims": {str(k): int(v) for k, v in ds.sizes.items()},
                "data_vars": data_vars,
                "recommended_var": rec_var,
                "recommended_freq": recommended_freq,
                "time_dim": resolved_t,
                "time_range": time_range,
                "singleton_dims": singleton_dims,
                "spatial_coords": spatial_coords,
                "notes": tips,
            }
        finally:
            ds.close()


def _build_baseline(
    baseline_type: str,
    baseline_start: str | int | None,
    baseline_end: str | int | None,
    moving_window_years: int,
    moving_center: bool,
    moving_boundary: Literal["clamp", "shrink"],
    threshold_high: float | None,
    threshold_low: float | None,
    threshold_climatology: float,
    detrend_deseasonalize: bool = True,
) -> Any:
    bt = baseline_type.strip().lower()
    if bt == "fixed":
        return mx.FixedBaseline(start=baseline_start, end=baseline_end)
    if bt in ("detrended_linear", "detrended_quadratic"):
        method = "linear" if bt == "detrended_linear" else "quadratic"
        return mx.DetrendedBaseline(
            method=method,
            start=baseline_start,
            end=baseline_end,
            deseasonalize=detrend_deseasonalize,
        )
    if bt == "moving":
        return mx.MovingBaseline(window_years=moving_window_years, center=moving_center, boundary=moving_boundary)
    if bt == "fixed_threshold":
        return mx.FixedThreshold(threshold_high=threshold_high, threshold_low=threshold_low, climatology=threshold_climatology)
    raise ValueError(
        f"Unsupported baseline_type='{baseline_type}'. "
        "Expected 'fixed', 'detrended_linear', 'detrended_quadratic', 'moving', or 'fixed_threshold'."
    )


def _detection_response(
    res: mx.DetectResult, caught: list[warnings.WarningMessage], sample_limit: int, fallback_out: str | None = None,
) -> dict[str, Any]:
    k = min(int(sample_limit), 50, len(res.events) if res.events is not None else 0)
    chunk0 = next(res.events.iter_chunks(chunk_rows=k), None) if (res.events is not None and k > 0) else None
    sample_df = chunk0.slice(0, k).to_pandas() if chunk0 is not None else pd.DataFrame()
    return {
        "out_path": str(res.out_path) if res.out_path is not None else (None if "output_paths" in res.metadata else fallback_out),
        "n_events": len(res.events) if res.events is not None else 0,
        "spatial_dims": list(res.events.spatial_dims) if res.events is not None else [],
        "spatial_shape": list(res.events.spatial_shape) if res.events is not None else [],
        "metadata": _to_jsonable(res.metadata),
        "warnings": [str(w.message) for w in caught if issubclass(w.category, UserWarning)],
        "sample_events": _to_jsonable(sample_df.to_dict(orient="records")),
    }


def detect_extremes(
    path: Annotated[str, _Field(description="Input NetCDF/Zarr file, directory, or glob pattern.")],
    out: Annotated[str, _Field(description="Single output target (.nc, .mat, .zarr, .npz, .parquet, .feather, .csv). Must not overlap `path`.")],
    var: Annotated[str | None, _Field(description="Variable name (e.g., 'sst', 'thetao', 'so', 'ph', 'o2', 'spco2'), CF standard_name, or marine alias; required if multi-variable.")] = None,
    time_dim: Annotated[str | None, _Field(description="Time dimension name or 'auto' for CF inference.")] = "auto",
    squeeze_singleton: Annotated[bool | str | list[str], _Field(description="Length-1 spatial dim(s) to drop (e.g., True or 'zlev').")] = False,
    event: Annotated[Literal["high", "low", "both", "mhw", "mcs"], _Field(description="Detection direction across temperature, salinity, pH, oxygen, CO2/pCO2, and chlorophyll: 'high' ('mhw'), 'low' ('mcs', negative intensities), or 'both'.")] = "both",
    baseline_type: Annotated[Literal["fixed", "detrended_linear", "detrended_quadratic", "moving", "fixed_threshold"], _Field(description="Climatology baseline mode.")] = "fixed",
    baseline_start: Annotated[str | int | None, _Field(description="Inclusive baseline start year or ISO date (e.g., '1982-01-01').")] = None,
    baseline_end: Annotated[str | int | None, _Field(description="Inclusive baseline end year or ISO date (defaults to full series).")] = None,
    detrend_deseasonalize: Annotated[bool, _Field(description="Remove seasonal cycle jointly during OLS trend fitting when using detrended baselines (default True).")] = True,
    moving_window_years: Annotated[int, _Field(description="Sliding window width in years when `baseline_type='moving'` (e.g., 11 or 31).")] = 31,
    moving_center: Annotated[bool, _Field(description="Center sliding `moving` window symmetrically on each year (False uses trailing window).")] = True,
    moving_boundary: Annotated[Literal["clamp", "shrink"], _Field(description="Edge policy for `moving` baseline windows ('clamp' keeps constant width).")] = "clamp",
    threshold_high: Annotated[float | None, _Field(description="Constant upper threshold used when `baseline_type='fixed_threshold'`.")] = None,
    threshold_low: Annotated[float | None, _Field(description="Constant lower threshold used when `baseline_type='fixed_threshold'`.")] = None,
    threshold_climatology: Annotated[float, _Field(description="Reference climatology scalar used with `baseline_type='fixed_threshold'`.")] = 0.0,
    detect_start: Annotated[str | int | None, _Field(description="Inclusive detection start year or ISO date (defaults to full series).")] = None,
    detect_end: Annotated[str | int | None, _Field(description="Inclusive detection end year or ISO date (defaults to full series).")] = None,
    pctile_high: Annotated[float | None, _Field(description="Upper percentile threshold in [0, 1] or (1, 100] (e.g., 0.90 or 90).")] = 0.90,
    pctile_low: Annotated[float | None, _Field(description="Lower percentile threshold in [0, 1] or (1, 100] (e.g., 0.10 or 10).")] = 0.10,
    threshold_method: Annotated[Literal["percentile", "std"], _Field(description="Threshold rule: 'percentile' (Hobday 2016 / Jacox 2020) or 'std' (mean +/- k * std).")] = "percentile",
    std_high: Annotated[float | None, _Field(description="Upper std multiplier when threshold_method='std' (default 1.0 -> mean + 1*std).")] = 1.0,
    std_low: Annotated[float | None, _Field(description="Lower std multiplier when threshold_method='std' (default 1.0 -> mean - 1*std).")] = 1.0,
    freq: Annotated[Literal["daily", "monthly"], _Field(description="Temporal frequency: 'daily' (Hobday 2016) or 'monthly' (Jacox 2020 or mean +/- k*std).")] = "daily",
    min_duration: Annotated[int | None, _Field(description="Minimum consecutive exceeding steps per event (None -> 5 daily, 1 monthly).")] = None,
    max_gap: Annotated[int | None, _Field(description="Max non-exceeding gap merged between qualifying runs (None -> 2 daily, 0 monthly).")] = None,
    max_pad_length: Annotated[int, _Field(description="Max internal NaN gap linearly interpolated during event detection only (0 disables).")] = 0,
    min_valid_fraction: Annotated[float, _Field(description="Minimum finite sample fraction (0.0..1.0) per DOY pool (e.g., 0.5 near sea ice).")] = 0.0,
    min_valid_count: Annotated[int, _Field(description="Minimum finite sample count per DOY pool (0 disables; combined strictly with min_valid_fraction).")] = 0,
    lower_bound: Annotated[float | None, _Field(description="Physical lower limit in data units (e.g., -1.8 degC / 271.35 K seawater freezing point, 0.0 for salinity, pCO2, or O2; omit for pH unless a domain cutoff applies).")] = None,
    bound_policy: Annotated[Literal["flag", "mask", "floor"], _Field(description="Handling when values reach `lower_bound`: 'flag', 'mask', or 'floor'.")] = "flag",
    compat: Annotated[Literal["standard", "m_mhw", "m_mhw_python", "oliver", "heatwaveR"], _Field(description="Cross-tool numerical convention preset.")] = "standard",
    memory_limit: Annotated[str, _Field(description="Memory budget ('auto' = 80% of available RAM, cgroup/Slurm/PBS-aware; or e.g. '4GB', '8GB'; '10GB' enables single-pass pre-read on ~4 GB inputs).")] = "auto",
    working_dtype: Annotated[Literal["auto", "float32", "float64"], _Field(description="Input buffers default to float32 (halves buffer and spool footprint). Use float64 for lossless double precision or auto for input-dependent precision.")] = "float32",
    clim_dtype: Annotated[Literal["float32", "float64"], _Field(description="Storage dtype for clim/thresh grids ('float32' halves 4D MovingBaseline size; prefer .zarr for fastest 4D writes).")] = "float64",
    intensity_dtype: Annotated[Literal["float32", "float64"], _Field(description="Storage dtype for Hobday intensity anomaly grids (intensity_ts, intensity_high_ts, intensity_low_ts).")] = "float64",
    events_dtype: Annotated[Literal["float32", "float64"], _Field(description="Storage dtype for floating-point event metric columns (int_max, int_mean, int_cum, rates, p_*).")] = "float64",
    mat_layout: Annotated[Literal["v73", "detectc"], _Field(description="MATLAB v7.3 .mat layout when `out` ends with .mat ('v73' streams with CSR lookup; 'detectc' buffers an m_mhw-compatible MHW cell).")] = "v73",
    out_format: Annotated[Literal["netcdf", "mat", "mat_detectc", "zarr", "npz", "parquet", "feather", "csv", "csv_entries"] | None, _Field(description="Optional explicit output format override (for example 'csv_entries' for chronological 'YYYYMMDD-YYYYMMDD' and '5°N, 170°W' rows).")] = None,
    clim_out: Annotated[str | None, _Field(description="Optional lightweight .nc/.zarr climatology side output (seas, thresh_high, thresh_low, optional n_valid/trend) written in the same pass.")] = None,
    return_valid_count: Annotated[bool, _Field(description="Include per-DOY finite sample count n_valid (int32) in gridded outputs and clim_out.")] = False,
    return_diagnostics: Annotated[bool, _Field(description="Include observed and standardized anomalies, validity, exceedance and event masks in grid output.")] = False,
    io_strategy: Annotated[Literal["auto", "tile", "preread", "transpose_spool"], _Field(description="I/O strategy for file-backed inputs: 'auto', 'tile', 'preread', or 'transpose_spool' (Rust background double-buffered time-major spool with fused streaming transpose).")] = "auto",
    spool_dir: Annotated[str | None, _Field(description="Optional directory for temporary uncompressed spool strips under io_strategy='transpose_spool' (or 'auto' fallback). When omitted, prefers HPC node-local scratch ($SLURM_TMPDIR, $PBS_JOBFS, $LOCAL_SCRATCH) then local $TMPDIR or /tmp with >=1.15x free space over network mounts.")] = None,
    cache_dir: Annotated[str | None, _Field(description="Persist uncompressed input strips across runs. Use auto or transpose_spool, omit spool_dir. Each shard caches separately. Check metadata.cache_hit and remove caches only after all readers finish.")] = None,
    output_layout: Annotated[str, _Field(description="single, or split NetCDF by input time span (input), yearly, monthly or latitude. See metadata.output_paths.")] = "single",
    lat_chunk_size: Annotated[int | None, _Field(description="Rows per latitude file (default 20).")] = None,
    shard: Annotated[str | None, _Field(description="Optional 0-based spatial shard spec ('auto' for Slurm/PBS/MPI job arrays, or 'index/count' like '0/16'); outputs are auto-suffixed '.shard_XXXX_of_YYYY.ext'. Query or summarize complete Parquet sets directly.")] = None,
    zarr_region: Annotated[bool, _Field(description="Write this shard directly into its exclusive region of a .zarr store pre-initialized by `mx.init_zarr_output` / `marine-extremes-run config.yaml --init-zarr --shards N` (requires `shard`).")] = False,
    region: Annotated[dict[str, list[float]] | None, _Field(description="Optional spatial subset mapping dim -> [min, max] (lon as [west, east]), e.g. {'lat': [-35, -25], 'lon': [145, 160]}. Matches lat/latitude, lon/longitude, and depth/lev aliases, converts 0-360/-180-180 longitudes, and wraps across 180 or 0 degrees. Paired auxiliary coordinates preserve the grid and mask outside cells.")] = None,
    sample_limit: Annotated[int, _Field(description="Maximum sample event rows returned in response (0..50).")] = 10,
) -> dict[str, Any]:
    """Detect high and low marine extremes (temperature MHW/MCS, salinity, pH, O2, pCO2/CO2, and other ocean scalars), write the requested output or spatial shard, and return a compact summary. Use ``run_config`` for masks (including ``align_time='date'``) or ExternalClimatology."""
    if int(sample_limit) < 0:
        raise ValueError(f"sample_limit must be >= 0, got {sample_limit}")
    path, out, clim_out, spool_dir, cache_dir = _check_paths(path, out, clim_out, spool_dir, cache_dir)
    base = _build_baseline(
        baseline_type, baseline_start, baseline_end, moving_window_years,
        moving_center, moving_boundary, threshold_high, threshold_low, threshold_climatology,
        detrend_deseasonalize=detrend_deseasonalize,
    )
    det_period = (detect_start, detect_end) if (detect_start is not None or detect_end is not None) else None

    with _MCP_IO_LOCK, output_check(_check_paths):
        res: mx.DetectResult | None = None
        try:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always", UserWarning)
                res = mx.detect(
                    path, var=var, time_dim=time_dim, squeeze_singleton=squeeze_singleton,
                    event=event, baseline=base, detect_period=det_period, pctile_high=pctile_high,
                    pctile_low=pctile_low, threshold_method=threshold_method, std_high=std_high,
                    std_low=std_low, freq=freq, min_duration=min_duration, max_gap=max_gap,
                    max_pad_length=max_pad_length, min_valid_fraction=min_valid_fraction,
                    min_valid_count=min_valid_count,
                    lower_bound=lower_bound, bound_policy=bound_policy, compat=compat,
                    return_valid_count=return_valid_count,
                    working_dtype=working_dtype, clim_dtype=clim_dtype, intensity_dtype=intensity_dtype,
                    events_dtype=events_dtype,
                    memory_limit=memory_limit, out=out, out_format=out_format, mat_layout=mat_layout,
                    return_diagnostics=return_diagnostics, clim_out=clim_out, io_strategy=io_strategy, spool_dir=spool_dir, cache_dir=cache_dir,
                    shard=shard, zarr_region=zarr_region, region=region,
                    output_layout=output_layout, lat_chunk_size=lat_chunk_size,
                )

            return _detection_response(res, caught, sample_limit, out)
        finally:
            if res is not None:
                res.close()


def run_config(
    config_path: Annotated[str, _Field(description="Server-side YAML or JSON path. Relative paths inside the file use the server working directory. Prefer absolute paths.")],
    shard: Annotated[str | None, _Field(description="Optional shard override ('auto' or 'index/count', e.g. '0/16') overriding the config file.")] = None,
    zarr_region: Annotated[bool | None, _Field(description="Optional zarr_region override for concurrent writes into a pre-initialized .zarr store.")] = None,
    sample_limit: Annotated[int, _Field(description="Maximum sample event rows returned in response (0..50).")] = 10,
) -> dict[str, Any]:
    """Start a synchronous detection from YAML/JSON, writing any configured outputs.

    For a dry review, read the configuration text without calling this tool.
    sample_limit only caps returned rows. It does not reduce the work.
    """
    if int(sample_limit) < 0:
        raise ValueError(f"sample_limit must be >= 0, got {sample_limit}")
    with _MCP_IO_LOCK, output_check(_check_paths):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", UserWarning)
            from marine_extremes.config import _load_config, _run_config

            (config_path,) = _check_paths(config_path)
            cfg = _load_config(config_path)
            for section, keys in (
                (cfg, ("data", "out", "clim_out", "spool_dir", "cache_dir")),
                (cfg.get("mask"), ("file", "aux_file")),
                (cfg.get("baseline"), ("clim_data", "seas", "thresh_high", "thresh_low",
                                       "threshold_high", "threshold_low", "climatology")),
            ):
                if isinstance(section, dict):
                    for key in keys:
                        if key in section:
                            (section[key],) = _check_paths(section[key])
            res = _run_config(config_path, cfg=cfg, shard=shard, zarr_region=zarr_region)
        try:
            return _detection_response(res, caught, sample_limit)
        finally:
            res.close()


_ResultPath = Annotated[
    str | list[str],
    _Field(description="One saved result, or a complete set of Parquet event shards as a directory, glob "
                       "(e.g. outputs/events.shard_*_of_0002.parquet) or list of paths. Keep all shards in place."),
]


def _open_result(result_path: str | list[str]) -> mx.DetectResult:
    """Use the same filtering and summary paths for files and validated shard sets."""
    (result_path,) = _check_paths(result_path)
    if isinstance(result_path, str):
        if not result_path.strip():
            raise ValueError("result_path must not be empty")
        # Let the normal reader recognize Zarr stores and literal filenames containing brackets.
        if Path(result_path).exists() or not any(c in result_path for c in "*?["):
            try:
                return mx.open(result_path)
            except IsADirectoryError:
                if os.getenv("MX_MCP_ALLOWED_ROOTS"):
                    _check_paths(*Path(result_path).glob("*.shard_*_of_*.*"))
    return mx.DetectResult(events=mx.open_shards(result_path), metadata={"source": "parquet_shards"})


def query_events(
    result_path: _ResultPath,
    coords: Annotated[dict[str, Any] | None, _Field(description="Physical coordinates for one cell. Paired lat/lon use spherical nearest lookup. Include all other spatial dimensions, e.g. {'lat': -30.0, 'lon': 150.0, 'depth': 10}. String labels match exactly.")] = None,
    indices: Annotated[dict[str, int] | None, _Field(description="Zero-based integer indices per spatial dim for O(1) CSR lookup.")] = None,
    event_type: Annotated[Literal["high", "low", "mhw", "mcs", "both"] | None, _Field(description="Filter by event direction: 'high'/'mhw' (upper extremes such as MHWs, high salinity, high pCO2, high pH; positive intensity), 'low'/'mcs' (lower extremes such as MCSs, low salinity, low pH, low pCO2, hypoxia; negative intensity), or 'both'.")] = None,
    min_duration: Annotated[int | None, _Field(description="Minimum event duration in time steps.")] = None,
    min_category: Annotated[int | None, _Field(description="Minimum Hobday peak category (1..4).")] = None,
    start_date: Annotated[str | int | None, _Field(description="Inclusive lower bound on `date_start` (YYYY, YYYY-MM, or YYYY-MM-DD).")] = None,
    end_date: Annotated[str | int | None, _Field(description="Inclusive upper bound on `date_start` (YYYY, YYYY-MM, or YYYY-MM-DD).")] = None,
    sort_by: Annotated[str | None, _Field(description="Column name to sort by (intensity cols are negative for 'low'/'mcs'; magnitudes stay positive).")] = None,
    descending: Annotated[bool, _Field(description="Sort descending (default True for 'high'; set False to rank strongest negative 'low'/'mcs' events first).")] = True,
    limit: Annotated[int, _Field(description="Maximum event rows returned (0..500; 0 returns matched count only).")] = 50,
) -> dict[str, Any]:
    """Filter saved events by start date, direction or cell. Use limit=0 for counts only.

    To rank the strongest cold spells, use event_type="low", sort_by="int_max",
    descending=False. Date bounds filter starts, including both endpoints.
    """
    if coords is not None and indices is not None:
        raise ValueError("Pass either `coords` or `indices`, not both.")
    if int(limit) < 0:
        raise ValueError(f"limit must be >= 0, got {limit}")
    lim = min(int(limit), 500)

    et_mode = _normalize_event_mode(str(event_type).strip()) if event_type is not None else None
    filter_kw: dict[str, Any] = {
        "event_type_norm": None if et_mode == "both" else et_mode,
        "min_duration": int(min_duration) if min_duration is not None else None,
        "min_category": int(min_category) if min_category is not None else None,
        "start_key": date_to_ymd_key(start_date, is_end=False) if start_date is not None else None,
        "end_key": date_to_ymd_key(end_date, is_end=True) if end_date is not None else None,
    }

    with _MCP_IO_LOCK:
        res = _open_result(result_path)
        try:
            ev = res.events
            if ev is None:
                raise ValueError(f"Result file '{result_path}' contains no event catalog.")

            if coords is not None or indices is not None:
                if coords is not None and "method" in coords and "method" not in ev.spatial_dims:
                    raise KeyError("Unexpected coordinate key 'method'")
                df = ev.sel(**coords) if coords is not None else ev.isel(**indices)  # type: ignore[arg-type]
                if sort_by is not None and sort_by not in df.columns:
                    raise KeyError(f"Unknown sort_by column '{sort_by}'. Available: {list(df.columns)}")
                df = _filter_events_df(df, **filter_kw)
                total_matched = len(df)
                if sort_by is not None and lim > 0 and not df.empty:
                    df = df.sort_values(sort_by, ascending=not descending, kind="mergesort")
                out_df = df.head(lim)
            elif sort_by is None and all(v is None for v in filter_kw.values()):
                total_matched = len(ev)
                out_df = ev._slice_rows(0, min(lim, total_matched)) if lim and total_matched else pd.DataFrame()
            else:
                total_matched, held_rows, parts = 0, 0, []
                for chunk in ev.iter_chunks():
                    if sort_by is not None and sort_by not in chunk.schema.names:
                        raise KeyError(f"Unknown sort_by column '{sort_by}'. Available: {list(chunk.schema.names)}")
                    f_df = _filter_events_df(chunk.to_pandas(), **filter_kw)
                    if f_df.empty:
                        continue
                    total_matched += len(f_df)
                    if lim == 0:
                        continue
                    if sort_by is None:
                        if held_rows < lim:
                            take = f_df.iloc[: lim - held_rows]
                            parts.append(take)
                            held_rows += len(take)
                    else:
                        merged = pd.concat([*parts, f_df], ignore_index=True) if parts else f_df
                        parts = [merged.sort_values(sort_by, ascending=not descending, kind="mergesort").head(lim)]
                out_df = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()

            return {
                "result_path": result_path,
                "spatial_dims": list(ev.spatial_dims),
                "total_matched": total_matched,
                "returned": len(out_df),
                "truncated": total_matched > len(out_df),
                "events": _to_jsonable(out_df.to_dict(orient="records")),
            }
        finally:
            res.close()


def summarize_result(
    result_path: _ResultPath,
    by: Annotated[Literal["year", "season", "all"] | None, _Field(description="Group whole events by start year or start season, or pool all periods. High and low are separate.")] = None,
    region: Annotated[dict[str, list[float]] | None, _Field(description="Inclusive spatial bounds for grouped statistics, e.g. {'lat': [-30, 0]}.")] = None,
) -> dict[str, Any]:
    """Summarize a saved result or complete Parquet shard set without merging files.

    Omit by and region for an overview. Grouped statistics count whole events
    separately by direction and start period. Duration is in input time steps.
    """
    with _MCP_IO_LOCK:
        res = _open_result(result_path)
        try:
            if by is not None or region is not None:
                if res.events is None:
                    raise ValueError("Grouped statistics require an event catalog.")
                stats = res.events.aggregate(by or "all", region=region)
                return {"result_path": result_path, "by": by or "all", "region": region,
                        "groups": _to_jsonable(stats.to_dict(orient="records"))}
            summary = res.summary()
            return {
                "result_path": result_path,
                "metadata": _to_jsonable(summary["metadata"]),
                "spatial_dims": summary["spatial_dims"],
                "spatial_shape": summary["spatial_shape"],
                "n_events": summary["n_events"],
                "spatial_counts": summary["spatial_counts"],
                "by_event_type": summary["by_event_type"],
                "by_category_max": summary["by_category_max"],
                "by_start_year": summary["by_start_year"],
                "duration": summary["duration"],
                "max_abs_intensity": _to_jsonable(summary["max_abs_intensity"]),
            }
        finally:
            res.close()


def _wrap_tool(fn: Any, err_cls: type[Exception] | None) -> Any:
    """Wrap a tool function so expected input/I/O failures surface as MCP ToolError."""

    read_only = fn in (inspect_dataset, query_events, summarize_result)

    @functools.wraps(fn)
    def _wrapped(*args: Any, **kwargs: Any) -> Any:
        try:
            if not read_only:
                return fn(*args, **kwargs)
            if _MCP_IO_LOCK.acquire(blocking=False):
                try:
                    return fn(*args, **kwargs)
                finally:
                    _MCP_IO_LOCK.release()

            # Keep netCDF/HDF5 and warning state isolated from a running detection.
            return _read_in_worker(fn, *args, **kwargs)
        except (LookupError, ValueError, TypeError, OSError, ImportError, NotImplementedError, MemoryError) as exc:
            if err_cls is None:
                raise
            raise err_cls(str(exc)) from exc

    return _wrapped


def create_mcp_server() -> Any:
    """Create and register the ``marine-extremes`` MCP server (supports MCP SDK v2 and v1)."""
    server_cls: Any = None
    tool_error_cls: type[Exception] | None = None
    try:
        from mcp.server.mcpserver import MCPServer
        from mcp.server.mcpserver.exceptions import ToolError

        server_cls, tool_error_cls = MCPServer, ToolError
    except ImportError:
        try:
            from mcp.server.fastmcp import FastMCP

            server_cls = FastMCP
            try:
                from mcp.server.fastmcp.exceptions import ToolError as FastToolError

                tool_error_cls = FastToolError
            except ImportError:
                pass
        except ImportError as exc:
            raise ImportError(
                "The optional `mcp` package is required for marine-extremes-mcp. "
                "Install it with: pip install 'marine-extremes[mcp]'"
            ) from exc

    server = server_cls(
        "marine-extremes",
        instructions=(
            "Use the marine-extremes Python package (https://github.com/Radianjayjay/marine-extremes). "
            "Python: import marine_extremes as mx. CLI: marine-extremes-run. "
            "Detect and analyze marine extremes. High/low correspond to heatwaves/cold spells for temperature. "
            "Use paths accessible on the MCP server. If it cannot reach the data, give the user commands for the target host. "
            "Existing results: use summarize_result or query_events directly. For Parquet shards pass one complete "
            "set (glob, directory or list), including companion event files for Zarr region jobs. "
            "Rank low events by ascending signed int_max. Durations are days for daily inputs and months for monthly inputs. "
            "When asked to inspect data, use inspect_dataset on the specified input only. Report candidate variables, "
            "units, date coverage, recommended_freq and notes. Resolve ambiguity with the user before detection. "
            "For a guided first run, start with a clickable link to the local docs/config-builder.html if available "
            "or https://radianjayjay.github.io/marine-extremes/docs/config-builder.html otherwise. "
            "Help fill in paths, variable, event direction and baseline. Ask for the copied AI prompt or downloaded "
            "config.yaml. Save pasted YAML without overwriting files. Preflight with marine-extremes-run config.yaml "
            "--dry-run using the actual filename on the data host, or provide that command if you cannot run it. "
            "Report estimated memory, scope and paths. After approval run the configuration directly unless a trial was requested. "
            "For an optional trial, confirm its scope, use a separate config and fresh outputs, explain the results and ask before running the original config. Skip unsolicited file searches. If the user prefers "
            "chat, collect only missing settings. Explain the reference period separately from the detection period. "
            "Check paths, units, dates and overwrite risks before execution. For short authorized jobs use run_config "
            "for YAML/JSON or detect_extremes for explicit arguments. Set event explicitly. Return output path, "
            "counts and warnings. For long jobs use marine-extremes-run config.yaml on a compute node or via PBS/Slurm. "
            "For arrays use --shard auto. For Zarr regions initialize once with --init-zarr --shards N, then run "
            "--shard auto --zarr-region per worker. Keep the same configuration throughout."
        ),
    )
    for fn in (inspect_dataset, run_config, detect_extremes, query_events, summarize_result):
        server.tool()(_wrap_tool(fn, tool_error_cls))
    return server


def main() -> None:
    """Entry point for the ``marine-extremes-mcp`` stdio server."""
    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument("--allow-root", action="append", type=Path,
                        help="Allow paths under this directory (repeatable, adds to MX_MCP_ALLOWED_ROOTS).")
    args = parser.parse_args()
    if args.allow_root:
        roots = os.getenv("MX_MCP_ALLOWED_ROOTS", "").split(os.pathsep)
        for root in args.allow_root:
            root = root.expanduser().resolve()
            if os.pathsep in str(root):
                parser.error("Allowed roots cannot contain the path separator.")
            roots.append(str(root))
        os.environ["MX_MCP_ALLOWED_ROOTS"] = os.pathsep.join(roots)
    create_mcp_server().run()


if __name__ == "__main__":
    main()
