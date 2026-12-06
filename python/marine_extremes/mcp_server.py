"""Optional lightweight stdio MCP server exposing marine-extremes tools to AI clients."""

from __future__ import annotations

import datetime as dt
import functools
import math
import threading
import warnings
from pathlib import Path
from typing import Annotated, Any, Literal

import numpy as np
import pandas as pd
import xarray as xr

import marine_extremes as mx
from marine_extremes.api import _normalize_event_mode
from marine_extremes.calendar import _is_cftime_obj, date_to_ymd_key, dates_to_yyyymmdd, encode_time_axis
from marine_extremes.cf import cf_auxiliary_vars, is_kelvin_units, resolve_time_dim, select_dataset_var
from marine_extremes.streaming import open_path_dataset

try:
    from pydantic import Field as _Field
except ImportError:  # pragma: no cover

    def _Field(*, description: str = "", **kwargs: Any) -> Any:
        return description


# MCP SDK v2 dispatches sync tools on anyio worker threads; serialize file I/O and warnings.catch_warnings.
_MCP_IO_LOCK = threading.Lock()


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
        return f"{val.year:04d}-{val.month:02d}-{val.day:02d}"
    if isinstance(val, dict):
        return {str(k): _to_jsonable(v) for k, v in val.items()}
    if isinstance(val, (list, tuple)):
        return [_to_jsonable(x) for x in val]
    if isinstance(val, np.ndarray):
        if np.issubdtype(val.dtype, np.datetime64) or np.issubdtype(val.dtype, np.timedelta64):
            return _to_jsonable(val[()]) if val.ndim == 0 else [_to_jsonable(x) for x in val]
        return _to_jsonable(val.tolist())
    return str(val)


def inspect_dataset(
    path: Annotated[str, _Field(description="Path, Zarr directory, or glob pattern to inspect.")],
    var: Annotated[str | None, _Field(description="Optional variable name, CF standard_name, or marine alias.")] = None,
    time_dim: Annotated[str | None, _Field(description="Time dimension name or 'auto' for CF inference.")] = "auto",
) -> dict[str, Any]:
    """Inspect NetCDF/Zarr variables, dimensions, time calendar, units, and CF recommendations."""
    with _MCP_IO_LOCK:
        ds, input_paths = open_path_dataset(path)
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
            except ValueError:
                pass

            time_range: dict[str, Any] | None = None
            if t_obj is not None and t_obj in target.coords:
                try:
                    try:
                        cal = encode_time_axis(target.coords[t_obj])
                    except ValueError as exc:
                        msg = str(exc)
                        if "same calendar day" in msg:
                            cal = encode_time_axis(target.coords[t_obj], check_freq_unique=False)
                            tips.append(
                                f"Time coordinate '{resolved_t}' has sub-daily steps (multiple timestamps per day); "
                                "resample to daily before detect_extremes(freq='daily')."
                            )
                        elif "missing calendar day" in msg:
                            try:
                                cal = encode_time_axis(target.coords[t_obj], freq="monthly")
                                tips.append(
                                    f"Time coordinate '{resolved_t}' has monthly steps; pass freq='monthly' to detect_extremes()."
                                )
                            except ValueError:
                                cal = encode_time_axis(target.coords[t_obj], check_freq_unique=False)
                                tips.append(
                                    f"Time coordinate '{resolved_t}' has missing calendar days ({msg}); "
                                    "reindex to a regular daily/monthly grid with NaN fill before detection."
                                )
                        else:
                            raise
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
                tips.append(f"Multidimensional coordinates {curvilinear} found; detect_extremes `region` requires 1D coords.")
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
    working_dtype: Annotated[Literal["auto", "float32", "float64"], _Field(description="Working tile precision passed to Rust ('auto' uses compact float32 tiles when applicable).")] = "auto",
    clim_dtype: Annotated[Literal["float32", "float64"], _Field(description="Storage dtype for clim/thresh grids ('float32' halves 4D MovingBaseline size; prefer .zarr for fastest 4D writes).")] = "float64",
    intensity_dtype: Annotated[Literal["float32", "float64"], _Field(description="Storage dtype for Hobday intensity anomaly grids (intensity_ts, intensity_high_ts, intensity_low_ts).")] = "float64",
    events_dtype: Annotated[Literal["float32", "float64"], _Field(description="Storage dtype for floating-point event metric columns (int_max, int_mean, int_cum, rates, p_*).")] = "float64",
    mat_layout: Annotated[Literal["v73", "detectc"], _Field(description="MATLAB v7.3 .mat layout when `out` ends with .mat ('v73' streams with CSR lookup; 'detectc' buffers an m_mhw-compatible MHW cell).")] = "v73",
    out_format: Annotated[Literal["netcdf", "mat", "mat_detectc", "zarr", "npz", "parquet", "feather", "csv", "csv_entries"] | None, _Field(description="Optional explicit output format override (for example 'csv_entries' for chronological 'YYYYMMDD-YYYYMMDD' and '5°N, 170°W' rows).")] = None,
    clim_out: Annotated[str | None, _Field(description="Optional lightweight .nc/.zarr climatology side output (seas, thresh_high, thresh_low, optional n_valid/trend) written in the same pass.")] = None,
    return_valid_count: Annotated[bool, _Field(description="Include per-DOY finite sample count n_valid (int32) in gridded outputs and clim_out.")] = False,
    io_strategy: Annotated[Literal["auto", "tile", "preread", "transpose_spool"], _Field(description="I/O strategy for file-backed inputs: 'auto', 'tile', 'preread', or 'transpose_spool' (Rust background double-buffered time-major spool with fused streaming transpose).")] = "auto",
    spool_dir: Annotated[str | None, _Field(description="Optional directory for temporary uncompressed spool strips under io_strategy='transpose_spool' (or 'auto' fallback). When omitted, prefers HPC node-local scratch ($SLURM_TMPDIR, $PBS_JOBFS, $LOCAL_SCRATCH) then local $TMPDIR or /tmp with >=1.15x free space over network mounts.")] = None,
    shard: Annotated[str | None, _Field(description="Optional 0-based spatial shard spec ('auto' for Slurm/PBS/MPI job arrays, or 'index/count' like '0/16'); outputs are auto-suffixed '.shard_XXXX_of_YYYY.ext' for lossless merging via `marine-extremes-merge`.")] = None,
    zarr_region: Annotated[bool, _Field(description="Write this shard directly into its exclusive region of a .zarr store pre-initialized by `mx.init_zarr_output` / `marine-extremes-run --init-zarr --shards N` (requires `shard`).")] = False,
    region: Annotated[dict[str, list[float]] | None, _Field(description="Optional 1D spatial subset mapping dim -> [min, max] (lon as [west, east]), e.g. {'lat': [-35, -25], 'lon': [145, 160]}. Matches lat/latitude, lon/longitude, and depth/lev aliases, converts 0-360/-180-180 longitudes, and wraps across 180 or 0 degrees.")] = None,
    sample_limit: Annotated[int, _Field(description="Maximum sample event rows returned in response (0..50).")] = 10,
) -> dict[str, Any]:
    """Detect high and low marine extremes (temperature MHW/MCS, salinity, pH, O2, pCO2/CO2, and other ocean scalars), write one self-contained file to ``out``, and return a compact summary. Use ``run_config`` for masks (including ``align_time='date'``) or ExternalClimatology."""
    if int(sample_limit) < 0:
        raise ValueError(f"sample_limit must be >= 0, got {sample_limit}")
    base = _build_baseline(
        baseline_type, baseline_start, baseline_end, moving_window_years,
        moving_center, moving_boundary, threshold_high, threshold_low, threshold_climatology,
        detrend_deseasonalize=detrend_deseasonalize,
    )
    det_period = (detect_start, detect_end) if (detect_start is not None or detect_end is not None) else None

    with _MCP_IO_LOCK:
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
                    clim_out=clim_out, io_strategy=io_strategy, spool_dir=spool_dir,
                    shard=shard, zarr_region=zarr_region, region=region,
                )

            k = min(int(sample_limit), 50, len(res.events) if res.events is not None else 0)
            chunk0 = next(res.events.iter_chunks(chunk_rows=k), None) if (res.events is not None and k > 0) else None
            sample_df = chunk0.slice(0, k).to_pandas() if chunk0 is not None else pd.DataFrame()
            return {
                "out_path": str(res.out_path or out),
                "n_events": len(res.events) if res.events is not None else 0,
                "spatial_dims": list(res.events.spatial_dims) if res.events is not None else [],
                "spatial_shape": list(res.events.spatial_shape) if res.events is not None else [],
                "metadata": _to_jsonable(res.metadata),
                "warnings": [str(w.message) for w in caught if issubclass(w.category, UserWarning)],
                "sample_events": _to_jsonable(sample_df.to_dict(orient="records")),
            }
        finally:
            if res is not None:
                res.close()


def _filter_events_df(
    df: pd.DataFrame,
    *,
    event_type_norm: str | None,
    min_duration: int | None,
    min_category: int | None,
    start_key: int | None,
    end_key: int | None,
) -> pd.DataFrame:
    if df.empty:
        return df
    mask = np.ones(len(df), dtype=bool)
    if event_type_norm is not None:
        mask &= df["event_type"].astype(str).to_numpy() == event_type_norm
    if min_duration is not None:
        mask &= df["duration"].to_numpy() >= min_duration
    if min_category is not None:
        mask &= df["category_max"].to_numpy() >= min_category
    if start_key is not None or end_key is not None:
        keys = dates_to_yyyymmdd(df["date_start"])
        if start_key is not None:
            mask &= keys >= start_key
        if end_key is not None:
            mask &= keys <= end_key
    return df.loc[mask]


def run_config(
    config_path: Annotated[str, _Field(description="Path to a marine-extremes config.yaml (or .json) holding every detect() setting. Template with bilingual comments: https://github.com/Radianjayjay/marine-extremes/blob/main/config.yaml")],
    shard: Annotated[str | None, _Field(description="Optional shard override ('auto' or 'index/count', e.g. '0/16') overriding the config file.")] = None,
    zarr_region: Annotated[bool | None, _Field(description="Optional zarr_region override for concurrent writes into a pre-initialized .zarr store.")] = None,
    sample_limit: Annotated[int, _Field(description="Maximum sample event rows returned in response (0..50).")] = 10,
) -> dict[str, Any]:
    """Run detection from one config file (same settings as the marine-extremes-run CLI) and return a compact summary."""
    if int(sample_limit) < 0:
        raise ValueError(f"sample_limit must be >= 0, got {sample_limit}")
    with _MCP_IO_LOCK:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", UserWarning)
            res = mx.run_from_config(config_path, shard=shard, zarr_region=zarr_region)
        try:
            k = min(int(sample_limit), 50, len(res.events) if res.events is not None else 0)
            chunk0 = next(res.events.iter_chunks(chunk_rows=k), None) if (res.events is not None and k > 0) else None
            sample_df = chunk0.slice(0, k).to_pandas() if chunk0 is not None else pd.DataFrame()
            return {
                "out_path": str(res.out_path) if res.out_path is not None else None,
                "n_events": len(res.events) if res.events is not None else 0,
                "spatial_dims": list(res.events.spatial_dims) if res.events is not None else [],
                "spatial_shape": list(res.events.spatial_shape) if res.events is not None else [],
                "metadata": _to_jsonable(res.metadata),
                "warnings": [str(w.message) for w in caught if issubclass(w.category, UserWarning)],
                "sample_events": _to_jsonable(sample_df.to_dict(orient="records")),
            }
        finally:
            res.close()


def query_events(
    result_path: Annotated[str, _Field(description="Saved marine-extremes output file (.nc, .mat, .zarr, .npz, .parquet, .feather, .csv).")],
    coords: Annotated[dict[str, Any] | None, _Field(description="Physical coordinates per spatial dim for O(1) CSR lookup (nearest match for numeric coords, exact for string coords; e.g., {'lat': -30.0, 'lon': 150.0}).")] = None,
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
    """Query events from a saved result by O(1) grid coordinate/index or bounded chunked filtering."""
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
        res = mx.open(result_path)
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
                "result_path": str(result_path),
                "spatial_dims": list(ev.spatial_dims),
                "total_matched": total_matched,
                "returned": len(out_df),
                "truncated": total_matched > len(out_df),
                "events": _to_jsonable(out_df.to_dict(orient="records")),
            }
        finally:
            res.close()


def summarize_result(
    result_path: Annotated[str, _Field(description="Saved marine-extremes output file to summarize.")],
) -> dict[str, Any]:
    """Summarize metadata, spatial event counts, categories, and yearly distribution for a saved result."""
    with _MCP_IO_LOCK:
        res = mx.open(result_path)
        try:
            summary = res.summary()
            return {
                "result_path": str(result_path),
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


def _wrap_tool(fn: Any, err_cls: type[Exception]) -> Any:
    """Wrap a tool function so expected input/I/O failures surface as MCP ToolError."""

    @functools.wraps(fn)
    def _wrapped(*args: Any, **kwargs: Any) -> Any:
        try:
            return fn(*args, **kwargs)
        except (LookupError, ValueError, TypeError, OSError, ImportError, NotImplementedError, MemoryError) as exc:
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
            "Detect and summarize upper-tail ('high') and lower-tail ('low') extremes across seawater temperature "
            "(MHWs/MCSs, aliases 'mhw'/'mcs'), salinity, pH, dissolved oxygen (hypoxia), CO2/pCO2, and chlorophyll. "
            "Write gridded detections to `out`. Supports daily and monthly inputs (`freq='daily'|'monthly'`), "
            "percentile or standard-deviation thresholds (`threshold_method='percentile'|'std'`), 1D `region` "
            "subsetting with dim aliases and longitude wraparound, and `out_format='csv_entries'` for chronological "
            "human-readable rows. "
            "Only call `inspect_dataset` when the user asks to inspect a file or already gave explicit parameters "
            "for a direct `detect_extremes` call. "
            "Gridded `intensity_ts`, `intensity_high_ts`, and `intensity_low_ts` store Hobday anomalies (`value - clim`), "
            "while `int_*_rel_thresh` event columns store threshold exceedance. For 'low' events, intensity metrics and "
            "gridded category/intensity series are negative (sort ascending to rank strongest), while `int_std`, `int_var`, "
            "`rate_onset`, `rate_decline`, and `category_max` are positive magnitudes. "
            "Use `clim_dtype='float32'` (and `.zarr` for fastest writes) on 4D `MovingBaseline`, and avoid multi-decade "
            "high-resolution global runs inside an MCP call to prevent client timeouts. "
            "When the user has no explicit parameters, do NOT open, inspect, or search for the data file first. Ask one "
            "question about how and where the job runs: whether the agent runs it here via `run_config` or prepares "
            "config.yaml plus paste-ready commands, and whether it runs on this node or through PBS (`qsub`) / Slurm (`sbatch`) "
            "(submit the job instead of running large grids on a login node; for multi-node arrays use native "
            "`marine-extremes-run config.yaml --shard auto` + `marine-extremes-merge`, or `--init-zarr --shards N` + `--zarr-region`). Then send the hosted config-builder page "
            "immediately (https://radianjayjay.github.io/marine-extremes/docs/config-builder.html); for offline or local "
            "use, copy docs/config-builder.html "
            "(https://raw.githubusercontent.com/Radianjayjay/marine-extremes/main/docs/config-builder.html) and pre-fill "
            "the data path verbatim plus any settings already given. Whenever the user can open a web page or local HTML "
            "file, collect science settings through that page instead of popups or chat questions. "
            "The user selects daily or monthly scale, variable, dates, and remaining options on the page (English default "
            "with a Chinese toggle at the top right) and returns one config.yaml. Fall back to short multiple-choice "
            "rounds (client popups if available, otherwise numbered chat questions) only when the user cannot open the "
            "page or declines it: time scale and variable, event span, direction, baseline/threshold rule, compat (daily), "
            "output format, then one final advanced-settings question. "
            "Check the returned config text (out vs data, date format; baseline period is independent of the event span), "
            "then run it with `run_config`. `mx.detect` validates variable names, units, and date coverage at run time; "
            "relay any error and update the single config file with the user."
        ),
    )
    for fn in (inspect_dataset, run_config, detect_extremes, query_events, summarize_result):
        server.tool()(_wrap_tool(fn, tool_error_cls) if tool_error_cls is not None else fn)
    return server


def main() -> None:
    """Entry point for the ``marine-extremes-mcp`` stdio server."""
    create_mcp_server().run()


if __name__ == "__main__":
    main()
