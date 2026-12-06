"""Zero-communication spatial sharding, lossless shard merging, and Zarr concurrent region writes."""

from __future__ import annotations

import argparse
import csv
import glob as glob_mod
import hashlib
import json
import math
import os
import re
import shutil
import sys
import warnings
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pyarrow as pa
import pyarrow.ipc as pa_ipc
import pyarrow.parquet as pq
import xarray as xr

from marine_extremes.catalog import is_str_dtype, to_str_list
from marine_extremes.io.common import (
    ALL_GRID_VAR_NAMES,
    CATEGORY_MISSING,
    OutputSpec,
    _cleanup_path,
    _common_meta_attrs,
    _compute_bounded_chunks,
    _decode_csr_counts,
    _deserialize_spatial_coords,
    _encode_csr_counts,
    _replace_directory,
    _serialize_spatial_coords,
    _staging_path,
    _str_to_s1_2d,
    detect_file_format,
    grid_var_attrs,
    resolve_out_format,
)
from marine_extremes.io.netcdf import _write_nc_spatial_coords
from marine_extremes.io.tabular import _PARQUET_ROW_GROUP_ROWS, _parquet_writer_kwargs
from marine_extremes.streaming import open_data_input, validate_output_path

SHARD_META_KEYS: frozenset[str] = frozenset(
    {
        "shard_index",
        "shard_count",
        "shard_flat_start",
        "shard_flat_end",
        "shard_total_pixels",
        "shard_outer_start",
        "shard_outer_end",
        "shard_spatial_shape",
        "shard_spatial_dims",
        "shard_config_hash",
    }
)

_SHARD_FILENAME_RE = re.compile(r"\.shard_(\d+)_of_(\d+)(?:\.[^.]+)?$")


@dataclass(frozen=True)
class ShardSpec:
    """Zero-based spatial shard specification (``0 <= index < count``)."""

    index: int
    count: int

    def __post_init__(self) -> None:
        if isinstance(self.index, bool) or isinstance(self.count, bool):
            raise TypeError("ShardSpec index and count must be integers.")
        if not isinstance(self.index, int) or not isinstance(self.count, int):
            raise TypeError("ShardSpec index and count must be integers.")
        if self.count < 1:
            raise ValueError(f"Shard count must be >= 1, got {self.count}.")
        if not (0 <= self.index < self.count):
            raise ValueError(f"Shard index must satisfy 0 <= index < count ({self.count}), got {self.index}.")

    def __str__(self) -> str:
        return f"{self.index}/{self.count}"


@dataclass(frozen=True)
class ShardBounds:
    """Resolved spatial partition bounds for one shard."""

    shard: ShardSpec
    full_spatial_shape: tuple[int, ...]
    total_pixels: int
    outer_start: int | None
    outer_end: int | None
    flat_start: int
    flat_end: int
    is_outer_aligned: bool

    @property
    def n_pixels(self) -> int:
        return self.flat_end - self.flat_start


def _parse_pbs_array_range(raw: str) -> tuple[int, int, int] | None:
    """Parse PBS_ARRAY_RANGE like '1-16' or '0-15:2' into (start, end, step)."""
    s = raw.strip()
    m = re.match(r"^(\d+)\s*-\s*(\d+)(?:\s*:\s*(\d+))?$", s)
    if not m:
        return None
    start, end = int(m.group(1)), int(m.group(2))
    step = int(m.group(3)) if m.group(3) else 1
    if step < 1 or end < start:
        return None
    return start, end, step


def detect_scheduler_shard() -> ShardSpec:
    """Detect zero-based ``ShardSpec`` from Slurm, PBS, or MPI job environment variables."""
    env = os.environ

    # 1. Slurm job array
    slurm_id_raw = env.get("SLURM_ARRAY_TASK_ID", "").strip()
    if slurm_id_raw:
        task_id = int(slurm_id_raw)
        task_min = int(env.get("SLURM_ARRAY_TASK_MIN", "0").strip() or "0")
        task_step = int(env.get("SLURM_ARRAY_TASK_STEP", "1").strip() or "1")
        if task_step < 1:
            raise ValueError(f"Invalid SLURM_ARRAY_TASK_STEP={task_step}.")
        offset = task_id - task_min
        if offset < 0 or offset % task_step != 0:
            raise ValueError(
                f"SLURM_ARRAY_TASK_ID={task_id} is inconsistent with "
                f"SLURM_ARRAY_TASK_MIN={task_min}, SLURM_ARRAY_TASK_STEP={task_step}."
            )
        index = offset // task_step
        count_raw = env.get("SLURM_ARRAY_TASK_COUNT", "").strip()
        if count_raw:
            count = int(count_raw)
        else:
            max_raw = env.get("SLURM_ARRAY_TASK_MAX", "").strip()
            if not max_raw:
                raise ValueError(
                    "SLURM_ARRAY_TASK_ID is set, but neither SLURM_ARRAY_TASK_COUNT nor SLURM_ARRAY_TASK_MAX is set."
                )
            task_max = int(max_raw)
            count = ((task_max - task_min) // task_step) + 1
        return ShardSpec(index=index, count=count)

    # 2. PBS job array
    pbs_id_raw = env.get("PBS_ARRAY_INDEX", "").strip() or env.get("PBS_ARRAYID", "").strip()
    if pbs_id_raw:
        raw_idx = int(pbs_id_raw)
        pbs_min_raw = env.get("PBS_ARRAY_MIN", "").strip()
        pbs_range_raw = env.get("PBS_ARRAY_RANGE", "").strip()
        range_parsed = _parse_pbs_array_range(pbs_range_raw) if pbs_range_raw else None
        pbs_step = range_parsed[2] if range_parsed is not None else 1
        if pbs_min_raw:
            pbs_min = int(pbs_min_raw)
        elif range_parsed is not None:
            pbs_min = range_parsed[0]
        else:
            # Standard PBS array indices are 1-based.
            pbs_min = 1
        offset = raw_idx - pbs_min
        if offset < 0 or offset % pbs_step != 0:
            hint = " (set PBS_ARRAY_MIN=0 for 0-based PBS arrays)" if (raw_idx == 0 and pbs_min == 1) else ""
            raise ValueError(
                f"PBS array index {raw_idx} is inconsistent with start={pbs_min}, step={pbs_step}{hint}."
            )
        index = offset // pbs_step
        count_raw = env.get("MX_SHARD_COUNT", "").strip()
        if count_raw:
            count = int(count_raw)
        elif range_parsed is not None:
            r_start, r_end, r_step = range_parsed
            count = ((r_end - r_start) // r_step) + 1
        else:
            raise ValueError(
                "PBS array index detected (PBS_ARRAY_INDEX/PBS_ARRAYID), but MX_SHARD_COUNT is not set."
            )
        return ShardSpec(index=index, count=count)

    # 3. MPI / srun rank & size
    for rank_var, size_var in (
        ("OMPI_COMM_WORLD_RANK", "OMPI_COMM_WORLD_SIZE"),
        ("PMI_RANK", "PMI_SIZE"),
        ("SLURM_PROCID", "SLURM_NTASKS"),
    ):
        r_raw = env.get(rank_var, "").strip()
        s_raw = env.get(size_var, "").strip()
        if r_raw or s_raw:
            if not (r_raw and s_raw):
                raise ValueError(f"Both {rank_var} and {size_var} must be set for MPI/srun auto-sharding.")
            return ShardSpec(index=int(r_raw), count=int(s_raw))

    raise ValueError(
        "shard='auto' could not detect scheduler array environment variables "
        "(checked Slurm SLURM_ARRAY_TASK_ID/SLURM_PROCID, PBS PBS_ARRAY_INDEX/PBS_ARRAYID, "
        "and MPI OMPI_COMM_WORLD_RANK/PMI_RANK)."
    )


def parse_shard(shard: str | tuple[int, int] | Sequence[int] | ShardSpec | None) -> ShardSpec | None:
    """Parse a shard specification from ``'auto'``, ``'i/N'``, ``(i, N)``, or ``ShardSpec``."""
    if shard is None:
        return None
    if isinstance(shard, ShardSpec):
        return shard
    if isinstance(shard, str):
        s = shard.strip()
        if not s:
            raise ValueError("shard string must be non-empty (expected 'auto' or 'index/count').")
        if s.lower() == "auto":
            return detect_scheduler_shard()
        parts = s.split("/")
        if len(parts) != 2:
            raise ValueError(f"Invalid shard specification {shard!r}; expected 'auto' or 'index/count' (e.g. '0/16').")
        try:
            idx = int(parts[0].strip())
            cnt = int(parts[1].strip())
        except ValueError as exc:
            raise ValueError(f"Invalid integer in shard specification {shard!r}.") from exc
        return ShardSpec(index=idx, count=cnt)
    if isinstance(shard, Sequence) and not isinstance(shard, (bytes, bytearray)):
        if len(shard) != 2:
            raise ValueError(f"shard tuple/sequence must have length 2 (index, count), got {shard!r}.")
        a, b = shard[0], shard[1]
        if isinstance(a, bool) or isinstance(b, bool) or not isinstance(a, (int, np.integer)) or not isinstance(b, (int, np.integer)):
            raise TypeError(f"shard tuple elements must be integers, got {shard!r}.")
        return ShardSpec(index=int(a), count=int(b))
    raise TypeError(f"Unsupported shard type {type(shard).__name__}; expected str, (index, count), ShardSpec, or None.")


def compute_shard_spatial_bounds(
    spatial_shape: tuple[int, ...],
    shard: ShardSpec,
    *,
    allow_outer_split: bool = True,
) -> ShardBounds:
    """Partition ``spatial_shape`` into contiguous bounds for ``shard``.

    When ``allow_outer_split=True``, ``spatial_shape`` is non-empty, and ``spatial_shape[0] >= shard.count``,
    partitions cleanly along contiguous rows of axis 0 (yielding aligned Zarr/NetCDF slices and contiguous
    CSR offsets). Otherwise falls back to contiguous flat pixel bounds ``[flat_start, flat_end)``.
    """
    total_pixels = int(math.prod(spatial_shape)) if spatial_shape else 1
    if allow_outer_split and spatial_shape and spatial_shape[0] >= shard.count:
        n0 = int(spatial_shape[0])
        stride = int(math.prod(spatial_shape[1:])) if len(spatial_shape) > 1 else 1
        q, r = divmod(n0, shard.count)
        outer_start = shard.index * q + min(shard.index, r)
        outer_end = (shard.index + 1) * q + min(shard.index + 1, r)
        return ShardBounds(
            shard=shard,
            full_spatial_shape=tuple(int(x) for x in spatial_shape),
            total_pixels=total_pixels,
            outer_start=outer_start,
            outer_end=outer_end,
            flat_start=outer_start * stride,
            flat_end=outer_end * stride,
            is_outer_aligned=True,
        )
    q, r = divmod(total_pixels, shard.count)
    flat_start = shard.index * q + min(shard.index, r)
    flat_end = (shard.index + 1) * q + min(shard.index + 1, r)
    return ShardBounds(
        shard=shard,
        full_spatial_shape=tuple(int(x) for x in spatial_shape),
        total_pixels=total_pixels,
        outer_start=None,
        outer_end=None,
        flat_start=flat_start,
        flat_end=flat_end,
        is_outer_aligned=False,
    )


def shard_output_path(path: Path, shard: ShardSpec) -> Path:
    """Format a shard-specific output path: ``stem.shard_{index:04d}_of_{count:04d}.ext``."""
    p = Path(path)
    tag = f".shard_{shard.index:04d}_of_{shard.count:04d}"
    if p.suffix:
        return p.with_name(f"{p.stem}{tag}{p.suffix}")
    return p.with_name(f"{p.name}{tag}")


def zarr_region_events_path(zarr_path: Path, shard: ShardSpec) -> Path:
    """Companion per-shard Parquet path for events written during ``zarr_region=True``."""
    return shard_output_path(Path(zarr_path).with_suffix(".parquet"), shard)


def _normalize_hash_value(val: Any) -> Any:
    if val is None or isinstance(val, (bool, int, str)):
        return val
    if isinstance(val, (float, np.floating)):
        f = float(val)
        return None if (math.isnan(f) or math.isinf(f)) else f
    if isinstance(val, np.integer):
        return int(val)
    if isinstance(val, (tuple, list)):
        return [_normalize_hash_value(x) for x in val]
    if isinstance(val, dict):
        return {str(k): _normalize_hash_value(v) for k, v in sorted(val.items(), key=lambda kv: str(kv[0]))}
    return str(val)


def compute_shard_config_hash(params: dict[str, Any]) -> str:
    """Compute a deterministic SHA-256 hex digest of run-defining detection parameters."""
    canonical = json.dumps(_normalize_hash_value(params), sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def shard_metadata_dict(
    bounds: ShardBounds,
    spatial_dims: tuple[str, ...],
    config_hash: str,
) -> dict[str, Any]:
    """Build canonical shard metadata fields embedded in shard results and files."""
    return {
        "shard_index": int(bounds.shard.index),
        "shard_count": int(bounds.shard.count),
        "shard_flat_start": int(bounds.flat_start),
        "shard_flat_end": int(bounds.flat_end),
        "shard_total_pixels": int(bounds.total_pixels),
        "shard_outer_start": int(bounds.outer_start) if bounds.outer_start is not None else None,
        "shard_outer_end": int(bounds.outer_end) if bounds.outer_end is not None else None,
        "shard_spatial_shape": list(bounds.full_spatial_shape),
        "shard_spatial_dims": list(spatial_dims),
        "shard_config_hash": str(config_hash),
    }


# ============================================================================
# M3.4: Zarr zero-merge concurrent region initialization & validation
# ============================================================================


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
    clim_dtype: Literal["float64", "float32"] = "float64",
    intensity_dtype: Literal["float64", "float32"] = "float64",
    events_dtype: Literal["float64", "float32"] = "float64",
) -> Path:
    """Pre-initialize a full-grid ``.zarr`` store with chunk boundaries strictly aligned to ``shard_count`` shards.

    Each shard launched with ``detect(..., out=out, shard=..., zarr_region=True)`` writes directly into
    its exclusive spatial region without chunk sharing or post-merge copying.
    """
    import dask.array as da_mod

    from marine_extremes.api import (
        _apply_region,
        _collect_source_paths,
        _normalize_event_mode,
        _resolve_float_dtype,
    )
    from marine_extremes.baselines import (
        DetrendedBaseline,
        ExternalClimatology,
        FixedThreshold,
        MovingBaseline,
        normalize_baseline,
    )
    from marine_extremes.calendar import coerce_time_for_zarr, datetime64_resolution, encode_time_axis

    if isinstance(shard_count, bool) or not isinstance(shard_count, int) or shard_count < 1:
        raise ValueError(f"shard_count must be an integer >= 1, got {shard_count!r}.")

    out_path = Path(out)
    fmt = resolve_out_format(out_path)
    if fmt != "zarr":
        raise ValueError(f"init_zarr_output requires a .zarr output path, got '{out_path}'.")
    validate_output_path(out_path, _collect_source_paths(data))

    ev_mode = _normalize_event_mode(event)
    base = normalize_baseline(baseline)
    if return_valid_count and isinstance(base, (FixedThreshold, ExternalClimatology)):
        raise ValueError(
            "return_valid_count=True requires a climatology-producing baseline "
            "(FixedBaseline, DetrendedBaseline, or MovingBaseline)."
        )
    clim_out_dtype = _resolve_float_dtype(clim_dtype, "clim_dtype")
    int_out_dtype = _resolve_float_dtype(intensity_dtype, "intensity_dtype")
    ev_out_dtype = _resolve_float_dtype(events_dtype, "events_dtype")

    opened = open_data_input(
        data, var=var, time=time, time_dim=time_dim, squeeze_singleton=squeeze_singleton
    )
    tmp_path = _staging_path(out_path, object())
    try:
        if region is not None:
            _apply_region(opened, region, None)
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
        moving_years = (
            np.unique(cal_det.years).astype(np.int32)
            if isinstance(base, MovingBaseline)
            else None
        )

        primary_write_clim = bool(return_clim) and produces_clim
        primary_write_nv = bool(return_valid_count) and produces_clim
        eff_return_int = bool(return_intensity_ts)
        metadata: dict[str, Any] = {
            "variable": opened.da.name or var or "value",
            "units": str(opened.da.attrs.get("units", "")),
            "event": ev_mode,
            "baseline": repr(base),
            "calendar": cal_full.calendar,
            "date_resolution": datetime64_resolution(cal_det.raw_time, cal_det.is_cftime),
            "freq": freq,
            "clim_dtype": str(clim_out_dtype),
            "intensity_dtype": str(int_out_dtype),
            "events_dtype": str(ev_out_dtype),
            "out_format": "zarr",
            "zarr_region_init": True,
            "zarr_shard_count": shard_count,
        }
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
            write_trend=produces_trend,
            write_events=False,
            events_dtype=ev_out_dtype,
            attrs=metadata,
        )

        # Compute GCD of all shard outer-dimension widths so NO two shards ever share a Zarr chunk file.
        all_bounds = [
            compute_shard_spatial_bounds(opened.spatial_shape, ShardSpec(i, shard_count))
            for i in range(shard_count)
        ]
        outer_widths = [int(b.outer_end) - int(b.outer_start) for b in all_bounds if b.outer_start is not None and b.outer_end is not None]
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
        data_vars: dict[str, xr.DataArray] = {}
        for name, dims, shape, dt, fill in spec.grid_var_specs():
            chunks = _shard_aligned_zarr_chunks(shape, dt.itemsize, outer_gcd) if shape else ()
            data_vars[name] = xr.DataArray(
                da_mod.full(shape, fill, chunks=chunks, dtype=dt),
                dims=dims,
                name=name,
                attrs=grid_var_attrs(name, units_str),
            )

        out_path.parent.mkdir(parents=True, exist_ok=True)
        xr.Dataset(data_vars, coords=coords, attrs=safe_attrs).to_zarr(
            tmp_path, compute=False, mode="w", consolidated=False
        )
        _replace_directory(tmp_path, out_path)
        return out_path
    except BaseException:
        _cleanup_path(tmp_path)
        raise
    finally:
        opened.close()


def validate_zarr_region_store(
    zarr_path: Path,
    bounds: ShardBounds,
    spatial_dims: tuple[str, ...],
    expected_var_specs: Sequence[tuple[str, tuple[int, ...], np.dtype]],
) -> None:
    """Verify a pre-initialized ``.zarr`` store matches shard grid shape, variable shapes/dtypes, and chunk alignment."""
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
    root = zarr.open_group(str(zarr_path), mode="r")
    store_dims = tuple(json.loads(root.attrs.get("marine_extremes_spatial_dims", "[]")))
    store_shape = tuple(json.loads(root.attrs.get("marine_extremes_spatial_shape", "[]")))
    if store_dims != spatial_dims or store_shape != bounds.full_spatial_shape:
        raise ValueError(
            f"Initialized Zarr store grid {dict(zip(store_dims, store_shape, strict=False))} "
            f"does not match data grid {dict(zip(spatial_dims, bounds.full_spatial_shape, strict=False))}."
        )
    store_shards = root.attrs.get("marine_extremes_shard_count")
    if store_shards is not None and int(store_shards) != bounds.shard.count:
        raise ValueError(
            f"Initialized Zarr store expects {int(store_shards)} shards, but got shard {bounds.shard}."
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
        if bounds.outer_start % outer_chunk != 0 or (bounds.outer_end < full_n0 and bounds.outer_end % outer_chunk != 0):
            raise ValueError(
                f"Zarr variable '{vname}' outer chunk size {outer_chunk} is not aligned to shard "
                f"{bounds.shard} row range [{bounds.outer_start}, {bounds.outer_end}); "
                "re-initialize with mx.init_zarr_output(..., shard_count=...)."
            )


# ============================================================================
# M3.3: Lossless shard merging (Parquet, NetCDF, Feather, CSV, Zarr)
# ============================================================================


@dataclass
class _ShardInfo:
    path: Path
    index: int
    count: int
    flat_start: int
    flat_end: int
    total_pixels: int
    outer_start: int | None
    outer_end: int | None
    spatial_dims: tuple[str, ...]
    full_spatial_shape: tuple[int, ...]
    shard_spatial_shape: tuple[int, ...]
    spatial_coords: dict[str, np.ndarray]
    config_hash: str
    metadata: dict[str, Any]
    summary: dict[str, Any] | None = None
    clim_out: str | None = None


def _resolve_shard_inputs(inputs: str | Path | Sequence[str | Path]) -> list[Path]:
    if isinstance(inputs, (str, Path)):
        s = str(inputs)
        if any(ch in s for ch in ("*", "?", "[")):
            matched = sorted(glob_mod.glob(s))
            if not matched:
                raise FileNotFoundError(f"No shard files matched glob pattern: {s!r}")
            paths = [Path(m) for m in matched]
        else:
            p = Path(s)
            if not p.exists():
                raise FileNotFoundError(f"Shard path does not exist: {p}")
            paths = [p]
    else:
        paths = []
        for item in inputs:
            s = str(item)
            if any(ch in s for ch in ("*", "?", "[")):
                matched = sorted(glob_mod.glob(s))
                if not matched:
                    raise FileNotFoundError(f"No shard files matched glob pattern: {s!r}")
                paths.extend(Path(m) for m in matched)
            else:
                p = Path(s)
                if not p.exists():
                    raise FileNotFoundError(f"Shard path does not exist: {p}")
                paths.append(p)
    if not paths:
        raise ValueError("merge_shards requires at least one shard input path.")
    return paths


def _extract_shard_info_from_meta(
    path: Path,
    meta: dict[str, Any],
    *,
    shard_spatial_dims: tuple[str, ...],
    shard_spatial_shape: tuple[int, ...],
    spatial_coords: dict[str, np.ndarray],
    summary: dict[str, Any] | None = None,
) -> _ShardInfo:
    if "shard_index" not in meta or "shard_count" not in meta:
        raise ValueError(f"File '{path}' is missing shard metadata (shard_index / shard_count).")
    idx = int(meta["shard_index"])
    cnt = int(meta["shard_count"])
    ShardSpec(idx, cnt)  # validate bounds
    flat_start = int(meta["shard_flat_start"])
    flat_end = int(meta["shard_flat_end"])
    total_pixels = int(meta["shard_total_pixels"])
    outer_start = None if meta.get("shard_outer_start") is None else int(meta["shard_outer_start"])
    outer_end = None if meta.get("shard_outer_end") is None else int(meta["shard_outer_end"])
    raw_full_shape = meta.get("shard_spatial_shape")
    if isinstance(raw_full_shape, str):
        raw_full_shape = json.loads(raw_full_shape)
    full_shape = tuple(int(x) for x in raw_full_shape) if raw_full_shape is not None else shard_spatial_shape
    raw_dims = meta.get("shard_spatial_dims")
    if isinstance(raw_dims, str):
        raw_dims = json.loads(raw_dims)
    dims = tuple(str(x) for x in raw_dims) if raw_dims is not None else shard_spatial_dims
    cfg_hash = str(meta.get("shard_config_hash", ""))
    clim_out = meta.get("clim_out")
    return _ShardInfo(
        path=path,
        index=idx,
        count=cnt,
        flat_start=flat_start,
        flat_end=flat_end,
        total_pixels=total_pixels,
        outer_start=outer_start,
        outer_end=outer_end,
        spatial_dims=dims,
        full_spatial_shape=full_shape,
        shard_spatial_shape=shard_spatial_shape,
        spatial_coords=spatial_coords,
        config_hash=cfg_hash,
        metadata=dict(meta),
        summary=summary,
        clim_out=str(clim_out) if clim_out is not None else None,
    )


def _coords_equal(a: np.ndarray, b: np.ndarray) -> bool:
    if a.shape != b.shape or a.dtype != b.dtype:
        return False
    if is_str_dtype(a.dtype):
        return to_str_list(a.tolist()) == to_str_list(b.tolist())
    return bool(np.array_equal(a, b, equal_nan=True) if np.issubdtype(a.dtype, np.floating) else np.array_equal(a, b))


def _validate_and_order_shards(infos: list[_ShardInfo]) -> tuple[list[_ShardInfo], dict[str, np.ndarray]]:
    """Validate completeness, non-duplication, config hash, and spatial continuity; return ordered shards + full coords."""
    if not infos:
        raise ValueError("No shards provided to merge_shards.")
    expected_count = infos[0].count
    for inf in infos[1:]:
        if inf.count != expected_count:
            raise ValueError(
                f"Inconsistent shard_count: '{infos[0].path}' has {expected_count}, '{inf.path}' has {inf.count}."
            )

    by_idx: dict[int, _ShardInfo] = {}
    for inf in infos:
        if inf.index in by_idx:
            raise ValueError(
                f"Duplicate shard index {inf.index} found in '{by_idx[inf.index].path}' and '{inf.path}'."
            )
        by_idx[inf.index] = inf

    missing = [i for i in range(expected_count) if i not in by_idx]
    if missing:
        raise ValueError(f"Missing shard(s) {missing} out of {expected_count}; cannot merge incomplete shard set.")

    ordered = [by_idx[i] for i in range(expected_count)]
    ref = ordered[0]
    for inf in ordered[1:]:
        if inf.config_hash != ref.config_hash:
            raise ValueError(
                f"Shard config hash mismatch between shard 0 ('{ref.path}': {ref.config_hash[:12]}) "
                f"and shard {inf.index} ('{inf.path}': {inf.config_hash[:12]}); "
                "all shards must come from the same detection configuration."
            )
        if inf.spatial_dims != ref.spatial_dims or inf.full_spatial_shape != ref.full_spatial_shape:
            raise ValueError(
                f"Spatial grid mismatch between shard 0 ({ref.spatial_dims}={ref.full_spatial_shape}) "
                f"and shard {inf.index} ({inf.spatial_dims}={inf.full_spatial_shape})."
            )
        if inf.total_pixels != ref.total_pixels:
            raise ValueError(
                f"total_pixels mismatch between shard 0 ({ref.total_pixels}) and shard {inf.index} ({inf.total_pixels})."
            )
        if (inf.outer_start is None) != (ref.outer_start is None):
            raise ValueError("Mixed outer-aligned and flat-split shards cannot be merged.")

    # Verify contiguous flat coverage [0, total_pixels)
    cursor = 0
    for inf in ordered:
        if inf.flat_start != cursor or inf.flat_end < inf.flat_start:
            raise ValueError(
                f"Non-contiguous shard pixel range at shard {inf.index}: "
                f"expected flat_start={cursor}, got [{inf.flat_start}, {inf.flat_end})."
            )
        cursor = inf.flat_end
    if cursor != ref.total_pixels:
        raise ValueError(f"Shards cover {cursor} pixels, expected {ref.total_pixels}.")

    # Reconstruct and validate full spatial coordinates
    full_coords: dict[str, np.ndarray] = {}
    is_outer = ref.outer_start is not None and bool(ref.spatial_dims)
    if is_outer:
        outer_dim = ref.spatial_dims[0]
        row_cursor = 0
        outer_parts: list[np.ndarray] = []
        for inf in ordered:
            assert inf.outer_start is not None and inf.outer_end is not None
            if inf.outer_start != row_cursor:
                raise ValueError(
                    f"Non-contiguous outer row range at shard {inf.index}: "
                    f"expected {row_cursor}, got [{inf.outer_start}, {inf.outer_end})."
                )
            row_cursor = inf.outer_end
            outer_parts.append(inf.spatial_coords[outer_dim])
            for d in ref.spatial_dims[1:]:
                if not _coords_equal(ref.spatial_coords[d], inf.spatial_coords[d]):
                    raise ValueError(f"Coordinate mismatch along '{d}' between shard 0 and shard {inf.index}.")
        if row_cursor != ref.full_spatial_shape[0]:
            raise ValueError(f"Shards cover {row_cursor} rows along '{outer_dim}', expected {ref.full_spatial_shape[0]}.")
        full_coords[outer_dim] = np.concatenate(outer_parts, axis=0)
        for d in ref.spatial_dims[1:]:
            full_coords[d] = ref.spatial_coords[d]
    else:
        for d in ref.spatial_dims:
            for inf in ordered[1:]:
                if not _coords_equal(ref.spatial_coords[d], inf.spatial_coords[d]):
                    raise ValueError(f"Coordinate mismatch along '{d}' between shard 0 and shard {inf.index}.")
            full_coords[d] = ref.spatial_coords[d]

    return ordered, full_coords


def _merge_metadata_dicts(ordered: list[_ShardInfo], *, clim_out_path: Path | None = None) -> dict[str, Any]:
    merged = {k: v for k, v in ordered[0].metadata.items() if k not in SHARD_META_KEYS}
    merged.pop("timing_breakdown", None)
    crossed = sum(int(inf.metadata.get("crossed_threshold_steps", 0) or 0) for inf in ordered)
    degen = sum(int(inf.metadata.get("degenerate_threshold_steps", 0) or 0) for inf in ordered)
    if crossed > 0:
        merged["crossed_threshold_steps"] = crossed
    else:
        merged.pop("crossed_threshold_steps", None)
    if degen > 0:
        merged["degenerate_threshold_steps"] = degen
    else:
        merged.pop("degenerate_threshold_steps", None)
    if clim_out_path is not None:
        merged["clim_out"] = str(clim_out_path)
    else:
        merged.pop("clim_out", None)
    return merged


def _merge_parquet_summaries(
    ordered: list[_ShardInfo],
    merged_offsets: np.ndarray,
    spatial_dims: tuple[str, ...],
    full_spatial_shape: tuple[int, ...],
) -> dict[str, Any] | None:
    if any(inf.summary is None for inf in ordered):
        return None
    by_type: Counter[str] = Counter()
    by_cat: Counter[int] = Counter()
    by_year: Counter[int] = Counter()
    dur_min: int | None = None
    dur_max: int | None = None
    dur_sum = 0
    max_abs_int: float | None = None

    for inf in ordered:
        s = inf.summary
        assert s is not None
        n_ev = int(s["n_events"])
        if n_ev == 0:
            continue
        for k, v in s["by_event_type"].items():
            if int(v) > 0:
                by_type[str(k)] += int(v)
        for k, v in s["by_category_max"].items():
            if int(v) > 0:
                by_cat[int(k)] += int(v)
        for k, v in s["by_start_year"].items():
            if int(v) > 0:
                by_year[int(k)] += int(v)
        d = s["duration"]
        if d["min"] is not None:
            dm = int(d["min"])
            dur_min = dm if dur_min is None else min(dur_min, dm)
        if d["max"] is not None:
            dx = int(d["max"])
            dur_max = dx if dur_max is None else max(dur_max, dx)
        if d["mean"] is not None:
            dur_sum += int(round(float(d["mean"]) * n_ev))
        mai = s.get("max_abs_intensity")
        if mai is not None:
            f = float(mai)
            max_abs_int = f if max_abs_int is None else max(max_abs_int, f)

    counts = np.diff(merged_offsets)
    n_total = int(merged_offsets[-1])
    return {
        "n_events": n_total,
        "spatial_dims": list(spatial_dims),
        "spatial_shape": list(full_spatial_shape),
        "spatial_counts": {
            "n_pixels": int(counts.size),
            "pixels_with_events": int(np.count_nonzero(counts)),
            "max_events_per_pixel": int(np.max(counts)) if counts.size else 0,
            "mean_events_per_pixel": float(np.mean(counts)) if counts.size else 0.0,
        },
        "by_event_type": dict(by_type),
        "by_category_max": {str(k): int(by_cat[k]) for k in sorted(by_cat)},
        "by_start_year": {str(k): int(by_year[k]) for k in sorted(by_year)},
        "duration": {
            "min": dur_min,
            "mean": (dur_sum / n_total) if n_total > 0 else None,
            "max": dur_max,
        },
        "max_abs_intensity": max_abs_int,
    }


def _merge_parquet_shards(
    paths: list[Path],
    out_path: Path,
    *,
    clim_out_path: Path | None = None,
) -> list[_ShardInfo]:
    infos: list[_ShardInfo] = []
    schemas: dict[Path, pa.Schema] = {}
    for p in paths:
        pf = pq.ParquetFile(p)
        schema_meta = pf.schema_arrow.metadata or {}
        file_meta = pf.metadata.metadata or {}
        raw_meta = file_meta.get(b"marine_extremes_meta") or schema_meta.get(b"marine_extremes_meta")
        if not raw_meta:
            raise ValueError(f"Parquet file '{p}' is missing marine_extremes_meta footer.")
        blob = json.loads(raw_meta.decode("utf-8"))
        meta = blob.get("metadata", {})
        sp_dims = tuple(blob.get("spatial_dims", []))
        sp_shape = tuple(int(x) for x in blob.get("spatial_shape", []))
        sp_coords = _deserialize_spatial_coords(blob.get("spatial_coords", {}))
        raw_sum = file_meta.get(b"marine_extremes_summary")
        summary = json.loads(raw_sum.decode("utf-8")) if raw_sum else None
        infos.append(
            _extract_shard_info_from_meta(
                p,
                meta,
                shard_spatial_dims=sp_dims,
                shard_spatial_shape=sp_shape,
                spatial_coords=sp_coords,
                summary=summary,
            )
        )
        schemas[p] = pf.schema_arrow.remove_metadata()

    ordered, full_coords = _validate_and_order_shards(infos)
    ref = ordered[0]
    ref_schema = schemas[ref.path]
    for inf in ordered[1:]:
        if schemas[inf.path] != ref_schema:
            raise ValueError(
                f"Parquet Arrow schema mismatch between shard 0 ('{ref.path}') and shard {inf.index} ('{inf.path}')."
            )

    merged_meta = _merge_metadata_dicts(ordered, clim_out_path=clim_out_path)
    base_meta = {
        "spatial_dims": list(ref.spatial_dims),
        "spatial_shape": list(ref.full_spatial_shape),
        "spatial_coords": _serialize_spatial_coords(full_coords),
        "metadata": merged_meta,
    }
    meta_bytes = json.dumps(base_meta, default=str).encode("utf-8")
    target_schema = ref_schema.with_metadata({b"marine_extremes_meta": meta_bytes})

    merged_offsets = np.zeros(ref.total_pixels + 1, dtype=np.int64)
    running_events = 0

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = _staging_path(out_path, object())
    writer: pq.ParquetWriter | None = None
    buf: list[pa.Table] = []
    buf_rows = 0
    try:
        writer = pq.ParquetWriter(tmp_path, target_schema, **_parquet_writer_kwargs(target_schema))

        def _flush() -> None:
            nonlocal buf_rows
            if not buf:
                return
            assert writer is not None
            comb = buf[0] if len(buf) == 1 else pa.concat_tables(buf)
            buf.clear()
            buf_rows = 0
            writer.write_table(comb.replace_schema_metadata(target_schema.metadata), row_group_size=_PARQUET_ROW_GROUP_ROWS)

        for inf in ordered:
            pf = pq.ParquetFile(inf.path)
            file_meta = pf.metadata.metadata or {}
            shard_n_pix = inf.flat_end - inf.flat_start
            n_rows = int(pf.metadata.num_rows)
            shard_n_grid = int(math.prod(inf.shard_spatial_shape)) if inf.shard_spatial_shape else 1

            raw_csr = file_meta.get(b"marine_extremes_csr")
            if raw_csr is not None:
                full_shard_off = _decode_csr_counts(raw_csr.decode("ascii"), max_bytes=(shard_n_grid + 1) * 16)
                if full_shard_off.size == shard_n_pix + 1:
                    sub_off = full_shard_off
                elif full_shard_off.size == ref.total_pixels + 1:
                    sub_off = full_shard_off[inf.flat_start : inf.flat_end + 1] - full_shard_off[inf.flat_start]
                else:
                    raise ValueError(f"Invalid CSR grid_offsets length in shard '{inf.path}'.")
            else:
                pix = pq.read_table(inf.path, columns=["pixel_idx"]).column("pixel_idx").to_numpy(zero_copy_only=False)
                counts = np.bincount((pix - inf.flat_start).astype(np.int64, copy=False), minlength=shard_n_pix)
                sub_off = np.zeros(shard_n_pix + 1, dtype=np.int64)
                np.cumsum(counts[:shard_n_pix], out=sub_off[1:])

            if int(sub_off[-1]) != n_rows:
                raise ValueError(f"CSR event count ({int(sub_off[-1])}) != row count ({n_rows}) in '{inf.path}'.")
            merged_offsets[inf.flat_start : inf.flat_end + 1] = sub_off + running_events
            running_events += n_rows

            for rg_i in range(pf.num_row_groups):
                rg_tbl = pf.read_row_group(rg_i)
                if rg_tbl.num_rows == 0:
                    continue
                buf.append(rg_tbl.replace_schema_metadata(target_schema.metadata))
                buf_rows += rg_tbl.num_rows
                if buf_rows >= _PARQUET_ROW_GROUP_ROWS:
                    _flush()

        _flush()
        merged_summary = _merge_parquet_summaries(ordered, merged_offsets, ref.spatial_dims, ref.full_spatial_shape)
        kv_meta: dict[bytes, bytes] = {
            b"marine_extremes_meta": meta_bytes,
            b"marine_extremes_csr": _encode_csr_counts(merged_offsets).encode("ascii"),
        }
        if merged_summary is not None:
            kv_meta[b"marine_extremes_summary"] = json.dumps(merged_summary).encode("utf-8")
        writer.add_key_value_metadata(kv_meta)
        writer.close()
        writer = None
        os.replace(tmp_path, out_path)
        return ordered
    except BaseException:
        if writer is not None:
            try:
                writer.close()
            except Exception:
                pass
        _cleanup_path(tmp_path)
        raise


def _read_nc_coord(nc: Any, dim: str, size: int) -> np.ndarray:
    if dim not in nc.variables:
        return np.arange(size, dtype=np.int64)
    v = nc.variables[dim]
    raw = np.asarray(v[:])
    if v.dtype == np.dtype("S1") and v.ndim == 2:
        if raw.ndim == 1:
            return np.array(to_str_list(raw.tolist()), dtype=object)
        strs = [bytes(row).rstrip(b"\x00").decode("utf-8") for row in raw]
        return np.array(strs, dtype=object)
    return raw


def _read_nc_shard_meta(nc: Any) -> tuple[dict[str, Any], bool]:
    """Return (metadata_dict, is_detect_file) from a NetCDF4 shard file (detect output or clim_out)."""
    meta_json = getattr(nc, "marine_extremes_metadata_json", None)
    if meta_json:
        return json.loads(meta_json), True
    meta: dict[str, Any] = {}
    for k in nc.ncattrs():
        v = nc.getncattr(k)
        if isinstance(v, (np.integer,)):
            v = int(v)
        elif isinstance(v, (np.floating,)):
            v = float(v)
        meta[k] = v
    return meta, False


def _merge_netcdf_shards(
    paths: list[Path],
    out_path: Path,
    *,
    clim_out_path: Path | None = None,
) -> list[_ShardInfo]:
    import netCDF4 as nc4

    infos: list[_ShardInfo] = []
    var_sigs: list[dict[str, tuple[tuple[str, ...], str]]] = []
    non_sp_coords_list: list[dict[str, np.ndarray]] = []
    has_events_list: list[bool] = []
    is_detect_flags: list[bool] = []

    for p in paths:
        with nc4.Dataset(str(p), "r") as nc:
            meta, is_det = _read_nc_shard_meta(nc)
            is_detect_flags.append(is_det)
            if is_det:
                sp_dims = tuple(json.loads(getattr(nc, "marine_extremes_spatial_dims", "[]")))
                sp_shape = tuple(int(x) for x in json.loads(getattr(nc, "marine_extremes_spatial_shape", "[]")))
            else:
                raw_dims = meta.get("shard_spatial_dims")
                sp_dims = tuple(json.loads(raw_dims)) if isinstance(raw_dims, str) else tuple(raw_dims or ())
                sp_shape = tuple(int(nc.dimensions[d].size) for d in sp_dims)
            sp_coords = {d: _read_nc_coord(nc, d, n) for d, n in zip(sp_dims, sp_shape, strict=False)}
            infos.append(
                _extract_shard_info_from_meta(
                    p,
                    meta,
                    shard_spatial_dims=sp_dims,
                    shard_spatial_shape=sp_shape,
                    spatial_coords=sp_coords,
                )
            )
            sp_set = set(sp_dims)
            coord_names = sp_set | {"doy", "year", "time"}
            time_dim = str(getattr(nc, "marine_extremes_time_dim", "time"))
            coord_names.add(time_dim)
            vsig: dict[str, tuple[tuple[str, ...], str]] = {}
            for vname, v in nc.variables.items():
                if vname not in coord_names:
                    vsig[vname] = (tuple(v.dimensions), str(v.dtype))
            var_sigs.append(vsig)
            nsc: dict[str, np.ndarray] = {}
            for c in ("doy", "year", time_dim):
                if c in nc.variables and c not in sp_set:
                    nsc[c] = np.asarray(nc.variables[c][:])
            non_sp_coords_list.append(nsc)
            has_events_list.append("events" in nc.groups)

    if len(set(is_detect_flags)) != 1:
        raise ValueError("Cannot merge mixed detect() NetCDF and clim_out NetCDF files.")
    is_detect = is_detect_flags[0]

    for i in range(1, len(paths)):
        if var_sigs[i] != var_sigs[0]:
            raise ValueError(f"NetCDF variable schema mismatch between '{paths[0]}' and '{paths[i]}'.")
        if has_events_list[i] != has_events_list[0]:
            raise ValueError(f"Inconsistent /events group presence between '{paths[0]}' and '{paths[i]}'.")
        if set(non_sp_coords_list[i]) != set(non_sp_coords_list[0]):
            raise ValueError(f"Non-spatial coordinate mismatch between '{paths[0]}' and '{paths[i]}'.")
        for ck in non_sp_coords_list[0]:
            if not _coords_equal(non_sp_coords_list[0][ck], non_sp_coords_list[i][ck]):
                raise ValueError(f"Coordinate '{ck}' mismatch between '{paths[0]}' and '{paths[i]}'.")

    ordered, full_coords = _validate_and_order_shards(infos)
    ref = ordered[0]
    merged_meta = _merge_metadata_dicts(ordered, clim_out_path=clim_out_path)
    is_outer = ref.outer_start is not None and bool(ref.spatial_dims)
    has_events = has_events_list[0]

    # Collect max string widths across all shards for /events S1 variables
    ev_str_max: dict[str, int] = {}
    if has_events:
        for inf in ordered:
            with nc4.Dataset(str(inf.path), "r") as src:
                grp = src.groups["events"]
                for vname, v in grp.variables.items():
                    if vname != "grid_offsets" and v.dtype == np.dtype("S1") and v.ndim == 2:
                        ev_str_max[vname] = max(ev_str_max.get(vname, 1), int(v.shape[1]))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = _staging_path(out_path, object())
    dst: Any = None
    try:
        with nc4.Dataset(str(ref.path), "r") as src0:
            dst = nc4.Dataset(str(tmp_path), mode="w", format="NETCDF4")
            for k, v in merged_meta.items():
                if v is not None:
                    dst.setncattr(
                        k,
                        int(v)
                        if isinstance(v, bool)
                        else (v if isinstance(v, (str, int, float)) else json.dumps(v, default=str)),
                    )
            if is_detect:
                dst.setncattr("marine_extremes_format", "netcdf")
                dst.setncattr("marine_extremes_metadata_json", json.dumps(merged_meta, default=str))
                dst.setncattr("marine_extremes_spatial_dims", json.dumps(list(ref.spatial_dims)))
                dst.setncattr("marine_extremes_spatial_shape", json.dumps(list(ref.full_spatial_shape)))
                for attr_name in ("marine_extremes_time_dim", "marine_extremes_year_len", "marine_extremes_has_moving_years"):
                    if attr_name in src0.ncattrs():
                        dst.setncattr(attr_name, src0.getncattr(attr_name))

            _write_nc_spatial_coords(dst, ref.spatial_dims, ref.full_spatial_shape, full_coords)

            # Copy non-spatial dimensions and coordinates
            sp_set = set(ref.spatial_dims)
            sp_strlen_dims = {f"{d}_strlen" for d in ref.spatial_dims}
            for dname, dim_obj in src0.dimensions.items():
                if dname in sp_set or dname in sp_strlen_dims:
                    continue
                dst.createDimension(dname, None if dim_obj.isunlimited() else int(dim_obj.size))

            time_dim = str(getattr(src0, "marine_extremes_time_dim", "time"))
            non_sp_coord_names = {"doy", "year", time_dim}
            for cname in ("doy", "year", time_dim):
                if cname in src0.variables and cname not in sp_set:
                    sv = src0.variables[cname]
                    dv = dst.createVariable(cname, sv.dtype, sv.dimensions)
                    for ak in sv.ncattrs():
                        if ak != "_FillValue":
                            dv.setncattr(ak, sv.getncattr(ak))
                    dv[:] = sv[:]

            # Create full-grid data variables
            grid_vars: list[str] = []
            for vname, sv in src0.variables.items():
                if vname in sp_set or vname in non_sp_coord_names:
                    continue
                grid_vars.append(vname)
                dims = tuple(sv.dimensions)
                full_shape = tuple(int(dst.dimensions[d].size) for d in dims)
                dt = np.dtype(sv.dtype)
                chunks = _compute_bounded_chunks(full_shape, dt.itemsize) if dims else None
                kw: dict[str, Any] = {"zlib": True, "complevel": 1} if dims else {}
                if chunks:
                    kw["chunksizes"] = chunks
                if dt == np.dtype(np.int8):
                    dv = dst.createVariable(vname, "i1", dims, **kw)
                elif dt == np.dtype(np.int32):
                    dv = dst.createVariable(vname, "i4", dims, **kw)
                else:
                    code = "f4" if dt == np.dtype(np.float32) else "f8"
                    fill = sv.getncattr("_FillValue") if "_FillValue" in sv.ncattrs() else np.nan
                    dv = dst.createVariable(vname, code, dims, fill_value=fill, **kw)
                for ak in sv.ncattrs():
                    if ak != "_FillValue":
                        dv.setncattr(ak, sv.getncattr(ak))

            # Create /events group if present
            dst_ev_grp: Any = None
            ev_var_names: list[str] = []
            if has_events:
                src_ev = src0.groups["events"]
                dst_ev_grp = dst.createGroup("events")
                dst_ev_grp.createDimension("event", None)
                for vname, sv in src_ev.variables.items():
                    if vname == "grid_offsets":
                        continue
                    ev_var_names.append(vname)
                    if vname in ev_str_max:
                        sdim = f"{vname}_ev_strlen"
                        dst_ev_grp.createDimension(sdim, ev_str_max[vname])
                        dv = dst_ev_grp.createVariable(vname, "S1", ("event", sdim), zlib=True, complevel=1)
                        dv._Encoding = "utf-8"
                    else:
                        dv = dst_ev_grp.createVariable(vname, sv.dtype, ("event",), zlib=True, complevel=1)
                    for ak in sv.ncattrs():
                        if ak not in ("_FillValue", "_Encoding"):
                            dv.setncattr(ak, sv.getncattr(ak))

        # Copy grid slices & /events shard by shard
        merged_offsets = np.zeros(ref.total_pixels + 1, dtype=np.int64)
        ev_cursor = 0
        ev_chunk = 262144
        n_sp_dims = len(ref.spatial_dims)

        for inf in ordered:
            with nc4.Dataset(str(inf.path), "r") as src:
                for vname in grid_vars:
                    sv = src.variables[vname]
                    dv = dst.variables[vname]
                    if is_outer:
                        assert inf.outer_start is not None and inf.outer_end is not None
                        n_rows = inf.outer_end - inf.outer_start
                        # Copy in bounded outer-row slabs to keep RAM bounded on large grids
                        row_step = max(1, min(n_rows, 64))
                        for r0 in range(0, n_rows, row_step):
                            r1 = min(n_rows, r0 + row_step)
                            dv[inf.outer_start + r0 : inf.outer_start + r1, ...] = sv[r0:r1, ...]
                    else:
                        if n_sp_dims == 0:
                            if inf.flat_start == 0 and inf.flat_end == 1:
                                dv[:] = sv[:]
                        else:
                            arr_s = np.asarray(sv[:])
                            extra_shape = arr_s.shape[n_sp_dims:]
                            flat_s = arr_s.reshape((ref.total_pixels, *extra_shape))
                            cur_d = np.asarray(dv[:]).reshape((ref.total_pixels, *extra_shape))
                            cur_d[inf.flat_start : inf.flat_end] = flat_s[inf.flat_start : inf.flat_end]
                            dv[:] = cur_d.reshape(dv.shape)

                if has_events and dst_ev_grp is not None:
                    src_ev = src.groups["events"]
                    shard_off_raw = np.asarray(src_ev.variables["grid_offsets"][:], dtype=np.int64)
                    shard_n_pix = inf.flat_end - inf.flat_start
                    if shard_off_raw.size == shard_n_pix + 1:
                        sub_off = shard_off_raw
                    elif shard_off_raw.size == ref.total_pixels + 1:
                        sub_off = shard_off_raw[inf.flat_start : inf.flat_end + 1] - shard_off_raw[inf.flat_start]
                    else:
                        raise ValueError(f"Invalid grid_offsets length in NetCDF shard '{inf.path}'.")
                    n_ev = int(src_ev.dimensions["event"].size)
                    if int(sub_off[-1]) != n_ev:
                        raise ValueError(f"CSR count ({int(sub_off[-1])}) != event count ({n_ev}) in '{inf.path}'.")
                    merged_offsets[inf.flat_start : inf.flat_end + 1] = sub_off + ev_cursor
                    if n_ev > 0:
                        for c0 in range(0, n_ev, ev_chunk):
                            c1 = min(n_ev, c0 + ev_chunk)
                            sl_dst = slice(ev_cursor + c0, ev_cursor + c1)
                            for vname in ev_var_names:
                                sv = src_ev.variables[vname]
                                dv = dst_ev_grp.variables[vname]
                                if vname in ev_str_max:
                                    raw_s = np.asarray(sv[c0:c1, :])
                                    if raw_s.ndim == 1:
                                        dv[sl_dst, :] = _str_to_s1_2d(to_str_list(raw_s.tolist()), ev_str_max[vname])
                                    else:
                                        w = raw_s.shape[1]
                                        if w == ev_str_max[vname]:
                                            dv[sl_dst, :] = raw_s
                                        else:
                                            padded = np.zeros((c1 - c0, ev_str_max[vname]), dtype="S1")
                                            padded[:, :w] = raw_s
                                            dv[sl_dst, :] = padded
                                else:
                                    dv[sl_dst] = sv[c0:c1]
                        ev_cursor += n_ev

        if has_events and dst_ev_grp is not None:
            dst_ev_grp.createDimension("grid_offsets", int(merged_offsets.shape[0]))
            dst_ev_grp.createVariable("grid_offsets", "i8", ("grid_offsets",), zlib=True, complevel=1)[:] = merged_offsets

        dst.close()
        dst = None
        os.replace(tmp_path, out_path)
        return ordered
    except BaseException:
        if dst is not None:
            try:
                dst.close()
            except Exception:
                pass
        _cleanup_path(tmp_path)
        raise


def _merge_feather_shards(
    paths: list[Path],
    out_path: Path,
    *,
    clim_out_path: Path | None = None,
) -> list[_ShardInfo]:
    infos: list[_ShardInfo] = []
    schemas: dict[Path, pa.Schema] = {}
    raw_metas: dict[Path, dict[bytes, bytes]] = {}
    for p in paths:
        with pa.OSFile(str(p), "rb") as src_f:
            reader = pa_ipc.open_file(src_f)
            schema_meta = reader.schema.metadata or {}
            raw_metas[p] = dict(schema_meta)
            raw_meta = schema_meta.get(b"marine_extremes_meta")
            if not raw_meta:
                raise ValueError(f"Feather file '{p}' is missing marine_extremes_meta schema metadata.")
            blob = json.loads(raw_meta.decode("utf-8"))
            meta = blob.get("metadata", {})
            sp_dims = tuple(blob.get("spatial_dims", []))
            sp_shape = tuple(int(x) for x in blob.get("spatial_shape", []))
            sp_coords = _deserialize_spatial_coords(blob.get("spatial_coords", {}))
            infos.append(
                _extract_shard_info_from_meta(
                    p, meta, shard_spatial_dims=sp_dims, shard_spatial_shape=sp_shape, spatial_coords=sp_coords
                )
            )
            schemas[p] = reader.schema.remove_metadata()

    ordered, full_coords = _validate_and_order_shards(infos)
    ref = ordered[0]
    ref_schema = schemas[ref.path]
    for inf in ordered[1:]:
        if schemas[inf.path] != ref_schema:
            raise ValueError(f"Feather schema mismatch between shard 0 and shard {inf.index}.")

    merged_meta = _merge_metadata_dicts(ordered, clim_out_path=clim_out_path)
    base_meta = {
        "spatial_dims": list(ref.spatial_dims),
        "spatial_shape": list(ref.full_spatial_shape),
        "spatial_coords": _serialize_spatial_coords(full_coords),
        "metadata": merged_meta,
    }
    # Keep non-marine metadata (e.g. the pandas key that restores Categorical event_type) from shard 0.
    target_meta = dict(raw_metas[ref.path])
    target_meta[b"marine_extremes_meta"] = json.dumps(base_meta, default=str).encode("utf-8")
    target_schema = ref_schema.with_metadata(target_meta)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = _staging_path(out_path, object())
    sink: pa.OSFile | None = None
    writer: Any = None
    try:
        sink = pa.OSFile(str(tmp_path), "wb")
        writer = pa_ipc.new_file(sink, target_schema, options=pa_ipc.IpcWriteOptions(compression="zstd"))
        for inf in ordered:
            with pa.OSFile(str(inf.path), "rb") as src_f:
                reader = pa_ipc.open_file(src_f)
                for bi in range(reader.num_record_batches):
                    batch = reader.get_batch(bi)
                    if batch.num_rows > 0:
                        writer.write_batch(batch)
        writer.close()
        writer = None
        sink.close()
        sink = None
        os.replace(tmp_path, out_path)
        return ordered
    except BaseException:
        for obj in (writer, sink):
            if obj is not None:
                try:
                    obj.close()
                except Exception:
                    pass
        _cleanup_path(tmp_path)
        raise


def _merge_csv_shards(paths: list[Path], out_path: Path) -> list[Path]:
    parsed: list[tuple[int, int, Path]] = []
    for p in paths:
        m = _SHARD_FILENAME_RE.search(p.name)
        if not m:
            raise ValueError(
                f"CSV shard filename '{p.name}' does not match '*.shard_XXXX_of_YYYY.csv' pattern."
            )
        idx, cnt = int(m.group(1)), int(m.group(2))
        ShardSpec(idx, cnt)
        parsed.append((idx, cnt, p))
    expected_count = parsed[0][1]
    by_idx: dict[int, Path] = {}
    for idx, cnt, p in parsed:
        if cnt != expected_count:
            raise ValueError(f"Inconsistent shard count in CSV shard '{p}': {cnt} != {expected_count}.")
        if idx in by_idx:
            raise ValueError(f"Duplicate CSV shard index {idx}: '{by_idx[idx]}' and '{p}'.")
        by_idx[idx] = p
    missing = [i for i in range(expected_count) if i not in by_idx]
    if missing:
        raise ValueError(f"Missing CSV shard(s) {missing} out of {expected_count}.")
    ordered_paths = [by_idx[i] for i in range(expected_count)]

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = _staging_path(out_path, object())
    try:
        header: str | None = None
        with open(tmp_path, "w", encoding="utf-8", newline="") as dst:
            for i, p in enumerate(ordered_paths):
                with open(p, encoding="utf-8", newline="") as src:
                    first = src.readline()
                    if header is None:
                        header = first
                        dst.write(first)
                    elif first != header:
                        raise ValueError(f"CSV header mismatch between shard 0 and shard {i} ('{p}').")
                    shutil.copyfileobj(src, dst, length=1024 * 1024)
        os.replace(tmp_path, out_path)
        if header is not None and header.startswith("event_type,period,"):
            # csv_entries shards must preserve single-process chronological (date_start, date_end, pixel) order.
            tmp_sort = _staging_path(out_path, object())
            try:
                with open(out_path, encoding="utf-8", newline="") as src:
                    reader = csv.reader(src)
                    hdr_row = next(reader)
                    if "date_start" in hdr_row and "date_end" in hdr_row:
                        i_s = hdr_row.index("date_start")
                        i_e = hdr_row.index("date_end")
                        rows = list(reader)
                        rows.sort(key=lambda r: (int(r[i_s]), int(r[i_e])))
                        lt = "\r\n" if header.endswith("\r\n") else "\n"
                        with open(tmp_sort, "w", encoding="utf-8", newline="") as dst:
                            w = csv.writer(dst, lineterminator=lt)
                            w.writerow(hdr_row)
                            w.writerows(rows)
                        os.replace(tmp_sort, out_path)
            except BaseException:
                _cleanup_path(tmp_sort)
                raise
        return ordered_paths
    except BaseException:
        _cleanup_path(tmp_path)
        raise


def _merge_zarr_shards(
    paths: list[Path],
    out_path: Path,
    *,
    clim_out_path: Path | None = None,
) -> list[_ShardInfo]:
    import dask.array as da_mod
    import zarr

    infos: list[_ShardInfo] = []
    var_sigs: list[dict[str, tuple[tuple[int, ...], str]]] = []
    non_sp_coords_list: list[dict[str, np.ndarray]] = []
    has_events_list: list[bool] = []
    has_grids_list: list[bool] = []
    is_detect_flags: list[bool] = []

    for p in paths:
        root = zarr.open_group(str(p), mode="r")
        meta_json = root.attrs.get("marine_extremes_metadata_json")
        is_det = bool(meta_json)
        is_detect_flags.append(is_det)
        meta = json.loads(meta_json) if meta_json else dict(root.attrs)
        if "marine_extremes_spatial_dims" in root.attrs:
            sp_dims = tuple(json.loads(root.attrs["marine_extremes_spatial_dims"]))
            sp_shape = tuple(int(x) for x in json.loads(root.attrs["marine_extremes_spatial_shape"]))
        else:
            raw_dims = meta.get("shard_spatial_dims")
            sp_dims = tuple(json.loads(raw_dims)) if isinstance(raw_dims, str) else tuple(raw_dims or ())
            sp_shape = tuple(int(root[d].shape[0]) for d in sp_dims)
        saved_coords = (
            _deserialize_spatial_coords(json.loads(root.attrs["marine_extremes_spatial_coords_json"]))
            if "marine_extremes_spatial_coords_json" in root.attrs
            else {}
        )
        sp_coords = {
            d: (np.asarray(root[d][:]) if d in root else saved_coords.get(d, np.arange(n, dtype=np.int64)))
            for d, n in zip(sp_dims, sp_shape, strict=False)
        }
        infos.append(
            _extract_shard_info_from_meta(
                p, meta, shard_spatial_dims=sp_dims, shard_spatial_shape=sp_shape, spatial_coords=sp_coords
            )
        )
        sp_set = set(sp_dims)
        time_dim = str(root.attrs.get("marine_extremes_time_dim", "time"))
        coord_names = sp_set | {"doy", "year", "time", time_dim}
        vsig: dict[str, tuple[tuple[int, ...], str]] = {}
        for k in root.array_keys():
            if k not in coord_names:
                arr = root[k]
                extra_sh = tuple(int(x) for x in arr.shape[len(sp_dims) :]) if arr.ndim >= len(sp_dims) else tuple(arr.shape)
                vsig[k] = (extra_sh, str(arr.dtype))
        var_sigs.append(vsig)
        has_grids_list.append(any(v in root for v in ALL_GRID_VAR_NAMES) or bool(vsig))
        nsc: dict[str, np.ndarray] = {}
        for c in ("doy", "year", time_dim):
            if c in root and c not in sp_set:
                nsc[c] = np.asarray(root[c][:])
        non_sp_coords_list.append(nsc)
        has_events_list.append("events" in root and "grid_offsets" in root["events"])

    if len(set(is_detect_flags)) != 1:
        raise ValueError("Cannot merge mixed detect() Zarr and clim_out Zarr stores.")
    for i in range(1, len(paths)):
        if var_sigs[i] != var_sigs[0]:
            raise ValueError(f"Zarr variable schema mismatch between '{paths[0]}' and '{paths[i]}'.")
        if has_events_list[i] != has_events_list[0]:
            raise ValueError(f"Inconsistent /events group presence between '{paths[0]}' and '{paths[i]}'.")
        if set(non_sp_coords_list[i]) != set(non_sp_coords_list[0]):
            raise ValueError(f"Non-spatial coordinate mismatch between '{paths[0]}' and '{paths[i]}'.")
        for ck in non_sp_coords_list[0]:
            if not _coords_equal(non_sp_coords_list[0][ck], non_sp_coords_list[i][ck]):
                raise ValueError(f"Coordinate '{ck}' mismatch between '{paths[0]}' and '{paths[i]}'.")

    ordered, full_coords = _validate_and_order_shards(infos)
    ref = ordered[0]
    merged_meta = _merge_metadata_dicts(ordered, clim_out_path=clim_out_path)
    is_outer = ref.outer_start is not None and bool(ref.spatial_dims)
    has_grids = has_grids_list[0]
    has_events = has_events_list[0]

    tmp_path = _staging_path(out_path, object())
    try:
        src0_root = zarr.open_group(str(ref.path), mode="r")
        safe_attrs: dict[str, Any] = {
            k: (v if isinstance(v, (str, int, float, bool)) else json.dumps(v, default=str))
            for k, v in merged_meta.items()
            if v is not None
        }
        if "marine_extremes_format" in src0_root.attrs:
            safe_attrs["marine_extremes_format"] = "zarr"
            safe_attrs["marine_extremes_metadata_json"] = json.dumps(merged_meta, default=str)
            safe_attrs["marine_extremes_spatial_dims"] = json.dumps(list(ref.spatial_dims))
            safe_attrs["marine_extremes_spatial_shape"] = json.dumps(list(ref.full_spatial_shape))
            safe_attrs["marine_extremes_spatial_coords_json"] = json.dumps(_serialize_spatial_coords(full_coords))
            for attr_name in ("marine_extremes_time_dim", "marine_extremes_year_len", "marine_extremes_has_moving_years"):
                if attr_name in src0_root.attrs:
                    safe_attrs[attr_name] = src0_root.attrs[attr_name]

        grid_vars: list[str] = []
        out_path.parent.mkdir(parents=True, exist_ok=True)
        if has_grids:
            with xr.open_zarr(ref.path, consolidated=False) as ds0:
                coords: dict[str, Any] = {}
                for d in ref.spatial_dims:
                    cvals = np.asarray(full_coords[d])
                    coords[d] = np.asarray(to_str_list(cvals.tolist()), dtype=str) if is_str_dtype(cvals.dtype) else cvals
                for cname, cda in ds0.coords.items():
                    if str(cname) not in coords:
                        coords[str(cname)] = cda.values
                grid_vars = list(ds0.data_vars)
                data_vars: dict[str, xr.DataArray] = {}
                for vname in grid_vars:
                    v = ds0[vname]
                    dims = tuple(str(d) for d in v.dims)
                    shape = tuple(
                        ref.full_spatial_shape[ref.spatial_dims.index(d)] if d in ref.spatial_dims else int(v.sizes[d])
                        for d in dims
                    )
                    dt = np.dtype(v.dtype)
                    fill: Any = (
                        np.int8(CATEGORY_MISSING)
                        if dt == np.dtype(np.int8)
                        else (np.int32(0) if dt == np.dtype(np.int32) else np.nan)
                    )
                    chunks = _compute_bounded_chunks(shape, dt.itemsize) if shape else ()
                    data_vars[vname] = xr.DataArray(
                        da_mod.full(shape, fill, chunks=chunks, dtype=dt),
                        dims=dims,
                        name=vname,
                        attrs=dict(v.attrs),
                    )
                xr.Dataset(data_vars, coords=coords, attrs=safe_attrs).to_zarr(
                    tmp_path, compute=False, mode="w", consolidated=False
                )
            dst_root = zarr.open_group(str(tmp_path), mode="r+")
        else:
            dst_root = zarr.open_group(str(tmp_path), mode="w")
            for k, v in safe_attrs.items():
                dst_root.attrs[k] = v

        dst_ev: Any = None
        ev_cols: list[str] = []
        if has_events:
            src0_ev = src0_root["events"]
            dst_ev = dst_root.create_group("events")
            ev_cols = list(src0_ev.attrs.get("event_columns", [k for k in src0_ev.keys() if k != "grid_offsets"]))
            for cname in ev_cols:
                dst_ev.create_array(cname, shape=(0,), chunks=(4096,), dtype=src0_ev[cname].dtype)
            dst_ev.attrs["event_columns"] = list(ev_cols)

        merged_offsets = np.zeros(ref.total_pixels + 1, dtype=np.int64)
        ev_cursor = 0
        ev_chunk = 262144
        n_sp = len(ref.spatial_dims)
        for inf in ordered:
            sr = zarr.open_group(str(inf.path), mode="r")
            for vname in grid_vars:
                sv = sr[vname]
                dv = dst_root[vname]
                if sv.ndim == 0:
                    if inf.flat_start == 0 and inf.flat_end == 1:
                        dv[()] = sv[()]
                elif is_outer:
                    assert inf.outer_start is not None and inf.outer_end is not None
                    n_rows = inf.outer_end - inf.outer_start
                    row_step = max(1, min(n_rows, 64))
                    for r0 in range(0, n_rows, row_step):
                        r1 = min(n_rows, r0 + row_step)
                        dv[inf.outer_start + r0 : inf.outer_start + r1, ...] = sv[r0:r1, ...]
                elif n_sp == 0:
                    if inf.flat_start == 0 and inf.flat_end == 1:
                        dv[:] = sv[:]
                else:
                    arr_s = np.asarray(sv[:])
                    extra = arr_s.shape[n_sp:]
                    cur_d = np.asarray(dv[:]).reshape((ref.total_pixels, *extra))
                    cur_d[inf.flat_start : inf.flat_end] = arr_s.reshape((ref.total_pixels, *extra))[inf.flat_start : inf.flat_end]
                    dv[:] = cur_d.reshape(dv.shape)
            if has_events and dst_ev is not None:
                s_ev = sr["events"]
                s_off = np.asarray(s_ev["grid_offsets"][:], dtype=np.int64)
                shard_n_pix = inf.flat_end - inf.flat_start
                if s_off.size == shard_n_pix + 1:
                    sub_off = s_off
                elif s_off.size == ref.total_pixels + 1:
                    sub_off = s_off[inf.flat_start : inf.flat_end + 1] - s_off[inf.flat_start]
                else:
                    raise ValueError(f"Invalid grid_offsets length in Zarr shard '{inf.path}'.")
                n_ev = int(s_ev[ev_cols[0]].shape[0]) if ev_cols else 0
                if int(sub_off[-1]) != n_ev:
                    raise ValueError(f"CSR count ({int(sub_off[-1])}) != event count ({n_ev}) in Zarr shard '{inf.path}'.")
                merged_offsets[inf.flat_start : inf.flat_end + 1] = sub_off + ev_cursor
                if n_ev > 0:
                    for c0 in range(0, n_ev, ev_chunk):
                        c1 = min(n_ev, c0 + ev_chunk)
                        for cname in ev_cols:
                            dst_ev[cname].append(np.asarray(s_ev[cname][c0:c1]))
                    ev_cursor += n_ev

        if has_events and dst_ev is not None:
            dst_ev.create_array("grid_offsets", data=merged_offsets)

        _replace_directory(tmp_path, out_path)
        return ordered
    except BaseException:
        _cleanup_path(tmp_path)
        raise


def _read_shard_clim_out_paths(paths: list[Path], fmt: str) -> list[Path]:
    """Pre-read companion clim_out paths from shard metadata before writing merged outputs."""
    out_paths: list[Path] = []
    if fmt == "parquet":
        for p in paths:
            pf = pq.ParquetFile(p)
            raw = (pf.metadata.metadata or {}).get(b"marine_extremes_meta") or (pf.schema_arrow.metadata or {}).get(b"marine_extremes_meta")
            meta = json.loads(raw.decode("utf-8")).get("metadata", {}) if raw else {}
            if meta.get("clim_out"):
                out_paths.append(Path(str(meta["clim_out"])))
    elif fmt == "netcdf":
        import netCDF4 as nc4

        for p in paths:
            with nc4.Dataset(str(p), "r") as nc:
                meta, _ = _read_nc_shard_meta(nc)
                if meta.get("clim_out"):
                    out_paths.append(Path(str(meta["clim_out"])))
    elif fmt == "feather":
        for p in paths:
            with pa.OSFile(str(p), "rb") as src_f:
                raw = (pa_ipc.open_file(src_f).schema.metadata or {}).get(b"marine_extremes_meta")
                meta = json.loads(raw.decode("utf-8")).get("metadata", {}) if raw else {}
                if meta.get("clim_out"):
                    out_paths.append(Path(str(meta["clim_out"])))
    elif fmt == "zarr":
        import zarr

        for p in paths:
            root = zarr.open_group(str(p), mode="r")
            mj = root.attrs.get("marine_extremes_metadata_json")
            meta = json.loads(mj) if mj else dict(root.attrs)
            if meta.get("clim_out"):
                out_paths.append(Path(str(meta["clim_out"])))
    return out_paths


def _paths_overlap(a: Path, b: Path) -> bool:
    ra, rb = a.resolve(), b.resolve()
    return ra == rb or ra in rb.parents or rb in ra.parents


def merge_shards(
    inputs: str | Path | Sequence[str | Path],
    out: str | Path,
    *,
    clim_out: str | Path | None = None,
    delete_shards: bool = False,
) -> Path:
    """Losslessly merge a complete set of spatial shard outputs into a single output file.

    Supports Parquet (O(1)-RAM row-group streaming + CSR offset stitching + O(1) summary merge),
    NetCDF (full grids + ``/events`` + ``clim_out``), Zarr, Feather, and CSV.
    """
    paths = _resolve_shard_inputs(inputs)
    out_path = Path(out)
    clim_out_path = Path(clim_out) if clim_out is not None else None
    validate_output_path(out_path, paths)

    formats = {detect_file_format(p) for p in paths}
    if len(formats) != 1:
        raise ValueError(f"All shard inputs must have the same format, got {sorted(formats)}.")
    fmt = next(iter(formats))
    if fmt not in ("parquet", "netcdf", "zarr", "feather", "csv"):
        raise ValueError(
            f"merge_shards does not support format '{fmt}'. "
            "Supported formats: 'parquet', 'netcdf', 'zarr', 'feather', 'csv'."
        )
    if out_path.suffix:
        try:
            out_fmt = resolve_out_format(out_path)
        except ValueError:
            out_fmt = fmt
        if out_fmt != fmt:
            raise ValueError(
                f"Output path '{out_path}' implies format '{out_fmt}', which does not match shard format '{fmt}'."
            )

    # Upfront clim_out validation before writing out_path so failure never leaves clobbered/dangling outputs.
    if clim_out_path is not None:
        if fmt == "csv":
            raise ValueError("clim_out merging is not supported for CSV shards; CSV files do not record clim_out metadata.")
        if _paths_overlap(out_path, clim_out_path):
            raise ValueError(f"clim_out '{clim_out_path}' must not overlap out '{out_path}'.")
        validate_output_path(clim_out_path, paths)
        pre_clim_paths = _read_shard_clim_out_paths(paths, fmt)
        if len(pre_clim_paths) != len(paths):
            raise ValueError(
                "clim_out was requested in merge_shards, but not all input shards recorded a companion clim_out path."
            )
        missing_clim = [str(cp) for cp in pre_clim_paths if not cp.exists()]
        if missing_clim:
            raise FileNotFoundError(f"Companion clim_out shard path(s) do not exist: {missing_clim}")
        validate_output_path(out_path, pre_clim_paths)
        validate_output_path(clim_out_path, pre_clim_paths)
        clim_fmts = {detect_file_format(cp) for cp in pre_clim_paths}
        if len(clim_fmts) != 1:
            raise ValueError(f"All companion clim_out shards must have the same format, got {sorted(clim_fmts)}.")
        clim_fmt = next(iter(clim_fmts))
        if clim_out_path.suffix:
            try:
                clim_out_fmt = resolve_out_format(clim_out_path)
            except ValueError:
                clim_out_fmt = clim_fmt
            if clim_out_fmt != clim_fmt:
                raise ValueError(
                    f"clim_out path '{clim_out_path}' implies format '{clim_out_fmt}', "
                    f"which does not match companion clim shard format '{clim_fmt}'."
                )

    ordered_infos: list[_ShardInfo] = []
    ordered_paths: list[Path] = []
    if fmt == "parquet":
        ordered_infos = _merge_parquet_shards(paths, out_path, clim_out_path=clim_out_path)
        ordered_paths = [inf.path for inf in ordered_infos]
    elif fmt == "netcdf":
        ordered_infos = _merge_netcdf_shards(paths, out_path, clim_out_path=clim_out_path)
        ordered_paths = [inf.path for inf in ordered_infos]
    elif fmt == "feather":
        ordered_infos = _merge_feather_shards(paths, out_path, clim_out_path=clim_out_path)
        ordered_paths = [inf.path for inf in ordered_infos]
    elif fmt == "csv":
        ordered_paths = _merge_csv_shards(paths, out_path)
    else:
        ordered_infos = _merge_zarr_shards(paths, out_path, clim_out_path=clim_out_path)
        ordered_paths = [inf.path for inf in ordered_infos]

    clim_shard_paths: list[Path] = []
    if clim_out_path is not None:
        clim_shard_paths = [Path(inf.clim_out) for inf in ordered_infos if inf.clim_out]
        merge_shards(clim_shard_paths, clim_out_path, delete_shards=False)

    if delete_shards:
        for p in (*ordered_paths, *clim_shard_paths):
            _cleanup_path(p)

    return out_path


def main_merge(argv: Sequence[str] | None = None) -> None:
    """CLI entry point for ``marine-extremes-merge``."""
    parser = argparse.ArgumentParser(
        prog="marine-extremes-merge",
        description="Losslessly merge sharded marine-extremes outputs into a single file.",
    )
    parser.add_argument(
        "inputs",
        nargs="+",
        help="Shard file paths or glob pattern(s), e.g. 'out.shard_*_of_0016.parquet'.",
    )
    parser.add_argument(
        "-o",
        "--out",
        required=True,
        help="Merged output file path.",
    )
    parser.add_argument(
        "--clim-out",
        default=None,
        help="Optional merged climatology side output path (uses companion clim_out recorded in shards).",
    )
    parser.add_argument(
        "--delete-shards",
        action="store_true",
        help="Delete input shard files after the merged output has been atomically written.",
    )
    args = parser.parse_args(argv)
    inp: Any = args.inputs[0] if len(args.inputs) == 1 else args.inputs
    merged = merge_shards(
        inp,
        args.out,
        clim_out=args.clim_out,
        delete_shards=bool(args.delete_shards),
    )
    print(f"Merged shards -> {merged}", file=sys.stdout)
