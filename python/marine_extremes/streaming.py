"""Memory-bounded spatial/depth tiling and multi-file lazy input normalization."""

from __future__ import annotations

import concurrent.futures
import datetime as _dt
import glob as glob_mod
import hashlib
import importlib.util
import itertools
import json
import math
import multiprocessing as _mp
import os
import re
import stat as stat_mod
import threading
from collections import OrderedDict
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from dataclasses import field as dataclass_field
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
import xarray as xr
from xarray.backends import BackendArray
from xarray.coding.variables import lazy_elemwise_func
from xarray.core import indexing as xr_indexing

from marine_extremes import _core, geography, runtime
from marine_extremes.calendar import _CF_TIME_UNITS_RE, CF_TIME_UNITS, cf_days_to_time, time_to_cf_days
from marine_extremes.cf import (
    LAT_DIM_NAMES,
    LON_DIM_NAMES,
    _is_time_bounds_dim,
    normalized_units,
    resolve_time_dim,
    select_dataset_var,
)

try:
    import cftime as _cftime
except ImportError:  # pragma: no cover - cftime is a standard xarray dependency
    _cftime = None

try:
    from xarray.backends.netCDF4_ import NETCDF4_PYTHON_LOCK as _NETCDF_LOCK
except ImportError:  # pragma: no cover - xarray version dependent
    try:
        from xarray.backends.locks import HDF5_LOCK as _NETCDF_LOCK
    except ImportError:
        from threading import Lock

        _NETCDF_LOCK = Lock()

try:
    import netCDF4 as _netCDF4
except ImportError:  # pragma: no cover - optional fast reader
    _netCDF4 = None

if TYPE_CHECKING:
    from marine_extremes.spool import TileSpoolStore


def _paths_overlap(a: Path, b: Path) -> bool:
    ra, rb = a.resolve(), b.resolve()
    return ra == rb or ra in rb.parents or rb in ra.parents


def validate_output_path(out: str | Path, input_paths: Sequence[Path]) -> None:
    """Reject output paths that overlap input datasets or non-Zarr directories."""
    out_str = str(out)
    if not out_str.strip():
        raise ValueError("Output path must be a non-empty string.")
    out_p = Path(out_str)
    for in_p in input_paths:
        if _paths_overlap(out_p, in_p) or (out_p.exists() and in_p.exists() and out_p.samefile(in_p)):
            raise ValueError(
                f"Output path '{out_str}' overlaps input dataset path '{in_p}'; choose a different output path."
            )
    if out_p.exists() and out_p.is_dir():
        if out_p.suffix.lower() != ".zarr":
            raise ValueError(f"Output path '{out_str}' is an existing directory.")
        if not ((out_p / "zarr.json").exists() or (out_p / ".zgroup").exists()):
            raise ValueError(f"Refusing to overwrite non-Zarr directory '{out_str}' with Zarr output.")

        attrs = out_p / ("zarr.json" if (out_p / "zarr.json").exists() else ".zattrs")
        doc = json.loads(attrs.read_text()) if attrs.exists() else {}
        if "marine_extremes_format" not in doc.get("attributes", doc):
            raise ValueError(f"Refusing to overwrite an unrelated Zarr store '{out_str}'.")


def detection_input_paths(data: Any, mask: Any, baseline: Any) -> list[Path]:
    paths = _collect_source_paths(data) + _collect_source_paths(mask)
    for field in ("clim_data", "seas", "thresh_high", "thresh_low", "threshold_high", "threshold_low", "climatology", "_trend"):
        paths.extend(_collect_source_paths(getattr(baseline, field, None)))
    return paths


_REGION_ALIAS_GROUPS: tuple[tuple[frozenset[str], str, str], ...] = (
    (geography.LATITUDE_COORD_NAMES | {"y"}, "latitude", "Y"),
    (geography.LONGITUDE_COORD_NAMES | {"x"}, "longitude", "X"),
    (frozenset({"depth", "lev", "zlev", "z", "deptht", "olevel"}), "depth", "Z"),
)


def _matches_region_axis(da, dim, names, standard_name, axis):
    attrs = da.coords[dim].attrs if dim in da.coords else {}
    return (
        str(dim).strip().lower() in names
        or str(attrs.get("standard_name", "")).strip().lower() == standard_name
        or str(attrs.get("axis", "")).strip().upper() == axis
        or (axis == "Y" and geography.coord_attrs_are_latitude(attrs))
        or (axis == "X" and geography.coord_attrs_are_longitude(attrs))
    )


def resolve_region_dim(da: xr.DataArray, dim: str, *, time_dim: Any) -> Any:
    """Resolve a region key against exact dims or common CF spatial aliases (lat/latitude, lon/longitude, depth/lev)."""
    if dim in da.dims:
        return dim
    key = str(dim).strip().lower()
    for names, std_name, axis in _REGION_ALIAS_GROUPS:
        if key not in names:
            continue
        hits = [
            d for d in da.dims
            if d != time_dim and _matches_region_axis(da, d, names, std_name, axis)
        ]
        if len(hits) == 1:
            return hits[0]
        if len(hits) > 1:
            raise ValueError(f"Ambiguous region alias '{dim}' matching dims {hits}; use an exact dim name.")
    raise ValueError(f"Region dimension '{dim}' not in variable dims {da.dims}")


def _is_longitude_dim(da: xr.DataArray, dim: Any) -> bool:
    if geography.is_longitude_name(dim):
        return True
    if dim not in da.coords:
        return False
    return geography.coord_attrs_are_longitude(da.coords[dim].attrs)


def _region_bounds(raw_dim, bounds):
    if not isinstance(bounds, (list, tuple)) or len(bounds) != 2:
        raise ValueError(f"Region bounds for '{raw_dim}' must be [min, max], got {bounds!r}")
    if any(isinstance(b, bool) for b in bounds):
        raise TypeError(f"Region bounds for '{raw_dim}' must be numeric, got {bounds!r}")
    b0, b1 = float(bounds[0]), float(bounds[1])
    if not (math.isfinite(b0) and math.isfinite(b1)):
        raise ValueError(f"Region bounds for '{raw_dim}' must be finite, got {bounds!r}.")
    return b0, b1


def split_region(region, geo):
    """Separate axis slices from bounds on paired auxiliary coordinates."""
    axes, bounds = {}, {}
    for dim, limits in region.items():
        key = str(dim).strip().lower()
        if geo and (key in LAT_DIM_NAMES or key in LON_DIM_NAMES):
            bounds[key] = _region_bounds(dim, limits)
        else:
            axes[dim] = limits
    return axes, bounds


def slice_region(da: xr.DataArray, region: dict[str, list[float]], *, time_dim: Any) -> xr.DataArray:
    """Slice 1D monotonic spatial coordinates by [min, max] bounds (supports lat/lon aliases and lon wraparound)."""
    for raw_dim, bounds in region.items():
        if raw_dim == time_dim:
            raise ValueError(
                f"Cannot slice time dimension '{raw_dim}' via `region`; use `detect_period` "
                "(MCP: `detect_start`/`detect_end`) instead."
            )
        dim = resolve_region_dim(da, raw_dim, time_dim=time_dim)
        if dim == time_dim:
            raise ValueError(
                f"Cannot slice time dimension '{dim}' via `region`; use `detect_period` "
                "(MCP: `detect_start`/`detect_end`) instead."
            )
        b0, b1 = _region_bounds(raw_dim, bounds)
        if dim not in da.coords or da.coords[dim].dims != (dim,):
            raise ValueError(f"Region slicing requires a 1D coordinate matching '{dim}'.")
        vals = np.asarray(da.coords[dim].values)
        if vals.dtype.kind not in ("i", "u", "f"):
            raise ValueError(f"Region slicing requires a numeric coordinate for '{dim}', got dtype {vals.dtype}.")
        vf = vals.astype(np.float64, copy=False)
        if not np.all(np.isfinite(vf)):
            raise ValueError(f"Coordinate '{dim}' contains non-finite values and cannot be sliced via `region`.")
        if _is_longitude_dim(da, dim) and vf.size > 0:
            if vf.size >= 2:
                diffs = np.diff(vf)
                linear_mono = bool(np.all(diffs >= 0) or np.all(diffs <= 0))
                if not linear_mono:
                    pos = np.mod(diffs, 360.0)
                    neg = np.mod(-diffs, 360.0)
                    cyclic_asc = int(np.sum(diffs < 0)) == 1 and bool(np.all(pos < 180.0)) and float(pos.sum()) < 360.0
                    cyclic_desc = int(np.sum(diffs > 0)) == 1 and bool(np.all(neg < 180.0)) and float(neg.sum()) < 360.0
                    if not (cyclic_asc or cyclic_desc):
                        raise ValueError(f"Coordinate '{dim}' is not monotonic and cannot be sliced via `region`.")
            # Directional cyclic inclusion: periodic inclusive endpoints, east-first order when wrapping.
            idx, wrap = geography.cyclic_lon_selection(vf, b0, b1)
            if idx.size == vf.size and not wrap:
                continue
            if idx.size == 0:
                raise ValueError(f"Region {bounds} selected 0 grid points along '{dim}'.")
            if not wrap and (idx.size == 1 or bool(np.all(np.diff(idx) == 1))):
                da = da.isel({dim: slice(int(idx[0]), int(idx[-1]) + 1)})
            else:
                da = da.isel({dim: idx})
        else:
            if vf.size >= 2:
                diffs = np.diff(vf)
                if not (np.all(diffs >= 0) or np.all(diffs <= 0)):
                    raise ValueError(f"Coordinate '{dim}' is not monotonic and cannot be sliced via `region`.")
            desc = vf.size >= 2 and vf[0] > vf[-1]
            lo, hi = sorted((b0, b1))
            sl = slice(hi, lo) if desc else slice(lo, hi)
            da = da.sel({dim: sl})
        if da.sizes[dim] == 0:
            raise ValueError(f"Region {bounds} selected 0 grid points along '{dim}'.")
    return da


def resolve_config_input_paths(data: Any) -> list[Path]:
    """Resolve a config ``data`` value (path, glob, or sequence of paths) to concrete paths."""
    if isinstance(data, (str, Path)):
        paths, _ = resolve_input_paths(data)
        return paths
    if isinstance(data, Sequence):
        resolved: list[Path] = []
        for item in data:
            paths, _ = resolve_input_paths(item)
            resolved.extend(paths)
        return resolved
    return []


_METADATA_ONLY = ContextVar("marine_extremes_metadata_only", default=False)


@contextmanager
def metadata_only():
    """Keep dry-run probes local and avoid hashing static fields or populating the probe cache."""
    token = _METADATA_ONLY.set(True)
    try:
        yield
    finally:
        _METADATA_ONLY.reset(token)


_IO_WORKER_THREAD_ENV = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "RAYON_NUM_THREADS")
_SPAWN_ENV_LOCK = threading.Lock()
_SPAWN_ENV_REFCOUNT = 0
_SPAWN_ENV_SAVED: dict[str, str | None] = {}


def _init_io_worker() -> None:
    for name in _IO_WORKER_THREAD_ENV:
        os.environ[name] = "1"


@contextmanager
def _single_thread_spawn_env() -> Iterator[None]:
    """Pin BLAS/OpenMP/Rayon thread envs safely across threads while spawning I/O workers."""
    global _SPAWN_ENV_REFCOUNT
    with _SPAWN_ENV_LOCK:
        if _SPAWN_ENV_REFCOUNT == 0:
            _SPAWN_ENV_SAVED.clear()
            for name in _IO_WORKER_THREAD_ENV:
                _SPAWN_ENV_SAVED[name] = os.environ.get(name)
                os.environ[name] = "1"
        _SPAWN_ENV_REFCOUNT += 1
    try:
        yield
    finally:
        with _SPAWN_ENV_LOCK:
            _SPAWN_ENV_REFCOUNT -= 1
            if _SPAWN_ENV_REFCOUNT == 0:
                for name, value in _SPAWN_ENV_SAVED.items():
                    if value is None:
                        os.environ.pop(name, None)
                    else:
                        os.environ[name] = value
                _SPAWN_ENV_SAVED.clear()


_WORKER_BYTES = 256 * 1024**2


def _reader_allowance(resources: dict, budget: int | None = None) -> int:
    # Available memory already excludes resident pages. Total caps include the parent.
    available = resources["avail_bytes"]
    caps = [n for n in (resources.get("hard_cap_bytes"), budget) if n is not None]
    if not caps:
        return available
    try:
        resident = int(Path("/proc/self/statm").read_text().split()[1]) * os.sysconf("SC_PAGE_SIZE")
    except (OSError, ValueError, IndexError, AttributeError):
        resident = _WORKER_BYTES
    return max(0, min(available, min(caps) - max(resident, _WORKER_BYTES)))


def _pool_limit(path: Path, resources: dict, *, allowance: int | None = None) -> tuple[int, bool, str]:
    cpus = runtime.pool_cpu_count()
    soft = resources.get("nofile_soft")
    # Reserve handles for input, output, and the executor's control pipes.
    fd_cap = max(1, (soft - 16) // 4) if soft and soft > 0 else 8
    network, _ = runtime.is_network_filesystem(path)
    memory = _reader_allowance(resources) if allowance is None else allowance
    ram_cap = max(1, memory // _WORKER_BYTES)
    limit = min(cpus, fd_cap, ram_cap, 4 if network else 8)
    location = "network" if network else "local"
    reason = f"{location} input, CPU/spawn cap {cpus}, FD cap {fd_cap}, RAM cap {ram_cap}"
    if cpus == 1:
        reason += " (single CPU or unguarded entry point)"
    return limit, network, reason


@dataclass
class OpenedInput:
    """Normalized xarray.DataArray along with any file handles to close after execution."""

    da: xr.DataArray
    time_dim: str
    spatial_dims: tuple[str, ...]
    spatial_shape: tuple[int, ...]
    spatial_coords: dict[str, np.ndarray]
    closers: list[Any]
    mask: Any | None = None
    spool: TileSpoolStore | None = None
    owns_spool: bool = True
    region_mask: np.ndarray | None = None
    region_axes: dict[str, list[float]] | None = None
    region_squeeze: bool | str | Sequence[str] = False
    squeezed_coords: dict[str, np.ndarray] = dataclass_field(default_factory=dict)

    io_workers: int = 1
    io_detail: str = ""
    preread_bytes: int = 0

    @property
    def source_file_count(self) -> int:
        if self.spool is not None:
            return self.spool.source_file_count
        sources = self.da.encoding.get("_mx_source_paths")
        return len(sources) if sources else int(bool(self.da.encoding.get("source")))

    @property
    def decode_policy(self) -> str:
        return self.da.encoding.get("_mx_decode_policy", DECODE_POLICY)

    def selected_coordinates(self) -> dict[str, Any]:
        """Scalar axis labels and units for cache identity and climatology side files."""
        return {
            key: (label.item(), str(self.da[key].attrs.get("units", "")))
            for key, label in self.squeezed_coords.items() if key in self.da.coords
        }

    def spatial_selection(self) -> np.ndarray | None:
        """Keep spatial exclusions for an external baseline, never time-varying masks."""
        if self.mask is None or self.time_dim in self.mask.dims:
            return self.region_mask
        mask = self.mask
        shape = dict(zip(self.spatial_dims, self.spatial_shape, strict=True))
        if self.region_mask is None:
            return xr.Variable(mask.dims, mask.values.copy()).set_dims(shape).values
        box = _active_box(self.region_mask)
        if box is None:
            return self.region_mask
        indexers = dict(zip(self.spatial_dims, box, strict=True))
        subset = mask.isel({d: indexers[d] for d in mask.dims})
        sizes = {d: sl.stop - sl.start for d, sl in indexers.items()}
        keep = self.region_mask.copy()
        keep[box] &= xr.Variable(subset.dims, subset.values).set_dims(sizes).values
        return keep

    def finish_preload(self) -> None:
        """Keep only an in-memory spatial mask for skipping empty strips.

        A static operand inside a time-varying rule excludes detection data
        only. Promoting it to a region would suppress external climatology.
        """
        if not (isinstance(self.mask, xr.DataArray) and self.mask._in_memory and self.time_dim not in self.mask.dims):
            self.mask = None

    def slice_outer(self, outer: slice) -> None:
        """Apply a contiguous outer shard to the data, its coordinates and any full cache."""
        dim = self.spatial_dims[0]
        if self.spool is not None:
            stride = math.prod(self.spatial_shape[1:])
            self.spool = self.spool.spatial_view(outer.start * stride, outer.stop * stride)
        if self.region_mask is not None:
            self.region_mask = self.region_mask[outer]
        self.da = self.da.isel({dim: outer})
        self.spatial_shape = (self.da.sizes[dim], *self.spatial_shape[1:])
        self.spatial_coords[dim] = self.spatial_coords[dim][outer]

    def close(self) -> None:
        """Close any underlying file/Dataset handles and temporary tile spool."""
        if self.spool is not None:
            if self.owns_spool:
                try:
                    self.spool.close()
                except Exception:
                    pass
            self.spool = None
        for obj in self.closers:
            try:
                obj.close()
            except Exception:
                pass
        self.closers.clear()


def _squeeze_singleton_dims(
    da: xr.DataArray,
    resolved_time_dim: Any,
    squeeze_singleton: bool | str | Sequence[str],
) -> xr.DataArray:
    """Drop requested length-1 non-time dimensions from a normalized DataArray."""
    if squeeze_singleton is True:
        candidates: Sequence[str] = [d for d in da.dims if d != resolved_time_dim and da.sizes[d] == 1]
    elif isinstance(squeeze_singleton, str):
        candidates = (squeeze_singleton,)
    elif isinstance(squeeze_singleton, Sequence) and not isinstance(squeeze_singleton, (bytes, bytearray)):
        candidates = squeeze_singleton
    else:
        return da

    to_drop = []
    for d in candidates:
        if d not in da.dims and str(d).lower() in _REGION_ALIAS_GROUPS[2][0]:
            hits = [dim for dim in da.dims if dim != resolved_time_dim
                    and _matches_region_axis(da, dim, *_REGION_ALIAS_GROUPS[2])]
            if len(hits) == 1:
                d = hits[0]
        if d in da.dims and d != resolved_time_dim and d not in to_drop:
            if da.sizes[d] != 1:
                raise ValueError(f"Cannot squeeze dim '{d}' of size {da.sizes[d]} != 1")
            to_drop.append(d)
    # Retain scalar labels and their CF attributes (especially depth units).
    return da.squeeze(to_drop, drop=False) if to_drop else da


def _selected_labels(original, squeezed):
    # Only enforce axes dropped here. A caller can explicitly select two
    # different levels before constructing a cross-depth mask.
    return {
        d: np.atleast_1d(squeezed.coords[d].values).copy()
        for d in original.dims if d not in squeezed.dims and d in squeezed.coords
    }


def resolve_input_paths(path: str | Path) -> tuple[list[Path], bool]:
    """Resolve an existing file/Zarr store or glob pattern to concrete path(s)."""
    p_str = str(path)
    if not p_str.strip():
        raise ValueError("Input path must be a non-empty string.")
    p = Path(p_str)
    if p.exists():
        return [p], False
    if any(ch in p_str for ch in ("*", "?", "[")):
        matched = sorted(glob_mod.glob(p_str))
        if not matched:
            raise FileNotFoundError(f"No files matched glob pattern: {p_str!r}")
        return [Path(m) for m in matched], True
    raise FileNotFoundError(f"Input path does not exist: {p}")


_CALENDAR_ALIASES: dict[str, str] = {
    "": "standard",
    "gregorian": "standard",
    "gregorian_calendar": "standard",
    "standard": "standard",
    "proleptic_gregorian": "proleptic_gregorian",
    "noleap": "noleap",
    "365_day": "noleap",
    "all_leap": "all_leap",
    "366_day": "all_leap",
    "360_day": "360_day",
    "julian": "julian",
    "none": "standard",
}
_PROBE_CACHE_MAX_ENTRIES = 65_536
_PROBE_CACHE: OrderedDict[tuple[Any, ...], _FileProbe] = OrderedDict()


def _probe_cache_get(key: tuple[Any, ...] | None) -> _FileProbe | None:
    if key is None:
        return None
    probe = _PROBE_CACHE.get(key)
    if probe is not None:
        _PROBE_CACHE.move_to_end(key)
    return probe


def _probe_cache_put(key: tuple[Any, ...] | None, probe: _FileProbe) -> None:
    if key is None:
        return
    _PROBE_CACHE[key] = probe
    _PROBE_CACHE.move_to_end(key)
    while len(_PROBE_CACHE) > _PROBE_CACHE_MAX_ENTRIES:
        _PROBE_CACHE.popitem(last=False)


def _attr_str(value: Any) -> str:
    if isinstance(value, (bytes, bytearray, np.bytes_)):
        return bytes(value).decode("utf-8", errors="replace")
    return str(value)


def _norm_calendar(value: Any) -> str:
    if value is None:
        return "standard"
    key = _attr_str(value).strip().lower()
    return _CALENDAR_ALIASES.get(key, key or "standard")


class _TimeValidationError(ValueError):
    """Intra-file time ordering/value validation failed."""


@dataclass(frozen=True)
class _VarMeta:
    dtype: np.dtype[Any]
    read_mode: str = "netcdf"
    compact: bool = False
    units: str = ""


@dataclass(frozen=True)
class _FileProbe:
    path: str
    time_days: np.ndarray | None = None
    calendar: str | None = None
    is_cf: bool = False
    time_dtype: np.dtype[Any] | None = None
    grid_sig: tuple[tuple[str, int], ...] = ()
    all_dim_sizes: tuple[tuple[str, int], ...] = ()
    schema_ok: bool = True
    static_hashes: dict[str, str] = dataclass_field(default_factory=dict)
    var_meta: dict[str, _VarMeta] = dataclass_field(default_factory=dict)
    missing_optional_vars: tuple[str, ...] = ()
    error: str | None = None
    error_kind: str | None = None


@dataclass(frozen=True)
class MultiFileManifest:
    """Chronological multi-file layout attached privately to a lazy xarray Dataset."""

    paths: tuple[Path, ...]
    time_dim: str
    time_cum_offsets: np.ndarray
    calendar: str

    @property
    def ordered_paths(self) -> tuple[Path, ...]:
        return self.paths


class _LazyMultiFileDataset(xr.Dataset):
    __slots__ = ("_mx_multifile_manifest",)


def _unmasked_array(raw: Any) -> np.ndarray:
    arr = np.ma.asarray(raw)
    if np.ma.isMaskedArray(arr):
        if np.any(np.ma.getmaskarray(arr)):
            raise _TimeValidationError("Time coordinate contains fill/missing values.")
        arr = np.ma.getdata(arr)
    return np.asarray(arr)


def _decode_time_days(raw: Any, units: Any, calendar: Any) -> tuple[np.ndarray, str, bool]:
    arr = _unmasked_array(raw)
    if arr.ndim != 1:
        raise _TimeValidationError(f"Time coordinate must be 1-D, got shape {arr.shape}.")
    unit_s = _attr_str(units).strip() if units is not None else ""
    if unit_s and _CF_TIME_UNITS_RE.match(unit_s):
        if _cftime is None:  # pragma: no cover
            raise _TimeValidationError("CF time decoding requires cftime.")
        cal = _norm_calendar(calendar)
        try:
            arr_f = np.asarray(arr, dtype=np.float64)
        except (TypeError, ValueError) as exc:
            raise _TimeValidationError(f"CF time coordinate is not numeric: {exc}") from exc
        if arr_f.size == 0:
            raise _TimeValidationError("Time coordinate is empty.")
        if not np.all(np.isfinite(arr_f)):
            raise _TimeValidationError("Time coordinate contains non-finite values.")
        try:
            dates = _cftime.num2date(arr_f, units=unit_s, calendar=cal)
            days = _cftime.date2num(dates, units=CF_TIME_UNITS, calendar=cal)
        except Exception as exc:
            raise _TimeValidationError(f"Failed to decode CF time units={unit_s!r} calendar={cal!r}: {exc}") from exc
        days_arr = np.asarray(days, dtype=np.float64)
        is_cf = True
    else:
        try:
            days_arr = np.asarray(arr, dtype=np.float64)
        except (TypeError, ValueError) as exc:
            raise _TimeValidationError(f"Time coordinate is not numeric: {exc}") from exc
        if days_arr.size == 0:
            raise _TimeValidationError("Time coordinate is empty.")
        if not np.all(np.isfinite(days_arr)):
            raise _TimeValidationError("Time coordinate contains non-finite values.")
        cal = "numeric"
        is_cf = False
    if days_arr.size > 1 and not bool(np.all(np.diff(days_arr) > 0)):
        raise _TimeValidationError("Time coordinate must be strictly increasing within each file.")
    return days_arr, cal, is_cf


_CF_MASK_ENCODING_KEYS = frozenset({"scale_factor", "add_offset", "_fillvalue", "missing_value", "_unsigned"})
_CF_RANGE_ATTR_KEYS = frozenset({"valid_min", "valid_max", "valid_range"})
_CF_SIG_EXACT_KEYS = frozenset(
    {
        "scale_factor",
        "add_offset",
        "_FillValue",
        "missing_value",
        "_Unsigned",
        "valid_min",
        "valid_max",
        "valid_range",
        "units",
        "calendar",
    }
)
_OPTIONAL_CF_TIME_1D_AUX_NAMES = frozenset({"average_t1", "average_t2", "average_dt"})
_OPTIONAL_CF_TIME_2D_BOUNDS_NAMES = frozenset(
    {"time_bnds", "time_bounds", "time_counter_bnds", "time_counter_bounds"}
)
_FAST_CF_UNITS_RE = re.compile(
    r"^\s*(days?|hours?|minutes?|mins?|seconds?|secs?|s|h|d)\s+since\s+"
    r"(\d{4})-(\d{1,2})-(\d{1,2})"
    r"(?:[T\s](\d{1,2}):(\d{2})(?::(\d{2})(?:\.(\d+))?)?)?\s*(?:Z|UTC)?\s*$",
    re.IGNORECASE,
)
_EPOCH_DATE = _dt.date(1970, 1, 1)
_UNIT_TO_DAYS_LD: dict[str, np.longdouble] = {
    "d": np.longdouble(1.0),
    "day": np.longdouble(1.0),
    "days": np.longdouble(1.0),
    "h": np.longdouble(1.0) / np.longdouble(24.0),
    "hour": np.longdouble(1.0) / np.longdouble(24.0),
    "hours": np.longdouble(1.0) / np.longdouble(24.0),
    "min": np.longdouble(1.0) / np.longdouble(1440.0),
    "mins": np.longdouble(1.0) / np.longdouble(1440.0),
    "minute": np.longdouble(1.0) / np.longdouble(1440.0),
    "minutes": np.longdouble(1.0) / np.longdouble(1440.0),
    "s": np.longdouble(1.0) / np.longdouble(86_400.0),
    "sec": np.longdouble(1.0) / np.longdouble(86_400.0),
    "secs": np.longdouble(1.0) / np.longdouble(86_400.0),
    "second": np.longdouble(1.0) / np.longdouble(86_400.0),
    "seconds": np.longdouble(1.0) / np.longdouble(86_400.0),
}
_TIMEDELTA_UNITS_RE = re.compile(
    r"^\s*(?:ns|nanoseconds?|us|microseconds?|ms|milliseconds?|s|secs?|seconds?|"
    r"m|mins?|minutes?|h|hrs?|hours?|d|days?|w|weeks?)\s*$",
    re.IGNORECASE,
)


def _is_optional_cf_time_aux(name: str, dims: tuple[str, ...], time_dim: str, ds: Any = None) -> bool:
    """Return True only for strict 1-D MOM time-avg or 2-D CF time-bounds auxiliary variables."""
    if name == time_dim or time_dim not in dims:
        return False
    lname = str(name).lower()
    if len(dims) == 1 and dims == (time_dim,):
        return lname in _OPTIONAL_CF_TIME_1D_AUX_NAMES
    t_l = str(time_dim).lower()
    if len(dims) != 2 or lname not in _OPTIONAL_CF_TIME_2D_BOUNDS_NAMES | {f"{t_l}_bnds", f"{t_l}_bounds"}:
        return False
    dim = dims[1] if dims[0] == time_dim else dims[0]
    if ds is None:
        return _is_time_bounds_dim(dim, 2, {})
    if isinstance(ds, xr.Dataset):
        return _is_time_bounds_dim(dim, ds.sizes[dim], ds.coords[dim].attrs if dim in ds.coords else {})
    attrs = vars(ds.variables[dim]) if dim in ds.variables else {}
    return _is_time_bounds_dim(dim, len(ds.dimensions[dim]), attrs)


def _nc_var_signature(ncvar: Any) -> tuple[str, tuple[tuple[str, str], ...]]:
    attrs: dict[str, str] = {}
    for k in ncvar.ncattrs():
        ks = str(k)
        kl = ks.lower()
        if ks in _CF_SIG_EXACT_KEYS or kl in _CF_MASK_ENCODING_KEYS or kl in _CF_RANGE_ATTR_KEYS:
            val = ncvar.getncattr(k)
            if val is None:
                continue
            if ks in ("units", "calendar"):
                attrs[ks] = _attr_str(val).strip()
            else:
                # Preserve exact attribute key case so case-variants never alias CF keys.
                attrs[ks] = str(np.asarray(val).dtype)
    return str(np.dtype(ncvar.dtype)), tuple(sorted(attrs.items()))


def _xr_var_nc_signature(var: xr.Variable) -> tuple[str, tuple[tuple[str, str], ...]]:
    raw_dtype = var.encoding.get("dtype", var.dtype)
    attrs: dict[str, str] = {}
    # Read from attrs first, then encoding (xarray moves CF decoding attrs into encoding).
    for src in (var.attrs, var.encoding):
        for k, val in src.items():
            ks = str(k)
            kl = ks.lower()
            if (ks in _CF_SIG_EXACT_KEYS or kl in _CF_MASK_ENCODING_KEYS or kl in _CF_RANGE_ATTR_KEYS) and val is not None:
                if ks in ("units", "calendar"):
                    attrs[ks] = _attr_str(val).strip()
                else:
                    attrs[ks] = str(np.asarray(val).dtype)
    return str(np.dtype(raw_dtype)), tuple(sorted(attrs.items()))


def _collect_template_nc_sigs(template_ds: xr.Dataset) -> dict[str, tuple[str, tuple[tuple[str, str], ...]]] | None:
    if _netCDF4 is None:
        return None
    try:
        return {str(name): _xr_var_nc_signature(var) for name, var in template_ds.variables.items()}
    except Exception:
        return None


def _hash_nc_variable(ncvar: Any, decoded_dtype: np.dtype[Any], *, max_chunk_bytes: int = 1024 * 1024) -> str:
    """Hash a netCDF4 variable in bounded-memory N-D chunks identically to `_hash_variable`."""
    shape = tuple(int(s) for s in ncvar.shape)
    dtype = np.dtype(decoded_dtype)
    numeric = dtype.kind in "biufc"
    kind_tag = (
        "int" if dtype.kind == "i"
        else "uint" if dtype.kind == "u"
        else "bool" if dtype.kind == "b"
        else "complex" if dtype.kind == "c"
        else "float" if dtype.kind == "f"
        else "other"
    )
    h = hashlib.blake2b(digest_size=16)
    h.update(f"{shape}|{kind_tag}|".encode())
    if 0 in shape:
        return h.hexdigest()

    def _normalize_chunk(raw_chunk: Any) -> Any:
        if dtype.kind in "fc":
            if np.ma.isMaskedArray(raw_chunk):
                data = np.ma.getdata(raw_chunk).astype(dtype, copy=False)
                return np.where(np.ma.getmaskarray(raw_chunk), np.nan, data)
            arr = np.asarray(raw_chunk)
            if arr.dtype.kind != dtype.kind:
                return arr.astype(dtype, copy=False)
            return arr
        return raw_chunk

    if len(shape) == 0:
        _hash_values_chunk(h, _normalize_chunk(ncvar[...]))
        return h.hexdigest()
    bytes_per_elem = 16 if dtype.kind == "c" else 8 if numeric else max(1, dtype.itemsize)
    max_elems = max(1, max_chunk_bytes // max(1, bytes_per_elem))
    first = True
    for sl in _iter_bounded_slices(shape, max_elems):
        chunk = _normalize_chunk(ncvar[sl])
        if numeric or np.ma.isMaskedArray(chunk):
            _hash_values_chunk(h, chunk)
        else:
            if not first:
                h.update(b"|")
            arr = np.asarray(chunk)
            h.update(b"|".join(_attr_str(x).encode("utf-8") for x in arr.reshape(-1)))
        first = False
    return h.hexdigest()


def _decode_nc_time_days_fast(
    raw: Any, units: Any, calendar: Any
) -> tuple[np.ndarray, str, bool, np.dtype[Any]] | None:
    """Fast exact CF/numeric time decoding for netCDF4 variables; returns None to delegate to xarray."""
    arr = _unmasked_array(raw)
    if arr.ndim != 1:
        raise _TimeValidationError(f"Time coordinate must be 1-D, got shape {arr.shape}.")
    if arr.size == 0:
        raise _TimeValidationError("Time coordinate is empty.")
    unit_s = _attr_str(units).strip() if units is not None else ""
    if unit_s and "since" in unit_s.lower():
        if not _CF_TIME_UNITS_RE.match(unit_s):
            # Delegate sub-second (e.g. milliseconds/microseconds/nanoseconds since ...) or
            # exotic CF time units to xarray rather than misclassifying as numeric.
            return None
        if arr.dtype.kind not in "iuf":
            return None
        cal = _norm_calendar(calendar)
        arr_f = np.asarray(arr, dtype=np.float64)
        if not np.all(np.isfinite(arr_f)):
            raise _TimeValidationError("Time coordinate contains non-finite values.")
        m = _FAST_CF_UNITS_RE.match(unit_s)
        if m is not None and cal in ("standard", "gregorian", "proleptic_gregorian"):
            unit_key = m.group(1).lower()
            unit_days = _UNIT_TO_DAYS_LD.get(unit_key)
            year, month, day = int(m.group(2)), int(m.group(3)), int(m.group(4))
            hour = int(m.group(5) or 0)
            minute = int(m.group(6) or 0)
            second = int(m.group(7) or 0)
            frac_s = m.group(8)
            if unit_days is not None and year >= 1600:
                try:
                    base_days = np.longdouble((_dt.date(year, month, day) - _EPOCH_DATE).days)
                except ValueError:
                    return None
                sec_of_day = np.longdouble(hour * 3600 + minute * 60 + second)
                if frac_s:
                    sec_of_day += np.longdouble(f"0.{frac_s}")
                origin_days = base_days + sec_of_day / np.longdouble(86_400.0)
                days_ld = origin_days + np.asarray(arr, dtype=np.longdouble) * unit_days
                if float(np.min(days_ld)) >= -135_140.0:  # >= 1600-01-01
                    if days_ld.size > 1 and not bool(np.all(np.diff(days_ld) > 0)):
                        raise _TimeValidationError("Time coordinate must be strictly increasing within each file.")
                    return days_ld, cal, True, np.dtype("datetime64[ns]")
        days_f64, cal, is_cf = _decode_time_days(arr, unit_s, calendar)
        return np.asarray(days_f64, dtype=np.longdouble), cal, is_cf, np.dtype("datetime64[ns]")
    if arr.dtype.kind not in "iuf":
        return None
    days_f64, cal, is_cf = _decode_time_days(arr, None, None)
    return days_f64, cal, is_cf, np.dtype(arr.dtype)


def _promote_masked_dtype(dtype: np.dtype[Any]) -> np.dtype[Any]:
    if dtype.kind == "f":
        return dtype
    if dtype.kind == "c":
        return np.dtype(np.complex128 if dtype.itemsize >= 16 else np.complex64)
    if dtype.kind in "iub":
        return np.dtype(np.float64)
    return np.dtype(np.float64)


_COMPACT_DTYPES = tuple(map(np.dtype, (np.float32, np.float16, np.int16, np.uint16)))


def _var_meta_for_xarray(var: xr.Variable, mask_and_scale: bool) -> _VarMeta:
    attrs_l = {str(k).lower() for k in var.attrs}
    enc_l = {str(k).lower() for k in var.encoding}
    has_range = bool(attrs_l & _CF_RANGE_ATTR_KEYS)
    has_mask_encoding = bool((attrs_l | enc_l) & _CF_MASK_ENCODING_KEYS)
    dtype = np.dtype(var.dtype)
    if mask_and_scale and has_range:
        dtype = _promote_masked_dtype(dtype)
    units = var.encoding.get("units", var.attrs.get("units"))
    unit_s = _attr_str(units) if units is not None else ""
    is_cf_time = bool(unit_s and _CF_TIME_UNITS_RE.match(unit_s.strip()))
    is_timedelta_units = bool(unit_s and _TIMEDELTA_UNITS_RE.match(unit_s))
    if mask_and_scale and has_range:
        read_mode = "netcdf_range"
    elif mask_and_scale and has_mask_encoding:
        read_mode = "xarray"
    elif dtype.kind in ("M", "m", "O") or is_cf_time or (mask_and_scale and is_timedelta_units):
        read_mode = "xarray"
    else:
        read_mode = "netcdf"
    compact = dtype in _COMPACT_DTYPES or np.dtype(var.encoding.get("dtype", dtype)) in _COMPACT_DTYPES
    return _VarMeta(dtype, read_mode, compact, normalized_units(var.attrs.get("units")))


def _hash_values_chunk(hasher: Any, values: Any) -> None:
    arr = np.asarray(values)
    if np.ma.isMaskedArray(values):
        data = np.ma.getdata(values)
        mask = np.ma.getmaskarray(values)
        if data.dtype.kind in "iu" and not np.any(mask):
            exact = data.astype(np.int64 if data.dtype.kind == "i" else np.uint64)
            hasher.update(np.ascontiguousarray(exact).tobytes())
        elif data.dtype.kind == "b" and not np.any(mask):
            hasher.update(np.ascontiguousarray(data.astype(np.uint8)).tobytes())
        elif data.dtype.kind in "biufc":
            f = data.astype(np.float64 if data.dtype.kind != "c" else np.complex128)
            f = np.where(mask, np.nan, f)
            hasher.update(np.ascontiguousarray(f).tobytes())
        else:
            payload = b"|".join(_attr_str(x).encode("utf-8") for x in np.asarray(data).reshape(-1))
            hasher.update(payload)
    elif arr.dtype.kind in "iu":
        exact = arr.astype(np.int64 if arr.dtype.kind == "i" else np.uint64)
        hasher.update(np.ascontiguousarray(exact).tobytes())
    elif arr.dtype.kind == "b":
        hasher.update(np.ascontiguousarray(arr.astype(np.uint8)).tobytes())
    elif arr.dtype.kind in "fc":
        f = arr.astype(np.float64 if arr.dtype.kind == "f" else np.complex128)
        hasher.update(np.ascontiguousarray(f).tobytes())
    else:
        payload = b"|".join(_attr_str(x).encode("utf-8") for x in arr.reshape(-1))
        hasher.update(payload)


def _iter_bounded_slices(shape: tuple[int, ...], max_elems: int) -> Iterator[tuple[slice, ...]]:
    """Yield N-D slice tuples covering `shape` where each tile has at most `max_elems` elements."""
    if not shape:
        yield ()
        return
    steps = [1] * len(shape)
    rem = max(1, int(max_elems))
    for axis in range(len(shape) - 1, -1, -1):
        size = shape[axis]
        if size <= rem:
            steps[axis] = size
            rem //= max(1, size)
        else:
            steps[axis] = max(1, rem)
            rem = 1
    ranges = [range(0, size, step) for size, step in zip(shape, steps, strict=True)]
    import itertools

    for starts in itertools.product(*ranges):
        yield tuple(slice(s, min(sz, s + st)) for s, sz, st in zip(starts, shape, steps, strict=True))


def _hash_variable(var: xr.Variable, *, max_chunk_bytes: int = 1024 * 1024) -> str:
    """Hash a variable in bounded-memory N-D chunks without materializing it whole."""
    shape = tuple(int(s) for s in var.shape)
    dtype = np.dtype(var.dtype)
    numeric = dtype.kind in "biufc"
    kind_tag = (
        "int" if dtype.kind == "i"
        else "uint" if dtype.kind == "u"
        else "bool" if dtype.kind == "b"
        else "complex" if dtype.kind == "c"
        else "float" if dtype.kind == "f"
        else "other"
    )
    h = hashlib.blake2b(digest_size=16)
    h.update(f"{shape}|{kind_tag}|".encode())
    if 0 in shape:
        return h.hexdigest()
    if var.ndim == 0:
        _hash_values_chunk(h, var.values)
        return h.hexdigest()
    bytes_per_elem = 16 if dtype.kind == "c" else 8 if numeric else max(1, dtype.itemsize)
    max_elems = max(1, max_chunk_bytes // max(1, bytes_per_elem))
    first = True
    for sl in _iter_bounded_slices(shape, max_elems):
        chunk = var.isel({dim: s for dim, s in zip(var.dims, sl, strict=True)}).values
        if numeric or np.ma.isMaskedArray(chunk):
            _hash_values_chunk(h, chunk)
        else:
            if not first:
                h.update(b"|")
            arr = np.asarray(chunk)
            h.update(b"|".join(_attr_str(x).encode("utf-8") for x in arr.reshape(-1)))
        first = False
    return h.hexdigest()


def _probe_cache_key(
    path: Path,
    *,
    time_dim: str,
    mask_and_scale: bool,
    expected_schema: dict[str, tuple[str, ...]],
    hash_specs: dict[str, tuple[int, ...]],
    template_sig_key: tuple[Any, ...] = (),
) -> tuple[Any, ...] | None:
    if _METADATA_ONLY.get():
        return None
    try:
        st = path.stat()
    except OSError:
        return None
    if not stat_mod.S_ISREG(st.st_mode):
        return None
    schema_sig = tuple(sorted((str(k), tuple(str(d) for d in v)) for k, v in expected_schema.items()))
    hash_sig = tuple(sorted((str(k), tuple(int(s) for s in shape)) for k, shape in hash_specs.items()))
    return (
        str(path),
        int(st.st_ino),
        int(st.st_mtime_ns),
        int(st.st_ctime_ns),
        int(st.st_size),
        str(time_dim),
        bool(mask_and_scale),
        schema_sig,
        hash_sig,
        template_sig_key,
    )


def _check_schema_with_optional_aux(
    var_dims: dict[str, tuple[str, ...]],
    expected_schema: dict[str, tuple[str, ...]],
    time_dim: str,
    ds: Any,
) -> tuple[bool, tuple[str, ...]]:
    missing_optional: list[str] = []
    for name, exp_dims in expected_schema.items():
        if name not in var_dims:
            if _is_optional_cf_time_aux(name, exp_dims, time_dim):
                missing_optional.append(name)
                continue
            return False, ()
        if var_dims[name] != exp_dims:
            return False, ()
    for name, dims in var_dims.items():
        if name not in expected_schema and not _is_optional_cf_time_aux(name, dims, time_dim, ds):
            return False, ()
    return True, tuple(sorted(missing_optional))


def _required_grid_dims(expected_schema: dict[str, tuple[str, ...]], time_dim: str) -> set[str]:
    return {
        str(d)
        for vname, dims in expected_schema.items()
        if not _is_optional_cf_time_aux(vname, dims, time_dim)
        for d in dims
        if str(d) != time_dim
    }


def _probe_file_xarray(
    path_str: str,
    time_dim: str,
    mask_and_scale: bool,
    expected_schema: dict[str, tuple[str, ...]],
    hash_specs: dict[str, tuple[int, ...]],
) -> _FileProbe:
    try:
        with _open_netcdf(path_str, mask_and_scale) as ds:
            var_dims = {str(k): tuple(str(d) for d in v.dims) for k, v in ds.variables.items()}
            schema_ok, missing_opt = _check_schema_with_optional_aux(var_dims, expected_schema, time_dim, ds)
            allowed_grid_dims = _required_grid_dims(expected_schema, time_dim)
            all_dim_sizes = tuple(sorted((str(d), int(size)) for d, size in ds.sizes.items() if str(d) != time_dim))
            grid_sig = tuple(
                (d, size)
                for d, size in all_dim_sizes
                if not allowed_grid_dims or d in allowed_grid_dims
            )
            var_meta = {
                str(vname): _var_meta_for_xarray(var, mask_and_scale)
                for vname, var in ds.variables.items()
            }
            time_days = None
            calendar = None
            is_cf = False
            time_dtype = None
            if time_dim in ds.variables:
                tc = ds.variables[time_dim]
                if tc.ndim == 1 and tc.dims == (time_dim,):
                    tinfo = _template_time_days(tc)
                    if tinfo is None:
                        if schema_ok:
                            return _FileProbe(path=path_str, error="Unable to decode time coordinate", error_kind="time")
                    else:
                        days, cal, is_cf_value = tinfo
                        if not np.all(np.isfinite(days)):
                            raise _TimeValidationError("Time coordinate contains non-finite values.")
                        if days.size > 1 and not bool(np.all(np.diff(days) > 0)):
                            raise _TimeValidationError("Time coordinate must be strictly increasing within each file.")
                        time_days = np.asarray(
                            days, dtype=np.longdouble if is_cf_value else np.float64
                        )
                        calendar = cal
                        is_cf = is_cf_value
                        time_dtype = np.dtype(tc.dtype)
                elif schema_ok:
                    schema_ok = False
            else:
                schema_ok = False
            static_hashes: dict[str, str] = {}
            for vname, shape in hash_specs.items():
                if vname not in ds.variables or ds.variables[vname].shape != shape:
                    schema_ok = False
                if vname in ds.coords or schema_ok:
                    static_hashes[vname] = _hash_variable(ds.variables[vname])
            return _FileProbe(
                path=path_str,
                time_days=time_days,
                calendar=calendar,
                is_cf=is_cf,
                time_dtype=time_dtype,
                grid_sig=grid_sig,
                all_dim_sizes=all_dim_sizes,
                schema_ok=schema_ok,
                static_hashes=static_hashes,
                var_meta=var_meta,
                missing_optional_vars=missing_opt,
            )
    except _TimeValidationError as exc:
        return _FileProbe(path=path_str, error=str(exc), error_kind="time")
    except Exception as exc:
        return _FileProbe(path=path_str, error=f"{type(exc).__name__}: {exc}", error_kind="open")


def _probe_file_netcdf4(
    path_str: str,
    time_dim: str,
    mask_and_scale: bool,
    expected_schema: dict[str, tuple[str, ...]],
    hash_specs: dict[str, tuple[int, ...]],
    template_nc_sigs: dict[str, tuple[str, tuple[tuple[str, str], ...]]] | None,
    template_var_meta: dict[str, _VarMeta] | None,
) -> _FileProbe | None:
    """Fast netCDF4-direct probe (~25x faster than xarray); returns None to delegate edge cases to xarray."""
    if _netCDF4 is None or template_nc_sigs is None or template_var_meta is None:
        return None
    try:
        with _NETCDF_LOCK, _netCDF4.Dataset(path_str, "r") as ds:
            ds.set_auto_maskandscale(mask_and_scale)
            var_dims = {str(k): tuple(str(d) for d in v.dimensions) for k, v in ds.variables.items()}
            schema_ok, missing_opt = _check_schema_with_optional_aux(var_dims, expected_schema, time_dim, ds)
            if not schema_ok or time_dim not in ds.variables:
                # Delegate schema mismatches to xarray so fallback metadata & validation stay exact.
                return None
            allowed_grid_dims = _required_grid_dims(expected_schema, time_dim)
            all_dim_sizes = tuple(
                sorted((str(d), int(len(dim))) for d, dim in ds.dimensions.items() if str(d) != time_dim)
            )
            grid_sig = tuple(
                (d, size)
                for d, size in all_dim_sizes
                if not allowed_grid_dims or d in allowed_grid_dims
            )
            missing_set = set(missing_opt)
            matched_var_meta: dict[str, _VarMeta] = {}
            for vname in expected_schema:
                if vname in missing_set or vname == time_dim:
                    continue
                ncvar = ds.variables[vname]
                if _nc_var_signature(ncvar) != template_nc_sigs.get(vname):
                    # Different raw dtype, packing, fill, or range attrs -> delegate to xarray for exact promotion.
                    return None
                if vname in hash_specs:
                    attrs_l = {str(k).lower() for k in ncvar.ncattrs()}
                    if mask_and_scale and (attrs_l & _CF_RANGE_ATTR_KEYS):
                        return None
                matched_var_meta[vname] = template_var_meta[vname]

            tvar = ds.variables[time_dim]
            if tuple(str(d) for d in tvar.dimensions) != (time_dim,):
                return None
            t_attrs_l = {str(k).lower() for k in tvar.ncattrs()}
            if not mask_and_scale and (t_attrs_l & _CF_MASK_ENCODING_KEYS):
                return None
            if mask_and_scale and (t_attrs_l & _CF_RANGE_ATTR_KEYS):
                return None
            raw_t = tvar[:]
            t_units = tvar.getncattr("units") if "units" in tvar.ncattrs() else None
            t_cal = tvar.getncattr("calendar") if "calendar" in tvar.ncattrs() else None
            decoded = _decode_nc_time_days_fast(raw_t, t_units, t_cal)
            if decoded is None:
                return None
            time_days, calendar, is_cf, time_dtype = decoded
            matched_var_meta[time_dim] = template_var_meta[time_dim]

            static_hashes: dict[str, str] = {}
            for vname, shape in hash_specs.items():
                ncvar = ds.variables[vname]
                if tuple(int(s) for s in ncvar.shape) != tuple(shape):
                    return None
                if matched_var_meta[vname].read_mode == "netcdf":
                    ncvar.set_auto_mask(False)
                static_hashes[vname] = _hash_nc_variable(ncvar, matched_var_meta[vname].dtype)
            return _FileProbe(
                path=path_str,
                time_days=time_days,
                calendar=calendar,
                is_cf=is_cf,
                time_dtype=time_dtype,
                grid_sig=grid_sig,
                all_dim_sizes=all_dim_sizes,
                schema_ok=True,
                static_hashes=static_hashes,
                var_meta=matched_var_meta,
                missing_optional_vars=missing_opt,
            )
    except _TimeValidationError as exc:
        return _FileProbe(path=path_str, error=str(exc), error_kind="time")
    except Exception:
        return None


def _probe_file_worker(
    args: tuple[
        str,
        str,
        bool,
        dict[str, tuple[str, ...]],
        dict[str, tuple[int, ...]],
        dict[str, tuple[str, tuple[tuple[str, str], ...]]] | None,
        dict[str, _VarMeta] | None,
    ]
) -> _FileProbe:
    path_str, time_dim, mask_and_scale, expected_schema, hash_specs, template_nc_sigs, template_var_meta = args
    fast = _probe_file_netcdf4(
        path_str,
        time_dim,
        mask_and_scale,
        expected_schema,
        hash_specs,
        template_nc_sigs,
        template_var_meta,
    )
    if fast is not None:
        return fast
    return _probe_file_xarray(path_str, time_dim, mask_and_scale, expected_schema, hash_specs)


DECODE_POLICY = "cf-packed-validity-v1"


def _packed_limits(attrs, dtype):
    """CF validity and missing-value attributes are in the packed numeric domain."""
    unsigned = str(attrs.get("_Unsigned", "")).lower()
    if dtype.kind == "i" and unsigned == "true":
        dtype = np.dtype(f"u{dtype.itemsize}")
    elif dtype.kind == "u" and unsigned == "false":
        dtype = np.dtype(f"i{dtype.itemsize}")

    def codes(name):
        values = np.asarray(attrs.get(name, [])).ravel()
        if unsigned in ("true", "false") and dtype.kind in "iu" and values.dtype.kind in "iu":
            values = values.astype(dtype)
        return values

    if "valid_range" in attrs:
        limits = codes("valid_range")
        if limits.size != 2:
            raise ValueError("CF valid_range must contain exactly two values.")
        lo, hi = limits[:1], limits[1:]
    else:
        lo = codes("valid_min") if "valid_min" in attrs else np.array([], dtype=dtype)
        hi = codes("valid_max") if "valid_max" in attrs else np.array([], dtype=dtype)
    return dtype, lo, hi, (*codes("_FillValue"), *codes("missing_value"))


def _decode_packed(values, *, attrs, dtype):
    packed, lo, hi, missing = _packed_limits(attrs, values.dtype)
    raw = np.asarray(values, dtype=packed)
    invalid = np.zeros(raw.shape, dtype=bool)
    for code in missing:
        invalid |= raw == code
    if lo.size:
        invalid |= raw < lo[0]
    if hi.size:
        invalid |= raw > hi[0]
    result = raw.astype(dtype)
    if invalid.any():
        result[invalid] = np.nan
    if "scale_factor" in attrs:
        result *= attrs["scale_factor"]
    if "add_offset" in attrs:
        result += attrs["add_offset"]
    return result


def _decode_netcdf(ds: xr.Dataset) -> xr.Dataset:
    """Use xarray's CF metadata and dtype choices, masking packed slabs before unpacking."""
    decoded = xr.decode_cf(ds)
    for name, var in ds.variables.items():
        attrs = var.attrs
        if not (_CF_RANGE_ATTR_KEYS.intersection(attrs) or "_Unsigned" in attrs):
            continue
        out = decoded.variables[name]
        if out.dtype.kind not in "iuf":
            continue
        dtype = _promote_masked_dtype(out.dtype) if _CF_RANGE_ATTR_KEYS.intersection(attrs) else out.dtype
        func = partial(_decode_packed, attrs=dict(attrs), dtype=dtype)
        data = lazy_elemwise_func(var._data, func=func, dtype=dtype)
        decoded[name] = xr.Variable(out.dims, data, attrs=out.attrs, encoding=out.encoding, fastpath=True)
    return decoded


def _open_netcdf(path, mask_and_scale=True):
    if not mask_and_scale:
        return xr.open_dataset(path, mask_and_scale=False)
    raw = xr.open_dataset(path, decode_cf=False)
    try:
        return _decode_netcdf(raw)
    except BaseException:
        raw.close()
        raise


def _mask_decoded_range(da: xr.DataArray) -> xr.DataArray:
    """Handle already CF-decoded xarray/Dask inputs without reapplying scale or offset."""
    enc = da.encoding
    if "_mx_decode_policy" in enc or not (_CF_RANGE_ATTR_KEYS.intersection(da.attrs) or "_Unsigned" in enc):
        return da
    if _CF_MASK_ENCODING_KEYS.intersection(k.lower() for k in da.attrs):
        return da  # A caller supplied a raw, explicitly undecoded variable.
    _, lo, hi, missing = _packed_limits({**enc, **da.attrs}, np.dtype(enc.get("dtype", da.dtype)))
    scale, offset = enc.get("scale_factor", 1), enc.get("add_offset", 0)
    dtype = _promote_masked_dtype(da.dtype)

    def mask(values):
        result = values.astype(dtype)
        for limit, lower in ((lo, True), (hi, False)):
            if limit.size:
                bound = limit.astype(dtype) * scale + offset
                invalid = result < bound[0] if lower == (scale >= 0) else result > bound[0]
                result[invalid] = np.nan
        for code in missing:
            result[result == (np.asarray(code, dtype=dtype) * scale + offset)] = np.nan
        return result

    if _METADATA_ONLY.get() and da.variable._in_memory:
        data = np.broadcast_to(np.zeros((), dtype=dtype), da.shape)
    else:
        data = mask(da.values) if da.variable._in_memory else lazy_elemwise_func(da.variable._data, func=mask, dtype=dtype)
    result = da.copy(data=data)
    result.encoding["_mx_decode_policy"] = DECODE_POLICY
    return result


def _open_mfdataset_fallback(paths: list[Path], mask_and_scale: bool, *, zarr: bool = False) -> xr.Dataset:
    kw: dict[str, Any] = {
        "combine": "by_coords",
        "join": "outer",
        "data_vars": "minimal",
        "coords": "minimal",
        "compat": "no_conflicts",
        "mask_and_scale": mask_and_scale,
    }
    if _METADATA_ONLY.get():
        # Combining static fields with no_conflicts can materialize every value.
        kw.update(compat="override")
    if zarr:
        kw.update(engine="zarr", consolidated=False)
    if mask_and_scale:
        kw.update(decode_cf=False, mask_and_scale=False, preprocess=_decode_netcdf)
    if not zarr and importlib.util.find_spec("dask") is not None:
        # Keep large heterogeneous fallback arrays lazy so open_mfdataset does not
        # eagerly materialize multi-hundred-GiB variables into RAM during combine.
        kw["chunks"] = {}
    return xr.open_mfdataset([str(q) for q in paths], **kw)


def _datetime64_to_cf_days(vals: np.ndarray) -> np.ndarray:
    arr = np.asarray(vals)
    if arr.size == 0:
        return np.asarray([], dtype=np.float64)
    try:
        years = arr.astype("datetime64[Y]").astype(np.int64) + 1970
        if bool(np.all((years >= 1678) & (years <= 2261))):
            ns = arr.astype("datetime64[ns]").astype(np.int64)
            return ns.astype(np.longdouble) / (np.longdouble(86_400.0) * np.longdouble(1e9))
        if bool(np.all((years >= -290_000) & (years <= 294_000))):
            us = arr.astype("datetime64[us]").astype(np.int64)
            return us.astype(np.longdouble) / (np.longdouble(86_400.0) * np.longdouble(1e6))
    except (OverflowError, ValueError, TypeError):
        pass
    return np.asarray(time_to_cf_days(arr)[0], dtype=np.float64)


def _cf_days_to_time_precise(t_days: np.ndarray, t_units: str, t_cal: str) -> np.ndarray:
    days = np.asarray(t_days, dtype=np.longdouble).reshape(-1)
    if days.size == 0:
        return np.array([], dtype="datetime64[ns]")
    cal_l = str(t_cal).lower()
    can_use_dt64 = t_units == CF_TIME_UNITS and (
        cal_l == "proleptic_gregorian"
        or (cal_l in ("standard", "gregorian") and float(np.min(days)) >= -141427.0)
    )
    if can_use_dt64:
        try:
            total_sec = days * np.longdouble(86_400.0)
            sec_floor = np.floor(total_sec).astype(np.int64)
            sec_dt = sec_floor.astype("datetime64[s]")
            years = sec_dt.astype("datetime64[Y]").astype(np.int64) + 1970
            if bool(np.all((years >= 1678) & (years <= 2261))):
                ns = np.round(days * np.longdouble(86_400.0) * np.longdouble(1e9)).astype(np.int64)
                return ns.astype("datetime64[ns]")
            if bool(np.all((years >= -290_000) & (years <= 294_000))):
                us = np.round(days * np.longdouble(86_400.0) * np.longdouble(1e6)).astype(np.int64)
                return us.astype("datetime64[us]")
        except (OverflowError, ValueError, TypeError):
            pass
    return cf_days_to_time(np.asarray(days, dtype=np.float64), t_units, t_cal)


def _ensure_strictly_increasing_time(values: np.ndarray, time_dim: str, paths: Sequence[Path]) -> None:
    arr = np.asarray(values).reshape(-1)
    if arr.size <= 1:
        return
    if arr.dtype.kind == "M":
        ok = bool(np.all(arr[1:] > arr[:-1]))
    elif arr.dtype == object:
        try:
            ok = all(bool(arr[i + 1] > arr[i]) for i in range(arr.size - 1))
        except TypeError:
            ok = False
    else:
        try:
            ok = bool(np.all(np.diff(arr.astype(np.float64)) > 0))
        except (TypeError, ValueError):
            ok = False
    if not ok:
        raise ValueError(
            f"Reconstructed time coordinate for '{time_dim}' is not strictly increasing across "
            f"{[str(p) for p in paths]}; refusing to return duplicate or out-of-order timestamps."
        )


def _template_time_days(tc: xr.Variable) -> tuple[np.ndarray, str, bool] | None:
    vals = np.asarray(tc.values)
    if vals.ndim != 1 or vals.size == 0:
        return None
    enc_cal = tc.encoding.get("calendar", tc.attrs.get("calendar"))
    try:
        if vals.dtype.kind == "M":
            days = _datetime64_to_cf_days(vals)
            cal = _norm_calendar(enc_cal if enc_cal is not None else "standard")
            return days, cal, True
        if vals.dtype == object:
            first = vals[0]
            if not (hasattr(first, "calendar") or hasattr(first, "year")):
                return None
            obj_cal = getattr(first, "calendar", None)
            days = np.asarray(time_to_cf_days(vals)[0], dtype=np.float64)
            cal = _norm_calendar(enc_cal if enc_cal is not None else (obj_cal if obj_cal is not None else "standard"))
            return days, cal, True
        days = np.asarray(vals, dtype=np.float64)
        return days, "numeric", False
    except (TypeError, ValueError):
        return None


def _probe_paths(
    paths: list[Path],
    template_probe: _FileProbe,
    *,
    time_dim: str,
    mask_and_scale: bool,
    expected_schema: dict[str, tuple[str, ...]],
    hash_specs: dict[str, tuple[int, ...]],
    template_nc_sigs: dict[str, tuple[str, tuple[tuple[str, str], ...]]] | None,
    template_var_meta: dict[str, _VarMeta],
    parallel: bool,
) -> list[_FileProbe]:
    probes: list[_FileProbe | None] = [None] * len(paths)
    probes[0] = template_probe
    template_sig_key = (
        tuple(sorted(template_var_meta.items())),
        tuple(sorted(template_nc_sigs.items())) if template_nc_sigs is not None else (),
    )
    keys: list[tuple[Any, ...] | None] = [
        _probe_cache_key(
            Path(p),
            time_dim=time_dim,
            mask_and_scale=mask_and_scale,
            expected_schema=expected_schema,
            hash_specs=hash_specs,
            template_sig_key=template_sig_key,
        )
        for p in paths
    ]
    _probe_cache_put(keys[0], template_probe)
    pending: list[tuple[int, Path, tuple[Any, ...] | None]] = []
    for i, p in enumerate(paths[1:], start=1):
        key = keys[i]
        cached = _probe_cache_get(key)
        if cached is not None:
            probes[i] = cached
        else:
            pending.append((i, Path(p), key))
    if pending:
        args = [
            (
                str(p),
                time_dim,
                mask_and_scale,
                expected_schema,
                hash_specs,
                template_nc_sigs,
                template_var_meta,
            )
            for _, p, _ in pending
        ]
        fresh: list[_FileProbe] | None = None
        if (parallel and not _METADATA_ONLY.get() and len(args) >= 64
                and (workers := _pool_limit(paths[0], runtime.probe_host_resources())[0]) >= 2):
            chunksize = max(1, len(args) // (workers * 4))
            try:
                mp_ctx = _mp.get_context("spawn")
                with _single_thread_spawn_env():
                    with concurrent.futures.ProcessPoolExecutor(max_workers=workers, mp_context=mp_ctx, initializer=_init_io_worker) as pool:
                        fresh = list(pool.map(_probe_file_worker, args, chunksize=chunksize))
            except Exception:
                # Worker probes catch all file-level errors themselves; an exception
                # escaping the pool is a spawn/startup failure, so retry serially.
                fresh = None
        if fresh is None:
            fresh = [_probe_file_worker(a) for a in args]
        for (i, _p, key), probe in zip(pending, fresh, strict=True):
            probes[i] = probe
            if key is not None and probe.error is None:
                _probe_cache_put(key, probe)
    out: list[_FileProbe] = []
    for probe in probes:
        assert probe is not None
        out.append(probe)
    return out


def _read_direct_netcdf_slice(path, name, key, decode, mode):
    """Worker-only basic hyperslab read, using the same CF decoder on just this variable."""
    if _netCDF4 is None:
        return _read_netcdf_slice(path, name, key, decode, mode)
    with _NETCDF_LOCK, _netCDF4.Dataset(str(path), "r") as nc:
        var = nc.variables[name]
        var.set_auto_maskandscale(False)
        values = np.asarray(var[key])
        if not decode or mode == "netcdf":
            return values
        # Packing and fill codes may differ between files. Decode before promotion
        # to the manifest dtype, exactly as for a lazy xarray file read.
        attrs = {k: var.getncattr(k) for k in var.ncattrs()}
        raw = xr.Variable(var.dimensions, values, attrs=attrs)
    return np.asarray(_decode_netcdf(xr.Dataset({name: raw}))[name].values)


def _read_netcdf_slice(path: str | Path, name: str, key: tuple[Any, ...], decode: bool, mode: str) -> np.ndarray:
    if mode == "netcdf" and _netCDF4 is not None:
        try:
            with _NETCDF_LOCK, _netCDF4.Dataset(str(path), "r") as nc:
                var = nc.variables[name]
                # Plain variables have no declared missing values. Ignore implicit NetCDF fills.
                var.set_auto_maskandscale(False)
                return np.asarray(var[key])
        except OSError:
            raise
        except Exception:
            pass  # Release the non-reentrant lock before xarray acquires it.

    with _open_netcdf(path, decode) as ds:
        var = ds[name]
        return np.asarray(var.isel(dict(zip(var.dims, key, strict=True))).values)


class _LazyMultiFileArray(BackendArray):
    """BackendArray reading only files intersecting the requested time selection."""

    def __init__(
        self,
        paths: tuple[Path, ...],
        time_cum_offsets: np.ndarray,
        variable_name: str,
        shape: tuple[int, ...],
        dtype: Any,
        *,
        time_axis: int | None,
        time_dim: str,
        mask_and_scale: bool,
        file_modes: tuple[str, ...] | None = None,
    ) -> None:
        self.paths = tuple(Path(p) for p in paths)
        self.time_cum_offsets = np.asarray(time_cum_offsets, dtype=np.int64)
        self.variable_name = variable_name
        self.time_dim = str(time_dim)
        self.mask_and_scale = bool(mask_and_scale)
        self.shape = tuple(int(s) for s in shape)
        self.dtype = np.dtype(dtype)
        self._time_axis = time_axis
        self._file_modes = tuple(file_modes) if file_modes is not None else tuple(
            "netcdf" for _ in self.paths
        )

    def _coerce(self, data: Any) -> np.ndarray:
        arr = np.asarray(data)
        if arr.dtype != self.dtype:
            arr = arr.astype(self.dtype, copy=False)
        return arr

    def _mode(self, file_i: int) -> str:
        if file_i < len(self._file_modes):
            return self._file_modes[file_i]
        return self._file_modes[-1] if self._file_modes else "netcdf"

    def _read_file_raw(self, path: Path, key: tuple[Any, ...], file_i: int) -> np.ndarray:
        return self._coerce(_read_netcdf_slice(path, self.variable_name, key, self.mask_and_scale, self._mode(file_i)))

    def _read_file_indexed(self, path: Path, key: tuple[Any, ...], file_i: int) -> np.ndarray:
        # xarray sorts outer indexers. Split wrapped longitudes at the gap between runs.
        for axis, index in enumerate(key):
            if isinstance(index, np.ndarray):
                gaps = np.flatnonzero(np.diff(index) != 1)
                if len(gaps) == 1:
                    out_axis = sum(not isinstance(k, int) for k in key[:axis])
                    return np.concatenate([
                        self._read_file_indexed(path, (*key[:axis], slice(run[0], run[-1] + 1), *key[axis + 1:]), file_i)
                        for run in np.split(index, gaps + 1)
                    ], axis=out_axis)
        return self._read_file_raw(path, key, file_i)

    def __getitem__(self, key: Any) -> Any:
        return xr_indexing.explicit_indexing_adapter(
            key, self.shape, xr_indexing.IndexingSupport.OUTER, self._getitem
        )

    @staticmethod
    def _normalize_key(key: tuple[Any, ...], shape: tuple[int, ...]) -> tuple[Any, ...]:
        out: list[Any] = []
        for k, n in zip(key, shape, strict=True):
            if isinstance(k, (int, np.integer)):
                idx = int(k)
                if idx < 0:
                    idx += n
                if idx < 0 or idx >= n:
                    raise IndexError(f"index {k} is out of bounds for axis with size {n}")
                out.append(idx)
            elif isinstance(k, slice):
                start, stop, step = k.indices(n)
                out.append(slice(start, stop, step))
            else:
                arr = np.asarray(k)
                if arr.dtype.kind == "b":
                    if arr.shape != (n,):
                        raise IndexError(f"Boolean indexer shape {arr.shape} does not match axis size {n}")
                    arr = np.flatnonzero(arr)
                if arr.ndim != 1:
                    raise IndexError(f"Unsupported fancy indexer shape {arr.shape}")
                arr = arr.astype(np.int64, copy=False)
                if arr.size:
                    arr = np.where(arr < 0, arr + n, arr)
                    if bool(np.any((arr < 0) | (arr >= n))):
                        raise IndexError(f"index is out of bounds for axis with size {n}")
                out.append(arr)
        return tuple(out)

    @staticmethod
    def _shape_for_key(key: tuple[Any, ...]) -> tuple[int, ...]:
        dims = []
        for k in key:
            if isinstance(k, slice):
                dims.append(len(range(k.start, k.stop, k.step)))
            elif not isinstance(k, (int, np.integer)):
                dims.append(int(np.asarray(k).size))
        return tuple(dims)

    def _getitem(self, key: tuple[Any, ...]) -> np.ndarray:
        if len(key) != len(self.shape):
            raise IndexError(f"Expected {len(self.shape)} indices, got {len(key)}")
        norm = self._normalize_key(key, self.shape)
        out_shape = self._shape_for_key(norm)
        if 0 in out_shape:
            return np.empty(out_shape, dtype=self.dtype)
        if self._time_axis is None:
            return self._read_file_indexed(self.paths[0], norm, 0)
        ax = self._time_axis
        tk = norm[ax]
        if isinstance(tk, (int, np.integer)):
            file_i = int(np.searchsorted(self.time_cum_offsets, int(tk), side="right") - 1)
            file_i = max(0, min(file_i, len(self.paths) - 1))
            local_key = list(norm)
            local_key[ax] = int(tk) - int(self.time_cum_offsets[file_i])
            return self._read_file_indexed(self.paths[file_i], tuple(local_key), file_i)
        result_ax = sum(1 for i in range(ax) if not isinstance(norm[i], (int, np.integer)))
        if isinstance(tk, np.ndarray):
            uniq = np.unique(tk)
            file_ids = np.searchsorted(self.time_cum_offsets, uniq, side="right") - 1
            file_ids = np.clip(file_ids, 0, len(self.paths) - 1)
            parts: list[np.ndarray] = []
            cursor = 0
            while cursor < uniq.size:
                file_i = int(file_ids[cursor])
                end = cursor + 1
                while end < uniq.size and int(file_ids[end]) == file_i:
                    end += 1
                local_idx = uniq[cursor:end] - int(self.time_cum_offsets[file_i])
                local_lo = int(local_idx[0])
                local_hi = int(local_idx[-1]) + 1
                local_key = list(norm)
                local_key[ax] = slice(local_lo, local_hi, 1)
                block = self._read_file_indexed(self.paths[file_i], tuple(local_key), file_i)
                parts.append(np.take(block, local_idx - local_lo, axis=result_ax))
                cursor = end
            if not parts:
                return np.empty(out_shape, dtype=self.dtype)
            unique_values = parts[0] if len(parts) == 1 else np.concatenate(parts, axis=result_ax)
            if np.array_equal(tk, uniq):
                return self._coerce(unique_values)
            order = np.searchsorted(uniq, tk)
            return self._coerce(np.take(unique_values, order, axis=result_ax))
        start, stop, step = tk.start, tk.stop, tk.step
        if step < 0:
            asc_key = list(norm)
            asc_key[ax] = slice(stop + 1, start + 1, 1)
            arr = self._getitem(tuple(asc_key))
            slicer: list[Any] = [slice(None)] * arr.ndim
            slicer[result_ax] = slice(None, None, step)
            return np.ascontiguousarray(arr[tuple(slicer)])
        if start >= stop:
            return np.empty(out_shape, dtype=self.dtype)
        first_file = int(np.searchsorted(self.time_cum_offsets, start, side="right") - 1)
        last_file = int(np.searchsorted(self.time_cum_offsets, stop - 1, side="right") - 1)
        first_file = max(0, first_file)
        last_file = min(len(self.paths) - 1, last_file)
        parts = []
        for file_i in range(first_file, last_file + 1):
            f0 = int(self.time_cum_offsets[file_i])
            f1 = int(self.time_cum_offsets[file_i + 1])
            g0 = max(start, f0)
            g1 = min(stop, f1)
            if g0 >= g1:
                continue
            first = g0 + ((start - g0) % step)
            if first >= g1:
                continue
            count = (g1 - 1 - first) // step + 1
            local_start = first - f0
            local_stop = local_start + (count - 1) * step + 1
            local_key = list(norm)
            local_key[ax] = slice(local_start, local_stop, step)
            parts.append(self._read_file_indexed(self.paths[file_i], tuple(local_key), file_i))
        if not parts:
            return np.empty(out_shape, dtype=self.dtype)
        result = parts[0] if len(parts) == 1 else np.concatenate(parts, axis=result_ax)
        return self._coerce(result)


def _open_time_concatenated(paths: list[Path], *, mask_and_scale: bool) -> xr.Dataset | None:
    template_path = paths[0]
    template_ds = _open_netcdf(template_path, mask_and_scale)
    try:
        try:
            time_dim = str(resolve_time_dim(template_ds))
        except ValueError:
            return None
        if time_dim not in template_ds.variables:
            return None
        tc = template_ds.variables[time_dim]
        if tc.ndim != 1 or tc.dims != (time_dim,):
            return None
        tinfo = _template_time_days(tc)
        if tinfo is None:
            return None
        days0, cal0, is_cf0 = tinfo
        if not np.all(np.isfinite(days0)):
            raise ValueError(f"Time coordinate in '{template_path}' contains non-finite values.")
        if days0.size > 1 and not bool(np.all(np.diff(days0) > 0)):
            raise ValueError(f"Time coordinate in '{template_path}' is not strictly increasing.")
        expected_schema = {
            str(name): tuple(str(d) for d in var.dims) for name, var in template_ds.variables.items()
        }
        hash_specs: dict[str, tuple[int, ...]] = {}
        template_hashes: dict[str, str] = {}
        coord_names = {str(k) for k in template_ds.coords}
        data_var_names = {str(k) for k in template_ds.data_vars}
        for name, var in template_ds.variables.items():
            sname = str(name)
            if sname == time_dim or time_dim in var.dims:
                continue
            if _METADATA_ONLY.get() and sname not in coord_names:
                continue
            hash_specs[sname] = tuple(int(s) for s in var.shape)
            template_hashes[sname] = _hash_variable(var)
        req_grid_dims = _required_grid_dims(expected_schema, time_dim)
        template_all_dims = tuple(
            sorted((str(d), int(size)) for d, size in template_ds.sizes.items() if str(d) != time_dim)
        )
        template_grid = tuple(
            (d, size)
            for d, size in template_all_dims
            if not req_grid_dims or d in req_grid_dims
        )
        time_vars = [str(n) for n, v in template_ds.data_vars.items() if time_dim in v.dims]
        if not time_vars:
            return None
        time_dtype = np.dtype(tc.dtype)
        template_var_meta = {
            str(name): _var_meta_for_xarray(var, mask_and_scale)
            for name, var in template_ds.variables.items()
        }
        template_probe = _FileProbe(
            path=str(template_path),
            time_days=days0,
            calendar=cal0,
            is_cf=is_cf0,
            time_dtype=time_dtype,
            grid_sig=template_grid,
            all_dim_sizes=template_all_dims,
            schema_ok=True,
            static_hashes=template_hashes,
            var_meta=template_var_meta,
        )
        # Snapshot schema/metadata and close the template file before scanning, so
        # worker processes never inherit an open libhdf5 handle and FD usage stays tiny.
        time_dims = tuple(tc.dims)
        time_enc = dict(tc.encoding)
        time_attrs = dict(tc.attrs)
        var_order: list[
            tuple[str, tuple[str, ...], tuple[int, ...], np.dtype[Any], dict[str, Any], dict[str, Any], bool, bool, np.ndarray | None]
        ] = []
        for name, var in template_ds.variables.items():
            sname = str(name)
            is_coord = sname in coord_names
            is_dim_coord = is_coord and (
                var.ndim == 0 or (var.ndim == 1 and var.dims == (sname,) and sname in template_ds.dims)
            )
            eager = np.asarray(var.values) if is_dim_coord and sname != time_dim else None
            var_order.append(
                (
                    sname,
                    tuple(str(d) for d in var.dims),
                    tuple(int(s) for s in var.shape),
                    var.dtype,
                    dict(var.attrs),
                    dict(var.encoding),
                    is_coord,
                    is_dim_coord,
                    eager,
                )
            )
        template_attrs = dict(template_ds.attrs)
        template_encoding = dict(template_ds.encoding)
        template_nc_sigs = _collect_template_nc_sigs(template_ds)
        template_ds.close()
        probes = _probe_paths(
            paths,
            template_probe,
            time_dim=time_dim,
            mask_and_scale=mask_and_scale,
            expected_schema=expected_schema,
            hash_specs=hash_specs,
            template_nc_sigs=template_nc_sigs,
            template_var_meta=template_var_meta,
            parallel=len(paths) >= 64,
        )
        for probe in probes:
            if probe.error_kind == "time":
                raise ValueError(f"Invalid time coordinate in '{probe.path}': {probe.error}")
            if probe.error is not None:
                raise OSError(f"Failed to read input file '{probe.path}': {probe.error}")
        calendars = sorted({str(p.calendar) for p in probes if p.time_days is not None})
        if len(calendars) > 1:
            raise ValueError(
                f"Incompatible CF calendars across files for time dimension '{time_dim}': {calendars}. "
                "Mixing calendars (e.g. standard vs proleptic_gregorian or non-Gregorian) can mis-order dates."
            )
        for name in time_vars:
            units = {p.var_meta[name].units for p in probes if name in p.var_meta} - {""}
            if len(units) > 1:
                raise ValueError(f"Incompatible units for variable '{name}' across files: {sorted(units)}")
        # Equal-sized spatial tiles may legitimately cover the same dates.
        spatial_keys = sorted(coord_names & template_hashes.keys())
        by_grid: dict[Any, list[_FileProbe]] = {}
        for p in probes:
            if p.time_days is not None:
                coords = tuple((k, p.static_hashes[k]) for k in spatial_keys if k in p.static_hashes)
                by_grid.setdefault(coords or p.grid_sig, []).append(p)
        for group in by_grid.values():
            ordered_group = sorted(group, key=lambda p: (p.time_days[0], p.time_days[-1]))
            for prev, curr in zip(ordered_group, ordered_group[1:], strict=False):
                if prev.time_days[-1] >= curr.time_days[0]:
                    raise ValueError(
                        f"Overlapping or duplicate timestamps between '{prev.path}' and '{curr.path}' "
                        f"for time dimension '{time_dim}'; refusing to silently drop files."
                    )
        if len(by_grid) > 1 or any(not p.schema_ok for p in probes):
            return None
        if any(p.grid_sig != template_grid for p in probes):
            return None
        for name, expected_hash in template_hashes.items():
            mismatched = [p.path for p in probes if p.static_hashes.get(name) != expected_hash]
            if not mismatched:
                continue
            if name in data_var_names:
                raise ValueError(
                    f"Static non-time variable '{name}' differs across files (e.g. '{mismatched[0]}'); "
                    "refusing to silently override it with the first file."
                )
            if name in coord_names:
                return None
        ordered = sorted(probes, key=lambda p: (p.time_days[0], p.time_days[-1]))
        lengths = [int(p.time_days.size) for p in ordered]
        cum = np.concatenate(([0], np.cumsum(lengths, dtype=np.int64))).astype(np.int64)
        all_days = np.concatenate([np.asarray(p.time_days, dtype=np.longdouble) for p in ordered])
        ordered_paths = tuple(Path(p.path) for p in ordered)
        dropped_optional = {v for p in probes for v in p.missing_optional_vars}
        if any(not _is_optional_cf_time_aux(name, expected_schema[name], time_dim, template_ds) for name in dropped_optional):
            return None
        # Validate every non-time dimension belonging to any retained variable (including
        # retained optional bounds variables so differing vertex counts like bnds=2 vs 4
        # never slip past shape checks).
        retained_dims = {
            str(d)
            for sname, dims in expected_schema.items()
            if sname not in dropped_optional
            for d in dims
            if str(d) != time_dim
        }
        template_dim_map = dict(template_all_dims)
        for p in probes:
            p_dim_map = dict(p.all_dim_sizes)
            for d in retained_dims:
                if p_dim_map.get(d) != template_dim_map.get(d):
                    return None
        if dropped_optional:
            if time_attrs.get("bounds") in dropped_optional:
                time_attrs.pop("bounds", None)
            if time_enc.get("bounds") in dropped_optional:
                time_enc.pop("bounds", None)
        promoted_dtypes: dict[str, np.dtype[Any]] = {}
        for sname in expected_schema:
            if sname in dropped_optional:
                continue
            dtypes = [
                p.var_meta[sname].dtype for p in probes if sname in p.var_meta
            ]
            if not dtypes:
                continue
            promoted = dtypes[0]
            for candidate in dtypes[1:]:
                try:
                    promoted = np.result_type(promoted, candidate)
                except (TypeError, ValueError, np.exceptions.DTypePromotionError):
                    if any(d.kind == "O" for d in dtypes):
                        promoted = np.dtype(object)
                    else:
                        promoted = np.dtype(np.float64)
            promoted_dtypes[sname] = np.dtype(promoted)
        if cal0 == "numeric":
            time_dtypes = [p.time_dtype for p in ordered if p.time_dtype is not None]
            if time_dtypes:
                combined_dtype = time_dtypes[0]
                for candidate in time_dtypes[1:]:
                    try:
                        combined_dtype = np.result_type(combined_dtype, candidate)
                    except (TypeError, ValueError, np.exceptions.DTypePromotionError):
                        combined_dtype = np.dtype(np.float64)
            else:
                combined_dtype = np.dtype(np.float64)
            if combined_dtype.kind in "iu":
                if bool(np.all(all_days == np.rint(all_days))):
                    combined_time = np.rint(all_days).astype(combined_dtype)
                else:
                    combined_time = all_days.astype(np.float64)
            else:
                combined_time = np.asarray(all_days, dtype=combined_dtype)
        else:
            combined_time = _cf_days_to_time_precise(all_days, CF_TIME_UNITS, cal0)
            time_enc["units"] = CF_TIME_UNITS
            time_enc["calendar"] = cal0
            time_enc.pop("scale_factor", None)
            time_enc.pop("add_offset", None)
        _ensure_strictly_increasing_time(combined_time, time_dim, ordered_paths)
        data_vars: dict[str, xr.Variable] = {}
        coords: dict[str, xr.Variable] = {}
        for sname, dims, shape, dtype, attrs, encoding, is_coord, is_dim_coord, eager in var_order:
            if sname in dropped_optional:
                continue
            dtype = promoted_dtypes.get(sname, dtype)
            if sname in time_vars and encoding.get("dtype") in _COMPACT_DTYPES:
                if not all(p.var_meta[sname].compact for p in ordered):
                    encoding.pop("dtype")
            if sname == time_dim:
                new_var = xr.Variable(time_dims, combined_time, attrs=time_attrs, encoding=time_enc)
            elif is_dim_coord and eager is not None:
                new_var = xr.Variable(dims, eager, attrs=attrs, encoding=encoding)
            else:
                time_axis = dims.index(time_dim) if time_dim in dims else None
                if time_axis is not None:
                    out_shape = list(shape)
                    out_shape[time_axis] = int(all_days.size)
                    file_modes = tuple(
                        p.var_meta.get(sname, _VarMeta(np.dtype(dtype))).read_mode
                        for p in ordered
                    )
                else:
                    out_shape = list(shape)
                    file_modes = (
                        ordered[0].var_meta.get(sname, _VarMeta(np.dtype(dtype))).read_mode,
                    )
                backend = _LazyMultiFileArray(
                    ordered_paths,
                    cum,
                    sname,
                    tuple(out_shape),
                    dtype,
                    time_axis=time_axis,
                    time_dim=time_dim,
                    mask_and_scale=mask_and_scale,
                    file_modes=file_modes,
                )
                new_var = xr.Variable(
                    dims, xr_indexing.LazilyIndexedArray(backend), attrs=attrs, encoding=encoding
                )
            if is_coord:
                coords[sname] = new_var
            else:
                data_vars[sname] = new_var
        out = _LazyMultiFileDataset(data_vars=data_vars, coords=coords, attrs=template_attrs)
        out.encoding.update(template_encoding)
        out._mx_multifile_manifest = MultiFileManifest(
            paths=ordered_paths,
            time_dim=time_dim,
            time_cum_offsets=cum,
            calendar=cal0,
        )
        return out
    finally:
        try:
            template_ds.close()
        except Exception:
            pass


def open_path_dataset(
    data: str | Path | Sequence[str | Path],
    *,
    mask_and_scale: bool = True,
) -> tuple[xr.Dataset, list[Path]]:
    """Open a file, Zarr dir, glob, or path sequence lazily without loading arrays."""
    if isinstance(data, (str, Path)):
        paths, is_multi = resolve_input_paths(data)
    else:
        paths = [Path(p) for p in data]
        is_multi = True
    if is_multi:
        zarr = all(q.is_dir() or q.suffix == ".zarr" for q in paths)
        ds = None
        if not zarr and all(q.is_file() for q in paths):
            ds = _open_time_concatenated(paths, mask_and_scale=mask_and_scale)
        if ds is None:
            if _METADATA_ONLY.get() and not zarr:
                raise ValueError("Cannot safely plan a heterogeneous multi-file input without reading fields.")
            ds = _open_mfdataset_fallback(paths, mask_and_scale, zarr=zarr)
        sources = tuple(p.resolve() for p in paths)
        for var in ds.variables.values():
            var.encoding["_mx_source_paths"] = sources
            var.encoding["_mx_decode_policy"] = DECODE_POLICY if mask_and_scale else "raw"
        return ds, paths
    p = paths[0]
    is_zarr = p.is_dir() or p.suffix == ".zarr"
    ds = (
        xr.open_zarr(p, consolidated=False, decode_cf=not mask_and_scale, mask_and_scale=False)
        if is_zarr
        else _open_netcdf(p, mask_and_scale)
    )
    if is_zarr and mask_and_scale:
        try:
            ds = _decode_netcdf(ds)
        except BaseException:
            ds.close()
            raise
    for var in ds.variables.values():
        var.encoding["_mx_decode_policy"] = DECODE_POLICY if mask_and_scale else "raw"
    return ds, paths


def open_data_input(
    data: Any,
    *,
    var: str | None = None,
    time: Any | None = None,
    time_dim: str | None = "auto",
    squeeze_singleton: bool | str | Sequence[str] = False,
) -> OpenedInput:
    """Normalize 1D/3D/4D/N-D inputs (ndarray, Series, DataArray, Dataset, paths, globs, SpoolHandle)."""
    from marine_extremes.spool import SpoolHandle

    if isinstance(data, SpoolHandle):
        return data.as_opened()
    closers: list[Any] = []
    synth_time_dim = "time" if (time_dim is None or time_dim == "auto") else str(time_dim)
    try:
        if isinstance(data, xr.DataArray):
            da = data
        elif isinstance(data, xr.Dataset):
            da = select_dataset_var(data, var, time_dim=time_dim)
        elif isinstance(data, pd.Series):
            t_vals = time if time is not None else data.index
            da = xr.DataArray(
                np.broadcast_to(0.0, data.shape) if _METADATA_ONLY.get() else data.to_numpy(dtype=np.float64),
                dims=(synth_time_dim,),
                coords={synth_time_dim: t_vals},
                name=data.name or var or "value",
            )
        elif isinstance(data, Sequence) and not isinstance(data, (bytes, bytearray)) and len(data) == 0:
            raise ValueError("Input data sequence is empty.")
        elif isinstance(data, (str, Path)) or (
            isinstance(data, Sequence)
            and not isinstance(data, (bytes, bytearray))
            and isinstance(data[0], (str, Path))
        ):
            ds, _ = open_path_dataset(data)
            closers.append(ds)
            da = select_dataset_var(ds, var, time_dim=time_dim)
        else:
            if _METADATA_ONLY.get() and hasattr(data, "shape") and hasattr(data, "dtype"):
                arr = np.broadcast_to(np.zeros((), dtype=data.dtype), data.shape)
            else:
                arr = np.asarray(data)
            if arr.ndim == 0:
                raise ValueError("Input array must be at least 1D (got 0D scalar).")
            if time is None:
                raise ValueError("Passing a raw numpy array requires explicit `time=...`.")
            t_arr = np.asarray(time)
            if t_arr.ndim != 1:
                raise ValueError("`time` must be a 1D array.")
            n_t = t_arr.shape[0]
            t_coord: Any = (synth_time_dim, t_arr, dict(time.attrs)) if isinstance(time, xr.DataArray) else t_arr
            if arr.ndim == 1:
                if arr.shape[0] != n_t:
                    raise ValueError(f"1D array length {arr.shape[0]} != len(time) {n_t}")
                da = xr.DataArray(arr, dims=(synth_time_dim,), coords={synth_time_dim: t_coord}, name=var or "value")
            else:
                # Auto-detect whether time is axis 0 (Python/CF) or axis -1 (MATLAB m_mhw)
                if arr.shape[0] == n_t:
                    t_axis = 0
                elif arr.shape[-1] == n_t:
                    t_axis = arr.ndim - 1
                else:
                    raise ValueError(
                        f"Could not match len(time)={n_t} to first or last axis of shape {arr.shape}"
                    )
                dims = []
                spatial_i = 0
                for ax in range(arr.ndim):
                    if ax == t_axis:
                        dims.append(synth_time_dim)
                    else:
                        dims.append(f"dim_{spatial_i}")
                        spatial_i += 1
                coords: dict[str, Any] = {synth_time_dim: t_coord}
                for ax, dname in enumerate(dims):
                    if dname != synth_time_dim:
                        coords[dname] = np.arange(arr.shape[ax], dtype=np.int64)
                da = xr.DataArray(arr, dims=tuple(dims), coords=coords, name=var or "value")
            if isinstance(time, xr.DataArray) and time.encoding:
                da.coords[synth_time_dim].encoding.update(time.encoding)

        da = _mask_decoded_range(da)
        resolved_time_dim = resolve_time_dim(da, time_dim)
        original = da
        da = _squeeze_singleton_dims(da, resolved_time_dim, squeeze_singleton)

        spatial_dims = tuple(d for d in da.dims if d != resolved_time_dim)
        spatial_shape = tuple(int(da.sizes[d]) for d in spatial_dims)
        spatial_coords: dict[str, np.ndarray] = {}
        for d in spatial_dims:
            if d in da.coords and da.coords[d].ndim == 1 and da.coords[d].dims == (d,):
                spatial_coords[d] = np.asarray(da.coords[d].values)
            else:
                spatial_coords[d] = np.arange(da.sizes[d], dtype=np.int64)

        return OpenedInput(
            da=da,
            time_dim=resolved_time_dim,
            squeezed_coords=_selected_labels(original, da),
            spatial_dims=spatial_dims,
            spatial_shape=spatial_shape,
            spatial_coords=spatial_coords,
            closers=closers,
        )
    except BaseException:
        for obj in closers:
            try:
                obj.close()
            except Exception:
                pass
        raise


@dataclass(frozen=True)
class SpatialTile:
    """Rectangular spatial slice corresponding to a strictly contiguous flat pixel range."""

    isel_dict: dict[str, slice]
    flat_start: int
    flat_end: int
    tile_shape: tuple[int, ...]

    @property
    def n_pixels(self) -> int:
        return self.flat_end - self.flat_start


def iter_spatial_tiles(
    spatial_dims: tuple[str, ...],
    spatial_shape: tuple[int, ...],
    max_tile_pixels: int,
) -> Iterator[SpatialTile]:
    """Yield contiguous rectangular tiles partitioning ``0..prod(spatial_shape)`` in row-major order.

    Every yielded tile satisfies:
    1. Pure rectangular slice ``isel_dict`` for fast NetCDF/Zarr slicing.
    2. Strictly contiguous flat pixel range ``[flat_start, flat_end)`` so CSR offsets and
       streamed Parquet batches assemble in a single pass with zero global sorting.
    """
    if not spatial_dims:
        yield SpatialTile(isel_dict={}, flat_start=0, flat_end=1, tile_shape=())
        return

    max_tile_pixels = max(1, int(max_tile_pixels))
    total_pixels = int(math.prod(spatial_shape))
    if total_pixels <= max_tile_pixels:
        yield SpatialTile(
            isel_dict={d: slice(0, n) for d, n in zip(spatial_dims, spatial_shape, strict=False)},
            flat_start=0,
            flat_end=total_pixels,
            tile_shape=spatial_shape,
        )
        return

    ndim = len(spatial_shape)
    # Trailing stride after axis `a`: number of pixels per unit step along axis `a`.
    strides = [1] * ndim
    for a in range(ndim - 2, -1, -1):
        strides[a] = strides[a + 1] * spatial_shape[a + 1]

    # Pick the outermost axis whose trailing stride fits inside max_tile_pixels.
    split_axis = ndim - 1
    for a in range(ndim):
        if strides[a] <= max_tile_pixels:
            split_axis = a
            break

    step = max(1, max_tile_pixels // strides[split_axis])
    # Align split step to 16-row HDF5 chunk boundaries so tiles do not trigger chunk read-modify-write.
    if step >= 16:
        step = (step // 16) * 16
    prefix_ranges = [range(spatial_shape[a]) for a in range(split_axis)]
    flat_cursor = 0

    for prefix in itertools.product(*prefix_ranges):
        axis_len = spatial_shape[split_axis]
        for start in range(0, axis_len, step):
            stop = min(axis_len, start + step)
            isel_dict: dict[str, slice] = {}
            tile_shape_list: list[int] = []
            for a in range(split_axis):
                isel_dict[spatial_dims[a]] = slice(prefix[a], prefix[a] + 1)
                tile_shape_list.append(1)
            isel_dict[spatial_dims[split_axis]] = slice(start, stop)
            tile_shape_list.append(stop - start)
            for a in range(split_axis + 1, ndim):
                isel_dict[spatial_dims[a]] = slice(0, spatial_shape[a])
                tile_shape_list.append(spatial_shape[a])

            n_pix = int(math.prod(tile_shape_list))
            yield SpatialTile(
                isel_dict=isel_dict,
                flat_start=flat_cursor,
                flat_end=flat_cursor + n_pix,
                tile_shape=tuple(tile_shape_list),
            )
            flat_cursor += n_pix


def iter_shard_tiles(
    spatial_dims: tuple[str, ...],
    spatial_shape: tuple[int, ...],
    max_tile_pixels: int,
    flat_start: int,
    flat_end: int,
) -> Iterator[SpatialTile]:
    """Yield contiguous rectangular tiles covering exactly ``[flat_start, flat_end)`` in row-major order."""
    if flat_start >= flat_end:
        return
    if not spatial_dims:
        if flat_start == 0 and flat_end == 1:
            yield SpatialTile(isel_dict={}, flat_start=0, flat_end=1, tile_shape=())
        return
    total_pixels = int(math.prod(spatial_shape))
    if flat_start == 0 and flat_end == total_pixels:
        yield from iter_spatial_tiles(spatial_dims, spatial_shape, max_tile_pixels)
        return

    max_tile_pixels = max(1, int(max_tile_pixels))
    ndim = len(spatial_shape)
    strides = [1] * ndim
    for a in range(ndim - 2, -1, -1):
        strides[a] = strides[a + 1] * spatial_shape[a + 1]

    cur = int(flat_start)
    end = int(flat_end)
    while cur < end:
        coords = list(np.unravel_index(cur, spatial_shape))
        rem = end - cur
        split_axis = ndim - 1
        for a in range(ndim):
            if all(coords[j] == 0 for j in range(a + 1, ndim)) and strides[a] <= rem and strides[a] <= max_tile_pixels:
                split_axis = a
                break
        max_steps = min(
            spatial_shape[split_axis] - coords[split_axis],
            rem // strides[split_axis],
            max(1, max_tile_pixels // strides[split_axis]),
        )
        isel_dict: dict[str, slice] = {}
        tile_shape_list: list[int] = []
        for a in range(split_axis):
            isel_dict[spatial_dims[a]] = slice(coords[a], coords[a] + 1)
            tile_shape_list.append(1)
        isel_dict[spatial_dims[split_axis]] = slice(coords[split_axis], coords[split_axis] + max_steps)
        tile_shape_list.append(max_steps)
        for a in range(split_axis + 1, ndim):
            isel_dict[spatial_dims[a]] = slice(0, spatial_shape[a])
            tile_shape_list.append(spatial_shape[a])
        n_pix = max_steps * strides[split_axis]
        yield SpatialTile(
            isel_dict=isel_dict,
            flat_start=cur,
            flat_end=cur + n_pix,
            tile_shape=tuple(tile_shape_list),
        )
        cur += n_pix


def resolve_working_dtype(da: xr.DataArray, working_dtype: str = "auto") -> np.dtype:
    """Choose compact float32 tile buffers for float32/packed-int16 inputs, or float64 otherwise."""
    if working_dtype == "float32":
        return np.dtype(np.float32)
    if working_dtype == "float64":
        return np.dtype(np.float64)
    if working_dtype != "auto":
        raise ValueError(f"working_dtype must be 'auto', 'float32', or 'float64', got '{working_dtype}'")
    dt = np.dtype(da.dtype)
    if dt in _COMPACT_DTYPES:
        return np.dtype(np.float32)
    # Check raw on-disk CF encoding dtype (mask_and_scale upcasts int16+float64 scale_factor to float64)
    enc_dt = da.encoding.get("dtype")
    if enc_dt is not None and np.dtype(enc_dt) in _COMPACT_DTYPES:
        return np.dtype(np.float32)
    return np.dtype(np.float64)


def estimate_max_tile_pixels(
    memory_limit_bytes: int,
    n_clim_time: int,
    n_det_time: int,
    *,
    return_clim: bool = True,
    return_valid_count: bool = False,
    return_intensity_ts: bool,
    return_daily_category_ts: bool,
    return_event_category_ts: bool,
    return_diagnostics: bool = False,
    moving_n_years: int = 0,
    year_len: int = 366,
    input_itemsize: int = 8,
    clim_itemsize: int = 8,
    intensity_itemsize: int = 8,
    n_intensity_arrays: int = 1,
    extra_curves_count: int = 0,
    n_input_time: int | None = None,
    min_duration: int = 5,
    n_event_dirs: int = 1,
) -> int:
    """Estimate safe tile pixel count staying comfortably within ``memory_limit_bytes``."""
    n_pair = n_clim_time + n_det_time
    if n_input_time is not None:
        n_load = int(n_input_time)
        # When climatology and detection share the full tile buffer verbatim, only one active copy exists.
        n_copy = n_load if (n_clim_time == n_det_time == n_load or n_clim_time == 0) else n_pair
        bytes_per_pixel = input_itemsize * (n_load + n_copy)
    else:
        bytes_per_pixel = input_itemsize * n_pair * 2
    if extra_curves_count > 0:
        bytes_per_pixel += 8 * extra_curves_count * n_det_time
    # Raw EventRecord (144 B) and packed event columns coexist at peak.
    step_span = max(1, int(min_duration)) + 1
    max_events_per_pixel = max(0, int(n_event_dirs)) * ((int(n_det_time) + step_span - 1) // step_span)
    bytes_per_pixel += 288 * max_events_per_pixel
    n_clim_slots = (moving_n_years if moving_n_years > 0 else 1) * year_len
    if return_clim:
        # Rust emits f64 clim/thresholds before optional float32 cast on scatter
        bytes_per_pixel += (8 + clim_itemsize) * 3 * n_clim_slots
    if return_valid_count:
        # Rust emits int32 n_valid + sink/writer scatter buffer
        bytes_per_pixel += 8 * n_clim_slots
    if return_intensity_ts and n_intensity_arrays > 0:
        # Rust allocates f64 intensity buffer(s) before optional f32 cast on scatter
        bytes_per_pixel += n_intensity_arrays * (8 + intensity_itemsize) * n_det_time
    if return_daily_category_ts:
        bytes_per_pixel += n_det_time * 2
    if return_diagnostics:
        bytes_per_pixel += n_det_time * (16 + 6 + 2 * intensity_itemsize + 5)
    if return_event_category_ts:
        bytes_per_pixel += n_det_time * 2
    bytes_per_pixel = max(int(math.ceil(bytes_per_pixel * 1.5)), 1024)
    return max(1, int(memory_limit_bytes // bytes_per_pixel))


def slice_da_to_tile(
    arr: xr.DataArray,
    tile: SpatialTile,
    spatial_dims: tuple[str, ...],
    time_dim: str,
    time_slice: slice | np.ndarray | None,
    *,
    time_first: bool = False,
) -> tuple[np.ndarray, list[str], bool]:
    """Slice a DataArray onto ``tile`` and return ``(values, sp_present, has_time)``."""
    has_time = time_dim in arr.dims
    sel: dict[str, Any] = {d: tile.isel_dict[d] for d in spatial_dims if d in arr.dims}
    if has_time and time_slice is not None:
        sel[time_dim] = time_slice
    sub = arr.isel(sel)
    sp_present = [d for d in spatial_dims if d in sub.dims]
    if has_time:
        tr_dims = [time_dim, *sp_present] if time_first else [*sp_present, time_dim]
    else:
        tr_dims = sp_present
    return np.asarray(sub.transpose(*tr_dims).values), sp_present, has_time


def broadcast_tile_bool(
    m_arr: np.ndarray,
    sp_present: list[str],
    has_time: bool,
    spatial_dims: tuple[str, ...],
    tile: SpatialTile,
    n_time: int,
    *,
    time_first: bool = False,
) -> np.ndarray:
    """Broadcast a tile bool array to ``(n_pixels,)``, ``(n_pixels, n_time)``, or ``(n_time, n_pixels)``."""
    shape_with_ones = tuple(tile.tile_shape[i] if d in sp_present else 1 for i, d in enumerate(spatial_dims))
    if has_time:
        if time_first:
            bcast = np.broadcast_to(m_arr.reshape((n_time, *shape_with_ones)), (n_time, *tile.tile_shape))
            return bcast.reshape(n_time, tile.n_pixels)
        bcast = np.broadcast_to(m_arr.reshape((*shape_with_ones, n_time)), (*tile.tile_shape, n_time))
        return bcast.reshape(tile.n_pixels, n_time)
    bcast = np.broadcast_to(m_arr.reshape(shape_with_ones), tile.tile_shape)
    return bcast.reshape(tile.n_pixels)


def _extract_tile_mask(
    mask: xr.DataArray,
    tile: SpatialTile,
    spatial_dims: tuple[str, ...],
    time_dim: str,
    time_slice: slice | np.ndarray | None,
    n_time: int,
    *,
    time_first: bool = False,
) -> np.ndarray:
    """Evaluate only the requested spatial tile (and time slice) of a lazy bool mask."""
    vals, sp_present, has_time = slice_da_to_tile(
        mask, tile, spatial_dims, time_dim, time_slice, time_first=time_first
    )
    return broadcast_tile_bool(
        np.asarray(vals, dtype=bool), sp_present, has_time, spatial_dims, tile, n_time, time_first=time_first
    )


def _static_tile_selection(
    tile: SpatialTile, spatial_dims: tuple[str, ...], time_dim: str, mask: Any, region_mask: np.ndarray | None,
) -> np.ndarray | None:
    """Intersect exclusions known without touching a lazy array."""
    keep = None if region_mask is None else region_mask[tuple(tile.isel_dict[d] for d in spatial_dims)]
    if keep is not None and not keep.any():
        return keep
    operand = getattr(mask, "_mask_arr", mask)
    if isinstance(operand, xr.DataArray) and time_dim not in operand.dims and operand._in_memory:
        m = _extract_tile_mask(operand, tile, spatial_dims, time_dim, None, 1).reshape(tile.tile_shape)
        if getattr(mask, "_invert_mask", False):
            m = ~m
        keep = m if keep is None else keep & m
    return keep


def _active_box(keep: np.ndarray) -> tuple[slice, ...] | None:
    """Return local bounds, or None for empty support. Avoid per-pixel index arrays."""
    # Horizontal masks often broadcast across dozens of identical depth layers.
    view = keep[tuple(slice(0, 1) if stride == 0 else slice(None) for stride in keep.strides)]
    if not view.any():
        return None
    bounds = []
    for axis, stride in enumerate(keep.strides):
        if stride == 0:
            bounds.append(slice(0, keep.shape[axis]))
            continue
        indices = np.flatnonzero(view.any(axis=tuple(i for i in range(view.ndim) if i != axis)))
        bounds.append(slice(int(indices[0]), int(indices[-1]) + 1))
    return tuple(bounds)


def _scatter_box(
    values: np.ndarray, shape: tuple[int, ...], box: tuple[slice, ...], *, time_first: bool,
) -> np.ndarray:
    """Restore the original row-major pixel numbering after a rectangular read."""
    n_time = values.shape[0 if time_first else 1]
    out = np.full((n_time, math.prod(shape)) if time_first else (math.prod(shape), n_time), np.nan, values.dtype)
    grid = out.reshape((n_time, *shape) if time_first else (*shape, n_time))
    target = grid[(slice(None), *box) if time_first else (*box, slice(None))]
    target[...] = values.reshape(target.shape)
    return out


def _load_tile_2d(
    da: xr.DataArray,
    tile: SpatialTile,
    time_dim: str,
    time_slice: slice | np.ndarray | None,
    dtype: np.dtype | type,
    mask: Any | None,
    *,
    time_first: bool,
    region_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Read one spatial tile as C-contiguous ``(n_time, n_pixels)`` or ``(n_pixels, n_time)``."""
    spatial_dims = tuple(d for d in da.dims if d != time_dim)
    keep = _static_tile_selection(tile, spatial_dims, time_dim, mask, region_mask)
    if keep is not None and not keep.all():
        box = _active_box(keep)
        if box is None:
            n = da.sizes[time_dim]
            if isinstance(time_slice, slice):
                n = len(range(n)[time_slice])
            elif time_slice is not None:
                n = np.count_nonzero(time_slice) if time_slice.dtype.kind == "b" else time_slice.size
            return np.full((n, tile.n_pixels) if time_first else (tile.n_pixels, n), np.nan, dtype)
        shape = tuple(sl.stop - sl.start for sl in box)
        if shape != tile.tile_shape:
            selectors = {}
            for d, sl in zip(spatial_dims, box, strict=True):
                start = tile.isel_dict[d].start or 0
                selectors[d] = slice(start + sl.start, start + sl.stop)
            inner = SpatialTile(selectors, 0, math.prod(shape), shape)
            values = _read_tile_2d(da, inner, time_dim, time_slice, dtype, mask, time_first, region_mask)
            return _scatter_box(values, tile.tile_shape, box, time_first=time_first)
    return _read_tile_2d(da, tile, time_dim, time_slice, dtype, mask, time_first, region_mask)


def _read_tile_2d(
    da: xr.DataArray, tile: SpatialTile, time_dim: str, time_slice: slice | np.ndarray | None,
    dtype: np.dtype | type, mask: Any, time_first: bool, region_mask: np.ndarray | None,
) -> np.ndarray:
    spatial_dims = tuple(d for d in da.dims if d != time_dim)
    sel: dict[str, Any] = dict(tile.isel_dict)
    if time_slice is not None:
        sel[time_dim] = time_slice
    sub = da.isel(sel)
    n_time = int(sub.sizes[time_dim])
    out_shape = (n_time, tile.n_pixels) if time_first else (tile.n_pixels, n_time)

    out_dtype = np.dtype(dtype)
    can_rust_out = out_dtype in (np.dtype(np.float32), np.dtype(np.float64))
    m_flat: np.ndarray | None = None
    aux_prepared: tuple[np.ndarray, int | None] | None = None
    is_lazy_mask = mask is not None and hasattr(mask, "eval_tile_for_rust_inplace")
    if is_lazy_mask:
        all_excluded, m_flat, aux_prepared = mask.eval_tile_for_rust_inplace(
            tile, spatial_dims, time_dim, time_slice, n_time, time_first=time_first, allow_rust_aux=can_rust_out
        )
        if all_excluded:
            return np.full(out_shape, np.nan, dtype=out_dtype)
    elif mask is not None:
        m_flat = _extract_tile_mask(mask, tile, spatial_dims, time_dim, time_slice, n_time, time_first=time_first)
        if not np.any(m_flat):
            return np.full(out_shape, np.nan, dtype=out_dtype)

    if region_mask is not None:
        from marine_extremes.masking import LazyMask

        selected = region_mask[tuple(tile.isel_dict[d] for d in spatial_dims)].reshape(-1)
        if not selected.any():
            return np.full(out_shape, np.nan, dtype=out_dtype)
        m_flat = LazyMask._combine_flat_masks(m_flat, selected, time_first=time_first)

    raw_arr = np.asarray(sub.values)
    target_axis = 0 if time_first else -1
    raw_2d = np.moveaxis(raw_arr, sub.dims.index(time_dim), target_axis).reshape(out_shape)

    def _ensure_writable(arr: np.ndarray) -> np.ndarray:
        if (not arr.flags.writeable) or (da._in_memory and np.shares_memory(arr, da.values)):
            return arr.copy()
        return arr

    if is_lazy_mask and (aux_prepared is not None or mask.reuse_primary_data):
        can_rust_raw = raw_2d.dtype in (np.dtype(np.float32), np.dtype(np.float64))
        if mask.reuse_primary_data and raw_2d.dtype != out_dtype:
            if can_rust_raw:
                work = _ensure_writable(np.ascontiguousarray(raw_2d))
                mask.apply_rust_rules_inplace(work, aux_prepared, include_primary_data_rules=True)
                out = np.ascontiguousarray(work, dtype=out_dtype)
            else:
                m_data = mask.eval_data_rules_on_pixels_x_time(raw_2d)
                m_flat = mask._combine_flat_masks(m_flat, m_data, time_first=time_first)
                out = np.ascontiguousarray(raw_2d, dtype=out_dtype)
                if aux_prepared is not None and can_rust_out:
                    out = _ensure_writable(out)
                    mask.apply_rust_rules_inplace(out, aux_prepared, include_primary_data_rules=False)
        elif can_rust_out:
            out = _ensure_writable(np.ascontiguousarray(raw_2d, dtype=out_dtype))
            mask.apply_rust_rules_inplace(
                out, aux_prepared, include_primary_data_rules=mask.reuse_primary_data
            )
        else:
            if mask.reuse_primary_data:
                m_data = mask.eval_data_rules_on_pixels_x_time(raw_2d)
                m_flat = mask._combine_flat_masks(m_flat, m_data, time_first=time_first)
            out = np.ascontiguousarray(raw_2d, dtype=out_dtype)
    else:
        out = np.ascontiguousarray(raw_2d, dtype=out_dtype)

    if m_flat is not None and not np.all(m_flat):
        out = _ensure_writable(out)
        if can_rust_out:
            m_c = np.ascontiguousarray(m_flat, dtype=np.bool_)
            m_axis = (1 if time_first else 0) if m_c.ndim == 1 else None
            _core.apply_mask_inplace(out, m_c, aux_axis=m_axis)
        elif m_flat.ndim == 1:
            if time_first:
                out[:, ~m_flat] = np.nan
            else:
                out[~m_flat, :] = np.nan
        else:
            out[~m_flat] = np.nan
    return out


def load_tile_as_pixels_x_time(
    opened: OpenedInput,
    tile: SpatialTile,
    time_slice: slice | np.ndarray | None = None,
    dtype: np.dtype | type = np.float64,
) -> np.ndarray:
    """Read one rectangular spatial tile and return C-contiguous (n_pixels, n_time)."""
    if opened.spool is not None:
        values = opened.spool.read_tile(tile, time_slice, dtype=dtype)
        # External climatology strips can cover a wider domain than the detection grid.
        if opened.region_mask is not None:
            selected = opened.region_mask[tuple(tile.isel_dict[d] for d in opened.spatial_dims)]
            values[~selected.reshape(-1)] = np.nan
        return values
    outer_off = getattr(opened, "_preread_outer_offset", 0)
    if outer_off and opened.spatial_dims:
        outer_d = opened.spatial_dims[0]
        sl = tile.isel_dict[outer_d]
        shifted = dict(tile.isel_dict)
        shifted[outer_d] = slice(sl.start - outer_off, sl.stop - outer_off)
        tile = SpatialTile(shifted, tile.flat_start, tile.flat_end, tile.tile_shape)
    preread = opened.preread_bytes > 0
    return _load_tile_2d(
        opened.da, tile, opened.time_dim, time_slice, dtype,
        None if preread else opened.mask,
        time_first=False, region_mask=None if preread else opened.region_mask,
    )


# ============================================================================
# Single-pass sequential time-batched pre-read (Level 1)
# ============================================================================


def _compute_time_batch_steps(
    total_pixels: int,
    n_time: int,
    raw_itemsize: int,
    tile_itemsize: int,
    batch_budget: int,
    *,
    time_first: bool = False,
) -> int:
    # time_first avoids allocating an intermediate (n_pixels, dt) transpose buffer per batch.
    extra = (
        max(raw_itemsize, tile_itemsize) + tile_itemsize + 4
        if time_first
        else max(raw_itemsize, tile_itemsize) * 2 + tile_itemsize + 4
    )
    bytes_per_step = max(1, total_pixels * extra)
    cap = 2048 if time_first else 512
    return max(1, min(cap, n_time, batch_budget // bytes_per_step))


def _full_spatial_tile(opened: OpenedInput) -> SpatialTile:
    total_pixels = int(math.prod(opened.spatial_shape)) if opened.spatial_shape else 1
    return SpatialTile(
        isel_dict={d: slice(0, n) for d, n in zip(opened.spatial_dims, opened.spatial_shape, strict=False)},
        flat_start=0,
        flat_end=total_pixels,
        tile_shape=opened.spatial_shape,
    )


def _bounding_rows_tile(
    opened: OpenedInput, flat_bounds: tuple[int, int] | None = None
) -> tuple[SpatialTile, int, int]:
    """Return (bounding_outer_rows_tile, base_flat_index, outer_row_start) for a full grid or flat shard."""
    total_pixels = int(math.prod(opened.spatial_shape)) if opened.spatial_shape else 1
    if (
        flat_bounds is None
        or not opened.spatial_dims
        or not opened.spatial_shape
        or flat_bounds == (0, total_pixels)
        or flat_bounds[0] >= flat_bounds[1]
    ):
        return _full_spatial_tile(opened), 0, 0
    stride = int(math.prod(opened.spatial_shape[1:])) if len(opened.spatial_shape) > 1 else 1
    r0 = max(0, int(flat_bounds[0]) // stride)
    r1 = min(int(opened.spatial_shape[0]), (int(flat_bounds[1]) + stride - 1) // stride)
    if r0 == 0 and r1 == int(opened.spatial_shape[0]):
        return _full_spatial_tile(opened), 0, 0
    isel = {d: slice(0, n) for d, n in zip(opened.spatial_dims, opened.spatial_shape, strict=False)}
    isel[opened.spatial_dims[0]] = slice(r0, r1)
    tile_shape = (r1 - r0, *opened.spatial_shape[1:])
    base_flat = r0 * stride
    n_pix = (r1 - r0) * stride
    return SpatialTile(isel, base_flat, base_flat + n_pix, tile_shape), base_flat, r0


def preread_time_batched(
    opened: OpenedInput,
    tile_dtype: np.dtype,
    mem_bytes: int,
    *,
    flat_bounds: tuple[int, int] | None = None,
) -> int:
    """Read into a time-last RAM array, preserving the full timeline and baking in the mask."""
    from marine_extremes.spool import read_direct_multifile
    # shortcut: always reads full 0..n_time so slice indices (det_slice/clim_slice/fit_mask) stay unchanged
    dt = np.dtype(tile_dtype)
    n_time = int(opened.da.sizes[opened.time_dim])
    read_tile, _base_flat, outer_off = _bounding_rows_tile(opened, flat_bounds)
    total_pixels = read_tile.n_pixels
    arr_mem = np.empty((total_pixels, n_time), dtype=dt)

    remaining = max(mem_bytes - int(arr_mem.nbytes), 8 * 1024**2)
    batch_budget = min(512 * 1024**2, max(8 * 1024**2, int(remaining * 0.20)))
    batch_steps = _compute_time_batch_steps(
        total_pixels, n_time, np.dtype(opened.da.dtype).itemsize, dt.itemsize, batch_budget
    )

    def store(start, stop, slab):
        arr_mem[:, start:stop] = slab.T

    is_full = read_tile.tile_shape == opened.spatial_shape and outer_off == 0
    if not (is_full and read_direct_multifile(opened, dt, remaining, total_pixels, store)):
        for t0 in range(0, n_time, batch_steps):
            t1 = min(n_time, t0 + batch_steps)
            arr_mem[:, t0:t1] = load_tile_as_pixels_x_time(opened, read_tile, slice(t0, t1), dtype=dt)

    encoding = opened.da.encoding
    opened.preread_bytes = int(arr_mem.nbytes)
    opened._preread_outer_offset = outer_off
    new_dims = (*opened.spatial_dims, opened.time_dim)
    outer_dim = opened.spatial_dims[0] if opened.spatial_dims else None
    coords = {}
    for k, v in opened.da.coords.items():
        if not set(v.dims).issubset(set(new_dims)):
            continue
        if not is_full and outer_dim is not None and outer_dim in v.dims:
            coords[k] = v.isel({outer_dim: read_tile.isel_dict[outer_dim]})
        else:
            coords[k] = v
    opened.da = xr.DataArray(
        arr_mem.reshape((*read_tile.tile_shape, n_time)),
        dims=new_dims,
        coords=coords,
        name=opened.da.name,
        attrs=opened.da.attrs,
    )
    for key in ("source", "_mx_source_paths", "_mx_decode_policy"):
        if key in encoding:
            opened.da.encoding[key] = encoding[key]
    opened.finish_preload()
    return int(arr_mem.nbytes)


def detect_compressed_fullframe_netcdf(da: xr.DataArray, time_dim: str) -> bool:
    """Return True when on-disk encoding indicates compressed small-time / large-spatial-frame chunking."""
    enc = da.encoding
    if not enc:
        return False
    is_compressed = bool(
        enc.get("zlib")
        or int(enc.get("complevel") or 0) > 0
        or enc.get("szip")
        or enc.get("zstd")
        or enc.get("blosc")
        or enc.get("compression")
        or enc.get("compressor")
        or enc.get("compressors")
    )
    if not is_compressed:
        return False

    n_time = int(da.sizes[time_dim])
    sp_dims = [d for d in da.dims if d != time_dim]
    pref = enc.get("preferred_chunks")
    if isinstance(pref, dict) and time_dim in pref:
        t_chunk = int(pref[time_dim])
        if t_chunk > max(32, n_time // 20):
            return False
        sp_present = [d for d in sp_dims if d in pref]
        if not sp_present:
            return False
        sp_chunk = int(math.prod(int(pref[d]) for d in sp_present))
        sp_cur = int(math.prod(int(da.sizes[d]) for d in sp_present))
        return sp_cur > 0 and sp_chunk >= int(math.ceil(0.25 * sp_cur))

    chunksizes = enc.get("chunksizes") or enc.get("chunks")
    orig_shape = enc.get("original_shape")
    if not chunksizes or not orig_shape or len(chunksizes) != len(orig_shape):
        return False
    t_idx = da.dims.index(time_dim)
    if len(chunksizes) == da.ndim and (
        int(orig_shape[t_idx]) == n_time
        or all(int(orig_shape[i]) == int(da.sizes[d]) for i, d in enumerate(da.dims) if d != time_dim)
    ):
        t_ax = t_idx
    else:
        matches = [i for i, s in enumerate(orig_shape) if int(s) == n_time]
        t_ax = matches[0] if matches else 0
    t_chunk = int(chunksizes[t_ax])
    t_orig = max(1, int(orig_shape[t_ax]))
    if t_chunk > max(32, t_orig // 20):
        return False
    sp_chunk = int(math.prod(int(c) for i, c in enumerate(chunksizes) if i != t_ax))
    sp_orig = int(math.prod(int(s) for i, s in enumerate(orig_shape) if i != t_ax))
    return sp_orig > 0 and sp_chunk >= int(math.ceil(0.25 * sp_orig))


def _lazy_origin(da: xr.DataArray) -> tuple[Path | tuple[Path, ...], Any, list] | None:
    """Keep the original backend variable even when xarray has renamed the public array."""
    from marine_extremes.masking import _unwrap_lazy_backend

    leaf = da.variable._data
    keys = []
    while True:
        backend = _unwrap_lazy_backend(leaf)
        if backend is None:
            return None
        leaf, indexes = backend
        keys.extend(key.tuple for key in indexes)
        if isinstance(leaf, xr_indexing.LazilyVectorizedIndexedArray):
            keys.append(leaf.key.tuple)
            leaf = leaf.array
            continue
        if type(leaf).__name__ not in ("_ElementwiseFunctionArray", "NativeEndiannessArray", "BoolTypeArray"):
            break
        leaf = leaf.array
    if type(leaf).__name__ == "ZarrArrayWrapper":
        array = leaf.get_array()
        root = getattr(array.store, "root", None) or getattr(array.store, "path", None)
        if root is not None:
            return Path(root), array.path, keys
    if hasattr(leaf, "paths") and hasattr(leaf, "variable_name") and hasattr(leaf, "time_cum_offsets"):
        lazy_paths = tuple(Path(p) for p in leaf.paths)
        if not lazy_paths:
            return None
        source: Path | tuple[Path, ...] = lazy_paths[0] if len(lazy_paths) == 1 else lazy_paths
        return source, (leaf.variable_name, leaf.mask_and_scale), keys
    source = da.encoding.get("source")
    variable = getattr(leaf, "variable_name", None)
    if source and variable is not None:
        group = getattr(getattr(leaf, "datastore", None), "_group", None)
        return Path(source), (group, variable), keys
    return None


def _collect_source_paths(obj: Any, *, lazy_only: bool = False) -> list[Path]:
    """Keep loaded origins for overwrite guards, only live dependencies for hashing."""
    from marine_extremes.masking import LazyMask, get_lazy_mask_spec
    from marine_extremes.spool import SpoolHandle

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
            out_paths.extend(_collect_source_paths(comp, lazy_only=lazy_only))
        return out_paths
    if isinstance(obj, xr.Dataset):
        if lazy_only and all(v.variable._in_memory for v in obj.data_vars.values()):
            return []
        manifest = getattr(obj, "_mx_multifile_manifest", None)
        if manifest is not None:
            return [Path(p) for p in manifest.paths]
        source = obj.encoding.get("source")
        paths = [Path(source)] if source else []
        for var in obj.data_vars.values():
            paths.extend(_collect_source_paths(var, lazy_only=lazy_only))
        return list(dict.fromkeys(paths))
    if isinstance(obj, xr.DataArray):
        found: list[Path] = []
        if not obj.variable._in_memory and obj.chunks is None:
            origin = _lazy_origin(obj)
            if origin is not None:
                src = origin[0]
                if isinstance(src, (tuple, list)):
                    found.extend(Path(p) for p in src)
                else:
                    found.append(Path(src))
        if not found and not (lazy_only and obj.variable._in_memory):
            found.extend(obj.encoding.get("_mx_source_paths", ()))
            source = obj.encoding.get("source")
            if not found and source:
                found.append(Path(source))
        spec = get_lazy_mask_spec(obj)
        if spec is not None:
            found.extend(_collect_source_paths(spec, lazy_only=lazy_only))
        return found
    return []


def _apply_region(
    opened: OpenedInput, region: dict[str, list[float]], mask: Any,
    squeeze_singleton: bool | str | Sequence[str] = False,
) -> Any:
    """Crop dimension axes first, then mask individual geographic cells on the cropped grid."""
    from marine_extremes.masking import label_numpy_mask, slice_mask_for_region

    axes, bounds = split_region(region, geography.geographic_variables(opened.da, opened.spatial_dims))
    original_sizes = opened.da.sizes
    opened.region_axes = axes
    opened.region_squeeze = squeeze_singleton
    if axes:
        mask = label_numpy_mask(mask, opened)
        opened.da = slice_region(opened.da, axes, time_dim=opened.time_dim)
        if mask is not None:
            targets = {k: str(resolve_region_dim(opened.da, k, time_dim=opened.time_dim)) for k in axes}
            mask = slice_mask_for_region(mask, axes, opened.da, opened.time_dim, targets)
        opened.spatial_shape = tuple(int(opened.da.sizes[d]) for d in opened.spatial_dims)
        opened.spatial_coords = {d: np.asarray(opened.da[d].values) for d in opened.spatial_dims}
    if bounds:
        geo = geography.geographic_coords(opened.da, opened.spatial_dims)
        opened.region_mask = geography.region_mask(geo, bounds, opened.spatial_dims, opened.spatial_shape)
    if squeeze_singleton:
        mask = label_numpy_mask(mask, opened)
        if squeeze_singleton is True:
            # Preserve the established single-row/column grid for horizontal
            # selections. An explicit axis name always requests its removal.
            horizontal = {
                d for d in opened.spatial_dims
                if any(_matches_region_axis(opened.da, d, *group) for group in _REGION_ALIAS_GROUPS[:2])
            }
            squeeze_singleton = tuple(
                d for d in opened.spatial_dims if opened.da.sizes[d] == 1
                and (original_sizes[d] == 1 or d not in horizontal)
            )
        da = _squeeze_singleton_dims(opened.da, opened.time_dim, squeeze_singleton)
        opened.squeezed_coords.update(_selected_labels(opened.da, da))
        for key in axes:
            dim = resolve_region_dim(opened.da, key, time_dim=opened.time_dim)
            if dim in opened.squeezed_coords:
                # The same region key can resolve to different source axes
                # (e.g. depth and lev) on the detection and baseline grids.
                selected = opened.spatial_coords[dim].copy()
                opened.squeezed_coords[dim] = selected
                opened.squeezed_coords[key] = selected
        if opened.region_mask is not None:
            dropped = tuple(i for i, d in enumerate(opened.spatial_dims) if d not in da.dims)
            opened.region_mask = np.squeeze(opened.region_mask, axis=dropped)
        opened.da = da
        opened.spatial_dims = tuple(d for d in da.dims if d != opened.time_dim)
        opened.spatial_shape = tuple(da.sizes[d] for d in opened.spatial_dims)
        opened.spatial_coords = {d: opened.spatial_coords[d] for d in opened.spatial_dims}
    return mask
