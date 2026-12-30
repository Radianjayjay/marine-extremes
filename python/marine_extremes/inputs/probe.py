"""Single-file probing: schema checks, variable metadata, signatures, hashing and the probe cache."""

from __future__ import annotations

import concurrent.futures
import hashlib
import multiprocessing as _mp
import re
import stat as stat_mod
import threading
from collections import OrderedDict
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from dataclasses import field as dataclass_field
from pathlib import Path
from typing import Any

import numpy as np
import xarray as xr

from marine_extremes import geography, runtime
from marine_extremes.calendar import _CF_TIME_UNITS_RE
from marine_extremes.cf import _is_time_bounds_dim, normalized_units
from marine_extremes.inputs.cf_packed import (
    _CF_MASK_ENCODING_KEYS,
    _CF_RANGE_ATTR_KEYS,
    _COMPACT_DTYPES,
    _NETCDF_LOCK,
    _netcdf4_module,
    _open_netcdf,
    _promote_masked_dtype,
)
from marine_extremes.inputs.cf_time import (
    _CF_US_RE,
    _attr_str,
    _cftime_ticks,
    _datetime64_to_cf_days,
    _decode_nc_time_days_fast,
    _decode_time_days,
    _norm_calendar,
    _TimeValidationError,
)
from marine_extremes.inputs.io_workers import _init_io_worker, _pool_limit, _single_thread_spawn_env

_METADATA_ONLY = ContextVar("marine_extremes_metadata_only", default=False)

@contextmanager
def metadata_only():
    """Keep dry-run probes local and avoid hashing static fields or populating the probe cache."""
    token = _METADATA_ONLY.set(True)
    try:
        yield
    finally:
        _METADATA_ONLY.reset(token)
_PROBE_CACHE_MAX_ENTRIES = 65_536
_PROBE_TIME_LIMIT = 64 << 20
_probe_time_bytes = 0
_probe_lock = threading.Lock()
_PROBE_CACHE: OrderedDict[tuple[Any, ...], _FileProbe] = OrderedDict()

def _probe_cache_get(key: tuple[Any, ...] | None) -> _FileProbe | None:
    if key is None:
        return None
    with _probe_lock:
        probe = _PROBE_CACHE.get(key)
        if probe is not None:
            _PROBE_CACHE.move_to_end(key)
        return probe


def _probe_cache_put(key: tuple[Any, ...] | None, probe: _FileProbe) -> None:
    global _probe_time_bytes
    if key is None:
        return
    size = probe.time_days.nbytes if probe.time_days is not None else 0
    with _probe_lock:
        if not _PROBE_CACHE:
            _probe_time_bytes = 0
        old = _PROBE_CACHE.pop(key, None)
        if old is not None and old.time_days is not None:
            _probe_time_bytes -= old.time_days.nbytes
        if size > _PROBE_TIME_LIMIT:
            return
        _PROBE_CACHE[key] = probe
        _probe_time_bytes += size
        while len(_PROBE_CACHE) > _PROBE_CACHE_MAX_ENTRIES or _probe_time_bytes > _PROBE_TIME_LIMIT:
            _, old = _PROBE_CACHE.popitem(last=False)
            if old.time_days is not None:
                _probe_time_bytes -= old.time_days.nbytes


@dataclass(frozen=True)
class _VarMeta:
    dtype: np.dtype[Any]
    read_mode: str = "netcdf"
    compact: bool = False
    units: str = ""
    rounding_key: tuple[str | None, str] | None = None

@dataclass(frozen=True)
class _FileProbe:
    path: str
    # CF axes use int64 epoch microseconds for cftime, fractional days for datetime64.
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
        "standard_name",
        "axis",
        "coordinates",
    }
)
_OPTIONAL_CF_TIME_1D_AUX_NAMES = frozenset({"average_t1", "average_t2", "average_dt"})
_OPTIONAL_CF_TIME_2D_BOUNDS_NAMES = frozenset(
    {"time_bnds", "time_bounds", "time_counter_bnds", "time_counter_bounds"}
)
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
            if ks in ("units", "calendar", "standard_name", "axis", "coordinates"):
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
                if ks in ("units", "calendar", "standard_name", "axis", "coordinates"):
                    attrs[ks] = _attr_str(val).strip()
                else:
                    attrs[ks] = str(np.asarray(val).dtype)
    return str(np.dtype(raw_dtype)), tuple(sorted(attrs.items()))

def _collect_template_nc_sigs(template_ds: xr.Dataset) -> dict[str, tuple[str, tuple[tuple[str, str], ...]]] | None:
    if _netcdf4_module() is None:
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
    for sl in _iter_bounded_slices(shape, max_elems):
        _hash_values_chunk(h, _normalize_chunk(ncvar[sl]))
    return h.hexdigest()

def _coord_rounding_key(name, var):
    """Allow float auxiliary, geographic and CF depth coordinates. Units must match, even if absent."""
    if name is None or var.dtype.kind != "f":
        return None
    role = geography.coord_role(name, var.attrs).get("role")
    if role is None and var.attrs.get("standard_name") == "depth":
        role = "depth"
    if var.dims == (name,) and role is None:
        return None
    return role, normalized_units(var.attrs.get("units"))


def _var_meta_for_xarray(var: xr.Variable, mask_and_scale: bool, coord_name: str | None = None) -> _VarMeta:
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
    return _VarMeta(dtype, read_mode, compact, normalized_units(var.attrs.get("units")), _coord_rounding_key(coord_name, var))

def _hash_one_string_elem(hasher: Any, elem: Any) -> None:
    if elem is None or (isinstance(elem, (float, np.floating)) and np.isnan(elem)):
        hasher.update(b"\x01")
    elif isinstance(elem, (bytes, bytearray, np.bytes_)):
        raw_b = bytes(elem)
        hasher.update(b"\x02" + len(raw_b).to_bytes(8, "little") + raw_b)
    else:
        enc = _attr_str(elem).encode("utf-8")
        hasher.update(b"\x00" + len(enc).to_bytes(8, "little") + enc)


def _hash_string_elements(hasher: Any, values: Any) -> None:
    if np.ma.isMaskedArray(values):
        raw = np.asarray(np.ma.getdata(values)).reshape(-1)
        mask = np.asarray(np.ma.getmaskarray(values)).reshape(-1)
        for elem, is_masked in zip(raw, mask, strict=True):
            if is_masked:
                hasher.update(b"\x01")
            else:
                _hash_one_string_elem(hasher, elem)
        return
    arr = np.asarray(values).reshape(-1)
    for elem in arr:
        _hash_one_string_elem(hasher, elem)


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
            _hash_string_elements(hasher, values)
    elif arr.dtype.kind in "iu":
        exact = arr.astype(np.int64 if arr.dtype.kind == "i" else np.uint64)
        hasher.update(np.ascontiguousarray(exact).tobytes())
    elif arr.dtype.kind == "b":
        hasher.update(np.ascontiguousarray(arr.astype(np.uint8)).tobytes())
    elif arr.dtype.kind in "fc":
        f = arr.astype(np.float64 if arr.dtype.kind == "f" else np.complex128)
        hasher.update(np.ascontiguousarray(f).tobytes())
    else:
        _hash_string_elements(hasher, arr)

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
    for sl in _iter_bounded_slices(shape, max_elems):
        chunk = var.isel({dim: s for dim, s in zip(var.dims, sl, strict=True)}).values
        _hash_values_chunk(h, chunk)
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
                str(vname): _var_meta_for_xarray(var, mask_and_scale, str(vname) if vname in ds.coords else None)
                for vname, var in ds.variables.items()
            }
            time_days = None
            calendar = None
            is_cf = False
            time_dtype = None
            if time_dim in ds.variables:
                tc = ds.variables[time_dim]
                if tc.ndim == 1 and tc.dims == (time_dim,):
                    tinfo = _template_time_days(tc, path_str, mask_and_scale)
                    if tinfo is None:
                        if schema_ok:
                            return _FileProbe(path=path_str, error="Unable to decode time coordinate", error_kind="time")
                    else:
                        days, cal, is_cf_value = tinfo
                        if not np.all(np.isfinite(days)):
                            raise _TimeValidationError("Time coordinate contains non-finite values.")
                        if np.any(days[1:] <= days[:-1]):
                            raise _TimeValidationError("Time coordinate must be strictly increasing within each file.")
                        time_days = days
                        calendar = cal
                        is_cf = is_cf_value
                        time_dtype = np.dtype(tc.dtype)
                elif schema_ok:
                    schema_ok = False
            else:
                schema_ok = False
            # A mismatched schema is checked by the fallback on its own dimensions.
            # A template's static coordinate may even vary with time in this file.
            schema_ok = schema_ok and all(
                name in ds.variables and ds.variables[name].shape == shape for name, shape in hash_specs.items()
            )
            static_hashes = {name: _hash_variable(ds.variables[name]) for name in hash_specs} if schema_ok else {}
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
    netcdf4 = _netcdf4_module()
    if netcdf4 is None or template_nc_sigs is None or template_var_meta is None:
        return None
    try:
        with _NETCDF_LOCK, netcdf4.Dataset(path_str, "r") as ds:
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
                    if mask_and_scale and (attrs_l & (_CF_RANGE_ATTR_KEYS | {"scale_factor", "add_offset"})):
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
    from marine_extremes import streaming  # the facade owns the ``_probe_file_xarray`` test seam

    return streaming._probe_file_xarray(path_str, time_dim, mask_and_scale, expected_schema, hash_specs)

def _template_time_days(tc: xr.Variable, path=None, mask_and_scale=True) -> tuple[np.ndarray, str, bool] | None:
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
            cal = _norm_calendar(enc_cal if enc_cal is not None else (obj_cal if obj_cal is not None else "standard"))
            units = tc.encoding.get("units", "")
            # xarray's cftime decoder casts int64 microseconds to float64 first.
            if path and _CF_US_RE.match(units) and np.dtype(tc.encoding.get("dtype")).kind in "iu":
                with xr.open_dataset(path, decode_times=False, mask_and_scale=mask_and_scale) as raw:
                    return _decode_time_days(raw[tc.dims[0]].values, units, cal)
            return _cftime_ticks(vals, cal), cal, True
        days = np.asarray(vals, dtype=np.float64)
        return days, "numeric", False
    except _TimeValidationError:
        raise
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
