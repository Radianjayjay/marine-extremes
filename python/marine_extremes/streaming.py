"""Memory-bounded spatial/depth tiling and multi-file lazy input normalization."""

from __future__ import annotations

import concurrent.futures  # noqa: F401  # kept importable as ``streaming.concurrent.futures`` by callers
import importlib.util
import math
import warnings
from collections.abc import Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from dataclasses import field as dataclass_field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
import xarray as xr
from xarray.coding.variables import lazy_elemwise_func
from xarray.core import indexing as xr_indexing

from marine_extremes import geography
from marine_extremes.cf import normalized_units, resolve_time_dim, select_dataset_var

try:
    import netCDF4 as _netCDF4
except ImportError:  # pragma: no cover - optional fast reader
    _netCDF4 = None
if TYPE_CHECKING:
    from marine_extremes.spool import TileSpoolStore

# Facade re-exports: callers and test seams keep importing from ``marine_extremes.streaming``.
from marine_extremes.inputs.cf_packed import (  # noqa: F401
    _CF_MASK_ENCODING_KEYS,
    _CF_RANGE_ATTR_KEYS,
    _COMPACT_DTYPES,
    _NETCDF_LOCK,
    DECODE_POLICY,
    _decode_netcdf,
    _decode_packed,
    _open_netcdf,
    _packed_limits,
    _promote_masked_dtype,
)
from marine_extremes.inputs.cf_time import (  # noqa: F401
    _CALENDAR_ALIASES,
    _EPOCH_DATE,
    _FAST_CF_UNITS_RE,
    _UNIT_TO_DAYS_LD,
    _attr_str,
    _cf_days_to_time_precise,
    _datetime64_to_cf_days,
    _decode_nc_time_days_fast,
    _decode_time_days,
    _norm_calendar,
    _TimeValidationError,
    _unmasked_array,
)
from marine_extremes.inputs.io_workers import (  # noqa: F401
    _IO_WORKER_THREAD_ENV,
    _SPAWN_ENV_LOCK,
    _SPAWN_ENV_SAVED,
    _WORKER_BYTES,
    _init_io_worker,
    _pool_limit,
    _reader_allowance,
    _single_thread_spawn_env,
)
from marine_extremes.inputs.lazy_multifile import (  # noqa: F401
    _LazyMultiFileArray,
    _read_direct_netcdf_slice,
    _read_netcdf_slice,
)
from marine_extremes.inputs.manifest import (  # noqa: F401
    MultiFileManifest,
    _check_units,
    _ensure_strictly_increasing_time,
    _LazyMultiFileDataset,
    _open_time_concatenated,
)
from marine_extremes.inputs.paths import (  # noqa: F401
    _paths_overlap,
    resolve_config_input_paths,
    resolve_input_paths,
    validate_output_path,
)
from marine_extremes.inputs.probe import (  # noqa: F401
    _CF_SIG_EXACT_KEYS,
    _METADATA_ONLY,
    _OPTIONAL_CF_TIME_1D_AUX_NAMES,
    _OPTIONAL_CF_TIME_2D_BOUNDS_NAMES,
    _PROBE_CACHE,
    _PROBE_CACHE_MAX_ENTRIES,
    _TIMEDELTA_UNITS_RE,
    _check_schema_with_optional_aux,
    _collect_template_nc_sigs,
    _FileProbe,
    _hash_nc_variable,
    _hash_values_chunk,
    _hash_variable,
    _is_optional_cf_time_aux,
    _iter_bounded_slices,
    _nc_var_signature,
    _probe_cache_get,
    _probe_cache_key,
    _probe_cache_put,
    _probe_file_netcdf4,
    _probe_file_worker,
    _probe_file_xarray,
    _probe_paths,
    _required_grid_dims,
    _template_time_days,
    _var_meta_for_xarray,
    _VarMeta,
    _xr_var_nc_signature,
    metadata_only,
)
from marine_extremes.inputs.regions import (  # noqa: F401
    _REGION_ALIAS_GROUPS,
    _is_longitude_dim,
    _matches_region_axis,
    _region_bounds,
    _selected_labels,
    _squeeze_singleton_dims,
    resolve_region_dim,
    slice_region,
    split_region,
)
from marine_extremes.inputs.tiles import (  # noqa: F401
    SpatialTile,
    _active_box,
    _bounding_rows_tile,
    _compute_time_batch_steps,
    _extract_tile_mask,
    _full_spatial_tile,
    _load_tile_2d,
    _read_tile_2d,
    _scatter_box,
    _static_tile_selection,
    broadcast_tile_bool,
    estimate_max_tile_pixels,
    iter_shard_tiles,
    iter_spatial_tiles,
    load_tile_as_pixels_x_time,
    preread_time_batched,
    resolve_working_dtype,
    slice_da_to_tile,
)


def detection_input_paths(data: Any, mask: Any, baseline: Any) -> list[Path]:
    paths = _collect_source_paths(data) + _collect_source_paths(mask)
    for field in ("clim_data", "seas", "thresh_high", "thresh_low", "threshold_high", "threshold_low", "climatology", "_trend"):
        paths.extend(_collect_source_paths(getattr(baseline, field, None)))
    return paths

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
    original_grid: dict[str, xr.Variable] | None = None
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

    @property
    def decoded_dtype(self) -> str:
        """Precision before tiling, including the original source of a reused spool."""
        return str(self.da.encoding.get("_mx_decoded_dtype", self.da.dtype))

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

def _materialize_masked_array(data: Any) -> np.ndarray:
    """Convert a NumPy MaskedArray into a plain float array with masked values set to NaN."""
    if not np.ma.isMaskedArray(data):
        return np.asarray(data)
    raw = np.ma.getdata(data)
    mask = np.ma.getmaskarray(data)
    if raw.dtype.kind not in "biufc":
        if np.any(mask):
            raise ValueError(f"Masked array with non-numeric dtype '{raw.dtype}' cannot represent missing values.")
        return np.asarray(raw)
    dtype = _promote_masked_dtype(np.dtype(raw.dtype))
    out = np.array(raw, dtype=dtype, copy=True)
    if np.any(mask):
        out[mask] = np.nan
    return out


def _check_time_units(ds, axis, known):
    for name, var in ds.variables.items():
        if name != axis:
            _check_units(known, name, normalized_units(var.attrs.get("units")))


def _verify_fallback_coord_tolerance(
    paths: list[Path], *, mask_and_scale: bool, zarr: bool,
    time_dim: str | None = "auto", concat: dict | None = None,
) -> dict[str, tuple[float, float, int, str]]:
    """Validate a time-only concatenation before letting xarray reuse static variables."""
    from marine_extremes.inputs.manifest import (
        _compare_static_versions,
        _grid_conflict,
        _record_coord,
        _time_overlap,
    )

    @contextmanager
    def open_source(path):
        source = (xr.open_zarr(path, consolidated=False, decode_cf=not mask_and_scale, mask_and_scale=False)
                  if zarr else _open_netcdf(path, mask_and_scale))
        with source as raw:
            yield _decode_netcdf(raw) if zarr and mask_and_scale else raw

    intervals = []
    dimensions = {}
    signatures = {}
    groups = {}
    rounding = {}
    known_units = {}
    resolved = None
    calendar = None
    conflict = None
    for path in paths:
        with open_source(path) as ds:
            try:
                axis = resolve_time_dim(ds, time_dim)
            except ValueError as exc:
                raise ValueError(f"Cannot resolve the time dimension in '{path}': {exc}") from exc
            if axis not in ds.indexes or (resolved is not None and resolved != axis):
                raise ValueError(f"Provide the same indexed time dimension in all files; found {axis!r} in '{path}'.")
            resolved = axis
            _check_time_units(ds, axis, known_units)
            times = ds.indexes[axis]
            if not len(times) or not times.is_monotonic_increasing or not times.is_unique:
                raise ValueError(f"Time coordinate {axis!r} in '{path}' must be nonempty and strictly increasing.")
            tc = ds.variables[axis]
            cal = _norm_calendar(tc.encoding.get("calendar", tc.attrs.get("calendar", getattr(times, "calendar", None))))
            if calendar is not None and calendar != cal:
                raise ValueError(f"Incompatible CF calendars across files '{paths[0]}' and '{path}': {calendar}, {cal}.")
            calendar = cal
            intervals.append((times[0], times[-1], path))

            # Missing entire auxiliary variables are allowed. A shared dimension
            # must have the same length and either always or never carry labels.
            for dim, size in ds.sizes.items():
                if dim == axis:
                    continue
                layout = (size, dim in ds.indexes)
                first, ref = dimensions.setdefault(dim, (layout, path))
                if first != layout and conflict is None:
                    conflict = _grid_conflict(dim, ref, path)
            for name, var in ds.variables.items():
                coord = name in ds.coords
                static = axis not in var.dims
                dims = var.dims if static else tuple(sorted(var.dims))
                is_coord, ref_dims, ref = signatures.setdefault(name, (coord, dims, path))
                if (coord != is_coord or dims != ref_dims) and conflict is None:
                    conflict = _grid_conflict(name, ref, path)
                if not static or (_METADATA_ONLY.get() and name not in ds.indexes):
                    continue
                _record_coord(groups.setdefault(name, {}), _hash_variable(var), times[0], path)
                role = geography.coord_role(name, var.attrs).get("role") if coord else None
                # Only apply tolerance if every copy has compatible coordinate metadata.
                if coord and var.dtype.kind == "f" and (var.dims != (name,) or role is not None):
                    attrs = (role, normalized_units(var.attrs.get("units")))
                    if rounding.setdefault(name, attrs) != attrs:
                        rounding[name] = None
                else:
                    rounding[name] = None

    # Report overlapping dates even if the files also differ spatially.
    intervals.sort()
    for prev, curr in zip(intervals, intervals[1:], strict=False):
        if prev[1] >= curr[0]:
            raise _time_overlap(resolved, prev[2], curr[2], curr[0])
    if conflict is not None:
        raise conflict
    tolerated = {}
    for name, by_hash in groups.items():
        if len(by_hash) < 2:
            continue
        max_diff, atol, affected, ref_path = _compare_static_versions(
            name, by_hash, open_source, coord=signatures[name][0], tolerate_rounding=rounding[name] is not None,
        )
        if max_diff:
            tolerated[name] = (max_diff, atol, affected, ref_path.name)
    if concat is not None:
        concat.update(paths=[p for _, _, p in intervals], concat_dim=resolved)
    return tolerated


def _open_mfdataset_fallback(
    paths: list[Path], mask_and_scale: bool, *, zarr: bool = False, time_dim: str | None = "auto"
) -> xr.Dataset:
    concat = {}
    tolerated = _verify_fallback_coord_tolerance(
        paths, mask_and_scale=mask_and_scale, zarr=zarr, time_dim=time_dim, concat=concat,
    )
    indexes = {}

    def preprocess(ds):
        if mask_and_scale:
            ds = _decode_netcdf(ds)
        # Files arrive in time order. Normalize only verified rounding differences.
        for name in tolerated:
            if name in ds.indexes:
                ds.coords[name] = indexes.setdefault(name, ds.variables[name])
        return ds

    kw: dict[str, Any] = {
        **concat,
        "combine": "nested",
        "join": "exact",
        "data_vars": "minimal",
        "coords": "minimal",
        "compat": "override",  # Static fields verified in blocks above, or deferred by plan().
        "preprocess": preprocess,
        "mask_and_scale": False,
        "decode_cf": not mask_and_scale,
    }
    if zarr:
        kw.update(engine="zarr", consolidated=False)
    elif importlib.util.find_spec("dask") is not None:
        kw["chunks"] = {}
    ds = xr.open_mfdataset(**kw)
    try:
        for cname, (max_diff, eff_atol, n_affected, ref_name) in tolerated.items():
            warnings.warn(
                f"Coordinate '{cname}' differs across {n_affected} of {len(paths)} files "
                f"(max abs diff {max_diff:.3e} <= {eff_atol:.1e}); using values from '{ref_name}'.",
                UserWarning,
                stacklevel=3,
            )
        return ds
    except BaseException:
        ds.close()
        raise

def open_path_dataset(
    data: str | Path | Sequence[str | Path],
    *,
    mask_and_scale: bool = True,
    time_dim: str | None = "auto",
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
            ds = _open_time_concatenated(paths, mask_and_scale=mask_and_scale, time_dim=time_dim)
        if ds is None:
            ds = _open_mfdataset_fallback(paths, mask_and_scale, zarr=zarr, time_dim=time_dim)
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
            ds, _ = open_path_dataset(data, time_dim=time_dim)
            closers.append(ds)
            da = select_dataset_var(ds, var, time_dim=time_dim)
        else:
            if _METADATA_ONLY.get() and hasattr(data, "shape") and hasattr(data, "dtype"):
                dt = (
                    _promote_masked_dtype(np.dtype(data.dtype))
                    if np.ma.isMaskedArray(data) and np.dtype(data.dtype).kind in "biufc"
                    else data.dtype
                )
                arr = np.broadcast_to(np.zeros((), dtype=dt), data.shape)
            else:
                arr = _materialize_masked_array(data)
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
        opened.original_grid = {d: opened.da[d].variable for d in opened.spatial_dims}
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
