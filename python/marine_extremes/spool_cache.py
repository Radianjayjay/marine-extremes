"""Content identity and atomic publication of persistent, time-major spool strips."""

from __future__ import annotations

import hashlib
import json
import os
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import xarray as xr

from marine_extremes import geography
from marine_extremes.masking import LazyMask
from marine_extremes.streaming import (
    OpenedInput,
    _collect_source_paths,
    _lazy_origin,
)

_ZARR_META_FILES = frozenset({"zarr.json", ".zmetadata", ".zgroup", ".zarray", ".zattrs"})
_ZARR_CHUNK_STAT_BUDGET = 16384


def _is_zarr_dir(path: Path) -> bool:
    return any((path / name).is_file() for name in ("zarr.json", ".zgroup", ".zmetadata", ".zarray"))


def _is_zarr_array(root: str, filenames: list[str]) -> bool:
    if ".zarray" in filenames:
        return True
    if "zarr.json" not in filenames:
        return False
    try:
        with open(os.path.join(root, "zarr.json"), encoding="utf-8") as fh:
            return json.load(fh).get("node_type") == "array"
    except (OSError, ValueError, AttributeError):
        return False


def _hash_zarr_chunks(h: Any, root: str, store: Path, budget: list[int]) -> bool:
    """Stream chunk stats in sorted per-directory order without a store-wide file list."""
    def visit(cur: str) -> bool:
        try:
            with os.scandir(cur) as it:
                entries = sorted(it, key=lambda entry: entry.name)
        except OSError:
            return False
        for entry in entries:
            try:
                if entry.is_dir(follow_symlinks=False):
                    if visit(entry.path):
                        return True
                    continue
                if entry.name in _ZARR_META_FILES or not entry.is_file(follow_symlinks=False):
                    continue
                if budget[0] <= 0:
                    st = os.stat(root)
                    h.update(f"{root}:chunk_budget_exceeded:{st.st_mtime_ns}\0".encode())
                    return True
                st = entry.stat(follow_symlinks=False)
            except OSError:
                continue
            budget[0] -= 1
            rel = os.path.relpath(entry.path, store)
            h.update(f"{rel}:{st.st_ino}:{st.st_size}:{st.st_mtime_ns}:{st.st_ctime_ns}\0".encode())
        return False
    return visit(root)


def _fingerprint_dir(path: Path, *, include_zarr_chunks: bool = True) -> tuple[str, str, str]:
    """Fingerprint directory metadata and bounded Zarr chunk stats in O(1) global memory."""
    h = hashlib.sha256()
    zarr_dir = _is_zarr_dir(path)
    root_st = path.stat()
    h.update(f"root:{root_st.st_ino}:{root_st.st_mtime_ns}\0".encode())
    # shortcut: Bound MDS stat storms; beyond the cap, use each array root mtime plus an explicit marker.
    chunk_budget = [_ZARR_CHUNK_STAT_BUDGET]
    chunks_exceeded = False
    for cur_root, dirnames, filenames in os.walk(path):
        dirnames.sort()
        filenames.sort()
        is_array = zarr_dir and _is_zarr_array(cur_root, filenames)
        if zarr_dir:
            # Only shard markers at group level are skipped; an array may be named "c".
            if not is_array:
                dirnames[:] = [d for d in dirnames if d != ".mx_shards"]
            files_iter = (f for f in filenames if f in _ZARR_META_FILES)
        else:
            files_iter = iter(filenames)
        rel_dir = os.path.relpath(cur_root, path)
        for fname in files_iter:
            fpath = os.path.join(cur_root, fname)
            try:
                st = os.stat(fpath)
            except OSError:
                continue
            h.update(f"{rel_dir}/{fname}:{st.st_ino}:{st.st_size}:{st.st_mtime_ns}:{st.st_ctime_ns}\0".encode())
        if is_array:
            dirnames.clear()
            if include_zarr_chunks:
                if chunks_exceeded:
                    st = os.stat(cur_root)
                    h.update(f"{cur_root}:chunk_budget_exceeded:{st.st_mtime_ns}\0".encode())
                else:
                    chunks_exceeded = _hash_zarr_chunks(h, cur_root, path, chunk_budget)
            else:
                dirnames.clear()
    return (str(path), "zarr_meta_sha256" if zarr_dir else "dir_sha256", h.hexdigest())


def _files(paths: list[Path], *, include_zarr_chunks: bool = False) -> list[tuple[Any, ...]]:
    result: list[tuple[Any, ...]] = []
    for path in paths:
        path = path.resolve(strict=True)
        if path.is_dir():
            result.append(_fingerprint_dir(path, include_zarr_chunks=include_zarr_chunks))
        elif path.is_file():
            st = path.stat()
            result.append((str(path), st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns))
    return result


def _array_key(a: np.ndarray) -> tuple:
    h = hashlib.sha256()
    if a.dtype.hasobject:
        # CFTime values also carry a calendar, which ISO date strings alone would lose.
        for value in a.flat:
            h.update(repr(value).encode() + b"\0")
    elif a.size:
        for part in np.nditer(a, flags=["external_loop", "buffered"], order="C", buffersize=262144):
            h.update(part.tobytes())
    return a.dtype.str, a.shape, h.hexdigest()


def _describe(value: Any) -> Any:
    if isinstance(value, (date, Path)) or type(value).__module__.startswith("cftime"):
        return str(value)
    if isinstance(value, (pd.Series, pd.Index)):
        return _array_key(value.to_numpy())
    if isinstance(value, np.ndarray):
        return _array_key(value)
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, slice):
        return value.start, value.stop, value.step
    if isinstance(value, LazyMask):
        return vars(value)
    if isinstance(value, xr.DataArray):
        coords = {
            str(name): (coord.dims, np.asarray(coord.values), {
                key: coord.attrs.get(key, coord.encoding.get(key))
                for key in ("units", "calendar", "standard_name", "axis")
                if key in coord.attrs or key in coord.encoding
            })
            for name, coord in value.coords.items()
        }
        decoding = {
            key: value.encoding.get(key, value.attrs.get(key))
            for key in (
                "scale_factor", "add_offset", "_FillValue", "missing_value", "_Unsigned",
                "units", "calendar", "valid_min", "valid_max", "valid_range",
            )
            if key in value.encoding or key in value.attrs
        }
        for key in ("valid_min", "valid_max", "valid_range"):
            if key in decoding:
                decoding[key] = np.asarray(decoding[key]).tolist()
        if value.chunks is not None:
            from dask.base import tokenize

            token = tokenize(value.data)
            content = (token, decoding) if decoding else token
        elif value.variable._in_memory:
            array_key = _array_key(np.asarray(value.values))
            content = (array_key, decoding) if decoding else array_key
        else:
            origin = _lazy_origin(value)
            if origin is None:
                raise ValueError("Cannot identify original lazy variable. Supply a file-backed or in-memory array.")
            source, variable, keys = origin
            sources = source if isinstance(source, (tuple, list)) else (source,)
            content = (tuple(str(Path(p).resolve()) for p in sources), variable, decoding, keys)
        return value.name, value.dims, value.dtype.str, coords, content
    raise ValueError(f"Cannot safely identify input of type {type(value).__name__}")


def _digest(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, default=_describe, sort_keys=True).encode()).hexdigest()


def input_identity(
    opened: OpenedInput,
    data: Any,
    mask: Any,
    align_time: str,
    region: Any = None,
    *,
    working_dtype: str = "auto",
    effective_dtype: np.dtype | str | None = None,
) -> str:
    """Fingerprint the unsplit domain. File identity uses metadata, never a full data scan."""
    from marine_extremes.masking import unwrap_lazy_mask_spec
    from marine_extremes.spool import SpoolHandle

    def precision_identity(digest: str) -> str:
        # For f32 targets, auto may promote when an external f64 reference
        # is prepared. Keep forced f32 distinct even in target-only manifests.
        return _digest((digest, "force_float32")) if working_dtype == "float32" else digest

    if isinstance(data, SpoolHandle):
        # Widening a rounded float32 strip (explicit float64 or auto promotion) cannot recover float64 values.
        lossy_f32 = data.tile_dtype == np.float32 and not np.can_cast(data.source_dtype, np.float32)
        eff_is_f64 = (
            str(np.dtype(effective_dtype)) == "float64"
            if effective_dtype is not None
            else working_dtype == "float64"
        )
        if eff_is_f64 and lossy_f32:
            return _digest((data.input_hash, "via_float32"))
        if working_dtype == "float32" or getattr(data, "forced_float32", False):
            return _digest((data.input_hash, "force_float32"))
        return data.input_hash
    da = opened.da
    mask = unwrap_lazy_mask_spec(mask)
    if opened.closers:
        content = _files(_collect_source_paths(data), include_zarr_chunks=True)
    else:
        content = (da, _files(_collect_source_paths(da, lazy_only=True), include_zarr_chunks=True))
    coords = dict(opened.spatial_coords)
    geo = geography.geographic_coords(da, opened.spatial_dims)
    for key, coord in geography.named_coords(geo, opened.spatial_dims).items():
        coords[key] = coord.values if coord.dims == opened.spatial_dims else (coord.dims, coord.values)
    digest = _digest((
        opened.decode_policy, opened.selected_coordinates(), content, da.name, da.dims, da.dtype.str, coords,
        np.asarray(da[opened.time_dim].values), mask, _files(_collect_source_paths(mask, lazy_only=True), include_zarr_chunks=True),
        align_time if mask is not None else None, region,
    ))
    return precision_identity(digest)


def baseline_identity(base: Any, target) -> str:
    from marine_extremes.calendar import encode_reference_axis
    from marine_extremes.cf import resolve_time_dim
    from marine_extremes.spool import SpoolHandle

    params = vars(base).copy()
    data = params.get("clim_data")
    time = params.get("clim_time")
    if isinstance(data, pd.Series) and time is None:
        time = data.index
    if isinstance(data, (xr.DataArray, xr.Dataset)):
        # Labeled inputs use their own coordinates even when clim_time was supplied.
        time = None
        try:
            dim = resolve_time_dim(data)
        except ValueError:
            # An explicitly named, non-CF axis is still fingerprinted with its coordinates.
            pass
        else:
            time = data.coords.get(dim)
    if time is not None:
        cal = encode_reference_axis(time, target.freq, target.calendar)
        params["reference_time"] = (cal.calendar, cal.raw_time)
    for key in ("clim_data", "seas", "thresh_high", "thresh_low", "threshold_high", "threshold_low", "climatology", "_trend"):
        value = params.get(key)
        if isinstance(value, SpoolHandle):
            params[key] = (value.input_hash, str(value.tile_dtype))
        elif isinstance(value, xr.Dataset):
            params[key] = (dict(value.data_vars), _files(_collect_source_paths(value, lazy_only=True), include_zarr_chunks=True))
            params[key + "_attrs"] = {
                k: v for k, v in value.attrs.items()
                if k.startswith(("trend_", "detrend_")) or k in ("experiment_hash", "reference_calendar", "calendar")
            }
        elif isinstance(value, (str, Path, list, tuple)):
            paths = _collect_source_paths(value, lazy_only=True)
            if paths:
                params[key] = _files(paths, include_zarr_chunks=True)
        elif isinstance(value, xr.DataArray):
            params[key] = (value, _files(_collect_source_paths(value, lazy_only=True), include_zarr_chunks=True))
    return _digest((type(base).__name__, params))


def cache_identity(opened: OpenedInput, data: Any, dtype: np.dtype, region: Any, shard: Any) -> dict:
    da = opened.da
    paths = _collect_source_paths(data)
    origin = _lazy_origin(da)
    if opened.closers and paths:
        source: Any = _files(paths, include_zarr_chunks=True)
    elif origin is not None and isinstance(origin[0], tuple):
        raw_src, backend_var, backend_keys = origin
        src_paths = [Path(p) for p in raw_src]
        source = {
            "files": _files(src_paths, include_zarr_chunks=True),
            "backend_variable": backend_var,
            "backend_keys": backend_keys,
        }
    elif da.variable._in_memory:
        source = _array_key(np.asarray(da.values))
    else:
        raise ValueError("Cannot identify lazy input for cache_dir. Pass the original file path.")
    if isinstance(opened.mask, xr.DataArray) and opened.mask.chunks is not None:
        raise ValueError("Cannot identify lazy mask for cache_dir. Supply a file-backed or in-memory mask.")
    key = {
        "format": 4,
        "decode_policy": opened.decode_policy,
        "squeezed_coords": opened.selected_coordinates(),
        "source": source,
        "variable": da.name,
        "dimensions": da.dims,
        "shape": da.shape,
        "input_dtype": da.dtype.str,
        "dtype": dtype.str,
        "time_dim": opened.time_dim,
        "time": _array_key(np.asarray(da[opened.time_dim].values)),
        "coords": {d: _array_key(c) for d, c in opened.spatial_coords.items()},
        "region": region,
        "shard": str(shard) if shard is not None else None,
        "mask": _digest(opened.mask),
        "auxiliary": _files(_collect_source_paths(opened.mask, lazy_only=True), include_zarr_chunks=True),
    }
    if opened.region_mask is not None:
        key["region_mask"] = _array_key(opened.region_mask)
    return json.loads(json.dumps(key, default=_describe, sort_keys=True))


def cache_path(root: Path, key: dict) -> Path:
    digest = hashlib.sha256(json.dumps(key, sort_keys=True).encode()).hexdigest()
    return root / f"mx-{digest}"


def read_manifest(
    directory: Path, key: dict, start: int, stop: int, bytes_per_pixel: int
) -> list[tuple[int, int, Path]]:
    """Only derive paths from strip numbers. No serialized code or arbitrary paths."""
    manifest = directory / "manifest.json"
    if directory.is_symlink() or manifest.is_symlink() or not manifest.is_file():
        raise ValueError(f"Incomplete spool cache in {directory}")
    doc = json.loads(manifest.read_text())
    if not isinstance(doc, dict) or doc.get("key") != key or not isinstance(doc.get("ends"), list):
        raise ValueError(f"Invalid spool manifest in {directory}")
    strips = []
    for i, end in enumerate(doc["ends"]):
        path = directory / f"tile_{i:05d}.bin"
        if (
            type(end) is not int
            or not start < end <= stop
            or path.is_symlink()
            or not path.is_file()
            or path.stat().st_size != (end - start) * bytes_per_pixel
        ):
            raise ValueError(f"Invalid or missing spool strip {path}")
        strips.append((start, end, path))
        start = end
    if start != stop:
        raise ValueError(f"Incomplete spool coverage in {directory}")
    return strips
