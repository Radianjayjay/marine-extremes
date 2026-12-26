"""Temporary and persistent input strips and reusable SpoolHandle."""

from __future__ import annotations

import copy
import json
import math
import os
import shutil
import tempfile
import time as time_mod
import weakref
from collections import deque
from collections.abc import Callable, Sequence
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import xarray as xr

from marine_extremes import _core, runtime
from marine_extremes.runtime import _FALLOCATE_SAFE_FS, check_spool_disk_space
from marine_extremes.spool_cache import cache_path, read_manifest
from marine_extremes.streaming import (
    OpenedInput,
    SpatialTile,
    _compute_time_batch_steps,
    _extract_tile_mask,
    _full_spatial_tile,
    _LazyMultiFileArray,
    _load_tile_2d,
    iter_shard_tiles,
)

__all__ = [
    "SpoolHandle",
    "TileSpoolStore",
    "check_spool_disk_space",
]

# Cap cached sub-tile strip memory so large pre-built strips stream via Rust instead of spiking RSS.
_MAX_CACHED_STRIP_BYTES = 256 * 1024 * 1024

# Thresholds for the multi-process direct NetCDF4 spool reader fast-path.
_SPOOL_FAST_MIN_FILES = 8
_SPOOL_FAST_MIN_BYTES = 16 * 1024 * 1024
_SPOOL_FAST_MAX_WORKERS = 12


class _UnsupportedIndexing(Exception):
    """Raised when an xarray indexing chain cannot be mapped safely to direct file hyperslabs."""


def _compose_slice(base: slice, sub: slice, inner_len: int) -> slice:
    if base.step not in (None, 1) or (sub.step is not None and sub.step != 1):
        raise _UnsupportedIndexing("only unit-step slices are supported")
    s0, s1, _ = sub.indices(inner_len)
    if s1 < s0:
        s1 = s0
    ns = base.start + s0
    ne = base.start + s1
    if ns < base.start or ne > base.stop:
        raise _UnsupportedIndexing("composed slice out of bounds")
    return slice(int(ns), int(ne), 1)


def _compose_index_array(base: slice, idx: np.ndarray, inner_len: int) -> slice:
    arr = np.asarray(idx)
    if arr.dtype.kind == "b":
        arr = np.flatnonzero(arr)
    if arr.ndim != 1:
        raise _UnsupportedIndexing("only 1D index arrays are supported")
    if arr.size == 0:
        return slice(int(base.start), int(base.start), 1)
    if arr.dtype.kind not in "iu":
        arr = arr.astype(np.int64)
    start = int(arr[0])
    if start < 0 or start + arr.size > inner_len:
        raise _UnsupportedIndexing("index array out of bounds")
    if not np.array_equal(arr, np.arange(start, start + arr.size, dtype=arr.dtype)):
        raise _UnsupportedIndexing("only contiguous ascending index arrays are supported")
    ns = base.start + start
    ne = ns + arr.size
    if ns < base.start or ne > base.stop:
        raise _UnsupportedIndexing("composed index array out of bounds")
    return slice(int(ns), int(ne), 1)


def _unwrap_lazy_multifile(
    obj: Any,
) -> tuple[list[tuple[int, slice, int]], dict[int, slice], _LazyMultiFileArray]:
    """Unwrap xarray indexing adapters down to ``_LazyMultiFileArray``.

    Returns a mapping from the outermost axes to leaf axes/selectors, the exact
    selector for every leaf axis (including squeezed/dropped singleton axes),
    and the leaf backend array.
    """
    if isinstance(obj, _LazyMultiFileArray):
        ndim = len(obj.shape)
        leaf_sel = {j: slice(0, int(obj.shape[j]), 1) for j in range(ndim)}
        mapping = [(j, leaf_sel[j], int(obj.shape[j])) for j in range(ndim)]
        return mapping, leaf_sel, obj

    inner = getattr(obj, "array", None)
    if inner is None:
        inner = getattr(obj, "_array", None)
    if inner is None or inner is obj:
        raise _UnsupportedIndexing(f"unsupported array wrapper {type(obj).__name__}")

    inner_map, leaf_sel, leaf = _unwrap_lazy_multifile(inner)
    key = getattr(obj, "key", None)
    if key is None:
        return list(inner_map), dict(leaf_sel), leaf

    key_tuple = getattr(key, "tuple", None)
    if key_tuple is None or len(key_tuple) != len(inner_map):
        raise _UnsupportedIndexing("indexer arity does not match inner array")
    key_name = type(key).__name__

    if key_name == "BasicIndexer":
        outer: list[tuple[int, slice, int]] = []
        seen: set[int] = set()
        for j, k in enumerate(key_tuple):
            leaf_ax, sel, length = inner_map[j]
            if isinstance(k, (int, np.integer)):
                kk = int(k)
                if kk < 0:
                    kk += length
                if kk < 0 or kk >= length:
                    raise _UnsupportedIndexing("integer index out of bounds")
                ns = slice(sel.start + kk, sel.start + kk + 1, 1)
                leaf_sel[leaf_ax] = ns
            elif isinstance(k, slice):
                ns = _compose_slice(sel, k, length)
                new_len = ns.stop - ns.start
                if new_len == 0 or leaf_ax in seen:
                    raise _UnsupportedIndexing("empty or duplicate axis selection")
                outer.append((leaf_ax, ns, new_len))
                leaf_sel[leaf_ax] = ns
                seen.add(leaf_ax)
            else:
                arr = np.asarray(k)
                if arr.dtype.kind == "b":
                    arr = np.flatnonzero(arr)
                ns = _compose_index_array(sel, arr, length)
                new_len = ns.stop - ns.start
                if new_len == 0 or leaf_ax in seen:
                    raise _UnsupportedIndexing("empty or duplicate axis selection")
                outer.append((leaf_ax, ns, new_len))
                leaf_sel[leaf_ax] = ns
                seen.add(leaf_ax)
        return outer, leaf_sel, leaf

    if key_name == "VectorizedIndexer":
        arrays: list[np.ndarray] = []
        for k in key_tuple:
            a = np.asarray(k)
            if a.dtype.kind == "b":
                raise _UnsupportedIndexing("vectorized boolean indexing is unsupported")
            arrays.append(a)
        try:
            out_shape = np.broadcast_shapes(*[a.shape for a in arrays]) if arrays else ()
        except ValueError as exc:
            raise _UnsupportedIndexing("vectorized index arrays are not broadcastable") from exc
        out_ndim = len(out_shape)
        outer_map: list[tuple[int, slice, int] | None] = [None] * out_ndim
        seen = set()
        for j, a in enumerate(arrays):
            leaf_ax, sel, length = inner_map[j]
            if a.ndim < out_ndim:
                a = a.reshape((1,) * (out_ndim - a.ndim) + a.shape)
            if a.ndim != out_ndim:
                raise _UnsupportedIndexing("vectorized indexer ndim mismatch")
            for o in range(out_ndim):
                if a.shape[o] not in (1, int(out_shape[o])):
                    raise _UnsupportedIndexing("vectorized indexer shape mismatch")
            varying = [o for o in range(out_ndim) if a.shape[o] != 1 and int(out_shape[o]) != 1]
            if not varying:
                if a.size != 1:
                    raise _UnsupportedIndexing("constant vectorized indexer has unexpected shape")
                kk = int(a.reshape(()))
                if kk < 0:
                    kk += length
                if kk < 0 or kk >= length:
                    raise _UnsupportedIndexing("vectorized integer index out of bounds")
                ns = slice(sel.start + kk, sel.start + kk + 1, 1)
                leaf_sel[leaf_ax] = ns
                continue
            if len(varying) != 1:
                raise _UnsupportedIndexing("vectorized indexer varies along multiple axes")
            o = varying[0]
            if outer_map[o] is not None or leaf_ax in seen:
                raise _UnsupportedIndexing("vectorized axis collision")
            line = a.reshape(int(out_shape[o]))
            ns = _compose_index_array(sel, line, length)
            new_len = ns.stop - ns.start
            if new_len == 0:
                raise _UnsupportedIndexing("empty vectorized selection")
            outer_map[o] = (leaf_ax, ns, new_len)
            leaf_sel[leaf_ax] = ns
            seen.add(leaf_ax)
        if any(entry is None for entry in outer_map):
            raise _UnsupportedIndexing("unmapped vectorized output axis")
        return [entry for entry in outer_map if entry is not None], leaf_sel, leaf

    raise _UnsupportedIndexing(f"unsupported indexer {key_name}")


def _plan_direct_multifile(
    opened: OpenedInput,
    spooled_pixels: int,
    tile_dtype: np.dtype,
) -> dict[str, Any] | None:
    """Return a direct NetCDF4 hyperslab plan for ``opened.da`` or ``None``."""
    da = opened.da
    time_dim = opened.time_dim
    spatial_dims = tuple(d for d in da.dims if d != time_dim)
    if spatial_dims != tuple(opened.spatial_dims):
        return None
    try:
        mapping, leaf_sel, leaf = _unwrap_lazy_multifile(da.variable._data)
    except (_UnsupportedIndexing, AttributeError, TypeError):
        return None
    if len(mapping) != da.ndim:
        return None
    dim_entries: dict[str, tuple[int, slice, int]] = {}
    leaf_axes_used: set[int] = set()
    for i, dim in enumerate(da.dims):
        leaf_ax, sel, length = mapping[i]
        if length != int(da.sizes[dim]) or leaf_ax in leaf_axes_used:
            return None
        dim_entries[str(dim)] = (leaf_ax, sel, length)
        leaf_axes_used.add(leaf_ax)
    if time_dim not in dim_entries:
        return None
    leaf_time_ax = int(dim_entries[time_dim][0])
    if leaf._time_axis is None or int(leaf._time_axis) != leaf_time_ax:
        return None
    if any(mode not in ("netcdf", "netcdf_range", "xarray") for mode in leaf._file_modes):
        return None
    try:
        import netCDF4  # noqa: F401
    except Exception:
        return None

    time_sel = leaf_sel.get(leaf_time_ax)
    if time_sel is None or time_sel.step != 1 or time_sel.stop <= time_sel.start:
        return None
    n_time = int(da.sizes[time_dim])
    if time_sel.stop - time_sel.start != n_time:
        return None
    cum = np.asarray(leaf.time_cum_offsets, dtype=np.int64)
    paths = leaf.paths
    if cum.size != len(paths) + 1 or cum[0] != 0:
        return None
    if np.any(np.diff(cum) < 0) or int(cum[-1]) != int(leaf.shape[leaf_time_ax]):
        return None

    leaf_ndim = len(leaf.shape)
    selectors: list[tuple[int, int]] = []
    for j in range(leaf_ndim):
        sel = leaf_sel.get(j)
        if sel is None or sel.step != 1:
            return None
        if sel.start < 0 or sel.stop < sel.start or sel.stop > int(leaf.shape[j]):
            return None
        selectors.append((int(sel.start), int(sel.stop)))

    ordered_dims = [time_dim, *spatial_dims]
    ordered_leaf_axes = [dim_entries[str(d)][0] for d in ordered_dims]
    if len(set(ordered_leaf_axes)) != len(ordered_leaf_axes):
        return None
    remaining_axes = [j for j in range(leaf_ndim) if j not in set(ordered_leaf_axes)]
    for j in remaining_axes:
        if selectors[j][1] - selectors[j][0] != 1:
            return None
    spatial_pixels = 1
    for d in spatial_dims:
        spatial_pixels *= int(da.sizes[d])
    if spatial_pixels != spooled_pixels:
        return None
    perm = tuple(ordered_leaf_axes + remaining_axes)

    # Locate intersecting files for the selected contiguous time range.
    time_start = int(time_sel.start)
    time_stop = int(time_sel.stop)
    first_file = int(np.searchsorted(cum, time_start, side="right") - 1)
    last_file = int(np.searchsorted(cum, time_stop - 1, side="right") - 1)
    first_file = max(0, first_file)
    last_file = min(len(paths) - 1, last_file)
    intersecting: list[tuple[int, int, int, int, int, int, int]] = []
    for fi in range(first_file, last_file + 1):
        f0 = int(cum[fi])
        f1 = int(cum[fi + 1])
        g0 = max(time_start, f0)
        g1 = min(time_stop, f1)
        if g0 >= g1:
            continue
        intersecting.append(
            (fi, g0, g1, g0 - f0, g1 - f0, g0 - time_start, g1 - time_start)
        )
    if not intersecting:
        return None
    return {
        "leaf": leaf,
        "paths": paths,
        "cum": cum,
        "variable_name": leaf.variable_name,
        "mask_and_scale": bool(leaf.mask_and_scale),
        "file_modes": tuple(leaf._file_modes),
        "leaf_time_ax": leaf_time_ax,
        "selectors": tuple(selectors),
        "perm": perm,
        "leaf_dtype": np.dtype(leaf.dtype),
        "out_dtype": np.dtype(tile_dtype),
        "intersecting": intersecting,
        "n_time": n_time,
        "spooled_pixels": int(spooled_pixels),
        "time_start": time_start,
    }


def _static_keep_mask(
    opened: OpenedInput,
    full_tile: SpatialTile,
    total_pixels: int,
) -> tuple[np.ndarray | None, bool]:
    """Return ``(keep_flat_mask_or_None, static)``; static=False forces fallback."""
    mask = opened.mask
    keep: np.ndarray | None = None
    if mask is not None:
        if hasattr(mask, "eval_tile_for_rust_inplace"):
            if getattr(mask, "scope", None) != "pixel" or getattr(mask, "has_data_rules", False):
                return None, False
            for arr in (getattr(mask, "_mask_arr", None), getattr(mask, "_aux_arr", None)):
                if arr is not None and hasattr(arr, "dims") and opened.time_dim in arr.dims:
                    return None, False
            try:
                all_excl, m_flat, _aux = mask.eval_tile_for_rust_inplace(
                    full_tile,
                    tuple(opened.spatial_dims),
                    opened.time_dim,
                    None,
                    1,
                    time_first=True,
                    allow_rust_aux=False,
                )
            except Exception:
                return None, False
            if all_excl:
                keep = np.zeros(total_pixels, dtype=bool)
            elif m_flat is not None:
                arr = np.asarray(m_flat, dtype=bool)
                if arr.size != total_pixels:
                    return None, False
                keep = arr.reshape(total_pixels).copy()
            else:
                keep = np.ones(total_pixels, dtype=bool)
        elif hasattr(mask, "dims"):
            if opened.time_dim in getattr(mask, "dims", ()):
                return None, False
            try:
                m = _extract_tile_mask(
                    mask,
                    full_tile,
                    tuple(opened.spatial_dims),
                    opened.time_dim,
                    None,
                    1,
                    time_first=True,
                )
            except Exception:
                return None, False
            arr = np.asarray(m, dtype=bool)
            if arr.size != total_pixels:
                return None, False
            keep = arr.reshape(total_pixels).copy()
        else:
            return None, False

    region = opened.region_mask
    if region is not None:
        try:
            sel = tuple(full_tile.isel_dict[d] for d in opened.spatial_dims)
            r = np.asarray(region[sel], dtype=bool).reshape(-1)
        except Exception:
            return None, False
        if r.size != total_pixels:
            return None, False
        keep = r.copy() if keep is None else np.logical_and(keep, r)
    return keep, True


def _worker_apply_valid_range(values: np.ndarray, attrs: dict[str, Any]) -> np.ndarray:
    lower = upper = None
    lower_keys = {str(k).lower(): k for k in attrs}
    if "valid_range" in lower_keys:
        rng = np.asarray(attrs[lower_keys["valid_range"]]).reshape(-1)
        if rng.size >= 2:
            lower, upper = rng[0], rng[1]
    if "valid_min" in lower_keys:
        lower = attrs[lower_keys["valid_min"]]
    if "valid_max" in lower_keys:
        upper = attrs[lower_keys["valid_max"]]
    if lower is None and upper is None:
        return values
    invalid = np.zeros(values.shape, dtype=bool)
    if lower is not None:
        invalid |= values < lower
    if upper is not None:
        invalid |= values > upper
    return np.where(invalid, np.nan, values)


def _spool_direct_worker(task: tuple[Any, ...]) -> np.ndarray:
    """Read one exact file hyperslab and return contiguous ``(t_local, spooled_pixels)``."""
    (
        path_str,
        variable_name,
        mask_and_scale,
        mode,
        selectors,
        leaf_time_ax,
        local_t0,
        local_t1,
        perm,
        leaf_dtype_str,
        out_dtype_str,
        expected_pixels,
    ) = task
    leaf_dtype = np.dtype(leaf_dtype_str)
    out_dtype = np.dtype(out_dtype_str)
    key_list: list[slice] = []
    for j, (s0, s1) in enumerate(selectors):
        if j == leaf_time_ax:
            key_list.append(slice(int(local_t0), int(local_t1), 1))
        else:
            key_list.append(slice(int(s0), int(s1), 1))
    key = tuple(key_list)

    def _read_xarray_fallback() -> np.ndarray:
        import xarray as _xr

        with _xr.open_dataset(path_str, mask_and_scale=mask_and_scale) as fds:
            var = fds[variable_name]
            sel = {dim: k for dim, k in zip(var.dims, key, strict=True)}
            values = np.asarray(var.isel(sel).values)
            if mask_and_scale and mode == "netcdf_range":
                values = _worker_apply_valid_range(values, dict(var.attrs))
            return values

    if mode == "xarray":
        arr = _read_xarray_fallback()
    else:
        try:
            import netCDF4 as _nc4

            with _nc4.Dataset(path_str, "r") as nc:
                var = nc.variables[variable_name]
                var.set_auto_maskandscale(mask_and_scale)
                raw = var[key]
                if np.ma.isMaskedArray(raw):
                    data = np.ma.getdata(raw)
                    mask = np.ma.getmaskarray(raw)
                    if np.any(mask):
                        data = np.where(mask, np.nan, data) if mask_and_scale else np.asarray(data)
                    raw = data
                arr = np.asarray(raw)
        except OSError:
            raise
        except Exception:
            arr = _read_xarray_fallback()

    if arr.dtype != leaf_dtype:
        arr = arr.astype(leaf_dtype, copy=False)
    arr = np.transpose(arr, perm)
    n_t = int(local_t1) - int(local_t0)
    slab = np.ascontiguousarray(arr.reshape(n_t, -1), dtype=out_dtype)
    if slab.shape[0] != n_t or slab.shape[1] != int(expected_pixels):
        raise ValueError(
            f"Direct spool slice produced shape {slab.shape}, expected {(n_t, int(expected_pixels))}"
        )
    return slab


def _align_dask_time_batch_steps(
    batch_steps: int,
    n_time: int,
    time_chunks: tuple[int, ...] | None,
) -> int:
    """Align sequential read batches to whole Dask time chunks."""
    if not time_chunks:
        return max(1, min(n_time, batch_steps))
    chunk = 0
    for c in time_chunks:
        chunk = math.gcd(chunk, int(c))
    if chunk <= 1:
        # Fine chunking (e.g. chunks={"time": 1}) must not shrink batches to 1 time step.
        return max(1, min(n_time, batch_steps))
    if batch_steps < chunk:
        # Never exceed the memory-budgeted batch size by rounding up to a large Dask chunk.
        return max(1, min(n_time, batch_steps))
    return max(chunk, min(n_time, (batch_steps // chunk) * chunk))


class TileSpoolStore:
    """Temporary uncompressed per-tile binary spool written once in sequential time batches."""

    def __init__(
        self,
        opened: OpenedInput,
        tiles: Sequence[SpatialTile],
        tile_dtype: np.dtype,
        mem_bytes: int,
        spool_root: Path,
        *,
        progress_cb: Callable[[str], None] | None = None,
        cache_key: Callable[[], dict] | None = None,
    ) -> None:
        # shortcut: spools full 0..n_time so slice indices (det_slice/clim_slice/fit_mask) stay unchanged
        self._dtype = np.dtype(tile_dtype)
        self._n_time = int(opened.da.sizes[opened.time_dim])
        self._tile_paths: dict[int, tuple[Path, int]] = {}
        self._strips: list[tuple[int, int, Path]] = []
        # Retain at most one partially consumed strip across consecutive sub-tiles to prevent read amplification.
        self._cached_strip: tuple[Path, tuple[int, int, int] | None, np.ndarray] | None = None
        self._dir: Path | None = None
        self.cache_path: Path | None = None
        self.cache_hit = False
        if not tiles:
            return
        if cache_key is not None:
            key = cache_key()
            self.cache_path = cache_path(spool_root, key)
            start, stop = tiles[0].flat_start, tiles[-1].flat_end
            stride = self._n_time * self._dtype.itemsize
            if self.cache_path.exists():
                self._attach_cache(key, start, stop, stride)
                self.cache_hit = True
                if progress_cb:
                    progress_cb(f"[marine_extremes] cache hit {self.cache_path}")
                return
            # Future consumers can use smaller tiles. Bound each persistent strip so
            # a partial strip can be reused across consecutive reads without rereading it.
            cap = max(1, _MAX_CACHED_STRIP_BYTES // stride)
            if any(t.n_pixels > cap for t in tiles):
                tiles = list(iter_shard_tiles(opened.spatial_dims, opened.spatial_shape, cap, start, stop))
            ok, required, free = check_spool_disk_space(spool_root, (stop - start) * stride)
            if not ok:
                raise OSError(f"Insufficient free disk space for cache_dir: need {required} bytes, have {free}")
        spool_root.mkdir(parents=True, exist_ok=True)
        self._dir = Path(tempfile.mkdtemp(prefix=".mx_spool_", dir=str(spool_root)))
        writer: Any = None
        try:
            total_pixels = int(math.prod(opened.spatial_shape)) if opened.spatial_shape else 1
            spooled_pixels = sum(t.n_pixels for t in tiles)
            full_tile = _full_spatial_tile(opened)
            batch_budget = min(2 * 1024**3, max(8 * 1024**2, int(mem_bytes * 0.25)))
            batch_steps = _compute_time_batch_steps(
                total_pixels,
                self._n_time,
                np.dtype(opened.da.dtype).itemsize,
                self._dtype.itemsize,
                batch_budget,
                time_first=True,
            )
            # ME-11: with user-chunked Dask arrays (e.g. chunks={"time": 1}) keep
            # sequential reads chunk-aligned without magnifying tiny Dask graph calls.
            try:
                raw_chunks = opened.da.chunks
            except Exception:
                raw_chunks = None
            da_time_chunks: tuple[int, ...] | None = None
            if raw_chunks is not None:
                try:
                    t_axis = opened.da.dims.index(opened.time_dim)
                    da_time_chunks = tuple(int(c) for c in raw_chunks[t_axis])
                except Exception:
                    da_time_chunks = None
            batch_steps = _align_dask_time_batch_steps(batch_steps, self._n_time, da_time_chunks)

            keep_open = len(tiles) <= runtime._max_open_spool_handles()
            # Gate fallocate(2) & posix_fadvise on local filesystems with native fallocate to avoid NFS/FUSE stalls.
            can_fallocate = hasattr(os, "posix_fallocate") and (
                runtime.filesystem_type_for_path(spool_root) in _FALLOCATE_SAFE_FS
            )
            # Bound aggregate write buffers across open strip handles to <= mem_bytes / 16 (64 KiB..4 MiB each).
            buf_bytes = min(4 * 1024**2, max(64 * 1024, (mem_bytes // 16) // max(1, len(tiles))))
            strip_paths: list[str] = []
            strip_bounds: list[tuple[int, int]] = []
            for idx, tile in enumerate(tiles):
                p = self._dir / f"tile_{idx:05d}.bin"
                self._tile_paths[tile.flat_start] = (p, tile.n_pixels)
                self._strips.append((tile.flat_start, tile.flat_end, p))
                strip_paths.append(str(p))
                strip_bounds.append((tile.flat_start, tile.flat_end))

            total_bytes = spooled_pixels * self._n_time * self._dtype.itemsize
            t_start = time_mod.perf_counter()
            last_log = t_start
            logged_any = False

            def _log_progress(done_t: int, *, force: bool = False) -> None:
                nonlocal last_log, logged_any
                if progress_cb is None:
                    return
                now = time_mod.perf_counter()
                if force or not logged_any or done_t >= self._n_time or (now - last_log) >= 5.0:
                    elapsed = max(now - t_start, 1e-6)
                    written_b = spooled_pixels * done_t * self._dtype.itemsize
                    frac = done_t / max(1, self._n_time)
                    eta = (elapsed / frac) * (1.0 - frac) if done_t < self._n_time else 0.0
                    progress_cb(
                        f"[marine_extremes] spool {done_t}/{self._n_time} ({100.0 * frac:.1f}%) "
                        f"written={written_b / (1024**3):.2f}/{total_bytes / (1024**3):.2f} GiB "
                        f"rate={written_b / (1024**2) / elapsed:.1f} MiB/s eta={eta:.1f}s"
                    )
                    last_log = now
                    logged_any = True

            writer = _core.SpoolWriter(
                strip_paths,
                strip_bounds,
                self._n_time,
                self._dtype.itemsize,
                preallocate=can_fallocate,
                # Spools are read back immediately. Let Linux reclaim these
                # pages on demand. Only advise eviction above two thirds of the auto budget.
                advise_dontneed=can_fallocate and total_bytes > runtime.parse_memory_limit("auto") * 2 // 3,
                keep_open=keep_open,
                buf_bytes=buf_bytes,
            )

            def _run_fallback() -> None:
                for t0 in range(0, self._n_time, batch_steps):
                    t1 = min(self._n_time, t0 + batch_steps)
                    batch_t_px = _load_tile_2d(
                        opened.da, full_tile, opened.time_dim, slice(t0, t1), self._dtype, opened.mask,
                        time_first=True, region_mask=opened.region_mask,
                    )
                    writer.submit_batch(batch_t_px)
                    del batch_t_px
                    _log_progress(t1)

            # ME-12: multi-process direct NetCDF4 hyperslab fast-path for multi-file inputs.
            env_raw = os.environ.get("MX_SPOOL_WORKERS")
            env_override = False
            env_workers: int | None = None
            if env_raw is not None and env_raw.strip() != "":
                try:
                    env_workers = int(env_raw.strip())
                    env_override = True
                except ValueError:
                    env_workers = None

            fast_done = False
            fast_committed = False
            skip_fast = env_workers is not None and env_workers <= 0
            if not skip_fast:
                plan = _plan_direct_multifile(opened, spooled_pixels, self._dtype)
                if plan is not None:
                    keep, static_mask = _static_keep_mask(opened, full_tile, total_pixels)
                    keep_all = keep is None or bool(keep.all())
                    if static_mask and (
                        keep_all or np.issubdtype(self._dtype, np.floating)
                    ):
                        intersecting = plan["intersecting"]
                        use_fast = env_override or (
                            len(intersecting) >= _SPOOL_FAST_MIN_FILES
                            and total_bytes >= _SPOOL_FAST_MIN_BYTES
                        )
                        if use_fast and intersecting:
                            itemsize = self._dtype.itemsize
                            bytes_per_step = max(1, spooled_pixels * itemsize)
                            mem_eff = max(1, int(mem_bytes))
                            task_budget = max(1, min(256 * 1024**2, mem_eff // 12))
                            max_task_t = max(1, task_budget // bytes_per_step)
                            max_local_span = max(int(e[4] - e[3]) for e in intersecting)
                            per_task_t = min(max_local_span, max_task_t)
                            per_file_slab_bytes = bytes_per_step * max(1, per_task_t)
                            mem_cap = (mem_eff // 3) // max(1, per_file_slab_bytes)
                            desired = (
                                int(env_workers)
                                if env_override and env_workers is not None
                                else min(
                                    _SPOOL_FAST_MAX_WORKERS,
                                    max(2, (os.cpu_count() or 4) // 2),
                                )
                            )
                            if mem_cap >= 1:
                                workers = min(desired, int(mem_cap))
                            else:
                                workers = 0
                            if not env_override and workers < 2:
                                workers = 0
                            if workers >= 1:
                                specs: list[tuple[tuple[Any, ...], int]] = []
                                for fi, _g0, _g1, l0, l1, s0, _s1 in intersecting:
                                    local_len = int(l1 - l0)
                                    cur = 0
                                    while cur < local_len:
                                        step = min(max_task_t, local_len - cur)
                                        task = (
                                            str(plan["paths"][fi]),
                                            plan["variable_name"],
                                            plan["mask_and_scale"],
                                            plan["file_modes"][fi],
                                            plan["selectors"],
                                            plan["leaf_time_ax"],
                                            int(l0 + cur),
                                            int(l0 + cur + step),
                                            plan["perm"],
                                            str(plan["leaf_dtype"]),
                                            str(plan["out_dtype"]),
                                            int(spooled_pixels),
                                        )
                                        specs.append((task, int(s0 + cur + step)))
                                        cur += step
                                if specs:
                                    pool: ProcessPoolExecutor | None = None
                                    try:
                                        pool = ProcessPoolExecutor(max_workers=workers)
                                        pending: deque[tuple[Any, int]] = deque()
                                        next_idx = 0
                                        max_inflight = max(1, workers * 2)
                                        try:
                                            while next_idx < len(specs) or pending:
                                                while (
                                                    next_idx < len(specs)
                                                    and len(pending) < max_inflight
                                                ):
                                                    task, spool_t1 = specs[next_idx]
                                                    pending.append(
                                                        (
                                                            pool.submit(
                                                                _spool_direct_worker, task
                                                            ),
                                                            spool_t1,
                                                        )
                                                    )
                                                    next_idx += 1
                                                fut, done_t = pending.popleft()
                                                slab = fut.result()
                                                if keep is not None and not keep_all:
                                                    slab[:, ~keep] = np.nan
                                                writer.submit_batch(slab)
                                                fast_committed = True
                                                del slab
                                                _log_progress(done_t)
                                            fast_done = True
                                        except Exception:
                                            if fast_committed:
                                                raise
                                        finally:
                                            if pool is not None:
                                                try:
                                                    pool.shutdown(
                                                        wait=True,
                                                        cancel_futures=not fast_done,
                                                    )
                                                except Exception:
                                                    pass
                                                pool = None
                                    except Exception:
                                        if fast_committed:
                                            raise
            if not fast_done:
                _run_fallback()

            writer.finish()
            writer = None
            if self.cache_path is not None and cache_key is not None:
                if key != cache_key():
                    raise ValueError("Spool source changed during cache construction")
                doc = {"key": key, "ends": [end for _, end, _ in self._strips]}
                (self._dir / "manifest.json").write_text(json.dumps(doc))
                read_manifest(self._dir, key, start, stop, stride)
                try:
                    self._dir.rename(self.cache_path)
                    self._dir = None
                except OSError:
                    # A concurrent writer may have published its complete directory first.
                    if not self.cache_path.is_dir():
                        raise
                    self.close()
                    self.cache_hit = True
                self._attach_cache(key, start, stop, stride)
                if progress_cb:
                    progress_cb(f"[marine_extremes] cache ready {self.cache_path}")
        except BaseException:
            # Deterministically join the writer thread and close all strip fds before rmtree (Windows lock safety).
            try:
                if writer is not None:
                    try:
                        writer.close()
                    except Exception:
                        pass
                    writer = None
            finally:
                self.close()
            raise

    def _attach_cache(self, key: dict, start: int, stop: int, stride: int) -> None:
        assert self.cache_path is not None
        self._strips = read_manifest(self.cache_path, key, start, stop, stride)
        self._tile_paths = {lo: (path, hi - lo) for lo, hi, path in self._strips}

    def spatial_view(self, start: int, stop: int) -> TileSpoolStore:
        """Rebase a full cache for a shard, preserving on-disk widths even at split strips."""
        assert self.cache_path is not None and self._dir is None
        view = copy.copy(self)
        view._cached_strip = None
        view._strips = [(lo - start, hi - start, p) for lo, hi, p in self._strips if lo < stop and hi > start]
        view._tile_paths = {lo: (p, hi - lo) for lo, hi, p in view._strips}
        return view

    def _time_slice_len(self, time_slice: slice | np.ndarray | None) -> int:
        if time_slice is None:
            return self._n_time
        if isinstance(time_slice, slice):
            start, stop, step = time_slice.indices(self._n_time)
            return len(range(start, stop, step))
        arr = np.asarray(time_slice)
        return int(np.count_nonzero(arr)) if arr.dtype == np.bool_ else int(arr.size)

    def _read_strip(
        self,
        path: Path,
        n_pix: int,
        time_slice: slice | np.ndarray | None,
    ) -> np.ndarray:
        item = self._dtype.itemsize
        if time_slice is None:
            return np.fromfile(path, dtype=self._dtype).reshape(self._n_time, n_pix)
        if isinstance(time_slice, slice):
            start, stop, step = time_slice.indices(self._n_time)
            if step == 1:
                count_t = max(0, stop - start)
                with open(path, "rb") as fh:
                    fh.seek(start * n_pix * item)
                    return np.fromfile(fh, dtype=self._dtype, count=count_t * n_pix).reshape(count_t, n_pix)
            return np.fromfile(path, dtype=self._dtype).reshape(self._n_time, n_pix)[time_slice]
        return np.fromfile(path, dtype=self._dtype).reshape(self._n_time, n_pix)[time_slice]

    def read_tile(
        self,
        tile: SpatialTile,
        time_slice: slice | np.ndarray | None,
        *,
        dtype: np.dtype | type,
    ) -> np.ndarray:
        out_dtype = np.dtype(dtype)
        use_rust = out_dtype == self._dtype and out_dtype in (np.dtype(np.float32), np.dtype(np.float64))
        t_bounds: tuple[int, int] | None = None
        if time_slice is None:
            t_bounds = (0, self._n_time)
        elif isinstance(time_slice, slice):
            start, stop, step = time_slice.indices(self._n_time)
            if step == 1:
                t_bounds = (start, max(start, stop))

        entry = self._tile_paths.get(tile.flat_start)
        if entry is not None and entry[1] == tile.n_pixels:
            if use_rust and t_bounds is not None:
                out = np.empty((tile.n_pixels, t_bounds[1] - t_bounds[0]), dtype=out_dtype)
                _core.read_spool_strip_into(
                    str(entry[0]),
                    self._n_time,
                    entry[1],
                    out,
                    0,
                    0,
                    tile.n_pixels,
                    t_bounds[0],
                    t_bounds[1],
                )
                return out
            raw = self._read_strip(entry[0], entry[1], time_slice)
            if use_rust and raw.flags.c_contiguous:
                out = np.empty((tile.n_pixels, raw.shape[0]), dtype=out_dtype)
                _core.transpose_into(raw, out, 0, 0, tile.n_pixels)
                return out
            return np.ascontiguousarray(raw.T, dtype=out_dtype)
        # Preallocate (n_pixels, n_t) once and stream full strips via Rust read+transpose (zero full-strip buffer)
        # while retaining at most one partially consumed strip for consecutive sub-tiles when it fits.
        n_t = self._time_slice_len(time_slice)
        out = np.empty((tile.n_pixels, n_t), dtype=out_dtype)
        slice_key: tuple[int, int, int] | None | bool = (
            None if time_slice is None else (time_slice.indices(self._n_time) if isinstance(time_slice, slice) else False)
        )
        covered = tile.flat_start
        for s_start, s_end, path in self._strips:
            if s_end <= tile.flat_start:
                continue
            if s_start >= tile.flat_end:
                break
            lo = max(tile.flat_start, s_start)
            hi = min(tile.flat_end, s_end)
            if lo != covered:
                raise KeyError(f"Spool gap covering [{tile.flat_start}, {tile.flat_end}) at pixel {covered}")
            strip_width = s_end - s_start
            strip_bytes = strip_width * n_t * self._dtype.itemsize
            is_cached = (
                slice_key is not False
                and self._cached_strip is not None
                and self._cached_strip[0] == path
                and self._cached_strip[1] == slice_key
            )
            if (
                not is_cached
                and use_rust
                and t_bounds is not None
                and ((lo == s_start and hi == s_end) or strip_bytes > _MAX_CACHED_STRIP_BYTES)
            ):
                self._cached_strip = None
                _core.read_spool_strip_into(
                    str(path),
                    self._n_time,
                    strip_width,
                    out,
                    lo - tile.flat_start,
                    lo - s_start,
                    hi - s_start,
                    t_bounds[0],
                    t_bounds[1],
                )
                covered = hi
                continue
            if is_cached:
                assert self._cached_strip is not None
                strip = self._cached_strip[2]
            else:
                self._cached_strip = None
                strip = self._read_strip(path, strip_width, time_slice)
            if use_rust and strip.flags.c_contiguous:
                _core.transpose_into(strip, out, lo - tile.flat_start, lo - s_start, hi - s_start)
            else:
                out[lo - tile.flat_start : hi - tile.flat_start, :] = strip[:, lo - s_start : hi - s_start].T
            if slice_key is not False and hi < s_end and strip.nbytes <= _MAX_CACHED_STRIP_BYTES:
                self._cached_strip = (path, slice_key, strip)
            else:
                self._cached_strip = None
            del strip
            covered = hi
        if covered != tile.flat_end:
            raise KeyError(f"Spool tile missing for flat_range=[{tile.flat_start}, {tile.flat_end})")
        return out

    def release_tile(self, flat_start: int) -> None:
        """Delete a finished tile's spool file immediately to reclaim disk space."""
        if self.cache_path is not None:
            return
        entry = self._tile_paths.pop(flat_start, None)
        if entry is not None:
            if self._cached_strip is not None and self._cached_strip[0] == entry[0]:
                self._cached_strip = None
            self._strips = [s for s in self._strips if s[0] != flat_start]
            try:
                entry[0].unlink(missing_ok=True)
            except OSError:
                pass

    def close(self) -> None:
        self._cached_strip = None
        self._tile_paths.clear()
        self._strips.clear()
        if self._dir is not None:
            shutil.rmtree(self._dir, ignore_errors=True)
            self._dir = None


class SpoolHandle:
    """Reusable masked transpose-spool handle passed as ``data`` across multiple ``detect`` calls."""

    def __init__(
        self,
        *,
        da_meta: xr.DataArray,
        time_dim: str,
        spatial_dims: tuple[str, ...],
        spatial_shape: tuple[int, ...],
        spatial_coords: dict[str, np.ndarray],
        tile_dtype: np.dtype,
        spool: TileSpoolStore,
        n_bytes: int,
        preread_sec: float,
        input_hash: str,
        source_dtype: np.dtype,
        source_paths: Sequence[Path] = (),
        shard_bounds: Any | None = None,
        full_spatial_coords: dict[str, np.ndarray] | None = None,
        spatial_selection: np.ndarray | None = None,
    ) -> None:
        self.da = da_meta
        self.time_dim = time_dim
        self.spatial_dims = spatial_dims
        self.spatial_shape = spatial_shape
        self.spatial_coords = spatial_coords
        self.tile_dtype = np.dtype(tile_dtype)
        self.spool: TileSpoolStore | None = spool
        self.cache_hit = spool.cache_hit
        self.cache_path = spool.cache_path
        self.n_bytes = int(n_bytes)
        self.preread_sec = float(preread_sec)
        self.input_hash = input_hash
        self.source_dtype = source_dtype
        self.source_paths: tuple[Path, ...] = tuple(Path(p) for p in source_paths)
        self.shard_bounds: Any | None = shard_bounds
        self.spatial_selection = spatial_selection
        self.full_spatial_coords: dict[str, np.ndarray] | None = (
            {k: np.asarray(v) for k, v in full_spatial_coords.items()} if full_spatial_coords is not None else None
        )
        self._finalizer = weakref.finalize(self, spool.close)

    @property
    def closed(self) -> bool:
        return self.spool is None

    def as_opened(self) -> OpenedInput:
        if self.spool is None:
            raise RuntimeError("SpoolHandle has already been closed.")
        return OpenedInput(
            da=self.da,
            time_dim=self.time_dim,
            spatial_dims=self.spatial_dims,
            spatial_shape=self.spatial_shape,
            spatial_coords=dict(self.spatial_coords),
            closers=[],
            mask=None,
            spool=self.spool,
            owns_spool=False,
            region_mask=self.spatial_selection,
        )

    def close(self) -> None:
        if self.spool is not None:
            self.spool = None
            self._finalizer()

    def __enter__(self) -> SpoolHandle:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def __repr__(self) -> str:
        state = "closed" if self.closed else "open"
        return (
            f"SpoolHandle(shape={self.da.shape}, dtype={self.tile_dtype}, "
            f"size_mib={self.n_bytes / (1024**2):.1f}, state={state})"
        )
