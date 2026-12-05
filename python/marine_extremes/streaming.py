"""Memory-bounded spatial/depth tiling and multi-file lazy input normalization."""

from __future__ import annotations

import glob as glob_mod
import itertools
import math
import os
import re
import shutil
import tempfile
import time as time_mod
import weakref
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterator, Sequence

import numpy as np
import pandas as pd
import xarray as xr

from marine_extremes import _core
from marine_extremes.cf import LAT_DIM_NAMES, LON_DIM_NAMES, resolve_time_dim, select_dataset_var

_MEM_RE = re.compile(r"^\s*(\d+(?:\.\d+)?)\s*([kmgt]?i?b?)?\s*$", re.IGNORECASE)
_MEM_UNITS = {
    "": 1,
    "b": 1,
    "k": 1024,
    "kb": 1000,
    "kib": 1024,
    "m": 1024**2,
    "mb": 1000**2,
    "mib": 1024**2,
    "g": 1024**3,
    "gb": 1000**3,
    "gib": 1024**3,
    "t": 1024**4,
    "tb": 1000**4,
    "tib": 1024**4,
}


def parse_memory_limit(memory_limit: str | int | float) -> int:
    """Parse a memory budget (``'auto'``, ``'4GB'``, ``'512MB'``, or integer bytes).

    ``'auto'`` uses 80% of currently available RAM (cgroup-aware on Linux),
    floored at 512 MiB so tiny containers still make progress. On non-Linux
    hosts without ``/proc/meminfo`` it falls back to 80% of total physical
    RAM (4 GiB when total RAM cannot be queried).
    """
    if isinstance(memory_limit, str) and memory_limit.strip().lower() == "auto":
        return _auto_memory_bytes()
    if isinstance(memory_limit, (int, float)):
        val = int(memory_limit)
        if val <= 0:
            raise ValueError("memory_limit must be positive")
        return val
    m = _MEM_RE.match(str(memory_limit))
    if not m:
        raise ValueError(f"Invalid memory_limit specification: {memory_limit!r}")
    num = float(m.group(1))
    unit = (m.group(2) or "").lower()
    if unit not in _MEM_UNITS:
        raise ValueError(f"Unsupported memory unit '{unit}' in {memory_limit!r}")
    out = int(num * _MEM_UNITS[unit])
    if out <= 0:
        raise ValueError("memory_limit must be positive")
    return out


def _auto_memory_bytes() -> int:
    available: int | None = None
    try:
        with open("/proc/meminfo", encoding="ascii") as fh:
            for line in fh:
                if line.startswith("MemAvailable:"):
                    available = int(line.split()[1]) * 1024
                    break
    except OSError:
        pass
    if available is None:
        import os

        if hasattr(os, "sysconf") and "SC_PHYS_PAGES" in os.sysconf_names and "SC_PAGE_SIZE" in os.sysconf_names:
            try:
                available = os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
            except (OSError, ValueError):
                available = None
    if available is None:
        available = 4 * 1024**3
    for limit_path in ("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory/memory.limit_in_bytes"):
        try:
            raw = Path(limit_path).read_text(encoding="ascii").strip()
            if raw != "max":
                cap = int(raw)
                if 0 < cap < available:
                    available = cap
        except (OSError, ValueError):
            continue
    return max(int(available * 0.8), 512 * 1024**2)


def validate_output_path(out: str | Path, input_paths: Sequence[Path]) -> None:
    """Reject output paths that overlap input datasets or non-Zarr directories."""
    out_str = str(out)
    if not out_str.strip():
        raise ValueError("Output path must be a non-empty string.")
    out_p = Path(out_str)
    out_res = out_p.resolve()
    for in_p in input_paths:
        in_res = Path(in_p).resolve()
        if (
            out_res == in_res
            or out_res in in_res.parents
            or in_res in out_res.parents
            or (out_p.exists() and in_p.exists() and out_p.samefile(in_p))
        ):
            raise ValueError(
                f"Output path '{out_str}' overlaps input dataset path '{in_p}'; choose a different output path."
            )
    if out_p.exists() and out_p.is_dir():
        if out_p.suffix.lower() != ".zarr":
            raise ValueError(f"Output path '{out_str}' is an existing directory.")
        if not ((out_p / "zarr.json").exists() or (out_p / ".zgroup").exists()):
            raise ValueError(f"Refusing to overwrite non-Zarr directory '{out_str}' with Zarr output.")


_REGION_ALIAS_GROUPS: tuple[tuple[frozenset[str], str, str], ...] = (
    (LAT_DIM_NAMES | {"y"}, "latitude", "Y"),
    (LON_DIM_NAMES | {"x"}, "longitude", "X"),
    (frozenset({"depth", "lev", "zlev", "z", "deptht", "olevel"}), "depth", "Z"),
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
            if d != time_dim and (
                str(d).strip().lower() in names
                or (
                    d in da.coords
                    and (
                        str(da.coords[d].attrs.get("standard_name", "")).strip().lower() == std_name
                        or str(da.coords[d].attrs.get("axis", "")).strip().upper() == axis
                    )
                )
            )
        ]
        if len(hits) == 1:
            return hits[0]
        if len(hits) > 1:
            raise ValueError(f"Ambiguous region alias '{dim}' matching dims {hits}; use an exact dim name.")
    raise ValueError(f"Region dimension '{dim}' not in variable dims {da.dims}")


def _is_longitude_dim(da: xr.DataArray, dim: Any) -> bool:
    if str(dim).strip().lower() in LON_DIM_NAMES:
        return True
    if dim not in da.coords:
        return False
    attrs = da.coords[dim].attrs
    if str(attrs.get("standard_name", "")).strip().lower() == "longitude":
        return True
    return (
        str(attrs.get("axis", "")).strip().upper() == "X"
        and "degree" in str(attrs.get("units", "")).lower()
    )


def _norm_lon(val: float, *, is_0_360: bool) -> float:
    if is_0_360:
        return val % 360.0 if (val < 0.0 or val > 360.0) else val
    return ((val + 180.0) % 360.0) - 180.0 if (val > 180.0 or val < -180.0) else val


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
        if not isinstance(bounds, (list, tuple)) or len(bounds) != 2:
            raise ValueError(f"Region bounds for '{raw_dim}' must be [min, max], got {bounds!r}")
        if any(isinstance(b, bool) for b in bounds):
            raise TypeError(f"Region bounds for '{raw_dim}' must be numeric, got {bounds!r}")
        if dim not in da.coords or da.coords[dim].dims != (dim,):
            raise ValueError(f"Region slicing requires a 1D coordinate matching '{dim}'.")
        vals = np.asarray(da.coords[dim].values)
        if vals.dtype.kind not in ("i", "u", "f"):
            raise ValueError(f"Region slicing requires a numeric coordinate for '{dim}', got dtype {vals.dtype}.")
        b0, b1 = float(bounds[0]), float(bounds[1])
        if not (math.isfinite(b0) and math.isfinite(b1)):
            raise ValueError(f"Region bounds for '{raw_dim}' must be finite, got {bounds!r}.")
        vf = vals.astype(np.float64, copy=False)
        if not np.all(np.isfinite(vf)):
            raise ValueError(f"Coordinate '{dim}' contains non-finite values and cannot be sliced via `region`.")
        if vf.size >= 2:
            diffs = np.diff(vf)
            if not (np.all(diffs >= 0) or np.all(diffs <= 0)):
                raise ValueError(f"Coordinate '{dim}' is not monotonic and cannot be sliced via `region`.")
        desc = vf.size >= 2 and vf[0] > vf[-1]
        if _is_longitude_dim(da, dim) and vf.size > 0:
            vmin, vmax = float(vf.min()), float(vf.max())
            is_0_360 = vmin >= -1e-6 and vmax > 180.0 + 1e-6
            if b0 <= b1 and (b1 - b0) >= 360.0 - 1e-9:
                continue
            if b0 <= b1 and b0 >= vmin - 1e-9 and b1 <= vmax + 1e-9:
                sl = slice(b1, b0) if desc else slice(b0, b1)
                da = da.sel({dim: sl})
            else:
                m0 = _norm_lon(b0, is_0_360=is_0_360)
                m1 = _norm_lon(b1, is_0_360=is_0_360)
                if m0 <= m1:
                    sl = slice(m1, m0) if desc else slice(m0, m1)
                    da = da.sel({dim: sl})
                else:
                    p1 = da.sel({dim: slice(vmax, m0) if desc else slice(m0, vmax)})
                    p2 = da.sel({dim: slice(m1, vmin) if desc else slice(vmin, m1)})
                    if p1.sizes[dim] > 0 and p2.sizes[dim] > 0:
                        da = xr.concat([p1, p2], dim=dim)
                    elif p1.sizes[dim] > 0:
                        da = p1
                    else:
                        da = p2
        else:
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
        if d in da.dims and d != resolved_time_dim:
            if da.sizes[d] != 1:
                raise ValueError(f"Cannot squeeze dim '{d}' of size {da.sizes[d]} != 1")
            to_drop.append(d)
    return da.squeeze(to_drop, drop=True) if to_drop else da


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
        mf_kw: dict[str, Any] = {"combine": "by_coords", "mask_and_scale": mask_and_scale}
        if all(q.is_dir() or q.suffix == ".zarr" for q in paths):
            mf_kw.update(engine="zarr", consolidated=False)
        return xr.open_mfdataset([str(q) for q in paths], **mf_kw), paths
    p = paths[0]
    ds = (
        xr.open_zarr(p, consolidated=False, mask_and_scale=mask_and_scale)
        if (p.is_dir() or p.suffix == ".zarr")
        else xr.open_dataset(p, mask_and_scale=mask_and_scale)
    )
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
                data.to_numpy(dtype=np.float64),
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

        resolved_time_dim = resolve_time_dim(da, time_dim)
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
            isel_dict={d: slice(0, n) for d, n in zip(spatial_dims, spatial_shape)},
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


def resolve_working_dtype(da: xr.DataArray, working_dtype: str = "auto") -> np.dtype:
    """Choose compact float32 tile buffers for float32/packed-int16 inputs, or float64 otherwise."""
    if working_dtype == "float32":
        return np.dtype(np.float32)
    if working_dtype == "float64":
        return np.dtype(np.float64)
    if working_dtype != "auto":
        raise ValueError(f"working_dtype must be 'auto', 'float32', or 'float64', got '{working_dtype}'")
    compact = (np.dtype(np.float32), np.dtype(np.float16), np.dtype(np.int16), np.dtype(np.uint16))
    dt = np.dtype(da.dtype)
    if dt in compact:
        return np.dtype(np.float32)
    # Check raw on-disk CF encoding dtype (mask_and_scale upcasts int16+float64 scale_factor to float64)
    enc_dt = da.encoding.get("dtype")
    if enc_dt is not None and np.dtype(enc_dt) in compact:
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
    moving_n_years: int = 0,
    year_len: int = 366,
    input_itemsize: int = 8,
    clim_itemsize: int = 8,
    intensity_itemsize: int = 8,
    n_intensity_arrays: int = 1,
    extra_curves_count: int = 0,
    n_input_time: int | None = None,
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


def _load_tile_2d(
    da: xr.DataArray,
    tile: SpatialTile,
    time_dim: str,
    time_slice: slice | np.ndarray | None,
    dtype: np.dtype | type,
    mask: Any | None,
    *,
    time_first: bool,
) -> np.ndarray:
    """Read one spatial tile as C-contiguous ``(n_time, n_pixels)`` or ``(n_pixels, n_time)``."""
    spatial_dims = tuple(d for d in da.dims if d != time_dim)
    sel: dict[str, Any] = dict(tile.isel_dict)
    if time_slice is not None:
        sel[time_dim] = time_slice
    sub = da.isel(sel)
    n_time = int(sub.sizes[time_dim])
    out_shape = (n_time, tile.n_pixels) if time_first else (tile.n_pixels, n_time)

    m_flat: np.ndarray | None = None
    is_lazy_mask = mask is not None and hasattr(mask, "eval_tile_non_data")
    if is_lazy_mask:
        m_flat = mask.eval_tile_non_data(tile, spatial_dims, time_dim, time_slice, n_time, time_first=time_first)
        if m_flat is not None and not np.any(m_flat):
            return np.full(out_shape, np.nan, dtype=dtype)
        if mask.has_data_rules and not mask.reuse_primary_data:
            m_sep = mask.eval_tile_separate_data(
                tile, spatial_dims, time_dim, time_slice, n_time, time_first=time_first
            )
            m_flat = mask._combine_flat_masks(m_flat, m_sep, time_first=time_first)
            if not np.any(m_flat):
                return np.full(out_shape, np.nan, dtype=dtype)
    elif mask is not None:
        m_flat = _extract_tile_mask(mask, tile, spatial_dims, time_dim, time_slice, n_time, time_first=time_first)
        if not np.any(m_flat):
            return np.full(out_shape, np.nan, dtype=dtype)

    raw_arr = np.asarray(sub.values)
    target_axis = 0 if time_first else -1
    raw_2d = np.moveaxis(raw_arr, sub.dims.index(time_dim), target_axis).reshape(out_shape)
    if is_lazy_mask and mask.reuse_primary_data:
        m_data = mask.eval_data_rules_on_pixels_x_time(raw_2d)
        m_flat = mask._combine_flat_masks(m_flat, m_data, time_first=time_first)

    out = np.ascontiguousarray(raw_2d, dtype=dtype)
    if m_flat is not None and not np.all(m_flat):
        if (not out.flags.writeable) or (da._in_memory and np.shares_memory(out, da.values)):
            out = out.copy()
        if m_flat.ndim == 1:
            if time_first:
                out[:, ~m_flat] = np.nan
            else:
                out[~m_flat, :] = np.nan
        else:
            out[~m_flat] = np.nan
    return out


def load_tile_as_pixels_x_time(
    da: xr.DataArray,
    tile: SpatialTile,
    time_dim: str,
    time_slice: slice | np.ndarray | None = None,
    dtype: np.dtype | type = np.float64,
    mask: Any | None = None,
    spool: TileSpoolStore | None = None,
) -> np.ndarray:
    """Read one rectangular spatial tile and return C-contiguous ``(n_pixels, n_time)``."""
    if spool is not None:
        return spool.read_tile(tile, time_slice, dtype=dtype)
    return _load_tile_2d(da, tile, time_dim, time_slice, dtype, mask, time_first=False)


# ============================================================================
# Single-pass sequential time-batched pre-read (Level 1) & transpose spool (Level 2)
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
    extra = max(raw_itemsize, tile_itemsize) + tile_itemsize + 4 if time_first else max(raw_itemsize, tile_itemsize) * 2 + tile_itemsize + 4
    bytes_per_step = max(1, total_pixels * extra)
    cap = 2048 if time_first else 512
    return max(1, min(cap, n_time, batch_budget // bytes_per_step))


def _full_spatial_tile(opened: OpenedInput) -> SpatialTile:
    total_pixels = int(math.prod(opened.spatial_shape)) if opened.spatial_shape else 1
    return SpatialTile(
        isel_dict={d: slice(0, n) for d, n in zip(opened.spatial_dims, opened.spatial_shape)},
        flat_start=0,
        flat_end=total_pixels,
        tile_shape=opened.spatial_shape,
    )


def preread_time_batched(
    opened: OpenedInput,
    tile_dtype: np.dtype,
    mem_bytes: int,
) -> int:
    """Read ``opened.da`` once in sequential time batches into a time-last RAM array, baking in ``opened.mask``."""
    # shortcut: always reads full 0..n_time so slice indices (det_slice/clim_slice/fit_mask) stay unchanged
    dt = np.dtype(tile_dtype)
    n_time = int(opened.da.sizes[opened.time_dim])
    total_pixels = int(math.prod(opened.spatial_shape)) if opened.spatial_shape else 1
    arr_mem = np.empty((total_pixels, n_time), dtype=dt)
    full_tile = _full_spatial_tile(opened)

    remaining = max(mem_bytes - int(arr_mem.nbytes), 8 * 1024**2)
    batch_budget = min(512 * 1024**2, max(8 * 1024**2, int(remaining * 0.20)))
    batch_steps = _compute_time_batch_steps(
        total_pixels, n_time, np.dtype(opened.da.dtype).itemsize, dt.itemsize, batch_budget
    )
    for t0 in range(0, n_time, batch_steps):
        t1 = min(n_time, t0 + batch_steps)
        arr_mem[:, t0:t1] = load_tile_as_pixels_x_time(
            opened.da, full_tile, opened.time_dim, slice(t0, t1), dtype=dt, mask=opened.mask
        )

    new_dims = (*opened.spatial_dims, opened.time_dim)
    coords = {k: v for k, v in opened.da.coords.items() if set(v.dims).issubset(set(new_dims))}
    opened.da = xr.DataArray(
        arr_mem.reshape((*opened.spatial_shape, n_time)),
        dims=new_dims,
        coords=coords,
        name=opened.da.name,
        attrs=opened.da.attrs,
    )
    opened.mask = None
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


def _max_open_spool_handles() -> int:
    try:
        import resource

        soft, _ = resource.getrlimit(resource.RLIMIT_NOFILE)
        if soft > 0:
            return max(16, min(512, int(soft) // 2))
    except Exception:
        pass
    return 256


_NETWORK_FS_TYPES: frozenset[str] = frozenset({
    "nfs", "nfs4", "lustre", "gpfs", "cifs", "smb3", "smbfs",
    "fuse.sshfs", "ceph", "glusterfs", "beegfs", "panfs", "wekafs", "afs", "ocfs2",
})


def _unescape_proc_mount_path(raw: str) -> str:
    return (
        raw.replace("\\040", " ")
        .replace("\\011", "\t")
        .replace("\\012", "\n")
        .replace("\\134", "\\")
    )


def filesystem_type_for_path(path: Path, *, mounts_file: Path = Path("/proc/mounts")) -> str | None:
    """Return the Linux mount filesystem type for ``path`` via ``/proc/mounts``, or ``None`` if unavailable."""
    if not mounts_file.is_file():
        return None
    probe = path
    while not probe.exists() and probe != probe.parent:
        probe = probe.parent
    try:
        resolved = str(probe.resolve())
    except OSError:
        resolved = str(probe)
    best_len = -1
    best_fs: str | None = None
    try:
        with open(mounts_file, "r", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                parts = line.split()
                if len(parts) < 3:
                    continue
                mp = _unescape_proc_mount_path(parts[1])
                if resolved == mp or (mp == "/" and resolved.startswith("/")) or resolved.startswith(mp.rstrip("/") + "/"):
                    # Later entries at the same mountpoint overmount earlier ones (e.g. autofs -> nfs4).
                    if len(mp) >= best_len:
                        best_len = len(mp)
                        best_fs = parts[2].lower()
    except OSError:
        return None
    return best_fs


def is_network_filesystem(path: Path) -> tuple[bool, str | None]:
    """Return ``(is_network, fs_type)`` for ``path`` (best-effort; returns ``(False, None)`` outside Linux)."""
    fs = filesystem_type_for_path(path)
    return (fs in _NETWORK_FS_TYPES if fs is not None else False), fs


def _safe_spool_space_ok(root: Path, expected_bytes: int) -> bool:
    try:
        probe = root
        while not probe.exists() and probe != probe.parent:
            probe = probe.parent
        if not os.access(probe, os.W_OK):
            return False
        ok, _, _ = check_spool_disk_space(root, expected_bytes)
        return ok
    except OSError:
        return False


def resolve_spool_root(
    spool_dir: str | Path | None,
    out_path: Path | None,
    expected_bytes: int,
) -> tuple[Path, bool, str | None]:
    """Choose the fastest spool directory with sufficient space, preferring local temp over network mounts."""
    if spool_dir is not None:
        p = Path(spool_dir)
        is_net, fs = is_network_filesystem(p)
        return p, is_net, fs

    tmp: Path | None
    try:
        tmp = Path(tempfile.gettempdir())
    except OSError:
        tmp = None

    if tmp is not None:
        tmp_ok = _safe_spool_space_ok(tmp, expected_bytes)
        tmp_net, tmp_fs = is_network_filesystem(tmp)
        if tmp_ok and not tmp_net:
            return tmp, False, tmp_fs
    else:
        tmp_ok, tmp_net, tmp_fs = False, False, None

    if out_path is not None:
        op = Path(out_path).parent
        op_ok = _safe_spool_space_ok(op, expected_bytes)
        op_net, op_fs = is_network_filesystem(op)
        if op_ok and (not op_net or not tmp_ok):
            return op, op_net, op_fs
        if tmp is None:
            return op, op_net, op_fs

    if tmp is None:
        raise FileNotFoundError("No usable temporary directory found for spool_dir.")
    return tmp, tmp_net, tmp_fs


_FALLOCATE_SAFE_FS: frozenset[str] = frozenset({"ext4", "xfs", "btrfs", "tmpfs", "f2fs"})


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
    ) -> None:
        # shortcut: spools full 0..n_time so slice indices (det_slice/clim_slice/fit_mask) stay unchanged
        self._dtype = np.dtype(tile_dtype)
        self._n_time = int(opened.da.sizes[opened.time_dim])
        self._tile_paths: dict[int, tuple[Path, int]] = {}
        self._strips: list[tuple[int, int, Path]] = []
        # Retain at most one partially consumed strip across consecutive sub-tiles to prevent read amplification.
        self._cached_strip: tuple[Path, tuple[int, int, int] | None, np.ndarray] | None = None
        spool_root.mkdir(parents=True, exist_ok=True)
        self._dir: Path | None = Path(tempfile.mkdtemp(prefix=".mx_spool_", dir=str(spool_root)))

        total_pixels = int(math.prod(opened.spatial_shape)) if opened.spatial_shape else 1
        full_tile = _full_spatial_tile(opened)
        batch_budget = min(2 * 1024**3, max(8 * 1024**2, int(mem_bytes * 0.25)))
        batch_steps = _compute_time_batch_steps(
            total_pixels, self._n_time, np.dtype(opened.da.dtype).itemsize, self._dtype.itemsize, batch_budget,
            time_first=True,
        )

        keep_open = len(tiles) <= _max_open_spool_handles()
        # Gate posix_fallocate on local filesystems with native fallocate(2) to avoid glibc zero-fill emulation on NFS/FUSE.
        can_fallocate = hasattr(os, "posix_fallocate") and (
            filesystem_type_for_path(spool_root) in _FALLOCATE_SAFE_FS
        )
        # Bound aggregate Python write buffers across open strip handles to <= mem_bytes / 16 (64 KiB..4 MiB each).
        buf_bytes = min(4 * 1024**2, max(64 * 1024, (mem_bytes // 16) // max(1, len(tiles))))
        handles: list[Any] = []
        total_bytes = total_pixels * self._n_time * self._dtype.itemsize
        t_start = time_mod.perf_counter()
        last_log = t_start
        try:
            for idx, tile in enumerate(tiles):
                p = self._dir / f"tile_{idx:05d}.bin"
                self._tile_paths[tile.flat_start] = (p, tile.n_pixels)
                self._strips.append((tile.flat_start, tile.flat_end, p))
                if keep_open:
                    fh = open(p, "wb", buffering=buf_bytes)
                    handles.append(fh)
                    if can_fallocate:
                        strip_bytes = tile.n_pixels * self._n_time * self._dtype.itemsize
                        if strip_bytes > 0:
                            try:
                                os.posix_fallocate(fh.fileno(), 0, strip_bytes)
                            except (OSError, AttributeError, ValueError):
                                pass

            for t0 in range(0, self._n_time, batch_steps):
                t1 = min(self._n_time, t0 + batch_steps)
                batch_t_px = _load_tile_2d(
                    opened.da, full_tile, opened.time_dim, slice(t0, t1), self._dtype, opened.mask, time_first=True
                )
                for idx, tile in enumerate(tiles):
                    # Already time-major (dt, n_pixels); slice strip contiguously without transposing.
                    chunk = np.ascontiguousarray(batch_t_px[:, tile.flat_start : tile.flat_end], dtype=self._dtype)
                    if keep_open:
                        handles[idx].write(memoryview(chunk))
                    else:
                        with open(self._tile_paths[tile.flat_start][0], "ab") as fh:
                            fh.write(memoryview(chunk))
                del batch_t_px
                if progress_cb is not None:
                    now = time_mod.perf_counter()
                    if t0 == 0 or t1 == self._n_time or (now - last_log) >= 5.0:
                        elapsed = max(now - t_start, 1e-6)
                        written_b = total_pixels * t1 * self._dtype.itemsize
                        frac = t1 / max(1, self._n_time)
                        eta = (elapsed / frac) * (1.0 - frac) if t1 < self._n_time else 0.0
                        progress_cb(
                            f"[marine_extremes] spool {t1}/{self._n_time} ({100.0 * frac:.1f}%) "
                            f"written={written_b / (1024**3):.2f}/{total_bytes / (1024**3):.2f} GiB "
                            f"rate={written_b / (1024**2) / elapsed:.1f} MiB/s eta={eta:.1f}s"
                        )
                        last_log = now

            for fh in handles:
                fh.close()
            handles.clear()
        except BaseException:
            for fh in handles:
                try:
                    fh.close()
                except Exception:
                    pass
            handles.clear()
            self.close()
            raise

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
        entry = self._tile_paths.get(tile.flat_start)
        if entry is not None and entry[1] == tile.n_pixels:
            raw = self._read_strip(entry[0], entry[1], time_slice)
            if use_rust and raw.flags.c_contiguous:
                out = np.empty((tile.n_pixels, raw.shape[0]), dtype=out_dtype)
                _core.transpose_into(raw, out, 0, 0, tile.n_pixels)
                return out
            return np.ascontiguousarray(raw.T, dtype=out_dtype)
        # Preallocate (n_pixels, n_t) once and transpose each strip directly into place (1x tile RAM + 1 strip).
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
            if (
                slice_key is not False
                and self._cached_strip is not None
                and self._cached_strip[0] == path
                and self._cached_strip[1] == slice_key
            ):
                strip = self._cached_strip[2]
            else:
                self._cached_strip = None
                strip = self._read_strip(path, s_end - s_start, time_slice)
            if use_rust and strip.flags.c_contiguous:
                _core.transpose_into(strip, out, lo - tile.flat_start, lo - s_start, hi - s_start)
            else:
                out[lo - tile.flat_start : hi - tile.flat_start, :] = strip[:, lo - s_start : hi - s_start].T
            if slice_key is not False and hi < s_end:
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
        source_paths: Sequence[Path] = (),
    ) -> None:
        self.da = da_meta
        self.time_dim = time_dim
        self.spatial_dims = spatial_dims
        self.spatial_shape = spatial_shape
        self.spatial_coords = spatial_coords
        self.tile_dtype = np.dtype(tile_dtype)
        self.spool: TileSpoolStore | None = spool
        self.n_bytes = int(n_bytes)
        self.preread_sec = float(preread_sec)
        self.source_paths: tuple[Path, ...] = tuple(Path(p) for p in source_paths)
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
        )

    def close(self) -> None:
        if self.spool is not None:
            self.spool = None
            self._finalizer()

    def __enter__(self) -> "SpoolHandle":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def __repr__(self) -> str:
        state = "closed" if self.closed else "open"
        return (
            f"SpoolHandle(shape={self.da.shape}, dtype={self.tile_dtype}, "
            f"size_mib={self.n_bytes / (1024**2):.1f}, state={state})"
        )


def check_spool_disk_space(spool_root: Path, expected_bytes: int) -> tuple[bool, int, int]:
    """Return ``(ok, required_bytes, free_bytes)`` checking ``free >= 1.15 * expected_bytes``."""
    probe = spool_root
    while not probe.exists() and probe != probe.parent:
        probe = probe.parent
    free_bytes = int(shutil.disk_usage(probe).free)
    required_bytes = int(math.ceil(expected_bytes * 1.15))
    return free_bytes >= required_bytes, required_bytes, free_bytes
