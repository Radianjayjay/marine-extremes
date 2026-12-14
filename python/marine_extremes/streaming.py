"""Memory-bounded spatial/depth tiling and multi-file lazy input normalization."""

from __future__ import annotations

import glob as glob_mod
import itertools
import json
import math
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
import xarray as xr

from marine_extremes import _core, geography
from marine_extremes.cf import LAT_DIM_NAMES, LON_DIM_NAMES, resolve_time_dim, select_dataset_var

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
    for field in ("clim_data", "seas", "thresh_high", "thresh_low", "threshold_high", "threshold_low", "climatology"):
        paths.extend(_collect_source_paths(getattr(baseline, field, None)))
    return paths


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
    region_mask: np.ndarray | None = None

    def spatial_selection(self) -> np.ndarray | None:
        """Keep spatial exclusions for an external baseline, never time-varying masks."""
        if self.mask is None or self.time_dim in self.mask.dims:
            return self.region_mask
        shape = dict(zip(self.spatial_dims, self.spatial_shape, strict=True))
        keep = xr.Variable(self.mask.dims, self.mask.values.copy()).set_dims(shape).values
        return keep if self.region_mask is None else keep & self.region_mask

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
    return_diagnostics: bool = False,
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
    return _load_tile_2d(
        opened.da, tile, opened.time_dim, time_slice, dtype, opened.mask,
        time_first=False, region_mask=opened.region_mask,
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
        arr_mem[:, t0:t1] = load_tile_as_pixels_x_time(opened, full_tile, slice(t0, t1), dtype=dt)

    new_dims = (*opened.spatial_dims, opened.time_dim)
    coords = {k: v for k, v in opened.da.coords.items() if set(v.dims).issubset(set(new_dims))}
    opened.da = xr.DataArray(
        arr_mem.reshape((*opened.spatial_shape, n_time)),
        dims=new_dims,
        coords=coords,
        name=opened.da.name,
        attrs=opened.da.attrs,
    )
    opened.mask = opened.region_mask = None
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


def _lazy_origin(da: xr.DataArray) -> tuple[Path, Any, list] | None:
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
        if type(leaf).__name__ not in ("_ElementwiseFunctionArray", "NativeEndiannessArray", "BoolTypeArray"):
            break
        leaf = leaf.array
    if type(leaf).__name__ == "ZarrArrayWrapper":
        array = leaf.get_array()
        root = getattr(array.store, "root", None) or getattr(array.store, "path", None)
        if root is not None:
            return Path(root), array.path, keys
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
        sources = [obj.encoding.get("source")] + [v.encoding.get("source") for v in obj.data_vars.values()]
        return [Path(s) for s in sources if s]
    if isinstance(obj, xr.DataArray):
        source = obj.encoding.get("source")
        found = [Path(source)] if source and not (lazy_only and obj.variable._in_memory) else []
        if not found and not obj.variable._in_memory and obj.chunks is None:
            origin = _lazy_origin(obj)
            if origin is not None:
                found.append(origin[0])
        spec = get_lazy_mask_spec(obj)
        if spec is not None:
            found.extend(_collect_source_paths(spec, lazy_only=lazy_only))
        return found
    return []


def _apply_region(opened: OpenedInput, region: dict[str, list[float]], mask: Any) -> Any:
    """Crop dimension axes first, then mask individual geographic cells on the cropped grid."""
    from marine_extremes.masking import slice_mask_for_region

    axes, bounds = split_region(region, geography.geographic_variables(opened.da, opened.spatial_dims))
    if axes:
        opened.da = slice_region(opened.da, axes, time_dim=opened.time_dim)
        if mask is not None:
            targets = {k: str(resolve_region_dim(opened.da, k, time_dim=opened.time_dim)) for k in axes}
            mask = slice_mask_for_region(mask, axes, opened.da, opened.time_dim, targets)
        opened.spatial_shape = tuple(int(opened.da.sizes[d]) for d in opened.spatial_dims)
        opened.spatial_coords = {d: np.asarray(opened.da[d].values) for d in opened.spatial_dims}
    if bounds:
        geo = geography.geographic_coords(opened.da, opened.spatial_dims)
        opened.region_mask = geography.region_mask(geo, bounds, opened.spatial_dims, opened.spatial_shape)
    return mask
