"""Spatial/depth tiling, tile slicing and masked tile reads."""

from __future__ import annotations

import itertools
import math
from collections.abc import Iterator
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
import xarray as xr

from marine_extremes import _core
from marine_extremes.inputs.cf_packed import _COMPACT_DTYPES

if TYPE_CHECKING:  # ``streaming`` imports this module, so the reference stays annotation-only
    from marine_extremes.streaming import OpenedInput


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
        from marine_extremes import streaming

        yield from streaming.iter_spatial_tiles(spatial_dims, spatial_shape, max_tile_pixels)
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

def resolve_working_dtype(da: xr.DataArray, working_dtype: str = "float32") -> np.dtype:
    """Use single precision by default. Pass float64 for lossless double precision or auto for input-dependent buffering."""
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
    from marine_extremes import streaming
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
            arr_mem[:, t0:t1] = streaming.load_tile_as_pixels_x_time(opened, read_tile, slice(t0, t1), dtype=dt)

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
