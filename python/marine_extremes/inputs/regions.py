"""Region aliases, bounds and slicing helpers."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np
import xarray as xr

from marine_extremes import geography
from marine_extremes.cf import LAT_DIM_NAMES, LON_DIM_NAMES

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
