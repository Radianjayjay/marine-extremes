"""Paired geographic coordinates for curvilinear and unstructured grids."""

from __future__ import annotations

import base64
import json
import math
import zlib

import numpy as np
import xarray as xr

from marine_extremes.cf import LAT_DIM_NAMES, LON_DIM_NAMES


def geographic_variables(da, dims):
    """Normalize auxiliary coordinates, leaving ordinary dimension axes alone."""
    if not dims:
        return {}
    out = {}
    for key, aliases, standard in (("lat", LAT_DIM_NAMES, "latitude"), ("lon", LON_DIM_NAMES, "longitude")):
        for name, coord in da.coords.items():
            if name in dims or coord.ndim not in (1, 2) or not set(coord.dims).issubset(dims):
                continue
            if str(name).lower() in aliases or coord.attrs.get("standard_name") == standard:
                out[key] = coord.variable.transpose(*(d for d in dims if d in coord.dims))
                break
    return out if len(out) == 2 and out["lat"].dims == out["lon"].dims else {}


def named_coords(geo, dims):
    """Keep dimension indexes distinct from physical coordinates in xarray."""
    result = {}
    for name, variable in geo.items():
        while name in dims:
            name = "aux_" + name
        result[name] = variable
    return result


def _pair(axes, lat, lon):
    return {
        "lat": xr.Variable(axes, lat, attrs={"standard_name": "latitude", "units": "degrees_north"}),
        "lon": xr.Variable(axes, lon, attrs={"standard_name": "longitude", "units": "degrees_east"}),
    }


def geographic_coords(da, dims):
    variables = geographic_variables(da, dims)
    if not variables:
        return {}
    lat, lon = variables["lat"], variables["lon"]
    return _pair(lat.dims, np.asarray(lat.values, dtype=np.float64), np.asarray(lon.values, dtype=np.float64))


def region_mask(geo, bounds, dims, shape):
    """Test cell centers against inclusive bounds, going east from the western longitude."""
    if not bounds:
        return None
    y, x = geo["lat"].values, geo["lon"].values
    keep = np.isfinite(x) & (np.abs(y) <= 90)
    for key, (start, end) in bounds.items():
        if key in LAT_DIM_NAMES:
            keep &= (y >= min(start, end)) & (y <= max(start, end))
        elif end - start < 360:
            with np.errstate(invalid="ignore"):
                keep &= (x - start) % 360 <= (end - start) % 360
    # Broadcast the horizontal mask over depth without copying a grid for each level.
    return xr.Variable(geo["lat"].dims, keep).set_dims(dict(zip(dims, shape, strict=True))).values


def pack(geo, dims):
    """Keep one copy per grid, including in event-only file metadata."""
    if not geo:
        return {}
    raw = np.stack([geo["lat"].values, geo["lon"].values]).astype("<f8", copy=False).tobytes()
    payload = {"dims": list(dims), "data": base64.b64encode(zlib.compress(raw)).decode("ascii")}
    if geo["lat"].dims != tuple(dims):
        payload["axes"] = list(geo["lat"].dims)
    return {"_geography": payload}


def unpack(payload, dims, shape):
    if not payload:
        return {}
    if isinstance(payload, str):
        payload = json.loads(payload)
    axes = tuple(payload.get("axes", dims))
    if not axes or axes != tuple(d for d in dims if d in axes) or tuple(payload["dims"]) != tuple(dims):
        raise ValueError("Geographic coordinates do not match the grid")
    sizes = tuple(n for d, n in zip(dims, shape, strict=True) if d in axes)
    size = 16 * math.prod(sizes)
    decoder = zlib.decompressobj()
    raw = decoder.decompress(base64.b64decode(payload["data"]), size + 1)
    if len(raw) != size or not decoder.eof:
        raise ValueError("Geographic coordinates do not match the grid")
    pair = np.frombuffer(raw, dtype="<f8").reshape(2, *sizes)
    return _pair(axes, *pair)


def restore_coords(ds):
    """Expose the packed grid when replaying a saved climatology."""
    payload = ds.attrs.get("_geography")
    if not payload:
        return ds
    if isinstance(payload, str):
        payload = json.loads(payload)
    dims = tuple(payload["dims"])
    grid = unpack(payload, dims, tuple(ds.sizes[d] for d in dims))
    return ds.assign_coords(named_coords(grid, dims))


def merged_coords(ordered):
    parts = [i.metadata.get("_geography") for i in ordered]
    if not any(parts):
        return {}
    if not all(parts):
        raise ValueError("Missing geographic coordinates in a shard")
    ref = ordered[0]
    first = unpack(parts[0], ref.spatial_dims, ref.shard_spatial_shape)
    axes = first["lat"].dims
    if ref.outer_start is None or ref.spatial_dims[0] not in axes:
        if any(p != parts[0] for p in parts):
            raise ValueError("Mismatched geographic coordinates in shards")
        return first
    grids = [first]
    for info, payload in zip(ordered[1:], parts[1:], strict=True):
        grids.append(unpack(payload, info.spatial_dims, info.shard_spatial_shape))
    if any(g["lat"].dims != axes for g in grids):
        raise ValueError("Mismatched geographic coordinate axes in shards")
    return {k: xr.Variable.concat([g[k] for g in grids], dim=axes[0]) for k in first}


def locate(geo, lat, lon, method):
    """Minimize the haversine of angular distance, with row-major tie breaking."""
    if not np.isfinite(lon) or not -90 <= lat <= 90:
        raise ValueError("Expected a finite longitude and latitude in [-90, 90]")
    y, x = geo["lat"].values, geo["lon"].values
    valid = np.isfinite(x) & (np.abs(y) <= 90)
    with np.errstate(invalid="ignore"):
        dx = (x - lon + 180) % 360 - 180
        if method == "exact":
            matches = np.flatnonzero(valid & (y == lat) & (dx == 0))
            if not matches.size:
                raise KeyError("No exact geographic coordinate match")
            index = matches[0]
        else:
            if not valid.any():
                raise ValueError("No valid geographic coordinates")
            distance = np.sin(np.deg2rad(y - lat) / 2) ** 2 + (
                np.cos(np.deg2rad(y)) * np.cos(np.deg2rad(lat)) * np.sin(np.deg2rad(dx) / 2) ** 2
            )
            index = np.argmin(np.where(valid, distance, np.inf))
    return np.unravel_index(index, y.shape)
