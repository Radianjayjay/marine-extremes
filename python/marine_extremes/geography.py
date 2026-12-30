"""Paired geographic coordinates for curvilinear and unstructured grids."""

from __future__ import annotations

import base64
import json
import math
import zlib
from typing import Any

import numpy as np
import xarray as xr

from marine_extremes.cf import LAT_DIM_NAMES, LON_DIM_NAMES

# ---------------------------------------------------------------------------
# Coordinate roles (G01): CF longitude recognition shared by every entry point
# ---------------------------------------------------------------------------

LONGITUDE_COORD_NAMES: frozenset[str] = LON_DIM_NAMES | frozenset({"xt_ocean", "x_ocean", "xu_ocean"})
LATITUDE_COORD_NAMES: frozenset[str] = LAT_DIM_NAMES | frozenset({"yt_ocean", "y_ocean", "yu_ocean"})

#: CF attribute keys carried from the source grid into event-table/catalog metadata.
COORD_ROLE_ATTRS: tuple[str, ...] = ("standard_name", "units", "axis")

#: Arrow field-metadata key holding the JSON-encoded coordinate role of a spatial column.
COORD_ROLE_FIELD_KEY = b"mx_coord_role"

#: Catalog-attribute key holding the JSON-encoded ``{dim: role attrs}`` mapping.
COORD_ROLES_ATTR = "_coord_roles"

_EPS = 1e-9


def is_longitude_name(name: Any) -> bool:
    """Recognize conventional longitude axis names (lon/longitude/nav_lon/xt_ocean/...)."""
    return str(name).strip().lower() in LONGITUDE_COORD_NAMES


def is_latitude_name(name: Any) -> bool:
    return str(name).strip().lower() in LATITUDE_COORD_NAMES


def coord_attrs_are_longitude(attrs: Any) -> bool:
    """True when CF metadata (not the name) marks a coordinate as longitude."""
    if not attrs:
        return False
    get = attrs.get if hasattr(attrs, "get") else (lambda k, d=None: d)
    if str(get("standard_name", "") or "").strip().lower() == "longitude":
        return True
    units = str(get("units", "")).strip().lower().replace("_", "")
    return units in {"degreeeast", "degreeseast", "degreee", "degreese"} or (
        str(get("axis", "")).strip().upper() == "X" and units in {"degree", "degrees"}
    )


def coord_attrs_are_latitude(attrs: Any) -> bool:
    if not attrs:
        return False
    get = attrs.get if hasattr(attrs, "get") else (lambda k, d=None: d)
    if str(get("standard_name", "") or "").strip().lower() == "latitude":
        return True
    units = str(get("units", "")).strip().lower().replace("_", "")
    return units in {"degreenorth", "degreesnorth", "degreen", "degreesn"} or (
        str(get("axis", "")).strip().upper() == "Y" and units in {"degree", "degrees"}
    )


def coord_role(dim: Any, attrs: Any = None) -> dict[str, str]:
    """Build the persisted role record for one dimension: ``{"role": ..., <CF attrs>}``."""
    out: dict[str, str] = {}
    if is_longitude_name(dim) or coord_attrs_are_longitude(attrs):
        out["role"] = "longitude"
    elif is_latitude_name(dim) or coord_attrs_are_latitude(attrs):
        out["role"] = "latitude"
    if attrs:
        get = attrs.get if hasattr(attrs, "get") else (lambda k, d=None: d)
        for key in COORD_ROLE_ATTRS:
            value = get(key, None)
            if isinstance(value, str) and value.strip():
                out[key] = value.strip()
    return out


def coord_roles_from_da(da: Any, dims: Any) -> dict[str, dict[str, str]]:
    """Collect coordinate roles for ``dims`` from an xarray object."""
    roles: dict[str, dict[str, str]] = {}
    for dim in dims:
        attrs = da.coords[dim].attrs if dim in getattr(da, "coords", {}) else {}
        role = coord_role(dim, attrs)
        if role:
            roles[dim] = role
    return roles


def role_is_longitude(role: Any) -> bool:
    return bool(role) and str(role.get("role", "")).lower() == "longitude"


# --- persistence helpers ---

def pack_coord_roles(roles: Any) -> dict[str, Any]:
    if not roles:
        return {}
    return {COORD_ROLES_ATTR: json.dumps({str(k): dict(v) for k, v in roles.items()}, sort_keys=True)}


def unpack_coord_roles(payload: Any) -> dict[str, dict[str, str]]:
    if not payload:
        return {}
    if isinstance(payload, (bytes, bytearray)):
        payload = payload.decode("utf-8")
    if isinstance(payload, str):
        try:
            payload = json.loads(payload)
        except ValueError:
            return {}
    if not isinstance(payload, dict):
        return {}
    return {str(k): {str(a): str(b) for a, b in v.items()} for k, v in payload.items() if isinstance(v, dict)}


def role_field_metadata(role: Any) -> dict[bytes, bytes] | None:
    """Arrow field metadata carrying one coordinate role."""
    if not role:
        return None
    return {COORD_ROLE_FIELD_KEY: json.dumps(dict(role), sort_keys=True).encode("utf-8")}


def roles_from_schema(schema: Any, dim_columns: Any) -> dict[str, dict[str, str]]:
    """Read coordinate roles back from Arrow field metadata.

    ``dim_columns`` maps a dimension name to the event column holding its coordinate values.
    """
    out: dict[str, dict[str, str]] = {}
    if schema is None:
        return out
    for dim, column in (dim_columns or {}).items():
        try:
            field = schema.field(column)
        except (KeyError, IndexError, TypeError):
            continue
        meta = field.metadata or {}
        raw = meta.get(COORD_ROLE_FIELD_KEY)
        if raw is None:
            continue
        try:
            role = json.loads(raw.decode("utf-8") if isinstance(raw, (bytes, bytearray)) else str(raw))
        except ValueError:
            continue
        if isinstance(role, dict) and role:
            out[dim] = {str(a): str(b) for a, b in role.items()}
    return out


# ---------------------------------------------------------------------------
# Directional cyclic longitude semantics (G01)
# ---------------------------------------------------------------------------

def cyclic_lon_span(lo: float, hi: float) -> float:
    """Angular width of the directional interval ``[lo, hi]`` going east from ``lo``."""
    if hi < lo:
        return float((hi - lo) % 360.0)
    return float(hi - lo)


def cyclic_lon_selection(values: Any, lo: float, hi: float) -> tuple[np.ndarray, bool]:
    """Indices of ``values`` inside the directional cyclic interval ``[lo, hi]``.

    Endpoints are inclusive and periodic, so ``[170, 180]`` also selects ``-180`` and
    ``[350, 360]`` also selects ``0``. A full circle keeps every point in source order;
    selections crossing a seam are returned east-first from ``lo``.
    """
    vals = np.asarray(values, dtype=np.float64)
    span = cyclic_lon_span(float(lo), float(hi))
    if span >= 360.0 - _EPS:
        return np.arange(vals.size, dtype=np.int64), False
    with np.errstate(invalid="ignore"):
        delta = (vals - float(lo)) % 360.0
        mask = np.isfinite(delta) & (delta <= span + _EPS)
        if span <= _EPS:
            mask |= np.isfinite(delta) & (delta >= 360.0 - _EPS)
    idx = np.flatnonzero(mask)
    # A descending contiguous interval keeps positional thresholds in source order.
    wrap = bool(hi < lo or np.any(np.diff(idx) > 1) or np.any(np.abs(np.diff(vals[idx])) > 180.0))
    if wrap and idx.size > 1:
        idx = idx[np.argsort(delta[idx], kind="stable")]
    return idx.astype(np.int64, copy=False), wrap


def cyclic_angle_distance(values: Any, target: float) -> np.ndarray:
    """Shortest angular distance in degrees between ``values`` and ``target``."""
    vals = np.asarray(values, dtype=np.float64)
    with np.errstate(invalid="ignore"):
        return np.abs((vals - float(target) + 180.0) % 360.0 - 180.0)


def geographic_variables(da, dims):
    """Normalize auxiliary coordinates, leaving ordinary dimension axes alone."""
    if not dims:
        return {}
    out = {}
    for key, aliases, standard in (("lat", LAT_DIM_NAMES, "latitude"), ("lon", LON_DIM_NAMES, "longitude")):
        for name, coord in da.coords.items():
            if name in dims or coord.ndim not in (1, 2) or not set(coord.dims).issubset(dims):
                continue
            if (
                str(name).lower() in aliases
                or coord.attrs.get("standard_name") == standard
                or (key == "lat" and coord_attrs_are_latitude(coord.attrs))
                or (key == "lon" and coord_attrs_are_longitude(coord.attrs))
            ):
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


class _GeographicCoords(dict):
    """Carry dimension roles alongside optional auxiliary variables into output metadata."""

    def __init__(self, da, dims):
        super().__init__()
        self.roles = coord_roles_from_da(da, dims)
        variables = geographic_variables(da, dims)
        if variables:
            lat, lon = variables["lat"], variables["lon"]
            self.update(_pair(lat.dims, np.asarray(lat.values, dtype=np.float64), np.asarray(lon.values, dtype=np.float64)))


def geographic_coords(da, dims):
    return _GeographicCoords(da, dims)


def region_mask(geo, bounds, dims, shape):
    """Test cell centers against inclusive bounds, going east from the western longitude."""
    if not bounds:
        return None
    y, x = geo["lat"].values, geo["lon"].values
    keep = np.isfinite(x) & (np.abs(y) <= 90)
    for key, (start, end) in bounds.items():
        if key in LAT_DIM_NAMES:
            keep &= (y >= min(start, end)) & (y <= max(start, end))
        else:
            # Directional cyclic inclusion going east from the western bound.
            selected, _ = cyclic_lon_selection(x.reshape(-1), float(start), float(end))
            lon_keep = np.zeros(x.size, dtype=bool)
            lon_keep[selected] = True
            keep &= lon_keep.reshape(x.shape)
    # Broadcast the horizontal mask over depth without copying a grid for each level.
    return xr.Variable(geo["lat"].dims, keep).set_dims(dict(zip(dims, shape, strict=True))).values


def pack(geo, dims):
    """Keep one copy per grid, including in event-only file metadata."""
    attrs = pack_coord_roles(getattr(geo, "roles", None))
    if not geo:
        return attrs
    raw = np.stack([geo["lat"].values, geo["lon"].values]).astype("<f8", copy=False).tobytes()
    payload = {"dims": list(dims), "data": base64.b64encode(zlib.compress(raw)).decode("ascii")}
    if geo["lat"].dims != tuple(dims):
        payload["axes"] = list(geo["lat"].dims)
    return {**attrs, "_geography": payload}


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
