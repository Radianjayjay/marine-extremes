from __future__ import annotations

import warnings
from pathlib import Path

import netCDF4
import numpy as np


def _write_mf_grid(
    path: Path,
    raw_times,
    *,
    units: str = "days since 2000-01-01",
    calendar: str | None = "standard",
    values=None,
    var_name: str = "sst",
    lat=(0.0, 1.0),
    lon=(10.0, 11.0),
    time_dtype: str = "f8",
    scale_factor: float | None = None,
    add_offset: float | None = None,
    static_vars: dict | None = None,
) -> Path:
    """Write a compact 3-D NetCDF file with controllable raw CF time metadata."""
    raw = np.asarray(raw_times, dtype=np.float64)
    n_t, n_lat, n_lon = raw.size, len(lat), len(lon)
    data = np.ones((n_t, n_lat, n_lon), dtype=np.float64) if values is None else np.asarray(values, dtype=np.float64)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        with netCDF4.Dataset(path, "w") as nc:
            nc.createDimension("time", n_t)
            nc.createDimension("lat", n_lat)
            nc.createDimension("lon", n_lon)
            tv = nc.createVariable("time", time_dtype, ("time",))
            tv[:] = raw
            tv.units = units
            if calendar is not None:
                tv.calendar = calendar
            if scale_factor is not None:
                tv.scale_factor = scale_factor
            if add_offset is not None:
                tv.add_offset = add_offset
            lv = nc.createVariable("lat", "f8", ("lat",))
            lv[:] = np.asarray(lat, dtype=np.float64)
            lon_v = nc.createVariable("lon", "f8", ("lon",))
            lon_v[:] = np.asarray(lon, dtype=np.float64)
            dv = nc.createVariable(var_name, "f8", ("time", "lat", "lon"))
            dv[:] = data.reshape(n_t, n_lat, n_lon)
            for name, (dims, arr) in (static_vars or {}).items():
                np_arr = np.asarray(arr)
                for d in dims:
                    if d not in nc.dimensions:
                        nc.createDimension(d, int(np_arr.shape[list(dims).index(d)]))
                sv = nc.createVariable(name, "f8" if np_arr.dtype.kind == "f" else "i4", tuple(dims))
                sv[:] = np_arr
    return path


def _write_custom_mf_file(
    path: Path,
    times,
    values,
    *,
    time_dtype: str = "f8",
    time_units: str | None = "days since 2000-01-01",
    var_dtype: str = "f8",
    var_attrs: dict | None = None,
    extra_vars: dict[str, np.ndarray] | None = None,
) -> Path:
    t = np.asarray(times)
    arr = np.asarray(values, dtype=var_dtype)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        with netCDF4.Dataset(path, "w") as nc:
            nc.createDimension("time", len(t))
            nc.createDimension("lat", 2)
            nc.createDimension("lon", 2)
            tv = nc.createVariable("time", time_dtype, ("time",))
            tv[:] = t
            if time_units is not None:
                tv.units = time_units
            lv = nc.createVariable("lat", "f8", ("lat",))
            lv[:] = [0.0, 1.0]
            lonv = nc.createVariable("lon", "f8", ("lon",))
            lonv[:] = [0.0, 1.0]
            dv = nc.createVariable("sst", var_dtype, ("time", "lat", "lon"))
            dv[:] = arr.reshape(len(t), 2, 2)
            for key, val in (var_attrs or {}).items():
                setattr(dv, key, val)
            for name, extra in (extra_vars or {}).items():
                ev = nc.createVariable(name, extra.dtype, ("lat", "lon"))
                ev[:] = extra
    return path
