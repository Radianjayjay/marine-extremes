"""CF packed-value decoding: decode policy, scale/offset application and netCDF open helpers."""

from __future__ import annotations

from functools import partial
from typing import Any

import numpy as np
import xarray as xr
from xarray.coding.variables import lazy_elemwise_func

try:
    from xarray.backends.netCDF4_ import NETCDF4_PYTHON_LOCK as _NETCDF_LOCK
except ImportError:  # pragma: no cover - xarray version dependent
    try:
        from xarray.backends.locks import HDF5_LOCK as _NETCDF_LOCK
    except ImportError:
        from threading import Lock

        _NETCDF_LOCK = Lock()


def _netcdf4_module() -> Any:
    """Resolve the optional netCDF4 reader through the ``streaming`` facade, where tests swap it."""
    from marine_extremes import streaming

    return streaming._netCDF4


_CF_MASK_ENCODING_KEYS = frozenset({"scale_factor", "add_offset", "_fillvalue", "missing_value", "_unsigned"})
_CF_RANGE_ATTR_KEYS = frozenset({"valid_min", "valid_max", "valid_range"})

def _promote_masked_dtype(dtype: np.dtype[Any]) -> np.dtype[Any]:
    if dtype.kind == "f":
        return dtype
    if dtype.kind == "c":
        return np.dtype(np.complex128 if dtype.itemsize >= 16 else np.complex64)
    if dtype.kind in "iub":
        return np.dtype(np.float64)
    return np.dtype(np.float64)

_COMPACT_DTYPES = tuple(map(np.dtype, (np.float32, np.float16, np.int16, np.uint16)))

DECODE_POLICY = "cf-packed-float64-v2"

def _packed_limits(attrs, dtype):
    """CF validity and missing-value attributes are in the packed numeric domain."""
    unsigned = str(attrs.get("_Unsigned", "")).lower()
    if dtype.kind == "i" and unsigned == "true":
        dtype = np.dtype(f"u{dtype.itemsize}")
    elif dtype.kind == "u" and unsigned == "false":
        dtype = np.dtype(f"i{dtype.itemsize}")

    def codes(name):
        values = np.asarray(attrs.get(name, [])).ravel()
        if unsigned in ("true", "false") and dtype.kind in "iu" and values.dtype.kind in "iu":
            values = values.astype(dtype)
        return values

    if "valid_range" in attrs:
        limits = codes("valid_range")
        if limits.size != 2:
            raise ValueError("CF valid_range must contain exactly two values.")
        lo, hi = limits[:1], limits[1:]
    else:
        lo = codes("valid_min") if "valid_min" in attrs else np.array([], dtype=dtype)
        hi = codes("valid_max") if "valid_max" in attrs else np.array([], dtype=dtype)
    return dtype, lo, hi, (*codes("_FillValue"), *codes("missing_value"))

def _decode_packed(values, *, attrs, dtype):
    packed, lo, hi, missing = _packed_limits(attrs, values.dtype)
    raw = np.asarray(values, dtype=packed)
    invalid = np.zeros(raw.shape, dtype=bool)
    for code in missing:
        invalid |= raw == code
    if lo.size:
        invalid |= raw < lo[0]
    if hi.size:
        invalid |= raw > hi[0]
    result = raw.astype(dtype)
    if invalid.any():
        result[invalid] = np.nan
    if "scale_factor" in attrs:
        result *= attrs["scale_factor"]
    if "add_offset" in attrs:
        result += attrs["add_offset"]
    return result

def _decode_netcdf(ds: xr.Dataset) -> xr.Dataset:
    """Decode scaled numeric slabs in float64, before rounding to any requested tile dtype."""
    decoded = xr.decode_cf(ds)
    for name, var in ds.variables.items():
        attrs = var.attrs
        scaled = "scale_factor" in attrs or "add_offset" in attrs
        if not (scaled or _CF_RANGE_ATTR_KEYS.intersection(attrs) or "_Unsigned" in attrs):
            continue
        out = decoded.variables[name]
        if out.dtype.kind not in "iuf":
            continue
        # Widen the packed values *before* multiplying by a float32 scale.
        # Casting xarray's decoded array afterwards cannot recover threshold ties.
        dtype = np.dtype(np.float64) if scaled else out.dtype
        if _CF_RANGE_ATTR_KEYS.intersection(attrs):
            dtype = _promote_masked_dtype(dtype)
        func = partial(_decode_packed, attrs=dict(attrs), dtype=dtype)
        data = lazy_elemwise_func(var._data, func=func, dtype=dtype)
        decoded[name] = xr.Variable(out.dims, data, attrs=out.attrs, encoding=out.encoding, fastpath=True)
    return decoded

def _open_netcdf(path, mask_and_scale=True):
    if not mask_and_scale:
        return xr.open_dataset(path, mask_and_scale=False)
    raw = xr.open_dataset(path, decode_cf=False)
    try:
        return _decode_netcdf(raw)
    except BaseException:
        raw.close()
        raise
