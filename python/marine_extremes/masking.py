"""Explicit user-controlled masking helpers (boolean masks, auxiliary variables, value/range exclusion)."""

from __future__ import annotations

import datetime as dt
import math
import threading
import weakref
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import xarray as xr

from marine_extremes import _core, geography
from marine_extremes.calendar import _CF_TIME_UNITS_RE, format_year
from marine_extremes.cf import _COMMON_TIME_DIM_NAMES, resolve_time_dim
from marine_extremes.runtime import configure_runtime_threads, parse_memory_limit
from marine_extremes.streaming import (
    _REGION_ALIAS_GROUPS,
    OpenedInput,
    SpatialTile,
    _active_box,
    _matches_region_axis,
    _materialize_masked_array,
    _squeeze_singleton_dims,
    broadcast_tile_bool,
    detect_compressed_fullframe_netcdf,
    iter_spatial_tiles,
    resolve_region_dim,
    slice_da_to_tile,
    slice_region,
)

# ============================================================================
# Mask rules: parsing, validation and value predicates
# ============================================================================

def _as_numpy_or_da(obj: Any, name: str) -> xr.DataArray | np.ndarray:
    if isinstance(obj, (xr.DataArray, np.ndarray)):
        return obj
    raise TypeError(f"{name} must be an xarray.DataArray or numpy.ndarray, got {type(obj).__name__}.")

def _check_bool_array(obj: Any, name: str, *, invert_mask: bool = False) -> xr.DataArray | np.ndarray:
    arr = _as_numpy_or_da(obj, name)
    if np.dtype(arr.dtype) != np.dtype(bool):
        raise TypeError(
            f"{name} must have boolean dtype (True=keep, False=exclude), got dtype={arr.dtype!r}. "
            "Use mx.build_mask(...) to convert numeric values or auxiliary variables into a boolean mask."
        )
    if np.ma.isMaskedArray(arr):
        values = np.ma.getdata(arr)
        return (~values if invert_mask else values) & ~np.ma.getmaskarray(arr)
    return arr

def _unwrap_0d_ndarray(val: Any) -> Any:
    if isinstance(val, np.ndarray) and val.ndim == 0:
        return val.item()
    return val

def _check_finite_float(val: Any, name: str) -> float:
    val = _unwrap_0d_ndarray(val)
    if isinstance(val, (bool, np.bool_)):
        raise TypeError(f"{name} must be a finite number, got bool {val!r}.")
    out = float(val)
    if not math.isfinite(out):
        raise ValueError(f"{name} must be finite, got {val!r}.")
    return out

def _check_finite_number(val: Any, name: str) -> int | float:
    val = _unwrap_0d_ndarray(val)
    if isinstance(val, (bool, np.bool_)):
        raise TypeError(f"{name} must be a finite number, got bool {val!r}.")
    if isinstance(val, (int, np.integer)):
        return int(val)
    out = float(val)
    if not math.isfinite(out):
        raise ValueError(f"{name} must be finite, got {val!r}.")
    return out

def _normalize_range(rng: Any, name: str) -> tuple[float | None, float | None]:
    if not isinstance(rng, Sequence) or isinstance(rng, (str, bytes, bytearray)) or len(rng) != 2:
        raise ValueError(f"{name} must be a (low, high) 2-tuple, got {rng!r}.")
    lo = None if rng[0] is None else _check_finite_float(rng[0], f"{name}[0]")
    hi = None if rng[1] is None else _check_finite_float(rng[1], f"{name}[1]")
    if lo is None and hi is None:
        raise ValueError(f"{name} must specify at least one finite bound (low or high).")
    if lo is not None and hi is not None and lo > hi:
        raise ValueError(f"{name} lower bound {lo} exceeds upper bound {hi}.")
    return lo, hi

def _parse_inclusive(val: bool | str, name: str) -> tuple[bool, bool]:
    if isinstance(val, (bool, np.bool_)):
        b = bool(val)
        return (b, b)
    if isinstance(val, str):
        v = val.strip().lower()
        if v == "both":
            return (True, True)
        if v == "neither":
            return (False, False)
        if v == "left":
            return (True, False)
        if v == "right":
            return (False, True)
    raise ValueError(f"{name} must be bool or one of 'both', 'neither', 'left', 'right', got {val!r}.")

def _in_bounds(
    arr: Any,
    lo: float | None,
    hi: float | None,
    *,
    inc_lo: bool = True,
    inc_hi: bool = True,
) -> Any:
    dtype = np.dtype(arr.dtype)
    if np.issubdtype(dtype, np.integer):
        info = np.iinfo(dtype)
        if lo is None:
            lo_i = info.min
        else:
            lo_i = math.ceil(lo) if inc_lo else (math.floor(lo) + 1)
        if hi is None:
            hi_i = info.max
        else:
            hi_i = math.floor(hi) if inc_hi else (math.ceil(hi) - 1)
        if lo_i > hi_i or hi_i < info.min or lo_i > info.max:
            return _all_false_like(arr)
        lo_c = max(lo_i, info.min)
        hi_c = min(hi_i, info.max)
        lo_c_arr = (arr >= dtype.type(lo_c)) if lo_c > info.min else None
        hi_c_arr = (arr <= dtype.type(hi_c)) if hi_c < info.max else None
        if lo_c_arr is not None and hi_c_arr is not None:
            return lo_c_arr & hi_c_arr
        if lo_c_arr is not None:
            return lo_c_arr
        if hi_c_arr is not None:
            return hi_c_arr
        return ~_all_false_like(arr)

    lo_c = ((arr >= lo) if inc_lo else (arr > lo)) if lo is not None else None
    hi_c = ((arr <= hi) if inc_hi else (arr < hi)) if hi is not None else None
    if lo_c is not None and hi_c is not None:
        return lo_c & hi_c
    return lo_c if lo_c is not None else hi_c

def _normalize_values(values: float | Sequence[float] | np.ndarray, name: str) -> list[int | float]:
    if isinstance(values, np.ndarray):
        if values.ndim == 0:
            vals: list[Any] = [values.item()]
        elif values.ndim == 1:
            vals = values.tolist()
        else:
            raise ValueError(f"{name} array must be 0D or 1D, got {values.ndim}D.")
    elif isinstance(values, Sequence) and not isinstance(values, (str, bytes, bytearray)):
        vals = list(values)
    else:
        vals = [values]
    if not vals:
        raise ValueError(f"{name} sequence must not be empty.")
    return [_check_finite_number(raw_v, name) for raw_v in vals]

def _values_overlap(a: int | float, b: int | float, tol: float) -> bool:
    if isinstance(a, int) and isinstance(b, int):
        diff_int = abs(a - b)
        if tol == 0.0:
            return diff_int == 0
        two_tol = 2.0 * tol
        if math.isfinite(two_tol):
            return diff_int <= two_tol
        return (diff_int * 0.5) <= tol
    af, bf = float(a), float(b)
    two_tol = 2.0 * tol
    if math.isfinite(two_tol) and math.isfinite(af - bf):
        return abs(af - bf) <= two_tol
    return abs(af * 0.5 - bf * 0.5) <= tol

def _all_false_like(arr: Any) -> Any:
    if isinstance(arr, xr.DataArray):
        return xr.zeros_like(arr, dtype=bool)
    return np.zeros_like(arr, dtype=bool)

def _match_normalized_values(arr: Any, vals: Sequence[int | float], tol: float) -> Any:
    dtype = np.dtype(arr.dtype)
    matched: Any = None
    if np.issubdtype(dtype, np.integer):
        info = np.iinfo(dtype)
        for v in vals:
            if isinstance(v, int):
                step = 0 if tol == 0.0 else math.floor(tol)
                lo_i = v - step
                hi_i = v + step
            else:
                lo_f = v - tol
                hi_f = v + tol
                lo_i = info.min if (not math.isfinite(lo_f) and lo_f < 0.0) else math.ceil(lo_f)
                hi_i = info.max if (not math.isfinite(hi_f) and hi_f > 0.0) else math.floor(hi_f)
            if lo_i > hi_i or hi_i < info.min or lo_i > info.max:
                hit = _all_false_like(arr)
            else:
                lo_c = max(lo_i, info.min)
                hi_c = min(hi_i, info.max)
                if lo_c == hi_c:
                    hit = arr == dtype.type(lo_c)
                else:
                    hit = (arr >= dtype.type(lo_c)) & (arr <= dtype.type(hi_c))
            matched = hit if matched is None else (matched | hit)
        return matched

    if np.issubdtype(dtype, np.floating):
        fmax = float(np.finfo(dtype).max)
        for v in vals:
            vf = float(v)
            lo = vf - tol
            hi = vf + tol
            if lo > fmax or hi < -fmax:
                hit = _all_false_like(arr)
            else:
                lo_c = dtype.type(max(lo, -fmax))
                hi_c = dtype.type(min(hi, fmax))
                if lo_c == hi_c:
                    hit = arr == lo_c
                else:
                    hit = (arr >= lo_c) & (arr <= hi_c)
            matched = hit if matched is None else (matched | hit)
        return matched

    for v in vals:
        hit = np.abs(arr - float(v)) <= tol
        matched = hit if matched is None else (matched | hit)
    return matched

def _eval_aux_keep(
    aux: Any,
    *,
    lo_a: float | None,
    hi_a: float | None,
    inc_lo: bool,
    inc_hi: bool,
    na_vals: Sequence[int | float] | None,
    ex_vals: Sequence[int | float] | None,
    aux_nan_as_valid: bool,
    tol: float,
) -> Any:
    is_aux_na = np.isnan(aux)
    if na_vals is not None:
        is_aux_na = is_aux_na | _match_normalized_values(aux, na_vals, tol)
    valid_aux = np.isfinite(aux) & (~is_aux_na)
    if lo_a is not None or hi_a is not None:
        valid_aux = valid_aux & _in_bounds(aux, lo_a, hi_a, inc_lo=inc_lo, inc_hi=inc_hi)
    keep_aux = (is_aux_na | valid_aux) if aux_nan_as_valid else valid_aux
    if ex_vals is not None:
        keep_aux = keep_aux & (~_match_normalized_values(aux, ex_vals, tol))
    return keep_aux

def _eval_data_keep(
    data: Any,
    *,
    ex_vals: Sequence[int | float] | None,
    ex_range: tuple[float | None, float | None] | None,
    val_range: tuple[float | None, float | None] | None,
    tol: float,
) -> Any:
    is_nan_d = np.isnan(data)
    acc: Any = None
    if ex_vals is not None:
        c = ~((~is_nan_d) & _match_normalized_values(data, ex_vals, tol))
        acc = c if acc is None else (acc & c)
    if ex_range is not None:
        lo_e, hi_e = ex_range
        c = ~((~is_nan_d) & _in_bounds(data, lo_e, hi_e))
        acc = c if acc is None else (acc & c)
    if val_range is not None:
        lo_v, hi_v = val_range
        c = is_nan_d | (np.isfinite(data) & _in_bounds(data, lo_v, hi_v))
        acc = c if acc is None else (acc & c)
    assert acc is not None
    return acc

@dataclass(frozen=True)
class _MaskRules:
    """Validated, normalized exclusion rules: what to exclude, independent of how they are evaluated."""

    scope: Literal["step", "pixel"]
    align_time: Literal["exact", "date"]
    max_excluded_fraction: float
    tol: float
    time_dim: str | int | None
    invert_mask: bool
    mask: xr.DataArray | np.ndarray | None
    aux: xr.DataArray | np.ndarray | None
    aux_min: float | None
    aux_max: float | None
    inc_lo: bool
    inc_hi: bool
    aux_na_vals: list[int | float] | None
    aux_ex_vals: list[int | float] | None
    aux_nan_as_valid: bool | None
    data: xr.DataArray | np.ndarray | None
    exclude_values: list[int | float] | None
    exclude_range: tuple[float | None, float | None] | None
    valid_range: tuple[float | None, float | None] | None

    @property
    def needs_data(self) -> bool:
        """Whether primary data values take part in the rules."""
        return self.exclude_values is not None or self.exclude_range is not None or self.valid_range is not None


def _normalize_mask_rules(
    data: xr.DataArray | np.ndarray | None = None,
    *,
    mask: xr.DataArray | np.ndarray | None = None,
    invert_mask: bool = False,
    aux: xr.DataArray | np.ndarray | None = None,
    aux_max: float | None = None,
    aux_min: float | None = None,
    aux_inclusive: bool | Literal["both", "neither", "left", "right"] = True,
    aux_exclude_value: float | Sequence[float] | np.ndarray | None = None,
    aux_na_value: float | Sequence[float] | np.ndarray | None = None,
    aux_nan_as_valid: bool | None = None,
    exclude_value: float | Sequence[float] | np.ndarray | None = None,
    atol: float = 1e-6,
    exclude_range: tuple[float | None, float | None] | None = None,
    valid_range: tuple[float | None, float | None] | None = None,
    scope: Literal["step", "pixel"] = "step",
    max_excluded_fraction: float = 0.0,
    time_dim: str | int | None = "auto",
    align_time: Literal["exact", "date"] = "exact",
) -> _MaskRules:
    """Validate and normalize ``build_mask`` arguments without loading lazy arrays."""
    if scope not in ("step", "pixel"):
        raise ValueError(f"scope must be 'step' or 'pixel', got {scope!r}.")
    eff_align = _validate_align_time(align_time)
    max_frac = _check_finite_float(max_excluded_fraction, "max_excluded_fraction")
    if not (0.0 <= max_frac <= 1.0):
        raise ValueError(f"max_excluded_fraction must be in [0.0, 1.0], got {max_excluded_fraction!r}.")
    tol = _check_finite_float(atol, "atol")
    if tol < 0.0:
        raise ValueError(f"atol must be >= 0, got {atol!r}.")
    inc_lo, inc_hi = _parse_inclusive(aux_inclusive, "aux_inclusive")
    if isinstance(time_dim, (bool, np.bool_)):
        raise TypeError("time_dim must be a dimension name, axis integer, 'auto', or None, not bool.")

    need_data = exclude_value is not None or exclude_range is not None or valid_range is not None
    if aux is None and (
        aux_max is not None
        or aux_min is not None
        or aux_exclude_value is not None
        or aux_na_value is not None
        or aux_nan_as_valid is not None
        or not (inc_lo and inc_hi)
    ):
        raise ValueError(
            "aux_max, aux_min, aux_inclusive, aux_exclude_value, aux_na_value, and aux_nan_as_valid require aux to be provided."
        )
    if not need_data and mask is None and aux is None:
        raise ValueError("build_mask requires at least one criterion (mask, aux, exclude_value, exclude_range, or valid_range).")
    if need_data and data is None:
        raise ValueError("data must be provided when using exclude_value, exclude_range, or valid_range.")
    if invert_mask and mask is None:
        raise ValueError("invert_mask=True requires mask to be provided.")

    if data is not None:
        data = _as_numpy_or_da(data, "data")
        if need_data and np.ma.isMaskedArray(data) and data.dtype.kind not in "iu":
            data = _materialize_masked_array(data)

    m_arr: xr.DataArray | np.ndarray | None = None
    if mask is not None:
        m_arr = _check_bool_array(mask, "mask", invert_mask=invert_mask)
        if np.ma.isMaskedArray(mask):
            invert_mask = False  # Already inverted before excluding missing entries.

    lo_a: float | None = None
    hi_a: float | None = None
    na_vals: list[int | float] | None = None
    ex_vals: list[int | float] | None = None
    aux_nan_valid_bool: bool | None = None
    if aux is not None:
        aux = _as_numpy_or_da(aux, "aux")
        if np.ma.isMaskedArray(aux) and aux.dtype.kind not in "iu":
            aux = _materialize_masked_array(aux)
        if aux_max is None and aux_min is None and aux_exclude_value is None and aux_na_value is None:
            raise ValueError("aux requires at least one of aux_max, aux_min, aux_exclude_value, or aux_na_value.")
        if aux_nan_as_valid is None or not isinstance(aux_nan_as_valid, (bool, np.bool_)):
            raise ValueError(
                "aux requires explicit boolean aux_nan_as_valid (True if aux=NaN means valid/ice-free, False if invalid)."
            )
        aux_nan_valid_bool = bool(aux_nan_as_valid)
        lo_a = None if aux_min is None else _check_finite_float(aux_min, "aux_min")
        hi_a = None if aux_max is None else _check_finite_float(aux_max, "aux_max")
        if lo_a is not None and hi_a is not None:
            if lo_a > hi_a:
                raise ValueError(f"aux_min ({lo_a}) exceeds aux_max ({hi_a}).")
            if lo_a == hi_a and not (inc_lo and inc_hi):
                raise ValueError(f"aux_min == aux_max ({lo_a}) produces an empty interval with aux_inclusive={aux_inclusive!r}.")
        na_vals = None if aux_na_value is None else _normalize_values(aux_na_value, "aux_na_value")
        ex_vals = None if aux_exclude_value is None else _normalize_values(aux_exclude_value, "aux_exclude_value")
        if aux_max is None and aux_min is None and aux_exclude_value is None and aux_nan_valid_bool:
            raise ValueError(
                "aux_na_value with aux_nan_as_valid=True has no effect without aux_max, aux_min, or aux_exclude_value "
                "(use aux_nan_as_valid=False or aux_exclude_value to exclude those codes)."
            )
        if na_vals is not None and ex_vals is not None:
            for a in na_vals:
                for b in ex_vals:
                    if _values_overlap(a, b, tol):
                        raise ValueError(
                            f"aux_na_value ({a}) and aux_exclude_value ({b}) must not overlap within 2*atol={2.0 * tol}."
                        )

    data_ex_vals: list[int | float] | None = None
    data_ex_range: tuple[float | None, float | None] | None = None
    data_valid_range: tuple[float | None, float | None] | None = None
    if need_data:
        if exclude_value is not None:
            data_ex_vals = _normalize_values(exclude_value, "exclude_value")
        if exclude_range is not None:
            data_ex_range = _normalize_range(exclude_range, "exclude_range")
        if valid_range is not None:
            data_valid_range = _normalize_range(valid_range, "valid_range")

    # Evaluate masked integers before NaN filling or xarray alignment can round 64-bit codes.
    # Pass the resulting keep flags through the same range rules for eager and lazy masks.
    if need_data and np.ma.isMaskedArray(data):
        keep = _eval_data_keep(
            np.ma.getdata(data), ex_vals=data_ex_vals, ex_range=data_ex_range, val_range=data_valid_range, tol=tol
        )
        data = np.where(np.ma.getmaskarray(data), True, keep)
        data_ex_vals = data_ex_range = None
        data_valid_range = (1.0, None)
    if np.ma.isMaskedArray(aux):
        assert aux_nan_valid_bool is not None
        keep = _eval_aux_keep(
            np.ma.getdata(aux), lo_a=lo_a, hi_a=hi_a, inc_lo=inc_lo, inc_hi=inc_hi,
            na_vals=na_vals, ex_vals=ex_vals, aux_nan_as_valid=aux_nan_valid_bool, tol=tol,
        )
        aux = np.where(np.ma.getmaskarray(aux), aux_nan_valid_bool, keep)
        na_vals = ex_vals = None
        lo_a, hi_a, inc_lo = 1.0, None, True

    return _MaskRules(
        scope=scope,
        align_time=eff_align,
        max_excluded_fraction=max_frac,
        tol=tol,
        time_dim=time_dim,
        invert_mask=invert_mask,
        mask=m_arr,
        aux=aux,
        aux_min=lo_a,
        aux_max=hi_a,
        inc_lo=inc_lo,
        inc_hi=inc_hi,
        aux_na_vals=na_vals,
        aux_ex_vals=ex_vals,
        aux_nan_as_valid=aux_nan_valid_bool,
        data=data,
        exclude_values=data_ex_vals,
        exclude_range=data_ex_range,
        valid_range=data_valid_range,
    )

# ============================================================================
# Operand alignment helpers
# ============================================================================

def _is_file_backed_non_dask(obj: Any) -> bool:
    return isinstance(obj, xr.DataArray) and (not obj._in_memory) and (obj.chunks is None)

def _is_dask_da(obj: Any) -> bool:
    return isinstance(obj, xr.DataArray) and (obj.chunks is not None)

def _coord_preview(val: Any) -> str:
    if isinstance(val, np.datetime64):
        return str(np.datetime_as_string(val, unit="s"))
    if isinstance(val, (dt.date, dt.datetime)):
        return val.isoformat()
    if hasattr(val, "year") and hasattr(val, "month") and hasattr(val, "day"):
        hr = getattr(val, "hour", 0)
        mn = getattr(val, "minute", 0)
        sc = getattr(val, "second", 0)
        return f"{format_year(val.year)}-{val.month:02d}-{val.day:02d}T{hr:02d}:{mn:02d}:{sc:02d}"
    return repr(val)

def _ymd_and_tod(val: Any) -> tuple[tuple[int, int, int], tuple[int, int, int]] | None:
    try:
        if isinstance(val, np.datetime64):
            if np.isnat(val):
                return None
            s = str(np.datetime_as_string(val, unit="s"))
            date, clock = s.split("T")
            y, m, d = date.rsplit("-", 2)
            h, minute, second = clock.split(":")
            return (int(y), int(m), int(d)), (int(h), int(minute), int(second))
        if hasattr(val, "year") and hasattr(val, "month") and hasattr(val, "day"):
            y, m, d = val.year, val.month, val.day
            if not (isinstance(y, (int, np.integer)) and isinstance(m, (int, np.integer)) and isinstance(d, (int, np.integer))):
                return None
            hr = getattr(val, "hour", 0)
            mn = getattr(val, "minute", 0)
            sc = getattr(val, "second", 0)
            if not (isinstance(hr, (int, np.integer)) and isinstance(mn, (int, np.integer)) and isinstance(sc, (int, np.integer))):
                return None
            return (int(y), int(m), int(d)), (int(hr), int(mn), int(sc))
    except Exception:
        return None
    return None

def _dim_mismatch_hint(unknown: Sequence[str], allowed: Sequence[str]) -> str:
    unk_time = [d for d in unknown if d.lower() in _COMMON_TIME_DIM_NAMES]
    all_time = [d for d in allowed if d.lower() in _COMMON_TIME_DIM_NAMES]
    if unk_time and all_time:
        return (
            f" Time dimension names differ ({unk_time[0]!r} vs {all_time[0]!r}); "
            f"rename the mask/aux dimension first (e.g. .rename({{{unk_time[0]!r}: {all_time[0]!r}}}))."
        )
    return ""

def _coord_mismatch_hint(ref: xr.DataArray, da: xr.DataArray, dim: str, aligned_len: int) -> str:
    if dim not in ref.coords or dim not in da.coords:
        return ""
    if ref.sizes[dim] == 0 or da.sizes[dim] == 0:
        return ""
    try:
        r0 = ref.coords[dim].values[0]
        d0 = da.coords[dim].values[0]
    except Exception:
        return ""
    r_info = _ymd_and_tod(r0)
    d_info = _ymd_and_tod(d0)
    if r_info is not None and d_info is not None:
        detail = f" (ref starts at {_coord_preview(r0)}, other starts at {_coord_preview(d0)}"
        if r_info[0] == d_info[0] and r_info[1] != d_info[1]:
            detail += (
                " — detected time-of-day offset such as 12:00 vs 00:00; "
                "normalize timestamps with .dt.floor('D') or assign_coords before build_mask/detect"
            )
        elif aligned_len == 0:
            detail += " — check calendar type, date span, or time-of-day offset (e.g. 12:00 vs 00:00)"
        return detail + ")"
    return ""

_ALIGN_TIME_MODES = frozenset({"exact", "date"})

def _validate_align_time(align_time: str) -> Literal["exact", "date"]:
    if align_time not in _ALIGN_TIME_MODES:
        raise ValueError(f"align_time must be one of {sorted(_ALIGN_TIME_MODES)}, got {align_time!r}.")
    return align_time  # type: ignore[return-value]

def _is_time_axis_dim(da: xr.DataArray, dim: str) -> bool:
    if str(dim).lower() in _COMMON_TIME_DIM_NAMES:
        return True
    if dim not in da.coords:
        return False
    coord = da.coords[dim]
    if np.issubdtype(coord.dtype, np.datetime64):
        return True
    if str(coord.attrs.get("axis", "")).strip().upper() == "T":
        return True
    if str(coord.attrs.get("standard_name", "")).strip().lower() == "time":
        return True
    units = coord.attrs.get("units", coord.encoding.get("units"))
    if isinstance(units, str) and _CF_TIME_UNITS_RE.match(units.strip()):
        return True
    if coord.dtype == object and coord.size > 0:
        first = coord.values.flat[0]
        if hasattr(first, "calendar") or _ymd_and_tod(first) is not None:
            return True
    return False


def _maybe_rename_time_dim(da: xr.DataArray, ref: xr.DataArray, align_time: Literal["exact", "date"]) -> xr.DataArray:
    if align_time != "date":
        return da
    unknown_time = [str(d) for d in da.dims if d not in ref.dims and _is_time_axis_dim(da, str(d))]
    target_time = [str(d) for d in ref.dims if d not in da.dims and _is_time_axis_dim(ref, str(d))]
    if len(unknown_time) == 1 and len(target_time) == 1:
        return da.rename({unknown_time[0]: target_time[0]})
    return da

def _extract_ymd_codes(vals: np.ndarray, *, force_yyyymmdd: bool = False) -> np.ndarray | None:
    arr = np.asarray(vals)
    if arr.ndim != 1:
        return None
    if not force_yyyymmdd and np.issubdtype(arr.dtype, np.datetime64):
        if np.any(np.isnat(arr)):
            return None
        return arr.astype("datetime64[D]").astype(np.int64)
    out = np.empty(arr.shape[0], dtype=np.int64)
    for i, item in enumerate(arr):
        info = _ymd_and_tod(item)
        if info is None:
            return None
        y, m, d = info[0]
        out[i] = y * 10000 + m * 100 + d
    return out

def _check_physical_coords(ref: xr.DataArray, other: xr.DataArray, name: str) -> None:
    """Compare shared auxiliary coordinates after dimension indexes have been aligned."""
    def coords(da, standard, axis):
        return [
            c for key, c in da.coords.items() if key not in da.dims and c.ndim <= 2
            and (geography.coord_role(key, c.attrs).get("role") == standard
                 or _matches_region_axis(da, key, (), standard, axis))
        ]

    for standard, axis in (("latitude", "Y"), ("longitude", "X")):
        for a in coords(ref, standard, axis):
            for b in coords(other, standard, axis):
                if a.variable is b.variable:
                    continue
                error = f"{name} auxiliary {standard} coordinate '{b.name}' does not match the input grid."
                if set(a.dims) != set(b.dims):
                    raise ValueError(error)
                x = np.asarray(a.values, dtype=np.float64)
                y = np.asarray(b.transpose(*a.dims).values, dtype=np.float64)
                if x.shape != y.shape or not np.array_equal(np.isnan(x), np.isnan(y)):
                    raise ValueError(error)
                good = ~np.isnan(x)
                x, y = x[good], y[good]
                if not np.isfinite(x).all() or not np.isfinite(y).all():
                    raise ValueError(error)
                if standard == "longitude":
                    diff = (x - y + 180) % 360 - 180
                else:
                    if np.any(np.abs(x) > 90) or np.any(np.abs(y) > 90):
                        raise ValueError(error)
                    diff = x - y
                if np.any(np.abs(diff) > 1e-7):
                    raise ValueError(error)


def _align_da(
    ref: xr.DataArray,
    da: xr.DataArray,
    name: str,
    *,
    align_time: Literal["exact", "date"] = "exact",
) -> xr.DataArray:
    """Validate dim sizes and lazily align ``da`` coordinates to ``ref`` without evaluating data."""
    da = _maybe_rename_time_dim(da, ref, align_time)
    for d in da.dims:
        if d in ref.dims and da.sizes[d] != ref.sizes[d]:
            raise ValueError(f"{name} dim '{d}' has length {da.sizes[d]}, expected {ref.sizes[d]}.")
    if align_time == "date":
        reassigned: dict[Any, Any] = {}
        for d in da.dims:
            if d not in ref.dims or d not in ref.coords or d not in da.coords or ref.sizes[d] == 0:
                continue
            rv = np.asarray(ref.coords[d].values)
            dv = np.asarray(da.coords[d].values)
            if rv.dtype == dv.dtype and np.array_equal(rv, dv):
                continue
            both_dt64 = np.issubdtype(rv.dtype, np.datetime64) and np.issubdtype(dv.dtype, np.datetime64)
            is_time_cand = (
                both_dt64
                or str(d).lower() in _COMMON_TIME_DIM_NAMES
                or (rv.dtype == object and _ymd_and_tod(rv[0]) is not None)
                or (dv.dtype == object and _ymd_and_tod(dv[0]) is not None)
            )
            if is_time_cand:
                r_ymd = _extract_ymd_codes(rv, force_yyyymmdd=not both_dt64)
                d_ymd = _extract_ymd_codes(dv, force_yyyymmdd=not both_dt64)
                if r_ymd is not None and d_ymd is not None:
                    if np.array_equal(r_ymd, d_ymd):
                        reassigned[d] = ref.coords[d].values
                        continue
                    diff_i = int(np.flatnonzero(r_ymd != d_ymd)[0])
                    raise ValueError(
                        f"{name} calendar date mismatch along dim '{d}' at index {diff_i}: "
                        f"ref={_coord_preview(rv[diff_i])} vs other={_coord_preview(dv[diff_i])}."
                    )
            if (
                np.issubdtype(rv.dtype, np.floating)
                and np.issubdtype(dv.dtype, np.floating)
                and np.allclose(rv, dv, rtol=1e-6, atol=1e-5)
            ):
                reassigned[d] = ref.coords[d].values
        if reassigned:
            da = da.assign_coords(reassigned)
    try:
        _, aligned = xr.align(ref, da, join="inner", copy=False)
    except Exception as exc:
        raise ValueError(f"{name} coordinate alignment failed: {exc}") from exc
    for d in aligned.dims:
        if d in ref.dims and aligned.sizes[d] != ref.sizes[d]:
            hint = _coord_mismatch_hint(ref, da, str(d), int(aligned.sizes[d]))
            raise ValueError(
                f"{name} coordinate mismatch along dim '{d}' "
                f"(aligned length {aligned.sizes[d]} != {ref.sizes[d]}){hint}."
            )
    _check_physical_coords(ref, aligned, name)
    return aligned

def _all_coords_equal(a: xr.DataArray, b: xr.DataArray) -> bool:
    if set(a.coords) != set(b.coords):
        return False
    for k in a.coords:
        ca, cb = a.coords[k], b.coords[k]
        if ca.variable is cb.variable:
            continue
        if ca.dims != cb.dims or ca.shape != cb.shape:
            return False
        va, vb = np.asarray(ca.values), np.asarray(cb.values)
        if np.issubdtype(va.dtype, np.floating) and np.issubdtype(vb.dtype, np.floating):
            if not np.array_equal(va, vb, equal_nan=True):
                return False
        elif not np.array_equal(va, vb):
            return False
    return True

def _indexer_key_equal(k1: Any, k2: Any) -> bool:
    if type(k1) is not type(k2):
        return False
    t1 = getattr(k1, "tuple", None)
    t2 = getattr(k2, "tuple", None)
    if t1 is None or t2 is None or len(t1) != len(t2):
        return False
    for a, b in zip(t1, t2, strict=False):
        if type(a) is not type(b):
            return False
        if isinstance(a, np.ndarray):
            if a.shape != b.shape or a.dtype != b.dtype or not np.array_equal(a, b):
                return False
        elif a != b:
            return False
    return True

def _unwrap_lazy_backend(arr: Any) -> tuple[Any, list[Any]] | None:
    """Walk xarray's ExplicitlyIndexed wrapper chain to (leaf_array, [indexer_keys])."""
    keys: list[Any] = []
    cur = arr
    for _ in range(16):
        cls_name = type(cur).__name__
        if cls_name in ("MemoryCachedArray", "CopyOnWriteArray"):
            cur = getattr(cur, "array", None)
            if cur is None:
                return None
            continue
        if cls_name == "LazilyIndexedArray":
            key = getattr(cur, "key", None)
            inner = getattr(cur, "array", None)
            if key is None or inner is None:
                return None
            keys.append(key)
            cur = inner
            continue
        break
    return cur, keys

def _shares_data_source(mask_da: xr.DataArray | None, target_da: xr.DataArray, is_primary_hint: bool) -> bool:
    """Return True iff ``mask_da`` is guaranteed to represent the exact same values as ``target_da``."""
    if mask_da is None:
        return False
    if mask_da is target_da:
        return True
    if mask_da.dtype != target_da.dtype or mask_da.dims != target_da.dims or mask_da.shape != target_da.shape:
        return False
    if not _all_coords_equal(mask_da, target_da):
        return False
    if is_primary_hint:
        return True
    # Dask arrays: content-addressed graph key captures exact files, slices, decoding, and arithmetic.
    if _is_dask_da(mask_da) and _is_dask_da(target_da):
        return getattr(mask_da.data, "name", None) is not None and mask_da.data.name == getattr(target_da.data, "name", None)
    # File-backed non-Dask arrays: require identical underlying leaf backend array and identical indexers.
    if _is_file_backed_non_dask(mask_da) and _is_file_backed_non_dask(target_da):
        um = _unwrap_lazy_backend(mask_da.variable._data)
        ut = _unwrap_lazy_backend(target_da.variable._data)
        if um is None or ut is None:
            return False
        leaf_m, keys_m = um
        leaf_t, keys_t = ut
        if leaf_m is not leaf_t or len(keys_m) != len(keys_t):
            return False
        return all(_indexer_key_equal(km, kt) for km, kt in zip(keys_m, keys_t, strict=False))
    return False

def _check_selected_coords(opened, da, name, saved=None):
    """Check singleton labels before squeezing, including scalar and spooled CF aliases."""
    def units(coord):
        unit = str(coord.attrs.get("units", "")).strip().lower() if coord is not None else ""
        return "m" if unit in ("meters", "meter", "metre", "metres") else unit

    for key, selected in opened.squeezed_coords.items():
        group = next((g for g in _REGION_ALIAS_GROUPS if _matches_region_axis(opened.da, key, *g)), None)
        for dim in set(da.coords).union(saved or ()):
            if dim != key and not (group and _matches_region_axis(da, dim, *group)):
                continue
            if saved and dim in saved:
                other = saved[dim]
            elif da[dim].dims in ((), (dim,)):
                other = np.atleast_1d(da[dim].values)
            else:
                continue
            source_unit = units(opened.da.coords.get(key))
            other_unit = units(da.coords.get(dim))
            if source_unit and other_unit and source_unit != other_unit:
                raise ValueError(f"{name} coordinate '{key}' units {other_unit!r} do not match {source_unit!r}.")
            if not np.array_equal(selected, other):
                raise ValueError(f"{name} coordinate '{key}' does not match the input grid.")


def _squeeze_mask(arr, opened, time_dim, squeeze):
    _check_selected_coords(opened, arr, "Mask")
    if squeeze is True:
        squeeze = tuple(d for d in arr.dims if d not in opened.spatial_dims and arr.sizes[d] == 1)
    return _squeeze_singleton_dims(arr, time_dim, squeeze)


def _slice_single_da_for_region(
    da: xr.DataArray,
    region: dict[str, list[float]],
    target_da: xr.DataArray,
    time_dim: str,
    raw_to_target: dict[str, str],
) -> xr.DataArray:
    mask_reg: dict[str, list[float]] = {}
    mask_renames: dict[str, str] = {}
    for raw_d, b in region.items():
        if raw_d == time_dim:
            continue
        try:
            md = str(resolve_region_dim(da, raw_d, time_dim=time_dim))
        except ValueError:
            continue
        target_d = raw_to_target[raw_d]
        if md != target_d and target_d not in da.dims:
            mask_renames[md] = target_d
        already_aligned = (
            da.sizes[md] == target_da.sizes[target_d]
            and md in da.coords
            and target_d in target_da.coords
            and np.array_equal(np.asarray(da.coords[md].values), np.asarray(target_da.coords[target_d].values))
        )
        if not already_aligned:
            mask_reg[md] = b
    out = slice_region(da, mask_reg, time_dim=time_dim) if mask_reg else da
    if mask_renames:
        out = out.rename(mask_renames)
    return out

# ============================================================================
# Lazy tile-wise execution engine
# ============================================================================

_RUST_AUX_DTYPES: frozenset[np.dtype] = frozenset(
    {
        np.dtype(np.float64),
        np.dtype(np.float32),
        np.dtype(np.uint8),
        np.dtype(np.int16),
        np.dtype(np.int32),
        np.dtype(np.bool_),
    }
)

def _prepare_aux_for_rust(
    vals: np.ndarray,
    sp_present: list[str],
    has_time: bool,
    spatial_dims: tuple[str, ...],
    tile: SpatialTile,
    n_time: int,
    *,
    time_first: bool = False,
) -> tuple[np.ndarray, int | None]:
    """Reshape/broadcast an aux tile to a contiguous 1D or 2D buffer for Rust `apply_mask_inplace`."""
    if not has_time and not sp_present:
        return np.ascontiguousarray(np.asarray(vals).reshape(1, 1)), None
    if has_time and not sp_present:
        return np.ascontiguousarray(vals.reshape(n_time)), (0 if time_first else 1)
    shape_with_ones = tuple(tile.tile_shape[i] if d in sp_present else 1 for i, d in enumerate(spatial_dims))
    if not has_time:
        if sp_present == list(spatial_dims):
            arr = vals.reshape(tile.n_pixels)
        else:
            arr = np.broadcast_to(vals.reshape(shape_with_ones), tile.tile_shape).reshape(tile.n_pixels)
        return np.ascontiguousarray(arr), (1 if time_first else 0)
    if time_first:
        if sp_present == list(spatial_dims):
            arr = vals.reshape(n_time, tile.n_pixels)
        else:
            arr = np.broadcast_to(vals.reshape((n_time, *shape_with_ones)), (n_time, *tile.tile_shape)).reshape(
                n_time, tile.n_pixels
            )
    else:
        if sp_present == list(spatial_dims):
            arr = vals.reshape(tile.n_pixels, n_time)
        else:
            arr = np.broadcast_to(vals.reshape((*shape_with_ones, n_time)), (*tile.tile_shape, n_time)).reshape(
                tile.n_pixels, n_time
            )
    return np.ascontiguousarray(arr), None

class LazyMask:
    """Zero-copy lazy boolean mask evaluated tile-by-tile during streaming detection.

    Returned by ``mx.build_mask(...)`` when any input is a file-backed (non-Dask) ``xarray.DataArray``
    so single-file NetCDF/Zarr datasets never trigger eager full-array materialization (OOM), and
    also used internally to apply ``valid_range`` / ``exclude_value`` / ``exclude_range`` directly
    on already-loaded tiles without reading the primary data array from disk twice.
    """

    def __init__(
        self,
        *,
        full_dims: tuple[str, ...],
        full_sizes: dict[str, int],
        full_coords: dict[str, xr.DataArray],
        scope: Literal["step", "pixel"],
        max_excluded_fraction: float,
        time_dim_name: str | None,
        mask_arr: xr.DataArray | None,
        invert_mask: bool,
        aux_arr: xr.DataArray | None,
        aux_min: float | None,
        aux_max: float | None,
        inc_lo: bool,
        inc_hi: bool,
        aux_na_vals: list[int | float] | None,
        aux_ex_vals: list[int | float] | None,
        aux_nan_as_valid: bool | None,
        data_arr: xr.DataArray | None,
        data_ex_vals: list[int | float] | None,
        data_ex_range: tuple[float | None, float | None] | None,
        data_valid_range: tuple[float | None, float | None] | None,
        tol: float,
        data_is_primary_input: bool = False,
        reuse_primary_data: bool = False,
        align_time: Literal["exact", "date"] = "exact",
    ) -> None:
        self._full_dims = tuple(str(d) for d in full_dims)
        self._full_sizes = {str(d): int(full_sizes[d]) for d in self._full_dims}
        self._full_coords = {str(d): full_coords[d] for d in self._full_dims if d in full_coords}
        self.scope: Literal["step", "pixel"] = scope
        self.max_excluded_fraction = float(max_excluded_fraction)
        self._time_dim_name = time_dim_name
        self._mask_arr = mask_arr
        self._invert_mask = bool(invert_mask)
        self._aux_arr = aux_arr
        self._aux_min = aux_min
        self._aux_max = aux_max
        self._inc_lo = bool(inc_lo)
        self._inc_hi = bool(inc_hi)
        self._aux_na_vals = aux_na_vals
        self._aux_ex_vals = aux_ex_vals
        self._aux_nan_as_valid = aux_nan_as_valid
        self._data_arr = data_arr
        self._data_ex_vals = data_ex_vals
        self._data_ex_range = data_ex_range
        self._data_valid_range = data_valid_range
        self._tol = float(tol)
        self._data_is_primary_input = bool(data_is_primary_input)
        self._reuse_primary_data = bool(reuse_primary_data)
        self._align_time: Literal["exact", "date"] = _validate_align_time(align_time)

    @property
    def dtype(self) -> np.dtype:
        return np.dtype(bool)

    @property
    def dims(self) -> tuple[str, ...]:
        if self.scope == "pixel" and self._time_dim_name is not None:
            return tuple(d for d in self._full_dims if d != self._time_dim_name)
        return self._full_dims

    @property
    def sizes(self) -> dict[str, int]:
        return {d: self._full_sizes[d] for d in self.dims}

    @property
    def shape(self) -> tuple[int, ...]:
        return tuple(self._full_sizes[d] for d in self.dims)

    @property
    def ndim(self) -> int:
        return len(self.dims)

    @property
    def coords(self) -> dict[str, xr.DataArray]:
        return {d: self._full_coords[d] for d in self.dims if d in self._full_coords}

    @property
    def has_data_rules(self) -> bool:
        return (
            self._data_ex_vals is not None
            or self._data_ex_range is not None
            or self._data_valid_range is not None
        )

    @property
    def reuse_primary_data(self) -> bool:
        return self._reuse_primary_data and self.has_data_rules

    def _clone_with_arrays(
        self,
        *,
        mask_arr: xr.DataArray | None,
        aux_arr: xr.DataArray | None,
        data_arr: xr.DataArray | None,
        full_dims: tuple[str, ...] | None = None,
        time_dim_name: str | None = None,
        reuse_primary_data: bool = False,
    ) -> LazyMask:
        operands = [a for a in (mask_arr, aux_arr, data_arr) if a is not None]
        if full_dims is None:
            seen: list[str] = []
            for d in self._full_dims:
                if any(d in a.dims for a in operands) and d not in seen:
                    seen.append(d)
            for a in operands:
                for d in a.dims:
                    if str(d) not in seen:
                        seen.append(str(d))
            full_dims = tuple(seen)
        sizes: dict[str, int] = {}
        coords: dict[str, xr.DataArray] = {}
        for d in full_dims:
            for a in operands:
                if d in a.dims:
                    sizes[d] = int(a.sizes[d])
                    if d in a.coords and d not in coords:
                        coords[d] = a.coords[d]
                    break
        return LazyMask(
            full_dims=full_dims,
            full_sizes=sizes,
            full_coords=coords,
            scope=self.scope,
            max_excluded_fraction=self.max_excluded_fraction,
            time_dim_name=self._time_dim_name if time_dim_name is None else time_dim_name,
            mask_arr=mask_arr,
            invert_mask=self._invert_mask,
            aux_arr=aux_arr,
            aux_min=self._aux_min,
            aux_max=self._aux_max,
            inc_lo=self._inc_lo,
            inc_hi=self._inc_hi,
            aux_na_vals=self._aux_na_vals,
            aux_ex_vals=self._aux_ex_vals,
            aux_nan_as_valid=self._aux_nan_as_valid,
            data_arr=data_arr,
            data_ex_vals=self._data_ex_vals,
            data_ex_range=self._data_ex_range,
            data_valid_range=self._data_valid_range,
            tol=self._tol,
            data_is_primary_input=self._data_is_primary_input,
            reuse_primary_data=reuse_primary_data,
            align_time=self._align_time,
        )

    def _apply_op(self, fn: Any) -> LazyMask:
        m = fn(self._mask_arr) if self._mask_arr is not None else None
        a = fn(self._aux_arr) if self._aux_arr is not None else None
        d = fn(self._data_arr) if self._data_arr is not None else None
        return self._clone_with_arrays(mask_arr=m, aux_arr=a, data_arr=d)

    def isel(self, indexers: dict[str, Any] | None = None, **indexers_kwargs: Any) -> LazyMask:
        idx = dict(indexers or {})
        idx.update(indexers_kwargs)
        if self.scope == "pixel" and self._time_dim_name in idx:
            raise ValueError(f"Cannot index collapsed time dim {self._time_dim_name!r} on scope='pixel' LazyMask.")

        def _slice(arr: xr.DataArray) -> xr.DataArray:
            sub = {k: v for k, v in idx.items() if k in arr.dims}
            return arr.isel(sub) if sub else arr

        return self._apply_op(_slice)

    def sel(self, indexers: dict[str, Any] | None = None, **indexers_kwargs: Any) -> LazyMask:
        idx = dict(indexers or {})
        idx.update(indexers_kwargs)
        if self.scope == "pixel" and self._time_dim_name in idx:
            raise ValueError(f"Cannot select collapsed time dim {self._time_dim_name!r} on scope='pixel' LazyMask.")

        def _slice(arr: xr.DataArray) -> xr.DataArray:
            sub = {k: v for k, v in idx.items() if k in arr.dims}
            return arr.sel(sub) if sub else arr

        return self._apply_op(_slice)

    def rename(self, new_name_or_name_dict: dict[str, str]) -> LazyMask:
        mapping = dict(new_name_or_name_dict)

        def _ren(arr: xr.DataArray) -> xr.DataArray:
            sub = {k: v for k, v in mapping.items() if k in arr.dims}
            return arr.rename(sub) if sub else arr

        new_full = tuple(mapping.get(d, d) for d in self._full_dims)
        new_tdim = mapping.get(self._time_dim_name, self._time_dim_name) if self._time_dim_name is not None else None
        return self._clone_with_arrays(
            mask_arr=_ren(self._mask_arr) if self._mask_arr is not None else None,
            aux_arr=_ren(self._aux_arr) if self._aux_arr is not None else None,
            data_arr=_ren(self._data_arr) if self._data_arr is not None else None,
            full_dims=new_full,
            time_dim_name=new_tdim,
        )

    def slice_for_region(
        self,
        region: dict[str, list[float]],
        target_da: xr.DataArray,
        time_dim: str,
        raw_to_target: dict[str, str],
    ) -> LazyMask:
        def _slice(arr: xr.DataArray) -> xr.DataArray:
            return _slice_single_da_for_region(arr, region, target_da, time_dim, raw_to_target)

        return self._apply_op(_slice)

    def _slice_component_to_tile(
        self,
        arr: xr.DataArray,
        tile: SpatialTile,
        spatial_dims: tuple[str, ...],
        time_dim: str,
        time_slice: slice | np.ndarray | None,
    ) -> tuple[np.ndarray, list[str], bool]:
        return slice_da_to_tile(arr, tile, spatial_dims, time_dim, time_slice)

    @staticmethod
    def _combine_flat_masks(a: np.ndarray | None, b: np.ndarray, *, time_first: bool = False) -> np.ndarray:
        if a is None:
            return b
        if a.ndim == b.ndim:
            return a & b
        if a.ndim == 1 and b.ndim == 2:
            return (a[None, :] & b) if time_first else (a[:, None] & b)
        return (a & b[None, :]) if time_first else (a & b[:, None])

    def _slice_for_tile(
        self,
        arr: xr.DataArray,
        tile: SpatialTile,
        spatial_dims: tuple[str, ...],
        time_dim: str,
        time_slice: slice | np.ndarray | None,
        *,
        time_first: bool,
    ) -> tuple[np.ndarray, list[str], bool]:
        if time_first:
            return slice_da_to_tile(arr, tile, spatial_dims, time_dim, time_slice, time_first=True)
        return self._slice_component_to_tile(arr, tile, spatial_dims, time_dim, time_slice)

    def _eval_mask_arr_tile(
        self,
        tile: SpatialTile,
        spatial_dims: tuple[str, ...],
        time_dim: str,
        time_slice: slice | np.ndarray | None,
        n_time: int,
        *,
        time_first: bool,
    ) -> np.ndarray | None:
        if self._mask_arr is None:
            return None
        vals, sp_present, has_time = self._slice_for_tile(
            self._mask_arr, tile, spatial_dims, time_dim, time_slice, time_first=time_first
        )
        m_bool = np.asarray(vals, dtype=bool)
        if self._invert_mask:
            m_bool = ~m_bool
        return broadcast_tile_bool(m_bool, sp_present, has_time, spatial_dims, tile, n_time, time_first=time_first)

    def _eval_aux_numpy_tile(
        self,
        vals: np.ndarray,
        sp_present: list[str],
        has_time: bool,
        spatial_dims: tuple[str, ...],
        tile: SpatialTile,
        n_time: int,
        *,
        time_first: bool,
    ) -> np.ndarray:
        assert self._aux_nan_as_valid is not None
        keep_aux = _eval_aux_keep(
            vals,
            lo_a=self._aux_min,
            hi_a=self._aux_max,
            inc_lo=self._inc_lo,
            inc_hi=self._inc_hi,
            na_vals=self._aux_na_vals,
            ex_vals=self._aux_ex_vals,
            aux_nan_as_valid=self._aux_nan_as_valid,
            tol=self._tol,
        )
        return broadcast_tile_bool(
            np.asarray(keep_aux, dtype=bool),
            sp_present,
            has_time,
            spatial_dims,
            tile,
            n_time,
            time_first=time_first,
        )

    def eval_tile_non_data(
        self,
        tile: SpatialTile,
        spatial_dims: tuple[str, ...],
        time_dim: str,
        time_slice: slice | np.ndarray | None,
        n_time: int,
        *,
        time_first: bool = False,
    ) -> np.ndarray | None:
        """Evaluate static/aux mask criteria for one tile without reading primary data.

        Returns a flat bool array of shape ``(n_pixels,)``, ``(n_pixels, n_time)``, or
        ``(n_time, n_pixels)`` (when ``time_first=True``), or ``None`` when only data-value
        rules are configured. Short-circuits before reading ``aux`` if a static boolean ``mask``
        already excludes every pixel in the tile.
        """
        acc = self._eval_mask_arr_tile(tile, spatial_dims, time_dim, time_slice, n_time, time_first=time_first)
        if acc is not None and not np.any(acc):
            return acc

        if self._aux_arr is not None:
            vals, sp_present, has_time = self._slice_for_tile(
                self._aux_arr, tile, spatial_dims, time_dim, time_slice, time_first=time_first
            )
            flat_a = self._eval_aux_numpy_tile(
                vals, sp_present, has_time, spatial_dims, tile, n_time, time_first=time_first
            )
            acc = self._combine_flat_masks(acc, flat_a, time_first=time_first)
        return acc

    def eval_tile_for_rust_inplace(
        self,
        tile: SpatialTile,
        spatial_dims: tuple[str, ...],
        time_dim: str,
        time_slice: slice | np.ndarray | None,
        n_time: int,
        *,
        time_first: bool = False,
        allow_rust_aux: bool = True,
    ) -> tuple[bool, np.ndarray | None, tuple[np.ndarray, int | None] | None]:
        """Prepare mask components for zero-bool-array Rust in-place masking, preserving tile short-circuits.

        Returns ``(all_excluded, m_flat, aux_prepared)`` where ``aux_prepared`` is ``(aux_arr, aux_axis)``
        ready for ``_core.apply_mask_inplace`` when ``aux`` has a Rust-supported dtype.
        """
        acc = self._eval_mask_arr_tile(tile, spatial_dims, time_dim, time_slice, n_time, time_first=time_first)
        if acc is not None and not np.any(acc):
            return True, None, None

        aux_prepared: tuple[np.ndarray, int | None] | None = None
        if self._aux_arr is not None:
            vals, sp_present, has_time = self._slice_for_tile(
                self._aux_arr, tile, spatial_dims, time_dim, time_slice, time_first=time_first
            )
            assert self._aux_nan_as_valid is not None
            if allow_rust_aux and np.dtype(vals.dtype) in _RUST_AUX_DTYPES:
                aux_arr, aux_axis = _prepare_aux_for_rust(
                    vals, sp_present, has_time, spatial_dims, tile, n_time, time_first=time_first
                )
                configure_runtime_threads()
                has_any = _core.aux_any_valid(
                    aux_arr,
                    aux_min=self._aux_min,
                    aux_max=self._aux_max,
                    aux_inc_min=self._inc_lo,
                    aux_inc_max=self._inc_hi,
                    aux_na_vals=[float(v) for v in self._aux_na_vals] if self._aux_na_vals is not None else None,
                    aux_excl_vals=[float(v) for v in self._aux_ex_vals] if self._aux_ex_vals is not None else None,
                    aux_nan_as_valid=bool(self._aux_nan_as_valid),
                    aux_tol=self._tol,
                )
                if not has_any:
                    return True, None, None
                aux_prepared = (aux_arr, aux_axis)
            else:
                flat_a = self._eval_aux_numpy_tile(
                    vals, sp_present, has_time, spatial_dims, tile, n_time, time_first=time_first
                )
                acc = self._combine_flat_masks(acc, flat_a, time_first=time_first)
                if not np.any(acc):
                    return True, None, None

        if self.has_data_rules and not self.reuse_primary_data:
            m_sep = self.eval_tile_separate_data(
                tile, spatial_dims, time_dim, time_slice, n_time, time_first=time_first
            )
            acc = self._combine_flat_masks(acc, m_sep, time_first=time_first)
            if not np.any(acc):
                return True, None, None

        return False, acc, aux_prepared

    def apply_rust_rules_inplace(
        self,
        target_2d: np.ndarray,
        aux_prepared: tuple[np.ndarray, int | None] | None,
        *,
        include_primary_data_rules: bool,
    ) -> None:
        """Apply prepared aux rules and/or primary data value rules in-place via Rust Rayon kernel."""
        use_data = include_primary_data_rules and self.has_data_rules
        if aux_prepared is None and not use_data:
            return
        aux_arr = aux_prepared[0] if aux_prepared is not None else None
        aux_axis = aux_prepared[1] if aux_prepared is not None else None
        val_min = self._data_valid_range[0] if (use_data and self._data_valid_range is not None) else None
        val_max = self._data_valid_range[1] if (use_data and self._data_valid_range is not None) else None
        excl_ranges = [self._data_ex_range] if (use_data and self._data_ex_range is not None) else None
        excl_vals = [float(v) for v in self._data_ex_vals] if (use_data and self._data_ex_vals is not None) else None
        configure_runtime_threads()
        _core.apply_mask_inplace(
            target_2d,
            aux_arr,
            valid_min=val_min,
            valid_max=val_max,
            valid_inc_min=True,
            valid_inc_max=True,
            excl_ranges=excl_ranges,
            excl_vals=excl_vals,
            excl_tol=self._tol if use_data else 0.0,
            aux_min=self._aux_min if aux_arr is not None else None,
            aux_max=self._aux_max if aux_arr is not None else None,
            aux_inc_min=self._inc_lo if aux_arr is not None else True,
            aux_inc_max=self._inc_hi if aux_arr is not None else True,
            aux_na_vals=(
                [float(v) for v in self._aux_na_vals]
                if (aux_arr is not None and self._aux_na_vals is not None)
                else None
            ),
            aux_excl_vals=(
                [float(v) for v in self._aux_ex_vals]
                if (aux_arr is not None and self._aux_ex_vals is not None)
                else None
            ),
            aux_nan_as_valid=bool(self._aux_nan_as_valid) if aux_arr is not None else False,
            aux_tol=self._tol if aux_arr is not None else 0.0,
            aux_axis=aux_axis,
        )

    def eval_data_rules_on_pixels_x_time(self, raw_pixels_x_time: np.ndarray) -> np.ndarray:
        """Apply data-value rules directly in memory onto an already-loaded ``(n_pixels, n_time)`` tile."""
        keep = _eval_data_keep(
            raw_pixels_x_time,
            ex_vals=self._data_ex_vals,
            ex_range=self._data_ex_range,
            val_range=self._data_valid_range,
            tol=self._tol,
        )
        return np.asarray(keep, dtype=bool)

    def eval_tile_separate_data(
        self,
        tile: SpatialTile,
        spatial_dims: tuple[str, ...],
        time_dim: str,
        time_slice: slice | np.ndarray | None,
        n_time: int,
        data_arr: xr.DataArray | None = None,
        *,
        time_first: bool = False,
    ) -> np.ndarray:
        """Evaluate data-value rules from ``data_arr`` (defaulting to ``self._data_arr``)."""
        src = self._data_arr if data_arr is None else data_arr
        assert src is not None
        vals, sp_present, has_time = self._slice_for_tile(
            src, tile, spatial_dims, time_dim, time_slice, time_first=time_first
        )
        keep_d = _eval_data_keep(
            vals,
            ex_vals=self._data_ex_vals,
            ex_range=self._data_ex_range,
            val_range=self._data_valid_range,
            tol=self._tol,
        )
        return broadcast_tile_bool(
            np.asarray(keep_d, dtype=bool), sp_present, has_time, spatial_dims, tile, n_time, time_first=time_first
        )

    def materialize_pixel_mask(
        self,
        mem_bytes: int | None = None,
        primary_da: xr.DataArray | None = None,
    ) -> xr.DataArray:
        """Tile-bounded evaluation of a ``scope='pixel'`` mask into a compact spatial boolean DataArray."""
        if self._time_dim_name is None:
            raise ValueError("scope='pixel' requires a resolvable time dimension.")
        t_dim = self._time_dim_name
        budget = parse_memory_limit("auto") if mem_bytes is None else int(mem_bytes)
        n_time = self._full_sizes[t_dim]
        sp_dims = tuple(d for d in self._full_dims if d != t_dim)
        sp_shape = tuple(self._full_sizes[d] for d in sp_dims)
        sp_coords = {d: self._full_coords[d] for d in sp_dims if d in self._full_coords}

        # Estimate per-pixel working bytes across active time-varying operands
        bytes_per_step = 4  # bool temporaries
        if self._aux_arr is not None:
            bytes_per_step += max(1, np.dtype(self._aux_arr.dtype).itemsize)
        if self.has_data_rules:
            src_da = primary_da if (self.reuse_primary_data and primary_da is not None) else self._data_arr
            if src_da is not None:
                bytes_per_step += max(4, np.dtype(src_da.dtype).itemsize)
        bytes_per_pixel = max(n_time * bytes_per_step * 2, 1024)
        max_tile = max(1, int(budget // bytes_per_pixel))
        tiles = list(iter_spatial_tiles(sp_dims, sp_shape, max_tile))

        src_data = primary_da if (self.reuse_primary_data and primary_da is not None) else None
        data_op = src_data if src_data is not None else self._data_arr
        time_ops = [
            op for op in (self._mask_arr, self._aux_arr, data_op if self.has_data_rules else None)
            if op is not None and t_dim in op.dims
        ]
        if (
            sp_dims
            and n_time > 0
            and len(tiles) >= 4
            and any(detect_compressed_fullframe_netcdf(op, t_dim) for op in time_ops)
        ):
            # Single sequential time-batched pass avoids N-tile re-decompression of compressed full-frame NetCDF/Zarr.
            total_pixels = int(math.prod(sp_shape))
            full_tile = SpatialTile(
                isel_dict={d: slice(0, n) for d, n in zip(sp_dims, sp_shape, strict=False)},
                flat_start=0,
                flat_end=total_pixels,
                tile_shape=sp_shape,
            )
            batch_budget = min(512 * 1024**2, max(8 * 1024**2, int(budget * 0.15)))
            batch_steps = max(1, min(512, n_time, batch_budget // max(1, total_pixels * bytes_per_step * 2)))
            excl_counts = np.zeros(total_pixels, dtype=np.int32)
            for t0 in range(0, n_time, batch_steps):
                t1 = min(n_time, t0 + batch_steps)
                dt_len = t1 - t0
                m_flat = self.eval_tile_non_data(full_tile, sp_dims, t_dim, slice(t0, t1), dt_len)
                if m_flat is not None and not np.any(m_flat):
                    excl_counts += dt_len
                    continue
                if self.has_data_rules:
                    flat_d = self.eval_tile_separate_data(full_tile, sp_dims, t_dim, slice(t0, t1), dt_len, data_arr=src_data)
                    m_flat = self._combine_flat_masks(m_flat, flat_d)
                assert m_flat is not None
                if m_flat.ndim == 1:
                    excl_counts += (~m_flat).astype(np.int32) * dt_len
                else:
                    excl_counts += (~m_flat).sum(axis=-1, dtype=np.int32)
            keep_all = (excl_counts.astype(np.float64) / float(n_time)) <= self.max_excluded_fraction
            return xr.DataArray(keep_all.reshape(sp_shape), dims=sp_dims, coords=sp_coords)

        out_arr = np.empty(sp_shape, dtype=bool)
        for tile in tiles:
            m_flat = self.eval_tile_non_data(tile, sp_dims, t_dim, None, n_time)
            if m_flat is not None and not np.any(m_flat):
                keep_px = np.full(tile.n_pixels, n_time > 0 and self.max_excluded_fraction >= 1.0, dtype=bool)
            else:
                if self.has_data_rules:
                    flat_d = self.eval_tile_separate_data(tile, sp_dims, t_dim, None, n_time, data_arr=src_data)
                    m_flat = self._combine_flat_masks(m_flat, flat_d)
                assert m_flat is not None
                if m_flat.ndim == 1:
                    excl_frac = (~m_flat).astype(np.float64)
                else:
                    excl_frac = (~m_flat).mean(axis=-1, dtype=np.float64)
                keep_px = excl_frac <= self.max_excluded_fraction
            if sp_dims:
                out_arr[tuple(tile.isel_dict[d] for d in sp_dims)] = keep_px.reshape(tile.tile_shape)
            else:
                out_arr[()] = bool(keep_px[0])

        return xr.DataArray(out_arr, dims=sp_dims, coords=sp_coords)

    def align_to_opened(
        self,
        opened: OpenedInput,
        *,
        squeeze_singleton: bool | str | Sequence[str] = False,
        mem_bytes: int | None = None,
        align_time: Literal["exact", "date"] = "exact",
    ) -> xr.DataArray | LazyMask:
        """Align all lazy operands to ``opened.da`` (and materialize compact spatial mask if scope='pixel')."""
        eff_align: Literal["exact", "date"] = (
            "date" if (_validate_align_time(align_time) == "date" or self._align_time == "date") else "exact"
        )
        if self.scope == "pixel":
            # A scope='pixel' mask collapses its own time dim into a purely spatial mask, so its time dim
            # may differ in name, length, or date span from opened.da. Align spatial dims only.
            t_self = self._time_dim_name
            if t_self is None:
                raise ValueError("scope='pixel' requires a resolvable time dimension.")
            allowed_sp = set(opened.spatial_dims)
            ref_sp = opened.da.isel({opened.time_dim: 0}, drop=True)

            def _prep_pixel(arr: xr.DataArray | None, name: str) -> xr.DataArray | None:
                if arr is None:
                    return None
                sq = _squeeze_mask(arr, opened, t_self, squeeze_singleton)
                unknown = [str(d) for d in sq.dims if d != t_self and d not in allowed_sp]
                if unknown:
                    hint = _dim_mismatch_hint(unknown, opened.spatial_dims)
                    raise ValueError(
                        f"{name} has unexpected dims {unknown}; expected subset of ({t_self!r}, *{opened.spatial_dims}).{hint}"
                    )
                return _align_da(ref_sp, sq, name, align_time=eff_align)

            m_al = _prep_pixel(self._mask_arr, "mask")
            a_al = _prep_pixel(self._aux_arr, "mask aux")
            d_al = _prep_pixel(self._data_arr, "mask data")
            ops = [a for a in (m_al, a_al, d_al) if a is not None]
            if not any(t_self in a.dims for a in ops):
                raise ValueError("scope='pixel' requires the time dimension to be present in the mask.")
            ordered_dims = (t_self, *(d for d in opened.spatial_dims if any(d in a.dims for a in ops)))
            reuse_primary = (t_self == opened.time_dim) and _shares_data_source(
                d_al, opened.da, self._data_is_primary_input
            )
            aligned = self._clone_with_arrays(
                mask_arr=m_al,
                aux_arr=a_al,
                data_arr=d_al,
                full_dims=ordered_dims,
                time_dim_name=t_self,
                reuse_primary_data=reuse_primary,
            )
            primary = opened.da if reuse_primary else None
            if opened.region_mask is None:
                return aligned.materialize_pixel_mask(mem_bytes=mem_bytes, primary_da=primary)
            # Collapse time only inside the geographic bounds, even for masks
            # that broadcast over one or more of the primary spatial axes.
            box = _active_box(opened.region_mask)
            result = np.zeros(aligned.shape, dtype=bool)
            if box is not None:
                indexers = dict(zip(opened.spatial_dims, box, strict=True))
                cropped = aligned.isel(indexers)
                values = cropped.materialize_pixel_mask(
                    mem_bytes=mem_bytes, primary_da=primary.isel(indexers) if primary is not None else None,
                )
                result[tuple(indexers[d] for d in aligned.dims)] = values.values
            coords = {d: aligned._full_coords[d] for d in aligned.dims if d in aligned._full_coords}
            return xr.DataArray(result, dims=aligned.dims, coords=coords)

        allowed = (opened.time_dim, *opened.spatial_dims)
        allowed_set = set(allowed)

        def _prep(arr: xr.DataArray | None, name: str) -> xr.DataArray | None:
            if arr is None:
                return None
            sq = _squeeze_mask(arr, opened, opened.time_dim, squeeze_singleton)
            sq = _maybe_rename_time_dim(sq, opened.da, eff_align)
            unknown = [str(d) for d in sq.dims if d not in allowed_set]
            if unknown:
                hint = _dim_mismatch_hint(unknown, allowed)
                raise ValueError(
                    f"{name} has unexpected dims {unknown}; expected subset of ({opened.time_dim!r}, *{opened.spatial_dims}).{hint}"
                )
            return _align_da(opened.da, sq, name, align_time=eff_align)

        m_al = _prep(self._mask_arr, "mask")
        a_al = _prep(self._aux_arr, "mask aux")
        d_al = _prep(self._data_arr, "mask data")
        reuse_primary = _shares_data_source(d_al, opened.da, self._data_is_primary_input)

        ordered_dims = tuple(
            d for d in opened.da.dims if any(a is not None and d in a.dims for a in (m_al, a_al, d_al))
        )
        return self._clone_with_arrays(
            mask_arr=m_al,
            aux_arr=a_al,
            data_arr=d_al,
            full_dims=ordered_dims,
            time_dim_name=self._time_dim_name,
            reuse_primary_data=reuse_primary,
        )

    def to_dataarray(self, memory_limit: str | int = "auto") -> xr.DataArray:
        """Materialize this lazy mask as an explicit boolean ``xarray.DataArray``."""
        if self.scope == "pixel":
            return self.materialize_pixel_mask(mem_bytes=parse_memory_limit(memory_limit))
        conds: list[xr.DataArray] = []
        if self._mask_arr is not None:
            conds.append(~self._mask_arr if self._invert_mask else self._mask_arr)
        if self._aux_arr is not None:
            assert self._aux_nan_as_valid is not None
            conds.append(
                _eval_aux_keep(
                    self._aux_arr,
                    lo_a=self._aux_min,
                    hi_a=self._aux_max,
                    inc_lo=self._inc_lo,
                    inc_hi=self._inc_hi,
                    na_vals=self._aux_na_vals,
                    ex_vals=self._aux_ex_vals,
                    aux_nan_as_valid=self._aux_nan_as_valid,
                    tol=self._tol,
                )
            )
        if self.has_data_rules:
            assert self._data_arr is not None
            conds.append(
                _eval_data_keep(
                    self._data_arr,
                    ex_vals=self._data_ex_vals,
                    ex_range=self._data_ex_range,
                    val_range=self._data_valid_range,
                    tol=self._tol,
                )
            )
        acc = conds[0]
        for c in conds[1:]:
            acc = acc & c
        return acc.transpose(*[d for d in self._full_dims if d in acc.dims]).astype(bool)

    def compute(self, memory_limit: str | int = "auto") -> xr.DataArray:
        return self.to_dataarray(memory_limit=memory_limit).compute()

    @property
    def values(self) -> np.ndarray:
        return np.asarray(self.to_dataarray().values, dtype=bool)

    def __array__(self, dtype: Any = None) -> np.ndarray:
        arr = self.values
        return arr if dtype is None else arr.astype(dtype, copy=False)

    def __repr__(self) -> str:
        parts = [f"scope={self.scope!r}", f"dims={self.dims!r}", f"shape={self.shape!r}"]
        if self._mask_arr is not None:
            parts.append("mask=yes")
        if self._aux_arr is not None:
            parts.append(f"aux={self._aux_arr.name or 'array'}")
        if self.has_data_rules:
            parts.append("data_rules=yes")
        return f"LazyMask({', '.join(parts)})"

# ============================================================================
# Lazy spec registry
# ============================================================================

_LAZY_SPEC_LOCK = threading.RLock()
_LAZY_SPEC_REGISTRY: dict[
    int,
    tuple[weakref.ReferenceType[xr.DataArray], weakref.ReferenceType[Any] | None, Any, LazyMask],
] = {}

def _evict_lazy_spec(key: int, expected_ref: weakref.ReferenceType[xr.DataArray]) -> None:
    with _LAZY_SPEC_LOCK:
        entry = _LAZY_SPEC_REGISTRY.get(key)
        if entry is not None and entry[0] is expected_ref:
            _LAZY_SPEC_REGISTRY.pop(key, None)

def attach_lazy_mask_spec(da: xr.DataArray, spec: LazyMask) -> None:
    """Associate a ``LazyMask`` spec with a Dask ``DataArray`` without mutating ``__slots__``."""
    key = id(da)
    da_ref = weakref.ref(da)
    raw_data = da.variable._data
    try:
        data_ref: weakref.ReferenceType[Any] | None = weakref.ref(raw_data)
    except TypeError:
        data_ref = None
    data_name = getattr(raw_data, "name", None)
    with _LAZY_SPEC_LOCK:
        _LAZY_SPEC_REGISTRY[key] = (da_ref, data_ref, data_name, spec)
    weakref.finalize(da, _evict_lazy_spec, key, da_ref)

def get_lazy_mask_spec(da: xr.DataArray) -> LazyMask | None:
    with _LAZY_SPEC_LOCK:
        entry = _LAZY_SPEC_REGISTRY.get(id(da))
    if entry is None:
        return None
    da_ref, data_ref, data_name, spec = entry
    if da_ref() is not da:
        return None
    cur_data = da.variable._data
    if data_ref is not None and data_ref() is not cur_data:
        return None
    if data_name is not None and getattr(cur_data, "name", None) != data_name:
        return None
    return spec

def unwrap_lazy_mask_spec(mask: Any) -> Any:
    """If ``mask`` is a Dask DataArray carrying an untouched ``LazyMask`` spec, return that spec."""
    if isinstance(mask, LazyMask):
        return mask
    if isinstance(mask, xr.DataArray):
        spec = get_lazy_mask_spec(mask)
        if (
            isinstance(spec, LazyMask)
            and mask.dims == spec.dims
            and mask.shape == spec.shape
            and all(
                (d not in mask.coords and d not in spec.coords)
                or (
                    d in mask.coords
                    and d in spec.coords
                    and np.array_equal(np.asarray(mask.coords[d].values), np.asarray(spec.coords[d].values))
                )
                for d in mask.dims
            )
        ):
            return spec
    return mask

# ============================================================================
# Eager evaluation helpers and public API
# ============================================================================

def _horizontal_mask(mask, opened):
    """A positional 2-D horizontal mask broadcasts over a leading depth axis."""
    return (len(opened.spatial_dims) == 3 and mask.shape == opened.spatial_shape[1:]
            and _matches_region_axis(opened.da, opened.spatial_dims[0], *_REGION_ALIAS_GROUPS[2]))


def label_numpy_mask(mask: Any, opened: OpenedInput) -> Any:
    """Label full-grid masks for slicing. Already reduced masks align later."""
    if not isinstance(mask, np.ndarray) or not mask.ndim:
        return mask
    shape = opened.spatial_shape
    n = opened.da.sizes[opened.time_dim]
    if mask.shape not in (shape, (n, *shape), (*shape, n)) and not _horizontal_mask(mask, opened):
        return mask
    labeled = normalize_mask(mask, opened)
    return labeled.assign_coords({d: opened.da[d] for d in labeled.dims if d in opened.da.coords})


def slice_mask_for_region(
    mask: Any,
    region: dict[str, list[float]],
    target_da: xr.DataArray,
    time_dim: str,
    raw_to_target: dict[str, str],
) -> Any:
    """Pre-slice a ``DataArray`` or ``LazyMask`` to match a region-cropped target array."""
    unwrapped = unwrap_lazy_mask_spec(mask)
    if isinstance(unwrapped, LazyMask):
        return unwrapped.slice_for_region(region, target_da, time_dim, raw_to_target)
    if isinstance(mask, xr.DataArray):
        return _slice_single_da_for_region(mask, region, target_da, time_dim, raw_to_target)
    return mask

def _align_condition(
    op: xr.DataArray | np.ndarray,
    ref_da: xr.DataArray,
    name: str,
    align_time: Literal["exact", "date"],
) -> xr.DataArray:
    """Rename/align one mask condition operand onto ``ref_da`` dimensions."""
    if isinstance(op, xr.DataArray):
        if op is ref_da:
            return op
        ref_dims_str = [str(d) for d in ref_da.dims]
        op = _maybe_rename_time_dim(op, ref_da, align_time)
        unknown = [str(d) for d in op.dims if d not in ref_da.dims]
        if unknown:
            hint = _dim_mismatch_hint(unknown, ref_dims_str)
            raise ValueError(f"Mask condition has unexpected dims {unknown}; expected subset of {ref_da.dims}.{hint}")
        return _align_da(ref_da, op, name, align_time=align_time)
    if op.ndim == 0:
        return xr.DataArray(op.item())
    if op.shape == ref_da.shape:
        return xr.DataArray(op, dims=ref_da.dims, coords={d: ref_da.coords[d] for d in ref_da.dims if d in ref_da.coords})
    raise ValueError(
        f"NumPy mask condition shape {op.shape} does not match reference DataArray shape {ref_da.shape}; "
        "pass an xarray.DataArray with labeled dimensions for lower-dimensional masks."
    )

def _resolve_pixel_time_dim(
    probe: xr.DataArray,
    time_dim: str | int | None,
    ndim: int,
    dims: Sequence[str],
) -> str:
    """Resolve the time dimension name for ``scope='pixel'`` masks."""
    if isinstance(time_dim, int):
        if not (-ndim <= time_dim < ndim):
            raise ValueError(f"time_dim axis {time_dim} out of range for {ndim}D mask.")
        return str(dims[time_dim])
    t_req = "auto" if time_dim is None else str(time_dim)
    try:
        t_name = str(resolve_time_dim(probe, t_req))
    except ValueError as exc:
        raise ValueError("scope='pixel' requires an input with a resolvable time dimension.") from exc
    if t_name not in dims:
        raise ValueError("scope='pixel' requires the time dimension to be present in the mask.")
    return t_name

def _combine_conditions(
    conds: list[xr.DataArray | np.ndarray],
    ref_da: xr.DataArray | None,
    *,
    align_time: Literal["exact", "date"] = "exact",
) -> xr.DataArray | np.ndarray:
    if ref_da is None:
        acc = conds[0]
        for c in conds[1:]:
            try:
                np.broadcast_shapes(acc.shape, c.shape)
            except ValueError as exc:
                raise ValueError(f"Mask condition shape mismatch: {acc.shape} vs {c.shape}.") from exc
            acc = np.logical_and(acc, c)
        return acc

    acc_da: xr.DataArray | None = None
    for c in conds:
        cur = _align_condition(c, ref_da, "mask condition", align_time)
        acc_da = cur if acc_da is None else (acc_da & cur)
    assert acc_da is not None
    ordered = [d for d in ref_da.dims if d in acc_da.dims]
    return acc_da.transpose(*ordered)

def normalize_mask(
    mask: xr.DataArray | np.ndarray | LazyMask | None,
    opened: OpenedInput,
    *,
    squeeze_singleton: bool | str | Sequence[str] = False,
    mem_bytes: int | None = None,
    align_time: Literal["exact", "date"] = "exact",
) -> xr.DataArray | LazyMask | None:
    """Validate and align an explicit boolean mask onto ``opened`` without eager full-array evaluation."""
    eff_align = _validate_align_time(align_time)
    if mask is None:
        return None
    unwrapped = unwrap_lazy_mask_spec(mask)
    if isinstance(unwrapped, LazyMask):
        return unwrapped.align_to_opened(
            opened, squeeze_singleton=squeeze_singleton, mem_bytes=mem_bytes, align_time=eff_align
        )

    checked = _check_bool_array(mask, "mask")

    n_time = int(opened.da.sizes[opened.time_dim])
    sp_dims = opened.spatial_dims
    sp_shape = opened.spatial_shape

    if isinstance(checked, xr.DataArray):
        da = _squeeze_mask(checked, opened, opened.time_dim, squeeze_singleton)
        allowed = (opened.time_dim, *sp_dims)
        da = _maybe_rename_time_dim(da, opened.da, eff_align)
        unknown = [str(d) for d in da.dims if d not in set(allowed)]
        if unknown:
            hint = _dim_mismatch_hint(unknown, allowed)
            raise ValueError(
                f"mask has unexpected dims {unknown}; expected subset of ({opened.time_dim!r}, *{sp_dims}).{hint}"
            )
        return _align_da(opened.da, da, "mask", align_time=eff_align)

    arr = np.asarray(checked, dtype=bool)
    if arr.ndim == 0:
        return xr.DataArray(bool(arr))
    if not sp_dims:
        if arr.shape == (n_time,):
            return xr.DataArray(arr, dims=(opened.time_dim,))
        raise ValueError(f"1D mask shape {arr.shape} does not match length ({n_time},).")
    if arr.shape == sp_shape:
        return xr.DataArray(arr, dims=sp_dims)
    if _horizontal_mask(arr, opened):
        return xr.DataArray(arr, dims=sp_dims[1:])
    time_first = arr.shape == (n_time, *sp_shape)
    time_last = arr.shape == (*sp_shape, n_time)
    if time_first and time_last:
        use_first = opened.da.dims[0] == opened.time_dim
        dims = (opened.time_dim, *sp_dims) if use_first else (*sp_dims, opened.time_dim)
        return xr.DataArray(arr, dims=dims)
    if time_first:
        return xr.DataArray(arr, dims=(opened.time_dim, *sp_dims))
    if time_last:
        return xr.DataArray(arr, dims=(*sp_dims, opened.time_dim))
    raise ValueError(
        f"mask array shape {arr.shape} does not match spatial shape {sp_shape}, "
        f"{(n_time, *sp_shape)}, or {(*sp_shape, n_time)}; pass an xarray.DataArray with labeled dims for partial spatial masks."
    )

def build_mask(
    data: xr.DataArray | np.ndarray | None = None,
    *,
    mask: xr.DataArray | np.ndarray | None = None,
    invert_mask: bool = False,
    aux: xr.DataArray | np.ndarray | None = None,
    aux_max: float | None = None,
    aux_min: float | None = None,
    aux_inclusive: bool | Literal["both", "neither", "left", "right"] = True,
    aux_exclude_value: float | Sequence[float] | np.ndarray | None = None,
    aux_na_value: float | Sequence[float] | np.ndarray | None = None,
    aux_nan_as_valid: bool | None = None,
    exclude_value: float | Sequence[float] | np.ndarray | None = None,
    atol: float = 1e-6,
    exclude_range: tuple[float | None, float | None] | None = None,
    valid_range: tuple[float | None, float | None] | None = None,
    scope: Literal["step", "pixel"] = "step",
    max_excluded_fraction: float = 0.0,
    time_dim: str | int | None = "auto",
    align_time: Literal["exact", "date"] = "exact",
) -> xr.DataArray | np.ndarray | LazyMask:
    """Build a lazy boolean mask (``True``=keep, ``False``=exclude) from explicit rules.

    Supports any combination of:
    - Boolean ``mask`` (with ``invert_mask=True`` when the input marks excluded points as ``True``).
    - Auxiliary variable ``aux`` (such as sea-ice concentration or QC flags) with explicit
      ``aux_max`` / ``aux_min``, ``aux_inclusive`` (closed/open/half-open), ``aux_exclude_value``
      (bad-value codes always forced to ``False``), ``aux_na_value`` (no-data sentinel codes
      treated identically to ``NaN`` under ``aux_nan_as_valid``, e.g. ``255`` in raw ``uint8``
      sea-ice files), and required ``aux_nan_as_valid`` semantics.
    - Custom data value or range rules (``exclude_value``, ``exclude_range``, ``valid_range``),
      preserving existing ``NaN`` gaps in ``data`` as unexcluded so missingness is not
      conflated with masked phenomena under ``scope="pixel"``.

    Returns a ``LazyMask`` (zero full-array disk read, zero Dask requirement) when any input
    is a file-backed non-Dask ``xarray.DataArray``, a lazy Dask ``xarray.DataArray`` (with
    single-read tile metadata attached) for Dask inputs, or an in-memory ``xarray.DataArray``
    / ``numpy.ndarray`` for in-memory inputs.
    """
    rules = _normalize_mask_rules(
        data,
        mask=mask,
        invert_mask=invert_mask,
        aux=aux,
        aux_max=aux_max,
        aux_min=aux_min,
        aux_inclusive=aux_inclusive,
        aux_exclude_value=aux_exclude_value,
        aux_na_value=aux_na_value,
        aux_nan_as_valid=aux_nan_as_valid,
        exclude_value=exclude_value,
        atol=atol,
        exclude_range=exclude_range,
        valid_range=valid_range,
        scope=scope,
        max_excluded_fraction=max_excluded_fraction,
        time_dim=time_dim,
        align_time=align_time,
    )
    m_arr, aux, data = rules.mask, rules.aux, rules.data
    scope, max_frac, eff_align, time_dim = rules.scope, rules.max_excluded_fraction, rules.align_time, rules.time_dim

    ref_da: xr.DataArray | None = data if isinstance(data, xr.DataArray) else None
    if ref_da is None:
        # Reference must cover the union of condition dims (e.g. spatial mask + time-varying aux).
        for cand in (m_arr, aux):
            if isinstance(cand, xr.DataArray) and (ref_da is None or len(cand.dims) > len(ref_da.dims)):
                ref_da = cand
        if isinstance(m_arr, xr.DataArray) and isinstance(aux, xr.DataArray):
            assert ref_da is not None
            other = aux if ref_da is m_arr else m_arr
            other = _maybe_rename_time_dim(other, ref_da, eff_align)
            extra = [d for d in other.dims if d not in ref_da.dims]
            if extra:
                ref_time_dims = [str(d) for d in ref_da.dims if _is_time_axis_dim(ref_da, str(d))]
                extra_time_dims = [str(d) for d in extra if _is_time_axis_dim(other, str(d))]
                if ref_time_dims and extra_time_dims:
                    raise ValueError(
                        f"Mask conditions use different time dimension names ({ref_time_dims} vs {extra_time_dims}) "
                        f"under align_time={eff_align!r}; rename the time dimension to match."
                    )
                # Use a zero-stride scalar view: expanding a backend array here
                # would load the observations before the lazy path is selected.
                dims = (*ref_da.dims, *extra)
                shape = (*ref_da.shape, *(other.sizes[d] for d in extra))
                coords = dict(ref_da.coords)
                coords.update({d: other.coords[d].variable for d in extra if d in other.coords})
                ref_da = xr.DataArray(np.broadcast_to(False, shape), dims=dims, coords=coords)

    active_inputs = [x for x in (m_arr, aux, data if rules.needs_data else None) if x is not None]
    has_file_backed = any(_is_file_backed_non_dask(x) for x in active_inputs)
    has_dask = any(_is_dask_da(x) for x in active_inputs)

    def _build_lazy_spec() -> LazyMask:
        assert ref_da is not None

        def _align_operand(op: xr.DataArray | np.ndarray | None) -> xr.DataArray | None:
            return None if op is None else _align_condition(op, ref_da, "mask condition", eff_align)

        al_mask = _align_operand(m_arr)
        al_aux = _align_operand(aux)
        al_data = _align_operand(data) if rules.needs_data else None
        ops = [a for a in (al_mask, al_aux, al_data) if a is not None]
        full_dims = tuple(str(d) for d in ref_da.dims if any(d in a.dims for a in ops))
        full_sizes = {d: int(ref_da.sizes[d]) for d in full_dims}
        full_coords = {d: ref_da.coords[d] for d in full_dims if d in ref_da.coords}

        t_name: str | None = None
        if scope == "pixel":
            # Build a tiny metadata-only template DataArray (no data touched) to resolve time_dim
            probe = next((a for a in ops if len(a.dims) == len(full_dims)), ref_da)
            t_name = _resolve_pixel_time_dim(probe, time_dim, len(full_dims), full_dims)

        return LazyMask(
            full_dims=full_dims,
            full_sizes=full_sizes,
            full_coords=full_coords,
            scope=scope,
            max_excluded_fraction=max_frac,
            time_dim_name=t_name,
            mask_arr=al_mask,
            invert_mask=rules.invert_mask,
            aux_arr=al_aux,
            aux_min=rules.aux_min,
            aux_max=rules.aux_max,
            inc_lo=rules.inc_lo,
            inc_hi=rules.inc_hi,
            aux_na_vals=rules.aux_na_vals,
            aux_ex_vals=rules.aux_ex_vals,
            aux_nan_as_valid=rules.aux_nan_as_valid,
            data_arr=al_data,
            data_ex_vals=rules.exclude_values,
            data_ex_range=rules.exclude_range,
            data_valid_range=rules.valid_range,
            tol=rules.tol,
            align_time=eff_align,
        )

    # Zero-copy lazy path for file-backed (non-Dask) DataArrays: never eagerly materialize full arrays.
    if has_file_backed:
        return _build_lazy_spec()

    conds: list[xr.DataArray | np.ndarray] = []
    if m_arr is not None:
        conds.append(~m_arr if rules.invert_mask else m_arr)

    if aux is not None:
        assert rules.aux_nan_as_valid is not None
        conds.append(
            _eval_aux_keep(
                aux,
                lo_a=rules.aux_min,
                hi_a=rules.aux_max,
                inc_lo=rules.inc_lo,
                inc_hi=rules.inc_hi,
                na_vals=rules.aux_na_vals,
                ex_vals=rules.aux_ex_vals,
                aux_nan_as_valid=rules.aux_nan_as_valid,
                tol=rules.tol,
            )
        )

    if rules.needs_data:
        assert data is not None
        conds.append(
            _eval_data_keep(
                data,
                ex_vals=rules.exclude_values,
                ex_range=rules.exclude_range,
                val_range=rules.valid_range,
                tol=rules.tol,
            )
        )

    keep = _combine_conditions(conds, ref_da, align_time=eff_align)
    if scope == "step":
        if has_dask and isinstance(keep, xr.DataArray) and ref_da is not None:
            # Attach lazy spec so detect()/compute_climatology() avoid reading primary data twice.
            attach_lazy_mask_spec(keep, _build_lazy_spec())
        return keep

    if isinstance(keep, xr.DataArray):
        t_name = _resolve_pixel_time_dim(keep, time_dim, keep.ndim, keep.dims)
        out_px = ((~keep).mean(dim=t_name)) <= max_frac
        if has_dask and ref_da is not None:
            attach_lazy_mask_spec(out_px, _build_lazy_spec())
        return out_px

    if keep.ndim == 0:
        raise ValueError("scope='pixel' cannot collapse a 0D mask.")
    if isinstance(time_dim, int):
        if not (-keep.ndim <= time_dim < keep.ndim):
            raise ValueError(f"time_dim axis {time_dim} out of range for {keep.ndim}D mask.")
        axis = time_dim
    elif time_dim in ("auto", None):
        axis = 0
    else:
        raise ValueError(
            f"time_dim={time_dim!r} requires an xarray.DataArray with named dims; pass an integer axis or 'auto' for numpy.ndarray."
        )
    return ((~keep).mean(axis=axis)) <= max_frac
