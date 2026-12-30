"""CF time-axis decoding: calendars, units and fast day-number conversion."""

from __future__ import annotations

import datetime as _dt
import re
from typing import Any

import numpy as np

from marine_extremes.calendar import _CF_TIME_UNITS_RE, CF_TIME_UNITS, cf_days_to_time, time_to_cf_days

try:
    import cftime as _cftime
except ImportError:  # pragma: no cover - cftime is a standard xarray dependency
    _cftime = None

_CF_US_UNITS = "microseconds since 1970-01-01 00:00:00"
_CF_US_RE = re.compile(r"^\s*microseconds?\s+since\s+", re.IGNORECASE)
_CALENDAR_ALIASES: dict[str, str] = {
    "": "standard",
    "gregorian": "standard",
    "gregorian_calendar": "standard",
    "standard": "standard",
    "proleptic_gregorian": "proleptic_gregorian",
    "noleap": "noleap",
    "365_day": "noleap",
    "all_leap": "all_leap",
    "366_day": "all_leap",
    "360_day": "360_day",
    "julian": "julian",
    "none": "standard",
}

def _attr_str(value: Any) -> str:
    if isinstance(value, (bytes, bytearray, np.bytes_)):
        return bytes(value).decode("utf-8", errors="replace")
    return str(value)

def _norm_calendar(value: Any) -> str:
    if value is None:
        return "standard"
    key = _attr_str(value).strip().lower()
    return _CALENDAR_ALIASES.get(key, key or "standard")

class _TimeValidationError(ValueError):
    """Intra-file time ordering/value validation failed."""

def _unmasked_array(raw: Any) -> np.ndarray:
    arr = np.ma.asarray(raw)
    if np.ma.isMaskedArray(arr):
        if np.any(np.ma.getmaskarray(arr)):
            raise _TimeValidationError("Time coordinate contains fill/missing values.")
        arr = np.ma.getdata(arr)
    return np.asarray(arr)

def _cftime_ticks(dates, calendar):
    """Keep cftime axes as signed microseconds; float days lose adjacent ticks away from 1970."""
    return np.asarray(_cftime.date2num(dates, units=_CF_US_UNITS, calendar=calendar), dtype=np.int64)


def _decode_time_days(raw: Any, units: Any, calendar: Any) -> tuple[np.ndarray, str, bool]:
    arr = _unmasked_array(raw)
    if arr.ndim != 1:
        raise _TimeValidationError(f"Time coordinate must be 1-D, got shape {arr.shape}.")
    unit_s = _attr_str(units).strip() if units is not None else ""
    if _CF_TIME_UNITS_RE.match(unit_s) or _CF_US_RE.match(unit_s):
        if _cftime is None:  # pragma: no cover
            raise _TimeValidationError("CF time decoding requires cftime.")
        cal = _norm_calendar(calendar)
        try:
            arr_f = arr if arr.dtype.kind in "iu" else np.asarray(arr, dtype=np.float64)
        except (TypeError, ValueError) as exc:
            raise _TimeValidationError(f"CF time coordinate is not numeric: {exc}") from exc
        if arr_f.size == 0:
            raise _TimeValidationError("Time coordinate is empty.")
        if not np.all(np.isfinite(arr_f)):
            raise _TimeValidationError("Time coordinate contains non-finite values.")
        try:
            dates = _cftime.num2date(arr_f, units=unit_s, calendar=cal)
            days_arr = _cftime_ticks(dates, cal)
        except Exception as exc:
            raise _TimeValidationError(f"Failed to decode CF time units={unit_s!r} calendar={cal!r}: {exc}") from exc
        is_cf = True
    else:
        try:
            days_arr = np.asarray(arr, dtype=np.float64)
        except (TypeError, ValueError) as exc:
            raise _TimeValidationError(f"Time coordinate is not numeric: {exc}") from exc
        if days_arr.size == 0:
            raise _TimeValidationError("Time coordinate is empty.")
        if not np.all(np.isfinite(days_arr)):
            raise _TimeValidationError("Time coordinate contains non-finite values.")
        cal = "numeric"
        is_cf = False
    if np.any(days_arr[1:] <= days_arr[:-1]):
        raise _TimeValidationError("Time coordinate must be strictly increasing within each file.")
    return days_arr, cal, is_cf
_FAST_CF_UNITS_RE = re.compile(
    r"^\s*(days?|hours?|minutes?|mins?|seconds?|secs?|s|h|d)\s+since\s+"
    r"(\d{4})-(\d{1,2})-(\d{1,2})"
    r"(?:[T\s](\d{1,2}):(\d{2})(?::(\d{2})(?:\.(\d+))?)?)?\s*(?:Z|UTC)?\s*$",
    re.IGNORECASE,
)
_EPOCH_DATE = _dt.date(1970, 1, 1)
_UNIT_TO_DAYS_LD: dict[str, np.longdouble] = {
    "d": np.longdouble(1.0),
    "day": np.longdouble(1.0),
    "days": np.longdouble(1.0),
    "h": np.longdouble(1.0) / np.longdouble(24.0),
    "hour": np.longdouble(1.0) / np.longdouble(24.0),
    "hours": np.longdouble(1.0) / np.longdouble(24.0),
    "min": np.longdouble(1.0) / np.longdouble(1440.0),
    "mins": np.longdouble(1.0) / np.longdouble(1440.0),
    "minute": np.longdouble(1.0) / np.longdouble(1440.0),
    "minutes": np.longdouble(1.0) / np.longdouble(1440.0),
    "s": np.longdouble(1.0) / np.longdouble(86_400.0),
    "sec": np.longdouble(1.0) / np.longdouble(86_400.0),
    "secs": np.longdouble(1.0) / np.longdouble(86_400.0),
    "second": np.longdouble(1.0) / np.longdouble(86_400.0),
    "seconds": np.longdouble(1.0) / np.longdouble(86_400.0),
}

def _decode_nc_time_days_fast(
    raw: Any, units: Any, calendar: Any
) -> tuple[np.ndarray, str, bool, np.dtype[Any]] | None:
    """Fast exact CF/numeric time decoding for netCDF4 variables; returns None to delegate to xarray."""
    arr = _unmasked_array(raw)
    if arr.ndim != 1:
        raise _TimeValidationError(f"Time coordinate must be 1-D, got shape {arr.shape}.")
    if arr.size == 0:
        raise _TimeValidationError("Time coordinate is empty.")
    unit_s = _attr_str(units).strip() if units is not None else ""
    if unit_s and "since" in unit_s.lower():
        cal = _norm_calendar(calendar)
        cftime_us = _CF_US_RE.match(unit_s) and cal not in ("standard", "proleptic_gregorian")
        if not cftime_us and not _CF_TIME_UNITS_RE.match(unit_s):
            # Delegate other sub-second or exotic CF units to xarray.
            return None
        if arr.dtype.kind not in "iuf":
            return None
        if not np.all(np.isfinite(arr)):
            raise _TimeValidationError("Time coordinate contains non-finite values.")
        m = _FAST_CF_UNITS_RE.match(unit_s)
        if m is not None and cal in ("standard", "gregorian", "proleptic_gregorian"):
            unit_key = m.group(1).lower()
            unit_days = _UNIT_TO_DAYS_LD.get(unit_key)
            year, month, day = int(m.group(2)), int(m.group(3)), int(m.group(4))
            hour = int(m.group(5) or 0)
            minute = int(m.group(6) or 0)
            second = int(m.group(7) or 0)
            frac_s = m.group(8)
            if unit_days is not None and year >= 1600:
                try:
                    base_days = np.longdouble((_dt.date(year, month, day) - _EPOCH_DATE).days)
                except ValueError:
                    return None
                sec_of_day = np.longdouble(hour * 3600 + minute * 60 + second)
                if frac_s:
                    sec_of_day += np.longdouble(f"0.{frac_s}")
                origin_days = base_days + sec_of_day / np.longdouble(86_400.0)
                days_ld = origin_days + np.asarray(arr, dtype=np.longdouble) * unit_days
                if float(np.min(days_ld)) >= -135_140.0:  # >= 1600-01-01
                    if days_ld.size > 1 and not bool(np.all(np.diff(days_ld) > 0)):
                        raise _TimeValidationError("Time coordinate must be strictly increasing within each file.")
                    return days_ld, cal, True, np.dtype("datetime64[ns]")
        ticks, cal, is_cf = _decode_time_days(arr, unit_s, calendar)
        return ticks, cal, is_cf, np.dtype("datetime64[us]")
    if arr.dtype.kind not in "iuf":
        return None
    days_f64, cal, is_cf = _decode_time_days(arr, None, None)
    return days_f64, cal, is_cf, np.dtype(arr.dtype)

def _datetime64_to_cf_days(vals: np.ndarray) -> np.ndarray:
    arr = np.asarray(vals)
    if arr.size == 0:
        return np.asarray([], dtype=np.float64)
    try:
        years = arr.astype("datetime64[Y]").astype(np.int64) + 1970
        if bool(np.all((years >= 1678) & (years <= 2261))):
            ns = arr.astype("datetime64[ns]").astype(np.int64)
            return ns.astype(np.longdouble) / (np.longdouble(86_400.0) * np.longdouble(1e9))
        if bool(np.all((years >= -290_000) & (years <= 294_000))):
            us = arr.astype("datetime64[us]").astype(np.int64)
            return us.astype(np.longdouble) / (np.longdouble(86_400.0) * np.longdouble(1e6))
    except (OverflowError, ValueError, TypeError):
        pass
    return np.asarray(time_to_cf_days(arr)[0], dtype=np.float64)

def _cf_days_to_time_precise(t_days: np.ndarray, t_units: str, t_cal: str) -> np.ndarray:
    if np.asarray(t_days).dtype.kind == "i":
        return cf_days_to_time(t_days, _CF_US_UNITS, t_cal)
    days = np.asarray(t_days, dtype=np.longdouble).reshape(-1)
    if days.size == 0:
        return np.array([], dtype="datetime64[ns]")
    cal_l = str(t_cal).lower()
    can_use_dt64 = t_units == CF_TIME_UNITS and (
        cal_l == "proleptic_gregorian"
        or (cal_l in ("standard", "gregorian") and float(np.min(days)) >= -141427.0)
    )
    if can_use_dt64:
        try:
            total_sec = days * np.longdouble(86_400.0)
            sec_floor = np.floor(total_sec).astype(np.int64)
            sec_dt = sec_floor.astype("datetime64[s]")
            years = sec_dt.astype("datetime64[Y]").astype(np.int64) + 1970
            if bool(np.all((years >= 1678) & (years <= 2261))):
                ns = np.round(days * np.longdouble(86_400.0) * np.longdouble(1e9)).astype(np.int64)
                return ns.astype("datetime64[ns]")
            if bool(np.all((years >= -290_000) & (years <= 294_000))):
                us = np.round(days * np.longdouble(86_400.0) * np.longdouble(1e6)).astype(np.int64)
                return us.astype("datetime64[us]")
        except (OverflowError, ValueError, TypeError):
            pass
    return cf_days_to_time(np.asarray(days, dtype=np.float64), t_units, t_cal)
