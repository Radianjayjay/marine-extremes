"""Unified calendar encoding, period slicing, and bidirectional date/CF-time codecs."""

from __future__ import annotations

import datetime as dt
import re
import warnings
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import pandas as pd
import pyarrow as pa

# Cumulative days before each month (1-indexed month -> index month-1)
_CUM_DAYS_LEAP = np.array([0, 31, 60, 91, 121, 152, 182, 213, 244, 274, 305, 335], dtype=np.int32)
_CUM_DAYS_NOLEAP = np.array([0, 31, 59, 90, 120, 151, 181, 212, 243, 273, 304, 334], dtype=np.int32)

# Safe inclusive year range for pandas / NumPy datetime64[ns] without overflow.
PANDAS_NS_MIN_YEAR = 1678
PANDAS_NS_MAX_YEAR = 2261
CF_TIME_UNITS = "days since 1970-01-01 00:00:00"

# Calendars that cannot round-trip faithfully through proleptic-Gregorian np.datetime64
# (includes "julian" because e.g. 1900-02-29 exists in Julian even though its DOY year_len is 366).
# Explicit supported calendar table. Values are canonical lower-case spellings
# accepted from API arguments and CF ``calendar`` metadata; aliases are grouped
# by leap-year / day-count semantics so conflicting explicit vs CF calendars can
# be rejected with an actionable diagnostic.
CALENDAR_FAMILIES: dict[str, str] = {
    "standard": "gregorian",
    "gregorian": "gregorian",
    "proleptic_gregorian": "gregorian",
    "all_leap": "all_leap",
    "366_day": "all_leap",
    "noleap": "noleap",
    "365_day": "noleap",
    "360_day": "360_day",
    "julian": "julian",
}
SUPPORTED_CALENDARS: frozenset[str] = frozenset(CALENDAR_FAMILIES)
_CFTIME_CALENDAR_ALIASES: dict[str, str] = {
    "365_day": "noleap",
    "366_day": "all_leap",
    "gregorian": "standard",
}

# Calendars that cannot round-trip faithfully through proleptic-Gregorian np.datetime64
# (includes "julian" because e.g. 1900-02-29 exists in Julian even though its DOY year_len is 366).
NON_GREGORIAN_CALENDARS: frozenset[str] = frozenset({"360_day", "noleap", "365_day", "all_leap", "366_day", "julian"})

_CF_TIME_UNITS_RE = re.compile(
    r"^\s*(?:seconds?|minutes?|hours?|days?|months?|years?)\s+since\s+", re.IGNORECASE
)
_DATE_RE = re.compile(
    r"^\s*(?:([+-]?\d{4})(\d{2})(\d{2})|([+-]?\d{1,6})(?:[-/](\d{1,2})(?:[-/](\d{1,2}))?)?)"
    r"(?:[T\s]\d{2}:\d{2}(?::\d{2}(?:\.\d+)?)?(?:Z|[+-]\d{2}(?::?\d{2})?)?)?\s*$"
)
_ISO_FALLBACK_RE = re.compile(
    r"^\s*([+-]?\d{1,6})[-/](\d{1,2})[-/](\d{1,2})"
    r"(?:[T\s](\d{2}):(\d{2})(?::(\d{2})(?:\.(\d+))?)?(Z|[+-]\d{2}(?::?\d{2})?)?)?\s*$"
)
_ISO_OFFSET_SUFFIX = re.compile(r"([+-]\d{2}(?::?\d{2})?)\s*$")
_CF_ISO_TIME_RE = re.compile(
    r"^(?P<hour>\d{2}):(?P<minute>\d{2})(?::(?P<second>\d{2})(?:\.(?P<fraction>\d+))?)?"
    r"(?P<offset>Z|[+-]\d{2}(?::?\d{2})?)?$"
)

def validate_calendar(calendar: str | None, *, name: str = "calendar") -> str | None:
    """Validate a supported calendar name and return its normalized spelling.

    ``None`` means "use the axis metadata/default". Any non-string or unknown
    string raises ``ValueError`` listing the supported calendar names.
    """
    if calendar is None:
        return None
    if not isinstance(calendar, str):
        raise ValueError(
            f"{name} must be a string or None, got {calendar!r} ({type(calendar).__name__}). "
            f"Supported calendars: {', '.join(sorted(SUPPORTED_CALENDARS))}."
        )
    norm = calendar.strip().lower()
    if norm not in SUPPORTED_CALENDARS:
        raise ValueError(
            f"Unsupported {name} {calendar!r}. "
            f"Supported calendars: {', '.join(sorted(SUPPORTED_CALENDARS))}."
        )
    return norm


def _check_calendar_compatibility(explicit: str | None, other: str | None, *, source: str) -> None:
    if explicit is None or other is None:
        return
    if CALENDAR_FAMILIES[explicit] != CALENDAR_FAMILIES[other]:
        raise ValueError(
            f"Explicit calendar={explicit!r} conflicts with {source} calendar={other!r} "
            f"(families: {CALENDAR_FAMILIES[explicit]!r} vs {CALENDAR_FAMILIES[other]!r}). "
            "Pass a compatible calendar or remove the explicit calendar override."
        )


def is_non_gregorian_calendar(calendar: str | None) -> bool:
    """Return True if ``calendar`` cannot safely round-trip via proleptic-Gregorian datetime64."""
    return bool(calendar and str(calendar).strip().lower() in NON_GREGORIAN_CALENDARS)

def _years_in_ns_range(years: np.ndarray) -> bool:
    """Check whether all years fit inside Pandas/NumPy datetime64[ns] bounds [1678, 2261]."""
    if years.size == 0:
        return True
    return int(years.min()) >= PANDAS_NS_MIN_YEAR and int(years.max()) <= PANDAS_NS_MAX_YEAR

def _is_cftime_obj(obj: Any) -> bool:
    """Detect cftime datetime objects by duck typing."""
    return hasattr(obj, "calendar") and hasattr(obj, "year") and hasattr(obj, "month")

@dataclass(frozen=True)
class CalendarInfo:
    """Encoded calendar coordinates ready for the Rust engine and persistence."""

    years: np.ndarray      # int32, shape (n_time,)
    months: np.ndarray     # int16, shape (n_time,), 1..12
    days: np.ndarray       # int16, shape (n_time,), 1..31
    doys: np.ndarray       # uint16, shape (n_time,), 1..year_len
    year_len: int          # 366, 365, 360, or 12
    calendar: str          # standard, noleap, 360_day, all_leap, julian, etc.
    freq: Literal["daily", "monthly"]
    raw_time: np.ndarray   # original time coordinate values
    is_cftime: bool

    @property
    def ymd_keys(self) -> np.ndarray:
        """Sortable integer YYYYMMDD key safe across all calendars including 360_day."""
        return self.years.astype(np.int64) * 10000 + self.months.astype(np.int64) * 100 + self.days.astype(np.int64)

    def slice(self, sl: slice) -> CalendarInfo:
        """Return a contiguous sub-calendar for ``sl``."""
        return CalendarInfo(
            years=np.ascontiguousarray(self.years[sl], dtype=np.int32),
            months=np.ascontiguousarray(self.months[sl], dtype=np.int16),
            days=np.ascontiguousarray(self.days[sl], dtype=np.int16),
            doys=np.ascontiguousarray(self.doys[sl], dtype=np.uint16),
            year_len=self.year_len,
            calendar=self.calendar,
            freq=self.freq,
            raw_time=self.raw_time[sl],
            is_cftime=self.is_cftime,
        )

    def extract_period_slice(self, start: Any | None, end: Any | None) -> slice:
        """Return contiguous slice covering ``[start, end]`` or raise ValueError."""
        mask = build_period_mask(self, start, end)
        idx = np.flatnonzero(mask)
        if idx.size == 0:
            raise ValueError("Detection period selected zero time steps.")
        lo, hi = int(idx[0]), int(idx[-1]) + 1
        if not np.all(mask[lo:hi]):
            raise ValueError("Detection time range must be contiguous.")
        for bound, i in ((start, 0), (end, -1)):
            if bound is None:
                continue
            # Compare at the requested precision, including month-stamped monthly data.
            match = _DATE_RE.match(bound) if isinstance(bound, str) else None
            year_only = isinstance(bound, (int, np.integer)) or (match and match[4] and not match[5])
            month_only = self.freq == "monthly" or (match and match[5] and not match[6])
            scale = 10000 if year_only else 100 if month_only else 1
            requested = date_to_ymd_key(bound, is_end=i == -1) // scale
            edge = (int(self.years[i]) * 10000 + int(self.months[i]) * 100 + int(self.days[i])) // scale
            if (i == 0 and requested < edge) or (i == -1 and requested > edge):
                warnings.warn(
                    f"Requested period {start!r} to {end!r} clipped to available data "
                    f"({self.raw_time[lo]} to {self.raw_time[hi - 1]}).",
                    stacklevel=3,
                )
                break
        return slice(lo, hi)

    def slice_with_window_buffer(self, start: Any | None, end: Any | None, window_half_width: int) -> tuple[slice, np.ndarray]:
        """Return minimal contiguous time slice covering ``[start, end]`` plus ``+/- window_half_width``."""
        in_period = build_period_mask(self, start, end)
        idx = np.flatnonzero(in_period)
        if idx.size == 0:
            raise ValueError("Climatology period selected zero time steps.")
        lo = max(0, int(idx[0]) - int(window_half_width))
        hi = min(in_period.shape[0], int(idx[-1]) + int(window_half_width) + 1)
        return slice(lo, hi), np.ascontiguousarray(in_period[lo:hi], dtype=np.uint8)

def _check_contiguous_steps(
    years: np.ndarray, months: np.ndarray, days: np.ndarray, doys: np.ndarray, raw: np.ndarray,
    cal_norm: str, freq: Literal["daily", "monthly"], is_cftime: bool,
) -> None:
    """Reject missing calendar days or months that would skew index-based durations/windows."""
    if years.size <= 1:
        return
    if freq == "monthly":
        ords = years.astype(np.int64) * 12 + months.astype(np.int64)
        diffs = np.diff(ords)
        bad = np.flatnonzero(diffs != 1)
        if bad.size:
            i = int(bad[0])
            missing = int(np.sum(diffs[bad] - 1))
            raise ValueError(
                f"freq='monthly' time axis has {missing} missing calendar month(s) "
                f"(first gap: {years[i]:04d}-{months[i]:02d} to {years[i + 1]:04d}-{months[i + 1]:02d}). "
                "Reindex to a complete monthly grid filled with NaN first (e.g., ds.resample(time='1MS').asfreq())."
            )
        return

    if cal_norm == "360_day":
        ords = years.astype(np.int64) * 360 + (months.astype(np.int64) - 1) * 30 + (days.astype(np.int64) - 1)
    elif cal_norm in ("noleap", "365_day"):
        ords = years.astype(np.int64) * 365 + (doys.astype(np.int64) - 1)
    elif cal_norm in ("all_leap", "366_day"):
        ords = years.astype(np.int64) * 366 + (doys.astype(np.int64) - 1)
    elif not is_cftime and np.issubdtype(raw.dtype, np.datetime64):
        ords = raw.astype("datetime64[D]").astype(np.int64)
    elif is_cftime:
        import cftime

        midnights = [cftime.datetime(int(y), int(m), int(d), calendar=cal_norm) for y, m, d in zip(years, months, days, strict=False)]
        nums = np.asarray(cftime.date2num(midnights, units=CF_TIME_UNITS, calendar=cal_norm), dtype=np.float64)
        ords = np.rint(nums).astype(np.int64)
    else:
        ords = np.fromiter((t.toordinal() for t in raw), dtype=np.int64, count=raw.size)

    diffs = np.diff(ords)
    bad = np.flatnonzero(diffs != 1)
    if bad.size:
        i = int(bad[0])
        missing = int(np.sum(diffs[bad] - 1))
        raise ValueError(
            f"freq='daily' time axis has {missing} missing calendar day(s) "
            f"(first gap: {years[i]:04d}-{months[i]:02d}-{days[i]:02d} to "
            f"{years[i + 1]:04d}-{months[i + 1]:02d}-{days[i + 1]:02d}). "
            "Reindex to a complete daily grid filled with NaN first (e.g., ds.resample(time='1D').asfreq())."
        )

def _check_strictly_increasing(raw: np.ndarray, vectorized: bool) -> None:
    """Reject unsorted or duplicate timestamps before indexing."""
    if raw.size <= 1:
        return
    bad = bool(np.any(raw[1:] <= raw[:-1])) if vectorized else any(raw[i] <= raw[i - 1] for i in range(1, raw.size))
    if bad:
        raise ValueError("time axis must be strictly increasing without duplicate timestamps")

def _validate_ymd_sequence(vals: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Validate 8-digit YYYYMMDD integers and return their (year, month, day) components."""
    vals_i = np.asarray(vals, dtype=np.int64)
    yr_i, mo_i, dy_i = vals_i // 10000, (vals_i % 10000) // 100, vals_i % 100
    if not (np.all((vals_i >= 10000101) & (vals_i <= 99991231)) and np.all((mo_i >= 1) & (mo_i <= 12)) and np.all((dy_i >= 1) & (dy_i <= 31))):
        raise ValueError("Numeric time axis requires CF '<unit> since ...' units or valid 8-digit YYYYMMDD integers.")
    return yr_i, mo_i, dy_i

def _extract_ymd_from_objects(objs: Any, count: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract contiguous (year, month, day) integer arrays from Python/cftime date objects."""
    years = np.fromiter((t.year for t in objs), dtype=np.int32, count=count)
    months = np.fromiter((t.month for t in objs), dtype=np.int16, count=count)
    days = np.fromiter((t.day for t in objs), dtype=np.int16, count=count)
    return years, months, days

def _ymd_from_datetime64(raw: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract int32 years and int16 months/days from a strictly increasing ``datetime64`` array."""
    try:
        idx = pd.DatetimeIndex(raw)
        return (idx.year.to_numpy(dtype=np.int32), idx.month.to_numpy(dtype=np.int16), idx.day.to_numpy(dtype=np.int16))
    except (OverflowError, pd.errors.OutOfBoundsDatetime):
        # Safe fallback for CMIP6/paleo/5-digit datetime64 outside pandas ns range
        d_strs = np.datetime_as_string(raw, unit="D")
        years, months, days = np.empty(raw.size, dtype=np.int32), np.empty(raw.size, dtype=np.int16), np.empty(raw.size, dtype=np.int16)
        for i, ds in enumerate(d_strs):
            s = str(ds).lstrip("+")
            neg = s.startswith("-")
            parts = (s[1:] if neg else s).split("-")
            years[i] = -int(parts[0]) if neg else int(parts[0])
            months[i] = int(parts[1])
            days[i] = int(parts[2])
        return years, months, days

def _extract_cf_time_attrs(time_values: Any) -> tuple[str | None, str | None]:
    """Read optional CF ``units`` and ``calendar`` attrs before ``np.asarray`` strips them."""
    cf_units: str | None = None
    cf_cal: str | None = None
    for src in (getattr(time_values, "attrs", None), getattr(time_values, "encoding", None)):
        if isinstance(src, dict):
            if cf_units is None and src.get("units") is not None:
                cf_units = str(src["units"]).strip()
            if src.get("calendar") is not None:
                declared = validate_calendar(src["calendar"], name="CF metadata calendar")
                _check_calendar_compatibility(cf_cal, declared, source="CF encoding")
                cf_cal = cf_cal or declared
    return cf_units, cf_cal

def _offset_minutes(offset: str) -> int:
    hours, minutes = int(offset[1:3]), int(offset[3:].lstrip(":") or 0)
    if hours > 23 or minutes > 59:
        raise ValueError(f"Invalid ISO timezone offset '{offset}'")
    return (hours * 60 + minutes) * (1 if offset[0] == "+" else -1)


def format_year(year: int) -> str:
    return f"-{abs(year):04d}" if year < 0 else f"{year:04d}"


def _parse_iso_strings_to_dt64(strs: list[str]) -> np.ndarray:
    """Parse date/datetime string arrays across both in-range ns and out-of-ns years."""
    # pandas can silently normalize invalid minutes into additional hours.
    for s in strs:
        if ":" in s and (match := _ISO_OFFSET_SUFFIX.search(s)):
            _offset_minutes(match[1])
    try:
        # pandas can drop the minus sign on a short year (legacy '-050').
        if any(s.lstrip().startswith("-") for s in strs):
            raise ValueError("signed year")
        try:
            idx = pd.to_datetime(strs, format="mixed")
        except (OverflowError, pd.errors.OutOfBoundsDatetime):
            raise
        except ValueError:
            idx = pd.to_datetime(strs, format="mixed", utc=True)
        if getattr(idx, "dtype", None) == np.dtype(object):
            idx = pd.to_datetime(strs, format="mixed", utc=True)
    except (OverflowError, pd.errors.OutOfBoundsDatetime, ValueError):
        parsed = []
        fractions = []
        for s in strs:
            m_iso = _ISO_FALLBACK_RE.match(str(s))
            if m_iso:
                yy, mo, dd, hh, mm, ss, fraction, tz = m_iso.groups()
                fractions.append(int(((fraction or "") + "000000000")[:9]))
                dt_s = np.datetime64(f"{format_year(int(yy))}-{int(mo):02d}-{int(dd):02d}T{int(hh or 0):02d}:{int(mm or 0):02d}:{int(ss or 0):02d}", "s")
                if tz and tz != "Z":
                    dt_s -= np.timedelta64(_offset_minutes(tz), "m")
                parsed.append(dt_s)
            else:
                fractions.append(0)
                key = date_to_ymd_key(s)
                y, m, d = key // 10000, (key % 10000) // 100, key % 100
                parsed.append(np.datetime64(f"{format_year(y)}-{m:02d}-{d:02d}T00:00:00", "s"))
        seconds = np.array(parsed, dtype="datetime64[s]")
        if not any(fractions):
            return seconds
        # A common resolution must accommodate the full date range without wrapping.
        nanos = np.asarray(fractions)
        for unit, scale in (("ms", 1_000_000), ("us", 1_000), ("ns", 1)):
            if not np.any(nanos % scale):
                result = seconds + (nanos // scale).astype(f"timedelta64[{unit}]")
                if np.array_equal(result.astype("datetime64[s]"), seconds):
                    return result
                break
        raise ValueError("Fractional time precision exceeds the datetime64 range for these dates.") from None
    if idx.isna().any():
        raise ValueError("time axis contains NaT values")
    if idx.tz is not None:
        idx = idx.tz_convert("UTC").tz_localize(None)
    return idx.to_numpy()

def encode_reference_axis(coord, freq, fallback: str | None) -> CalendarInfo:
    """A labeled reference supplies its own calendar independently of the target."""
    raw = np.asarray(coord)
    labeled = (raw.dtype.kind == "M" or "calendar" in getattr(coord, "attrs", {})
               or "calendar" in getattr(coord, "encoding", {}) or (raw.size and hasattr(raw.flat[0], "calendar")))
    return encode_time_axis(coord, freq=freq, calendar=None if labeled else fallback)


def encode_time_axis(
    time_values: Any, freq: Literal["daily", "monthly"] = "daily", calendar: str | None = None, check_freq_unique: bool = True,
) -> CalendarInfo:
    """Encode numpy/pandas/cftime/numeric/YYYYMMDD/ISO/Python datetime time axes into contiguous integer arrays for Rust."""
    if freq not in ("daily", "monthly"):
        raise ValueError(f"freq must be 'daily' or 'monthly', got '{freq}'")

    explicit_cal = validate_calendar(calendar, name="calendar")
    cf_units, cf_cal = _extract_cf_time_attrs(time_values)
    _check_calendar_compatibility(explicit_cal, cf_cal, source="CF metadata")
    if isinstance(time_values, pd.DatetimeIndex) and time_values.tz is not None:
        time_values = time_values.tz_convert("UTC").tz_localize(None)

    raw = np.asarray(time_values.values if hasattr(time_values, "values") else time_values)
    if raw.ndim != 1 or raw.size == 0:
        raise ValueError("time axis must be a non-empty 1D sequence")

    is_cftime = False
    detected_cal = explicit_cal or cf_cal

    if np.issubdtype(raw.dtype, np.datetime64):
        if np.isnat(raw).any():
            raise ValueError("time axis contains NaT values")
        _check_strictly_increasing(raw, vectorized=True)
        years, months, days = _ymd_from_datetime64(raw)
    elif np.issubdtype(raw.dtype, np.bool_):
        raise ValueError("time axis cannot have boolean dtype")
    elif np.issubdtype(raw.dtype, np.number):
        if np.issubdtype(raw.dtype, np.floating) and not np.all(np.isfinite(raw)):
            raise ValueError("time axis contains missing/NaT values")
        if cf_units is not None and _CF_TIME_UNITS_RE.match(cf_units):
            try:
                import cftime
            except ImportError as exc:
                raise ImportError(f"cftime is required to decode numeric CF time coordinates ('{cf_units}').") from exc
            eff_cal = detected_cal or "standard"
            cftime_cal = _CFTIME_CALENDAR_ALIASES.get(eff_cal, eff_cal)
            decoded = np.asarray(cftime.num2date(raw, units=cf_units, calendar=cftime_cal), dtype=object)
            _check_strictly_increasing(decoded, vectorized=False)
            years, months, days = _extract_ymd_from_objects(decoded, decoded.size)
            if not is_non_gregorian_calendar(eff_cal) and _years_in_ns_range(years):
                iso = [
                    f"{t.year:04d}-{t.month:02d}-{t.day:02d}T{t.hour:02d}:{t.minute:02d}:{t.second:02d}.{int(getattr(t, 'microsecond', 0)):06d}"
                    for t in decoded
                ]
                raw = np.array(iso, dtype="datetime64[ns]")
            else:
                raw = decoded
                is_cftime = True
                detected_cal = detected_cal or eff_cal
        elif np.issubdtype(raw.dtype, np.integer):
            vals_i = raw.astype(np.int64, copy=False)
            yr_i, mo_i, dy_i = _validate_ymd_sequence(vals_i)
            _check_strictly_increasing(vals_i, vectorized=True)
            if is_non_gregorian_calendar(detected_cal):
                import cftime

                raw = np.array([
                    cftime.datetime(int(y), int(m), int(d), calendar=detected_cal.lower())
                    for y, m, d in zip(yr_i, mo_i, dy_i, strict=True)
                ])
                years, months, days = yr_i, mo_i, dy_i
                is_cftime = True
            else:
                iso = [f"{int(y):04d}-{int(m):02d}-{int(d):02d}" for y, m, d in zip(yr_i, mo_i, dy_i, strict=False)]
                target_dt = "datetime64[ns]" if _years_in_ns_range(yr_i) else "datetime64[s]"
                try:
                    raw = np.array(iso, dtype=target_dt)
                except ValueError as exc:
                    raise ValueError("Numeric time axis requires CF '<unit> since ...' units or valid 8-digit YYYYMMDD integers.") from exc
                years, months, days = _ymd_from_datetime64(raw)
        else:
            raise ValueError("Numeric time axis requires CF '<unit> since ...' units or valid 8-digit YYYYMMDD integers.")
    else:
        if any(t is None or t is pd.NaT or (isinstance(t, (float, np.floating)) and np.isnan(t)) for t in raw):
            raise ValueError("time axis contains missing/NaT values")
        first = raw[0]
        if _is_cftime_obj(first):
            is_cftime = True
            obj_cal = validate_calendar(
                str(getattr(first, "calendar", "standard")).lower(),
                name="cftime object calendar",
            )
            _check_calendar_compatibility(detected_cal, obj_cal, source="cftime object")
            for other in {getattr(t, "calendar", None) for t in raw}:
                _check_calendar_compatibility(obj_cal, validate_calendar(other, name="cftime calendar"), source="cftime object")
            _check_strictly_increasing(raw, vectorized=False)
            if detected_cal is None:
                detected_cal = obj_cal
            years, months, days = _extract_ymd_from_objects(raw, raw.size)
        elif isinstance(first, (dt.date, dt.datetime, pd.Timestamp)):
            if any(pd.isna(t) for t in raw):
                raise ValueError("time axis contains NaT values")
            has_tz = any(getattr(t, "tzinfo", None) is not None for t in raw)
            if has_tz:
                norm_objs = [t.astimezone(dt.UTC).replace(tzinfo=None) if getattr(t, "tzinfo", None) is not None else (t if isinstance(t, dt.datetime) else dt.datetime(t.year, t.month, t.day)) for t in raw]
                yrs_tmp = np.fromiter((t.year for t in norm_objs), dtype=np.int64, count=len(norm_objs))
                dt_tgt = "datetime64[ns]" if _years_in_ns_range(yrs_tmp) else "datetime64[s]"
                raw = np.array(norm_objs, dtype=dt_tgt)
                _check_strictly_increasing(raw, vectorized=True)
                years, months, days = _ymd_from_datetime64(raw)
            else:
                _check_strictly_increasing(raw, vectorized=False)
                years, months, days = _extract_ymd_from_objects(raw, raw.size)
        elif isinstance(first, (str, bytes, bytearray, np.bytes_)) or raw.dtype.kind in ("U", "S", "T"):
            strs = [x.decode("utf-8") if isinstance(x, (bytes, bytearray, np.bytes_)) else str(x) for x in raw]
            cal_hint = detected_cal.lower() if detected_cal is not None else None
            if cal_hint in ("360_day", "noleap", "365_day", "all_leap", "366_day", "julian"):
                import cftime

                cftime_objs = []
                for s in strs:
                    s_clean = s.strip()
                    m = _DATE_RE.match(s_clean)
                    if not m:
                        raise ValueError(f"Could not parse ISO date string '{s}' for calendar '{cal_hint}'")
                    if m.group(1) is not None:
                        y, mo, d = int(m.group(1)), int(m.group(2)), int(m.group(3))
                    else:
                        y = int(m.group(4))
                        mo = int(m.group(5)) if m.group(5) is not None else 1
                        d = int(m.group(6)) if m.group(6) is not None else 1
                    hh = mm = ss = microsecond = 0
                    offset = None
                    if "T" in s_clean or " " in s_clean:
                        time_part = s_clean.split("T", 1)[1] if "T" in s_clean else s_clean.split(" ", 1)[1]
                        tm = _CF_ISO_TIME_RE.fullmatch(time_part)
                        if tm is None:
                            raise ValueError(f"Could not parse ISO date string '{s}' for calendar '{cal_hint}'")
                        hh, mm = int(tm["hour"]), int(tm["minute"])
                        ss = int(tm["second"] or 0)
                        fraction = tm["fraction"] or ""
                        microsecond = int((fraction + "000000")[:6])
                        offset = tm["offset"]
                    value = cftime.datetime(
                        y, mo, d, hh, mm, ss, microsecond=microsecond, calendar=cal_hint
                    )
                    if offset and offset != "Z":
                        value -= dt.timedelta(minutes=_offset_minutes(offset))
                    cftime_objs.append(value)
                raw = np.empty(len(cftime_objs), dtype=object)
                raw[:] = cftime_objs
                is_cftime = True
                _check_strictly_increasing(raw, vectorized=False)
                years, months, days = _extract_ymd_from_objects(raw, raw.size)
            else:
                raw = _parse_iso_strings_to_dt64(strs)
                _check_strictly_increasing(raw, vectorized=True)
                years, months, days = _ymd_from_datetime64(raw)
        else:
            idx = pd.DatetimeIndex(raw)
            if idx.isna().any():
                raise ValueError("time axis contains NaT values")
            if idx.tz is not None:
                idx = idx.tz_convert("UTC").tz_localize(None)
            raw = idx.to_numpy()
            _check_strictly_increasing(raw, vectorized=True)
            years = idx.year.to_numpy(dtype=np.int32)
            months = idx.month.to_numpy(dtype=np.int16)
            days = idx.day.to_numpy(dtype=np.int16)

    cal_norm = (detected_cal or "standard").lower()
    if cal_norm not in SUPPORTED_CALENDARS:
        raise ValueError(
            f"Unsupported calendar {cal_norm!r}. "
            f"Supported calendars: {', '.join(sorted(SUPPORTED_CALENDARS))}."
        )

    if cal_norm == "360_day" and np.any(days > 30):
        raise ValueError("360_day calendar cannot contain day > 30")
    if cal_norm in ("noleap", "365_day") and np.any((months == 2) & (days == 29)):
        raise ValueError(f"Calendar '{cal_norm}' cannot contain February 29")

    if freq == "monthly":
        ym = years.astype(np.int64) * 12 + months.astype(np.int64)
        if check_freq_unique and ym.size > 1 and np.any(ym[1:] <= ym[:-1]):
            raise ValueError("freq='monthly' requires strictly increasing unique (year, month) time steps (got multiple timestamps in the same month).")
        year_len = 12
        doys = months.astype(np.uint16)
    else:
        ymd = years.astype(np.int64) * 10000 + months.astype(np.int64) * 100 + days.astype(np.int64)
        if check_freq_unique and ymd.size > 1 and np.any(ymd[1:] <= ymd[:-1]):
            raise ValueError("freq='daily' requires strictly increasing unique calendar dates (got multiple timestamps on the same calendar day; resample sub-daily data to daily first).")
        if cal_norm == "360_day":
            year_len = 360
            doys = ((months.astype(np.int32) - 1) * 30 + days.astype(np.int32)).astype(np.uint16)
        elif cal_norm in ("noleap", "365_day"):
            year_len = 365
            doys = (_CUM_DAYS_NOLEAP[months - 1] + days.astype(np.int32)).astype(np.uint16)
        else:  # all_leap/366_day and standard/gregorian/proleptic_gregorian/julian (DOY 60 reserved for Feb 29)
            year_len = 366
            doys = (_CUM_DAYS_LEAP[months - 1] + days.astype(np.int32)).astype(np.uint16)

    if int(doys.min()) < 1 or int(doys.max()) > year_len:
        raise ValueError(f"Encoded DOY out of bounds [1, {year_len}] for calendar '{cal_norm}' and freq '{freq}'")

    if check_freq_unique:
        _check_contiguous_steps(years, months, days, doys, raw, cal_norm, freq, is_cftime)

    return CalendarInfo(
        years=np.ascontiguousarray(years, dtype=np.int32),
        months=np.ascontiguousarray(months, dtype=np.int16),
        days=np.ascontiguousarray(days, dtype=np.int16),
        doys=np.ascontiguousarray(doys, dtype=np.uint16),
        year_len=year_len,
        calendar=cal_norm,
        freq=freq,
        raw_time=raw,
        is_cftime=is_cftime,
    )

def date_to_ymd_key(val: Any, *, is_end: bool = False) -> int:
    """Convert a scalar date specifier to an integer YYYYMMDD key without Gregorian-only crashes."""
    if isinstance(val, bool):
        raise TypeError("Unsupported date bound type: bool")
    if isinstance(val, (int, np.integer)):
        return int(val) * 10000 + (1231 if is_end else 101)
    if isinstance(val, str):
        m = _DATE_RE.match(val)
        if not m:
            raise ValueError(f"Could not parse date string: '{val}'")
        if m.group(1) is not None:
            y, mo, d = int(m.group(1)), int(m.group(2)), int(m.group(3))
        else:
            y = int(m.group(4))
            mo = int(m.group(5)) if m.group(5) is not None else (12 if is_end else 1)
            d = int(m.group(6)) if m.group(6) is not None else (31 if is_end else 1)
        if not (1 <= mo <= 12) or not (1 <= d <= 31):
            raise ValueError(f"Invalid calendar month/day in date string: '{val}'")
        return y * 10000 + mo * 100 + d
    if isinstance(val, np.datetime64):
        if np.isnat(val):
            raise ValueError("Date bound cannot be NaT")
        s = str(np.datetime_as_string(val, unit="D")).lstrip("+")
        neg = s.startswith("-")
        parts = (s[1:] if neg else s).split("-")
        y = -int(parts[0]) if neg else int(parts[0])
        return y * 10000 + int(parts[1]) * 100 + int(parts[2])
    if hasattr(val, "year") and hasattr(val, "month") and hasattr(val, "day"):
        return int(val.year) * 10000 + int(val.month) * 100 + int(val.day)
    raise TypeError(f"Unsupported date bound type: {type(val)!r}")

def build_period_mask(cal: CalendarInfo, start: Any | None = None, end: Any | None = None) -> np.ndarray:
    """Build a contiguous uint8 mask (1 inside [start, end], 0 outside)."""
    keys = cal.ymd_keys
    mask = np.ones(keys.shape[0], dtype=bool)
    if start is not None:
        mask &= keys >= date_to_ymd_key(start, is_end=False)
    if end is not None:
        mask &= keys <= date_to_ymd_key(end, is_end=True)
    return np.ascontiguousarray(mask.astype(np.uint8))

def datetime64_resolution(raw_time: np.ndarray, is_cftime: bool) -> Literal["cftime", "ns", "s"]:
    """Determine a consistent date column resolution from the full ``raw_time`` axis."""
    if is_cftime:
        return "cftime"
    if raw_time.size == 0:
        return "ns"
    if np.issubdtype(raw_time.dtype, np.datetime64):
        yrs = raw_time.astype("datetime64[Y]").astype(np.int64) + 1970
        return "ns" if _years_in_ns_range(yrs) else "s"
    first = raw_time[0]
    if hasattr(first, "year"):
        yrs = np.fromiter((int(t.year) for t in raw_time), dtype=np.int64, count=raw_time.size)
        return "ns" if _years_in_ns_range(yrs) else "s"
    return "ns"

def coerce_time_for_zarr(det_time: np.ndarray) -> np.ndarray:
    """Coerce time arrays to Zarr/xarray-safe representations (incl. out-of-range years)."""
    arr = det_time
    if arr.dtype == object and arr.size > 0 and not hasattr(arr[0], "calendar"):
        dt_s = np.asarray(arr, dtype="datetime64[s]")
        yrs = dt_s.astype("datetime64[Y]").astype(np.int64) + 1970
        arr = dt_s.astype("datetime64[ns]") if _years_in_ns_range(yrs) else dt_s
    if np.issubdtype(arr.dtype, np.datetime64) and arr.size > 0:
        dt_s = arr.astype("datetime64[s]", copy=False)
        yrs = dt_s.astype("datetime64[Y]").astype(np.int64) + 1970
        if int(yrs.min()) < 1 or int(yrs.max()) > 9999:
            import cftime

            # xarray's Zarr/CF encoder falls back to cftime.date2num for years outside 1..9999,
            # which rejects raw datetime64 ints unless given cftime objects directly.
            unit_code = np.datetime_data(arr.dtype)[0]
            has_subsec = unit_code not in ("Y", "M", "W", "D", "h", "m", "s") and not bool(
                np.array_equal(arr, dt_s)
            )
            dt_src = arr.astype("datetime64[us]") if has_subsec else dt_s
            cft = []
            for st in np.datetime_as_string(dt_src, unit="us" if has_subsec else "s"):
                date_p, time_p = str(st).split("T")
                neg = date_p.startswith("-")
                dp = date_p[1:] if neg else date_p
                yp, mp, dp_day = dp.split("-")
                if "." in time_p:
                    hms, frac = time_p.split(".", 1)
                    us_val = int(frac.ljust(6, "0")[:6])
                else:
                    hms, us_val = time_p, 0
                hh, mm, ss = hms.split(":")
                cft.append(
                    cftime.DatetimeProlepticGregorian(
                        -int(yp) if neg else int(yp), int(mp), int(dp_day), int(hh), int(mm), int(ss), us_val
                    )
                )
            return np.asarray(cft, dtype=object)
    return arr

def format_date_column(raw_time: np.ndarray, indices: np.ndarray, is_cftime: bool) -> Any:
    """Map integer time indices to uniform date-only midnight values or cftime ISO strings."""
    res = datetime64_resolution(raw_time, is_cftime)
    if res == "cftime":
        if indices.size == 0:
            return pa.array([], type=pa.string())
        selected = raw_time[indices]
        return pa.array([f"{format_year(t.year)}-{t.month:02d}-{t.day:02d}" for t in selected], type=pa.string())
    target_dtype = f"datetime64[{res}]"
    if indices.size == 0:
        return np.array([], dtype=target_dtype)
    selected = raw_time[indices]
    if np.issubdtype(selected.dtype, np.datetime64):
        return selected.astype("datetime64[D]").astype(target_dtype, copy=False)
    return np.array([f"{format_year(t.year)}-{t.month:02d}-{t.day:02d}" for t in selected], dtype=target_dtype)

def date_keys(arr: Any) -> np.ndarray:
    """Chronological year * 10000 + MMDD keys, including within negative years."""
    if len(arr) == 0:
        return np.array([], dtype=np.int64)
    np_arr = arr.to_numpy(zero_copy_only=False) if isinstance(arr, (pa.Array, pa.ChunkedArray)) else np.asarray(arr)
    if np.issubdtype(np_arr.dtype, np.datetime64):
        y, m, d = _ymd_from_datetime64(np_arr.astype("datetime64[s]", copy=False))
        return y.astype(np.int64) * 10000 + m * 100 + d
    return np.fromiter((date_to_ymd_key(s if hasattr(s, "year") else str(s)) for s in np_arr), dtype=np.int64, count=len(np_arr))


def keys_to_yyyymmdd(keys: np.ndarray) -> np.ndarray:
    """Sign the entire YYYYMMDD magnitude for storage, never for sorting."""
    out = keys.copy()
    neg = out < 0
    out[neg] -= 2 * (out[neg] % 10000)
    limits = np.iinfo(np.int32)
    if np.any(out < limits.min) or np.any(out > limits.max):
        raise OverflowError("Event date exceeds the int32 YYYYMMDD storage range")
    return out.astype(np.int32)


def dates_to_yyyymmdd(arr: Any) -> np.ndarray:
    """Convert a date column to signed int32 YYYYMMDD for export."""
    return keys_to_yyyymmdd(date_keys(arr))


def yyyymmdd_key(value: int) -> int:
    """Restore chronological order for signed entries, including legacy rows."""
    return value + 2 * (-value % 10000) if value < 0 and -value % 10000 <= 1231 else value

def yyyymmdd_to_dates(vals: np.ndarray, *, calendar: str | None = None, date_resolution: str | None = None) -> np.ndarray | pa.Array:
    """Convert int32 YYYYMMDD back to datetime64[ns]/datetime64[s] or ISO strings consistently."""
    vals = np.asarray(vals, dtype=np.int64)
    # Legacy files stored negative keys directly: their absolute suffix is
    # 8769..9899, disjoint from the 0101..1231 suffix of signed YYYYMMDD.
    if np.any(vals < 0):
        vals = vals.copy()
        vals[vals < 0] = [yyyymmdd_key(int(v)) for v in vals[vals < 0]]
    use_str = is_non_gregorian_calendar(calendar) or date_resolution == "cftime"
    if vals.size == 0:
        if use_str:
            return pa.array([], type=pa.string())
        return np.array([], dtype="datetime64[s]" if date_resolution == "s" else "datetime64[ns]")
    y = vals // 10000
    m = (vals % 10000) // 100
    d = vals % 100
    iso = [f"{format_year(int(yi))}-{int(mi):02d}-{int(di):02d}" for yi, mi, di in zip(y, m, d, strict=False)]
    if use_str:
        return pa.array(iso, type=pa.string())
    target_dtype = "datetime64[s]" if (date_resolution == "s" or not _years_in_ns_range(y)) else "datetime64[ns]"
    try:
        return np.array(iso, dtype=target_dtype)
    except Exception:
        return pa.array(iso, type=pa.string())

def parse_csv_date_series(series: pd.Series, *, calendar: str | None = None, date_resolution: str | None = None) -> Any:
    """Decode a CSV date Series using the single calendar/resolution rule."""
    use_str = is_non_gregorian_calendar(calendar) or date_resolution == "cftime"
    if len(series) == 0:
        if use_str:
            return pd.Series([], dtype="string")
        return pd.Series([], dtype="datetime64[s]" if date_resolution == "s" else "datetime64[ns]")
    if pd.api.types.is_integer_dtype(series):
        return yyyymmdd_to_dates(series.to_numpy(dtype=np.int64), calendar=calendar, date_resolution=date_resolution)
    if use_str:
        return series.astype("string")
    if series.astype(str).str.startswith("-").any():
        try:
            return _parse_iso_strings_to_dt64(series.astype(str).tolist())
        except ValueError:
            return series.astype("string")
    if date_resolution == "s":
        try:
            return np.array(series.astype(str).tolist(), dtype="datetime64[s]")
        except Exception:
            return series.astype("string")
    try:
        parsed = pd.to_datetime(series, format="mixed")
        if parsed.isna().any():
            return series.astype("string")
        if date_resolution == "ns":
            return parsed.astype("datetime64[ns]")
        yrs = parsed.dt.year.to_numpy(dtype=np.int64)
        return parsed.astype("datetime64[ns]" if _years_in_ns_range(yrs) else "datetime64[s]")
    except Exception:
        try:
            arr = np.array(series.astype(str).tolist(), dtype="datetime64[s]")
            if np.isnat(arr).any():
                return series.astype("string")
            return arr
        except Exception:
            return series.astype("string")

_CF_EPOCH_DT64_UNITS: dict[str, tuple[str, float]] = {
    "seconds since 1970-01-01 00:00:00": ("s", 86_400.0),
    "milliseconds since 1970-01-01 00:00:00": ("ms", 86_400_000.0),
    "microseconds since 1970-01-01 00:00:00": ("us", 86_400_000_000.0),
    "nanoseconds since 1970-01-01 00:00:00": ("ns", 86_400_000_000_000.0),
}
_F64_EXACT_INT_MAX = (1 << 53) - 1


def time_to_cf_days(raw_time: np.ndarray) -> tuple[np.ndarray, str, str]:
    """Encode a 1D time array into float64 numeric days."""
    if raw_time.size == 0:
        return np.array([], dtype=np.float64), CF_TIME_UNITS, "proleptic_gregorian"
    if np.issubdtype(raw_time.dtype, np.datetime64):
        secs = raw_time.astype("datetime64[s]").astype(np.int64)
        return (secs / 86_400.0).astype(np.float64), CF_TIME_UNITS, "proleptic_gregorian"
    first = raw_time[0]
    if hasattr(first, "calendar"):
        import cftime

        cal = str(first.calendar)
        days = cftime.date2num(raw_time, units=CF_TIME_UNITS, calendar=cal)
        return np.asarray(days, dtype=np.float64), CF_TIME_UNITS, cal
    secs = np.asarray(raw_time, dtype="datetime64[s]").astype(np.int64)
    return (secs / 86_400.0).astype(np.float64), CF_TIME_UNITS, "proleptic_gregorian"


def encode_cf_time_for_storage(raw_time: np.ndarray) -> tuple[np.ndarray, str, str]:
    """Encode a 1D time coordinate for lossless NetCDF/MAT/NPZ round-tripping, preserving subseconds."""
    if raw_time.size == 0:
        return np.array([], dtype=np.float64), CF_TIME_UNITS, "proleptic_gregorian"
    if np.issubdtype(raw_time.dtype, np.datetime64):
        unit_code = np.datetime_data(raw_time.dtype)[0]
        if unit_code in ("Y", "M", "W", "D", "h", "m", "s") or bool(np.array_equal(raw_time, raw_time.astype("datetime64[s]"))):
            secs = raw_time.astype("datetime64[s]").astype(np.int64)
            return (secs / 86_400.0).astype(np.float64), CF_TIME_UNITS, "proleptic_gregorian"
        for dt_unit, cf_unit in (
            ("ms", "milliseconds since 1970-01-01 00:00:00"),
            ("us", "microseconds since 1970-01-01 00:00:00"),
            ("ns", "nanoseconds since 1970-01-01 00:00:00"),
        ):
            casted = raw_time.astype(f"datetime64[{dt_unit}]")
            if bool(np.array_equal(casted, raw_time)):
                vals = casted.astype(np.int64)
                if not bool(np.array_equal(vals.astype(f"datetime64[{dt_unit}]"), raw_time)):
                    continue
                return vals, cf_unit, "proleptic_gregorian"
        raise ValueError(
            "Subsecond time coordinate exceeds the exact representable range for CF storage."
        )
    first = raw_time[0]
    if hasattr(first, "calendar"):
        import cftime

        cal = str(first.calendar)
        micros = [int(getattr(x, "microsecond", 0)) for x in raw_time]
        has_time_of_day = any(
            int(getattr(x, "hour", 0)) or int(getattr(x, "minute", 0)) or int(getattr(x, "second", 0))
            for x in raw_time
        )
        if any(micros):
            unit = (
                "milliseconds since 1970-01-01 00:00:00"
                if all(m % 1000 == 0 for m in micros)
                else "microseconds since 1970-01-01 00:00:00"
            )
            vals = np.asarray(cftime.date2num(raw_time, units=unit, calendar=cal))
            if vals.dtype.kind == "i":
                return vals.astype(np.int64), unit, cal
            return np.asarray(vals, dtype=np.float64), unit, cal
        if has_time_of_day:
            unit = "seconds since 1970-01-01 00:00:00"
            vals = np.asarray(cftime.date2num(raw_time, units=unit, calendar=cal))
            if vals.dtype.kind == "i":
                return vals.astype(np.int64), unit, cal
            return np.asarray(vals, dtype=np.float64), unit, cal
        days = cftime.date2num(raw_time, units=CF_TIME_UNITS, calendar=cal)
        return np.asarray(days, dtype=np.float64), CF_TIME_UNITS, cal
    return time_to_cf_days(raw_time)


def cf_days_to_time(t_days: np.ndarray, t_units: str, t_cal: str) -> np.ndarray:
    """Decode CF numeric time values back to datetime64[ns]/[us]/[ms]/[s] or cftime object array."""
    raw = np.asarray(t_days).reshape(-1)
    if raw.size == 0:
        return np.array([], dtype="datetime64[ns]")
    cal_l = str(t_cal).lower()
    if t_units in _CF_EPOCH_DT64_UNITS:
        dt_unit, per_day = _CF_EPOCH_DT64_UNITS[t_units]
        min_days = float(np.min(raw.astype(np.float64))) / per_day
        can_use_dt64 = cal_l == "proleptic_gregorian" or (cal_l in ("standard", "gregorian") and min_days >= -141427.0)
        if can_use_dt64:
            vals_i64 = raw.astype(np.int64, copy=False) if raw.dtype.kind in "iu" else np.round(raw.astype(np.float64)).astype(np.int64)
            dt = vals_i64.astype(f"datetime64[{dt_unit}]")
            if dt_unit == "ns":
                return dt
            yrs = dt.astype("datetime64[Y]").astype(np.int64) + 1970
            return dt.astype("datetime64[ns]") if _years_in_ns_range(yrs) else dt
        import cftime

        return np.asarray(cftime.num2date(raw, units=t_units, calendar=t_cal), dtype=object)

    t_days_f = np.asarray(raw, dtype=np.float64)
    # 1582-10-15 is -141427 days since 1970-01-01; earlier standard/gregorian dates follow Julian rules.
    can_use_dt64 = t_units == CF_TIME_UNITS and (cal_l == "proleptic_gregorian" or (cal_l in ("standard", "gregorian") and float(np.min(t_days_f)) >= -141427.0))
    if can_use_dt64:
        secs = np.round(t_days_f * 86_400.0).astype(np.int64)
        dt_s = secs.astype("datetime64[s]")
        yrs = dt_s.astype("datetime64[Y]").astype(np.int64) + 1970
        return dt_s.astype("datetime64[ns]") if _years_in_ns_range(yrs) else dt_s
    import cftime

    return np.asarray(cftime.num2date(t_days_f, units=t_units, calendar=t_cal), dtype=object)

def effective_feb29_mode(cal: CalendarInfo, requested_mode: str) -> str:
    """Adapt feb29_mode for non-leap / 360-day / all-leap / monthly calendars."""
    if cal.freq == "monthly" or cal.year_len != 366:
        return "window_direct"
    if cal.calendar in ("all_leap", "366_day"):
        return "window_direct"
    return requested_mode
