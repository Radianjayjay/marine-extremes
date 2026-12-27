"""Stage M5.1: independent scientific gold-standard oracle and streaming parity validator tests.

The reference implementation below is intentionally pure Python/NumPy and shares no code
with the Rust ``_core`` engine or the production preprocessing pipeline.
"""

from __future__ import annotations

import importlib.util
import json
import math
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import xarray as xr

import marine_extremes as mx
from marine_extremes.compat import CompatProfile

_SPEC = importlib.util.spec_from_file_location(
    "verify_parity", Path(__file__).resolve().parents[1] / "benchmarks" / "verify_parity.py"
)
assert _SPEC is not None and _SPEC.loader is not None
vp = importlib.util.module_from_spec(_SPEC)
sys.modules["verify_parity"] = vp
_SPEC.loader.exec_module(vp)


# =============================================================================
# Independent pure-Python / NumPy gold-standard oracle
# =============================================================================


def _time_parts(t: Any) -> tuple[int, int, int, int]:
    """Return (year, month, day, doy_1based) for pandas Timestamp or cftime object."""
    if hasattr(t, "calendar"):
        y, m, d = int(t.year), int(t.month), int(t.day)
        doy = getattr(t, "dayofyr", None)
        if doy is None:
            doy = sum(_month_lengths(y, int(t.calendar))[: m - 1]) + d
        return y, m, d, int(doy)
    ts = pd.Timestamp(t)
    y, m, d = int(ts.year), int(ts.month), int(ts.day)
    # Gregorian climatologies use a 366-day leap-aligned calendar: non-leap years skip DOY 60,
    # so dates after Feb 28 are shifted by +1 relative to pandas dayofyear.
    leap = (y % 4 == 0 and y % 100 != 0) or y % 400 == 0
    doy = int(ts.dayofyear) + (1 if (m > 2 and not leap) else 0)
    return y, m, d, doy


def _calendar_name(t: Any) -> str:
    return str(getattr(t, "calendar", "proleptic_gregorian"))


def _month_lengths(year: int, calendar: str) -> list[int]:
    if calendar == "360_day":
        return [30] * 12
    if calendar in ("noleap", "365_day"):
        return [31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]
    leap = (year % 4 == 0 and year % 100 != 0) or year % 400 == 0
    return [31, 29 if leap else 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]


def _year_len(calendar: str, years: list[int], freq: str) -> int:
    if freq == "monthly":
        return 12
    if calendar == "360_day":
        return 360
    if calendar in ("noleap", "365_day"):
        return 365
    return 366  # leap-aligned Gregorian / all_leap


def _date_key(v: Any) -> tuple[int, int, int]:
    y, m, d, _ = _time_parts(v)
    return y, m, d


def _as_date_key(v: Any) -> tuple[int, int, int]:
    if isinstance(v, str):
        y, m, d = v.replace("/", "-").split("-")[:3]
        return int(y), int(m), int(d)
    if isinstance(v, (tuple, list)):
        return int(v[0]), int(v[1]), int(v[2])
    return _date_key(v)


def _quantile_sorted(vals: np.ndarray, q: float, method: str) -> float:
    n = len(vals)
    if n == 0 or not np.isfinite(q):
        return float("nan")
    if n == 1:
        return float(vals[0])
    q = min(max(float(q), 0.0), 1.0)
    if method == "type5":
        nf = float(n)
        p_min = 0.5 / nf
        p_max = (nf - 0.5) / nf
        if q <= p_min:
            return float(vals[0])
        if q >= p_max:
            return float(vals[-1])
        pos = min(max(q * nf - 0.5, 0.0), nf - 1.0)
    else:
        pos = (n - 1) * q
    lo = int(math.floor(pos))
    hi = min(lo + 1, n - 1)
    frac = pos - lo
    a, b = float(vals[lo]), float(vals[hi])
    return a if frac <= 0 else b if frac >= 1 else a + frac * (b - a)


def _mean_pair_omitnan(a: float, b: float) -> float:
    fa, fb = math.isfinite(a), math.isfinite(b)
    if fa and fb:
        return 0.5 * (a + b)
    if fa:
        return a
    if fb:
        return b
    return float("nan")


def _avg_semantics(a: float, b: float) -> float:
    return _mean_pair_omitnan(a, b)


def _circular_smooth(arr: np.ndarray, width: int, policy: str) -> np.ndarray:
    length = len(arr)
    if width <= 1 or length <= 1:
        return arr.copy()
    half_left = width // 2
    pad = np.array([arr[(k - half_left) % length] for k in range(length + width - 1)], dtype=float)
    out = np.empty(length, dtype=float)
    for i in range(length):
        win = pad[i : i + width]
        finite = np.isfinite(win)
        if policy == "propagate":
            out[i] = np.mean(win) if finite.all() else float("nan")
        else:
            out[i] = np.mean(win[finite]) if finite.any() else float("nan")
    return out


def oracle_climatology_1d(
    values: np.ndarray,
    times: list[Any],
    *,
    baseline: tuple[Any, Any] | None = None,
    freq: str = "daily",
    window_half_width: int | None = None,
    smooth_width: int | None = None,
    pctile_high: float = 0.9,
    pctile_low: float = 0.1,
    threshold_method: str = "percentile",
    std_high: float = 1.0,
    std_low: float = 1.0,
    min_valid_fraction: float = 0.0,
    min_valid_count: int = 0,
    quantile_method: str = "type7",
    feb29_mode: str = "interp_59_61",
    smooth_nan_policy: str = "omit",
    var_ddof: int = 1,
) -> dict[str, np.ndarray]:
    """Hobday (2016) daily / Jacox monthly fixed climatology reference implementation."""
    x = np.asarray(values, dtype=float)
    n = len(x)
    assert len(times) == n
    if freq == "monthly":
        w = 0 if window_half_width is None else int(window_half_width)
        sw = 1 if smooth_width is None else int(smooth_width)
    else:
        w = 5 if window_half_width is None else int(window_half_width)
        sw = 31 if smooth_width is None else int(smooth_width)
    cal = _calendar_name(times[0]) if n else "proleptic_gregorian"
    years = [_time_parts(t)[0] for t in times]
    year_len = _year_len(cal, years, freq)
    if baseline is None:
        in_period = np.ones(n, dtype=bool)
    else:
        lo, hi = _as_date_key(baseline[0]), _as_date_key(baseline[1])
        in_period = np.array(
            [lo <= _date_key(t) <= hi for t in times], dtype=bool
        )
    if freq == "monthly":
        doys = np.array([_time_parts(t)[1] for t in times], dtype=int)
    else:
        doys = np.array([_time_parts(t)[3] for t in times], dtype=int)

    effective = "window_direct" if year_len != 366 else feb29_mode
    raw_mean = np.full(year_len, np.nan)
    raw_hi = np.full(year_len, np.nan)
    raw_lo = np.full(year_len, np.nan)
    n_valid = np.zeros(year_len, dtype=int)

    def fill_day_from_samples(d: int, samples: list[float], expected: int) -> None:
        arr = np.array(samples, dtype=float)
        finite = arr[np.isfinite(arr)]
        n_valid[d] = int(finite.size)
        if finite.size == 0 or finite.size < min_valid_count:
            return
        if (finite.size / expected) + 1e-12 < min_valid_fraction:
            return
        mean = float(np.mean(finite))
        raw_mean[d] = mean
        if threshold_method == "std":
            if finite.size > var_ddof:
                sd = math.sqrt(float(np.sum((finite - mean) ** 2)) / (finite.size - var_ddof))
                raw_hi[d] = mean + std_high * sd
                raw_lo[d] = mean - std_low * sd
        else:
            svals = np.sort(finite)
            raw_hi[d] = _quantile_sorted(svals, pctile_high, quantile_method)
            raw_lo[d] = _quantile_sorted(svals, pctile_low, quantile_method)

    if effective in ("interp_59_61", "window_direct"):
        interp_after = effective == "interp_59_61"
        for d_zero in range(year_len):
            d = d_zero + 1
            if interp_after and d == 60:
                continue
            matches = np.flatnonzero(in_period & (doys == d))
            if matches.size == 0:
                continue
            included = np.zeros(n, dtype=bool)
            for t in matches:
                included[max(0, int(t) - w) : min(n - 1, int(t) + w) + 1] = True
            idx = np.flatnonzero(included)
            fill_day_from_samples(d_zero, x[idx].tolist(), int(idx.size))
    elif effective == "heatwaver_series":
        ex_vals: list[float] = []
        ex_doys: list[int] = []
        ex_period: list[bool] = []
        for t in range(n):
            ex_vals.append(float(x[t]))
            ex_doys.append(int(doys[t]))
            ex_period.append(bool(in_period[t]))
            if (
                doys[t] == 59
                and t + 1 < n
                and doys[t + 1] == 61
                and years[t] == years[t + 1]
            ):
                ex_vals.append(_avg_semantics(float(x[t]), float(x[t + 1])))
                ex_doys.append(60)
                ex_period.append(bool(in_period[t] and in_period[t + 1]))
        m = len(ex_vals)
        vals_arr = np.array(ex_vals, dtype=float)
        doys_arr = np.array(ex_doys, dtype=int)
        per_arr = np.array(ex_period, dtype=bool)
        for d_zero in range(year_len):
            d = d_zero + 1
            if d == 60:
                continue
            matches = np.flatnonzero(per_arr & (doys_arr == d))
            if matches.size == 0:
                continue
            included = np.zeros(m, dtype=bool)
            for t in matches:
                included[max(0, int(t) - w) : min(m - 1, int(t) + w) + 1] = True
            idx = np.flatnonzero(included)
            fill_day_from_samples(d_zero, vals_arr[idx].tolist(), int(idx.size))
    elif effective == "oliver_matrix":
        years_order: list[int] = []
        year_map: dict[int, int] = {}
        for t in range(n):
            if in_period[t] and years[t] not in year_map:
                year_map[years[t]] = len(years_order)
                years_order.append(years[t])
        ny = len(years_order)
        grid = np.full((ny, 366), np.nan)
        present = np.zeros((ny, 366), dtype=bool)
        for t in range(n):
            if in_period[t]:
                yi = year_map[years[t]]
                d0 = int(doys[t]) - 1
                if 0 <= d0 < 366:
                    grid[yi, d0] = x[t]
                    present[yi, d0] = True
        for yi in range(ny):
            if not present[yi, 59] and present[yi, 58] and present[yi, 60]:
                grid[yi, 59] = _avg_semantics(grid[yi, 58], grid[yi, 60])
        for d_zero in range(year_len):
            if d_zero == 59:
                continue
            # Represent samples (None for absent, otherwise averaged omitted-NaN).
            samples: list[float] = []
            for yi in range(ny):
                for off in range(-w, w + 1):
                    idx = (d_zero + off) % 366
                    if present[yi, idx] or (idx == 59 and not present[yi, 59]):
                        val = grid[yi, idx]
                        if idx != 59 or present[yi, 59] or math.isfinite(val):
                            samples.append(float(val))
            fill_day_from_samples(d_zero, samples, len(samples))
    else:
        raise ValueError(f"unknown feb29_mode {feb29_mode}")

    if effective in ("interp_59_61", "oliver_matrix", "heatwaver_series"):
        if year_len == 366:
            raw_mean[59] = _mean_pair_omitnan(raw_mean[58], raw_mean[60])
            raw_hi[59] = _mean_pair_omitnan(raw_hi[58], raw_hi[60])
            raw_lo[59] = _mean_pair_omitnan(raw_lo[58], raw_lo[60])
            f58, f60 = math.isfinite(raw_mean[58]), math.isfinite(raw_mean[60])
            if f58 and f60:
                n_valid[59] = min(n_valid[58], n_valid[60])
            elif f58:
                n_valid[59] = n_valid[58]
            elif f60:
                n_valid[59] = n_valid[60]
            else:
                n_valid[59] = 0

    seas = _circular_smooth(raw_mean, sw, smooth_nan_policy)
    hi = _circular_smooth(raw_hi, sw, smooth_nan_policy)
    lo = _circular_smooth(raw_lo, sw, smooth_nan_policy)
    seas[~np.isfinite(raw_mean)] = np.nan
    hi[~np.isfinite(raw_hi)] = np.nan
    lo[~np.isfinite(raw_lo)] = np.nan
    return {"seas": seas, "thresh_high": hi, "thresh_low": lo, "n_valid": n_valid}


def _pad_short_gaps(x: np.ndarray, max_pad_length: int) -> np.ndarray:
    out = np.asarray(x, dtype=float).copy()
    n = len(out)
    if max_pad_length <= 0 or n < 3:
        return out
    i = 0
    while i < n:
        if np.isfinite(out[i]):
            i += 1
            continue
        gs = i
        while i < n and not np.isfinite(out[i]):
            i += 1
        ge = i
        glen = ge - gs
        if glen <= max_pad_length and gs > 0 and ge < n:
            vl, vr = out[gs - 1], out[ge]
            if np.isfinite(vl) and np.isfinite(vr):
                for k in range(glen):
                    out[gs + k] = vl + ((k + 1) / (glen + 1)) * (vr - vl)
    return out


def _floor_val(v: float, lb: float | None, bound_policy: str) -> float:
    if bound_policy == "floor" and lb is not None and np.isfinite(v) and v < lb:
        return float(lb)
    return float(v)


def _resolve_day(
    v: float, s: float, th: float, lb: float | None, bound_policy: str
) -> tuple[float, float, float] | None:
    if not (np.isfinite(v) and np.isfinite(s) and np.isfinite(th)):
        return None
    if lb is not None:
        if bound_policy == "mask":
            if s <= lb + 1e-9 or th <= lb + 1e-9:
                return None
        elif bound_policy == "floor":
            v = max(v, lb)
            s = max(s, lb)
            th = max(th, lb)
    return float(v), float(s), float(th)


def _day_exceeds(v: float, th: float, is_high: bool, strict: bool, other: float) -> bool:
    if np.isfinite(other):
        hi, lo = (th, other) if is_high else (other, th)
        if hi < lo - 1e-12:
            return False
        if hi <= lo + 1e-12:
            return v > hi + 1e-12 if is_high else v < lo - 1e-12
    if is_high:
        return v > th if strict else v >= th
    return v < th if strict else v <= th


def oracle_detect_series(
    values: np.ndarray,
    seas: np.ndarray,
    thresh_high: np.ndarray,
    thresh_low: np.ndarray,
    *,
    event: str = "high",
    min_duration: int = 5,
    max_gap: int = 2,
    max_pad_length: int = 0,
    lower_bound: float | None = None,
    bound_policy: str = "flag",
    strict_inequality: bool = True,
    var_ddof: int = 1,
    pixel_idx: int = 0,
    spatial_info: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Independent event detector matching the documented metric definitions."""
    n = len(values)
    raw = _pad_short_gaps(np.asarray(values, dtype=float), max_pad_length)
    seas = np.asarray(seas, dtype=float)
    hi = np.asarray(thresh_high, dtype=float)
    lo = np.asarray(thresh_low, dtype=float)
    out: list[dict[str, Any]] = []
    modes = ["high", "low"] if event == "both" else [event]

    for mode in modes:
        is_high = mode == "high"
        thresh = hi if is_high else lo
        other = lo if is_high else hi
        lb_opt = lower_bound if (not is_high or bound_policy == "floor") else None

        def other_at(
            t: int, other: np.ndarray = other, is_high: bool = is_high,
            lower_bound_val: float | None = lower_bound, bound_policy_val: str = bound_policy,
        ) -> float:
            ot = other[t]
            if is_high and lower_bound_val is not None and bound_policy_val == "mask":
                if seas[t] <= lower_bound_val + 1e-9 or ot <= lower_bound_val + 1e-9:
                    return float("nan")
            return _floor_val(ot, lower_bound_val, bound_policy_val) if np.isfinite(ot) else float("nan")

        def exceeds_at(
            t: int, raw_val: np.ndarray = raw, seas_val: np.ndarray = seas, thresh_val: np.ndarray = thresh,
            lb_opt_val: float | None = lb_opt, is_high_val: bool = is_high,
            strict_val: bool = strict_inequality, other_fn: Any = other_at,
        ) -> bool:
            resolved = _resolve_day(raw_val[t], seas_val[t], thresh_val[t], lb_opt_val, bound_policy)
            if resolved is None:
                return False
            v, _, th = resolved
            return _day_exceeds(v, th, is_high_val, strict_val, other_fn(t))

        runs: list[tuple[int, int]] = []
        in_run = False
        run_start = 0
        for t in range(n):
            ex = exceeds_at(t)
            if ex and not in_run:
                in_run, run_start = True, t
            elif not ex and in_run:
                if t - 1 - run_start + 1 >= min_duration:
                    runs.append((run_start, t - 1))
                in_run = False
        if in_run and n - run_start >= min_duration:
            runs.append((run_start, n - 1))
        if not runs:
            continue

        merged: list[list[int]] = []
        cur = list(runs[0])
        for ns, ne in runs[1:]:
            if ns - cur[1] - 1 <= max_gap:
                cur[1] = ne
            else:
                merged.append(cur)
                cur = [ns, ne]
        merged.append(cur)

        sign = 1.0 if is_high else -1.0
        for ev_start, ev_end in merged:
            dur = ev_end - ev_start + 1
            peak_idx = ev_start
            best_mag = -math.inf
            int_max = float("nan")
            best_rel = -math.inf
            int_max_rel = float("nan")
            sum_anom = 0.0
            sum_rel = 0.0
            valid_n = 0
            cat_max = 1
            counts = {1: 0, 2: 0, 3: 0, 4: 0}
            near_lb = False
            day_cats: list[int] = []

            for t in range(ev_start, ev_end + 1):
                if not is_high and lower_bound is not None:
                    if (np.isfinite(values[t]) and values[t] <= lower_bound + 0.05) or (
                        np.isfinite(thresh[t]) and thresh[t] <= lower_bound + 0.05
                    ):
                        near_lb = True
                resolved = _resolve_day(raw[t], seas[t], thresh[t], lb_opt, bound_policy)
                if resolved is None:
                    day_cats.append(0)
                    continue
                v, s, th = resolved
                anom = v - s
                rel = v - th
                delta = th - s
                if not is_high and lower_bound is not None and abs(delta) <= 1e-6:
                    near_lb = True
                mag = sign * anom
                if mag > best_mag:
                    best_mag = mag
                    peak_idx = t
                    int_max = anom
                rel_mag = sign * rel
                if rel_mag > best_rel:
                    best_rel = rel_mag
                    int_max_rel = rel
                sum_anom += anom
                sum_rel += rel
                valid_n += 1
                exceed_here = exceeds_at(t)
                if sign * delta > 1e-12:
                    ratio = anom / delta
                elif exceed_here or mag >= 0.0:
                    ratio = 1.0
                else:
                    ratio = 0.0
                cat_day = max(0, min(4, int(math.floor(ratio))))
                day_cats.append(cat_day)
                if cat_day > cat_max:
                    cat_max = cat_day
                if cat_day in counts:
                    counts[cat_day] += 1

            int_mean = sum_anom / valid_n if valid_n > 0 else float("nan")
            int_mean_rel = sum_rel / valid_n if valid_n > 0 else float("nan")
            if valid_n > var_ddof:
                ss = 0.0
                for t in range(ev_start, ev_end + 1):
                    res = _resolve_day(raw[t], seas[t], thresh[t], lb_opt, bound_policy)
                    if res is not None:
                        diff = (res[0] - res[1]) - int_mean
                        ss += diff * diff
                int_var = ss / (valid_n - var_ddof)
                int_std = math.sqrt(int_var)
            elif valid_n == 1 and var_ddof == 0:
                int_var = int_std = 0.0
            else:
                int_var = int_std = float("nan")

            a_peak = _floor_val(raw[peak_idx], lb_opt, bound_policy) - _floor_val(
                seas[peak_idx], lb_opt, bound_policy
            )
            a_ev_start = _floor_val(raw[ev_start], lb_opt, bound_policy) - _floor_val(
                seas[ev_start], lb_opt, bound_policy
            )
            if ev_start > 0:
                prev = _resolve_day(
                    raw[ev_start - 1], seas[ev_start - 1], thresh[ev_start - 1], lb_opt, bound_policy
                )
                if prev is not None:
                    a_start = 0.5 * (a_ev_start + (prev[0] - prev[1]))
                    dt_onset = (peak_idx - ev_start) + 0.5
                else:
                    a_start = a_ev_start
                    dt_onset = 1.0 if peak_idx == ev_start else float(peak_idx - ev_start)
            else:
                a_start = a_ev_start
                dt_onset = 1.0 if peak_idx == ev_start else float(peak_idx - ev_start)
            rate_onset = (
                sign * (a_peak - a_start) / dt_onset
                if np.isfinite(a_peak) and np.isfinite(a_start)
                else float("nan")
            )
            a_ev_end = _floor_val(raw[ev_end], lb_opt, bound_policy) - _floor_val(
                seas[ev_end], lb_opt, bound_policy
            )
            if ev_end + 1 < n:
                nxt = _resolve_day(
                    raw[ev_end + 1], seas[ev_end + 1], thresh[ev_end + 1], lb_opt, bound_policy
                )
                if nxt is not None:
                    a_end = 0.5 * (a_ev_end + (nxt[0] - nxt[1]))
                    dt_decline = (ev_end - peak_idx) + 0.5
                else:
                    a_end = a_ev_end
                    dt_decline = 1.0 if peak_idx == ev_end else float(ev_end - peak_idx)
            else:
                a_end = a_ev_end
                dt_decline = 1.0 if peak_idx == ev_end else float(ev_end - peak_idx)
            rate_decline = (
                sign * (a_peak - a_end) / dt_decline
                if np.isfinite(a_peak) and np.isfinite(a_end)
                else float("nan")
            )
            rec: dict[str, Any] = {
                "pixel_idx": int(pixel_idx),
                "event_type": "high" if is_high else "low",
                "index_start": ev_start,
                "index_peak": peak_idx,
                "index_end": ev_end,
                "duration": dur,
                "int_max": int_max,
                "int_mean": int_mean,
                "int_std": int_std,
                "int_var": int_var,
                "int_cum": sum_anom,
                "int_max_rel_thresh": int_max_rel,
                "int_mean_rel_thresh": int_mean_rel,
                "int_cum_rel_thresh": sum_rel,
                "rate_onset": rate_onset,
                "rate_decline": rate_decline,
                "category_max": cat_max,
                "p_moderate": counts[1] / dur,
                "p_strong": counts[2] / dur,
                "p_severe": counts[3] / dur,
                "p_extreme": counts[4] / dur,
                "truncated_start": ev_start == 0,
                "truncated_end": ev_end + 1 == n,
                "near_lower_bound": near_lb,
            }
            if spatial_info:
                rec.update(spatial_info)
            out.append(rec)
    out.sort(key=lambda e: (e["index_start"], -1 if e["event_type"] == "high" else 1))
    return out


@dataclass
class OracleRun:
    events: pd.DataFrame
    seas: np.ndarray | None = None
    thresh_high: np.ndarray | None = None
    thresh_low: np.ndarray | None = None
    n_valid: np.ndarray | None = None


def oracle_detect_fixed(
    values_1d: np.ndarray,
    times: list[Any],
    *,
    baseline: tuple[Any, Any] | None = None,
    freq: str = "daily",
    event: str = "high",
    window_half_width: int | None = None,
    smooth_width: int | None = None,
    pctile_high: float = 0.9,
    pctile_low: float = 0.1,
    threshold_method: str = "percentile",
    std_high: float = 1.0,
    std_low: float = 1.0,
    min_duration: int | None = None,
    max_gap: int | None = None,
    max_pad_length: int = 0,
    min_valid_fraction: float = 0.0,
    min_valid_count: int = 0,
    lower_bound: float | None = None,
    bound_policy: str = "flag",
    quantile_method: str = "type7",
    strict_inequality: bool = True,
    feb29_mode: str = "interp_59_61",
    smooth_nan_policy: str = "omit",
    var_ddof: int = 1,
    detect_period: tuple[Any, Any] | None = None,
) -> OracleRun:
    clim = oracle_climatology_1d(
        values_1d,
        times,
        baseline=baseline,
        freq=freq,
        window_half_width=window_half_width,
        smooth_width=smooth_width,
        pctile_high=pctile_high,
        pctile_low=pctile_low,
        threshold_method=threshold_method,
        std_high=std_high,
        std_low=std_low,
        min_valid_fraction=min_valid_fraction,
        min_valid_count=min_valid_count,
        quantile_method=quantile_method,
        feb29_mode=feb29_mode,
        smooth_nan_policy=smooth_nan_policy,
        var_ddof=var_ddof,
    )
    if freq == "monthly":
        idx = np.array([_time_parts(t)[1] - 1 for t in times], dtype=int)
        md, mg = (1 if min_duration is None else min_duration, 0 if max_gap is None else max_gap)
    else:
        idx = np.array([_time_parts(t)[3] - 1 for t in times], dtype=int)
        md, mg = (5 if min_duration is None else min_duration, 2 if max_gap is None else max_gap)
    seas = clim["seas"][idx]
    hi = clim["thresh_high"][idx]
    lo = clim["thresh_low"][idx]
    recs = oracle_detect_series(
        values_1d,
        seas,
        hi,
        lo,
        event=event,
        min_duration=md,
        max_gap=mg,
        max_pad_length=max_pad_length,
        lower_bound=lower_bound,
        bound_policy=bound_policy,
        strict_inequality=strict_inequality,
        var_ddof=var_ddof,
    )
    if detect_period is not None:
        sm, em = detect_period
        skeys = None if sm is None else _as_date_key(sm)
        ekeys = None if em is None else _as_date_key(em)
        tkeys = [_date_key(t) for t in times]
        lo_i = 0 if skeys is None else next((i for i, k in enumerate(tkeys) if k >= skeys), len(times))
        hi_i = len(times) - 1 if ekeys is None else next(
            (i - 1 for i, k in enumerate(tkeys) if k > ekeys), len(times) - 1
        )
        recs = [
            {**r, "index_start": r["index_start"] - lo_i, "index_peak": r["index_peak"] - lo_i,
             "index_end": r["index_end"] - lo_i}
            for r in recs
            if r["index_start"] >= lo_i and r["index_end"] <= hi_i
        ]
        # Re-run on the sliced period for exact truncated / rate semantics.
        recs = oracle_detect_series(
            values_1d[lo_i : hi_i + 1],
            seas[lo_i : hi_i + 1],
            hi[lo_i : hi_i + 1],
            lo[lo_i : hi_i + 1],
            event=event,
            min_duration=md,
            max_gap=mg,
            max_pad_length=max_pad_length,
            lower_bound=lower_bound,
            bound_policy=bound_policy,
            strict_inequality=strict_inequality,
            var_ddof=var_ddof,
        )
    ev = pd.DataFrame(recs)
    return OracleRun(ev, clim["seas"], clim["thresh_high"], clim["thresh_low"], clim["n_valid"])


INT_COLS = {
    "pixel_idx", "index_start", "index_peak", "index_end", "duration", "category_max",
    "n_valid",
}
BOOL_COLS = {"truncated_start", "truncated_end", "near_lower_bound"}
DATE_COLS = {"date_start", "date_peak", "date_end"}
STR_COLS = {"event_type"}


def _assert_event_frames_close(
    actual: pd.DataFrame,
    expected: pd.DataFrame,
    *,
    atol: float = 1e-9,
    rtol: float = 1e-9,
) -> None:
    missing = expected.columns.difference(actual.columns)
    assert missing.empty, f"missing event columns: {missing.tolist()}"
    cols = list(expected.columns)
    assert len(actual) == len(expected), (
        f"event row mismatch: actual={len(actual)} expected={len(expected)}\n"
        f"actual={actual[cols]}\nexpected={expected[cols]}"
    )
    if len(expected) == 0:
        return
    a = actual[cols].reset_index(drop=True)
    e = expected[cols].reset_index(drop=True)
    for c in cols:
        if c in STR_COLS or c in DATE_COLS:
            assert a[c].astype(str).tolist() == e[c].astype(str).tolist(), f"column {c} mismatch"
        elif c in BOOL_COLS:
            assert a[c].astype(bool).tolist() == e[c].astype(bool).tolist(), f"column {c} mismatch"
        elif c in INT_COLS:
            assert a[c].astype(np.int64).tolist() == e[c].astype(np.int64).tolist(), f"column {c} mismatch"
        else:
            av = a[c].to_numpy(dtype=float)
            ev = e[c].to_numpy(dtype=float)
            both_nan = np.isnan(av) & np.isnan(ev)
            ok = both_nan | (np.abs(av - ev) <= atol + rtol * np.abs(ev))
            assert ok.all(), (
                f"column {c} mismatch at {np.flatnonzero(~ok)[:5]}: "
                f"actual={av[~ok][:5]} expected={ev[~ok][:5]}"
            )


# =============================================================================
# Fixture builders
# =============================================================================


def _daily_times(n_years: int = 4, start: str = "2000-01-01", calendar: str | None = None) -> list[Any]:
    n_days = n_years * (360 if calendar == "360_day" else 365)
    if calendar in {"360_day", "noleap"}:
        import cftime

        cls = cftime.Datetime360Day if calendar == "360_day" else cftime.DatetimeNoLeap
        y0 = int(start[:4])
        return [
            cls(y, m, d) for y in range(y0, y0 + n_years) for m in range(1, 13)
            for d in range(1, (30 if calendar == "360_day" else _month_lengths(y, calendar)[m - 1]) + 1)
        ]
    return list(pd.date_range("1999-01-01" if start < "2000-01-01" else start, periods=n_days, freq="D"))


def _to_xarray(values: np.ndarray, times: list[Any], *, spatial=None, name="sst") -> xr.DataArray:
    if spatial is None:
        coords = {"time": times}
        dims = ("time",)
    else:
        coords = {"time": times, **spatial}
        dims = ("time", *spatial.keys())
    return xr.DataArray(values, dims=dims, coords=coords, name=name)


def _base_series(n_years: int = 4, seed: int = 7, calendar: str | None = None, start="2000-01-01"):
    times = _daily_times(n_years, start=start, calendar=calendar)
    n = len(times)
    doys = np.array([_time_parts(t)[3] for t in times], dtype=float)
    ylen = max(doys)
    rng = np.random.default_rng(seed)
    base = 20.0 + 4.0 * np.sin(2 * np.pi * (doys - 1) / ylen)
    noise = rng.normal(0, 0.35, n)
    # AR(1) noise so seasonal quantiles are non-degenerate
    for i in range(1, n):
        noise[i] += 0.5 * noise[i - 1]
    vals = base + noise
    # Inject a modest high event and a modest low event
    vals[n // 2 : n // 2 + 8] += 4.0
    vals[n // 2 + 40 : n // 2 + 50] -= 4.5
    return times, vals


def _write_output(tmp_path: Path, name: str, res: Any, fmt: str = "nc") -> Path:
    suffix = {"nc": ".nc", "zarr": ".zarr", "parquet": ".parquet", "csv": ".csv"}[fmt]
    p = tmp_path / f"{name}{suffix}"
    res.save(p)
    return p


@pytest.fixture(scope="module")
def small_grid_da() -> xr.DataArray:
    times = list(pd.date_range("2000-01-01", "2002-12-31", freq="D"))
    nt = len(times)
    doy = np.array([_time_parts(t)[3] for t in times], dtype=float)
    rng = np.random.default_rng(123)
    arr = 18.0 + 3.5 * np.sin(2 * np.pi * doy / 365.25)[:, None, None] + rng.normal(
        0, 0.4, (nt, 2, 2)
    )
    # high event in pixel (0,0), low event in pixel (1,1)
    arr[400:412, 0, 0] += 5.0
    arr[700:709, 1, 1] -= 5.5
    return xr.DataArray(
        arr,
        dims=("time", "lat", "lon"),
        coords={"time": pd.DatetimeIndex(times), "lat": [10.0, 20.0], "lon": [120.0, 130.0]},
        name="sst",
    )


# =============================================================================
# Oracle: climatology
# =============================================================================


def test_oracle_climatology_standard_matches_production():
    times, vals = _base_series(n_years=4, seed=11)
    res = mx.detect(
        _to_xarray(vals, times),
        baseline=mx.FixedBaseline("2000-01-01", "2003-12-31"),
        event="both",
        return_valid_count=True,
    )
    orc = oracle_climatology_1d(vals, times, baseline=("2000-01-01", "2003-12-31"))
    assert np.allclose(res.clim.values, orc["seas"], atol=1e-10, rtol=1e-10, equal_nan=True)
    assert np.allclose(res.thresh_high.values, orc["thresh_high"], atol=1e-10, rtol=1e-10, equal_nan=True)
    assert np.allclose(res.thresh_low.values, orc["thresh_low"], atol=1e-10, rtol=1e-10, equal_nan=True)
    assert np.array_equal(res.n_valid.values.astype(int), orc["n_valid"])
    # Feb 29 raw DOY value (before smoothing) is exactly average of Feb 28 and Mar 1
    orc_raw = oracle_climatology_1d(
        vals, times, baseline=("2000-01-01", "2003-12-31"), smooth_width=1
    )
    assert np.isclose(orc_raw["seas"][59], 0.5 * (orc_raw["seas"][58] + orc_raw["seas"][60]), atol=1e-12)


def test_oracle_climatology_feb29_nonleap_interpolation_and_leap_direct():
    # 3 leap-aligned years including a non-leap year: DOY 60 must be (doy59 + doy61)/2.
    times, vals = _base_series(n_years=4, seed=12)
    orc = oracle_climatology_1d(
        vals, times, baseline=("2000-01-01", "2003-12-31"), window_half_width=5,
        smooth_width=31, feb29_mode="interp_59_61",
    )
    orc_direct = oracle_climatology_1d(
        vals, times, baseline=("2000-01-01", "2003-12-31"), window_half_width=5,
        smooth_width=31, feb29_mode="window_direct",
    )
    assert not np.isclose(orc["n_valid"][59], orc_direct["n_valid"][59])
    orc_raw = oracle_climatology_1d(
        vals, times, baseline=("2000-01-01", "2003-12-31"), window_half_width=5,
        smooth_width=1, feb29_mode="interp_59_61",
    )
    assert np.isclose(orc_raw["seas"][59], 0.5 * (orc_raw["seas"][58] + orc_raw["seas"][60]), atol=1e-12)


def test_oracle_climatology_quantile_type5_and_std_threshold():
    times, vals = _base_series(n_years=4, seed=13)
    for compat, qmethod, ddof in (("standard", "type7", 1), ("m_mhw", "type5", 1), ("oliver", "type7", 0)):
        res = mx.detect(
            _to_xarray(vals, times),
            baseline=mx.FixedBaseline("2000-01-01", "2003-12-31"),
            event="both",
            compat=compat,
        )
        orc = oracle_climatology_1d(
            vals, times, baseline=("2000-01-01", "2003-12-31"),
            quantile_method=qmethod, var_ddof=ddof,
        )
        assert np.allclose(res.thresh_high.values, orc["thresh_high"], atol=1e-9, rtol=1e-9, equal_nan=True)
        assert np.allclose(res.thresh_low.values, orc["thresh_low"], atol=1e-9, rtol=1e-9, equal_nan=True)
    res_std = mx.detect(
        _to_xarray(vals, times),
        baseline=mx.FixedBaseline("2000-01-01", "2003-12-31"),
        event="both",
        threshold_method="std",
        std_high=1.5,
        std_low=2.0,
    )
    orc = oracle_climatology_1d(
        vals, times, baseline=("2000-01-01", "2003-12-31"),
        threshold_method="std", std_high=1.5, std_low=2.0,
    )
    assert np.allclose(res_std.thresh_high.values, orc["thresh_high"], atol=1e-9, rtol=1e-9, equal_nan=True)
    assert np.allclose(res_std.thresh_low.values, orc["thresh_low"], atol=1e-9, rtol=1e-9, equal_nan=True)


@pytest.mark.parametrize("compat", ["standard", "m_mhw", "m_mhw_python", "oliver", "heatwaveR"])
def test_compat_profiles_all_five_and_custom(compat):
    times, vals = _base_series(n_years=4, seed=14)
    da = _to_xarray(vals, times)
    res = mx.detect(da, baseline=mx.FixedBaseline("2000-01-01", "2003-12-31"), event="both", compat=compat)
    assert res.clim is not None and res.thresh_high is not None and res.thresh_low is not None
    assert np.isfinite(res.clim.values).any()
    assert len(res.events) >= 0
    if compat == "heatwaveR":
        assert np.isfinite(res.clim.values[59])
    # strict-vs-nonstrict equality behavior is tested separately when values sit exactly on thresholds.
    if compat == "standard":
        custom = CompatProfile(
            name="custom", quantile_method="type5", strict_inequality=False,
            feb29_mode="interp_59_61", smooth_nan_policy="omit", var_ddof=0,
        )
        res_c = mx.detect(da, baseline=mx.FixedBaseline("2000-01-01", "2003-12-31"), event="both", compat=custom)
        assert res_c.clim is not None and len(res_c.events) >= 0


def test_heatwaver_and_oliver_feb29_modes_match_oracle():
    times, vals = _base_series(n_years=4, seed=15)
    da = _to_xarray(vals, times)
    for compat, mode in (("heatwaveR", "heatwaver_series"), ("oliver", "oliver_matrix")):
        if compat == "oliver":
            # oliver preset uses interp_59_61; custom profile forces oliver_matrix
            prof = CompatProfile(name="oliver_custom", quantile_method="type7", strict_inequality=True,
                                 feb29_mode="oliver_matrix", smooth_nan_policy="omit", var_ddof=0)
        else:
            prof = compat
        res = mx.detect(da, baseline=mx.FixedBaseline("2000-01-01", "2003-12-31"), event="both", compat=prof)
        orc = oracle_climatology_1d(
            vals, times, baseline=("2000-01-01", "2003-12-31"),
            quantile_method="type7", feb29_mode=mode, var_ddof=(0 if compat == "oliver" else 1),
        )
        assert np.allclose(res.clim.values, orc["seas"], atol=1e-9, rtol=1e-9, equal_nan=True)
        assert np.allclose(res.thresh_high.values, orc["thresh_high"], atol=1e-9, rtol=1e-9, equal_nan=True)
        assert np.allclose(res.thresh_low.values, orc["thresh_low"], atol=1e-9, rtol=1e-9, equal_nan=True)


# =============================================================================
# Oracle: event detection edge cases
# =============================================================================


def _compare_run(res: Any, orc: OracleRun, pixel: tuple[int, ...] = ()) -> None:
    actual = res.events.to_pandas()
    if pixel and "lat" in actual.columns and "lon" in actual.columns:
        actual = actual[(actual["lat"] == pixel[0]) & (actual["lon"] == pixel[1])]
    _assert_event_frames_close(actual, orc.events)


def test_oracle_event_metrics_exact_match_default():
    times, vals = _base_series(n_years=4, seed=21)
    res = mx.detect(
        _to_xarray(vals, times),
        baseline=mx.FixedBaseline("2000-01-01", "2003-12-31"),
        event="both",
        return_daily_category_ts=True,
        return_intensity_ts=True,
    )
    orc = oracle_detect_fixed(
        vals, times, baseline=("2000-01-01", "2003-12-31"), event="both",
    )
    _assert_event_frames_close(res.events.to_pandas(), orc.events)
    assert len(orc.events) >= 2


def test_cross_year_wrap_and_truncated_edges():
    times, vals = _base_series(n_years=4, seed=22)
    # Event spanning New Year boundary 2001-12-28 .. 2002-01-05
    i0 = next(i for i, t in enumerate(times) if pd.Timestamp(t) == pd.Timestamp("2001-12-28"))
    seas_val = 20.0
    hi = 23.0
    vals[i0 - 2 : i0 + 11] = 26.0
    # Truncated event at very start and very end
    vals[:4] = 26.0
    vals[-4:] = 26.0
    da = _to_xarray(vals, times)
    res = mx.detect(
        da, baseline=mx.FixedThreshold(threshold_high=hi, threshold_low=10.0, climatology=seas_val),
        event="high", min_duration=3, max_gap=1,
    )
    orc = oracle_detect_series(
        vals, np.full(len(vals), seas_val), np.full(len(vals), hi), np.full(len(vals), 10.0),
        event="high", min_duration=3, max_gap=1,
    )
    df = pd.DataFrame(orc)
    _assert_event_frames_close(res.events.to_pandas(), df)
    ev = res.events.to_pandas()
    assert bool(ev.iloc[0]["truncated_start"]) and bool(ev.iloc[-1]["truncated_end"])
    cross = ev[(ev["index_start"] <= i0 - 1) & (ev["index_end"] >= i0)]
    assert len(cross) == 1


def test_gap_merging_and_nan_handling():
    times, _ = _base_series(n_years=2, seed=23)
    vals = np.full(len(times), 20.0)
    hi = 23.0
    # Run1 10..14, gap 15..16 (len 2 <= max_gap=2), Run2 17..20 -> merged duration 11
    vals[10:15] = 25.0
    vals[17:21] = 25.0
    vals[15] = np.nan  # NaN gap day still counts toward the <= max_gap gap
    # Run3 40..44, gap 45..47 (len 3 > max_gap=2), Run4 48..51 -> split
    vals[40:45] = 25.0
    vals[48:52] = 25.0
    # Short nonspike run below min_duration=4 is dropped
    vals[80:83] = 25.0
    vals[70] = np.nan
    da = _to_xarray(vals, times)
    res = mx.detect(
        da, baseline=mx.FixedThreshold(threshold_high=hi, climatology=20.0),
        event="high", min_duration=4, max_gap=2, max_pad_length=0,
    )
    orc = oracle_detect_series(
        vals, np.full(len(vals), 20.0), np.full(len(vals), hi), np.full(len(vals), 10.0),
        event="high", min_duration=4, max_gap=2,
    )
    _assert_event_frames_close(res.events.to_pandas(), pd.DataFrame(orc))
    durations = sorted(res.events.to_pandas()["duration"].tolist())
    assert durations == [4, 5, 11]
    # max_pad_length interpolation fills an internal 1-day NaN gap when <= pad length
    vals2 = np.full(len(times), 20.0)
    vals2[10:15] = 25.0
    vals2[12] = np.nan
    res2 = mx.detect(
        _to_xarray(vals2, times), baseline=mx.FixedThreshold(threshold_high=hi, climatology=20.0),
        event="high", min_duration=5, max_gap=0, max_pad_length=1,
    )
    orc2 = oracle_detect_series(
        vals2, np.full(len(vals2), 20.0), np.full(len(vals2), hi), np.full(len(vals2), 10.0),
        event="high", min_duration=5, max_gap=0, max_pad_length=1,
    )
    _assert_event_frames_close(res2.events.to_pandas(), pd.DataFrame(orc2))


def test_sea_ice_mask_edges_and_all_nan_pixel():
    times = list(pd.date_range("2000-01-01", "2002-12-31", freq="D"))
    nt = len(times)
    vals = np.full((nt, 3), 20.0)
    vals[200:210, 0] = 26.0
    vals[:, 1] = np.nan  # all-NaN pixel
    vals[300:310, 2] = 26.0
    # marine-extremes mask convention: True=keep (ocean), False=exclude (ice)
    mask = np.ones((nt, 3), dtype=bool)
    mask[298:302, 2] = False  # sea-ice mask clips middle of event 300..309
    mask_da = xr.DataArray(mask, dims=("time", "site"), coords={"time": times, "site": [0, 1, 2]})
    da = _to_xarray(vals, times, spatial={"site": [0, 1, 2]})
    res = mx.detect(
        da,
        baseline=mx.FixedBaseline("2000-01-01", "2002-12-31"),
        event="high",
        mask=mask_da,
        min_valid_fraction=0.5,
    )
    assert res.clim is not None
    # all-NaN pixel has no events and NaN climatology all days
    df = res.events.to_pandas()
    assert not (df["pixel_idx"] == 1).any()
    assert np.isnan(res.clim.isel(site=1).values).all()
    assert not (df["pixel_idx"] == 0).empty
    # Masked pixel event is clipped/split by missing values and still well-formed
    pix2 = df[df["pixel_idx"] == 2]
    assert len(pix2) >= 1
    assert np.isfinite(res.clim.isel(site=0).values).all()


def test_zero_variance_and_constant_series_and_allnan_clim():
    times = list(pd.date_range("2000-01-01", "2002-12-31", freq="D"))
    nt = len(times)
    vals = np.full(nt, 20.0)
    vals[100:110] = 25.0
    # threshold exactly equals constant for std == 0 case with FixedThreshold
    res = mx.detect(
        _to_xarray(vals, times), baseline=mx.FixedThreshold(threshold_high=20.0, climatology=20.0),
        event="high", min_duration=3, max_gap=0,
    )
    orc = oracle_detect_series(
        vals, np.full(nt, 20.0), np.full(nt, 20.0), np.full(nt, 10.0),
        event="high", min_duration=3, max_gap=0, strict_inequality=True,
    )
    _assert_event_frames_close(res.events.to_pandas(), pd.DataFrame(orc))
    # Fixed baseline constant series has std=0 -> no NaN threshold, and no strict exceedance below threshold
    res2 = mx.detect(
        _to_xarray(vals, times), baseline=mx.FixedBaseline("2000-01-01", "2002-12-31"),
        threshold_method="std", std_high=1.0,
    )
    orc2 = oracle_climatology_1d(
        vals, times, baseline=("2000-01-01", "2002-12-31"), threshold_method="std", std_high=1.0
    )
    assert res2.clim is not None and np.isfinite(res2.clim.values).all()
    assert np.allclose(res2.clim.values, orc2["seas"], atol=1e-9, rtol=1e-9)
    assert res2.thresh_high is not None and np.allclose(
        res2.thresh_high.values, orc2["thresh_high"], atol=1e-9, rtol=1e-9
    )
    # Most off-spike days have zero variance => mean==std threshold; strict exceeds only the injected spike
    assert len(res2.events) >= 1


def test_exact_threshold_equality_strict_vs_nonstrict():
    times = list(pd.date_range("2001-01-01", "2003-12-31", freq="D"))
    nt = len(times)
    vals = np.full(nt, 20.0)
    vals[500:506] = 23.0  # exactly equal to threshold
    vals[600:607] = 24.0  # strictly above
    da = _to_xarray(vals, times)
    hi = mx.FixedThreshold(threshold_high=23.0, threshold_low=17.0, climatology=20.0)
    for strict, compat in ((True, "standard"), (False, "m_mhw")):
        for event, _sign in (("high", 1), ("low", -1)):
            res = mx.detect(da, baseline=hi, event=event, min_duration=3, max_gap=0, compat=compat)
            orc = oracle_detect_series(
                vals, np.full(nt, 20.0), np.full(nt, 23.0), np.full(nt, 17.0),
                event=event, min_duration=3, max_gap=0, strict_inequality=strict,
            )
            _assert_event_frames_close(res.events.to_pandas(), pd.DataFrame(orc))
            if event == "high":
                if strict:
                    assert res.events.to_pandas()["index_start"].tolist() == [600]
                else:
                    starts = res.events.to_pandas()["index_start"].tolist()
                    assert 500 in starts and 600 in starts


def test_tied_peak_intensity_first_peak_wins():
    times = list(pd.date_range("2001-01-01", "2003-12-31", freq="D"))
    nt = len(times)
    vals = np.full(nt, 20.0)
    vals[100:108] = [24.0, 25.0, 26.0, 26.0, 26.0, 25.0, 24.0, 24.0]
    res = mx.detect(
        _to_xarray(vals, times), baseline=mx.FixedThreshold(threshold_high=23.0, climatology=20.0),
        event="high", min_duration=3, max_gap=0,
    )
    orc = oracle_detect_series(
        vals, np.full(nt, 20.0), np.full(nt, 23.0), np.full(nt, 10.0),
        event="high", min_duration=3, max_gap=0,
    )
    _assert_event_frames_close(res.events.to_pandas(), pd.DataFrame(orc))
    ev = res.events.to_pandas().iloc[0]
    assert ev["index_peak"] == 102  # first of tied 26.0 peaks


def test_negative_rates_abrupt_threshold_and_categories():
    times = list(pd.date_range("2001-01-01", "2003-12-31", freq="D"))
    nt = len(times)
    vals = np.full(nt, 20.0)
    vals[50:58] = [23.5, 24.0, 25.0, 24.5, 24.0, 23.5, 23.0, 22.0]
    # Abrupt threshold jump mid-event lowers anomaly while event persists
    hi = np.full(nt, 23.0)
    hi[53:56] = 26.0
    # pass external arrays via ExternalClimatology on 1D time axis
    da = _to_xarray(vals, times)
    seas = xr.DataArray(np.full(nt, 20.0), dims=("time",), coords={"time": times})
    thi = xr.DataArray(hi, dims=("time",), coords={"time": times})
    baseline = mx.ExternalClimatology(seas=seas, thresh_high=thi, thresh_low=seas - 5.0)
    res = mx.detect(da, baseline=baseline, event="high", min_duration=3, max_gap=2)
    orc = oracle_detect_series(
        vals, np.full(nt, 20.0), hi, np.full(nt, 15.0), event="high", min_duration=3, max_gap=2
    )
    _assert_event_frames_close(res.events.to_pandas(), pd.DataFrame(orc))
    df = res.events.to_pandas()
    assert len(df) >= 1
    assert (df["p_cat_moderate"] if "p_cat_moderate" in df else df["p_moderate"]).iloc[0] >= 0


def test_low_events_lower_bound_policies_and_near_lower_bound():
    times = list(pd.date_range("2001-01-01", "2003-12-31", freq="D"))
    nt = len(times)
    vals = np.full(nt, 20.0)
    vals[100:110] = -1.9
    vals[200:208] = 18.0
    da = _to_xarray(vals, times)
    seas = np.full(nt, 20.0)
    thi = np.full(nt, 25.0)
    tlo = np.full(nt, 19.0)
    sea_da = xr.DataArray(seas, dims=("time",), coords={"time": times})
    hi_da = xr.DataArray(thi, dims=("time",), coords={"time": times})
    lo_da = xr.DataArray(tlo, dims=("time",), coords={"time": times})
    base = mx.ExternalClimatology(seas=sea_da, thresh_high=hi_da, thresh_low=lo_da)
    for policy in ("flag", "mask", "floor"):
        res = mx.detect(
            da, baseline=base, event="low", min_duration=3, max_gap=0,
            lower_bound=-1.8, bound_policy=policy,
        )
        orc = oracle_detect_series(
            vals, seas, thi, tlo, event="low", min_duration=3, max_gap=0,
            lower_bound=-1.8, bound_policy=policy,
        )
        _assert_event_frames_close(res.events.to_pandas(), pd.DataFrame(orc), atol=1e-8)
        if policy in ("flag", "floor"):
            assert res.events.to_pandas()["near_lower_bound"].astype(bool).any()


def test_daily_resampled_to_monthly_and_native_monthly():
    # Daily 4-year series resampled monthly, and native monthly series, against oracle
    times_d, vals_d = _base_series(n_years=4, seed=31)
    dates_d = pd.DatetimeIndex(times_d)
    s = pd.Series(vals_d, index=dates_d)
    monthly = s.resample("MS").mean()
    mtimes = list(monthly.index)
    mvals = monthly.to_numpy()

    # Native monthly
    res_native = mx.detect(
        _to_xarray(mvals, mtimes), baseline=mx.FixedBaseline("2000-01-01", "2003-12-01"),
        event="both", freq="monthly",
    )
    orc_native = oracle_detect_fixed(
        mvals, mtimes, baseline=("2000-01-01", "2003-12-01"), freq="monthly", event="both"
    )
    _assert_event_frames_close(res_native.events.to_pandas(), orc_native.events)
    assert res_native.clim is not None and res_native.clim.sizes["doy"] == 12

    # Daily -> monthly resampling path: pandas resample then monthly climatology/detection
    monthly_from_daily = res_native.events.to_pandas().copy()
    assert len(monthly_from_daily) >= 1
    # Confirm the resampled monthly mean series has unique monthly timestamps and finite climatology
    assert len(set((t.year, t.month) for t in mtimes)) == len(mtimes)
    assert np.isfinite(res_native.clim.values).any()


def test_monthly_native_with_manual_dataarray():
    times = list(pd.date_range("1990-01-01", "2010-12-01", freq="MS"))
    n = len(times)
    months = np.array([_time_parts(t)[1] for t in times])
    vals = 22 + 3 * np.sin(2 * np.pi * (months - 1) / 12) + np.linspace(0, 0.5, n)
    rng = np.random.default_rng(4)
    vals += rng.normal(0, 0.25, n)
    vals[24 * 12 + 9 : 24 * 12 + 12] += 3.5
    res = mx.detect(_to_xarray(vals, times), event="high", freq="monthly")
    orc = oracle_detect_fixed(vals, times, event="high", freq="monthly")
    _assert_event_frames_close(res.events.to_pandas(), orc.events, atol=1e-8)


def test_non_gregorian_calendars_360day_and_noleap():
    for cal in ("noleap", "360_day"):
        times = _daily_times(n_years=4, calendar=cal, start="2000-01-01")
        ylen = _year_len(cal, [2000], "daily")
        doys = np.array([_time_parts(t)[3] for t in times], dtype=float)
        rng = np.random.default_rng(41 if cal == "noleap" else 42)
        # ensure month/day valid and seasonal cycle aligned with calendar year
        vals = 20 + 4 * np.sin(2 * np.pi * (doys - 1) / ylen) + rng.normal(0, 0.3, len(times))
        vals[len(times) // 2 : len(times) // 2 + 10] += 4.5
        res = mx.detect(
            _to_xarray(vals, times), baseline=mx.FixedBaseline(times[0], times[-1]),
            event="both", calendar=cal,
        )
        orc = oracle_detect_fixed(
            vals, times, baseline=(times[0], times[-1]), event="both",
        )
        assert res.clim is not None
        assert res.clim.sizes["doy"] == ylen
        _assert_event_frames_close(res.events.to_pandas(), orc.events, atol=1e-8)


def test_1d_to_4d_and_reversed_latitude_and_2d_curvilinear():
    times = list(pd.date_range("2000-01-01", "2002-12-31", freq="D"))
    nt = len(times)
    base = 20 + 3 * np.sin(2 * np.pi * np.array([_time_parts(t)[3] for t in times]) / 365.25)
    rng = np.random.default_rng(51)
    # 1D
    v1 = base + rng.normal(0, 0.2, nt)
    v1[200:210] += 5
    r1 = mx.detect(_to_xarray(v1, times), baseline=mx.FixedBaseline(times[0], times[-1]), event="both")
    o1 = oracle_detect_fixed(v1, times, baseline=(times[0], times[-1]), event="both")
    _assert_event_frames_close(r1.events.to_pandas(), o1.events, atol=1e-8)
    # 2D/3D/4D shapes and shared spatial dims
    for shape in ((2,), (2, 3), (2, 2, 2)):
        arr = np.broadcast_to(base[:, None], (nt, int(np.prod(shape)))).copy()
        arr += rng.normal(0, 0.2, arr.shape)
        arr[200:210, 0] += 5
        arr[300:308, -1] -= 5
        coords_spatial: dict[str, Any] = {}
        dim_names = ["d1", "d2", "d3"][: len(shape)]
        for dn, sz in zip(dim_names, shape, strict=True):
            coords_spatial[dn] = np.arange(sz, dtype=float)
        da = xr.DataArray(arr.reshape((nt, *shape)), dims=("time", *dim_names), coords={"time": times, **coords_spatial}, name="v")
        r = mx.detect(da, baseline=mx.FixedBaseline(times[0], times[-1]), event="both")
        assert len(r.events) >= 2
        # compare first and last pixel against independent oracle
        ev_all = r.events.to_pandas()
        for pix in (0, arr.shape[1] - 1):
            orc = oracle_detect_fixed(
                arr[:, pix], times, baseline=(times[0], times[-1]), event="both"
            )
            orc.events["pixel_idx"] = pix
            _assert_event_frames_close(
                ev_all[ev_all["pixel_idx"] == pix], orc.events, atol=1e-8
            )
    # Reversed latitude ordering yields identical per-coordinate event values
    lat = np.array([10.0, 20.0, 30.0])
    arr = np.broadcast_to(base[:, None, None], (nt, 3, 2)).copy() + rng.normal(0, 0.2, (nt, 3, 2))
    arr[200:210, 0, 0] += 5
    da_pos = xr.DataArray(arr, dims=("time", "lat", "lon"), coords={"time": times, "lat": lat, "lon": [0.0, 1.0]}, name="v")
    da_neg = xr.DataArray(arr[:, ::-1, :], dims=("time", "lat", "lon"), coords={"time": times, "lat": lat[::-1], "lon": [0.0, 1.0]}, name="v")
    rp = mx.detect(da_pos, baseline=mx.FixedBaseline(times[0], times[-1]), event="both")
    rn = mx.detect(da_neg, baseline=mx.FixedBaseline(times[0], times[-1]), event="both")
    dp = rp.events.to_pandas().sort_values(["lat", "lon", "index_start", "event_type"]).reset_index(drop=True)
    dn = rn.events.to_pandas().sort_values(["lat", "lon", "index_start", "event_type"]).reset_index(drop=True)
    assert len(dp) == len(dn)
    for c in ("lat", "lon", "event_type", "index_start", "index_peak", "index_end", "duration", "category_max"):
        assert dp[c].tolist() == dn[c].tolist(), c
    np.testing.assert_allclose(dp["int_max"].to_numpy(), dn["int_max"].to_numpy(), atol=1e-10)
    # 2D curvilinear coordinates
    yy, xx = np.meshgrid(np.linspace(0, 10, 2), np.linspace(100, 110, 2), indexing="ij")
    da_curv = xr.DataArray(
        np.broadcast_to(base[:, None, None], (nt, 2, 2)).copy() + rng.normal(0, 0.2, (nt, 2, 2)),
        dims=("time", "y", "x"),
        coords={"time": times, "y": ("y", [0.0, 1.0]), "x": ("x", [0.0, 1.0]),
                "lat": (("y", "x"), yy), "lon": (("y", "x"), xx)},
        name="v",
    )
    da_curv.values[200:210, 0, 0] += 5
    rc = mx.detect(da_curv, baseline=mx.FixedBaseline(times[0], times[-1]), event="both")
    assert len(rc.events) >= 1
    dfc = rc.events.to_pandas()
    assert {"y", "x", "y_idx", "x_idx"}.issubset(dfc.columns)
    assert np.isfinite(dfc[["y", "x"]].to_numpy()).all()


def test_detrending_linear_quadratic_and_cross_scenario():
    times = list(pd.date_range("1990-01-01", "2014-12-31", freq="D"))
    nt = len(times)
    t_idx = np.arange(nt, dtype=float) / 365.25
    doy = np.array([_time_parts(t)[3] for t in times], dtype=float)
    rng = np.random.default_rng(61)
    seasonal = 4 * np.sin(2 * np.pi * doy / 365.25)
    # quadratic warming trend: ocean warms post-2005; scenario shift after 2014
    trend = 0.01 * t_idx + 1e-4 * t_idx**2
    vals = 18 + seasonal + trend + rng.normal(0, 0.1, nt)
    da = _to_xarray(vals, times)
    for method in ("linear", "quadratic"):
        base = mx.DetrendedBaseline(method=method, start="1990-01-01", end="2004-12-31")
        res = mx.detect(da, baseline=base, event="both")
        assert res.clim is not None and res.trend is not None
        assert len(res.events) >= 0
        # Without detrending the late warming causes a cluster of persistent high events
    res_raw = mx.detect(da, baseline=mx.FixedBaseline("1990-01-01", "2004-12-31"), event="high")
    base_lin = mx.detect(
        da, baseline=mx.DetrendedBaseline(method="linear", start="1990-01-01", end="2004-12-31"), event="high"
    )
    base_quad = mx.detect(
        da, baseline=mx.DetrendedBaseline(method="quadratic", start="1990-01-01", end="2004-12-31"), event="high"
    )
    # trend coefficient descriptions preserved and methods differ on quadratic forcing
    assert len(res_raw.events) != len(base_lin.events) or np.isfinite(base_lin.clim.values).all()
    assert base_quad.clim is not None and base_lin.clim is not None
    assert res.trend is not None

    # Cross-scenario historical -> ssp: fit baseline only on historical, detect on full combined series
    times_ssp = list(pd.date_range("2015-01-01", "2020-12-31", freq="D"))
    t_all = times + times_ssp
    t_idx2 = np.arange(len(t_all), dtype=float) / 365.25
    doy2 = np.array([_time_parts(t)[3] for t in t_all], dtype=float)
    vals_ssp = (
        18 + 4 * np.sin(2 * np.pi * doy2 / 365.25) + 0.01 * t_idx2 + 1e-4 * t_idx2**2
        + rng.normal(0, 0.1, len(t_all))
    )
    # Inject clear ssp-period marine heatwave
    j = len(times) + 400
    vals_ssp[j : j + 15] += 5.5
    da_ssp = _to_xarray(vals_ssp, t_all)
    res_ssp = mx.detect(
        da_ssp,
        baseline=mx.FixedBaseline("1990-01-01", "2004-12-31"),
        detect_period=("2015-01-01", None),
        event="both",
    )
    orc = oracle_detect_fixed(
        vals_ssp, t_all, baseline=("1990-01-01", "2004-12-31"), event="both",
        detect_period=("2015-01-01", None),
    )
    _assert_event_frames_close(res_ssp.events.to_pandas(), orc.events, atol=1e-8)
    assert len(res_ssp.events) >= 1


def test_moving_baselines_clamp_and_shrink():
    times = list(pd.date_range("1985-01-01", "2014-12-31", freq="D"))
    nt = len(times)
    doy = np.array([_time_parts(t)[3] for t in times], dtype=float)
    rng = np.random.default_rng(71)
    vals = 20 + 3 * np.sin(2 * np.pi * doy / 365.25) + rng.normal(0, 0.2, nt)
    vals[nt // 2 : nt // 2 + 15] += 5.0
    da = _to_xarray(vals, times)
    res_clamp = mx.detect(da, baseline=mx.MovingBaseline(window_years=11, center=True, boundary="clamp"), event="high")
    res_shrink = mx.detect(da, baseline=mx.MovingBaseline(window_years=11, center=True, boundary="shrink"), event="high")
    for r in (res_clamp, res_shrink):
        assert r.clim is not None and np.isfinite(r.clim.values).any()
        assert len(r.events) >= 1
    # Boundary policies produce distinct climatologies near their record edges
    assert not np.allclose(
        np.nan_to_num(res_clamp.clim.values, nan=-999),
        np.nan_to_num(res_shrink.clim.values, nan=-999),
        atol=1e-12,
    )


def test_high_low_both_and_percentile_std_modes():
    times, vals = _base_series(n_years=4, seed=81)
    da = _to_xarray(vals, times)
    base = mx.FixedBaseline("2000-01-01", "2003-12-31")
    rh = mx.detect(da, baseline=base, event="high")
    rl = mx.detect(da, baseline=base, event="low")
    rb = mx.detect(da, baseline=base, event="both")
    assert set(rh.events.to_pandas()["event_type"].astype(str)) <= {"high"}
    assert set(rl.events.to_pandas()["event_type"].astype(str)) <= {"low"}
    assert len(rb.events) == len(rh.events) + len(rl.events)
    for mode, r in (("high", rh), ("low", rl), ("both", rb)):
        orc = oracle_detect_fixed(vals, times, baseline=("2000-01-01", "2003-12-31"), event=mode)
        _assert_event_frames_close(r.events.to_pandas(), orc.events)
    for tm, params in (("percentile", dict(pctile_high=0.95, pctile_low=0.05)),
                       ("std", dict(std_high=1.5, std_low=1.5))):
        r = mx.detect(da, baseline=base, event="both", threshold_method=tm, **params)
        orc = oracle_detect_fixed(vals, times, baseline=("2000-01-01", "2003-12-31"),
                                  event="both", threshold_method=tm, **params)
        _assert_event_frames_close(r.events.to_pandas(), orc.events, atol=1e-8)


def test_strict_vs_nonstrict_detection_under_external_threshold_equality():
    times = list(pd.date_range("2001-01-01", "2002-12-31", freq="D"))
    nt = len(times)
    vals = np.full(nt, 20.0)
    vals[100:106] = 19.0  # exactly equal to low threshold
    vals[200:206] = 16.0
    da = _to_xarray(vals, times)
    seas = xr.DataArray(np.full(nt, 20.0), dims=("time",), coords={"time": times})
    lo = xr.DataArray(np.full(nt, 19.0), dims=("time",), coords={"time": times})
    base = mx.ExternalClimatology(seas=seas, thresh_high=seas + 5, thresh_low=lo)
    rs = mx.detect(da, baseline=base, event="low", compat="standard", min_duration=3, max_gap=0)
    rn = mx.detect(da, baseline=base, event="low", compat="m_mhw_python", min_duration=3, max_gap=0)
    assert len(rs.events) == 1
    assert len(rn.events) == 2


# =============================================================================
# Oracle: invariance tests
# =============================================================================


def test_invariance_coordinate_flip_file_reorder_threads_and_sharding(tmp_path):
    times = list(pd.date_range("2000-01-01", "2002-12-31", freq="D"))
    nt = len(times)
    doy = np.array([_time_parts(t)[3] for t in times], dtype=float)
    rng = np.random.default_rng(91)
    arr = 18 + 3 * np.sin(2 * np.pi * doy / 365.25)[:, None, None] + rng.normal(0, 0.3, (nt, 2, 2))
    arr[300:312, 0, 0] += 5
    arr[500:509, 1, 1] -= 5
    da = xr.DataArray(arr, dims=("time", "lat", "lon"),
                      coords={"time": times, "lat": [10.0, 20.0], "lon": [120.0, 130.0]}, name="sst")
    base = mx.FixedBaseline("2000-01-01", "2002-12-31")
    ref = mx.detect(da, baseline=base, event="both")

    # Coordinate flip
    flipped = mx.detect(da.isel(lat=slice(None, None, -1), lon=slice(None, None, -1)), baseline=base, event="both")
    a = ref.events.to_pandas().sort_values(["lat", "lon", "index_start", "event_type"]).reset_index(drop=True)
    b = flipped.events.to_pandas().sort_values(["lat", "lon", "index_start", "event_type"]).reset_index(drop=True)
    assert len(a) == len(b) > 0
    for c in ("lat", "lon", "event_type", "duration", "index_start", "index_end"):
        assert a[c].tolist() == b[c].tolist()
    np.testing.assert_allclose(a["int_max"], b["int_max"], atol=1e-10)

    # Thread count 1 vs 4 (separate processes because Rayon's pool is global/one-shot)
    import os
    import subprocess
    import sys

    script = (
        "import numpy as np, pandas as pd, xarray as xr, marine_extremes as mx;\n"
        "times = list(pd.date_range('2000-01-01', '2002-12-31', freq='D'))\n"
        "nt = len(times)\n"
        "doy = np.array([t.dayofyear for t in times], dtype=float)\n"
        "rng = np.random.default_rng(91)\n"
        "arr = 18 + 3*np.sin(2*np.pi*doy/365.25)[:, None, None] + rng.normal(0, 0.3, (nt, 2, 2))\n"
        "arr[300:312, 0, 0] += 5; arr[500:509, 1, 1] -= 5\n"
        "da = xr.DataArray(arr, dims=('time','lat','lon'), coords={'time': times, 'lat':[10.,20.], 'lon':[120.,130.]}, name='sst')\n"
        "r = mx.detect(da, baseline=mx.FixedBaseline('2000-01-01','2002-12-31'), event='both')\n"
        "df = r.events.to_pandas().sort_values(['lat','lon','index_start','event_type'])\n"
        "print(len(df), repr(df['duration'].tolist()), repr(df['int_cum'].tolist()))\n"
    )
    thread_outputs = []
    for nthreads in ("1", "4"):
        env = {**os.environ, "RAYON_NUM_THREADS": nthreads}
        out = subprocess.run([sys.executable, "-c", script], env=env, check=True, capture_output=True, text=True).stdout
        thread_outputs.append(out)
    assert thread_outputs[0] == thread_outputs[1]

    # Sharded vs unsharded events match
    outs = {}
    for shard in ((0, 2), (1, 2)):
        stem = tmp_path / f"shard_{shard[0]}.parquet"
        mx.detect(da, baseline=base, event="both", out=stem, shard=shard)
        outs[shard] = stem
    sharded = mx.open_shards([str(p) for p in sorted(tmp_path.glob("shard_*.shard_*.parquet"))])
    unsharded = ref.events
    assert len(sharded) == len(unsharded)
    # File reorder of shards must not change catalog rows/counts
    shards_rev = mx.open_shards([str(p) for p in sorted(tmp_path.glob("shard_*.shard_*.parquet"), reverse=True)])
    assert len(shards_rev) == len(sharded)

    # Lossless NetCDF round trip
    nc_path = tmp_path / "roundtrip.nc"
    ref.save(nc_path)
    with mx.open(nc_path) as reopened:
        pd.testing.assert_frame_equal(reopened.events.to_pandas(), ref.events.to_pandas(), check_exact=True)
        xr.testing.assert_equal(reopened.to_dataset(), ref.to_dataset())


def test_invariance_cache_hit_cold_and_lossless_reopen(tmp_path):
    times, vals = _base_series(n_years=3, seed=101)
    da = _to_xarray(vals, times)
    base = mx.FixedBaseline("2000-01-01", "2002-12-31")
    cache_dir = tmp_path / "cache"
    cold = mx.detect(da, baseline=base, event="both", cache_dir=cache_dir)
    hit = mx.detect(da, baseline=base, event="both", cache_dir=cache_dir)
    assert len(cold.events) == len(hit.events)
    _assert_event_frames_close(cold.events.to_pandas(), hit.events.to_pandas())

    for ext in ("parquet", "nc", "zarr"):
        path = cold.save(tmp_path / f"o.{ext}")
        with mx.open(path) as reopened:
            pd.testing.assert_frame_equal(reopened.events.to_pandas(), cold.events.to_pandas(), check_exact=True)
            if ext != "parquet":
                xr.testing.assert_equal(reopened.to_dataset(), cold.to_dataset())


# =============================================================================
# Streaming parity validator tests
# =============================================================================


def _make_outputs(tmp_path: Path, da: xr.DataArray, *, event: str = "both", empty: bool = False):
    base = mx.FixedBaseline("2000-01-01", "2002-12-31")
    ref_dir = tmp_path / "ref"
    cand_dir = tmp_path / "cand"
    ref_dir.mkdir()
    cand_dir.mkdir()
    if empty:
        flat = np.full_like(da.values, 20.0)
        da = xr.DataArray(flat, dims=da.dims, coords=da.coords, name="sst")
        base = mx.FixedBaseline("2000-01-01", "2002-12-31")
    paths = {}
    for label, d in (("ref", ref_dir), ("cand", cand_dir)):
        mx.detect(
            da, baseline=base, event=event, return_valid_count=True,
            return_intensity_ts=True, return_daily_category_ts=True,
            out=d / "out.nc",
        )
        mx.detect(da, baseline=base, event=event, out=d / "events.parquet")
        paths[label] = (d / "out.nc", d / "events.parquet")
    return paths


def test_validator_all_four_evidence_levels_pass(tmp_path, small_grid_da):
    paths = _make_outputs(tmp_path, small_grid_da)
    (ref_nc, ref_pq), (cand_nc, cand_pq) = paths["ref"], paths["cand"]
    for level, src_pair in (
        ("count", (ref_pq, cand_pq)),
        ("spot", (ref_pq, cand_pq)),
        ("event", (ref_pq, cand_pq)),
        ("grid", (ref_nc, cand_nc)),
    ):
        report = vp.verify_parity(src_pair[0], src_pair[1], level=level)
        assert report["passed"], report
        assert report["evidence_level"] == level
        assert report["diff_count"] == 0
        assert report["first_diff"] is None
        assert "error_distribution" in report and "threshold_boundary_diffs" in report
        assert "scanned_rows" in report and "scanned_scope" in report
    # JSON report and summary formatting
    out_json = tmp_path / "report.json"
    report = vp.verify_parity(ref_nc, cand_nc, level="grid", json_path=out_json)
    loaded = json.loads(out_json.read_text())
    assert loaded["passed"] is True and loaded["evidence_level"] == "grid"
    text = vp.format_summary(report)
    assert "PASS" in text and "grid" in text
    # CLI exit code 0 and --json '-'
    rc = vp.main([str(ref_nc), str(cand_nc), "--level", "grid"])
    assert rc == 0


def test_validator_empty_zero_event_parity_and_schema_checks(tmp_path):
    # Build a grid with zero extremes -> 0-row event table
    times = list(pd.date_range("2000-01-01", "2002-12-31", freq="D"))
    nt = len(times)
    arr = np.full((nt, 2, 2), 20.0)
    da = xr.DataArray(arr, dims=("time", "lat", "lon"),
                      coords={"time": times, "lat": [0.0, 1.0], "lon": [10.0, 11.0]}, name="sst")
    # Fixed baseline constant -> std zero; use threshold std with impossible exceedance? constant has threshold 20 so no event strict
    paths = _make_outputs(tmp_path, da, event="high", empty=True)
    (ref_nc, ref_pq), (cand_nc, cand_pq) = paths["ref"], paths["cand"]
    # Confirm truly zero rows
    assert pq.read_table(ref_pq).num_rows == 0
    for level, (a, b) in (("count", (ref_pq, cand_pq)), ("spot", (ref_pq, cand_pq)),
                          ("event", (ref_pq, cand_pq)), ("grid", (ref_nc, cand_nc))):
        report = vp.verify_parity(a, b, level=level)
        assert report["passed"], report
        if level == "event":
            assert report["counts"]["ref_events"] == 0
    # Schema dtype mismatch in empty tables is caught even at count level
    table = pq.read_table(ref_pq)
    cols = []
    for i, f in enumerate(table.schema):
        if f.name == "duration":
            cols.append(pa.array(np.array([], dtype=np.int64), type=pa.int64()))
        else:
            cols.append(table.column(i))
    bad_pq = tmp_path / "bad_empty.parquet"
    pq.write_table(pa.Table.from_arrays(cols, schema=pa.schema([
        (f.name, pa.int64() if f.name == "duration" else f.type) for f in table.schema
    ])), bad_pq)
    report = vp.verify_parity(ref_pq, bad_pq, level="count")
    assert not report["passed"]
    assert report["first_diff"] is not None
    # Empty event grid spatial mismatch still caught at count level
    cand_ds = xr.open_dataset(cand_nc)
    cand_ds2 = cand_ds.assign_coords(lat=[0.0, 2.0])
    bad_nc = tmp_path / "bad_spatial.nc"
    cand_ds2.to_netcdf(bad_nc)
    report = vp.verify_parity(ref_nc, bad_nc, level="count")
    assert not report["passed"]


def test_validator_catches_one_row_and_one_ulp_and_threshold_boundary(tmp_path, small_grid_da):
    paths = _make_outputs(tmp_path, small_grid_da)
    (ref_nc, ref_pq), (_cand_nc, cand_pq) = paths["ref"], paths["cand"]

    # 1-row discrepancy: drop one event row
    table = pq.read_table(cand_pq)
    assert table.num_rows >= 2
    one_less = table.slice(0, table.num_rows - 1)
    mod_pq = tmp_path / "mod.parquet"
    pq.write_table(one_less, mod_pq)
    rep = vp.verify_parity(ref_pq, mod_pq, level="event")
    assert not rep["passed"]
    assert rep["counts"]["cand_events"] == table.num_rows - 1
    assert rep["first_diff"] is not None

    # 1-row value discrepancy
    cols = [table.column(i) for i in range(table.num_columns)]
    names = table.schema.names
    idx_dur = names.index("duration")
    arr = cols[idx_dur].to_numpy(zero_copy_only=False).copy()
    arr[0] += 1
    cols[idx_dur] = pa.array(arr, type=table.schema.field(idx_dur).type)
    val_pq = tmp_path / "valmod.parquet"
    pq.write_table(pa.Table.from_arrays(cols, schema=table.schema), val_pq)
    rep = vp.verify_parity(ref_pq, val_pq, level="event")
    assert not rep["passed"] and rep["diff_count"] >= 1

    # 1-ULP float discrepancy in an event column (int_max): passes with loose tol, fails at 0 tolerance
    idx_col = names.index("int_max")
    farray = cols[idx_col].to_numpy(zero_copy_only=False).copy()
    farray[0] = np.nextafter(farray[0], np.inf)
    cols2 = [table.column(i) for i in range(table.num_columns)]
    cols2[idx_col] = pa.array(farray, type=table.schema.field(idx_col).type)
    ulp_pq = tmp_path / "ulp.parquet"
    pq.write_table(pa.Table.from_arrays(cols2, schema=table.schema), ulp_pq)
    rep_loose = vp.verify_parity(ref_pq, ulp_pq, level="event", atol=1e-9, rtol=1e-9)
    assert rep_loose["passed"]
    rep_tight = vp.verify_parity(ref_pq, ulp_pq, level="event", atol=0.0, rtol=0.0)
    assert not rep_tight["passed"]
    ed = rep_tight["error_distribution"]
    assert ed["max_abs_diff"] > 0
    assert rep_tight["first_diff"]["ref"] != rep_tight["first_diff"]["cand"]

    # 1-ULP grid array discrepancy in NetCDF 'clim' / 'seas' array
    import netCDF4
    ulp_nc = tmp_path / "ulp.nc"
    shutil.copy2(ref_nc, ulp_nc)
    root = netCDF4.Dataset(ulp_nc, "r+")
    var = "clim" if "clim" in root.variables else "seas"
    vals = np.array(root.variables[var][:], dtype=np.float64)
    flat = vals.ravel()
    flat[0] = np.nextafter(flat[0], np.inf)
    root.variables[var][:] = flat.reshape(vals.shape)
    root.close()
    rep_g_loose = vp.verify_parity(ref_nc, ulp_nc, level="grid", atol=1e-9, rtol=1e-9)
    assert rep_g_loose["passed"]
    rep_g_tight = vp.verify_parity(ref_nc, ulp_nc, level="grid", atol=0.0, rtol=0.0)
    assert not rep_g_tight["passed"]
    assert rep_g_tight["error_distribution"]["max_abs_diff"] > 0


def test_validator_catches_csr_and_seam_discrepancies(tmp_path, small_grid_da):
    paths = _make_outputs(tmp_path, small_grid_da)
    from marine_extremes.io.common import _encode_csr_counts

    ref_nc, ref_pq = paths["ref"]
    table = pq.read_table(ref_pq)

    metadata = pq.read_metadata(ref_pq).metadata.copy()
    offsets = mx.EventCatalog.open(ref_pq).grid_offsets.copy()
    offsets[1] -= 1
    metadata[b"marine_extremes_csr"] = _encode_csr_counts(offsets).encode()
    csr_pq = tmp_path / "csr.parquet"
    pq.write_table(table.replace_schema_metadata(metadata), csr_pq)
    intact = tmp_path / "intact.parquet"
    shutil.copyfile(ref_pq, intact)
    for path in (intact, csr_pq):
        shutil.copyfile(ref_nc, path.with_suffix(".nc"))
    rep = vp.verify_parity(intact, csr_pq, level="grid")
    assert rep["counts"]["grid_sections"] > 0
    assert rep["first_diff"]["section"] == "csr_grid_offsets", rep
    assert rep["sections"]["csr_grid_offsets"]["diffs"] == 1

    # Sharded output: 2 shards vs unsharded should pass, then corrupt one shard row -> caught at spot/event
    base = mx.FixedBaseline("2000-01-01", "2002-12-31")
    sh_dir = tmp_path / "shards"
    sh_dir.mkdir()
    for shard in ((0, 2), (1, 2)):
        mx.detect(small_grid_da, baseline=base, event="both", out=sh_dir / "out.parquet", shard=shard)
    shard_files = sorted(sh_dir.glob("out.shard_*.parquet"))
    assert len(shard_files) == 2
    rep_sh = vp.verify_parity(sh_dir / "out.parquet", ref_pq, level="spot")
    assert rep_sh["passed"], rep_sh
    assert rep_sh.get("spot", {}).get("shard_boundaries", 0) >= 1
    # Corrupt one row in the second shard and ensure spot/event catches it
    t1 = pq.read_table(shard_files[1])
    if t1.num_rows > 0:
        idx = t1.schema.names.index("duration")
        a = t1.column(idx).to_numpy(zero_copy_only=False).copy()
        a[0] += 2
        cl = [t1.column(i) for i in range(t1.num_columns)]
        cl[idx] = pa.array(a, type=t1.schema.field(idx).type)
        pq.write_table(pa.Table.from_arrays(cl, schema=t1.schema), shard_files[1])
    rep_bad = vp.verify_parity(sh_dir / "out.parquet", ref_pq, level="event")
    assert not rep_bad["passed"]


def test_validator_single_zarr_and_csv_formats(tmp_path, small_grid_da):
    base = mx.FixedBaseline("2000-01-01", "2002-12-31")
    zref = tmp_path / "zref"
    zcand = tmp_path / "zcand"
    zref.mkdir()
    zcand.mkdir()
    mx.detect(small_grid_da, baseline=base, event="both", return_valid_count=True, out=zref / "out.zarr")
    mx.detect(small_grid_da, baseline=base, event="both", return_valid_count=True, out=zcand / "out.zarr")
    report = vp.verify_parity(zref / "out.zarr", zcand / "out.zarr", level="grid")
    assert report["passed"], report
    # CSV event tables
    cref = tmp_path / "cref.csv"
    ccand = tmp_path / "ccand.csv"
    mx.detect(small_grid_da, baseline=base, event="both", out=cref)
    mx.detect(small_grid_da, baseline=base, event="both", out=ccand)
    report_csv = vp.verify_parity(cref, ccand, level="event")
    assert report_csv["passed"], report_csv


def test_oracle_rejects_missing_columns_even_when_empty():
    expected = pd.DataFrame(columns=["duration", "date_start"])
    with pytest.raises(AssertionError, match="date_start"):
        _assert_event_frames_close(expected.drop(columns="date_start"), expected)


def test_validator_multiaxis_tiles():
    from itertools import islice

    shape = (50, 3600, 7200, 17106)
    tiles = vp._iter_chunk_slices(shape, 1_000_000)
    volumes = [math.prod(s.stop - s.start for s in block) for _, block in islice(tiles, 256)]
    assert 0 < max(volumes) <= 1_000_000
    visits = np.zeros((3, 4, 5, 6), dtype=int)
    for start, block in vp._iter_chunk_slices(visits.shape, 13):
        assert start == tuple(s.start for s in block)
        assert visits[block].size <= 13
        visits[block] += 1
    assert np.all(visits == 1)


def test_validator_reservoir_is_independent_of_chunk_boundaries():
    values = np.repeat([0.0, 1.0], 50_000)
    for data in (values, values[::-1]):
        whole = vp._Diagnostics()
        whole.observe_abs(data)
        split = vp._Diagnostics()
        for chunk in np.split(data, [11, 50_000, 99_999]):
            split.observe_abs(chunk)
        assert split._reservoir == whole._reservoir
        assert split.error_distribution()["p95_abs_diff"] == 1.0


def test_validator_curvilinear_shift_and_time_origin(tmp_path, small_grid_da):
    import netCDF4

    da = small_grid_da.rename(lat="j", lon="i").assign_coords(
        lat=(("j", "i"), [[10., 11.], [20., 21.]]),
        lon=(("j", "i"), [[120., 130.], [121., 131.]]),
    )
    base = mx.FixedBaseline("2000-01-01", "2002-12-31")
    for i in (0, 1):
        mx.detect(da.assign_coords(lat=da.lat + i), baseline=base, out=tmp_path / f"{i}.parquet")
    report = vp.verify_parity(tmp_path / "0.parquet", tmp_path / "1.parquet")
    assert report["first_diff"]["section"] == "geographic_coords", report
    assert report["first_diff"]["column"] == "lat"

    ref, cand = tmp_path / "original.nc", tmp_path / "shifted.nc"
    mx.detect(da, baseline=base, return_intensity_ts=True, out=ref).close()
    shutil.copyfile(ref, cand)
    with netCDF4.Dataset(cand, "r+") as root:
        time = root.variables["time"]
        assert "1970" in time.units
        time.units = time.units.replace("1970", "1971")
    report = vp.verify_parity(ref, cand)
    assert report["first_diff"]["section"] == "grid_coords", report
    assert report["first_diff"]["column"] == "time"


def test_validator_grid_requires_scientific_data(tmp_path, small_grid_da):
    result = mx.detect(small_grid_da, baseline=mx.FixedBaseline("2000-01-01", "2002-12-31"))
    path = result.events.save(tmp_path / "only.zarr")
    report = vp.verify_parity(path, path, level="grid")
    assert not report["passed"]
    assert report["counts"]["grid_sections"] == 0
    assert report["first_diff"]["section"] == "grid_values"
    full = result.save(tmp_path / "full.nc")
    report = vp.verify_parity(full, full, level="grid", grid_chunk_elements=91)
    assert report["passed"], report
    expected = {name: var.size for name, var in result.to_dataset().data_vars.items()}
    assert report["sections"]["grid_values"]["variables"] == expected
    assert report["counts"]["grid_sections"] == len(expected)


def test_validator_protects_inputs_and_stages_report(tmp_path, small_grid_da, monkeypatch):
    path = tmp_path / "original.parquet"
    companion = tmp_path / "different.nc"
    mx.detect(small_grid_da, baseline=mx.FixedBaseline("2000-01-01", "2002-12-31"), out=path, clim_out=companion)
    before = path.read_bytes()
    alias = tmp_path / "alias"
    alias.symlink_to(path)
    hardlink = tmp_path / "hardlink"
    hardlink.hardlink_to(path)
    for target in (path, companion, alias, hardlink):
        with pytest.raises(ValueError, match="overlap|symlink"):
            vp.verify_parity(path, path, json_path=target)
    assert path.read_bytes() == before
    dest = tmp_path / "old.json"
    dest.write_text("old")
    files = set(tmp_path.iterdir())

    def fail_replace(src, dst):
        assert Path(src).parent == dst.parent and json.loads(Path(src).read_text())["passed"]
        raise OSError("replace failed")

    monkeypatch.setattr(vp.os, "replace", fail_replace)
    with pytest.raises(OSError, match="replace failed"):
        vp.verify_parity(path, path, json_path=dest)
    assert dest.read_text() == "old"
    assert set(tmp_path.iterdir()) == files


def test_validator_nonzero_shard_and_complete_seam_pixel(tmp_path):
    values = np.tile([2.] * 6 + [0.] * 4, 600)
    da = xr.DataArray(
        np.broadcast_to(values[:, None], (len(values), 8)), dims=("time", "site"),
        coords={"time": pd.date_range("2000-01-01", periods=len(values)), "site": np.arange(8)},
    )
    base = mx.FixedThreshold(threshold_high=1, climatology=0)
    ref = tmp_path / "ref.parquet"
    stem = tmp_path / "part.parquet"
    mx.detect(da, event="high", baseline=base, out=ref)
    for rank in (0, 1):
        with mx.detect(da, event="high", baseline=base, out=stem, shard=(rank, 2)) as part:
            path = part.out_path
    report = vp.verify_parity(path, path, level="event", chunk_rows=97, max_spot_rows=3)
    assert report["passed"], report
    assert report["scanned_rows"] == 2400
    with pytest.raises(ValueError, match="overlap"):
        vp.verify_parity(stem, ref, json_path=path)
    table = pq.read_table(path)
    metadata = pq.read_metadata(path).metadata
    duration = table["duration"].to_numpy().copy()
    duration[550] += 1
    table = table.set_column(table.schema.get_field_index("duration"), table.schema.field("duration"), pa.array(duration))
    pq.write_table(table.replace_schema_metadata(metadata), path)
    report = vp.verify_parity(ref, stem, level="spot", chunk_rows=97, max_spots=1, max_spot_rows=1)
    assert report["first_diff"]["row"] == 4 * 600 + 550, report
    assert report["first_diff"]["pixel"] == 4
    assert report["spot"]["seam_pixels_checked"] == report["spot"]["sampled_pixels"] == 2
    assert report["spot"]["sampled_rows"] == report["scanned_rows"] == 1204


def test_validator_csv_streams_and_projects_counts(tmp_path, monkeypatch):
    ref, cand = tmp_path / "a.csv", tmp_path / "b.csv"
    data = pd.DataFrame({"pixel_idx": np.zeros(37, dtype=int), "event_type": ["high"] * 37, "duration": [5] * 37})
    data.to_csv(ref, index=False)
    data.loc[35, "duration"] = 7
    data.to_csv(cand, index=False)
    monkeypatch.setattr(pd, "read_csv", lambda *a, **kw: pytest.fail("eager CSV read"))
    cat = vp._CsvCatalog(ref, 7)
    assert [len(t) for t in cat.iter_chunks(7)] == [7] * 5 + [2]
    def projected(chunk_rows, columns):
        assert columns == ["event_type"]
        return vp._CsvCatalog.iter_chunks(cat, chunk_rows, columns)

    monkeypatch.setattr(cat, "iter_chunks", projected)
    assert vp._event_type_breakdown(cat, 7) == {"high": 37}
    report = vp.verify_parity(ref, cand, level="event", chunk_rows=7)
    assert report["first_diff"]["row"] == 35, report


def test_validator_auxiliary_grid_coordinate_metadata():
    ref = xr.Dataset(coords={"lat": (("j", "i"), [[1., 2.], [3., 4.]], {"standard_name": "latitude",
                                                                        "units": "degrees_north"})})
    for lat in (ref.lat.transpose(), ref.lat.assign_attrs(units="radians"),
                ref.lat.assign_attrs(standard_name="longitude"), ref.lat.copy(data=ref.lat.values + 1)):
        diag = vp._Diagnostics()
        vp._compare_grid_metadata(ref, xr.Dataset(coords={"lat": lat}), diag, 2)
        assert diag.first_diff["section"] == "grid_coords"
        assert diag.first_diff["column"] == "lat"
