"""Independent scientific oracle; deliberately imports no production compute code."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd


def _time_parts(t: Any) -> tuple[int, int, int, int]:
    """Return (year, month, day, doy_1based) for pandas Timestamp or cftime object."""
    if hasattr(t, "calendar"):
        y, m, d = int(t.year), int(t.month), int(t.day)
        doy = getattr(t, "dayofyr", None)
        if doy is None:
            doy = sum(_month_lengths(y, str(t.calendar))[: m - 1]) + d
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

def seasonal_trend_reference(values: np.ndarray, doy: np.ndarray, degree: int):
    """Least squares for a complete series with a separate mean for each day of year."""
    step = np.arange(len(values), dtype=float)
    centered = step - step.mean()
    design = np.column_stack([centered**power for power in range(1, degree + 1)])
    # Eliminate the seasonal means before fitting the polynomial with NumPy.
    data = pd.DataFrame(np.column_stack([values, design]))
    residual = (data - data.groupby(doy).transform("mean")).to_numpy()
    coefficients, _, rank, _ = np.linalg.lstsq(residual[:, 1:], residual[:, 0], rcond=None)
    assert rank == degree
    fitted = design @ coefficients
    return coefficients, values - (fitted - fitted.mean())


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
