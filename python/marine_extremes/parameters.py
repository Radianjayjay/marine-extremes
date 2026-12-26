"""Shared effective science parameters and reproducibility metadata."""

from __future__ import annotations

import math
from typing import Any, Literal

import numpy as np

from marine_extremes import geography
from marine_extremes.calendar import datetime64_resolution
from marine_extremes.compat import resolve_compat
from marine_extremes.sharding.partition import compute_shard_config_hash
from marine_extremes.spool_cache import baseline_identity


def _normalize_percentile(p: float | None, name: str) -> float:
    """Accept either [0, 1] (m_mhw style) or (1, 100] (heatwaveR/marineHeatWaves style)."""
    if p is None:
        return float("nan")
    val = float(p)
    if 1.0 < val <= 100.0:
        val /= 100.0
    if not (0.0 <= val <= 1.0):
        raise ValueError(f"{name} must be in [0, 1] or [0, 100], got {p!r}")
    return val


def _normalize_threshold_method(method: str) -> Literal["percentile", "std"]:
    m = str(method).strip().lower()
    if m in ("percentile", "std"):
        return m  # type: ignore[return-value]
    raise ValueError(f"threshold_method must be 'percentile' or 'std', got {method!r}")


def _normalize_std_multiplier(k: float | None, name: str) -> float:
    if k is None:
        return float("nan")
    val = float(k)
    if not math.isfinite(val) or val <= 0.0:
        raise ValueError(f"{name} must be finite and > 0, got {k!r}")
    return val


def _resolve_freq_defaults(
    freq: Literal["daily", "monthly"],
    window_half_width: int | None,
    smooth_width: int | None,
    min_duration: int | None,
    max_gap: int | None,
) -> tuple[int, int, int, int]:
    """Apply Hobday (2016) daily or Jacox (2020) monthly defaults for unset parameters."""
    if freq == "daily":
        return (
            5 if window_half_width is None else int(window_half_width),
            31 if smooth_width is None else int(smooth_width),
            5 if min_duration is None else int(min_duration),
            2 if max_gap is None else int(max_gap),
        )
    if freq == "monthly":
        return (
            0 if window_half_width is None else int(window_half_width),
            1 if smooth_width is None else int(smooth_width),
            1 if min_duration is None else int(min_duration),
            0 if max_gap is None else int(max_gap),
        )
    raise ValueError(f"freq must be 'daily' or 'monthly', got '{freq}'")


def _validate_common_params(
    *,
    min_valid_fraction: float,
    min_valid_count: int = 0,
    window_half_width: int,
    smooth_width: int,
    min_duration: int | None = None,
    max_gap: int | None = None,
    max_pad_length: int | None = None,
    lower_bound: float | None = None,
) -> None:
    """Validate scalar numeric bounds eagerly before opening files or compiling plans."""
    mvf = float(min_valid_fraction)
    if not math.isfinite(mvf) or not (0.0 <= mvf <= 1.0):
        raise ValueError(f"min_valid_fraction must be in [0.0, 1.0], got {min_valid_fraction!r}")
    if isinstance(min_valid_count, (bool, np.bool_)) or not isinstance(min_valid_count, (int, np.integer)) or int(min_valid_count) < 0:
        raise ValueError(f"min_valid_count must be an integer >= 0, got {min_valid_count!r}")
    if window_half_width < 0:
        raise ValueError(f"window_half_width must be >= 0, got {window_half_width!r}")
    if smooth_width < 1:
        raise ValueError(f"smooth_width must be >= 1, got {smooth_width!r}")
    if window_half_width > 65535 or smooth_width > 65535:
        raise ValueError("window_half_width and smooth_width cannot exceed 65535 steps")
    if min_duration is not None and min_duration < 1:
        raise ValueError(f"min_duration must be >= 1, got {min_duration!r}")
    if max_gap is not None and max_gap < 0:
        raise ValueError(f"max_gap must be >= 0, got {max_gap!r}")
    if max_pad_length is not None and max_pad_length < 0:
        raise ValueError(f"max_pad_length must be >= 0, got {max_pad_length!r}")
    if lower_bound is not None and not math.isfinite(float(lower_bound)):
        raise ValueError(f"lower_bound must be finite or None, got {lower_bound!r}")


def _thresholds(event: str, method: str, pctile_high: Any, pctile_low: Any, std_high: Any, std_low: Any) -> dict[str, float]:
    if method == "std":
        normalize, prefix, high, low = _normalize_std_multiplier, "std", std_high, std_low
    else:
        normalize, prefix, high, low = _normalize_percentile, "pctile", pctile_high, pctile_low
    return {
        f"{prefix}_{side}": normalize(value, f"{prefix}_{side}")
        for side, value in (("high", high), ("low", low)) if event in (side, "both")
    }


def _detection_params(
    freq, ev_mode, *, compat="standard", threshold_method="percentile", pctile_high=0.90, pctile_low=0.10,
    std_high=1.0, std_low=1.0, window_half_width=None, smooth_width=None, min_duration=None, max_gap=None,
    max_pad_length=0, min_valid_fraction=0.0, min_valid_count=0, lower_bound=None, bound_policy="flag",
) -> dict[str, Any]:
    w_half, sm_w, min_dur, mgap = _resolve_freq_defaults(
        freq, window_half_width, smooth_width, min_duration, max_gap
    )
    _validate_common_params(
        min_valid_fraction=min_valid_fraction,
        min_valid_count=min_valid_count,
        window_half_width=w_half,
        smooth_width=sm_w,
        min_duration=min_dur,
        max_gap=mgap,
        max_pad_length=int(max_pad_length),
        lower_bound=lower_bound,
    )
    tm = _normalize_threshold_method(threshold_method)
    prof = resolve_compat(compat)
    return {
        "event": ev_mode, "freq": freq, "compat": prof.name, "compat_profile": repr(prof),
        "threshold_method": tm, **_thresholds(ev_mode, tm, pctile_high, pctile_low, std_high, std_low),
        "window_half_width": w_half, "smooth_width": sm_w, "min_duration": min_dur, "max_gap": mgap,
        "max_pad_length": int(max_pad_length), "min_valid_fraction": float(min_valid_fraction),
        "min_valid_count": int(min_valid_count), "lower_bound": lower_bound, "bound_policy": bound_policy,
    }


def _experiment_metadata(params, base, input_hash, cal_det, tile_dtype) -> dict[str, Any]:
    from marine_extremes import __version__

    fields = {
        **params, "marine_extremes_version": __version__, "provenance_schema": 2,
        "working_dtype": str(tile_dtype), "calendar": cal_det.calendar,
        "detect_period": [str(cal_det.raw_time[0]), str(cal_det.raw_time[-1])],
        "det_time_len": len(cal_det.raw_time),
    }
    if input_hash is not None:
        fields.update(input_hash=input_hash, baseline_hash=baseline_identity(base))
        fields["experiment_hash"] = compute_shard_config_hash(fields)
    return fields


def _output_metadata(opened, var, base, cal_det, clim_dtype, intensity_dtype, events_dtype, diagnostics):
    """Keep the initialized store and its writers on the same output schema."""
    fields = {
        "variable": opened.da.name or var or "value",
        "units": str(opened.da.attrs.get("units", "")),
        "baseline": repr(base),
        "date_resolution": datetime64_resolution(cal_det.raw_time, cal_det.is_cftime),
        "clim_dtype": str(clim_dtype),
        "intensity_dtype": str(intensity_dtype),
        "events_dtype": str(events_dtype),
        **geography.pack(geography.geographic_coords(opened.da, opened.spatial_dims), opened.spatial_dims),
    }
    if diagnostics:
        fields["diagnostics"] = (
            "observed anomalies, detection-period z-score (ddof=0), post-padding exceedance, merged membership"
        )
    return fields
