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


def _is_real_number(value: Any) -> bool:
    """Return True for real numeric scalars, excluding booleans and complex numbers."""
    return isinstance(value, (int, float, np.integer, np.floating)) and not isinstance(value, (bool, np.bool_))


def validate_int_param(
    name: str,
    value: Any,
    *,
    minimum: int | None = None,
    maximum: int | None = None,
) -> int:
    """Validate an integer parameter strictly before any coercion.

    Accepts Python ``int`` and NumPy integer scalars only. Booleans, floats
    (including integral values such as ``5.0``), strings, NaN and infinity are
    rejected rather than silently truncated or coerced.
    """
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an integer, got {value!r} ({type(value).__name__})")
    iv = int(value)
    if minimum is not None and iv < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value!r}")
    if maximum is not None and iv > maximum:
        raise ValueError(f"{name} must be <= {maximum}, got {value!r}")
    return iv


def _normalize_percentile(p: float | None, name: str) -> float:
    """Accept [0, 1] fractions or (1, 100] percentages.

    The boundary value ``1`` is interpreted as the fraction ``1.0`` (100%),
    matching the existing ``[0, 1]`` convention; percentages above 1 require a
    value strictly greater than 1 (e.g. ``5`` -> ``0.05``, ``100`` -> ``1.0``).
    """
    if p is None:
        return float("nan")
    if not _is_real_number(p):
        raise ValueError(f"{name} must be a finite real number in [0, 1] or (1, 100], got {p!r}")
    val = float(p)
    if not math.isfinite(val):
        raise ValueError(f"{name} must be finite, got {p!r}")
    if 1.0 < val <= 100.0:
        val /= 100.0
    elif not (0.0 <= val <= 1.0):
        raise ValueError(f"{name} must be in [0, 1] or (1, 100], got {p!r}")
    return val


def validate_percentile_pair(
    pctile_low: float | None,
    pctile_high: float | None,
    *,
    event: str = "both",
) -> tuple[float, float]:
    """Validate and normalize a lower/upper percentile pair.

    Accepts ``[0, 1]`` fractions and ``(1, 100]`` percentages (with ``1`` as the
    fraction boundary). Rejects booleans, non-numeric values, NaN/infinity,
    out-of-range values and any inverted pair ``pctile_low >= pctile_high``.
    Missing values are required for the sides selected by ``event`` and are
    otherwise returned as NaN.
    """
    if event not in ("high", "low", "both"):
        raise ValueError(f"event must be 'high', 'low', or 'both', got {event!r}")
    lo = _normalize_percentile(pctile_low, "pctile_low")
    hi = _normalize_percentile(pctile_high, "pctile_high")
    if event in ("low", "both") and math.isnan(lo):
        raise ValueError(f"event={event!r} requires a non-None pctile_low.")
    if event in ("high", "both") and math.isnan(hi):
        raise ValueError(f"event={event!r} requires a non-None pctile_high.")
    if not math.isnan(lo) and not math.isnan(hi) and lo >= hi:
        raise ValueError(
            "pctile_low must be strictly less than pctile_high "
            f"(got pctile_low={pctile_low!r} -> {lo}, pctile_high={pctile_high!r} -> {hi})."
        )
    return lo, hi


def _normalize_threshold_method(method: str) -> Literal["percentile", "std"]:
    m = str(method).strip().lower()
    if m in ("percentile", "std"):
        return m  # type: ignore[return-value]
    raise ValueError(f"threshold_method must be 'percentile' or 'std', got {method!r}")


def _normalize_std_multiplier(k: float | None, name: str) -> float:
    if k is None:
        return float("nan")
    if not _is_real_number(k):
        raise ValueError(f"{name} must be a finite real number > 0, got {k!r}")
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
    if freq not in ("daily", "monthly"):
        raise ValueError(f"freq must be 'daily' or 'monthly', got '{freq}'")
    for name, value in (
        ("window_half_width", window_half_width),
        ("smooth_width", smooth_width),
        ("min_duration", min_duration),
        ("max_gap", max_gap),
    ):
        if value is not None:
            validate_int_param(name, value)
    if freq == "daily":
        return (
            5 if window_half_width is None else int(window_half_width),
            31 if smooth_width is None else int(smooth_width),
            5 if min_duration is None else int(min_duration),
            2 if max_gap is None else int(max_gap),
        )
    return (
        0 if window_half_width is None else int(window_half_width),
        1 if smooth_width is None else int(smooth_width),
        1 if min_duration is None else int(min_duration),
        0 if max_gap is None else int(max_gap),
    )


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
    if not _is_real_number(min_valid_fraction):
        raise ValueError(f"min_valid_fraction must be a finite real number in [0.0, 1.0], got {min_valid_fraction!r}")
    mvf = float(min_valid_fraction)
    if not math.isfinite(mvf) or not (0.0 <= mvf <= 1.0):
        raise ValueError(f"min_valid_fraction must be in [0.0, 1.0], got {min_valid_fraction!r}")
    validate_int_param("min_valid_count", min_valid_count, minimum=0)
    window_half_width = validate_int_param("window_half_width", window_half_width, minimum=0)
    smooth_width = validate_int_param("smooth_width", smooth_width, minimum=1)
    if window_half_width > 65535 or smooth_width > 65535:
        raise ValueError(
            "window_half_width and smooth_width cannot exceed 65535 steps "
            f"(got window_half_width={window_half_width!r}, smooth_width={smooth_width!r})"
        )
    if min_duration is not None:
        validate_int_param("min_duration", min_duration, minimum=1)
    if max_gap is not None:
        validate_int_param("max_gap", max_gap, minimum=0)
    if max_pad_length is not None:
        validate_int_param("max_pad_length", max_pad_length, minimum=0)
    if lower_bound is not None:
        if not _is_real_number(lower_bound) or not math.isfinite(float(lower_bound)):
            raise ValueError(f"lower_bound must be finite or None, got {lower_bound!r}")


def _thresholds(event: str, method: str, pctile_high: Any, pctile_low: Any, std_high: Any, std_low: Any) -> dict[str, float]:
    if method == "std":
        normalize, prefix, high, low = _normalize_std_multiplier, "std", std_high, std_low
        return {
            f"{prefix}_{side}": normalize(value, f"{prefix}_{side}")
            for side, value in (("high", high), ("low", low)) if event in (side, "both")
        }
    lo, hi = validate_percentile_pair(pctile_low, pctile_high, event=event)
    return {
        f"pctile_{side}": value
        for side, value in (("high", hi), ("low", lo)) if event in (side, "both")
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
        max_pad_length=max_pad_length,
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


def _experiment_metadata(
    params,
    base,
    input_hash,
    cal_det,
    tile_dtype,
    *,
    var: str | None = None,
    time_dim: str | None = "auto",
    include_zarr_chunks: bool = True,
) -> dict[str, Any]:
    from marine_extremes import __version__

    fields = {
        **params, "marine_extremes_version": __version__, "provenance_schema": 3,
        "working_dtype": str(tile_dtype), "compute_dtype": "float64", "calendar": cal_det.calendar,
        "detect_period": [str(cal_det.raw_time[0]), str(cal_det.raw_time[-1])],
        "det_time_len": len(cal_det.raw_time),
    }
    if input_hash is not None:
        fields.update(
            input_hash=input_hash,
            baseline_hash=baseline_identity(
                base, cal_det, var=var, time_dim=time_dim, include_zarr_chunks=include_zarr_chunks
            ),
        )
        fields["experiment_hash"] = compute_shard_config_hash(fields)
    return fields


def _output_metadata(opened, var, base, cal_det, clim_dtype, intensity_dtype, events_dtype, diagnostics):
    """Keep the initialized store and its writers on the same output schema."""
    fields = {
        "decoded_dtype": opened.decoded_dtype, "decode_policy": opened.decode_policy,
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
