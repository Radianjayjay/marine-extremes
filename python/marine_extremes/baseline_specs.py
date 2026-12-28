"""Baseline specification dataclasses, detrended-climatology schema, and normalization."""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np
import xarray as xr

from marine_extremes import geography
from marine_extremes.calendar import validate_calendar
from marine_extremes.parameters import validate_int_param

DateLike = str | int | Any
DataInput = Any

# ============================================================================
# Public baseline specification dataclasses
# ============================================================================

@dataclass(frozen=True)
class FixedBaseline:
    """Fixed reference-period climatology baseline (classic Hobday et al. 2016)."""

    start: DateLike | None = None
    end: DateLike | None = None
    clim_data: DataInput | None = None
    clim_time: Any | None = None
    clim_var: str | None = None

@dataclass(frozen=True)
class DetrendedBaseline:
    """Detrended baseline removing linear or quadratic trends before climatology and detection."""

    method: Literal["linear", "quadratic"] = "linear"
    start: DateLike | None = None
    end: DateLike | None = None
    fit_period: tuple[DateLike | None, DateLike | None] | None = None
    deseasonalize: bool = True

    def __post_init__(self) -> None:
        if self.method not in ("linear", "quadratic"):
            raise ValueError(
                f"DetrendedBaseline method must be 'linear' or 'quadratic', got '{self.method}'"
            )
        if not isinstance(self.deseasonalize, (bool, np.bool_)):
            raise TypeError(f"DetrendedBaseline.deseasonalize must be bool, got {type(self.deseasonalize).__name__}")

@dataclass(frozen=True)
class MovingBaseline:
    """Customizable moving/shifting baseline window (e.g., centered 11-year or 31-year)."""

    window_years: int = 31
    center: bool = True
    boundary: Literal["clamp", "shrink"] = "clamp"
    clim_data: DataInput | None = None
    clim_time: Any | None = None
    clim_var: str | None = None

    def __post_init__(self) -> None:
        validate_int_param("window_years", self.window_years, minimum=1)
        if self.boundary not in ("clamp", "shrink"):
            raise ValueError("MovingBaseline.boundary must be 'clamp' or 'shrink'")

@dataclass(frozen=True)
class FixedThreshold:
    """Explicit physical/ecological threshold (scalar or spatial DataArray/ndarray)."""

    threshold_high: float | np.ndarray | xr.DataArray | None = None
    threshold_low: float | np.ndarray | xr.DataArray | None = None
    climatology: float | np.ndarray | xr.DataArray = 0.0

_TREND_COEFFICIENTS = ("trend_intercept", "trend_slope_per_step", "trend_quad_per_step2")
_REPLAY_DTYPES = {
    "trend_t_mean": "f8", "trend_scale": "f8", "trend_a1": "f8", "trend_a2": "f8",
    "trend_u2_mean": "f8", "trend_fit_mean": "f8", "trend_n_fit": "i8", "trend_raw_quadratic": "i1",
}


def _restore_climatology_coords(ds):
    ds = geography.restore_coords(ds)
    if "squeezed_coordinates" not in ds.attrs:
        return ds
    selected = json.loads(ds.attrs["squeezed_coordinates"])
    return ds.assign_coords({
        key: xr.Variable((), label, attrs={"units": units}) for key, (label, units) in selected.items()
        if key not in ds.variables
    })


def _trend_model(ds: xr.Dataset) -> xr.Dataset | None:
    attrs = ds.attrs
    if not ("detrend_schema_version" in attrs or "detrended" in str(attrs.get("baseline", "")).lower()
            or any(str(k).startswith("trend_") for k in ds.data_vars)):
        return None
    required = (*_TREND_COEFFICIENTS, *_REPLAY_DTYPES)
    if (attrs.get("detrend_schema_version") != 1 or attrs.get("trend_applied_to_climatology") != 1
            or not all(k in ds for k in required)
            or not all(k in attrs for k in ("trend_time_origin", "trend_calendar", "trend_time_unit",
                                             "trend_method", "trend_order", "trend_fit_period", "trend_deseasonalize"))):
        raise ValueError(
            "Cannot apply a legacy or incomplete detrended climatology to raw data without v1 centering "
            "and time origin metadata. Recompute with compute_climatology or manually detrend the data "
            "and supply only the corrected curves to ExternalClimatology."
        )
    curve = next((ds[k] for k in ("seas", "clim", "thresh_high", "thresh_low") if k in ds), None)
    dims = tuple(d for d in curve.dims if d != "doy") if curve is not None else ()
    if curve is None or "doy" not in curve.dims or any(ds[k].dims != dims for k in required):
        raise ValueError("Detrended model spatial dimensions must match the climatology.")
    if (attrs["trend_method"], attrs["trend_order"]) not in (("linear", 1), ("quadratic", 2)):
        raise ValueError("Invalid detrended model method or order.")
    if validate_calendar(attrs["trend_calendar"], name="trend calendar") is None:
        raise ValueError("Missing trend calendar.")
    if attrs["trend_time_unit"] not in ("daily", "monthly"):
        raise ValueError("Unsupported detrended model trend_time_unit.")
    return ds[list(required)]


@dataclass(frozen=True)
class ExternalClimatology:
    """Reuse precomputed seasonal climatology and threshold arrays."""

    seas: xr.DataArray | xr.Dataset | np.ndarray | str | Path
    thresh_high: xr.DataArray | xr.Dataset | np.ndarray | str | Path | None = None
    thresh_low: xr.DataArray | xr.Dataset | np.ndarray | str | Path | None = None

    _calendar: str | None = field(default=None, repr=False, kw_only=True)
    _trend: xr.Dataset | None = field(default=None, repr=False, kw_only=True)

    @classmethod
    def from_dataset(cls, ds: xr.Dataset) -> ExternalClimatology:
        """Construct from a Dataset returned by ``compute_climatology``."""
        ds = _restore_climatology_coords(ds)
        seas = ds["seas"] if "seas" in ds else ds["clim"]
        th_h = ds["thresh_high"] if "thresh_high" in ds else None
        th_l = ds["thresh_low"] if "thresh_low" in ds else None
        return cls(
            seas=seas, thresh_high=th_h, thresh_low=th_l, _trend=_trend_model(ds),
            _calendar=ds.attrs.get("reference_calendar", ds.attrs.get("calendar")),
        )

BaselineSpec = (
    FixedBaseline
    | DetrendedBaseline
    | MovingBaseline
    | FixedThreshold
    | ExternalClimatology
)

def normalize_baseline(baseline: BaselineSpec | tuple[DateLike, DateLike] | None) -> BaselineSpec:
    """Coerce shorthand baseline specifications into a BaselineSpec object."""
    if baseline is None:
        return FixedBaseline()
    if isinstance(
        baseline,
        (FixedBaseline, DetrendedBaseline, MovingBaseline, FixedThreshold, ExternalClimatology),
    ):
        return baseline
    if isinstance(baseline, Sequence) and not isinstance(baseline, (str, bytes)) and len(baseline) == 2:
        return FixedBaseline(start=baseline[0], end=baseline[1])
    raise TypeError(
        "baseline must be a FixedBaseline, DetrendedBaseline, MovingBaseline, "
        "FixedThreshold, ExternalClimatology, (start, end) tuple, or None"
    )
