"""Baseline specifications and polymorphic PreparedBaseline executors."""

from __future__ import annotations

import json
import math
import time
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Literal

import numpy as np
import xarray as xr

from marine_extremes import _core, geography
from marine_extremes.calendar import (
    CALENDAR_FAMILIES,
    CalendarInfo,
    build_period_mask,
    effective_feb29_mode,
    encode_reference_axis,
    encode_time_axis,
    validate_calendar,
)
from marine_extremes.cf import cf_auxiliary_vars, check_temperature_units, resolve_time_dim
from marine_extremes.compat import CompatProfile
from marine_extremes.io import ClimSideWriter as _ClimSideWriter
from marine_extremes.masking import _check_physical_coords, _check_selected_coords, normalize_mask
from marine_extremes.parameters import validate_int_param
from marine_extremes.streaming import (
    OpenedInput,
    SpatialTile,
    _apply_region,
    _mask_decoded_range,
    _squeeze_singleton_dims,
    iter_shard_tiles,
    iter_spatial_tiles,
    load_tile_as_pixels_x_time,
    open_data_input,
    open_path_dataset,
    resolve_region_dim,
    slice_region,
)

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


_SIDE_TREND_DTYPES = {"trend_quad_per_step2": "f8", **_REPLAY_DTYPES}


class _TrendTile(np.ndarray):
    """Three public coefficients plus the replay columns for the same active rows."""
    replay: dict[str, np.ndarray]


class ClimSideWriter(_ClimSideWriter):
    """Extend the staged climatology with replay columns, keeping the primary sink's three coefficients."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if not self._write_trend:
            return
        try:
            for name, dtype in _SIDE_TREND_DTYPES.items():
                fill = np.nan if dtype == "f8" else 0
                if self._fmt == "netcdf":
                    self._ds.createVariable(name, dtype, self._spatial_dims, fill_value=fill if dtype == "f8" else False)
                else:
                    self._group.create_array(
                        name, shape=self._spatial_shape, chunks=self._group["trend_intercept"].chunks,
                        dimension_names=self._spatial_dims, dtype=dtype, fill_value=fill,
                    )
        except BaseException:
            self.close()
            raise

    def record_tile(self, tile, active_local, *, trend=None, **kwargs):
        super().record_tile(tile, active_local, trend=trend, **kwargs)
        if not self._write_trend:
            return
        for name, dtype in _SIDE_TREND_DTYPES.items():
            column = np.full(tile.n_pixels, np.nan if dtype == "f8" else 0, dtype=dtype)
            if active_local.size:
                column[active_local] = trend[:, 2] if name == "trend_quad_per_step2" else trend.replay[name]
            self._write_var(name, tile, column.reshape(tile.tile_shape), 0)


def _trend_metadata(base: DetrendedBaseline, cal: CalendarInfo, fit_mask: np.ndarray, dtype: np.dtype) -> dict[str, Any]:
    def date(i):
        return f"{cal.years[i]:04d}-{cal.months[i]:02d}-{cal.days[i]:02d}"

    fit = np.flatnonzero(fit_mask)
    return {
        "detrend_schema_version": 1,
        "trend_method": base.method,
        "trend_input_dtype": str(dtype),
        "trend_order": 1 if base.method == "linear" else 2,
        "trend_time_origin": date(0),
        "trend_time_unit": cal.freq,
        "trend_calendar": cal.calendar,
        "trend_fit_period": json.dumps([date(fit[0]), date(fit[-1])]),
        # NetCDF attributes cannot store booleans.
        "trend_deseasonalize": int(base.deseasonalize),
        "trend_applied_to_climatology": 1,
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


def _trend_steps(model: xr.Dataset, cal: CalendarInfo) -> np.ndarray:
    """Both time axes have been checked for consecutive daily or monthly steps."""
    attrs = model.attrs
    calendar = attrs["trend_calendar"].lower().strip()
    if attrs["trend_time_unit"] != cal.freq or CALENDAR_FAMILIES[calendar] != CALENDAR_FAMILIES[cal.calendar]:
        raise ValueError("Detrended replay requires the original frequency and calendar.")
    try:
        year, month, day = map(int, attrs["trend_time_origin"].split("-"))
        first = (int(cal.years[0]), int(cal.months[0]), int(cal.days[0]))
        if CALENDAR_FAMILIES[calendar] == "gregorian" and not cal.is_cftime:
            origin = np.datetime64(attrs["trend_time_origin"], "D")
            offset = int((np.datetime64(cal.raw_time[0], "D") - origin).astype(int))
        else:
            import cftime

            origin = cftime.datetime(year, month, day, calendar=calendar)
            offset = (cftime.datetime(*first, calendar=calendar) - origin).days
        if cal.freq == "monthly":
            offset = (first[0] - year) * 12 + first[1] - month
    except (ValueError, TypeError, AttributeError, OverflowError) as exc:
        raise ValueError("Invalid detrended model trend_time_origin. Recompute the climatology.") from exc
    return np.arange(cal.years.size, dtype=np.float64) + offset


def _replay_trend(values, steps, params):
    """Evaluate the Rust polynomial in its original order, with one row of scratch space."""
    counts = params["trend_n_fit"]
    if not np.all(np.isfinite(counts) & (counts >= 0) & (counts == np.floor(counts))):
        raise ValueError("Invalid trend_n_fit in detrended climatology.")
    if not np.isin(params["trend_raw_quadratic"], (0, 1)).all():
        raise ValueError("Invalid trend_raw_quadratic in detrended climatology.")
    fitted = counts >= 2
    for key, column in params.items():
        if not np.isfinite(column[fitted]).all():
            raise ValueError(f"Invalid {key} in detrended climatology.")
    corrected = values.astype(np.float64, copy=False)
    for i, row in enumerate(corrected):
        if not fitted[i]:
            row.fill(np.nan)
            continue
        scale = params["trend_scale"][i]
        if scale <= 0:
            raise ValueError("Invalid trend_scale in detrended climatology.")
        u = (steps - params["trend_t_mean"][i]) / scale
        a1, a2 = params["trend_a1"][i], params["trend_a2"][i]
        if params["trend_raw_quadratic"][i]:
            removed = (params["trend_intercept"][i] + a1 * u + a2 * u * u) - params["trend_fit_mean"][i]
        else:
            removed = a1 * u + a2 * (u * u - params["trend_u2_mean"][i])
        row[~np.isfinite(row)] = np.nan
        row -= removed
    return corrected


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

# ============================================================================
# Shared validation & external array helpers for baseline adapters
# ============================================================================

@dataclass(frozen=True)
class RunContext:
    """Validated run-wide parameters passed into the PreparedBaseline seam."""

    opened: OpenedInput
    cal_full: CalendarInfo
    cal_det: CalendarInfo
    det_slice: slice
    tile_dtype: np.dtype
    prof: CompatProfile
    feb29: str
    freq: Literal["daily", "monthly"]
    calendar: str | None
    var: str | None
    time_dim: str | None
    squeeze_singleton: bool | str | Sequence[str]
    ev_mode: Literal["high", "low", "both"]
    event_raw: str
    p_hi: float
    p_lo: float
    threshold_method: Literal["percentile", "std"]
    w_half: int
    sm_w: int
    min_dur: int
    mgap: int
    max_pad_length: int
    min_valid_fraction: float
    min_valid_count: int
    lower_bound: float | None
    bound_policy: str
    eff_return_clim: bool
    eff_return_int: bool
    eff_return_dcat: bool
    eff_return_ecat: bool
    return_diagnostics: bool
    writes_grids: bool
    full_spatial_coords: dict[str, np.ndarray]
    auto_dtype: bool = False
    eff_return_n_valid: bool = False
    has_clim_out: bool = False
    shard_outer_slice: tuple[str, slice] | None = None
    full_spatial_shape: tuple[int, ...] | None = None
    shard_bounds: Any = None
    planning_warnings: list[str] | None = None

def _validate_percentiles(
    ev_mode: str,
    event_raw: str,
    p_hi: float,
    p_lo: float,
    threshold_method: str = "percentile",
) -> None:
    """Verify required upper/lower threshold parameters for percentile or std mode."""
    if threshold_method == "std":
        if ev_mode in ("high", "both") and (math.isnan(p_hi) or p_hi <= 0.0):
            raise ValueError(f"event='{event_raw}' with threshold_method='std' requires std_high > 0.")
        if ev_mode in ("low", "both") and (math.isnan(p_lo) or p_lo <= 0.0):
            raise ValueError(f"event='{event_raw}' with threshold_method='std' requires std_low > 0.")
        return
    if ev_mode in ("high", "both") and math.isnan(p_hi):
        raise ValueError(f"event='{event_raw}' requires a non-None pctile_high.")
    if ev_mode in ("low", "both") and math.isnan(p_lo):
        raise ValueError(f"event='{event_raw}' requires a non-None pctile_low.")
    if ev_mode == "both" and p_lo >= p_hi:
        raise ValueError(f"event='both' requires pctile_low < pctile_high (got {p_lo} >= {p_hi}).")

def _baseline_region(da, ctx, time_dim):
    """Resolve primary region keys on this source, skipping already wrapped axes."""
    present = {}
    squeeze = set()
    for key, bounds in (ctx.opened.region_axes or {}).items():
        try:
            dim = resolve_region_dim(da, key, time_dim=time_dim)
        except ValueError:
            continue  # Preselected or broadcast axis.
        target = ctx.full_spatial_coords.get(dim)
        if target is None or dim not in da.coords or not np.array_equal(da[dim].values, target):
            present[key] = bounds
        if key in ctx.opened.squeezed_coords:
            squeeze.add(dim)
    return present, squeeze


def _prepare_baseline_array(obj: Any, ctx: RunContext, *, slice_region_first: bool = False) -> Any:
    """Select labeled axes and verify their values before positional sharding."""
    outer_dim, outer_sl = ctx.shard_outer_slice or (None, None)
    expected_outer_len = ctx.full_spatial_shape[0] if ctx.full_spatial_shape else None
    if isinstance(obj, xr.DataArray):
        obj = _mask_decoded_range(obj)
        axes, squeeze = _baseline_region(obj, ctx, ctx.opened.time_dim)

        def validate_outer() -> None:
            if outer_dim in obj.dims and obj.sizes[outer_dim] != expected_outer_len:
                raise ValueError(
                    f"External array dim '{outer_dim}' has length {obj.sizes[outer_dim]}, expected {expected_outer_len}."
                )

        if not slice_region_first:
            validate_outer()
        obj = slice_region(obj, axes, time_dim=ctx.opened.time_dim)
        if slice_region_first:
            validate_outer()
        _check_selected_coords(ctx.opened, obj, "Baseline")
        squeeze.update(ctx.opened.squeezed_coords)
        obj = _squeeze_singleton_dims(obj, ctx.opened.time_dim, tuple(squeeze))
        return obj.isel({outer_dim: outer_sl}) if outer_dim in obj.dims else obj
    if outer_sl is None or obj is None or np.ndim(obj) == 0:
        return obj
    arr = np.asarray(obj)
    if expected_outer_len is not None and arr.shape[0] != expected_outer_len:
        raise ValueError(
            f"External array outer dimension length {arr.shape[0]} does not match expected {expected_outer_len}."
        )
    return arr[outer_sl]

def _check_grid_coordinates(opened: OpenedInput, *arrays: Any) -> None:
    """Compare labeled baseline axes before positional tile reads. Unlabeled axes still broadcast."""
    for arr in arrays:
        if isinstance(arr, xr.DataArray):
            _check_physical_coords(opened.da, arr, "Baseline")
            for key in opened.spatial_dims:
                if key in arr.dims and key in arr.coords and key in opened.da.coords:
                    if not arr[key].variable.equals(opened.da[key].variable):
                        raise ValueError(f"Baseline coordinate '{key}' does not match the input grid.")


def reference_calendar(opened: OpenedInput, freq, fallback: str | None) -> CalendarInfo:
    """Prefer the reference coordinate's own calendar over the detection override."""
    return encode_reference_axis(opened.da.coords[opened.time_dim], freq, fallback)


def reference_dtype(dtype: np.dtype, target: xr.DataArray, *values: Any) -> np.dtype:
    """Resolve tile precision before memory planning. Python literals have no declared dtype."""
    dtypes = [v.dtype for v in values if hasattr(v, "dtype")]
    if not dtypes:
        return dtype
    common = np.result_type(dtype, target.dtype, *dtypes)
    return np.dtype(np.float64 if common.itemsize > 4 else np.float32)


def _apply_replay_working_dtype(dtype: np.dtype, model: xr.Dataset | None, auto_dtype: bool) -> np.dtype:
    """Restore a detrended climatology's fitting precision when working_dtype='auto'."""
    if model is not None and auto_dtype:
        saved = model.attrs.get("trend_input_dtype", model.attrs.get("working_dtype"))
        if saved is not None:
            if saved not in ("float32", "float64"):
                raise ValueError("Invalid trend_input_dtype in detrended climatology.")
            return np.dtype(saved)
    return dtype


def resolve_baseline_working_dtype(
    base: Any,
    target: xr.DataArray,
    target_dtype: np.dtype,
    *,
    auto_dtype: bool,
    var: str | None = None,
    time_dim: str = "auto",
    region: Any = None,
    squeeze_singleton: bool = False,
) -> np.dtype:
    """Shared working precision resolver for init_zarr_output and workers, including detrended replay."""
    if not auto_dtype:
        return target_dtype
    from contextlib import ExitStack

    with ExitStack() as refs:
        values: list[Any] = []
        model: xr.Dataset | None = None
        if isinstance(base, ExternalClimatology):
            seen: dict[Any, tuple[xr.Dataset, xr.Dataset | None]] = {}
            for source, names in (
                (base.seas, ("seas", "clim")),
                (base.thresh_high, ("thresh_high",)),
                (base.thresh_low, ("thresh_low",)),
            ):
                if source is None:
                    continue
                if isinstance(source, (str, Path, xr.Dataset)):
                    key = Path(source) if isinstance(source, (str, Path)) else source
                    cache_key = key if isinstance(key, Path) else id(key)
                    if cache_key not in seen:
                        if isinstance(key, xr.Dataset):
                            ds_ext = key
                        else:
                            ds_ext, _ = open_path_dataset(key)
                            refs.callback(ds_ext.close)
                        seen[cache_key] = ds_ext, _trend_model(ds_ext)
                    ds_ext, src_model = seen[cache_key]
                    if model is None and src_model is not None:
                        model = src_model
                    values.append(_external_variable(ds_ext, names))
                else:
                    values.append(source)
        elif isinstance(base, FixedThreshold):
            values = [base.climatology, base.threshold_high, base.threshold_low]
        elif getattr(base, "clim_data", None) is not None:
            ref = open_data_input(
                base.clim_data,
                var=base.clim_var or var,
                time=base.clim_time,
                time_dim=time_dim,
                squeeze_singleton=False if region else squeeze_singleton,
            )
            refs.callback(ref.close)
            values = [ref.da]
        resolved = reference_dtype(target_dtype, target, *values)
        return _apply_replay_working_dtype(resolved, model, auto_dtype)


def _check_reference_calendar(target: CalendarInfo, reference: str | None) -> None:
    """Only Gregorian, Julian and all-leap calendars share the Feb 29 DOY slot."""
    ref = validate_calendar(reference, name="reference calendar")
    if ref is None:
        return
    families = {CALENDAR_FAMILIES[target.calendar], CALENDAR_FAMILIES[ref]}
    if len(families) > 1 and not families <= {"gregorian", "julian", "all_leap"}:
        raise ValueError(
            f"Reference calendar '{ref}' is incompatible with detection calendar '{target.calendar}': "
            "different day-of-year grids require an explicit calendar conversion."
        )


def _open_and_validate_clim_source(
    clim_data: Any,
    clim_var: str | None,
    clim_time: Any,
    ctx: RunContext,
) -> tuple[OpenedInput, CalendarInfo]:
    """Open external climatology input and verify spatial grid and calendar compatibility."""
    from marine_extremes.spool import SpoolHandle

    if isinstance(clim_data, SpoolHandle):
        if ctx.shard_bounds is not None:
            if clim_data.shard_bounds is not None:
                if (
                    clim_data.shard_bounds.shard != ctx.shard_bounds.shard
                    or clim_data.shard_bounds.full_spatial_shape != ctx.shard_bounds.full_spatial_shape
                ):
                    raise ValueError(
                        f"clim_data SpoolHandle shard {clim_data.shard_bounds.shard} "
                        f"(grid {clim_data.shard_bounds.full_spatial_shape}) does not match "
                        f"detect() shard {ctx.shard_bounds.shard} (grid {ctx.shard_bounds.full_spatial_shape})."
                    )
            elif ctx.shard_outer_slice is not None and clim_data.cache_path is None:
                raise ValueError(
                    "Cannot pair an unsharded clim_data SpoolHandle with outer-sliced sharded data; "
                    f"open clim_data with mx.open_spool(..., shard='{ctx.shard_bounds.shard}')."
                )
        elif clim_data.shard_bounds is not None:
            raise ValueError(
                f"clim_data SpoolHandle was opened for shard {clim_data.shard_bounds.shard}, "
                "cannot pair with unsharded detect()."
            )

    ext = open_data_input(
        clim_data,
        var=clim_var or ctx.var,
        time=clim_time,
        time_dim=ctx.time_dim,
        squeeze_singleton=False if ctx.opened.region_axes is not None else (ctx.squeeze_singleton or tuple(ctx.opened.squeezed_coords)),
    )
    try:
        if ctx.opened.region_axes is not None and ext.spool is None:
            present, squeeze = _baseline_region(ext.da, ctx, ext.time_dim)
            requested = ctx.opened.region_squeeze or ctx.squeeze_singleton
            if requested is True:
                squeeze.update(set(ext.spatial_dims).difference(ctx.opened.spatial_dims))
            elif requested:
                squeeze.update((requested,) if isinstance(requested, str) else requested)
            _apply_region(ext, present, None, tuple(squeeze))
        _check_selected_coords(ctx.opened, ext.da, "Baseline", ext.squeezed_coords)
        if ctx.shard_outer_slice is not None and (
            ext.spool is None or (isinstance(clim_data, SpoolHandle) and clim_data.shard_bounds is None)
        ):
            outer_dim, outer_sl = ctx.shard_outer_slice
            expected_full = ctx.full_spatial_shape
            if expected_full is not None and (
                ext.spatial_dims != ctx.opened.spatial_dims or ext.spatial_shape != expected_full
            ):
                raise ValueError(
                    f"External clim_data spatial grid {dict(zip(ext.spatial_dims, ext.spatial_shape, strict=False))} "
                    f"does not match data grid {dict(zip(ctx.opened.spatial_dims, expected_full, strict=False))}."
                )
            if outer_dim in ext.da.dims:
                ext.slice_outer(outer_sl)
        cal_c = reference_calendar(ext, ctx.freq, ctx.calendar)
        _check_reference_calendar(ctx.cal_full, cal_c.calendar)
        if ext.spatial_dims != ctx.opened.spatial_dims or ext.spatial_shape != ctx.opened.spatial_shape:
            raise ValueError(
                f"External clim_data spatial grid {dict(zip(ext.spatial_dims, ext.spatial_shape, strict=False))} "
                f"does not match data grid {dict(zip(ctx.opened.spatial_dims, ctx.opened.spatial_shape, strict=False))}."
            )
        _check_grid_coordinates(ctx.opened, ext.da)
        ext.region_mask = ctx.opened.spatial_selection() if ext.spool is not None else ctx.opened.region_mask
        if ext.spool is None and ctx.opened.mask is not None and ctx.opened.time_dim not in ctx.opened.mask.dims:
            ext.mask = normalize_mask(ctx.opened.mask, ext, squeeze_singleton=ctx.squeeze_singleton)
        return ext, cal_c
    except BaseException:
        ext.close()
        raise

def _check_da_spatial(
    val: xr.DataArray,
    spatial_dims: tuple[str, ...],
    spatial_shape: tuple[int, ...],
    label: str,
    extra_dims: tuple[str, ...] = (),
) -> None:
    """Validate DataArray dims against allowed spatial/extra dims and expected spatial lengths."""
    allowed = (*spatial_dims, *extra_dims)
    unknown = [d for d in val.dims if d not in allowed]
    if unknown:
        raise ValueError(f"{label} DataArray has unexpected dims {unknown}; expected subset of {allowed}.")
    for d in spatial_dims:
        if d in val.dims:
            expected_len = spatial_shape[spatial_dims.index(d)]
            if val.sizes[d] != expected_len:
                raise ValueError(
                    f"{label} DataArray dim '{d}' has length {val.sizes[d]}, expected {expected_len}."
                )

def _validate_and_broadcast_spatial(
    val: float | np.ndarray | xr.DataArray | None,
    tile: SpatialTile,
    spatial_dims: tuple[str, ...],
    spatial_shape: tuple[int, ...],
    n_det: int,
    default: float = float("nan"),
) -> np.ndarray:
    """Broadcast a scalar or spatial DataArray/ndarray to ``(tile.n_pixels, n_det)`` float64."""
    if val is None:
        return np.full((tile.n_pixels, n_det), default, dtype=np.float64)
    if np.ndim(val) == 0:
        return np.full((tile.n_pixels, n_det), float(val), dtype=np.float64)
    _validate_fixed_threshold_spec(val, spatial_dims, spatial_shape)
    if isinstance(val, xr.DataArray):
        sub = val.isel({d: tile.isel_dict[d] for d in spatial_dims if d in val.dims})
        present = [d for d in spatial_dims if d in sub.dims]
        arr = np.asarray(sub.transpose(*present).values, dtype=np.float64)
        shape_with_ones = tuple(tile.tile_shape[i] if d in present else 1 for i, d in enumerate(spatial_dims))
        tile_arr = np.broadcast_to(arr.reshape(shape_with_ones), tile.tile_shape).reshape(tile.n_pixels, 1)
        return np.ascontiguousarray(np.broadcast_to(tile_arr, (tile.n_pixels, n_det)), dtype=np.float64)
    arr = np.asarray(val)
    if not spatial_dims:
        return np.full((tile.n_pixels, n_det), float(arr.reshape(())), dtype=np.float64)
    sub_arr = arr[tuple(tile.isel_dict[d] for d in spatial_dims)].reshape(tile.n_pixels, 1)
    return np.ascontiguousarray(np.broadcast_to(sub_arr, (tile.n_pixels, n_det)), dtype=np.float64)

def _external_variable(source: xr.Dataset, hints: tuple[str, ...]) -> xr.DataArray:
    for hint in hints:
        if hint in source:
            return source[hint]
    aux = cf_auxiliary_vars(source)
    primary = [str(v) for v in source.data_vars if str(v) not in aux]
    if len(primary) == 1:
        return source[primary[0]]
    raise KeyError(f"Could not find any of {hints} in external climatology dataset")


def _extract_external_clim_tile(
    obj: xr.DataArray | np.ndarray | None,
    tile: SpatialTile,
    spatial_dims: tuple[str, ...],
    spatial_shape: tuple[int, ...],
    extra_dims: tuple[str, ...],
    extra_shape: tuple[int, ...],
    *,
    time_dim: str | None = None,
    time_slice: slice | None = None,
    n_full_time: int | None = None,
) -> np.ndarray:
    """Slice and broadcast an external climatology array onto ``(tile.n_pixels, *extra_shape)``."""
    if obj is None:
        return np.full((tile.n_pixels, *extra_shape), np.nan, dtype=np.float64)
    if isinstance(obj, xr.DataArray):
        missing = [d for d in extra_dims if d not in obj.dims]
        if missing:
            raise ValueError(f"ExternalClimatology DataArray missing required dims {missing}; has {obj.dims}.")
        _check_da_spatial(obj, spatial_dims, spatial_shape, "ExternalClimatology", extra_dims=extra_dims)
        sel: dict[str, Any] = {d: tile.isel_dict[d] for d in spatial_dims if d in obj.dims}
        if time_dim is not None and time_slice is not None and time_dim in obj.dims:
            t_len = obj.sizes[time_dim]
            n_det = extra_shape[0]
            if n_full_time is not None and t_len == n_full_time and t_len != n_det:
                sel[time_dim] = time_slice
            elif t_len != n_det:
                raise ValueError(
                    f"ExternalClimatology dim '{time_dim}' has length {t_len}; expected {n_det} (detect_period) or {n_full_time} (full input)."
                )
        sub = obj.isel(sel)
        present_sp = [d for d in spatial_dims if d in sub.dims]
        sub = sub.transpose(*present_sp, *extra_dims)
        actual_extra = tuple(sub.sizes[d] for d in extra_dims)
        if actual_extra != extra_shape:
            raise ValueError(f"ExternalClimatology dims {extra_dims} have shape {actual_extra}, expected {extra_shape}.")
        arr = np.asarray(sub.values, dtype=np.float64)
        shape_with_ones = tuple(tile.tile_shape[i] if d in present_sp else 1 for i, d in enumerate(spatial_dims)) + extra_shape
        tiled = np.broadcast_to(arr.reshape(shape_with_ones), (*tile.tile_shape, *extra_shape))
        return np.ascontiguousarray(tiled.reshape(tile.n_pixels, *extra_shape), dtype=np.float64)

    arr = np.asarray(obj)
    if not spatial_dims:
        if time_slice is not None and n_full_time is not None and arr.shape == (n_full_time,) and arr.shape != extra_shape:
            arr = arr[time_slice]
        if arr.shape != extra_shape:
            raise ValueError(f"1D ExternalClimatology array shape {arr.shape} != expected {extra_shape}.")
        return np.ascontiguousarray(arr.reshape(1, *extra_shape), dtype=np.float64)
    n_sp = len(spatial_dims)
    if arr.ndim < n_sp or arr.shape[:n_sp] != spatial_shape:
        raise ValueError(
            f"ExternalClimatology array spatial shape {arr.shape[:n_sp]} does not match data spatial_shape {spatial_shape}."
        )
    idx_tuple: tuple[Any, ...] = tuple(tile.isel_dict[d] for d in spatial_dims)
    if time_slice is not None and n_full_time is not None and arr.shape[n_sp:] == (n_full_time,) and (n_full_time,) != extra_shape:
        idx_tuple = idx_tuple + (time_slice,)
    else:
        idx_tuple = idx_tuple + (slice(None),) * len(extra_shape)
    sub_arr = arr[idx_tuple]
    if sub_arr.shape != (*tile.tile_shape, *extra_shape):
        raise ValueError(
            f"ExternalClimatology array slice shape {sub_arr.shape} != expected {(*tile.tile_shape, *extra_shape)}."
        )
    return np.ascontiguousarray(sub_arr.reshape(tile.n_pixels, *extra_shape), dtype=np.float64)

# ============================================================================
# PreparedBaseline seam + 5 concrete polymorphic baseline adapters
# ============================================================================

def _find_active_rows(a: np.ndarray, b: np.ndarray | None = None) -> np.ndarray:
    """Return sorted 0-based active row indices using Rust Rayon fast-path when C-contiguous."""
    if (
        a.ndim == 2
        and a.flags.c_contiguous
        and a.dtype in (np.dtype(np.float32), np.dtype(np.float64))
        and (
            b is None
            or (
                b.ndim == 2
                and b.flags.c_contiguous
                and b.dtype in (np.dtype(np.float32), np.dtype(np.float64))
            )
        )
    ):
        return _core.find_active_rows(a, b)
    mask = np.any(np.isfinite(a), axis=1)
    if b is not None:
        mask |= np.any(np.isfinite(b), axis=1)
    return np.flatnonzero(mask).astype(np.int64)

def _prepare_tile_rows(
    a: np.ndarray,
    active_local: np.ndarray,
    dtype: np.dtype,
    b: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray | None, bool]:
    """Return ``(a_arg, b_arg, indexed_rows)`` using zero-copy full tiles when already C-contiguous."""
    if (
        a.flags.c_contiguous
        and a.dtype == dtype
        and (b is None or (b.flags.c_contiguous and b.dtype == dtype))
    ):
        return a, b, True
    a_act = np.ascontiguousarray(a[active_local], dtype=dtype)
    b_act = np.ascontiguousarray(b[active_local], dtype=dtype) if b is not None else None
    return a_act, b_act, False

def _fixed_plan_args(ctx: RunContext) -> tuple[Any, ...]:
    """Positional threshold/window arguments shared by FixedPlan constructors."""
    return (
        ctx.p_hi,
        ctx.p_lo,
        ctx.w_half,
        ctx.sm_w,
        float(ctx.min_valid_fraction),
        ctx.prof.quantile_method,
        ctx.feb29,
        ctx.prof.smooth_nan_policy,
    )

def _fixed_plan_kwargs(ctx: RunContext, **extra: Any) -> dict[str, Any]:
    """Keyword detection/event arguments shared by FixedPlan/MovingPlan constructors."""
    return {
        "det_doys": ctx.cal_det.doys,
        "event_mode": ctx.ev_mode,
        "min_duration": ctx.min_dur,
        "max_gap": ctx.mgap,
        "max_pad_length": ctx.max_pad_length,
        "lower_bound": ctx.lower_bound,
        "bound_policy": ctx.bound_policy,
        "strict_inequality": ctx.prof.strict_inequality,
        "var_ddof": ctx.prof.var_ddof,
        "threshold_method": ctx.threshold_method,
        "min_valid_count": ctx.min_valid_count,
        "det_years": ctx.cal_det.years,
        **extra,
    }

def _curves_plan(ctx: RunContext, **extra: Any) -> Any:
    """Construct a CurvesPlan with common detection/event arguments."""
    return _core.CurvesPlan(
        ctx.ev_mode,
        ctx.min_dur,
        ctx.mgap,
        ctx.max_pad_length,
        ctx.lower_bound,
        ctx.bound_policy,
        ctx.prof.strict_inequality,
        ctx.prof.var_ddof,
        **extra,
    )

class PreparedBaseline:
    """Deep polymorphic execution seam hiding baseline preparation, tile loading, and Rust dispatch."""

    produces_clim: bool = False
    produces_trend: bool = False
    extra_curves_count: int = 0
    _trend: dict[str, xr.DataArray] | None = None
    moving_years: np.ndarray | None = None
    n_clim_eff: int = 0
    n_input_eff: int | None = None

    def __init__(self, ctx: RunContext) -> None:
        self.ctx = ctx
        self._closers: list[Any] = []
        self.science_attrs: dict[str, Any] = {}
        if ctx.opened.squeezed_coords:
            self.science_attrs["squeezed_coordinates"] = json.dumps(ctx.opened.selected_coordinates(), default=str)
        self.last_tile_io_sec: float = 0.0
        self.last_tile_prep_sec: float = 0.0
        self.last_tile_compute_sec: float = 0.0

    def _reference_context(self, *values: Any, calendar: CalendarInfo | None = None) -> RunContext:
        ctx = self.ctx
        check_temperature_units(ctx.opened.da, *values)
        dtype = ctx.tile_dtype
        if ctx.auto_dtype:
            dtype = reference_dtype(dtype, ctx.opened.da, *values)
        feb29 = ctx.feb29
        if calendar is not None:
            feb29 = effective_feb29_mode(calendar, ctx.prof.feb29_mode)
            self.science_attrs.update(reference_calendar=calendar.calendar, reference_feb29_mode=feb29)
        self.ctx = replace(ctx, tile_dtype=dtype, feb29=feb29)
        return self.ctx

    @property
    def want_clim_out(self) -> bool:
        return (self.ctx.eff_return_clim or self.ctx.has_clim_out) and self.produces_clim

    @property
    def want_hi_out(self) -> bool:
        return self.want_clim_out and self.ctx.ev_mode in ("high", "both")

    @property
    def want_lo_out(self) -> bool:
        return self.want_clim_out and self.ctx.ev_mode in ("low", "both")

    @property
    def want_n_valid_out(self) -> bool:
        return self.ctx.eff_return_n_valid and self.produces_clim

    @property
    def want_trend_out(self) -> bool:
        return (self.ctx.writes_grids or self.ctx.has_clim_out) and self.produces_trend

    def _load_separate_tiles(
        self, tile: SpatialTile, src: OpenedInput, clim_slice: slice | None = None
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
        """Read the climate source lazily when only the detection period determines active rows."""
        ctx = self.ctx

        def read(source: OpenedInput, period: slice | None) -> np.ndarray:
            start = time.perf_counter()
            values = load_tile_as_pixels_x_time(source, tile, period, dtype=ctx.tile_dtype)
            self.last_tile_io_sec += time.perf_counter() - start
            return values

        det = read(ctx.opened, ctx.det_slice)
        clim = read(src, clim_slice) if self.want_clim_out or self.want_n_valid_out else None
        start = time.perf_counter()
        active = _find_active_rows(det, clim)
        self.last_tile_prep_sec += time.perf_counter() - start
        if active.size and clim is None:
            clim = read(src, clim_slice)
        return active, det, clim

    def _begin_tile(self) -> None:
        self.last_tile_io_sec = self.last_tile_prep_sec = self.last_tile_compute_sec = 0.0

    def _return_kwargs(self) -> dict[str, Any]:
        ctx = self.ctx
        return {
            "return_clim": self.want_clim_out,
            "return_valid_count": self.want_n_valid_out,
            "return_intensity_ts": ctx.eff_return_int,
            "return_daily_category_ts": ctx.eff_return_dcat,
            "return_event_category_ts": ctx.eff_return_ecat,
            "return_diagnostics": ctx.return_diagnostics,
        }

    def _load_det_only(self, tile: SpatialTile) -> tuple[np.ndarray, np.ndarray | None]:
        """Load only the detection period, returning ``(active_rows, active_values)``."""
        ctx = self.ctx
        t0 = time.perf_counter()
        det_tile = load_tile_as_pixels_x_time(ctx.opened, tile, ctx.det_slice, dtype=ctx.tile_dtype)
        self.last_tile_io_sec = time.perf_counter() - t0
        tp0 = time.perf_counter()
        active_local = _find_active_rows(det_tile)
        if active_local.size == 0:
            self.last_tile_prep_sec = time.perf_counter() - tp0
            return active_local, None
        det_act = np.ascontiguousarray(det_tile[active_local], dtype=ctx.tile_dtype)
        self.last_tile_prep_sec = time.perf_counter() - tp0
        return active_local, det_act

    def _curves_return_kwargs(self) -> dict[str, Any]:
        ctx = self.ctx
        return {
            "return_intensity_ts": ctx.eff_return_int,
            "return_daily_category_ts": ctx.eff_return_dcat,
            "return_event_category_ts": ctx.eff_return_ecat,
            "return_diagnostics": ctx.return_diagnostics,
        }

    def _curve_values(self, array: np.ndarray) -> np.ndarray:
        # The Rust curves interface accepts f64. Honor explicitly requested
        # input rounding before widening, while preserving fitted replay curves.
        if not self.ctx.auto_dtype and self.ctx.tile_dtype == np.float32 and self._trend is None:
            array = array.astype(np.float32)
        return np.ascontiguousarray(array, dtype=np.float64)

    def _run_curves(
        self,
        tile: SpatialTile,
        det_act: np.ndarray,
        seas_ts: np.ndarray,
        hi_ts: np.ndarray,
        lo_ts: np.ndarray,
        active_local: np.ndarray,
    ) -> tuple[np.ndarray, dict[str, Any] | None]:
        tc = time.perf_counter()
        res = self._plan.run_curves(
            det_act,
            self._curve_values(seas_ts),
            self._curve_values(hi_ts),
            self._curve_values(lo_ts),
            active_local,
            tile.n_pixels,
            **self._curves_return_kwargs(),
        )
        self.last_tile_compute_sec = time.perf_counter() - tc
        return active_local, res

    def run_tile(self, tile: SpatialTile) -> tuple[np.ndarray, dict[str, Any] | None]:
        raise NotImplementedError

    def close(self) -> None:
        for obj in self._closers:
            try:
                obj.close()
            except Exception:
                pass
        self._closers.clear()

class _PreparedFixed(PreparedBaseline):
    """Adapter for FixedBaseline (supports optional external clim_data and single-read union slice)."""
    produces_clim = True

    def __init__(self, base: FixedBaseline, ctx: RunContext) -> None:
        super().__init__(ctx)
        _validate_percentiles(ctx.ev_mode, ctx.event_raw, ctx.p_hi, ctx.p_lo, ctx.threshold_method)
        self._ext_opened: OpenedInput | None = None
        try:
            if base.clim_data is not None:
                ext, cal_c = _open_and_validate_clim_source(base.clim_data, base.clim_var, base.clim_time, ctx)
                self._ext_opened = ext
                self._closers.append(ext)
                ctx = self._reference_context(ext.da, calendar=cal_c)
                clim_slice, in_period_sub = cal_c.slice_with_window_buffer(base.start, base.end, ctx.w_half)
                c_years = np.ascontiguousarray(cal_c.years[clim_slice], dtype=np.int32)
                c_doys = np.ascontiguousarray(cal_c.doys[clim_slice], dtype=np.uint16)
            else:
                clim_slice, in_period_sub = ctx.cal_full.slice_with_window_buffer(base.start, base.end, ctx.w_half)
                c_years = np.ascontiguousarray(ctx.cal_full.years[clim_slice], dtype=np.int32)
                c_doys = np.ascontiguousarray(ctx.cal_full.doys[clim_slice], dtype=np.uint16)

            self._clim_slice = clim_slice
            self.n_clim_eff = int(c_years.size)

            # Precompute single-read union optimization when climatology and detection share the same source
            self._union_slice: slice | None = None
            if self._ext_opened is None:
                u_start = min(ctx.det_slice.start, clim_slice.start)
                u_stop = max(ctx.det_slice.stop, clim_slice.stop)
                if (u_stop - u_start) <= 1.5 * ((ctx.det_slice.stop - ctx.det_slice.start) + (clim_slice.stop - clim_slice.start)):
                    self._union_slice = slice(u_start, u_stop)
            self._clim_in_det: bool = (
                self._union_slice is not None
                and clim_slice.start >= ctx.det_slice.start
                and clim_slice.stop <= ctx.det_slice.stop
            )
            self.n_input_eff = (
                int(self._union_slice.stop - self._union_slice.start)
                if self._union_slice is not None
                else (self.n_clim_eff + int(ctx.cal_det.years.size))
            )

            self._plan = _core.FixedPlan(
                c_years,
                c_doys,
                in_period_sub,
                ctx.cal_full.year_len,
                *_fixed_plan_args(ctx),
                **_fixed_plan_kwargs(ctx),
            )
        except BaseException:
            self.close()
            raise

    def run_tile(self, tile: SpatialTile) -> tuple[np.ndarray, dict[str, Any] | None]:
        ctx = self.ctx
        self._begin_tile()
        need_clim_pixels = self.want_clim_out or self.want_n_valid_out
        full_tile: np.ndarray | None = None
        preloaded_clim: np.ndarray | None = None
        t0 = time.perf_counter()
        if self._union_slice is not None:
            u0 = self._union_slice.start
            full_tile = load_tile_as_pixels_x_time(ctx.opened, tile, self._union_slice, dtype=ctx.tile_dtype)
            self.last_tile_io_sec += time.perf_counter() - t0
            tp0 = time.perf_counter()
            det_tile = full_tile[:, ctx.det_slice.start - u0 : ctx.det_slice.stop - u0]
            preloaded_clim = full_tile[:, self._clim_slice.start - u0 : self._clim_slice.stop - u0]
            active_local = _find_active_rows(
                det_tile, preloaded_clim if (need_clim_pixels and not self._clim_in_det) else None
            )
            self.last_tile_prep_sec += time.perf_counter() - tp0
        else:
            src = self._ext_opened if self._ext_opened is not None else ctx.opened
            active_local, det_tile, preloaded_clim = self._load_separate_tiles(tile, src, self._clim_slice)
        if active_local.size == 0:
            return active_local, None
        assert preloaded_clim is not None
        tp3 = time.perf_counter()
        if self._clim_in_det:
            c_rel_start: int | None = self._clim_slice.start - ctx.det_slice.start
            c_rel_stop: int | None = self._clim_slice.stop - ctx.det_slice.start
            det_act, clim_act, indexed_rows = _prepare_tile_rows(det_tile, active_local, ctx.tile_dtype)
        else:
            c_rel_start = None
            c_rel_stop = None
            det_act, clim_act, indexed_rows = _prepare_tile_rows(
                det_tile, active_local, ctx.tile_dtype, preloaded_clim
            )
        if not indexed_rows:
            del full_tile, det_tile, preloaded_clim
        self.last_tile_prep_sec += time.perf_counter() - tp3

        tc = time.perf_counter()
        res = self._plan.run_tile(
            clim_act,
            det_act,
            active_local,
            tile.n_pixels,
            **self._return_kwargs(),
            clim_slice_start=c_rel_start,
            clim_slice_stop=c_rel_stop,
            indexed_rows=indexed_rows,
        )
        self.last_tile_compute_sec = time.perf_counter() - tc
        return active_local, res

class _PreparedDetrended(PreparedBaseline):
    """Adapter for DetrendedBaseline (fused OLS detrend + climatology + detection in Rust)."""
    produces_clim = True
    produces_trend = True

    def __init__(self, base: DetrendedBaseline, ctx: RunContext) -> None:
        super().__init__(ctx)
        _validate_percentiles(ctx.ev_mode, ctx.event_raw, ctx.p_hi, ctx.p_lo, ctx.threshold_method)
        f_start, f_end = base.fit_period if base.fit_period is not None else (None, None)
        fit_mask = build_period_mask(ctx.cal_full, f_start, f_end)
        if not np.any(fit_mask):
            raise ValueError("DetrendedBaseline fit_period selected zero time steps.")
        if ctx.has_clim_out:
            self.science_attrs.update(_trend_metadata(base, ctx.cal_full, fit_mask, ctx.tile_dtype))
        clim_slice, in_period_sub = ctx.cal_full.slice_with_window_buffer(base.start, base.end, ctx.w_half)
        c_years = np.ascontiguousarray(ctx.cal_full.years[clim_slice], dtype=np.int32)
        c_doys = np.ascontiguousarray(ctx.cal_full.doys[clim_slice], dtype=np.uint16)
        self.n_clim_eff = int(ctx.cal_full.years.size)
        self.n_input_eff = int(ctx.cal_full.years.size)

        self._plan = _core.FixedPlan(
            c_years,
            c_doys,
            in_period_sub,
            ctx.cal_full.year_len,
            *_fixed_plan_args(ctx),
            **_fixed_plan_kwargs(
                ctx,
                detrend_order=base.method,
                fit_mask=fit_mask,
                clim_slice_start=clim_slice.start,
                clim_slice_stop=clim_slice.stop,
                det_slice_start=ctx.det_slice.start,
                det_slice_stop=ctx.det_slice.stop,
                full_doys=ctx.cal_full.doys,
                deseasonalize=bool(base.deseasonalize),
            ),
        )

    def run_tile(self, tile: SpatialTile) -> tuple[np.ndarray, dict[str, Any] | None]:
        ctx = self.ctx
        self._begin_tile()
        t0 = time.perf_counter()
        full_tile = load_tile_as_pixels_x_time(ctx.opened, tile, dtype=ctx.tile_dtype)
        self.last_tile_io_sec = time.perf_counter() - t0
        tp0 = time.perf_counter()
        if self.want_clim_out or self.want_n_valid_out or self.want_trend_out:
            active_local = _find_active_rows(full_tile)
        else:
            active_local = _find_active_rows(full_tile[:, ctx.det_slice])
        if active_local.size == 0:
            self.last_tile_prep_sec = time.perf_counter() - tp0
            return active_local, None

        full_act, _, indexed_rows = _prepare_tile_rows(full_tile, active_local, ctx.tile_dtype)
        if not indexed_rows:
            del full_tile
        self.last_tile_prep_sec = time.perf_counter() - tp0
        tc = time.perf_counter()
        res = self._plan.run_detrended_tile(
            full_act,
            active_local,
            tile.n_pixels,
            **self._return_kwargs(),
            indexed_rows=indexed_rows,
            return_replay=ctx.has_clim_out,
        )
        if ctx.has_clim_out:
            coeffs = res["trend"].view(_TrendTile)
            coeffs.replay = {k: res.pop(k) for k in _REPLAY_DTYPES}
            res["trend"] = coeffs
        self.last_tile_compute_sec = time.perf_counter() - tc
        return active_local, res

class _PreparedMoving(PreparedBaseline):
    """Adapter for MovingBaseline using a cached deduplicated Rust MovingSchedule."""
    produces_clim = True

    def __init__(self, base: MovingBaseline, ctx: RunContext) -> None:
        super().__init__(ctx)
        _validate_percentiles(ctx.ev_mode, ctx.event_raw, ctx.p_hi, ctx.p_lo, ctx.threshold_method)
        self._ext_opened: OpenedInput | None = None
        try:
            if base.clim_data is not None:
                ext, cal_c = _open_and_validate_clim_source(base.clim_data, base.clim_var, base.clim_time, ctx)
                self._ext_opened = ext
                self._closers.append(ext)
                ctx = self._reference_context(ext.da, calendar=cal_c)
                c_years, c_doys = cal_c.years, cal_c.doys
            else:
                c_years, c_doys = ctx.cal_full.years, ctx.cal_full.doys

            self.n_clim_eff = int(c_years.size)
            self.n_input_eff = (
                int(ctx.cal_full.years.size)
                if self._ext_opened is None
                else (self.n_clim_eff + int(ctx.cal_det.years.size))
            )
            plan_kw = _fixed_plan_kwargs(ctx)
            plan_kw.pop("det_years")
            self._plan = _core.MovingPlan(
                c_years,
                c_doys,
                ctx.cal_det.years,
                ctx.cal_full.year_len,
                base.window_years,
                base.center,
                base.boundary,
                *_fixed_plan_args(ctx),
                **plan_kw,
            )
            self.moving_years = self._plan.unique_years
        except BaseException:
            self.close()
            raise

    def run_tile(self, tile: SpatialTile) -> tuple[np.ndarray, dict[str, Any] | None]:
        ctx = self.ctx
        self._begin_tile()
        if self._ext_opened is None:
            need_clim_pixels = self.want_clim_out or self.want_n_valid_out
            t0 = time.perf_counter()
            full_tile = load_tile_as_pixels_x_time(ctx.opened, tile, dtype=ctx.tile_dtype)
            self.last_tile_io_sec += time.perf_counter() - t0
            tp0 = time.perf_counter()
            if need_clim_pixels or ctx.det_slice == slice(0, int(ctx.cal_full.years.size)):
                active_local = _find_active_rows(full_tile)
            else:
                active_local = _find_active_rows(full_tile[:, ctx.det_slice])
            if active_local.size == 0:
                self.last_tile_prep_sec += time.perf_counter() - tp0
                return active_local, None
            clim_act, det_act, indexed_rows = _prepare_tile_rows(full_tile, active_local, ctx.tile_dtype)
            det_act = None
            if not indexed_rows:
                del full_tile
            self.last_tile_prep_sec += time.perf_counter() - tp0
            det_kwargs = {"det_slice_start": ctx.det_slice.start, "det_slice_stop": ctx.det_slice.stop}
        else:
            active_local, det_tile, preloaded_clim = self._load_separate_tiles(tile, self._ext_opened)
            if active_local.size == 0:
                return active_local, None
            assert preloaded_clim is not None
            tp3 = time.perf_counter()
            clim_act, det_act, indexed_rows = _prepare_tile_rows(
                preloaded_clim, active_local, ctx.tile_dtype, det_tile
            )
            if not indexed_rows:
                del det_tile, preloaded_clim
            self.last_tile_prep_sec += time.perf_counter() - tp3
            det_kwargs = {}
        tc = time.perf_counter()
        res = self._plan.run_tile(
            clim_act,
            det_act,
            active_local,
            tile.n_pixels,
            **self._return_kwargs(),
            indexed_rows=indexed_rows,
            **det_kwargs,
        )
        self.last_tile_compute_sec = time.perf_counter() - tc
        return active_local, res

def _validate_fixed_threshold_spec(
    val: float | np.ndarray | xr.DataArray | None,
    spatial_dims: tuple[str, ...],
    spatial_shape: tuple[int, ...],
) -> None:
    """Eagerly verify FixedThreshold array dims/shape (runs even on all-NaN grids)."""
    if val is None or np.ndim(val) == 0:
        return
    if isinstance(val, xr.DataArray):
        _check_da_spatial(val, spatial_dims, spatial_shape, "FixedThreshold")
        return
    arr = np.asarray(val)
    if not spatial_dims:
        if arr.size != 1:
            raise ValueError(f"1D FixedThreshold expects scalar value, got shape {arr.shape}.")
        return
    if arr.shape != spatial_shape:
        raise ValueError(f"FixedThreshold array shape {arr.shape} does not match spatial_shape {spatial_shape}.")

def _validate_external_clim_spec(
    obj: xr.DataArray | np.ndarray | None,
    spatial_dims: tuple[str, ...],
    spatial_shape: tuple[int, ...],
    extra_dims: tuple[str, ...],
    extra_shape: tuple[int, ...],
    *,
    time_dim: str | None = None,
    n_full_time: int | None = None,
) -> None:
    """Eagerly verify ExternalClimatology array dims/shape against the input grid."""
    if obj is None:
        return
    if isinstance(obj, xr.DataArray):
        missing = [d for d in extra_dims if d not in obj.dims]
        if missing:
            raise ValueError(f"ExternalClimatology DataArray missing required dims {missing}; has {obj.dims}.")
        _check_da_spatial(obj, spatial_dims, spatial_shape, "ExternalClimatology", extra_dims=extra_dims)
        if "doy" in extra_dims and "doy" in obj.coords:
            days = obj["doy"].values
            positions = np.arange(obj.sizes["doy"])
            if not (np.array_equal(days, positions + 1) or np.array_equal(days, positions)):
                raise ValueError("ExternalClimatology 'doy' coordinate must be consecutive from 1 or 0.")
        for d, exp_len in zip(extra_dims, extra_shape, strict=False):
            actual = obj.sizes[d]
            if d == time_dim and n_full_time is not None and actual == n_full_time:
                continue
            if actual != exp_len:
                if d == time_dim:
                    raise ValueError(
                        f"ExternalClimatology dim '{d}' has length {actual}; expected {exp_len} (detect_period) or {n_full_time} (full input)."
                    )
                raise ValueError(f"ExternalClimatology dims {extra_dims} dim '{d}' has length {actual}, expected {exp_len}.")
        return
    arr = np.asarray(obj)
    if not spatial_dims:
        valid_shapes = {extra_shape}
        if time_dim is not None and n_full_time is not None:
            valid_shapes.add((n_full_time,))
        if arr.shape not in valid_shapes:
            raise ValueError(f"1D ExternalClimatology array shape {arr.shape} != expected {extra_shape}.")
        return
    n_sp = len(spatial_dims)
    if arr.ndim < n_sp or arr.shape[:n_sp] != spatial_shape:
        raise ValueError(
            f"ExternalClimatology array spatial shape {arr.shape[:n_sp]} does not match data spatial_shape {spatial_shape}."
        )
    valid_tails = {extra_shape}
    if time_dim is not None and n_full_time is not None:
        valid_tails.add((n_full_time,))
    if arr.shape[n_sp:] not in valid_tails:
        raise ValueError(
            f"ExternalClimatology array trailing shape {arr.shape[n_sp:]} != expected {extra_shape}."
        )

def _index_year_coord(
    arr: xr.DataArray,
    det_years: np.ndarray,
) -> tuple[np.ndarray, int]:
    """Map each detection timestamp's year to its integer index in an external 'year' coord."""
    ext_years = arr.coords["year"].values
    if ext_years.size == 0:
        raise ValueError("ExternalClimatology 'year' coordinate cannot be empty.")
    yr_to_i = {}
    for i, label in enumerate(ext_years):
        try:
            year = int(label)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError("ExternalClimatology 'year' coordinate must contain integer years.") from exc
        if not isinstance(label, (str, bytes)) and year != label:
            raise ValueError("ExternalClimatology 'year' coordinate must contain integer years.")
        yr_to_i[year] = i
    if len(yr_to_i) != ext_years.size:
        raise ValueError("ExternalClimatology 'year' coordinate must contain unique years.")
    missing_yrs = [int(y) for y in np.unique(det_years) if int(y) not in yr_to_i]
    if missing_yrs:
        raise ValueError(
            f"ExternalClimatology missing detection years {missing_yrs} "
            f"(available years: {min(yr_to_i)}..{max(yr_to_i)})."
        )
    yr_idx = np.array([yr_to_i[int(y)] for y in det_years], dtype=np.intp)
    return yr_idx, int(ext_years.size)

class _PreparedFixedThreshold(PreparedBaseline):
    """Adapter for scalar or spatial FixedThreshold via Rust CurvesPlan."""
    extra_curves_count = 3

    def __init__(self, base: FixedThreshold, ctx: RunContext) -> None:
        super().__init__(ctx)
        if ctx.ev_mode in ("high", "both") and base.threshold_high is None:
            raise ValueError(f"FixedThreshold requires threshold_high when event='{ctx.event_raw}'.")
        if ctx.ev_mode in ("low", "both") and base.threshold_low is None:
            raise ValueError(f"FixedThreshold requires threshold_low when event='{ctx.event_raw}'.")
        if (
            ctx.ev_mode == "both"
            and np.ndim(base.threshold_high) == 0
            and np.ndim(base.threshold_low) == 0
        ):
            if ctx.planning_warnings is not None and any(
                getattr(v, "chunks", None) is not None for v in (base.threshold_high, base.threshold_low)
            ):
                ctx.planning_warnings.append("Lazy scalar threshold ordering will be checked during detection.")
            elif float(base.threshold_high) < float(base.threshold_low):
                raise ValueError(
                    f"FixedThreshold with event='both' requires threshold_high >= threshold_low "
                    f"(got {base.threshold_high} < {base.threshold_low})."
                )
        clim_val = _prepare_baseline_array(base.climatology, ctx, slice_region_first=True)
        hi_val = _prepare_baseline_array(base.threshold_high, ctx, slice_region_first=True)
        lo_val = _prepare_baseline_array(base.threshold_low, ctx, slice_region_first=True)
        ctx = self._reference_context(clim_val, hi_val, lo_val)
        for spec_val in (clim_val, hi_val, lo_val):
            _validate_fixed_threshold_spec(spec_val, ctx.opened.spatial_dims, ctx.opened.spatial_shape)
        _check_grid_coordinates(ctx.opened, clim_val, hi_val, lo_val)
        self._base = FixedThreshold(threshold_high=hi_val, threshold_low=lo_val, climatology=clim_val)
        self.n_input_eff = int(ctx.cal_det.years.size)
        self._plan = _curves_plan(ctx, det_years=ctx.cal_det.years)

    def run_tile(self, tile: SpatialTile) -> tuple[np.ndarray, dict[str, Any] | None]:
        ctx = self.ctx
        self._begin_tile()
        active_local, det_act = self._load_det_only(tile)
        if det_act is None:
            return active_local, None
        n_det = int(ctx.cal_det.years.size)
        sp_dims, sp_shape = ctx.opened.spatial_dims, ctx.opened.spatial_shape
        t1 = time.perf_counter()
        seas_ts, hi_ts, lo_ts = (
            _validate_and_broadcast_spatial(val, tile, sp_dims, sp_shape, n_det, default=default)[active_local]
            for val, default in (
                (self._base.climatology, 0.0),
                (self._base.threshold_high, np.nan),
                (self._base.threshold_low, np.nan),
            )
        )
        self.last_tile_io_sec += time.perf_counter() - t1
        return self._run_curves(tile, det_act, seas_ts, hi_ts, lo_ts, active_local)

class _PreparedExternalClimatology(PreparedBaseline):
    """Adapter for precomputed ExternalClimatology in ('doy',), ('year', 'doy'), or ('time',) layout."""

    def __init__(self, base: ExternalClimatology, ctx: RunContext) -> None:
        super().__init__(ctx)
        if ctx.ev_mode in ("high", "both") and base.thresh_high is None:
            raise ValueError(f"ExternalClimatology requires thresh_high when event='{ctx.event_raw}'.")
        if ctx.ev_mode in ("low", "both") and base.thresh_low is None:
            raise ValueError(f"ExternalClimatology requires thresh_low when event='{ctx.event_raw}'.")
        try:
            sources = {}
            models: dict[int, xr.Dataset | None] = {}

            def curve(obj, *hints):
                if obj is None:
                    return None
                if not isinstance(obj, (str, Path, xr.Dataset)):
                    models[id(base._trend)] = base._trend
                    return _mask_decoded_range(obj) if isinstance(obj, xr.DataArray) else obj
                key = id(obj) if isinstance(obj, xr.Dataset) else Path(obj).resolve()
                if key not in sources:
                    if isinstance(obj, xr.Dataset):
                        ds = obj
                    else:
                        ds, _ = open_path_dataset(key)
                        self._closers.append(ds)
                    source = _restore_climatology_coords(ds)
                    _check_reference_calendar(ctx.cal_full, source.attrs.get("reference_calendar", source.attrs.get("calendar")))
                    sources[key] = source, _trend_model(source)
                source, model = sources[key]
                models[id(model)] = model
                return _mask_decoded_range(_external_variable(source, hints))

            self._seas = curve(base.seas, "seas", "clim")
            self._hi = curve(base.thresh_high, "thresh_high")
            self._lo = curve(base.thresh_low, "thresh_low")
            model, *others = models.values()
            self._other_models = []
            for other in others:
                if model is None or other is None or any(
                    model.attrs.get(k) != other.attrs.get(k)
                    for k in model.attrs.keys() | other.attrs.keys()
                    if k.startswith(("trend_", "detrend_")) or k == "experiment_hash"
                ):
                    raise ValueError("Detrended thresholds require their matching seasonal model and experiment.")
                self._other_models.append({k: _prepare_baseline_array(other[k], ctx) for k in other})
            self._trend = None
            if model is not None:
                if ctx.opened.da.attrs.get("trend_applied_to_data") or ctx.opened.da.attrs.get("detrended"):
                    raise ValueError("Detrended replay requires raw data to avoid subtracting the trend twice.")
                self._steps = _trend_steps(model, ctx.cal_det)
                self._trend = {k: _prepare_baseline_array(model[k], ctx) for k in model}
                _check_grid_coordinates(ctx.opened, *self._trend.values())
            _check_reference_calendar(ctx.cal_full, base._calendar)
            ctx = self._reference_context(self._seas, self._hi, self._lo)
            eff_dtype = _apply_replay_working_dtype(ctx.tile_dtype, model, ctx.auto_dtype)
            if eff_dtype != ctx.tile_dtype:
                self.ctx = ctx = replace(ctx, tile_dtype=eff_dtype)
            self._seas = _prepare_baseline_array(self._seas, ctx)
            self._hi = _prepare_baseline_array(self._hi, ctx)
            self._lo = _prepare_baseline_array(self._lo, ctx)
            _check_grid_coordinates(ctx.opened, self._seas, self._hi, self._lo)
            ref = self._seas if self._seas is not None else (self._hi if self._hi is not None else self._lo)
            self._doy_idx: np.ndarray | None = None
            self._yd_maps: dict[str, tuple[np.ndarray, int]] = {}
            self._ext_time_dim: str = ctx.opened.time_dim
            sp_dims, sp_shape = ctx.opened.spatial_dims, ctx.opened.spatial_shape
            yl = ctx.cal_full.year_len
            n_det = int(ctx.cal_det.years.size)
            self.n_input_eff = n_det

            if isinstance(ref, xr.DataArray) and "year" in ref.dims and "doy" in ref.dims:
                self._mode = "year_doy"
                self._doy_idx = ctx.cal_det.doys.astype(np.intp) - 1
                ref_map = _index_year_coord(ref, ctx.cal_det.years)
                for key, obj in (("seas", self._seas), ("hi", self._hi), ("lo", self._lo)):
                    if obj is None:
                        continue
                    ymap = _index_year_coord(obj, ctx.cal_det.years) if isinstance(obj, xr.DataArray) and "year" in obj.dims else ref_map
                    self._yd_maps[key] = ymap
                    _validate_external_clim_spec(obj, sp_dims, sp_shape, ("year", "doy"), (ymap[1], yl))
            else:
                ext_t_dim: str | None = None
                if isinstance(ref, xr.DataArray) and "doy" not in ref.dims:
                    if ctx.opened.time_dim in ref.dims:
                        ext_t_dim = ctx.opened.time_dim
                    else:
                        try:
                            cand = resolve_time_dim(ref, "auto")
                        except ValueError:
                            cand = None
                        if cand is not None and cand not in sp_dims:
                            ext_t_dim = str(cand)
                if ext_t_dim is not None:
                    self._mode = "time"
                    self._ext_time_dim = ext_t_dim
                    n_full_t = int(ctx.cal_full.years.size)
                    for obj in (self._seas, self._hi, self._lo):
                        _validate_external_clim_spec(
                            obj, sp_dims, sp_shape, (ext_t_dim,), (n_det,),
                            time_dim=ext_t_dim, n_full_time=n_full_t,
                        )
                        if isinstance(obj, xr.DataArray) and ext_t_dim in obj.coords:
                            cal = ctx.cal_full if obj.sizes[ext_t_dim] == n_full_t else ctx.cal_det
                            try:
                                labels = encode_time_axis(obj[ext_t_dim], freq=ctx.freq, calendar=ctx.calendar)
                            except ValueError as exc:
                                raise ValueError(f"Invalid external coordinate '{ext_t_dim}': {exc}") from exc
                            if not np.array_equal(labels.raw_time, cal.raw_time):
                                raise ValueError(f"ExternalClimatology coordinate '{ext_t_dim}' does not match input dates.")
                else:
                    self._mode = "doy"
                    for obj in (self._seas, self._hi, self._lo):
                        _validate_external_clim_spec(obj, sp_dims, sp_shape, ("doy",), (yl,))

            # The shared tile estimator counts buffers in f64 detection-length rows.
            # Seasonal extraction retains three curves plus a raw slab. Moving
            # extraction copies one full slab at a time and maps to detection dates.
            if self._mode == "year_doy":
                slots = 2 * yl * max(ny for _, ny in self._yd_maps.values()) + 4 * n_det
            else:
                slots = 4 * (yl if self._mode == "doy" else n_det)
            if not ctx.auto_dtype and ctx.tile_dtype == np.float32 and self._trend is None:
                # All three rounded curves coexist with their original f64 buffers.
                slots += 3 * (yl if self._mode == "doy" else n_det)
            if self._trend is not None:
                slots += n_det + len(self._trend) + 2
            self.extra_curves_count = math.ceil(slots / n_det)
            self._plan = _curves_plan(
                ctx,
                det_doys=ctx.cal_det.doys if self._mode == "doy" else None,
                year_len=yl if self._mode == "doy" else None,
                det_years=ctx.cal_det.years,
            )
        except BaseException:
            self.close()
            raise

    def run_tile(self, tile: SpatialTile) -> tuple[np.ndarray, dict[str, Any] | None]:
        ctx = self.ctx
        self._begin_tile()
        active_local, det_act = self._load_det_only(tile)
        if det_act is None:
            return active_local, None
        n_det = int(ctx.cal_det.years.size)
        yl = ctx.cal_full.year_len
        sp_dims, sp_shape = ctx.opened.spatial_dims, ctx.opened.spatial_shape

        def _extract_active(obj: Any, extra_dims: tuple[str, ...], shape: tuple[int, ...], **kw: Any) -> np.ndarray:
            raw = _extract_external_clim_tile(obj, tile, sp_dims, sp_shape, extra_dims, shape, **kw)
            return np.ascontiguousarray(raw[active_local], dtype=np.float64)

        if self._trend is not None:
            params = {k: _extract_active(v, (), ()) for k, v in self._trend.items()}
            for other in self._other_models:
                for k, column in params.items():
                    if not np.array_equal(column, _extract_active(other[k], (), ()), equal_nan=True):
                        raise ValueError(f"Detrended thresholds require matching seasonal model parameters ({k}).")
            det_act = _replay_trend(det_act, self._steps, params)
        if self._mode == "doy":
            t1 = time.perf_counter()
            s_t, h_t, l_t = (_extract_active(obj, ("doy",), (yl,)) for obj in (self._seas, self._hi, self._lo))
            self.last_tile_io_sec += time.perf_counter() - t1
            tc = time.perf_counter()
            res = self._plan.run_doy_curves(
                det_act, self._curve_values(s_t), self._curve_values(h_t), self._curve_values(l_t),
                active_local, tile.n_pixels, **self._curves_return_kwargs()
            )
            self.last_tile_compute_sec = time.perf_counter() - tc
            return active_local, res

        t1 = time.perf_counter()
        if self._mode == "year_doy":
            assert self._doy_idx is not None

            def _map_yd(key: str, obj: Any) -> np.ndarray:
                if obj is None:
                    return np.full((active_local.size, n_det), np.nan, dtype=np.float64)
                yr_idx, ny = self._yd_maps[key]
                raw = _extract_active(obj, ("year", "doy"), (ny, yl))
                return np.ascontiguousarray(raw[:, yr_idx, self._doy_idx], dtype=np.float64)

            s_c, h_c, l_c = _map_yd("seas", self._seas), _map_yd("hi", self._hi), _map_yd("lo", self._lo)
        else:
            n_full_t = int(ctx.cal_full.years.size)
            kw = dict(time_dim=self._ext_time_dim, time_slice=ctx.det_slice, n_full_time=n_full_t)
            s_c, h_c, l_c = (
                _extract_active(obj, (self._ext_time_dim,), (n_det,), **kw)
                for obj in (self._seas, self._hi, self._lo)
            )
        self.last_tile_io_sec += time.perf_counter() - t1
        return self._run_curves(tile, det_act, s_c, h_c, l_c, active_local)

_PREPARED_ADAPTERS: dict[type, type[PreparedBaseline]] = {
    FixedBaseline: _PreparedFixed,
    DetrendedBaseline: _PreparedDetrended,
    MovingBaseline: _PreparedMoving,
    FixedThreshold: _PreparedFixedThreshold,
    ExternalClimatology: _PreparedExternalClimatology,
}

def prepare_baseline(base: BaselineSpec, ctx: RunContext) -> PreparedBaseline:
    """Instantiate the concrete PreparedBaseline adapter for ``base``."""
    adapter_cls = _PREPARED_ADAPTERS.get(type(base))
    if adapter_cls is None:
        raise TypeError(f"Unsupported baseline type: {type(base)!r}")
    return adapter_cls(base, ctx)  # type: ignore[call-arg]

# ============================================================================
# Standalone climatology runner sharing the same compiled Rust plans
# ============================================================================

def _iter_clim_tiles(opened: OpenedInput, max_tile: int, flat_range: tuple[int, int] | None) -> Any:
    if flat_range is not None:
        return iter_shard_tiles(opened.spatial_dims, opened.spatial_shape, max_tile, flat_range[0], flat_range[1])
    return iter_spatial_tiles(opened.spatial_dims, opened.spatial_shape, max_tile)

def _fill_clim_grids(
    plan: Any,
    opened: OpenedInput,
    tile_iter: Any,
    *,
    tile_dtype: np.dtype,
    clim_slice: slice | None,
    is_detrended: bool,
    return_valid_count: bool,
    seas_out: np.ndarray,
    hi_out: np.ndarray,
    lo_out: np.ndarray,
    nv_out: np.ndarray | None,
    trend_out: dict[str, np.ndarray] | None,
    moving: bool = False,
) -> None:
    for tile in tile_iter:
        vals = load_tile_as_pixels_x_time(opened, tile, clim_slice, dtype=tile_dtype)
        active_local = _find_active_rows(vals)
        if active_local.size == 0:
            continue
        act_vals = np.ascontiguousarray(vals[active_local], dtype=tile_dtype)
        del vals
        act_idx = active_local + tile.flat_start
        if is_detrended:
            replay = {}
            s_act, h_act, l_act, coeffs, nv_act = plan.compute_detrended_climatology(
                act_vals, return_valid_count=return_valid_count, replay_out=replay
            )
            assert trend_out is not None
            for i, name in enumerate(_TREND_COEFFICIENTS):
                trend_out[name][act_idx] = coeffs[:, i]
            for name in _REPLAY_DTYPES:
                trend_out[name][act_idx] = replay[name]
        elif moving:
            _, s_act, h_act, l_act, nv_act = plan.compute_climatology(
                act_vals, return_valid_count=return_valid_count
            )
        else:
            s_act, h_act, l_act, nv_act = plan.compute_climatology(
                act_vals, return_valid_count=return_valid_count
            )
        seas_out[act_idx], hi_out[act_idx], lo_out[act_idx] = s_act, h_act, l_act
        if nv_out is not None and nv_act is not None:
            nv_out[act_idx] = nv_act
        del act_vals, s_act, h_act, l_act, nv_act

def _assemble_clim_dataset(
    opened: OpenedInput,
    cal: CalendarInfo,
    attrs: dict[str, Any],
    seas_out: np.ndarray,
    hi_out: np.ndarray,
    lo_out: np.ndarray,
    nv_out: np.ndarray | None,
    trend_out: dict[str, np.ndarray] | None = None,
    uy: np.ndarray | None = None,
) -> xr.Dataset:
    dims = (*opened.spatial_dims, *(("year",) if uy is not None else ()), "doy")
    shape = (*opened.spatial_shape, *((int(uy.size),) if uy is not None else ()), cal.year_len)
    coords: dict[str, Any] = {d: opened.spatial_coords[d] for d in opened.spatial_dims}
    if uy is not None:
        coords["year"] = uy
    coords["doy"] = np.arange(1, cal.year_len + 1, dtype=np.int32)
    dvars: dict[str, Any] = {
        "seas": (dims, seas_out.reshape(shape)),
        "thresh_high": (dims, hi_out.reshape(shape)),
        "thresh_low": (dims, lo_out.reshape(shape)),
    }
    if nv_out is not None:
        dvars["n_valid"] = (dims, nv_out.reshape(shape))
    if trend_out is not None:
        for name, column in trend_out.items():
            dvars[name] = (opened.spatial_dims, column.reshape(opened.spatial_shape))
        # Retain the 0.2.x public variable name as an alias.
        dvars["trend_quadratic_per_step2"] = dvars["trend_quad_per_step2"]
    for dim in opened.squeezed_coords:
        if dim in opened.da.coords and opened.da[dim].ndim == 0:
            coords[dim] = opened.da[dim].variable
    ds = xr.Dataset(dvars, coords=coords, attrs=attrs)
    for name in ("seas", "thresh_high", "thresh_low"):
        for key in ("units", "units_metadata", "standard_name"):
            if key in opened.da.attrs:
                ds[name].attrs[key] = opened.da.attrs[key]
    return ds

def run_climatology_only(
    base: BaselineSpec,
    opened: OpenedInput,
    *,
    tile_dtype: np.dtype,
    cal: CalendarInfo,
    cal_target: CalendarInfo | None = None,
    prof: CompatProfile,
    p_hi: float,
    p_lo: float,
    threshold_method: Literal["percentile", "std"] = "percentile",
    w_half: int,
    sm_w: int,
    min_valid_fraction: float,
    min_valid_count: int = 0,
    return_valid_count: bool = False,
    freq: Literal["daily", "monthly"],
    mem_bytes: int,
    flat_range: tuple[int, int] | None = None,
) -> xr.Dataset:
    """Compute climatology and upper/lower thresholds using the compiled Rust plans."""
    feb29 = effective_feb29_mode(cal, prof.feb29_mode)
    total_pixels = int(math.prod(opened.spatial_shape)) if opened.spatial_shape else 1
    # Flat shards retain the entire grid, even when only a few pixels are filled.
    target_years = cal.years if cal_target is None else cal_target.years
    years = np.unique(target_years).size if isinstance(base, MovingBaseline) else 1
    output_bytes = total_pixels * years * cal.year_len * (3 * 8 + (4 if return_valid_count else 0))
    if isinstance(base, DetrendedBaseline):
        output_bytes += total_pixels * (3 * 8 + sum(np.dtype(t).itemsize for t in _REPLAY_DTYPES.values()))
    if output_bytes > mem_bytes:
        raise MemoryError(
            f"Climatology output requires {output_bytes / 2**30:.3g} GiB, exceeding memory_limit "
            f"({mem_bytes / 2**30:.3g} GiB). Stream with detect(..., out=..., clim_out=...) instead."
        )
    mask_bytes = sum(math.prod(m.shape) for m in (opened.mask, opened.region_mask) if m is not None)
    remaining = mem_bytes - output_bytes - mask_bytes

    def tile_capacity(steps):
        # Raw and active rows, indices, and Rust output arrays before scatter.
        per_pixel = 2 * steps * tile_dtype.itemsize + 16 + output_bytes // total_pixels
        minimum = max(1024, math.ceil(1.5 * per_pixel))
        if remaining < minimum:
            raise MemoryError(
                f"Climatology output and masks leave {remaining} bytes, below the minimum tile "
                f"({minimum} bytes). Increase memory_limit or stream with detect(..., clim_out=...)."
            )
        return remaining // minimum

    base_attrs = {
        "baseline": repr(base),
        "compat": prof.name,
        "calendar": cal.calendar,
        "freq": freq,
        "threshold_method": threshold_method,
        "min_valid_fraction": float(min_valid_fraction),
        "min_valid_count": int(min_valid_count),
    }
    common = dict(
        tile_dtype=tile_dtype, is_detrended=False, return_valid_count=return_valid_count, trend_out=None
    )

    if isinstance(base, MovingBaseline):
        plan = _core.MovingPlan(
            cal.years,
            cal.doys,
            target_years,
            cal.year_len,
            base.window_years,
            base.center,
            base.boundary,
            p_hi,
            p_lo,
            w_half,
            sm_w,
            float(min_valid_fraction),
            prof.quantile_method,
            feb29,
            prof.smooth_nan_policy,
            var_ddof=prof.var_ddof,
            threshold_method=threshold_method,
            min_valid_count=int(min_valid_count),
        )
        uy = plan.unique_years
        max_tile = tile_capacity(cal.years.size)
        shape = (total_pixels, uy.size, cal.year_len)
        seas_out = np.full(shape, np.nan, dtype=np.float64)
        hi_out = np.full_like(seas_out, np.nan)
        lo_out = np.full_like(seas_out, np.nan)
        nv_out = np.zeros(shape, dtype=np.int32) if return_valid_count else None
        _fill_clim_grids(
            plan, opened, _iter_clim_tiles(opened, max_tile, flat_range), clim_slice=None, moving=True,
            seas_out=seas_out, hi_out=hi_out, lo_out=lo_out, nv_out=nv_out, **common,
        )
        return _assemble_clim_dataset(opened, cal, base_attrs, seas_out, hi_out, lo_out, nv_out, None, uy)

    assert isinstance(base, (FixedBaseline, DetrendedBaseline))
    clim_slice, in_period_sub = cal.slice_with_window_buffer(base.start, base.end, w_half)
    c_years = np.ascontiguousarray(cal.years[clim_slice], dtype=np.int32)
    c_doys = np.ascontiguousarray(cal.doys[clim_slice], dtype=np.uint16)
    is_detrended = isinstance(base, DetrendedBaseline)
    fit_mask: np.ndarray | None = None
    if is_detrended:
        f_start, f_end = base.fit_period if base.fit_period is not None else (None, None)
        fit_mask = build_period_mask(cal, f_start, f_end)
        if not np.any(fit_mask):
            raise ValueError("DetrendedBaseline fit_period selected zero time steps.")
    plan = _core.FixedPlan(
        c_years,
        c_doys,
        in_period_sub,
        cal.year_len,
        p_hi,
        p_lo,
        w_half,
        sm_w,
        float(min_valid_fraction),
        prof.quantile_method,
        feb29,
        prof.smooth_nan_policy,
        detrend_order=base.method if is_detrended else "none",
        fit_mask=fit_mask,
        clim_slice_start=clim_slice.start,
        clim_slice_stop=clim_slice.stop,
        var_ddof=prof.var_ddof,
        threshold_method=threshold_method,
        min_valid_count=int(min_valid_count),
        full_doys=cal.doys if is_detrended else None,
        deseasonalize=bool(base.deseasonalize) if is_detrended else True,
    )
    max_tile = tile_capacity(cal.years.size if is_detrended else c_years.size)
    shape = (total_pixels, cal.year_len)
    seas_out = np.full(shape, np.nan, dtype=np.float64)
    hi_out = np.full_like(seas_out, np.nan)
    lo_out = np.full_like(seas_out, np.nan)
    nv_out = np.zeros(shape, dtype=np.int32) if return_valid_count else None
    trend_out = None
    if is_detrended:
        base_attrs.update(_trend_metadata(base, cal, fit_mask, tile_dtype))
        trend_out = {k: np.full(total_pixels, np.nan) for k in _TREND_COEFFICIENTS}
        for k, dtype in _REPLAY_DTYPES.items():
            trend_out[k] = np.full(total_pixels, np.nan if dtype == "f8" else 0, dtype=dtype)
    _fill_clim_grids(
        plan, opened, _iter_clim_tiles(opened, max_tile, flat_range),
        clim_slice=None if is_detrended else clim_slice, is_detrended=is_detrended,
        trend_out=trend_out, seas_out=seas_out, hi_out=hi_out, lo_out=lo_out, nv_out=nv_out,
        tile_dtype=tile_dtype, return_valid_count=return_valid_count,
    )
    return _assemble_clim_dataset(opened, cal, base_attrs, seas_out, hi_out, lo_out, nv_out, trend_out)
