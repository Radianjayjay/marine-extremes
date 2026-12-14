"""Optional seasonal fitting and compound-event analysis on labeled arrays."""

from __future__ import annotations

from typing import Any, Literal

import numpy as np
import xarray as xr

from marine_extremes.calendar import encode_time_axis
from marine_extremes.compat import _normalize_event_mode
from marine_extremes.parameters import _normalize_percentile
from marine_extremes.result import DetectResult


def fit_seasonal(
    data: xr.DataArray,
    *,
    period: tuple[Any, Any] | None = None,
    time_dim: str = "time",
    freq: Literal["daily", "monthly"] = "daily",
    harmonics: int = 2,
    pctile_high: float = 0.9,
    pctile_low: float = 0.1,
    pool_radius: int = 0,
    min_valid_count: int = 1,
) -> xr.Dataset:
    """Fit per-cell harmonics and add exact year-round residual quantiles.

    A positive radius pools residual samples over a clipped square on a 2D grid.
    Pass a reference-period DataArray or use period. Mask excluded samples with NaN.
    For Dask input, chunk spatially and keep the reference time axis in one chunk.
    """
    if not isinstance(data, xr.DataArray) or time_dim not in data.coords or time_dim not in data.dims:
        raise ValueError("fit_seasonal requires a DataArray with a labeled time dimension")
    for name, value, lower in (
        ("harmonics", harmonics, 0),
        ("pool_radius", pool_radius, 0),
        ("min_valid_count", min_valid_count, 1),
    ):
        if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < lower:
            raise ValueError(f"{name} must be an integer >= {lower}")
    harmonics, pool_radius = int(harmonics), int(pool_radius)
    high = _normalize_percentile(pctile_high, "pctile_high")
    low = _normalize_percentile(pctile_low, "pctile_low")
    if not low < high:
        raise ValueError("pctile_low must be below pctile_high")
    cal = encode_time_axis(data[time_dim], freq=freq)
    if 2 * harmonics >= cal.year_len:
        raise ValueError("Too many harmonics for the seasonal cycle")
    if period is not None:
        sl = cal.extract_period_slice(*period)
        cal, data = cal.slice(sl), data.isel({time_dim: sl})
    spatial = [d for d in data.dims if d != time_dim]
    if pool_radius and len(spatial) != 2:
        raise ValueError("pool_radius requires exactly two spatial grid dimensions")
    phase = 2 * np.pi * np.arange(cal.year_len) / cal.year_len
    design = np.column_stack(
        [np.ones(cal.year_len)] + [fn(k * phase) for k in range(1, harmonics + 1) for fn in (np.cos, np.sin)]
    )
    sample = design[cal.doys - 1]

    def fit(values):
        valid = np.isfinite(values)
        missing = np.full(cal.year_len, np.nan)
        if valid.sum() < max(min_valid_count, design.shape[1]):
            return missing
        coef, _, rank, _ = np.linalg.lstsq(sample[valid], values[valid], rcond=None)
        return design @ coef if rank == design.shape[1] else missing

    season = xr.apply_ufunc(
        fit,
        data,
        input_core_dims=[[time_dim]],
        output_core_dims=[["doy"]],
        vectorize=True,
        dask="parallelized",
        output_dtypes=[np.float64],
        dask_gufunc_kwargs={"output_sizes": {"doy": cal.year_len}},
    ).assign_coords(doy=np.arange(1, cal.year_len + 1))
    seasonal_sample = season.isel(doy=xr.DataArray(cal.doys - 1, dims=time_dim)).drop_vars("doy")
    residual = data.where(np.isfinite(data)) - seasonal_sample
    axes = [time_dim]
    if pool_radius:
        windows = {d: f"__pool_{i}" for i, d in enumerate(spatial)}
        residual = residual.rolling({d: 2 * pool_radius + 1 for d in spatial}, center=True).construct(windows)
        axes += list(windows.values())
    if residual.chunks:
        residual = residual.chunk({d: -1 for d in axes})
    # Avoid all-NaN quantile warnings over land without making missing cells valid.
    count = residual.count(axes)
    q = residual.where(count > 0, 0).quantile([low, high], dim=axes, skipna=True, method="linear")
    ds = xr.Dataset(
        {
            "seas": season,
            "thresh_low": season + q.isel(quantile=0, drop=True),
            "thresh_high": season + q.isel(quantile=1, drop=True),
            "n_samples": count,
        },
        attrs={
            "harmonics": harmonics,
            "pool_radius": pool_radius,
            "freq": freq,
            "calendar": cal.calendar,
            "pctile_high": high,
            "pctile_low": low,
            "min_valid_count": min_valid_count,
            "reference_start": str(cal.raw_time[0]),
            "reference_end": str(cal.raw_time[-1]),
        },
    )
    for name in ("seas", "thresh_high", "thresh_low"):
        ds[name].attrs["units"] = data.attrs.get("units", "")
    return ds


def compound_events(
    left: DetectResult,
    right: DetectResult,
    *,
    left_event: str = "high",
    right_event: str = "low",
    basis: Literal["event", "exceedance"] = "event",
    lag: int = 0,
) -> xr.Dataset:
    """Pair aligned diagnostics at left step t and right step t + lag.

    Positive lag means the right variable follows. IDs count runs from one per cell
    and direction, before shifting. Joint counts exclude padded or missing observations.
    """
    if basis not in ("event", "exceedance") or isinstance(lag, bool) or not isinstance(lag, (int, np.integer)):
        raise ValueError("Use basis='event' or 'exceedance' and an integer lag")
    lag = int(lag)
    if any(left.metadata.get(k) != right.metadata.get(k) for k in ("freq", "calendar")):
        raise ValueError("Calendar and frequency must match. Align the inputs explicitly.")

    def fields(result, side):
        direction = _normalize_event_mode(side)
        if direction == "both" or result.metadata.get("event") not in ("both", direction):
            raise ValueError(f"Select one enabled direction for each input, got {side!r}")
        active = getattr(result, f"{basis}_{direction}_ts")
        if active is None or result.valid_ts is None:
            raise ValueError("Both inputs require return_diagnostics=True")
        return active, result.valid_ts

    a, va = fields(left, left_event)
    b, vb = fields(right, right_event)
    if a.dims != b.dims or a.shape != b.shape or not a.coords.to_dataset().equals(b.coords.to_dataset()):
        raise ValueError("Grid and time coordinates must match exactly. Align the inputs explicitly.")
    time = a.dims[-1]
    n_time = a.sizes[time]
    if abs(lag) >= n_time:
        raise ValueError("lag must leave at least one aligned step")

    def mask(arr):
        if arr.chunks is None and not arr.variable._in_memory:
            from marine_extremes.io.common import _compute_bounded_chunks

            # Bound each ID block and keep runs intact across the time axis.
            shape = _compute_bounded_chunks(arr.shape, 4, max_last_axis=n_time)
            arr = arr.chunk(dict(zip(arr.dims, shape, strict=True)))
        return arr == 1

    def run_ids(active):
        starts = active & ~active.shift({time: 1}, fill_value=False)
        dtype = np.int32 if n_time <= np.iinfo(np.int32).max else np.int64
        return starts.cumsum(time, dtype=dtype)

    a, b = mask(a), mask(b)
    valid = mask(va) & mask(vb).shift({time: -lag}, fill_value=False)
    overlap = a & b.shift({time: -lag}, fill_value=False) & valid
    return xr.Dataset(
        {
            "joint_valid": valid,
            "overlap": overlap,
            "left_id": run_ids(a).where(overlap, 0),
            "right_id": run_ids(b).shift({time: -lag}, fill_value=0).where(overlap, 0),
            "compound_id": run_ids(overlap).where(overlap, 0),
            "n_joint_valid": valid.sum(time),
            "n_overlap": overlap.sum(time),
        },
        attrs={
            "basis": basis,
            "lag": lag,
            "left_event": left_event,
            "right_event": right_event,
            "freq": left.metadata["freq"],
            "calendar": left.metadata["calendar"],
        },
    )


def plot_diagnostics(result: DetectResult, **indices: int):
    """Plot one cell's observed anomaly, threshold crossings and merged intervals.

    Pass integer indices by spatial dimension name. Returns a Matplotlib Axes.
    """
    if result.anomaly_ts is None:
        raise ValueError("Plotting requires return_diagnostics=True")
    dims = result.anomaly_ts.dims[:-1]
    if set(indices) != set(dims) or any(
        isinstance(i, bool) or not isinstance(i, (int, np.integer)) for i in indices.values()
    ):
        raise ValueError(f"Provide one integer index per spatial dimension {dims}")
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise ImportError("Install marine-extremes[plot] for plot_diagnostics") from exc

    series = result.anomaly_ts.isel(indices)
    x = np.arange(series.size)
    _, ax = plt.subplots(figsize=(10, 3.5), layout="constrained")
    ax.axhline(0, color="0.7", lw=0.8)
    ax.plot(x, series.values, color="#274156", lw=1, label="Observed anomaly")
    for side, color in (("high", "#c34a27"), ("low", "#007d9b")):
        if result.metadata.get("event") not in (side, "both"):
            continue
        mask = getattr(result, f"event_{side}_ts").isel(indices).values == 1
        above = getattr(result, f"exceedance_{side}_ts").isel(indices).values == 1
        edges = np.flatnonzero(np.diff(np.r_[False, mask, False]))
        for n, (start, stop) in enumerate(edges.reshape(-1, 2)):
            ax.axvspan(
                start - 0.5,
                stop - 0.5,
                color=color,
                alpha=0.15,
                lw=0,
                label=f"{side.title()} event" if n == 0 else None,
            )
        ax.scatter(x[above], series.values[above], color=color, s=10, label=f"{side.title()} exceedance")
    ticks = np.linspace(0, x[-1], min(x.size, 6), dtype=int)
    time = series[series.dims[-1]].values
    ax.set_xticks(ticks, [str(time[i])[:10] for i in ticks])
    ax.set_ylabel(series.attrs.get("units") or "Anomaly")
    ax.legend(fontsize="small", ncols=3)
    return ax
