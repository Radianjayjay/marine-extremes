"""Shared synthetic inputs for the domain-organized test suite."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import xarray as xr

from tests.science.oracle import _month_lengths, _time_parts


def make_grid_da(
    start: str = "2000-01-01",
    end: str = "2004-12-31",
    shape: tuple[int, int] = (2, 3),
    seed: int = 11,
) -> xr.DataArray:
    """Create a small daily (time, lat, lon) SST DataArray with an injected June 2003 heatwave."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range(start, end, freq="D")
    nt = dates.size
    doy = dates.dayofyear.to_numpy()
    data = 18.0 + 3.0 * np.sin(2.0 * np.pi * doy / 365.25)[:, None, None] + rng.normal(0.0, 0.4, (nt, *shape))
    s0 = int(np.where(dates == pd.Timestamp("2003-06-05"))[0][0])
    data[s0 : s0 + 12, :, :] += 5.0
    return xr.DataArray(
        data,
        dims=("time", "lat", "lon"),
        coords={
            "time": dates,
            "lat": [10.0 + i for i in range(shape[0])],
            "lon": [120.0 + j for j in range(shape[1])],
        },
        name="sst",
    )

def make_sst_sic_grid(
    *,
    start: str = "2001-01-01",
    end: str = "2006-12-31",
    n_lat: int = 8,
    n_lon: int = 6,
    seed: int = 2026,
) -> tuple[xr.DataArray, xr.DataArray]:
    """Create paired synthetic SST (float32, with land rows and spikes) and uint8 sea-ice grids."""
    times = pd.date_range(start, end, freq="D")
    nt = len(times)
    doy = times.dayofyear.to_numpy(dtype=np.float64)
    seasonal = 18.0 + 4.0 * np.sin(2.0 * np.pi * doy / 365.25)
    rng = np.random.default_rng(seed)
    sst = (
        seasonal[:, None, None]
        + rng.normal(0.0, 0.6, size=(nt, n_lat, n_lon))
        + np.linspace(0.0, 0.8, nt)[:, None, None]
    ).astype(np.float32)
    sst[120:132, min(2, n_lat - 1), min(2, n_lon - 1)] += 5.5
    sst[300:312, min(3, n_lat - 1), min(4, n_lon - 1)] -= 5.0
    sst[400:410, min(4, n_lat - 1), min(1, n_lon - 1)] = 95.0
    sst[:, 0 : min(2, n_lat - 1), :] = np.nan

    sic = np.full((nt, n_lat, n_lon), 255, dtype=np.uint8)
    if n_lat >= 4:
        sic[:, n_lat - 1, :] = 25
        winter = (doy < 60) | (doy > 320)
        sic[winter, n_lat - 2, :] = 20

    coords = {
        "time": times,
        "lat": np.linspace(10.0, 45.0, n_lat),
        "lon": np.linspace(140.0, 165.0, n_lon),
    }
    sst_da = xr.DataArray(sst, dims=("time", "lat", "lon"), coords=coords, name="sst", attrs={"units": "degC"})
    sic_da = xr.DataArray(sic, dims=("time", "lat", "lon"), coords=coords, name="sic")
    return sst_da, sic_da

def make_grid(n_years: int = 5, n_lat: int = 6, n_lon: int = 8, seed: int = 42) -> xr.DataArray:
    """Create a float32 daily SST grid with clear MHW/MCS bursts and one all-NaN land pixel."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2001-01-01", f"{2000 + n_years}-12-31", freq="D")
    n_t = len(dates)
    doy = dates.dayofyear.to_numpy(dtype=np.float64)
    seasonal = 15.0 + 4.0 * np.sin(2.0 * np.pi * doy / 365.25)
    vals = (
        seasonal[:, None, None]
        + rng.normal(0.0, 1.2, size=(n_t, n_lat, n_lon))
        + np.linspace(0.0, 0.8, n_t)[:, None, None]
    ).astype(np.float32)
    vals[180:195, 1, 2] += 6.0
    vals[520:535, 1, 2] -= 6.0
    vals[:, 0, 0] = np.nan
    return xr.DataArray(
        vals,
        dims=("time", "lat", "lon"),
        coords={
            "time": dates,
            "lat": np.linspace(-10.0, 10.0, n_lat, dtype=np.float32),
            "lon": np.linspace(120.0, 140.0, n_lon, dtype=np.float32),
        },
        name="sst",
        attrs={"units": "Celsius"},
    )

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

def _daily_sst(
    n_years: int = 3,
    n_lat: int = 4,
    n_lon: int = 2,
    *,
    dtype: Any = np.float32,
    trend: float = 0.0,
) -> xr.DataArray:
    time = pd.date_range("2000-01-01", periods=n_years * 365, freq="D")
    rng = np.random.default_rng(42)
    t_idx = np.arange(time.size, dtype=np.float64)[:, None, None]
    base = 18.0 + 4.0 * np.sin(2.0 * np.pi * t_idx / 365.0) + trend * t_idx
    noise = rng.normal(0.0, 0.35, size=(time.size, n_lat, n_lon))
    # Inject a clear MHW spike in year 2 so every pixel has events.
    noise[400:415, :, :] += 4.5
    data = (base + noise).astype(dtype)
    return xr.DataArray(
        data,
        dims=("time", "lat", "lon"),
        coords={
            "time": time,
            "lat": np.linspace(10.0, 10.0 + n_lat - 1, n_lat),
            "lon": np.linspace(120.0, 120.0 + n_lon - 1, n_lon),
        },
        name="sst",
        attrs={"units": "degC"},
    )


def make_data_array(values: np.ndarray, *, start: str = "2000-01-01") -> xr.DataArray:
    """Attach CF-like dimensions to a time-first array of rank one through four."""
    values = np.asarray(values)
    spatial_dims = ((), ("cell",), ("lat", "lon"), ("depth", "lat", "lon"))[values.ndim - 1]
    dims = ("time", *spatial_dims)
    coords = {"time": xr.date_range(start, periods=values.shape[0], freq="D", use_cftime=True)}
    for axis, dim in enumerate(spatial_dims):
        coords[dim] = np.arange(values.shape[axis + 1], dtype=np.int32)
    return xr.DataArray(values, dims=dims, coords=coords, name="sst")


def make_series(values, dates=None):
    if dates is None:
        dates = xr.date_range("2001-01-01", periods=len(values))
    return xr.DataArray(values, dims="time", coords={"time": dates}, name="sst")


def make_spool_grid(*, n_time: int=40, n_lat: int=4, n_lon: int=2, dtype=np.float64) -> xr.DataArray:
    values = np.arange(n_time * n_lat * n_lon, dtype=dtype).reshape(n_time, n_lat, n_lon)
    values = dtype(20) + np.sin(values / 17)
    return xr.DataArray(values, dims=('time', 'lat', 'lon'), coords={'time': pd.date_range('2000-01-01', periods=n_time), 'lat': np.arange(n_lat, dtype=float), 'lon': np.arange(n_lon, dtype=float) + 100}, name='sst')


def make_catalog_sst(*, years: int = 5, seed: int = 20260101) -> xr.DataArray:
    dates = pd.date_range("2000-01-01", periods=365 * years + int(years >= 4), freq="D")
    nt = dates.size
    rng = np.random.default_rng(seed)
    seasonal = 20.0 + 3.0 * np.sin(2.0 * np.pi * np.arange(nt) / 365.25)[:, None, None]
    noise = rng.normal(0.0, 0.5, size=(nt, 2, 2))
    noise[100:115] += 6.0
    noise[400:412] -= 6.0
    return xr.DataArray(
        seasonal + noise,
        coords={"time": dates, "lat": [-30.0, -29.0], "lon": [150.0, 151.0]},
        dims=("time", "lat", "lon"),
        name="sst",
    )
