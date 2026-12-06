"""Shared synthetic grid builders for the marine-extremes test suite."""

from __future__ import annotations

import numpy as np
import pandas as pd
import xarray as xr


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
