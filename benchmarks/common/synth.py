"""Synthetic ocean AR(1) + seasonal SST grids shared by benchmark scripts."""

from __future__ import annotations

import numpy as np
import pandas as pd
import xarray as xr


def date_range(years: int, start_year: int = 1982) -> pd.DatetimeIndex:
    """Daily date range covering ``years`` calendar years from ``start_year``."""
    return pd.date_range(f"{start_year}-01-01", f"{start_year + years - 1}-12-31", freq="D")


def seasonal_cycle(dates: pd.DatetimeIndex, *, mean: float = 18.0, amplitude: float = 4.0) -> np.ndarray:
    """Annual sinusoidal seasonal cycle in degrees Celsius."""
    doy = dates.dayofyear.to_numpy()
    return (mean + amplitude * np.sin(2.0 * np.pi * doy / 365.25)).astype(np.float32)


def synthetic_ar1_grid(
    dates: pd.DatetimeIndex,
    n_lat: int,
    n_lon: int,
    *,
    seed: int = 42,
    ar: float = 0.82,
    noise_sd: float = 0.55,
    state_sd: float = 0.6,
    land_frac: float = 0.0,
    inplace_ar: bool = False,
    with_coords: bool = False,
    name: str = "sst",
) -> xr.DataArray:
    """Generate a deterministic AR(1) anomaly + seasonal cycle ocean grid.

    ``inplace_ar=True`` preserves the original ``bench_moving.py`` RNG draw order
    and recurrence; ``inplace_ar=False`` (with ``state_sd``) preserves the
    original ``bench_global_scale.py`` draw order and recurrence.
    """
    rng = np.random.default_rng(seed)
    nt = dates.size
    if inplace_ar:
        doy = dates.dayofyear.to_numpy()
        seas = 18.0 + 4.0 * np.sin(2.0 * np.pi * doy / 365.25)
        data = rng.standard_normal((nt, n_lat, n_lon), dtype=np.float32)
        data *= noise_sd
        for i in range(1, nt):
            data[i] += np.float32(ar) * data[i - 1]
    else:
        seas = seasonal_cycle(dates)
        data = np.empty((nt, n_lat, n_lon), dtype=np.float32)
        state = rng.normal(0.0, state_sd, size=(n_lat, n_lon)).astype(np.float32)
        for t in range(nt):
            state = np.float32(ar) * state + rng.normal(0.0, noise_sd, size=(n_lat, n_lon)).astype(np.float32)
            data[t] = state
    data += seas[:, None, None]
    n_land = int(round(n_lat * land_frac))
    if n_land:
        data[:, :n_land, :] = np.nan
    coords = (
        {
            "time": dates,
            "lat": np.linspace(-50.0, 50.0, n_lat),
            "lon": np.linspace(0.0, 359.0, n_lon),
        }
        if with_coords
        else {"time": dates}
    )
    return xr.DataArray(data, dims=("time", "lat", "lon"), coords=coords, name=name)
