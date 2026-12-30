from __future__ import annotations

import numpy as np
import pandas as pd
import xarray as xr


def _make_sst_cube(
    time_dim: str = "time",
    time_vals: np.ndarray | pd.DatetimeIndex | None = None,
    n_lat: int = 2,
    n_lon: int = 2,
    seed: int = 42,
) -> xr.DataArray:
    if time_vals is None:
        time_vals = pd.date_range("2000-01-01", "2004-12-31", freq="D")
    nt = len(time_vals)
    rng = np.random.default_rng(seed)
    t_idx = np.arange(nt, dtype=np.float64)
    seas = (20.0 + 3.0 * np.sin(2.0 * np.pi * t_idx / 365.25))[:, None, None]
    noise = rng.normal(0.0, 0.6, size=(nt, n_lat, n_lon))
    for i in range(1, nt):
        noise[i] = 0.8 * noise[i - 1] + 0.5 * noise[i]
    # Inject a clear warm spike so events are detected
    noise[500:512, :, :] += 3.5
    lats = np.linspace(-30.0, -30.0 + (n_lat - 1), n_lat)
    lons = np.linspace(150.0, 150.0 + (n_lon - 1), n_lon)
    return xr.DataArray(
        seas + noise,
        dims=(time_dim, "lat", "lon"),
        coords={time_dim: time_vals, "lat": lats, "lon": lons},
        name="sst",
    )
