from __future__ import annotations

import numpy as np
import pandas as pd
import xarray as xr


def _synthetic_grid(
    n_years: int = 35,
    start_year: int = 1982,
    shape: tuple[int, ...] = (2, 3),
    slope_per_year: float = 0.0,
    seed: int = 7,
) -> xr.DataArray:
    rng = np.random.default_rng(seed)
    dates = pd.date_range(f"{start_year}-01-01", f"{start_year + n_years - 1}-12-31", freq="D")
    nt = dates.size
    doy = dates.dayofyear.to_numpy()
    t_years = np.arange(nt, dtype=np.float64) / 365.25
    seasonal = 16.0 + 4.0 * np.sin(2.0 * np.pi * (doy - 40) / 365.25)

    n_pix = int(np.prod(shape))
    data = np.empty((nt, n_pix), dtype=np.float64)
    for p in range(n_pix):
        eps = rng.normal(0.0, 0.5, size=nt)
        ar = np.zeros(nt)
        for t in range(1, nt):
            ar[t] = 0.8 * ar[t - 1] + eps[t]
        data[:, p] = seasonal + slope_per_year * t_years + ar + 0.5 * p

    dims = ("time", *[f"d{i}" for i in range(len(shape))])
    if len(shape) == 2:
        dims = ("time", "lat", "lon")
        coords = {
            "time": dates,
            "lat": np.linspace(-40.0, -39.0, shape[0]),
            "lon": np.linspace(145.0, 147.0, shape[1]),
        }
    else:
        coords = {"time": dates, **{d: np.arange(n) for d, n in zip(dims[1:], shape, strict=False)}}
    return xr.DataArray(data.reshape((nt, *shape)), dims=dims, coords=coords, name="sst")
