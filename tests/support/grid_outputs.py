from __future__ import annotations

import numpy as np
import pandas as pd
import xarray as xr


def _make_io_grid(
    *,
    n_years: int = 8,
    lat: int = 4,
    lon: int = 5,
    noon_timestamps: bool = False,
    seed: int = 123,
) -> xr.DataArray:
    rng = np.random.default_rng(seed)
    start = "2010-01-01 12:00:00" if noon_timestamps else "2010-01-01"
    end = f"{2010 + n_years - 1}-12-31 12:00:00" if noon_timestamps else f"{2010 + n_years - 1}-12-31"
    times = pd.date_range(start, end, freq="D")
    n_t = len(times)
    doy = times.dayofyear.to_numpy()
    seasonal = 16.0 + 4.5 * np.sin(2.0 * np.pi * (doy - 30) / 365.25)

    data = np.empty((n_t, lat, lon), dtype=np.float64)
    for i in range(lat):
        for j in range(lon):
            if i == 0:
                # Entire first lat row is land (exercises pure-land tile branch)
                data[:, i, j] = np.nan
            else:
                noise = rng.normal(0.0, 0.7, size=n_t)
                series = seasonal + 0.5 * i - 0.3 * j + noise
                series[120:132] += 4.2
                series[450:462] -= 4.0
                series[900:910] += 3.8
                data[:, i, j] = series

    return xr.DataArray(
        data,
        dims=("time", "lat", "lon"),
        coords={
            "time": times,
            "lat": np.linspace(-44.0, -41.0, lat),
            "lon": np.linspace(145.0, 149.0, lon),
        },
        name="sst",
        attrs={"units": "degC"},
    )
