"""Shared test helpers and pytest fixtures for the marine-extremes test suite."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import xarray as xr


def make_synthetic_sst_grid(
    *,
    start: str = "2000-01-01",
    end: str = "2004-12-31",
    shape: tuple[int, int] = (2, 3),
    seed: int = 11,
) -> xr.DataArray:
    """Create a small daily (time, lat, lon) SST DataArray with an injected heatwave."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range(start, end, freq="D")
    nt = dates.size
    doy = dates.dayofyear.to_numpy()
    data = 18.0 + 3.0 * np.sin(2.0 * np.pi * doy / 365.25)[:, None, None] + rng.normal(0.0, 0.4, (nt, *shape))
    s0 = min(nt - 12, int(np.where(dates == pd.Timestamp("2003-06-05"))[0][0])) if nt > 12 else 0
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


@pytest.fixture
def sample_sst_grid() -> xr.DataArray:
    """Default small synthetic SST DataArray fixture."""
    return make_synthetic_sst_grid()
