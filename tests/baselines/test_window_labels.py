from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import xarray as xr

import marine_extremes as mx
from tests.support.synthetic import make_grid_da


def test_external_year_alignment_and_empty_axis():
    # ExternalClimatology year_doy aligns each array by its own year coordinate labels & rejects empty year
    dates3 = pd.date_range("2000-01-01", "2002-12-31", freq="D")
    v3 = np.full((dates3.size, 1, 1), 20.0)
    v3[50:60, 0, 0] = 25.0  # year 2000 anomaly
    da3 = xr.DataArray(v3, dims=("time", "lat", "lon"), coords={"time": dates3, "lat": [0.0], "lon": [0.0]})
    doys_366 = np.arange(1, 367, dtype=np.int32)
    seas_fwd = xr.DataArray(np.full((1, 1, 3, 366), 20.0), dims=("lat", "lon", "year", "doy"), coords={"lat": [0.0], "lon": [0.0], "year": [2000, 2001, 2002], "doy": doys_366})
    hi_rev = xr.DataArray(np.full((1, 1, 3, 366), 30.0), dims=("lat", "lon", "year", "doy"), coords={"lat": [0.0], "lon": [0.0], "year": [2002, 2001, 2000], "doy": doys_366})
    hi_rev.loc[dict(year=2000)] = 23.0  # year 2000 threshold is 23.0 at index 2 (reversed!)
    r_rev = mx.detect(da3, baseline=mx.ExternalClimatology(seas=seas_fwd, thresh_high=hi_rev))
    assert len(r_rev.events) == 1
    empty_yd = xr.DataArray(np.empty((1, 1, 0, 366)), dims=("lat", "lon", "year", "doy"), coords={"lat": [0.0], "lon": [0.0], "year": np.array([], dtype=np.int32), "doy": doys_366})
    with pytest.raises(ValueError, match="cannot be empty"):
        mx.detect(da3, baseline=mx.ExternalClimatology(seas=empty_yd, thresh_high=empty_yd))


def test_large_shrink_window_does_not_wrap():
    da = make_grid_da(shape=(2, 2))
    # huge window_years in MovingBaseline(boundary="shrink") must not wrap negative
    c_huge = mx.compute_climatology(
        da.isel(lat=0, lon=0),
        baseline=mx.MovingBaseline(window_years=(1 << 31) + 10, center=True, boundary="shrink"),
        smooth_width=1,
        window_half_width=0,
    )
    assert np.all(np.isfinite(c_huge["seas"].values))
