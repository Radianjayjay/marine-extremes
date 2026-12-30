from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import xarray as xr

import marine_extremes as mx
from marine_extremes.calendar import date_to_ymd_key
from tests.support.synthetic import make_grid_da


def test_invalid_fit_scalar_and_extended_date_bound():
    da = make_grid_da()
    with pytest.raises(ValueError, match="fit_period"):
        mx.detect(da, baseline=mx.DetrendedBaseline(fit_period=("1950-01-01", "1955-12-31")))
    with pytest.raises(ValueError, match="fit_period"):
        mx.compute_climatology(da, baseline=mx.DetrendedBaseline(fit_period=("1950-01-01", "1955-12-31")))
    with pytest.raises(ValueError, match="0D scalar"):
        mx.detect(np.array(20.0), time=pd.date_range("2000-01-01", periods=1))

    assert date_to_ymd_key(np.datetime64("10000-01-13"), is_end=False) == 100000113


def test_validate_land_threshold_shapes_bounds_and_empty_mat(tmp_path):
    da = make_grid_da(shape=(2, 2))
    # I6 & Nit1 & Nit3: pure-land eager shape validation, finite lower_bound, 0-length spatial MAT save
    da_land = da * np.nan
    with pytest.raises(ValueError, match="does not match spatial_shape"):
        mx.detect(da_land, baseline=mx.FixedThreshold(threshold_high=np.ones((9, 9))))
    with pytest.raises(ValueError, match="does not match data spatial_shape"):
        mx.detect(da_land, baseline=mx.ExternalClimatology(seas=np.ones((9, 9, 366)), thresh_high=np.ones((9, 9, 366))))
    with pytest.raises(ValueError, match="lower_bound must be finite"):
        mx.detect(da, lower_bound=float("nan"))
    da_zero = xr.DataArray(np.empty((10, 0, 2)), dims=("time", "lat", "lon"), coords={"time": pd.date_range("2000-01-01", periods=10), "lat": [], "lon": [0.0, 1.0]})
    with mx.detect(da_zero, baseline=mx.FixedThreshold(threshold_high=23.0), out=tmp_path / "zero_sp.mat") as r_zsp:
        assert len(r_zsp.events) == 0
