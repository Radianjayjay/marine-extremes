from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import xarray as xr

import marine_extremes as mx


def test_zero_probe_runtime_validation_contract(tmp_path: Path) -> None:
    """The no-probe agent workflow relies on these run-time errors/warnings; lock them in."""
    rng = np.random.default_rng(5)
    da = xr.DataArray(
        rng.normal(20, 1, (400, 2, 2)),
        dims=("time", "lat", "lon"),
        coords={"time": pd.date_range("2010-01-01", periods=400)},
        name="sst",
        attrs={"units": "degC"},
    )
    p = tmp_path / "contract.nc"
    da.to_netcdf(p)

    with pytest.raises(KeyError, match=r"Available: \['sst'\]"):
        mx.detect(p, var="banana")
    with pytest.raises(ValueError, match="Detection period selected zero time steps"):
        mx.detect(p, var="sst", baseline=("2010-01-01", "2010-12-31"), detect_period=("2020-01-01", "2020-12-31"))
    with pytest.raises(ValueError, match="Climatology period selected zero time steps"):
        mx.detect(p, var="sst", baseline=("1982-01-01", "2009-12-31"))
    with pytest.warns(UserWarning, match="Kelvin"):
        r = mx.detect(p, var="sst", baseline=("2010-01-01", "2010-12-31"), lower_bound=271.35)
        r.close()
    r_partial = mx.detect(p, var="sst", baseline=("1982-01-01", "2011-12-31"))
    r_partial.close()
