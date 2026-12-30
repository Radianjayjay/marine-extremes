from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr


def test_inspect_monthly_and_gappy_dates(tmp_path: Path):
    from marine_extremes.mcp_server import inspect_dataset
    # R2: mcp_server.inspect_dataset preserves start/end/calendar on monthly and gappy daily datasets
    t_mon = pd.date_range("2000-01-01", periods=24, freq="MS")
    nc_mon = tmp_path / "monthly.nc"
    xr.Dataset({"sst": (("time",), np.zeros(t_mon.size))}, coords={"time": t_mon}).to_netcdf(nc_mon)
    info_mon = inspect_dataset(str(nc_mon))
    assert info_mon["time_range"]["start"] is not None
    assert info_mon["time_range"]["n_steps"] == 24
    assert any("freq='monthly'" in note for note in info_mon["notes"])

    t_gap = pd.date_range("2000-01-01", periods=20, freq="D").delete(7)
    nc_gap = tmp_path / "gappy.nc"
    xr.Dataset({"sst": (("time",), np.zeros(t_gap.size))}, coords={"time": t_gap}).to_netcdf(nc_gap)
    info_gap = inspect_dataset(str(nc_gap))
    assert info_gap["time_range"]["start"] is not None
    assert info_gap["time_range"]["n_steps"] == 19
    assert any("missing calendar days" in note for note in info_gap["notes"])
