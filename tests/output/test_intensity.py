from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

import marine_extremes as mx


def test_split_intensity_high_low_ts_and_cf_metadata_across_formats(tmp_path: Path) -> None:
    import netCDF4 as nc4

    dates = pd.date_range("2000-01-01", periods=30, freq="D")
    vals = np.zeros((30, 1, 1), dtype=np.float64)
    vals[2:9, 0, 0] = 3.0    # MHW / high
    vals[14:21, 0, 0] = -2.5  # MCS / low
    da = xr.DataArray(
        vals,
        dims=("time", "lat", "lon"),
        coords={"time": dates, "lat": [0.0], "lon": [0.0]},
        name="sst",
        attrs={"units": "degC"},
    )
    th = mx.FixedThreshold(threshold_high=1.0, threshold_low=-1.0, climatology=0.0)

    # 1. event="both" populates intensity_ts, intensity_high_ts (>=0), and intensity_low_ts (<=0)
    r_both = mx.detect(da, event="both", baseline=th)
    assert r_both.intensity_high_ts is not None and r_both.intensity_low_ts is not None
    assert r_both.intensity_high_ts.attrs["units"] == "degC"
    assert "value - clim" in r_both.intensity_low_ts.attrs["long_name"]
    assert r_both.daily_category_ts.attrs["missing_value_code"] == mx.CATEGORY_MISSING
    np.testing.assert_allclose(r_both.intensity_high_ts.values[0, 0, 5], 3.0)
    assert r_both.intensity_high_ts.values[0, 0, 16] == 0.0
    np.testing.assert_allclose(r_both.intensity_low_ts.values[0, 0, 16], -2.5)
    assert r_both.intensity_low_ts.values[0, 0, 5] == 0.0

    # 2. Single-direction modes share without populating opposite direction
    r_hi = mx.detect(da, event="high", baseline=th)
    assert r_hi.intensity_high_ts is not None and r_hi.intensity_low_ts is None
    np.testing.assert_allclose(r_hi.intensity_high_ts.values, r_hi.intensity_ts.values, equal_nan=True)

    r_lo = mx.detect(da, event="low", baseline=th)
    assert r_lo.intensity_low_ts is not None and r_lo.intensity_high_ts is None
    np.testing.assert_allclose(r_lo.intensity_low_ts.values, r_lo.intensity_ts.values, equal_nan=True)

    # 3. Persistence round-trip + CF metadata across .nc, .zarr, .mat (v73), .mat (detectc), .npz
    for ext, kw in (
        ("split.nc", {}),
        ("split.zarr", {}),
        ("split_v73.mat", {"mat_layout": "v73"}),
        ("split_det.mat", {"mat_layout": "detectc"}),
        ("split.npz", {}),
    ):
        p = tmp_path / ext
        with mx.detect(da, event="both", baseline=th, out=p, **kw) as res:
            assert res.intensity_high_ts is not None and res.intensity_low_ts is not None
            assert res.daily_category_ts is not None and res.daily_category_ts.dtype == np.dtype(np.int8)
            np.testing.assert_allclose(res.intensity_high_ts.values, r_both.intensity_high_ts.values, equal_nan=True)
            np.testing.assert_allclose(res.intensity_low_ts.values, r_both.intensity_low_ts.values, equal_nan=True)
            assert res.intensity_high_ts.attrs["units"] == "degC"
            assert "long_name" in res.intensity_low_ts.attrs

    ds_mem = r_both.to_dataset()
    assert ds_mem["intensity_high_ts"].attrs["units"] == "degC"
    assert "long_name" in ds_mem["intensity_low_ts"].attrs
    saved_copy = tmp_path / "saved_copy.nc"
    r_both.save(saved_copy)
    with mx.open(saved_copy) as r_saved:
        assert r_saved.intensity_high_ts is not None and r_saved.intensity_low_ts is not None
        assert r_saved.intensity_high_ts.attrs["units"] == "degC"
        assert "long_name" in r_saved.intensity_low_ts.attrs

    from marine_extremes import mcp_server

    dates_2y = pd.date_range("2000-01-01", "2001-12-31", freq="D")
    vals_2y = np.zeros((len(dates_2y), 1, 1), dtype=np.float64)
    vals_2y[20:30, 0, 0] = 3.0
    vals_2y[80:90, 0, 0] = -2.5
    src_nc = tmp_path / "mcp_split_in.nc"
    xr.Dataset(
        {"sst": (("time", "lat", "lon"), vals_2y, {"units": "degC"})},
        coords={"time": dates_2y, "lat": [0.0], "lon": [0.0]},
    ).to_netcdf(src_nc)
    mcp_out = tmp_path / "mcp_split_out.nc"
    det_mcp = mcp_server.detect_extremes(
        str(src_nc), out=str(mcp_out), baseline_type="fixed",
        event="both", clim_dtype="float32", intensity_dtype="float32",
    )
    assert det_mcp["metadata"]["clim_dtype"] == "float32"
    with mx.open(mcp_out) as r_mcp:
        assert r_mcp.clim is not None and r_mcp.clim.dtype == np.dtype(np.float32)
        assert r_mcp.intensity_high_ts is not None and r_mcp.intensity_low_ts is not None

    # Verify NetCDF preserves int8 without _FillValue while setting CF attrs
    with nc4.Dataset(tmp_path / "split.nc", "r") as ncf:
        assert ncf.variables["daily_category_ts"].dtype == np.dtype("i1")
        assert "_FillValue" not in ncf.variables["daily_category_ts"].ncattrs()
        assert int(ncf.variables["daily_category_ts"].getncattr("missing_value_code")) == mx.CATEGORY_MISSING
        assert ncf.variables["intensity_high_ts"].getncattr("units") == "degC"
        assert "long_name" in ncf.variables["intensity_low_ts"].ncattrs()
