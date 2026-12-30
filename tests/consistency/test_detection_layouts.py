from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import xarray as xr

import marine_extremes as mx
from tests.support.comparison import assert_catalog_equal
from tests.support.synthetic import make_series


@pytest.mark.l1
def test_4d_depth_grid_matches_independent_surface_layers_and_csr_lookup():
    rng = np.random.default_rng(99)
    dates = pd.date_range("2000-01-01", "2009-12-31", freq="D")
    nt = dates.size
    depths = np.array([5.0, 50.0, 200.0])
    lats = np.array([-30.0, -29.0])
    lons = np.array([150.0, 151.0, 152.0])

    doy = dates.dayofyear.to_numpy()
    seas = 18.0 + 3.0 * np.sin(2.0 * np.pi * doy / 365.25)
    data = np.empty((nt, depths.size, lats.size, lons.size), dtype=np.float64)
    for k in range(depths.size):
        for i in range(lats.size):
            for j in range(lons.size):
                if (k == 2 and i == 0 and j == 0):
                    # Seafloor land mask at deep layer only!
                    data[:, k, i, j] = np.nan
                    continue
                eps = rng.normal(0.0, 0.5, size=nt)
                ar = np.zeros(nt)
                for t in range(1, nt):
                    ar[t] = 0.8 * ar[t - 1] + eps[t]
                data[:, k, i, j] = seas - 0.03 * depths[k] + ar

    da4 = xr.DataArray(
        data,
        dims=("time", "depth", "lat", "lon"),
        coords={"time": dates, "depth": depths, "lat": lats, "lon": lons},
        name="thetao",
    )

    res4 = mx.detect(da4, event="both", return_event_category_ts=True)

    # Verify seafloor pixel (k=2, i=0, j=0) has 0 events, NaN intensity_ts, CATEGORY_MISSING
    assert len(res4.events.isel(depth=2, lat=0, lon=0)) == 0
    assert np.all(np.isnan(res4.intensity_ts.isel(depth=2, lat=0, lon=0).values))
    assert np.all(res4.daily_category_ts.isel(depth=2, lat=0, lon=0).values == mx.CATEGORY_MISSING)

    # Verify non-event ocean days are 0.0 (not NaN)
    ocean_int = res4.intensity_ts.isel(depth=0, lat=0, lon=0).values
    assert np.all(np.isfinite(ocean_int))
    assert np.any(ocean_int == 0.0)

    # Verify depth layer k=1 matches running surface-only 3D detect on da4.isel(depth=1) identically
    res_layer1 = mx.detect(da4.isel(depth=1, drop=True), event="both")
    df_4d_pt = res4.events.sel(depth=50.0, lat=-29.0, lon=151.0).drop(columns=["pixel_idx", "depth_idx", "depth"])
    df_3d_pt = res_layer1.events.sel(lat=-29.0, lon=151.0).drop(columns=["pixel_idx"])
    pd.testing.assert_frame_equal(df_4d_pt.reset_index(drop=True), df_3d_pt.reset_index(drop=True))

    # Positional indexing mirroring detectc MHWc{k, i, j}
    pd.testing.assert_frame_equal(res4.events[1, 1, 1], res4.events.isel(depth=1, lat=1, lon=1))

    # Instant count_map matches actual per-grid counts
    cmap = res4.events.count_map()
    assert cmap.dims == ("depth", "lat", "lon")
    assert int(cmap.isel(depth=2, lat=0, lon=0)) == 0
    assert int(cmap.isel(depth=1, lat=1, lon=1)) == len(res4.events[1, 1, 1])


def test_p0_to_p2_optimizations_clim_dtype_preload_summary_and_netcdf_schema(tmp_path: Path) -> None:
    import h5py

    from marine_extremes import mcp_server

    # 1. MovingBaseline & FixedBaseline with clim_dtype="float32" across mem/.nc/.mat/.zarr + h5py grid_offset removal check
    dates = pd.date_range("2000-01-01", "2002-12-31", freq="D")
    rng = np.random.default_rng(7)
    sst = 20.0 + 2.5 * np.sin(2 * np.pi * np.arange(len(dates)) / 365.25)[:, None, None] + rng.normal(0, 0.7, (len(dates), 4, 4))
    sst[40:50, :2, :2] += 4.0
    sst[:, 3, 3] = np.nan  # land pixel
    da = xr.DataArray(
        sst.astype(np.float32),
        dims=("time", "lat", "lon"),
        coords={"time": dates, "lat": np.arange(4, dtype=np.float64), "lon": np.arange(4, dtype=np.float64)},
        name="sst",
    )

    r_mem = mx.detect(da, event="both", baseline=mx.MovingBaseline(window_years=2, center=True, boundary="clamp"), clim_dtype="float32", intensity_dtype="float32")
    assert r_mem.clim.dtype == np.dtype(np.float32)
    assert r_mem.thresh_high.dtype == np.dtype(np.float32)
    assert r_mem.thresh_low.dtype == np.dtype(np.float32)
    assert r_mem.metadata["clim_dtype"] == "float32"

    for ext in ("mov32.nc", "mov32.mat", "mov32.zarr"):
        p = tmp_path / ext
        with mx.detect(da, event="both", baseline=mx.MovingBaseline(window_years=2, center=True, boundary="clamp"), clim_dtype="float32", intensity_dtype="float32", out=p) as res:
            assert res.clim.dtype == np.dtype(np.float32)
            assert res.thresh_high.dtype == np.dtype(np.float32)
            assert res.thresh_low.dtype == np.dtype(np.float32)

    nc_p = tmp_path / "mov32.nc"
    with h5py.File(nc_p, "r") as hf:
        assert "grid_offset" not in hf["events"]
        assert "grid_offsets" in hf["events"]
        assert hf["events"]["grid_offsets"].dtype == np.dtype(np.int64)

    # 2. Preload fast path on NetCDF file matches out-of-core tile execution cleanly
    src_nc = tmp_path / "src_grid.nc"
    xr.Dataset({"sst": da}).to_netcdf(src_nc)
    nc_pre = tmp_path / "preloaded.nc"
    nc_tile = tmp_path / "tiled.nc"
    with mx.detect(src_nc, baseline=mx.MovingBaseline(window_years=2, center=True, boundary="clamp"), clim_dtype="float32", memory_limit="1MB", out=nc_pre) as r_pre:
        with mx.detect(da, baseline=mx.MovingBaseline(window_years=2, center=True, boundary="clamp"), clim_dtype="float32", memory_limit="200KB", out=nc_tile) as r_tile:
            assert_catalog_equal(r_pre.events, r_tile.events, strict=True)
            np.testing.assert_allclose(r_pre.clim.values, r_tile.clim.values, equal_nan=True)

    # 3. EventCatalog.summary() and DetectResult.summary() match mcp_server.summarize_result()
    s_cat = r_mem.events.summary()
    s_res = r_mem.summary()
    with mx.open(nc_p) as r_nc:
        s_nc = r_nc.summary()
        s_mcp = mcp_server.summarize_result(str(nc_p))
        assert s_nc["n_events"] == s_mcp["n_events"]
        assert s_nc["by_event_type"] == s_mcp["by_event_type"]
        assert s_nc["by_category_max"] == s_mcp["by_category_max"]
        assert s_nc["by_start_year"] == s_mcp["by_start_year"]
        assert s_nc["spatial_counts"] == s_mcp["spatial_counts"]
    assert s_res["n_events"] == s_cat["n_events"] == len(r_mem.events)


def test_temperature_families_and_persistence(tmp_path):
    target = make_series(np.full(8, 290.)).assign_attrs(units="K")
    ref = target.assign_attrs(units="degree_Celsius")
    ds = mx.compute_climatology(ref)
    assert all(ds[k].attrs["units"] == "degree_Celsius" for k in ("seas", "thresh_high", "thresh_low"))
    path = tmp_path / "ref.nc"
    ds.to_netcdf(path)
    for base in (mx.FixedBaseline(clim_data=ref), mx.MovingBaseline(clim_data=ref),
                 mx.ExternalClimatology.from_dataset(ds), mx.ExternalClimatology(path, path),
                 mx.FixedThreshold(xr.DataArray(80., attrs={"units": "°F"}))):
        with pytest.raises(ValueError, match="temperature units"):
            mx.detect(target, baseline=base)
    with pytest.raises(ValueError, match="temperature units"):
        mx.compute_climatology(target, baseline=mx.FixedBaseline(clim_data=ref))
    for units in (None, "kelvin", "PSU", "pH", "g/kg", "mg/m^3", "delta_degC"):
        with mx.detect(target, baseline=mx.FixedBaseline(clim_data=ref.assign_attrs(units=units))):
            pass
