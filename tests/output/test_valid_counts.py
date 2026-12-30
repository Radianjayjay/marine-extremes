from __future__ import annotations

import numpy as np
import pytest
import xarray as xr

import marine_extremes as mx
from tests.support.synthetic import make_sst_sic_grid


def test_reject_overwriting_baseline_source(tmp_path):
    sst_da, _ = make_sst_sic_grid(start="2001-01-01", end="2003-12-31", n_lat=6, n_lon=4)
    hist_nc = tmp_path / "hist.nc"
    fut_nc = tmp_path / "fut.nc"
    xr.Dataset({"sst": sst_da}).to_netcdf(
        hist_nc, encoding={"sst": {"zlib": True, "complevel": 1, "chunksizes": (1, 6, 4)}}
    )
    xr.Dataset({"sst": sst_da}).to_netcdf(fut_nc)

    # clim_out / out must not overwrite baseline.clim_data
    with pytest.raises(ValueError, match="overlaps input dataset"):
        mx.detect(fut_nc, var="sst", baseline=mx.FixedBaseline(clim_data=hist_nc), clim_out=hist_nc)
    with pytest.raises(ValueError, match="overlaps input dataset"):
        mx.detect(fut_nc, var="sst", baseline=mx.FixedBaseline(clim_data=hist_nc), out=hist_nc)


def test_valid_count_without_climatology_survives_save(tmp_path):
    sst_da, _ = make_sst_sic_grid(start="2001-01-01", end="2003-12-31", n_lat=6, n_lon=4)
    nv_only_nc = tmp_path / "nv_only.nc"
    with mx.detect(sst_da, return_clim=False, return_valid_count=True, out=nv_only_nc) as r_nv:
        assert r_nv.clim is None
        assert r_nv.n_valid is not None and r_nv.n_valid.dtype == np.int32
        saved_z = r_nv.save(tmp_path / "nv_only.zarr")
    with mx.open(saved_z) as r_nv2:
        assert r_nv2.clim is None
        assert r_nv2.n_valid is not None and r_nv2.n_valid.dtype == np.int32


def test_station_valid_counts_in_netcdf_and_zarr(tmp_path):
    sst_da, _ = make_sst_sic_grid(start="2001-01-01", end="2003-12-31", n_lat=6, n_lon=4)
    # 1D station clim_out (.nc & .zarr)
    st_1d = sst_da.isel(lat=3, lon=2, drop=True)
    ref_1d = mx.compute_climatology(st_1d, return_valid_count=True)
    for c_path in (tmp_path / "st_clim.nc", tmp_path / "st_clim.zarr"):
        with mx.detect(st_1d, event="both", clim_out=c_path, return_valid_count=True):
            pass
        opener = xr.open_zarr if c_path.suffix == ".zarr" else xr.open_dataset
        kw = {"consolidated": False} if c_path.suffix == ".zarr" else {}
        with opener(c_path, **kw) as ds1:
            np.testing.assert_array_equal(ds1["seas"].values, ref_1d["seas"].values)
            np.testing.assert_array_equal(ds1["n_valid"].values, ref_1d["n_valid"].values)
            assert ds1["n_valid"].dtype == np.int32
