from __future__ import annotations

import xarray as xr

from marine_extremes.streaming import estimate_max_tile_pixels
from tests.support.synthetic import make_sst_sic_grid


def test_compressed_fullframe_detection_across_layouts(tmp_path):
    from marine_extremes.streaming import detect_compressed_fullframe_netcdf
    sst_da, _ = make_sst_sic_grid(start="2001-01-01", end="2003-12-31", n_lat=6, n_lon=4)
    hist_nc = tmp_path / "hist.nc"
    xr.Dataset({"sst": sst_da}).to_netcdf(
        hist_nc, encoding={"sst": {"zlib": True, "complevel": 1, "chunksizes": (1, 6, 4)}}
    )
    # detect_compressed_fullframe_netcdf on Zarr, transposed NetCDF4, and spatially chunked Zarr
    zarr_full = tmp_path / "full.zarr"
    xr.Dataset({"sst": sst_da}).chunk({"time": 1, "lat": 6, "lon": 4}).to_zarr(zarr_full, mode="w", consolidated=False)
    with xr.open_zarr(zarr_full, consolidated=False) as dz:
        assert detect_compressed_fullframe_netcdf(dz["sst"], "time") is True
    with xr.open_dataset(hist_nc) as dh:
        assert detect_compressed_fullframe_netcdf(dh["sst"].transpose("lat", "lon", "time"), "time") is True
    zarr_sp = tmp_path / "spatial.zarr"
    xr.Dataset({"sst": sst_da}).chunk({"time": 365, "lat": 2, "lon": 2}).to_zarr(zarr_sp, mode="w", consolidated=False)
    with xr.open_zarr(zarr_sp, consolidated=False) as dz_sp:
        assert detect_compressed_fullframe_netcdf(dz_sp["sst"], "time") is False


def test_moving_valid_counts_reserve_tile_memory():
    t_no_nv = estimate_max_tile_pixels(
        10_000_000, 1000, 1000, return_clim=False, return_valid_count=False,
        return_intensity_ts=False, return_daily_category_ts=False, return_event_category_ts=False,
        moving_n_years=40,
    )
    t_with_nv = estimate_max_tile_pixels(
        10_000_000, 1000, 1000, return_clim=False, return_valid_count=True,
        return_intensity_ts=False, return_daily_category_ts=False, return_event_category_ts=False,
        moving_n_years=40,
    )
    assert t_with_nv < t_no_nv
