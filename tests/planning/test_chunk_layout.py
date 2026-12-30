from __future__ import annotations

import xarray as xr

from tests.support.synthetic import make_sst_sic_grid


def test_transposed_chunks_without_preferred_chunks(tmp_path):
    from marine_extremes.streaming import detect_compressed_fullframe_netcdf

    sst_da, sic_da = make_sst_sic_grid(start="2001-01-01", end="2003-12-31", n_lat=8, n_lon=6)
    sst_nc = tmp_path / "sst_src.nc"
    xr.Dataset({"sst": sst_da}).to_netcdf(
        sst_nc, encoding={"sst": {"zlib": True, "complevel": 1, "chunksizes": (1, 8, 6)}}
    )
    # detect_compressed_fullframe_netcdf fallback without preferred_chunks on transposed array
    with xr.open_dataset(sst_nc) as d_sst:
        da_tr = d_sst["sst"].transpose("lat", "lon", "time")
        da_tr.encoding = {
            "zlib": True,
            "chunksizes": (1, 8, 6),
            "original_shape": (int(sst_da.sizes["time"]), 8, 6),
        }
        assert detect_compressed_fullframe_netcdf(da_tr, "time") is True
        da_sp = d_sst["sst"].transpose("lat", "lon", "time")
        da_sp.encoding = {
            "zlib": True,
            "chunksizes": (int(sst_da.sizes["time"]), 2, 2),
            "original_shape": (int(sst_da.sizes["time"]), 8, 6),
        }
        assert detect_compressed_fullframe_netcdf(da_sp, "time") is False
