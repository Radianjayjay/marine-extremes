from __future__ import annotations

from pathlib import Path

import numpy as np
import xarray as xr
import yaml

import marine_extremes as mx
from tests.support.synthetic import make_sst_sic_grid


def test_mcp_preread_writes_valid_count_to_companion(tmp_path):
    from marine_extremes import mcp_server
    sst_da, sic_da = make_sst_sic_grid(start="2001-01-01", end="2003-12-31", n_lat=8, n_lon=6)
    sst_nc = tmp_path / "sst_src.nc"
    xr.Dataset({"sst": sst_da}).to_netcdf(
        sst_nc, encoding={"sst": {"zlib": True, "complevel": 1, "chunksizes": (1, 8, 6)}}
    )
    # MCP detect_extremes(..., clim_out=..., return_valid_count=True, io_strategy="preread")
    mcp_out = tmp_path / "mcp_events.parquet"
    mcp_clim = tmp_path / "mcp_clim.nc"
    mcp_res = mcp_server.detect_extremes(
        str(sst_nc),
        str(mcp_out),
        var="sst",
        event="high",
        clim_out=str(mcp_clim),
        return_valid_count=True,
        io_strategy="preread",
    )
    assert Path(mcp_res["out_path"]).exists()
    assert mcp_clim.exists()
    assert mcp_res["metadata"]["timing_breakdown"]["io_strategy"] == "preread"
    with xr.open_dataset(mcp_clim) as ds_mc:
        assert "seas" in ds_mc and "thresh_high" in ds_mc and ds_mc["n_valid"].dtype == np.int32


def test_mask_file_squeezes_singleton_depth_from_config(tmp_path):
    sst_da, sic_da = make_sst_sic_grid(start="2001-01-01", end="2003-12-31", n_lat=8, n_lon=6)
    # config.py:_parse_mask forwards squeeze_singleton & time_dim for aux_file with zlev=1
    sst_z_nc = tmp_path / "sst_zlev.nc"
    sic_z_nc = tmp_path / "sic_zlev.nc"
    xr.Dataset({"sst": sst_da.expand_dims(zlev=[0.0])}).to_netcdf(sst_z_nc)
    xr.Dataset({"sic": sic_da.expand_dims(zlev=[0.0])}).to_netcdf(
        sic_z_nc, encoding={"sic": {"dtype": "uint8", "_FillValue": 255}}
    )
    cfg_zlev = tmp_path / "cfg_zlev.yaml"
    cfg_zlev.write_text(
        yaml.dump(
            {
                "data": str(sst_z_nc),
                "var": "sst",
                "squeeze_singleton": "zlev",
                "out": str(tmp_path / "zlev_out.parquet"),
                "mask": {"aux_file": str(sic_z_nc), "aux": "sic", "aux_max": 15, "aux_nan_as_valid": True},
            }
        )
    )
    with mx.run_from_config(cfg_zlev) as r_z:
        assert r_z.events is not None
        assert "zlev" not in r_z.events.spatial_dims
