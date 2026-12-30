from __future__ import annotations

import numpy as np
import pytest
import xarray as xr
import yaml

import marine_extremes as mx
from tests.support.synthetic import make_sst_sic_grid


def test_mask_sources_are_protected_from_output_rewrites(tmp_path):
    sst_da, sic_da = make_sst_sic_grid(start="2001-01-01", end="2003-12-31", n_lat=8, n_lon=6)
    sst_nc = tmp_path / "sst_src.nc"
    sic_nc = tmp_path / "sic_src.nc"
    xr.Dataset({"sst": sst_da}).to_netcdf(
        sst_nc, encoding={"sst": {"zlib": True, "complevel": 1, "chunksizes": (1, 8, 6)}}
    )
    xr.Dataset({"sic": sic_da}).to_netcdf(
        sic_nc,
        encoding={"sic": {"dtype": "uint8", "_FillValue": 255, "zlib": True, "complevel": 1, "chunksizes": (1, 8, 6)}},
    )

    mask_nc = tmp_path / "bool_mask.nc"
    xr.Dataset({"keep": (sic_da < 15)}).to_netcdf(mask_nc)
    # mask source-file overwrite guard (Python API LazyMask & raw file-backed DataArray + run_from_config)
    with (
        xr.open_dataset(sst_nc) as d_sst,
        xr.open_dataset(sic_nc, mask_and_scale=False) as d_sic,
        xr.open_dataset(mask_nc) as d_mask,
    ):
        lmask = mx.build_mask(aux=d_sic["sic"], aux_max=15, aux_na_value=255, aux_nan_as_valid=True)
        with pytest.raises(ValueError, match="overlaps input dataset"):
            mx.detect(d_sst["sst"], mask=lmask, clim_out=sic_nc)
        with pytest.raises(ValueError, match="overlaps input dataset"):
            mx.detect(d_sst["sst"], mask=lmask, out=sic_nc)
        with pytest.raises(ValueError, match="overlaps input dataset"):
            mx.detect(d_sst["sst"], mask=d_mask["keep"], clim_out=mask_nc)

    cfg_overwrite = tmp_path / "cfg_overwrite.yaml"
    cfg_overwrite.write_text(
        yaml.dump(
            {
                "data": str(sst_nc),
                "var": "sst",
                "out": str(tmp_path / "ok_out.parquet"),
                "clim_out": str(sic_nc),
                "mask": {"aux_file": str(sic_nc), "aux": "sic", "aux_max": 15, "aux_nan_as_valid": True},
            }
        )
    )
    with pytest.raises(ValueError, match="overlaps input dataset"):
        mx.run_from_config(cfg_overwrite)

    # Also catch out_format suffix rewrite colliding with mask.aux_file
    cfg_overwrite_fmt = tmp_path / "cfg_overwrite_fmt.yaml"
    cfg_overwrite_fmt.write_text(
        yaml.dump(
            {
                "data": str(sst_nc),
                "var": "sst",
                "out": str(tmp_path / "sic_src"),
                "out_format": "netcdf",
                "mask": {"aux_file": str(sic_nc), "aux": "sic", "aux_max": 15, "aux_nan_as_valid": True},
            }
        )
    )
    with pytest.raises(ValueError, match="overlaps input dataset"):
        mx.run_from_config(cfg_overwrite_fmt)


def test_pixel_mask_single_pass_matches_tiles(tmp_path):
    sst_da, sic_da = make_sst_sic_grid(start="2001-01-01", end="2003-12-31", n_lat=8, n_lon=6)
    sic_nc = tmp_path / "sic_src.nc"
    xr.Dataset({"sic": sic_da}).to_netcdf(
        sic_nc,
        encoding={"sic": {"dtype": "uint8", "_FillValue": 255, "zlib": True, "complevel": 1, "chunksizes": (1, 8, 6)}},
    )
    # LazyMask.materialize_pixel_mask compressed full-frame single-pass matches tile-loop exact result
    with xr.open_dataset(sic_nc, mask_and_scale=False) as d_sic:
        px_mask = mx.build_mask(
            aux=d_sic["sic"],
            aux_max=15,
            aux_na_value=255,
            aux_nan_as_valid=True,
            scope="pixel",
            max_excluded_fraction=0.05,
        )
        assert isinstance(px_mask, mx.LazyMask)
        # Tiny budget forces >= 4 tiles -> triggers single-pass time-batched path
        res_fast = px_mask.materialize_pixel_mask(mem_bytes=200_000)
        # Huge budget forces 1 tile -> triggers standard tile loop
        res_ref = px_mask.materialize_pixel_mask(mem_bytes=512 * 1024**2)
        np.testing.assert_array_equal(res_fast.values, res_ref.values)
