from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

import marine_extremes as mx
from marine_extremes import (
    DetrendedBaseline,
)
from marine_extremes.io import OutputSpec, _compute_bounded_chunks, open_file_writer
from tests.support.grid_outputs import _make_io_grid


def test_b2_bounded_chunks_4d_large_time(tmp_path: Path):
    # Pure unit test on massive 4D shape (50, 180, 360, 15000) float64
    chunks = _compute_bounded_chunks((50, 180, 360, 15000), itemsize=8)
    assert int(np.prod(chunks)) * 8 <= 4 * 1024 * 1024

    # Live NetCDF4, MAT v7.3, and Zarr creation on 4D (depth=50, lat=4, lon=4, time=4000)
    import netCDF4 as nc4

    t = pd.date_range("2000-01-01", periods=4000, freq="D").to_numpy()
    spec = OutputSpec(
        spatial_dims=("depth", "lat", "lon"),
        spatial_shape=(50, 4, 4),
        spatial_coords={
            "depth": np.arange(50, dtype=np.float64),
            "lat": np.arange(4, dtype=np.float64),
            "lon": np.arange(4, dtype=np.float64),
        },
        det_time=t,
        write_intensity_ts=True,
        write_events=False,
    )
    nc_p = tmp_path / "chunk4d.nc"
    w_nc = open_file_writer(nc_p, "netcdf", spec)
    w_nc.finalize(None, None)
    with nc4.Dataset(str(nc_p), "r") as ds:
        c = ds.variables["intensity_ts"].chunking()
        assert int(np.prod(c)) * 8 <= 4 * 1024 * 1024

    for fname, fmt in (("chunk4d.mat", "mat"), ("chunk4d.zarr", "zarr")):
        w = open_file_writer(tmp_path / fname, fmt, spec)
        w.finalize(None, None)


def test_me07_4d_grid_sinks_nc_zarr_parity_with_multiple_tiles(tmp_path: Path) -> None:
    """ME-07: chunk-aligned 4D NetCDF4/Zarr sinks survive multi-tile streaming bit-exactly."""
    da = _make_io_grid(n_years=3, lat=3, lon=4)
    da4 = xr.concat([da, da - 1.5], dim=xr.DataArray([10.0, 100.0], dims=["depth"], name="depth")).transpose(
        "time", "depth", "lat", "lon"
    )
    base = DetrendedBaseline(method="linear", start="2010-01-01", end="2015-12-31")
    nc_path = tmp_path / "grid4d.nc"
    zarr_path = tmp_path / "grid4d.zarr"
    with mx.detect(
        da4,
        event="both",
        baseline=base,
        memory_limit="200KB",
        return_clim=True,
        return_valid_count=True,
        return_intensity_ts=True,
        return_daily_category_ts=True,
        out=nc_path,
    ) as r_nc:
        nc_df = r_nc.events.to_pandas()
        nc_offsets = r_nc.events.grid_offsets.copy()
    with mx.detect(
        da4,
        event="both",
        baseline=base,
        memory_limit="200KB",
        return_clim=True,
        return_valid_count=True,
        return_intensity_ts=True,
        return_daily_category_ts=True,
        out=zarr_path,
    ) as r_z:
        z_df = r_z.events.to_pandas()
        z_offsets = r_z.events.grid_offsets.copy()
    pd.testing.assert_frame_equal(z_df, nc_df, check_exact=True)
    np.testing.assert_array_equal(z_offsets, nc_offsets)
    with mx.open(nc_path) as a, mx.open(zarr_path) as b:
        assert a.clim.dims == ("depth", "lat", "lon", "doy")
        assert b.clim.dims == ("depth", "lat", "lon", "doy")
        for attr in ("clim", "thresh_high", "thresh_low", "n_valid", "intensity_ts", "daily_category_ts"):
            va = getattr(a, attr).values
            vb = getattr(b, attr).values
            assert va.dtype == vb.dtype and va.shape == vb.shape
            np.testing.assert_array_equal(va, vb)


def test_me07_bounded_chunks_align_spatial_chunk_extents() -> None:
    # 4D (depth, lat, lon, time) / (lat, lon, time): spatial first axes align to tiles.
    c = _compute_bounded_chunks((50, 180, 360, 15000), 8, spatial_ndim=3)
    assert int(np.prod(c)) * 8 <= 4 * 1024 * 1024
    assert c[0] == 1
    assert c[1] <= 16 and c[2] <= 64
    c2 = _compute_bounded_chunks((180, 360, 366), 8, spatial_ndim=2)
    assert c2[0] <= 16 and c2[1] <= 64
