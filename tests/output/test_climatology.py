from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import xarray as xr

import marine_extremes as mx
from tests.support.synthetic import make_sst_sic_grid


def test_clim_out_and_return_valid_count_exact_parity_across_baselines(tmp_path: Path, monkeypatch) -> None:
    """detect(..., clim_out=..., return_valid_count=True) matches compute_climatology at rtol=0, atol=0."""
    sst_da, _ = make_sst_sic_grid(start="2001-01-01", end="2006-12-31", n_lat=6, n_lon=4)
    # Force multiple tiles including an all-NaN land tile (rows 0..1)
    monkeypatch.setattr("marine_extremes.api.estimate_max_tile_pixels", lambda *a, **k: 8)

    # 1. FixedBaseline: tabular .parquet out + lightweight .nc clim_out + return_valid_count=True
    ref_fixed = mx.compute_climatology(
        sst_da, baseline=("2001-01-01", "2005-12-31"), return_valid_count=True
    )
    clim_nc = tmp_path / "fixed_clim.nc"
    ev_pq = tmp_path / "fixed_events.parquet"
    with mx.detect(
        sst_da,
        event="both",
        baseline=("2001-01-01", "2005-12-31"),
        out=ev_pq,
        clim_out=clim_nc,
        return_valid_count=True,
    ) as res_pq:
        assert res_pq.clim is None  # parquet does not embed grids
        assert res_pq.metadata["clim_out"] == str(clim_nc)
        pq_df = res_pq.events.to_pandas()

    with xr.open_dataset(clim_nc) as ds_c:
        assert ds_c["n_valid"].dtype == np.int32
        np.testing.assert_array_equal(ds_c["seas"].values, ref_fixed["seas"].values)
        np.testing.assert_array_equal(ds_c["thresh_high"].values, ref_fixed["thresh_high"].values)
        np.testing.assert_array_equal(ds_c["thresh_low"].values, ref_fixed["thresh_low"].values)
        np.testing.assert_array_equal(ds_c["n_valid"].values, ref_fixed["n_valid"].values)
        # Land rows must be exact integer 0 (not NaN/fill sentinel)
        assert int(ds_c["n_valid"].isel(lat=slice(0, 2)).max()) == 0
        # Reusable directly with ExternalClimatology.from_dataset()
        ext = mx.ExternalClimatology.from_dataset(ds_c)
        with mx.detect(sst_da, event="both", baseline=ext) as res_ext:
            pd.testing.assert_frame_equal(res_ext.events.to_pandas(), pq_df)

    # 2. DetrendedBaseline: tabular .csv out + .nc clim_out (with trend_* + n_valid)
    det_base = mx.DetrendedBaseline(method="linear", start="2001-01-01", end="2005-12-31")
    ref_det = mx.compute_climatology(sst_da, baseline=det_base, return_valid_count=True)
    clim_det_nc = tmp_path / "det_clim.nc"
    with mx.detect(
        sst_da,
        event="high",
        baseline=det_base,
        out=tmp_path / "det_events.csv",
        clim_out=clim_det_nc,
        return_valid_count=True,
    ):
        pass
    with xr.open_dataset(clim_det_nc) as ds_d:
        assert "thresh_low" not in ds_d
        assert ds_d["n_valid"].dtype == np.int32
        for k in ("seas", "thresh_high", "n_valid", "trend_intercept", "trend_slope_per_step", "trend_quadratic_per_step2"):
            np.testing.assert_array_equal(ds_d[k].values, ref_det[k].values)

    # 3. MovingBaseline: .parquet out + .zarr clim_out + return_valid_count=True
    mov_base = mx.MovingBaseline(window_years=3, center=True, boundary="clamp")
    ref_mov = mx.compute_climatology(sst_da, baseline=mov_base, return_valid_count=True)
    clim_mov_zarr = tmp_path / "mov_clim.zarr"
    with mx.detect(
        sst_da,
        event="both",
        baseline=mov_base,
        out=tmp_path / "mov_events.parquet",
        clim_out=clim_mov_zarr,
        return_valid_count=True,
    ):
        pass
    with xr.open_zarr(clim_mov_zarr, consolidated=False) as ds_m:
        assert ds_m["n_valid"].dtype == np.int32
        for k in ("seas", "thresh_high", "thresh_low", "n_valid"):
            np.testing.assert_array_equal(ds_m[k].values, ref_mov[k].values)

    # 4. Gridded outputs (in-memory, .nc, .zarr, .mat) preserve n_valid cleanly
    with mx.detect(sst_da, event="high", baseline=("2001-01-01", "2005-12-31"), return_valid_count=True) as res_mem:
        assert res_mem.n_valid is not None
        assert res_mem.n_valid.dtype == np.int32
        np.testing.assert_array_equal(res_mem.n_valid.values, ref_fixed["n_valid"].values)
        ds_mem = res_mem.to_dataset()
        assert "n_valid" in ds_mem
        # to_dataset() must serialize timing_breakdown cleanly for NetCDF export
        ds_mem.to_netcdf(tmp_path / "from_to_dataset.nc")
        mat_path = res_mem.save(tmp_path / "saved.mat")
    with mx.open(mat_path) as r_mat:
        assert r_mat.n_valid is not None
        assert r_mat.n_valid.dtype == np.int32
        np.testing.assert_array_equal(r_mat.n_valid.values, ref_fixed["n_valid"].values)

    for ext_out in (tmp_path / "grid.nc", tmp_path / "grid.zarr"):
        with mx.detect(
            sst_da,
            event="high",
            baseline=("2001-01-01", "2005-12-31"),
            return_valid_count=True,
            out=ext_out,
        ) as r_g:
            assert r_g.n_valid is not None
            assert r_g.n_valid.dtype == np.int32
            np.testing.assert_array_equal(r_g.n_valid.values, ref_fixed["n_valid"].values)


def test_clim_out_and_return_valid_count_validation_errors(tmp_path: Path) -> None:
    sst_da, _ = make_sst_sic_grid(start="2001-01-01", end="2002-12-31", n_lat=3, n_lon=2)
    nc_in = tmp_path / "in.nc"
    sst_da.to_dataset().to_netcdf(nc_in)

    with pytest.raises(ValueError, match="clim_out requires a climatology-producing baseline"):
        mx.detect(sst_da, baseline=mx.FixedThreshold(threshold_high=25.0), clim_out=tmp_path / "c.nc")

    with pytest.raises(ValueError, match="return_valid_count=True requires a climatology-producing baseline"):
        mx.detect(sst_da, baseline=mx.FixedThreshold(threshold_high=25.0), return_valid_count=True)

    with pytest.raises(ValueError, match="clim_out must end with"):
        mx.detect(sst_da, clim_out=tmp_path / "c.parquet")

    with pytest.raises(ValueError, match="must not overlap primary output path"):
        mx.detect(sst_da, out=tmp_path / "same.nc", clim_out=tmp_path / "same.nc")

    with pytest.raises(ValueError, match="overlaps input dataset"):
        mx.detect(nc_in, var="sst", clim_out=nc_in)

    with pytest.raises(ValueError, match="io_strategy must be one of"):
        mx.detect(sst_da, io_strategy="invalid")  # type: ignore[arg-type]


def test_low_threshold_and_station_trends_in_climatology_files(tmp_path):
    sst_da, sic_da = make_sst_sic_grid(start="2001-01-01", end="2003-12-31", n_lat=8, n_lon=6)
    # event="low", clim_dtype="float32", and 1D DetrendedBaseline clim_out
    low_clim = tmp_path / "low_f32_clim.nc"
    with mx.detect(
        sst_da,
        event="low",
        clim_dtype="float32",
        out=tmp_path / "low_events.parquet",
        clim_out=low_clim,
        return_valid_count=True,
    ):
        pass
    with xr.open_dataset(low_clim) as ds_l:
        assert "thresh_high" not in ds_l
        assert ds_l["seas"].dtype == np.float32
        assert ds_l["thresh_low"].dtype == np.float32
        assert ds_l["n_valid"].dtype == np.int32

    st_1d = sst_da.isel(lat=3, lon=2, drop=True)
    det_base = mx.DetrendedBaseline(method="linear")
    ref_1d_det = mx.compute_climatology(st_1d, baseline=det_base, return_valid_count=True)
    for c_p in (tmp_path / "st1d_det.nc", tmp_path / "st1d_det.zarr"):
        with mx.detect(st_1d, event="high", baseline=det_base, clim_out=c_p, return_valid_count=True):
            pass
        opener = xr.open_zarr if c_p.suffix == ".zarr" else xr.open_dataset
        kw = {"consolidated": False} if c_p.suffix == ".zarr" else {}
        with opener(c_p, **kw) as ds_1d:
            for k in ("seas", "thresh_high", "n_valid", "trend_intercept", "trend_slope_per_step", "trend_quadratic_per_step2"):
                np.testing.assert_array_equal(ds_1d[k].values, ref_1d_det[k].values)


def test_valid_count_only_in_mat_and_npz(tmp_path):
    sst_da, sic_da = make_sst_sic_grid(start="2001-01-01", end="2003-12-31", n_lat=8, n_lon=6)
    # .mat (v73 and detectc) & .npz with return_clim=False, return_valid_count=True
    ref_nv = mx.compute_climatology(sst_da, return_valid_count=True)["n_valid"].values
    for label, out_p, kw in (
        ("mat_v73", tmp_path / "nv_v73.mat", {"mat_layout": "v73"}),
        ("mat_detectc", tmp_path / "nv_dc.mat", {"mat_layout": "detectc"}),
        ("npz", tmp_path / "nv_only.npz", {}),
    ):
        with mx.detect(sst_da, event="high", return_clim=False, return_valid_count=True, out=out_p, **kw) as r_w:
            assert r_w.clim is None, label
            assert r_w.n_valid is not None and r_w.n_valid.dtype == np.int32, label
            np.testing.assert_array_equal(r_w.n_valid.values, ref_nv)
        with mx.open(out_p) as r_o:
            assert r_o.clim is None, label
            assert r_o.n_valid is not None and r_o.n_valid.dtype == np.int32, label
            np.testing.assert_array_equal(r_o.n_valid.values, ref_nv)


def test_netcdf_timing_metadata_is_json(tmp_path):
    import json

    import netCDF4
    sst_da, sic_da = make_sst_sic_grid(start="2001-01-01", end="2003-12-31", n_lat=8, n_lon=6)
    # _NetCDFWriter serializes dict root attrs (timing_breakdown) as valid JSON
    nc_json = tmp_path / "json_attrs.nc"
    with mx.detect(sst_da, event="high", out=nc_json):
        pass
    with netCDF4.Dataset(nc_json, "r") as ncf:
        tb_parsed = json.loads(ncf.getncattr("timing_breakdown"))
        assert isinstance(tb_parsed, dict) and "n_tiles" in tb_parsed
