"""Tests for v0.1.15 Groups 2 & 3: clim_out, return_valid_count, progress/timing, time-masked preread, and transpose_spool."""

from __future__ import annotations

import logging
import shutil
from collections import namedtuple
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import xarray as xr
import yaml

import marine_extremes as mx


def _make_synthetic_grid(
    *,
    start: str = "2001-01-01",
    end: str = "2006-12-31",
    n_lat: int = 8,
    n_lon: int = 6,
    seed: int = 2026,
) -> tuple[xr.DataArray, xr.DataArray]:
    times = pd.date_range(start, end, freq="D")
    nt = len(times)
    doy = times.dayofyear.to_numpy(dtype=np.float64)
    seasonal = 18.0 + 4.0 * np.sin(2.0 * np.pi * doy / 365.25)
    rng = np.random.default_rng(seed)
    sst = (
        seasonal[:, None, None]
        + rng.normal(0.0, 0.6, size=(nt, n_lat, n_lon))
        + np.linspace(0.0, 0.8, nt)[:, None, None]
    ).astype(np.float32)
    # Inject MHW and MCS bursts + one invalid spike
    sst[120:132, min(2, n_lat - 1), min(2, n_lon - 1)] += 5.5
    sst[300:312, min(3, n_lat - 1), min(4, n_lon - 1)] -= 5.0
    sst[400:410, min(4, n_lat - 1), min(1, n_lon - 1)] = 95.0
    # Make rows 0..1 pure land (NaN) so empty tiles are exercised
    sst[:, 0 : min(2, n_lat - 1), :] = np.nan

    # Raw uint8 sea-ice (255 = open ocean no-data, 25 = sea ice on last row and seasonal on penultimate row)
    sic = np.full((nt, n_lat, n_lon), 255, dtype=np.uint8)
    if n_lat >= 4:
        sic[:, n_lat - 1, :] = 25
        winter = (doy < 60) | (doy > 320)
        sic[winter, n_lat - 2, :] = 20

    coords = {
        "time": times,
        "lat": np.linspace(10.0, 45.0, n_lat),
        "lon": np.linspace(140.0, 165.0, n_lon),
    }
    sst_da = xr.DataArray(sst, dims=("time", "lat", "lon"), coords=coords, name="sst", attrs={"units": "degC"})
    sic_da = xr.DataArray(sic, dims=("time", "lat", "lon"), coords=coords, name="sic")
    return sst_da, sic_da


def test_clim_out_and_return_valid_count_exact_parity_across_baselines(tmp_path: Path, monkeypatch) -> None:
    """detect(..., clim_out=..., return_valid_count=True) matches compute_climatology at rtol=0, atol=0."""
    sst_da, _ = _make_synthetic_grid(start="2001-01-01", end="2006-12-31", n_lat=6, n_lon=4)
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
    sst_da, _ = _make_synthetic_grid(start="2001-01-01", end="2002-12-31", n_lat=3, n_lon=2)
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


def test_progress_logging_and_timing_breakdown(tmp_path: Path, capsys, caplog, monkeypatch) -> None:
    """progress=True emits stderr + logger output and populates metadata['timing_breakdown']."""
    sst_da, _ = _make_synthetic_grid(start="2001-01-01", end="2003-12-31", n_lat=6, n_lon=4)
    monkeypatch.setattr("marine_extremes.api.estimate_max_tile_pixels", lambda *a, **k: 8)
    out_nc = tmp_path / "timed.nc"

    with caplog.at_level(logging.INFO, logger="marine_extremes"):
        with mx.detect(sst_da, event="high", out=out_nc, progress=True) as res:
            tb = res.metadata["timing_breakdown"]
            expected_keys = {
                "io_strategy",
                "n_tiles",
                "preread_sec",
                "io_sec",
                "prep_sec",
                "compute_sec",
                "write_sec",
                "total_sec",
            }
            assert set(tb.keys()) == expected_keys
            assert tb["io_strategy"] == "tile"
            assert tb["n_tiles"] == 3
            for k in ("preread_sec", "io_sec", "prep_sec", "compute_sec", "write_sec", "total_sec"):
                assert isinstance(tb[k], (int, float)) and tb[k] >= 0.0

    err = capsys.readouterr().err
    assert "[marine_extremes] io_strategy=tile n_tiles=3" in err
    assert "[marine_extremes] tile 1/3" in err
    assert "[marine_extremes] tile 3/3" in err
    assert "[marine_extremes] done total=" in err
    assert any("io_strategy=tile n_tiles=3" in rec.message for rec in caplog.records)

    with mx.open(out_nc) as reopened:
        assert isinstance(reopened.metadata.get("timing_breakdown"), dict)
        assert reopened.metadata["timing_breakdown"]["n_tiles"] == 3


def test_time_masked_preread_and_transpose_spool_parity_and_auto_trigger(tmp_path: Path, monkeypatch) -> None:
    """P0-2 Level 1 (time-masked preread) and Level 2 (transpose_spool) match tile mode bit-for-bit."""
    sst_da, sic_da = _make_synthetic_grid(start="2001-01-01", end="2005-12-31", n_lat=8, n_lon=6)
    sst_path = tmp_path / "sst_fullframe.nc"
    sic_path = tmp_path / "sic_uint8.nc"

    # Write compressed [1, lat, lon] NetCDF4 (classic OISST full-frame layout)
    ds_sst = xr.Dataset({"sst": sst_da})
    ds_sst.to_netcdf(
        sst_path,
        encoding={"sst": {"zlib": True, "complevel": 1, "chunksizes": (1, 8, 6)}},
    )
    ds_sic = xr.Dataset({"sic": sic_da})
    ds_sic["sic"].encoding = {"dtype": "uint8", "_FillValue": 255}
    ds_sic.to_netcdf(
        sic_path,
        encoding={"sic": {"dtype": "uint8", "_FillValue": 255, "zlib": True, "complevel": 1, "chunksizes": (1, 8, 6)}},
    )

    # Force 4 tiles (2 lat rows = 12 pixels per tile)
    monkeypatch.setattr("marine_extremes.api.estimate_max_tile_pixels", lambda *a, **k: 12)

    with xr.open_dataset(sst_path) as d_sst, xr.open_dataset(sic_path, mask_and_scale=False) as d_sic:
        sst_file = d_sst["sst"]
        sic_file = d_sic["sic"]
        lazy_mask = mx.build_mask(
            data=sst_file,
            valid_range=(-9.0, 60.0),
            aux=sic_file,
            aux_max=15,
            aux_inclusive="left",
            aux_na_value=255,
            aux_nan_as_valid=True,
        )
        assert isinstance(lazy_mask, mx.LazyMask)

        # Reference: io_strategy="tile"
        with mx.detect(
            sst_file,
            event="both",
            baseline=("2001-01-01", "2004-12-31"),
            mask=lazy_mask,
            return_valid_count=True,
            io_strategy="tile",
        ) as r_tile:
            df_tile = r_tile.events.to_pandas()
            clim_tile = r_tile.clim.values.copy()
            hi_tile = r_tile.thresh_high.values.copy()
            lo_tile = r_tile.thresh_low.values.copy()
            nv_tile = r_tile.n_valid.values.copy()
            assert r_tile.metadata["timing_breakdown"]["io_strategy"] == "tile"

        # Level 1: explicit & auto time-masked sequential preread on user-opened xr.open_dataset(path)["sst"]
        with mx.detect(
            sst_file,
            event="both",
            baseline=("2001-01-01", "2004-12-31"),
            mask=lazy_mask,
            return_valid_count=True,
            io_strategy="auto",
            memory_limit="256MB",
        ) as r_auto_pre:
            assert r_auto_pre.metadata["timing_breakdown"]["io_strategy"] == "preread"
            pd.testing.assert_frame_equal(r_auto_pre.events.to_pandas(), df_tile)
            np.testing.assert_array_equal(r_auto_pre.clim.values, clim_tile)
            np.testing.assert_array_equal(r_auto_pre.thresh_high.values, hi_tile)
            np.testing.assert_array_equal(r_auto_pre.thresh_low.values, lo_tile)
            np.testing.assert_array_equal(r_auto_pre.n_valid.values, nv_tile)

        # Level 2: explicit transpose_spool with custom spool_dir
        custom_spool = tmp_path / "spool_here"
        with mx.detect(
            sst_file,
            event="both",
            baseline=("2001-01-01", "2004-12-31"),
            mask=lazy_mask,
            return_valid_count=True,
            io_strategy="transpose_spool",
            spool_dir=custom_spool,
        ) as r_spool:
            assert r_spool.metadata["timing_breakdown"]["io_strategy"] == "transpose_spool"
            pd.testing.assert_frame_equal(r_spool.events.to_pandas(), df_tile)
            np.testing.assert_array_equal(r_spool.clim.values, clim_tile)
            np.testing.assert_array_equal(r_spool.thresh_high.values, hi_tile)
            np.testing.assert_array_equal(r_spool.thresh_low.values, lo_tile)
            np.testing.assert_array_equal(r_spool.n_valid.values, nv_tile)
        # Temp .mx_spool_* directory must be completely cleaned up!
        assert list(custom_spool.glob(".mx_spool_*")) == []

        # Level 2 auto-trigger: memory_limit smaller than 2x arr_mem_bytes so Level 1 doesn't fit -> auto selects transpose_spool!
        arr_bytes = int(sst_file.size) * 4
        with mx.detect(
            sst_file,
            event="both",
            baseline=("2001-01-01", "2004-12-31"),
            mask=lazy_mask,
            return_valid_count=True,
            io_strategy="auto",
            memory_limit=int(arr_bytes * 1.5),
            spool_dir=custom_spool,
        ) as r_auto_spool:
            assert r_auto_spool.metadata["timing_breakdown"]["io_strategy"] == "transpose_spool"
            pd.testing.assert_frame_equal(r_auto_spool.events.to_pandas(), df_tile)
            np.testing.assert_array_equal(r_auto_spool.n_valid.values, nv_tile)
        assert list(custom_spool.glob(".mx_spool_*")) == []

        # Disk-space pre-flight: auto warns & falls back to tile; explicit transpose_spool raises OSError
        Usage = namedtuple("usage", ["total", "used", "free"])
        monkeypatch.setattr(shutil, "disk_usage", lambda _p: Usage(1000, 999, 1))
        with pytest.warns(UserWarning, match="falling back to io_strategy='tile'"):
            with mx.detect(
                sst_file,
                event="both",
                baseline=("2001-01-01", "2004-12-31"),
                mask=lazy_mask,
                io_strategy="auto",
                memory_limit=int(arr_bytes * 1.5),
                spool_dir=custom_spool,
            ) as r_fb:
                assert r_fb.metadata["timing_breakdown"]["io_strategy"] == "tile"
                pd.testing.assert_frame_equal(r_fb.events.to_pandas(), df_tile)

        with pytest.raises(OSError, match="Insufficient free disk space"):
            mx.detect(
                sst_file,
                event="high",
                mask=lazy_mask,
                io_strategy="transpose_spool",
                spool_dir=custom_spool,
            )

        # Explicit preread exceeding 85% of memory_limit raises MemoryError
        with pytest.raises(MemoryError, match="io_strategy='preread'"):
            mx.detect(
                sst_file,
                event="high",
                io_strategy="preread",
                memory_limit=int(arr_bytes * 0.5),
            )


def test_transpose_spool_cleans_up_on_crash_and_works_via_config(tmp_path: Path, monkeypatch) -> None:
    """Spool dir is removed even if tile execution raises; config.yaml wires all v0.1.15 params."""
    sst_da, _ = _make_synthetic_grid(start="2001-01-01", end="2003-12-31", n_lat=6, n_lon=4)
    sst_path = tmp_path / "sst.nc"
    xr.Dataset({"sst": sst_da}).to_netcdf(sst_path)

    # 1. Crash cleanup check
    spool_root = tmp_path / "crash_spool"
    import marine_extremes.baselines as bl_mod

    orig_run_tile = bl_mod._PreparedFixed.run_tile

    def boom(self, tile):
        raise RuntimeError("simulated mid-run failure")

    monkeypatch.setattr(bl_mod._PreparedFixed, "run_tile", boom)
    with pytest.raises(RuntimeError, match="simulated mid-run failure"):
        mx.detect(sst_path, var="sst", io_strategy="transpose_spool", spool_dir=spool_root)
    assert list(spool_root.glob(".mx_spool_*")) == []
    monkeypatch.setattr(bl_mod._PreparedFixed, "run_tile", orig_run_tile)

    # 2. run_from_config end-to-end with clim_out, return_valid_count, progress, io_strategy, spool_dir
    cfg = {
        "data": str(sst_path),
        "var": "sst",
        "out": str(tmp_path / "events.parquet"),
        "clim_out": str(tmp_path / "clim.nc"),
        "return_valid_count": True,
        "progress": True,
        "io_strategy": "transpose_spool",
        "spool_dir": str(spool_root),
        "event": "both",
        "baseline": {"kind": "fixed"},
    }
    cfg_path = tmp_path / "run.yaml"
    cfg_path.write_text(yaml.dump(cfg))
    with mx.run_from_config(cfg_path) as res:
        assert res.metadata["timing_breakdown"]["io_strategy"] == "transpose_spool"
        assert (tmp_path / "events.parquet").exists()
        assert (tmp_path / "clim.nc").exists()
    with xr.open_dataset(tmp_path / "clim.nc") as ds_c:
        assert "seas" in ds_c and "n_valid" in ds_c and ds_c["n_valid"].dtype == np.int32
    assert list(spool_root.glob(".mx_spool_*")) == []


def test_review_regressions_v0115_spool_close_zarr_transpose_1d_and_clim_data_guard(tmp_path: Path, monkeypatch) -> None:
    """Regression tests for independent review findings 1-7."""
    from marine_extremes.streaming import (
        TileSpoolStore,
        detect_compressed_fullframe_netcdf,
        estimate_max_tile_pixels,
        iter_spatial_tiles,
        open_data_input,
    )

    sst_da, _ = _make_synthetic_grid(start="2001-01-01", end="2003-12-31", n_lat=6, n_lon=4)
    hist_nc = tmp_path / "hist.nc"
    fut_nc = tmp_path / "fut.nc"
    xr.Dataset({"sst": sst_da}).to_netcdf(
        hist_nc, encoding={"sst": {"zlib": True, "complevel": 1, "chunksizes": (1, 6, 4)}}
    )
    xr.Dataset({"sst": sst_da}).to_netcdf(fut_nc)

    # Finding 2: clim_out / out must not overwrite baseline.clim_data
    with pytest.raises(ValueError, match="overlaps input dataset"):
        mx.detect(fut_nc, var="sst", baseline=mx.FixedBaseline(clim_data=hist_nc), clim_out=hist_nc)
    with pytest.raises(ValueError, match="overlaps input dataset"):
        mx.detect(fut_nc, var="sst", baseline=mx.FixedBaseline(clim_data=hist_nc), out=hist_nc)

    # Finding 3: detect_compressed_fullframe_netcdf on Zarr, transposed NetCDF4, and spatially chunked Zarr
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

    # Finding 4 & 7: return_clim=False + return_valid_count=True roundtrip + budget accounting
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

    nv_only_nc = tmp_path / "nv_only.nc"
    with mx.detect(sst_da, return_clim=False, return_valid_count=True, out=nv_only_nc) as r_nv:
        assert r_nv.clim is None
        assert r_nv.n_valid is not None and r_nv.n_valid.dtype == np.int32
        saved_z = r_nv.save(tmp_path / "nv_only.zarr")
    with mx.open(saved_z) as r_nv2:
        assert r_nv2.clim is None
        assert r_nv2.n_valid is not None and r_nv2.n_valid.dtype == np.int32

    # Finding 7: 1D station clim_out (.nc & .zarr)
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

    # Finding 7: >128 tiles in TileSpoolStore (keep_open=False path)
    grid_140 = xr.DataArray(
        np.random.default_rng(7).normal(20.0, 0.5, size=(120, 140, 2)).astype(np.float32),
        dims=("time", "lat", "lon"),
        coords={"time": pd.date_range("2001-01-01", periods=120, freq="D"), "lat": np.arange(140), "lon": [0.0, 1.0]},
        name="sst",
    )
    monkeypatch.setattr("marine_extremes.api.estimate_max_tile_pixels", lambda *a, **k: 2)
    spool_many = tmp_path / "spool_many"
    with mx.detect(grid_140, event="high", io_strategy="transpose_spool", spool_dir=spool_many) as r_many:
        assert r_many.metadata["timing_breakdown"]["n_tiles"] == 140
    assert list(spool_many.glob(".mx_spool_*")) == []
    monkeypatch.undo()

    # Finding 1: flush/close OSError inside TileSpoolStore.__init__ cleans up .mx_spool_* dir
    spool_fail = tmp_path / "spool_fail"
    opened = open_data_input(sst_da)
    tiles = list(iter_spatial_tiles(opened.spatial_dims, opened.spatial_shape, 12))
    orig_open = open

    class _FailCloseFile:
        def __init__(self, real_fh):
            self._fh = real_fh
            self._failed = False

        def write(self, data):
            return self._fh.write(data)

        def close(self):
            self._fh.close()
            if not self._failed:
                self._failed = True
                raise OSError("simulated ENOSPC on close")

    def _patched_open(file, mode="r", *a, **k):
        fh = orig_open(file, mode, *a, **k)
        if mode == "wb" and ".mx_spool_" in str(file):
            return _FailCloseFile(fh)
        return fh

    monkeypatch.setattr("builtins.open", _patched_open)
    try:
        with pytest.raises(OSError, match="simulated ENOSPC on close"):
            TileSpoolStore(opened, tiles, np.dtype(np.float32), 64 * 1024**2, spool_fail)
    finally:
        monkeypatch.undo()
        opened.close()
    assert list(spool_fail.glob(".mx_spool_*")) == []


def test_review_round2_mask_overwrite_mcp_clim_out_formats_and_config_squeeze(tmp_path: Path) -> None:
    """Regression tests for round-2 review items 1, 4, 5, 7, 8, and 9."""
    import json
    import netCDF4

    from marine_extremes import mcp_server
    from marine_extremes.streaming import detect_compressed_fullframe_netcdf

    sst_da, sic_da = _make_synthetic_grid(start="2001-01-01", end="2003-12-31", n_lat=8, n_lon=6)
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

    # Item 1: mask source-file overwrite guard (Python API LazyMask & raw file-backed DataArray + run_from_config)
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

    # Item 4: LazyMask.materialize_pixel_mask compressed full-frame single-pass matches tile-loop exact result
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

    # Item 5: detect_compressed_fullframe_netcdf fallback without preferred_chunks on transposed array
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

    # Item 7: event="low", clim_dtype="float32", and 1D DetrendedBaseline clim_out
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

    # Item 7: .mat (v73 and detectc) & .npz with return_clim=False, return_valid_count=True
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

    # Item 7: MCP detect_extremes(..., clim_out=..., return_valid_count=True, io_strategy="preread")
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

    # Item 8: _NetCDFWriter serializes dict root attrs (timing_breakdown) as valid JSON
    nc_json = tmp_path / "json_attrs.nc"
    with mx.detect(sst_da, event="high", out=nc_json):
        pass
    with netCDF4.Dataset(nc_json, "r") as ncf:
        tb_parsed = json.loads(ncf.getncattr("timing_breakdown"))
        assert isinstance(tb_parsed, dict) and "n_tiles" in tb_parsed

    # Item 9: config.py:_parse_mask forwards squeeze_singleton & time_dim for aux_file with zlev=1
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


def test_zarr_json_attrs_parquet_optimization_and_events_dtype(tmp_path: Path, monkeypatch) -> None:
    """Verify Zarr JSON dict attrs, Parquet BYTE_STREAM_SPLIT/row-group coalescing, and events_dtype='float32'."""
    import json

    import pyarrow as pa
    import pyarrow.parquet as pq
    import zarr

    sst_da, _ = _make_synthetic_grid(start="2001-01-01", end="2004-12-31", n_lat=6, n_lon=4, seed=41)

    # 1. Zarr writer serializes dict attrs (timing_breakdown) as valid JSON
    z_out = tmp_path / "json_attrs.zarr"
    with mx.detect(sst_da, event="both", out=z_out):
        pass
    grp = zarr.open_group(str(z_out), mode="r")
    tb = json.loads(grp.attrs["timing_breakdown"])
    assert isinstance(tb, dict) and "n_tiles" in tb

    # 2. Parquet coalesces multiple small tiles into a single row group + uses BYTE_STREAM_SPLIT on floats
    monkeypatch.setattr("marine_extremes.api.estimate_max_tile_pixels", lambda *a, **k: 4)
    pq_f64 = tmp_path / "ev_f64.parquet"
    pq_f32 = tmp_path / "ev_f32.parquet"
    with mx.detect(sst_da, event="both", out=pq_f64, events_dtype="float64") as r64:
        df64 = r64.events.to_pandas()
        assert r64.metadata["events_dtype"] == "float64"
    with mx.detect(sst_da, event="both", out=pq_f32, events_dtype="float32") as r32:
        df32 = r32.events.to_pandas()
        assert r32.metadata["events_dtype"] == "float32"
    monkeypatch.undo()

    pf64 = pq.ParquetFile(pq_f64)
    pf32 = pq.ParquetFile(pq_f32)
    assert pf64.num_row_groups == 1
    assert pf32.num_row_groups == 1
    assert pf32.schema_arrow.field("int_max").type == pa.float32()
    assert pf64.schema_arrow.field("int_max").type == pa.float64()
    int_col_idx = pf32.schema_arrow.get_field_index("int_max")
    assert "BYTE_STREAM_SPLIT" in pf32.metadata.row_group(0).column(int_col_idx).encodings
    assert len(df32) == len(df64) and len(df32) > 0
    np.testing.assert_allclose(df32["int_max"].to_numpy(), df64["int_max"].to_numpy(), rtol=1e-6, atol=1e-6)

    # 3. Zero-event Parquet still respects events_dtype='float32'
    all_nan = xr.full_like(sst_da, np.nan)
    pq_empty = tmp_path / "empty_f32.parquet"
    with mx.detect(all_nan, event="high", out=pq_empty, events_dtype="float32"):
        pass
    assert pq.ParquetFile(pq_empty).schema_arrow.field("int_max").type == pa.float32()


def test_estimate_max_tile_pixels_union_budget() -> None:
    """Shared union input time yields larger tile budgets than separate clim+det loads."""
    from marine_extremes.streaming import estimate_max_tile_pixels

    t_separate = estimate_max_tile_pixels(
        8 * 1024**3, 10957, 16071,
        return_clim=False, return_intensity_ts=False,
        return_daily_category_ts=False, return_event_category_ts=False,
        input_itemsize=4,
    )
    t_union = estimate_max_tile_pixels(
        8 * 1024**3, 10957, 16071,
        return_clim=False, return_intensity_ts=False,
        return_daily_category_ts=False, return_event_category_ts=False,
        input_itemsize=4, n_input_time=16071,
    )
    t_moving = estimate_max_tile_pixels(
        8 * 1024**3, 16071, 16071,
        return_clim=False, return_intensity_ts=False,
        return_daily_category_ts=False, return_event_category_ts=False,
        input_itemsize=4, n_input_time=16071,
    )
    assert t_union > t_separate
    assert t_moving > t_union


def test_align_time_date_dim_rename_tod_and_float32_coords(tmp_path: Path) -> None:
    """align_time='date' handles valid_time vs time, 12:00 vs 00:00, and float32/float64 coords safely."""
    sst_base, _ = _make_synthetic_grid(start="2001-01-01", end="2004-12-31", n_lat=4, n_lon=4, seed=51)
    times_12 = sst_base.coords["time"].values + np.timedelta64(12, "h")
    sst = xr.DataArray(
        sst_base.values,
        dims=("valid_time", "lat", "lon"),
        coords={
            "valid_time": times_12,
            "lat": sst_base.coords["lat"].values.astype(np.float64),
            "lon": sst_base.coords["lon"].values.astype(np.float64),
        },
        name="sst",
    )
    sic_vals = np.zeros(sst.shape, dtype=np.uint8)
    sic_vals[:, 2, 1] = 50  # mask active ocean pixel (2, 1) -> flat index 9
    sic = xr.DataArray(
        sic_vals,
        dims=("time", "lat", "lon"),
        coords={
            "time": sst_base.coords["time"].values,  # 00:00 vs 12:00
            "lat": (sst_base.coords["lat"].values + 1e-7).astype(np.float32),
            "lon": (sst_base.coords["lon"].values - 1e-7).astype(np.float32),
        },
        name="sic",
    )
    ocean = xr.DataArray(
        np.ones((4, 4), dtype=bool),
        dims=("lat", "lon"),
        coords={"lat": sic.coords["lat"], "lon": sic.coords["lon"]},
    )

    sst_nc = tmp_path / "era5_like.nc"
    sic_nc = tmp_path / "sic_like.nc"
    xr.Dataset({"sst": sst}).to_netcdf(sst_nc)
    xr.Dataset({"sic": sic}).to_netcdf(sic_nc, encoding={"sic": {"dtype": "uint8", "_FillValue": 255}})

    with xr.open_dataset(sst_nc) as ds_s, xr.open_dataset(sic_nc, mask_and_scale=False) as ds_i:
        # Default exact mode rejects float32/float64 coord mismatch and dim/time mismatch
        m_exact = mx.build_mask(mask=ocean, aux=ds_i["sic"], aux_max=15, aux_nan_as_valid=True)
        with pytest.raises(ValueError, match="coordinate mismatch"):
            mx.detect(ds_s["sst"], mask=m_exact)
        m_exact_time = mx.build_mask(aux=ds_i["sic"], aux_max=15, aux_nan_as_valid=True)
        with pytest.raises(ValueError, match="unexpected dims"):
            mx.detect(ds_s["sst"], mask=m_exact_time)

        # align_time='date' resolves dim name, 12:00 vs 00:00, and float32 lat/lon
        m_date = mx.build_mask(
            data=ds_s["sst"],
            mask=ocean,
            aux=ds_i["sic"],
            aux_max=15,
            aux_inclusive="left",
            aux_na_value=255,
            aux_nan_as_valid=True,
            valid_range=(-9.0, 60.0),
            align_time="date",
        )
        with mx.detect(ds_s["sst"], event="both", mask=m_date, align_time="date") as r_date:
            assert r_date.events is not None
            df_d = r_date.events.to_pandas()
            assert len(df_d) > 0
            assert 9 not in set(df_d["pixel_idx"].tolist())

        # Real calendar date shift still fails explicitly
        sic_shifted = ds_i["sic"].assign_coords(time=ds_i["sic"].coords["time"].values + np.timedelta64(1, "D"))
        m_bad = mx.build_mask(aux=sic_shifted, aux_max=15, aux_nan_as_valid=True, align_time="date")
        with pytest.raises(ValueError, match="calendar date mismatch"):
            mx.detect(ds_s["sst"], mask=m_bad, align_time="date")


def test_open_spool_reused_across_fixed_and_moving_baselines(tmp_path: Path, monkeypatch) -> None:
    """mx.open_spool reads once and serves both FixedBaseline and MovingBaseline with arbitrary tile sizes."""
    sst_da, _ = _make_synthetic_grid(start="2001-01-01", end="2005-12-31", n_lat=6, n_lon=4, seed=61)
    sic_vals = np.zeros(sst_da.shape, dtype=np.uint8)
    sic_vals[:, 0, :] = 80
    sic_da = xr.DataArray(sic_vals, dims=sst_da.dims, coords=sst_da.coords, name="sic")

    sst_nc = tmp_path / "sst_spool.nc"
    sic_nc = tmp_path / "sic_spool.nc"
    xr.Dataset({"sst": sst_da}).to_netcdf(sst_nc, encoding={"sst": {"zlib": True, "complevel": 2}})
    xr.Dataset({"sic": sic_da}).to_netcdf(sic_nc, encoding={"sic": {"dtype": "uint8", "_FillValue": 255}})

    with xr.open_dataset(sst_nc) as ds_s, xr.open_dataset(sic_nc, mask_and_scale=False) as ds_i:
        mask = mx.build_mask(
            data=ds_s["sst"],
            aux=ds_i["sic"],
            aux_max=15,
            aux_inclusive="left",
            aux_na_value=255,
            aux_nan_as_valid=True,
            valid_range=(-9.0, 60.0),
        )
        b_fixed = mx.FixedBaseline(start="2001-01-01", end="2004-12-31")
        b_mov = mx.MovingBaseline(window_years=3, center=True, boundary="clamp")

        with mx.detect(ds_s["sst"], event="both", baseline=b_fixed, mask=mask, working_dtype="float32") as ref_f:
            df_ref_f = ref_f.events.to_pandas()
        with mx.detect(ds_s["sst"], event="both", baseline=b_mov, mask=mask, working_dtype="float32") as ref_m:
            df_ref_m = ref_m.events.to_pandas()

        spool_root = tmp_path / "shared_spool"
        # Write spool with strip size 8, then read back with different tile sizes (5 and 10)
        monkeypatch.setattr("marine_extremes.api.estimate_max_tile_pixels", lambda *a, **k: 8)
        with mx.open_spool(
            ds_s["sst"], mask=mask, working_dtype="float32", spool_dir=spool_root
        ) as sp:
            assert not sp.closed
            assert len(list(spool_root.glob(".mx_spool_*"))) == 1

            # Passing mask/region again on SpoolHandle fails explicitly
            with pytest.raises(ValueError, match="already a SpoolHandle"):
                mx.detect(sp, mask=mask)
            with pytest.raises(ValueError, match="already a SpoolHandle"):
                mx.detect(sp, region={"lat": [-2.0, 2.0]})

            monkeypatch.setattr("marine_extremes.api.estimate_max_tile_pixels", lambda *a, **k: 5)
            clim_nc = tmp_path / "sp_clim.nc"
            with mx.detect(
                sp, event="both", baseline=b_fixed, working_dtype="float32",
                clim_out=clim_nc, return_valid_count=True, out=tmp_path / "sp_raw.parquet",
            ) as r_f:
                assert r_f.metadata["timing_breakdown"]["io_strategy"] == "transpose_spool"
                df_sp_f = r_f.events.to_pandas()

            monkeypatch.setattr("marine_extremes.api.estimate_max_tile_pixels", lambda *a, **k: 10)
            with mx.detect(
                sp, event="both", baseline=b_mov, working_dtype="float32",
                out=tmp_path / "sp_mov.parquet",
            ) as r_m:
                assert r_m.metadata["timing_breakdown"]["io_strategy"] == "transpose_spool"
                df_sp_m = r_m.events.to_pandas()

            # Spool stays alive until context exit
            assert len(list(spool_root.glob(".mx_spool_*"))) == 1

        monkeypatch.undo()
        assert sp.closed
        assert list(spool_root.glob(".mx_spool_*")) == []

        with pytest.raises(RuntimeError, match="already been closed"):
            mx.detect(sp)

        pd.testing.assert_frame_equal(df_sp_f, df_ref_f)
        pd.testing.assert_frame_equal(df_sp_m, df_ref_m)
        with xr.open_dataset(clim_nc) as ds_c:
            assert "seas" in ds_c and "n_valid" in ds_c


def test_review_round3_spool_clim_moving_ext_overwrite_gc_and_mcp(tmp_path: Path) -> None:
    """Regression coverage for P0-P3 review fixes on SpoolHandle, compute_climatology, MovingBaseline, and MCP."""
    import gc

    import pyarrow as pa
    import pyarrow.parquet as pq

    from marine_extremes.mcp_server import detect_extremes

    sst_da, _ = _make_synthetic_grid(start="2001-01-01", end="2005-12-31", n_lat=6, n_lon=4, seed=71)
    sic_vals = np.zeros(sst_da.shape, dtype=np.uint8)
    sic_vals[:, 2, 1] = 80
    sic_da = xr.DataArray(sic_vals, dims=sst_da.dims, coords=sst_da.coords, name="sic")

    sst_nc = tmp_path / "sst_r3.nc"
    sic_nc = tmp_path / "sic_r3.nc"
    xr.Dataset({"sst": sst_da}).to_netcdf(sst_nc)
    xr.Dataset({"sic": sic_da}).to_netcdf(sic_nc, encoding={"sic": {"dtype": "uint8", "_FillValue": 255}})

    with xr.open_dataset(sst_nc) as ds_s, xr.open_dataset(sic_nc, mask_and_scale=False) as ds_i:
        mask = mx.build_mask(
            data=ds_s["sst"],
            aux=ds_i["sic"],
            aux_max=15,
            aux_inclusive="left",
            aux_na_value=255,
            aux_nan_as_valid=True,
            valid_range=(-9.0, 60.0),
        )
        b_fixed = mx.FixedBaseline(start="2001-01-01", end="2004-12-31")
        b_mov = mx.MovingBaseline(window_years=3, center=True, boundary="clamp")

        ref_clim_f = mx.compute_climatology(
            ds_s["sst"], baseline=b_fixed, mask=mask, working_dtype="float32", return_valid_count=True
        )
        ref_clim_m = mx.compute_climatology(
            ds_s["sst"], baseline=b_mov, mask=mask, working_dtype="float32", return_valid_count=True
        )
        with mx.detect(
            ds_s["sst"], event="both", baseline=b_mov, mask=mask, working_dtype="float32"
        ) as ref_mov_det:
            df_ref_mov = ref_mov_det.events.to_pandas()

        spool_root = tmp_path / "r3_spool"
        with mx.open_spool(ds_s["sst"], mask=mask, working_dtype="float32", spool_dir=spool_root) as sp:
            # P0 #1: compute_climatology(sp) reads spool data (not all-zeros placeholder)
            sp_clim_f = mx.compute_climatology(
                sp, baseline=b_fixed, working_dtype="float32", return_valid_count=True
            )
            sp_clim_m = mx.compute_climatology(
                sp, baseline=b_mov, working_dtype="float32", return_valid_count=True
            )
            np.testing.assert_allclose(sp_clim_f["seas"].values, ref_clim_f["seas"].values, equal_nan=True)
            np.testing.assert_array_equal(sp_clim_f["n_valid"].values, ref_clim_f["n_valid"].values)
            np.testing.assert_allclose(sp_clim_m["seas"].values, ref_clim_m["seas"].values, equal_nan=True)
            np.testing.assert_array_equal(sp_clim_m["n_valid"].values, ref_clim_m["n_valid"].values)

            # P0 #2: MovingBaseline(clim_data=sp) reads external spool data
            b_mov_ext = mx.MovingBaseline(window_years=3, center=True, boundary="clamp", clim_data=sp)
            with mx.detect(
                ds_s["sst"], event="both", baseline=b_mov_ext, mask=mask, working_dtype="float32"
            ) as r_mov_ext:
                pd.testing.assert_frame_equal(r_mov_ext.events.to_pandas(), df_ref_mov)

            # P1 #4: SpoolHandle retains source_paths so overwrite guard blocks original input files
            with pytest.raises(ValueError, match="overlaps input dataset"):
                mx.detect(sp, out=sst_nc)
            with pytest.raises(ValueError, match="overlaps input dataset"):
                mx.detect(sp, clim_out=sst_nc)
            with pytest.raises(ValueError, match="overlaps input dataset"):
                mx.detect(sp, out=sic_nc)

        # P2 #5: SpoolHandle GC finalizer cleans up directory when user forgets close()
        gc_root = tmp_path / "gc_spool"
        sp_leaked = mx.open_spool(ds_s["sst"], mask=mask, working_dtype="float32", spool_dir=gc_root)
        assert len(list(gc_root.glob(".mx_spool_*"))) == 1
        del sp_leaked
        gc.collect()
        assert list(gc_root.glob(".mx_spool_*")) == []

    # P2 #7: MCP detect_extremes exposes events_dtype='float32'
    mcp_pq = tmp_path / "mcp_f32.parquet"
    mcp_res = detect_extremes(
        str(sst_nc), var="sst", event="both", out=str(mcp_pq), events_dtype="float32"
    )
    assert mcp_res["metadata"]["events_dtype"] == "float32"
    assert pq.ParquetFile(mcp_pq).schema_arrow.field("int_max").type == pa.float32()




