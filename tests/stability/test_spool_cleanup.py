from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import xarray as xr
import yaml

import marine_extremes as mx
from marine_extremes.spool import TileSpoolStore
from marine_extremes.streaming import iter_spatial_tiles
from tests.support.synthetic import make_sst_sic_grid


def test_transpose_spool_cleans_up_on_crash_and_works_via_config(tmp_path: Path, monkeypatch) -> None:
    """Spool dir is removed even if tile execution raises; config.yaml wires all v0.1.15 params."""
    sst_da, _ = make_sst_sic_grid(start="2001-01-01", end="2003-12-31", n_lat=6, n_lon=4)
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
    cfg.pop("spool_dir")
    cfg["cache_dir"] = str(tmp_path / "cache")
    cfg_path.write_text(yaml.dump(cfg))
    for expected in (False, True):
        with mx.run_from_config(cfg_path) as res:
            assert res.metadata["cache_hit"] is expected
    with xr.open_dataset(tmp_path / "clim.nc") as ds_c:
        assert "seas" in ds_c and "n_valid" in ds_c and ds_c["n_valid"].dtype == np.int32
    assert list(spool_root.glob(".mx_spool_*")) == []


def test_masked_spool_reuse_source_protection_and_finalizer(tmp_path: Path) -> None:
    import gc


    sst_da, _ = make_sst_sic_grid(start="2001-01-01", end="2005-12-31", n_lat=6, n_lon=4, seed=71)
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


def test_many_tiles_release_spool_files(tmp_path, monkeypatch):
    # >128 tiles in TileSpoolStore (keep_open=False path)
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


def test_failed_finish_removes_partial_spool(tmp_path, monkeypatch):
    from marine_extremes.streaming import open_data_input
    sst_da, _ = make_sst_sic_grid(start="2001-01-01", end="2003-12-31", n_lat=6, n_lon=4)
    # flush/finish OSError inside TileSpoolStore.__init__ cleans up .mx_spool_* dir
    from marine_extremes import _core as core_mod

    spool_fail = tmp_path / "spool_fail"
    opened = open_data_input(sst_da)
    tiles = list(iter_spatial_tiles(opened.spatial_dims, opened.spatial_shape, 12))
    orig_writer_cls = core_mod.SpoolWriter

    class _FailFinishWriter:
        def __init__(self, *a, **k):
            self._inner = orig_writer_cls(*a, **k)

        def submit_batch(self, batch):
            self._inner.submit_batch(batch)

        def finish(self):
            self._inner.finish()
            raise OSError("simulated ENOSPC on finish")

    monkeypatch.setattr(core_mod, "SpoolWriter", _FailFinishWriter)
    try:
        with pytest.raises(OSError, match="simulated ENOSPC on finish"):
            TileSpoolStore(opened, tiles, np.dtype(np.float32), 64 * 1024**2, spool_fail)
    finally:
        monkeypatch.undo()
        opened.close()
    assert list(spool_fail.glob(".mx_spool_*")) == []
