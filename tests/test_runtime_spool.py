"""Tests for memory budget auto-detection, mount/FS probing, TileSpoolStore, and SpoolHandle."""

from __future__ import annotations

import builtins
import json
import os
import shutil
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd
import pytest
import xarray as xr
import yaml
import zarr

import marine_extremes as mx
from marine_extremes import api, config, runtime, spool, spool_cache, streaming
from marine_extremes import api as api_mod
from marine_extremes import runtime as _r01g03release_runtime
from marine_extremes import runtime as _r1coreruntimeconfigfixes_runtime
from marine_extremes import runtime as _r2coreruntimegeofixes_runtime
from marine_extremes import runtime as _rc2iogeo_runtime
from marine_extremes import runtime as runtime_mod
from marine_extremes import spool as _rc2iogeo_spool
from marine_extremes import streaming as _r2coreruntimegeofixes_streaming
from marine_extremes import streaming as streaming_mod
from marine_extremes.io import common
from marine_extremes.io.zarr import _ZarrWriter
from marine_extremes.spool import TileSpoolStore
from marine_extremes.spool_cache import _files
from marine_extremes.streaming import SpatialTile, estimate_max_tile_pixels, iter_spatial_tiles
from synthetic_data import make_grid as _make_grid
from synthetic_data import make_grid_da
from synthetic_data import make_sst_sic_grid as _make_sst_sic_grid


def test_memory_limit_auto(monkeypatch):
    from marine_extremes.runtime import parse_memory_limit

    assert parse_memory_limit("auto") > 0
    # Compare spellings against one fixed budget, independent of other processes.
    monkeypatch.setattr(runtime_mod, "_memory_limits", lambda: (2**30, None, None, None))
    assert parse_memory_limit("AUTO") == parse_memory_limit("auto") == int(0.8 * 2**30)
    assert parse_memory_limit("4GB") == 4 * 1000**3
    with pytest.raises(ValueError):
        parse_memory_limit("automatic")


def test_memory_limit_auto_meminfo_and_floor(monkeypatch, tmp_path):
    import builtins

    from marine_extremes import runtime

    meminfo = tmp_path / "meminfo"
    meminfo.write_text("MemTotal:       32000000 kB\nMemAvailable:   10000000 kB\n", encoding="ascii")
    real_open = builtins.open

    def fake_open(file, *args, **kwargs):
        if str(file) == "/proc/meminfo":
            return real_open(meminfo, *args, **kwargs)
        return real_open(file, *args, **kwargs)

    monkeypatch.setattr(builtins, "open", fake_open)
    monkeypatch.setattr(runtime.Path, "read_text", lambda self, **kw: (_ for _ in ()).throw(OSError()))
    assert runtime.parse_memory_limit("auto") == int(10_000_000 * 1024 * 0.8)

    meminfo.write_text("MemAvailable:   1000 kB\n", encoding="ascii")
    assert runtime.parse_memory_limit("auto") == 512 * 1024**2


def test_transpose_spool_cleans_up_on_crash_and_works_via_config(tmp_path: Path, monkeypatch) -> None:
    """Spool dir is removed even if tile execution raises; config.yaml wires all v0.1.15 params."""
    sst_da, _ = _make_sst_sic_grid(start="2001-01-01", end="2003-12-31", n_lat=6, n_lon=4)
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


def test_review_regressions_v0115_spool_close_zarr_transpose_1d_and_clim_data_guard(tmp_path: Path, monkeypatch) -> None:
    """Regression tests for independent review findings 1-7."""
    from marine_extremes.spool import TileSpoolStore
    from marine_extremes.streaming import (
        detect_compressed_fullframe_netcdf,
        estimate_max_tile_pixels,
        iter_spatial_tiles,
        open_data_input,
    )

    sst_da, _ = _make_sst_sic_grid(start="2001-01-01", end="2003-12-31", n_lat=6, n_lon=4)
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

    # Finding 1: flush/finish OSError inside TileSpoolStore.__init__ cleans up .mx_spool_* dir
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


def test_open_spool_reused_across_fixed_and_moving_baselines(tmp_path: Path, monkeypatch) -> None:
    """mx.open_spool reads once and serves both FixedBaseline and MovingBaseline with arbitrary tile sizes."""
    sst_da, _ = _make_sst_sic_grid(start="2001-01-01", end="2005-12-31", n_lat=6, n_lon=4, seed=61)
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


def test_open_spool_cache_key_includes_lazy_aux_mask_values(tmp_path: Path) -> None:
    """A cache created with one lazy auxiliary mask must not be reused for another."""
    from marine_extremes import FixedThreshold

    data = xr.DataArray(
        np.full((12, 4, 2), 3.0),
        dims=("time", "lat", "lon"),
        coords={"time": pd.date_range("2001-01-01", periods=12), "lat": np.arange(4.0), "lon": np.arange(2.0)},
        name="sst",
    )
    aux_path = tmp_path / "aux.nc"
    xr.Dataset({"qgood": xr.zeros_like(data), "qbad": xr.full_like(data, 10.0)}).to_netcdf(aux_path)
    cache_dir = tmp_path / "cache"

    counts = []
    cache_paths = []
    for field in ("qgood", "qbad"):
        with xr.open_dataset(aux_path) as ds:
            mask = mx.build_mask(aux=ds[field].rename("quality"), aux_max=5.0, aux_nan_as_valid=False)
            with mx.open_spool(data, mask=mask, cache_dir=cache_dir) as spool:
                cache_paths.append(spool.cache_path)
                with mx.detect(spool, baseline=FixedThreshold(threshold_high=2.0, climatology=0.0)) as result:
                    counts.append(len(result.events))

    assert counts[0] > 0
    assert counts[1] == 0
    assert cache_paths[0] != cache_paths[1]


def test_review_round3_spool_clim_moving_ext_overwrite_gc_and_mcp(tmp_path: Path) -> None:
    """Regression coverage for P0-P3 review fixes on SpoolHandle, compute_climatology, MovingBaseline, and MCP."""
    import gc

    import pyarrow as pa
    import pyarrow.parquet as pq

    from marine_extremes.mcp_server import detect_extremes

    sst_da, _ = _make_sst_sic_grid(start="2001-01-01", end="2005-12-31", n_lat=6, n_lon=4, seed=71)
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


def test_resolve_spool_root_prefers_local_temp_and_warns_on_network_fs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    local_tmp = tmp_path / "local_tmp"
    nfs_out_dir = tmp_path / "nfs_out"
    local_tmp.mkdir()
    nfs_out_dir.mkdir()
    nfs_out = nfs_out_dir / "events.parquet"

    monkeypatch.setattr(runtime_mod.tempfile, "gettempdir", lambda: str(local_tmp))

    def fake_is_net(p: Path) -> tuple[bool, str | None]:
        if str(p).startswith(str(nfs_out_dir)):
            return True, "nfs4"
        return False, "ext4"

    monkeypatch.setattr(runtime_mod, "is_network_filesystem", fake_is_net)
    monkeypatch.setattr(runtime_mod, "check_spool_disk_space", lambda p, n: (True, n, n * 10))

    # 1. Local temp with space wins over NFS out_path.parent
    root, is_net, fs = runtime_mod.resolve_spool_root(None, nfs_out, 1024)
    assert root == local_tmp
    assert is_net is False
    assert fs == "ext4"

    # 2. If local temp lacks space, falls back to out_path.parent and flags network FS
    monkeypatch.setattr(
        runtime_mod,
        "check_spool_disk_space",
        lambda p, n: (str(p).startswith(str(nfs_out_dir)), n, n * 10 if str(p).startswith(str(nfs_out_dir)) else 0),
    )
    root2, is_net2, fs2 = runtime_mod.resolve_spool_root(None, nfs_out, 1024)
    assert root2 == nfs_out_dir
    assert is_net2 is True
    assert fs2 == "nfs4"

    # 3. Explicit spool_dir on NFS is honored and emits UserWarning in open_spool
    da = _make_grid(n_years=2, n_lat=3, n_lon=4)
    with pytest.warns(UserWarning, match="network filesystem"):
        with mx.open_spool(da, spool_dir=nfs_out_dir) as sp:
            assert sp.n_bytes > 0


def test_open_spool_progress_and_prealloc_cross_strip_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    da = _make_grid(n_years=4, n_lat=8, n_lon=6)
    # Force many small strips in open_spool so detect() exercises multi-strip preallocated read_tile.
    monkeypatch.setattr(api_mod, "_OPEN_SPOOL_STRIP_MAX_BYTES", 32 * 1024)

    with mx.detect(
        da,
        event="both",
        baseline=mx.FixedBaseline(start="2001-01-01", end="2003-12-31"),
        compat="m_mhw",
        working_dtype="float32",
        return_valid_count=True,
    ) as ref:
        ref_df = ref.events.to_pandas()
        ref_seas = ref.clim.values.copy()
        ref_nv = ref.n_valid.values.copy()

    with mx.open_spool(da, working_dtype="float32", spool_dir=tmp_path, progress=True) as sp:
        assert sp.spool is not None
        assert len(sp.spool._strips) >= 4
        err = capsys.readouterr().err
        assert "[marine_extremes] spool " in err
        with mx.detect(
            sp,
            event="both",
            baseline=mx.FixedBaseline(start="2001-01-01", end="2003-12-31"),
            compat="m_mhw",
            working_dtype="float32",
            return_valid_count=True,
            progress=True,
        ) as got:
            pd.testing.assert_frame_equal(got.events.to_pandas(), ref_df)
            np.testing.assert_allclose(got.clim.values, ref_seas, equal_nan=True)
            np.testing.assert_array_equal(got.n_valid.values, ref_nv)
            tb = got.metadata["timing_breakdown"]
            assert "prep_sec" in tb and tb["prep_sec"] >= 0.0
            det_err = capsys.readouterr().err
            assert "prep=" in det_err


def test_filesystem_type_for_path_handles_stacked_overmounts_and_oserror(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mnt = tmp_path / "mnt" / "nas"
    sub = mnt / "sub"
    sub.mkdir(parents=True)
    mounts = tmp_path / "proc_mounts"
    mounts.write_text(
        f"rootfs / rootfs rw 0 0\n"
        f"/dev/sda1 / ext4 rw 0 0\n"
        f"systemd-1 {mnt} autofs rw 0 0\n"
        f"192.168.1.10:/export {mnt} nfs4 rw 0 0\n",
        encoding="utf-8",
    )
    assert runtime_mod.filesystem_type_for_path(sub, mounts_file=mounts) == "nfs4"
    assert runtime_mod.filesystem_type_for_path(tmp_path, mounts_file=mounts) == "ext4"

    # resolve_spool_root falls back cleanly when disk_usage raises OSError on temp dir.
    bad_tmp = tmp_path / "bad_tmp"
    good_out = tmp_path / "good_out"
    bad_tmp.mkdir()
    good_out.mkdir()
    monkeypatch.setattr(runtime_mod.tempfile, "gettempdir", lambda: str(bad_tmp))
    monkeypatch.setattr(runtime_mod, "is_network_filesystem", lambda p: (False, "ext4"))

    def flaky_disk_usage(p: Path, n: int) -> tuple[bool, int, int]:
        if str(p).startswith(str(bad_tmp)):
            raise PermissionError("inaccessible TMPDIR")
        return True, n, n * 10

    monkeypatch.setattr(runtime_mod, "check_spool_disk_space", flaky_disk_usage)
    root, is_net, fs = runtime_mod.resolve_spool_root(None, good_out / "ev.parquet", 1024)
    assert root == good_out
    assert is_net is False
    assert fs == "ext4"


def test_spool_fallocate_gate_keep_open_false_cache_and_edge_layouts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import os

    rng = np.random.default_rng(7)
    dates = pd.date_range("2000-01-01", "2004-12-31", freq="D")
    nt = len(dates)
    raw_3d = rng.normal(18.0, 2.5, (nt, 4, 4)).astype(np.float32)

    # 1. Local preallocation, size-dependent cache eviction and network filesystem fallback.
    if hasattr(os, "posix_fallocate"):
        from marine_extremes import _core as core_mod

        orig_writer_cls = core_mod.SpoolWriter
        seen_flags: list[tuple[bool, bool]] = []

        def spy_writer(*a, **k):
            seen_flags.append((bool(k.get("preallocate", False)), bool(k.get("advise_dontneed", False))))
            return orig_writer_cls(*a, **k)

        monkeypatch.setattr(core_mod, "SpoolWriter", spy_writer)
        da_small = xr.DataArray(raw_3d, dims=("time", "lat", "lon"), coords={"time": dates})

        monkeypatch.setattr(runtime_mod, "filesystem_type_for_path", lambda p: "ext4")
        with monkeypatch.context() as budget:
            for available in (raw_3d.nbytes * 3 // 2, raw_3d.nbytes * 3 // 2 - 1):
                budget.setattr(runtime_mod, "_auto_memory_bytes", lambda n=available: n)
                with mx.open_spool(da_small, memory_limit="16MB", working_dtype="float32", spool_dir=tmp_path):
                    pass
        assert seen_flags == [(True, False), (True, True)]

        seen_flags.clear()
        monkeypatch.setattr(runtime_mod, "filesystem_type_for_path", lambda p: "nfs4")
        with pytest.warns(UserWarning, match="network filesystem"):
            with mx.open_spool(da_small, working_dtype="float32", spool_dir=tmp_path):
                pass
        assert seen_flags == [(False, False)]
        monkeypatch.setattr(core_mod, "SpoolWriter", orig_writer_cls)
        monkeypatch.setattr(runtime_mod, "filesystem_type_for_path", lambda p: "ext4")

    # 2. keep_open=False path + sequential sub-tile strip cache hit (1 read per strip) + dtype/step fallbacks
    monkeypatch.setattr(api_mod, "_OPEN_SPOOL_STRIP_MAX_BYTES", 32 * 1024)
    monkeypatch.setattr(runtime_mod, "_max_open_spool_handles", lambda: 2)
    da_non0 = xr.DataArray(
        np.moveaxis(raw_3d, 0, -1).copy(),
        dims=("lat", "lon", "time"),
        coords={"lat": np.arange(4), "lon": np.arange(4), "time": dates},
    )
    orig_copy = da_non0.values.copy()
    mask_2d = xr.DataArray(np.ones((4, 4), dtype=bool), dims=("lat", "lon"))
    mask_2d[0, 0] = False

    with mx.open_spool(da_non0, mask=mask_2d, working_dtype="float32", spool_dir=tmp_path) as sp:
        assert sp.spool is not None and len(sp.spool._strips) >= 3
        # In-memory array must never be mutated by masking in _load_tile_2d
        np.testing.assert_array_equal(da_non0.values, orig_copy)

        # Sub-tile sequential reads inside first strip hit cache -> _read_strip called only once
        s0_start, s0_end, _ = sp.spool._strips[0]
        assert s0_end - s0_start >= 2
        mid = s0_start + (s0_end - s0_start) // 2
        read_calls = 0
        orig_read = sp.spool._read_strip

        def count_read(*a, **k):
            nonlocal read_calls
            read_calls += 1
            return orig_read(*a, **k)

        monkeypatch.setattr(sp.spool, "_read_strip", count_read)
        t1 = SpatialTile(isel_dict={}, flat_start=s0_start, flat_end=mid, tile_shape=(mid - s0_start,))
        t2 = SpatialTile(isel_dict={}, flat_start=mid, flat_end=s0_end, tile_shape=(s0_end - mid,))
        arr1 = sp.spool.read_tile(t1, None, dtype=np.float32)
        assert sp.spool._cached_strip is not None
        sp.spool.read_tile(t2, None, dtype=np.float32)
        assert sp.spool._cached_strip is None  # evicted once strip consumed
        assert read_calls == 1
        assert np.all(np.isnan(arr1[0]))  # masked pixel (0, 0)

        # dtype mismatch (float32 spool -> float64 read) & step!=1 time_slice fallback
        arr_f64 = sp.spool.read_tile(t1, slice(0, 20, 2), dtype=np.float64)
        assert arr_f64.dtype == np.float64 and arr_f64.shape == (mid - s0_start, 10)
        np.testing.assert_allclose(arr_f64[1:], arr1[1:, 0:20:2].astype(np.float64))

    # 3. 1D + 4D (depth, time, lat, lon) + LazyMask(reuse_primary_data=False) + MovingBaseline(clim_data) + disjoint clim/det
    da_1d = xr.DataArray(raw_3d[:, 1, 1], dims=("time",), coords={"time": dates})
    with mx.open_spool(da_1d, working_dtype="float32", spool_dir=tmp_path) as sp_1d:
        r1 = mx.detect(sp_1d, event="high", baseline=mx.FixedBaseline("2000-01-01", "2003-12-31"))
        r1_ref = mx.detect(da_1d, event="high", baseline=mx.FixedBaseline("2000-01-01", "2003-12-31"))
        pd.testing.assert_frame_equal(r1.events.to_pandas(), r1_ref.events.to_pandas(), check_exact=True)

    da_4d = xr.DataArray(
        np.stack([raw_3d, raw_3d - 1.0], axis=0),
        dims=("depth", "time", "lat", "lon"),
        coords={"depth": [5.0, 20.0], "time": dates, "lat": np.arange(4), "lon": np.arange(4)},
    )
    with mx.open_spool(da_4d, working_dtype="float32", spool_dir=tmp_path) as sp_4d:
        r4 = mx.detect(sp_4d, event="high", baseline=mx.FixedBaseline("2000-01-01", "2003-12-31"))
        r4_ref = mx.detect(da_4d, event="high", baseline=mx.FixedBaseline("2000-01-01", "2003-12-31"))
        pd.testing.assert_frame_equal(r4.events.to_pandas(), r4_ref.events.to_pandas(), check_exact=True)

    # Separate-data LazyMask (reuse_primary_data=False) on time_first spool path
    p_a, p_b = tmp_path / "a.nc", tmp_path / "b.nc"
    xr.Dataset({"sst": (("time", "lat", "lon"), raw_3d)}, coords={"time": dates, "lat": np.arange(4), "lon": np.arange(4)}).to_netcdf(p_a)
    xr.Dataset({"sst": (("time", "lat", "lon"), raw_3d)}, coords={"time": dates, "lat": np.arange(4), "lon": np.arange(4)}).to_netcdf(p_b)
    ds_a, ds_b = xr.open_dataset(p_a), xr.open_dataset(p_b)
    try:
        lm_sep = mx.build_mask(ds_b["sst"], valid_range=(15.0, 22.0))
        assert isinstance(lm_sep, mx.LazyMask) and not lm_sep.reuse_primary_data
        with mx.open_spool(ds_a["sst"], mask=lm_sep, working_dtype="float32", spool_dir=tmp_path) as sp_sep:
            r_sep = mx.detect(sp_sep, event="high", baseline=mx.FixedBaseline("2000-01-01", "2003-12-31"))
            r_sep_ref = mx.detect(ds_a["sst"], mask=lm_sep, event="high", baseline=mx.FixedBaseline("2000-01-01", "2003-12-31"), io_strategy="tile")
            pd.testing.assert_frame_equal(r_sep.events.to_pandas(), r_sep_ref.events.to_pandas(), check_exact=True)
    finally:
        ds_a.close()
        ds_b.close()

    # Disjoint clim/det where pixel (0, 1) is all-NaN in det_period but finite in clim_period
    arr_dis = raw_3d.copy()
    arr_dis[dates >= "2003-01-01", 0, 1] = np.nan
    da_dis = xr.DataArray(arr_dis, dims=("time", "lat", "lon"), coords={"time": dates})
    r_dis = mx.detect(
        da_dis,
        event="high",
        baseline=mx.FixedBaseline("2000-01-01", "2002-12-31"),
        detect_period=("2003-01-01", "2004-12-31"),
        return_clim=True,
    )
    assert r_dis.clim is not None and np.all(np.isfinite(r_dis.clim.isel(lat=0, lon=1).values))

    # MovingBaseline with external clim_data (indexed_rows=True two-matrix path) + standalone compute_climatology
    da_ext = xr.DataArray(raw_3d + 0.2, dims=("time", "lat", "lon"), coords={"time": dates})
    r_mext = mx.detect(
        da_dis,
        event="both",
        baseline=mx.MovingBaseline(window_years=3, clim_data=da_ext),
        working_dtype="float32",
    )
    assert r_mext.events is not None
    c_mov = mx.compute_climatology(da_ext, baseline=mx.MovingBaseline(window_years=3), return_valid_count=True)
    assert "seas" in c_mov and "n_valid" in c_mov
    c_fix = mx.compute_climatology(da_ext, baseline=mx.FixedBaseline("2000-01-01", "2003-12-31"), return_valid_count=True)
    assert "seas" in c_fix and "n_valid" in c_fix


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("keep_open", [True, False])
def test_rust_spool_writer_and_reader_direct(tmp_path: Path, dtype: type, keep_open: bool) -> None:
    """Direct unit tests for Rust SpoolWriter double-buffering, Drop cleanup, error handling, and read_spool_strip_into."""
    import gc

    from marine_extremes import _core

    rng = np.random.default_rng(123)
    n_time, n_pix = 95, 73
    src = rng.normal(15.0, 3.0, size=(n_time, n_pix)).astype(dtype)
    src[10, 5] = np.nan
    src[50, 40] = -0.0

    bounds = [(0, 29), (29, 73)]
    paths = [str(tmp_path / f"s_{i}_{dtype.__name__}_{keep_open}.bin") for i in range(len(bounds))]
    itemsize = np.dtype(dtype).itemsize

    w = _core.SpoolWriter(
        paths,
        bounds,
        n_time,
        itemsize,
        preallocate=True,
        advise_dontneed=True,
        keep_open=keep_open,
        buf_bytes=8192,
    )
    for t0 in range(0, n_time, 17):
        t1 = min(n_time, t0 + 17)
        w.submit_batch(np.ascontiguousarray(src[t0:t1]))
    w.finish()
    # Calling finish() again is a safe no-op; submitting after finish raises ValueError
    w.finish()
    with pytest.raises(ValueError, match="already been finished"):
        w.submit_batch(np.ascontiguousarray(src[:1]))

    # Partial time slice + sub-strip columns + row offset into dst
    t_start, t_stop = 11, 88
    dst = np.full((60, t_stop - t_start), -999.0, dtype=dtype)
    _core.read_spool_strip_into(paths[0], n_time, 29, dst, 3, 4, 25, t_start, t_stop)
    _core.read_spool_strip_into(paths[1], n_time, 44, dst, 24, 2, 30, t_start, t_stop)
    np.testing.assert_array_equal(dst[3:24], src[t_start:t_stop, 4:25].T)
    np.testing.assert_array_equal(dst[24:52], src[t_start:t_stop, 31:59].T)

    # Bounds & overflow guards
    with pytest.raises(ValueError):
        _core.read_spool_strip_into(paths[0], n_time, 29, dst, 0, 0, 30, t_start, t_stop)
    with pytest.raises(ValueError):
        _core.read_spool_strip_into(paths[0], n_time, 29, dst, 0, 0, 10, t_start, n_time + 1)
    with pytest.raises(ValueError):
        _core.read_spool_strip_into(paths[0], n_time, 1 << 61, dst, 0, 0, 1, t_start, t_stop)
    # Truncated file error
    trunc_p = tmp_path / "trunc.bin"
    trunc_p.write_bytes(b"\x00" * 16)
    with pytest.raises(OSError, match="Truncated spool strip"):
        _core.read_spool_strip_into(str(trunc_p), n_time, 29, dst, 0, 0, 5, t_start, t_stop)

    # Invalid path fails upfront on constructor
    with pytest.raises(OSError):
        _core.SpoolWriter([str(tmp_path / "no_such_dir" / "s.bin")], [(0, 4)], 10, itemsize)

    # Background thread I/O error propagation when keep_open=False and file directory disappears mid-write
    if not keep_open:
        err_dir = tmp_path / f"vanish_{dtype.__name__}"
        err_dir.mkdir()
        err_p = err_dir / "s0.bin"
        w_err = _core.SpoolWriter([str(err_p)], [(0, 4)], 10, itemsize, keep_open=False)
        err_p.unlink()
        err_dir.rmdir()
        with pytest.raises(OSError):
            w_err.submit_batch(np.zeros((2, 4), dtype=dtype))
            w_err.finish()

    # Partial submit followed by finish() must raise ValueError instead of accepting truncated spool
    part_p = str(tmp_path / f"part_{dtype.__name__}_{keep_open}.bin")
    w_part = _core.SpoolWriter([part_p], [(0, 4)], 10, itemsize, keep_open=keep_open)
    w_part.submit_batch(np.ones((3, 4), dtype=dtype))
    with pytest.raises(ValueError, match="time steps submitted"):
        w_part.finish()

    # Drop cleanup without finish() must join cleanly without hanging or leaking
    drop_p = str(tmp_path / f"drop_{dtype.__name__}_{keep_open}.bin")
    w_drop = _core.SpoolWriter([drop_p], [(0, 4)], 10, itemsize, keep_open=keep_open)
    w_drop.submit_batch(np.ones((3, 4), dtype=dtype))
    del w_drop
    gc.collect()
    assert Path(drop_p).stat().st_size == 3 * 4 * itemsize


def test_slurm_mem_per_node_local_tasks_and_pbs_np_cpu_cap(monkeypatch: pytest.MonkeyPatch) -> None:
    """SLURM_MEM_PER_NODE divides by per-node local tasks (not job-wide), and PBS_NP caps at os.cpu_count()."""
    for v in (
        "SLURM_MEM_PER_NODE",
        "SLURM_MEM_PER_CPU",
        "SLURM_CPUS_PER_TASK",
        "SLURM_CPUS_ON_NODE",
        "SLURM_NTASKS_PER_NODE",
        "SLURM_TASKS_PER_NODE",
        "SLURM_NODEID",
        "SLURM_STEP_NUM_TASKS",
        "OMPI_COMM_WORLD_LOCAL_SIZE",
        "PMI_LOCAL_SIZE",
        "PBS_RESC_MEM",
        "RAYON_NUM_THREADS",
        "NCPUS",
        "PBS_NP",
    ):
        monkeypatch.delenv(v, raising=False)

    monkeypatch.setenv("SLURM_MEM_PER_NODE", "32768")  # 32 GiB
    monkeypatch.setenv("SLURM_STEP_NUM_TASKS", "64")  # job-wide: must NOT divide per-node RAM
    assert runtime_mod._scheduler_memory_bytes() == 32768 * 1024**2

    monkeypatch.setenv("SLURM_TASKS_PER_NODE", "4(x2)")
    assert runtime_mod._scheduler_memory_bytes() == (32768 * 1024**2) // 4

    # Heterogeneous SLURM_TASKS_PER_NODE respects SLURM_NODEID and falls back to max when unset
    monkeypatch.setenv("SLURM_TASKS_PER_NODE", "1(x2),4")
    assert runtime_mod._scheduler_memory_bytes() == (32768 * 1024**2) // 4
    monkeypatch.setenv("SLURM_NODEID", "1")
    assert runtime_mod._scheduler_memory_bytes() == 32768 * 1024**2
    monkeypatch.setenv("SLURM_NODEID", "2")
    assert runtime_mod._scheduler_memory_bytes() == (32768 * 1024**2) // 4
    monkeypatch.delenv("SLURM_NODEID")

    monkeypatch.setenv("OMPI_COMM_WORLD_LOCAL_SIZE", "8")
    assert runtime_mod._scheduler_memory_bytes() == (32768 * 1024**2) // 8

    # PBS_RESC_MEM also divides by per-node local MPI rank count
    monkeypatch.delenv("SLURM_MEM_PER_NODE")
    monkeypatch.delenv("SLURM_TASKS_PER_NODE")
    monkeypatch.setenv("PBS_RESC_MEM", "16G")
    assert runtime_mod._scheduler_memory_bytes() == (16 * 1024**3) // 8

    # PBS_NP capped by os.cpu_count() when sched_getaffinity is unavailable
    monkeypatch.delattr(runtime_mod.os, "sched_getaffinity", raising=False)
    monkeypatch.setattr(runtime_mod.os, "cpu_count", lambda: 16)
    monkeypatch.setenv("PBS_NP", "128")
    assert runtime_mod.resolve_thread_count() == 16


def test_spool_bounded_strip_cache_streams_oversized_strip(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Oversized spool strips stream sub-columns via Rust without caching the full strip in RAM."""
    from marine_extremes import spool as spool_mod
    from marine_extremes.spool import TileSpoolStore
    from marine_extremes.streaming import open_data_input

    da = _make_grid(n_years=2, n_lat=2, n_lon=4, seed=77)
    opened = open_data_input(da)
    full_tile = SpatialTile(isel_dict={"lat": slice(0, 2), "lon": slice(0, 4)}, tile_shape=(2, 4), flat_start=0, flat_end=8)
    store = TileSpoolStore(opened, [full_tile], np.dtype(np.float32), 64 * 1024**2, tmp_path / "sp")
    try:
        monkeypatch.setattr(spool_mod, "_MAX_CACHED_STRIP_BYTES", 1)
        sub1 = SpatialTile(isel_dict={"lat": slice(0, 1), "lon": slice(0, 3)}, tile_shape=(1, 3), flat_start=0, flat_end=3)
        sub2 = SpatialTile(isel_dict={"lat": slice(0, 2), "lon": slice(0, 4)}, tile_shape=(2, 4), flat_start=3, flat_end=8)
        arr1 = store.read_tile(sub1, slice(5, 50), dtype=np.float32)
        assert store._cached_strip is None
        arr2 = store.read_tile(sub2, slice(5, 50), dtype=np.float32)
        assert store._cached_strip is None
        ref = da.values[5:50].reshape(45, 8).T
        np.testing.assert_array_equal(arr1, ref[0:3])
        np.testing.assert_array_equal(arr2, ref[3:8])
    finally:
        store.close()
        opened.close()

    # Empty tiles list short-circuits without creating a temp dir or reading input
    opened_e = open_data_input(da)
    try:
        empty_root = tmp_path / "empty_sp"
        empty_store = TileSpoolStore(opened_e, [], np.dtype(np.float32), 64 * 1024**2, empty_root)
        assert not empty_root.exists()
        empty_store.close()
    finally:
        opened_e.close()


def test_persistent_cache_reopen_invalidation_and_corruption(tmp_path, monkeypatch):
    import subprocess
    import sys

    from marine_extremes import spool

    data = _make_grid(n_years=5, n_lat=4, n_lon=4)
    path, cache = tmp_path / "data.nc", tmp_path / "cache"
    data.to_dataset(name="sst").to_netcdf(path)
    with mx.open_spool(path, cache_dir=cache, var="sst") as sp:
        assert not sp.cache_hit
        first = sp.cache_path
    assert first.is_dir()
    code = """import sys, marine_extremes as mx
with mx.open_spool(sys.argv[1], cache_dir=sys.argv[2], var="sst") as sp:
    assert sp.cache_hit
    with mx.detect(sp, event="both") as result:
        assert len(result.events)
"""
    subprocess.run([sys.executable, "-c", code, str(path), str(cache)], check=True)
    with monkeypatch.context() as m:
        m.setattr(spool, "_load_tile_2d", lambda *a, **kw: pytest.fail("hit read source"))
        m.setattr(spool, "check_spool_disk_space", lambda *a: pytest.fail("hit checked free space"))
        with mx.detect(path, cache_dir=cache, baseline=mx.MovingBaseline(window_years=3)) as r, mx.detect(
            data, baseline=mx.MovingBaseline(window_years=3)
        ) as ref:
            assert r.metadata["cache_hit"]
            pd.testing.assert_frame_equal(r.events.to_pandas(), ref.events.to_pandas(), check_exact=True)
    with mx.open_spool(path, cache_dir=cache, shard="1/2") as sp:
        assert sp.cache_path != first and not sp.cache_hit
    strip = next(first.glob("*.bin"))
    strip.write_bytes(b"bad")
    with pytest.raises(ValueError, match="strip"):
        mx.open_spool(path, cache_dir=cache)
    strip.unlink()
    with pytest.raises(ValueError, match="strip"):
        mx.open_spool(path, cache_dir=cache)
    (data + 2).to_dataset(name="sst").to_netcdf(path)
    with mx.open_spool(path, cache_dir=cache) as sp:
        assert sp.cache_path != first and not sp.cache_hit
    with pytest.raises(ValueError, match="cache_dir"):
        mx.detect(path, cache_dir=cache, io_strategy="tile")


def test_cache_mask_concurrent_build_and_abort(tmp_path, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier

    from marine_extremes import spool

    data = _make_grid(n_years=4, n_lat=4, n_lon=4)
    mask = np.ones((4, 4), dtype=bool)
    def build():
        with mx.open_spool(data, cache_dir=tmp_path, mask=mask) as handle:
            return handle.cache_path

    with monkeypatch.context() as m:
        def fail(*args, **kwargs):
            raise RuntimeError("interrupted")
        m.setattr(spool, "_load_tile_2d", fail)
        with pytest.raises(RuntimeError, match="interrupted"):
            build()
    assert not list(tmp_path.iterdir())
    with monkeypatch.context() as m:
        barrier = Barrier(2)
        load = spool._load_tile_2d
        def concurrent(*args, **kwargs):
            barrier.wait(timeout=10)
            return load(*args, **kwargs)
        m.setattr(spool, "_load_tile_2d", concurrent)
        with ThreadPoolExecutor(2) as pool:
            first, second = pool.map(lambda _: build(), range(2))
    assert first == second and list(tmp_path.iterdir()) == [first]
    mask[0, 0] = False
    assert build() != first
    with mx.open_spool(data, mask=mask, cache_dir=tmp_path) as handle:
        assert handle.cache_hit
    data.values[20, 2, 1] += 1
    with mx.open_spool(data, mask=mask, cache_dir=tmp_path) as handle:
        assert not handle.cache_hit


def test_cache_identity_tracks_lazy_auxiliary_and_rules(tmp_path):
    data = _make_grid(n_years=3, n_lat=4, n_lon=4)
    source = tmp_path / "aux.nc"
    data.to_dataset(name="quality").to_netcdf(source)

    def run(limit):
        with xr.open_dataset(source) as ds:
            mask = mx.build_mask(aux=ds.quality, aux_max=limit, aux_nan_as_valid=False)
            with mx.open_spool(data, mask=mask, cache_dir=tmp_path / "cache") as handle:
                return handle.cache_hit, handle.cache_path

    hit, first = run(20.0)
    assert not hit
    assert run(20.0) == (True, first)
    assert run(15.0)[1] != first
    (data + 1).to_dataset(name="quality").to_netcdf(source)
    assert run(20.0)[1] != first
    with xr.open_dataset(source) as ds, pytest.raises(ValueError, match="lazy input"):
        mx.open_spool(ds.quality, cache_dir=tmp_path / "cache")


def test_persistent_strips_fit_sequential_read_cache(tmp_path, monkeypatch):
    from marine_extremes import spool
    from marine_extremes.streaming import iter_spatial_tiles

    data = _make_grid(n_years=3, n_lat=6, n_lon=8)
    cap = data.sizes["time"] * 4 * 16
    monkeypatch.setattr(spool, "_MAX_CACHED_STRIP_BYTES", cap)
    with mx.open_spool(data, cache_dir=tmp_path, working_dtype="float32") as sp:
        assert all(p.stat().st_size <= cap for _, _, p in sp.spool._strips)
        reads = []
        load = sp.spool._read_strip

        def read(path, *args):
            reads.append(path)
            return load(path, *args)

        monkeypatch.setattr(sp.spool, "_read_strip", read)
        pieces = [
            sp.spool.read_tile(tile, None, dtype=sp.tile_dtype)
            for tile in iter_spatial_tiles(sp.spatial_dims, sp.spatial_shape, 8)
        ]
        assert len(reads) == len(set(reads)) == 3
        np.testing.assert_array_equal(np.vstack(pieces), data.values.astype("float32").reshape(-1, 48).T)


def test_cache_read_only_hit_and_source_change_during_build(tmp_path, monkeypatch):
    from marine_extremes import spool

    data = _make_grid(n_years=2, n_lat=4, n_lon=4)
    cache = tmp_path / "cache"
    with mx.open_spool(data, cache_dir=cache) as sp:
        first = sp.cache_path
    with monkeypatch.context() as m:
        m.setattr(spool.tempfile, "mkdtemp", lambda *a, **kw: pytest.fail("read-only cache hit tried to write"))
        with mx.open_spool(data, cache_dir=cache) as sp:
            assert sp.cache_hit
    with mx.open_spool(data, cache_dir=cache, working_dtype="float64") as sp:
        assert sp.cache_hit and sp.cache_path == first
    with mx.open_spool(data, cache_dir=cache, working_dtype="float32") as sp:
        assert sp.cache_path != first
    with mx.open_spool(data, cache_dir=cache, region={"lat": [float(data.lat[0]), float(data.lat[1])]}) as sp:
        assert sp.cache_path != first
    before = set(cache.iterdir())
    load = spool._load_tile_2d

    def mutate(*args, **kwargs):
        block = load(*args, **kwargs)
        data.values[0, 1, 1] += 1
        return block

    monkeypatch.setattr(spool, "_load_tile_2d", mutate)
    data.values[0, 1, 1] += 1
    with pytest.raises(ValueError, match="changed during"):
        mx.open_spool(data, cache_dir=cache)
    assert set(cache.iterdir()) == before


def test_loaded_dataarray_survives_source_removal_and_keeps_overwrite_guard(tmp_path):
    data = _make_grid(n_years=3, n_lat=4, n_lon=4)
    source = tmp_path / "loaded.nc"
    data.rename("sst").to_netcdf(source)
    loaded = xr.load_dataarray(source)
    source.unlink()

    with mx.detect(loaded, out=tmp_path / "events.parquet") as result:
        assert result.out_path.exists()
    clim = mx.compute_climatology(loaded)
    assert "seas" in clim
    with mx.open_spool(loaded, cache_dir=tmp_path / "cache") as spool:
        spool_clim = mx.compute_climatology(spool)
        assert "seas" in spool_clim

    # When the original source path still exists, output must not overwrite it.
    data.rename("sst").to_netcdf(source)
    guarded = xr.load_dataarray(source)
    with pytest.raises(ValueError, match="overlaps input dataset"):
        mx.detect(guarded, out=source)


def test_multifile_spool_cache_identity_invalidation_and_overwrite_guard(tmp_path):
    from marine_extremes import streaming as streaming_mod

    data = _make_grid(n_years=3, n_lat=4, n_lon=4)
    mid = data.sizes["time"] // 2
    p0, p1 = tmp_path / "part0.nc", tmp_path / "part1.nc"
    data.isel(time=slice(0, mid)).to_dataset(name="sst").to_netcdf(p0)
    data.isel(time=slice(mid, None)).to_dataset(name="sst").to_netcdf(p1)
    cache = tmp_path / "cache"
    streaming_mod._PROBE_CACHE.clear()

    with mx.open_spool([p0, p1], var="sst", cache_dir=cache) as sp:
        assert not sp.cache_hit
        first = sp.cache_path
    assert first.is_dir()
    with mx.open_spool([p0, p1], var="sst", cache_dir=cache) as sp:
        assert sp.cache_hit
        assert sp.cache_path == first

    changed = data.isel(time=slice(mid, None)).copy()
    changed.values[0, 1, 1] += 3.0
    changed.to_dataset(name="sst").to_netcdf(p1)
    with mx.open_spool([p0, p1], var="sst", cache_dir=cache) as sp:
        assert not sp.cache_hit
        assert sp.cache_path != first

    for target in (p0, p1):
        with pytest.raises(ValueError, match="overlaps input dataset"):
            mx.detect([p0, p1], var="sst", out=target)
    ds, _ = streaming_mod.open_path_dataset([p0, p1])
    try:
        for target in (p0, p1):
            with pytest.raises(ValueError, match="overlaps input dataset"):
                mx.detect(ds["sst"], out=target)
    finally:
        ds.close()

    # Distinct backend variable renamed to the same DataArray name must not collide in cache_dir.
    q0, q1 = tmp_path / "two0.nc", tmp_path / "two1.nc"
    xr.Dataset({"sst": data.isel(time=slice(0, mid)), "other": data.isel(time=slice(0, mid)) + 5.0}).to_netcdf(q0)
    xr.Dataset({"sst": data.isel(time=slice(mid, None)), "other": data.isel(time=slice(mid, None)) + 5.0}).to_netcdf(q1)
    ds2, _ = streaming_mod.open_path_dataset([q0, q1])
    try:
        with mx.open_spool(ds2["sst"], cache_dir=cache) as sp_sst:
            p_sst = sp_sst.cache_path
        with mx.open_spool(ds2["other"].rename("sst"), cache_dir=cache) as sp_other:
            assert not sp_other.cache_hit
            assert sp_other.cache_path != p_sst
    finally:
        ds2.close()


@pytest.mark.parametrize("case", ["3d_netcdf_direct", "4d_xarray_squeeze", "3d_transposed_packed_desc_lat_mask"])
def test_multiprocess_direct_spool_fastpath_bit_exact_parity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, case: str
) -> None:
    """ME-12: multiprocess direct NetCDF4 spool fast path matches _load_tile_2d bit-for-bit."""
    from marine_extremes import spool as spool_mod
    from marine_extremes import streaming as streaming_mod

    streaming_mod._PROBE_CACHE.clear()
    rng = np.random.default_rng(7 if case == "3d_netcdf_direct" else 8 if case == "4d_xarray_squeeze" else 9)
    n_files = 8
    t_per_file = 5
    n_time = n_files * t_per_file
    times = pd.date_range("2001-01-01", periods=n_time, freq="D")
    paths: list[Path] = []
    if case == "3d_netcdf_direct":
        values = rng.normal(20.0, 1.5, size=(n_time, 5, 6)).astype(np.float32)
        values[3:5, 1, 1] = np.nan
        da = xr.DataArray(
            values,
            dims=("time", "lat", "lon"),
            coords={"time": times, "lat": np.arange(5.0), "lon": np.arange(6.0)},
            name="sst",
            attrs={"units": "degC"},
        )
        encoding: dict[str, dict] = {"sst": {"_FillValue": None}}
    elif case == "3d_transposed_packed_desc_lat_mask":
        # Actual non-leading time axis (lat, time, lon), descending lat coords, packed int16, and static mask.
        values = rng.normal(18.0, 2.0, size=(5, n_time, 6)).astype(np.float64)
        values[2, 4:7, 3] = np.nan
        da = xr.DataArray(
            values,
            dims=("lat", "time", "lon"),
            coords={"lat": np.arange(5.0, 0.0, -1.0), "time": times, "lon": np.arange(6.0)},
            name="sst",
            attrs={"units": "degC"},
        )
        encoding = {"sst": {"dtype": "int16", "scale_factor": 0.01, "add_offset": 18.0, "_FillValue": -32768}}
    else:
        values = rng.normal(20.0, 1.5, size=(n_time, 5, 6, 1)).astype(np.float32)
        values[4:6, 2, 3, 0] = np.nan
        da = xr.DataArray(
            values,
            dims=("time", "lat", "lon", "depth"),
            coords={
                "time": times,
                "lat": np.arange(5.0),
                "lon": np.arange(6.0),
                "depth": [0.0],
            },
            name="sst",
            attrs={"units": "degC"},
        )
        encoding = {}

    for i in range(n_files):
        p = tmp_path / f"part_{i}.nc"
        da.isel(time=slice(i * t_per_file, (i + 1) * t_per_file)).to_dataset(name="sst").to_netcdf(
            p, encoding=encoding
        )
        paths.append(p)

    ds, _ = streaming_mod.open_path_dataset(paths)
    try:
        data = ds["sst"].isel(lat=slice(1, 4), lon=slice(1, 5))
        if case == "4d_xarray_squeeze":
            data = data.transpose("time", "lat", "lon", "depth")

        static_mask = None
        if case == "3d_transposed_packed_desc_lat_mask":
            static_mask = xr.DataArray(
                np.array([[True, True, False, True], [True, False, True, True], [False, True, True, True]]),
                dims=("lat", "lon"),
                coords={"lat": data["lat"].values, "lon": data["lon"].values},
            )

        calls = {"n": 0}
        orig_load = spool_mod._load_tile_2d

        def counting_load(*args, **kwargs):
            calls["n"] += 1
            return orig_load(*args, **kwargs)

        monkeypatch.setattr(spool_mod, "_load_tile_2d", counting_load)

        monkeypatch.setenv("MX_SPOOL_WORKERS", "2")
        kwargs: dict = {"squeeze_singleton": True} if case == "4d_xarray_squeeze" else {}
        if static_mask is not None:
            kwargs["mask"] = static_mask
        with mx.open_spool(data, working_dtype="float32", **kwargs) as fast_spool:
            assert calls["n"] == 0, "fast path silently fell back to _load_tile_2d"
            tile0 = next(streaming_mod.iter_spatial_tiles(fast_spool.spatial_dims, fast_spool.spatial_shape, 1000))
            fast_arr = fast_spool.spool.read_tile(tile0, slice(None), dtype=np.float32)
            fast_clim = mx.compute_climatology(fast_spool)

        calls["n"] = 0
        monkeypatch.setenv("MX_SPOOL_WORKERS", "0")
        with mx.open_spool(data, working_dtype="float32", **kwargs) as slow_spool:
            assert calls["n"] > 0
            tile0 = next(streaming_mod.iter_spatial_tiles(slow_spool.spatial_dims, slow_spool.spatial_shape, 1000))
            slow_arr = slow_spool.spool.read_tile(tile0, slice(None), dtype=np.float32)
            slow_clim = mx.compute_climatology(slow_spool)

        np.testing.assert_array_equal(fast_arr, slow_arr)
        xr.testing.assert_identical(fast_clim, slow_clim)
    finally:
        ds.close()


def test_me11_dask_time_chunk_alignment_and_fine_chunks_parity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """ME-11: time chunk alignment avoids tiny Dask batches and never exceeds memory budget."""
    from marine_extremes.spool import _align_dask_time_batch_steps

    assert _align_dask_time_batch_steps(32, 100, (1,) * 100) == 32
    assert _align_dask_time_batch_steps(32, 100, (10,) * 10) == 30
    assert _align_dask_time_batch_steps(5, 100, (10,) * 10) == 5
    assert _align_dask_time_batch_steps(2, 365, (365,)) == 2
    assert _align_dask_time_batch_steps(32, 100, (25, 25, 25, 25)) == 25
    assert _align_dask_time_batch_steps(32, 100, None) == 32

    da = _make_grid(n_years=2, n_lat=3, n_lon=3)
    chunked = da.chunk({"time": 1})
    with mx.open_spool(chunked, working_dtype="float32") as sp:
        clim_chunked = mx.compute_climatology(sp)
    with mx.open_spool(da, working_dtype="float32") as sp2:
        clim_eager = mx.compute_climatology(sp2)
    assert set(clim_chunked.data_vars) == set(clim_eager.data_vars)
    for name in clim_chunked.data_vars:
        xr.testing.assert_identical(clim_chunked[name], clim_eager[name])


@pytest.mark.parametrize("fail_pool", [False, True])
def test_direct_spool_sparse_hyperslabs_and_pool_fallback(tmp_path, monkeypatch, fail_pool):
    from marine_extremes import spool as spool_mod

    y, x = np.indices((5, 7))
    values = np.arange(12 * 3 * 5 * 7, dtype=np.float32).reshape(12, 3, 5, 7)
    data = xr.DataArray(
        values, dims=("time", "depth", "y", "x"), name="sst",
        coords={"time": pd.date_range("2001", periods=12), "depth": [0.5, 5, 10],
                "nav_lat": (("y", "x"), y), "nav_lon": (("y", "x"), x)},
    )
    paths = [tmp_path / f"{i}.nc" for i in range(2)]
    for i, path in enumerate(paths):
        data.isel(time=slice(i * 6, (i + 1) * 6)).to_netcdf(path)
    tasks = []
    starts = []

    class Pool(spool_mod.ProcessPoolExecutor):
        def __init__(self, **kwargs):
            starts.append(kwargs["mp_context"].get_start_method())
            if fail_pool:
                raise OSError("pool unavailable")
            super().__init__(**kwargs)

        def submit(self, fn, task):
            tasks.append(task[4])
            return super().submit(fn, task)

    monkeypatch.setenv("MX_SPOOL_WORKERS", "2")
    monkeypatch.setattr(spool_mod, "ProcessPoolExecutor", Pool)
    mask = np.zeros((3, 5, 7), bool)
    mask[1:, 1:4, 2:6] = True
    mask[1, 2, 3] = False
    with mx.open_spool(
        paths, var="sst", region={"lat": [1, 3], "lon": [2, 4]}, mask=mask, spool_dir=tmp_path,
    ) as handle:
        actual = np.concatenate([
            np.fromfile(path, dtype=handle.tile_dtype).reshape(12, hi - lo)
            for lo, hi, path in handle.spool._strips
        ], axis=1)
        expected = np.where(mask & (x <= 4), values, np.nan)
        np.testing.assert_array_equal(actual.reshape(values.shape), expected)
    assert starts == ["spawn"]
    assert [task[1:] for task in tasks] == ([] if fail_pool else [((1, 3), (1, 4), (2, 5))] * 2)


@pytest.fixture
def lazy_files(tmp_path):
    paths = [tmp_path / f"{i}.nc" for i in range(2)]
    data = _make_grid(n_years=1, n_lat=4, n_lon=5)
    for i, path in enumerate(paths):
        data.isel(time=slice(i * 3, i * 3 + 3)).to_netcdf(path)
    return paths


@pytest.mark.parametrize("load", [True, False])
def test_multifile_protects_all_sources_after_load_or_chunk(lazy_files, load):
    from marine_extremes.streaming import open_path_dataset

    with open_path_dataset(lazy_files)[0] as ds:
        da = ds.sst.load() if load else ds.sst.chunk(time=2)
        with pytest.raises(ValueError, match="overlaps input dataset"):
            mx.detect(da, out=lazy_files[1])


@pytest.mark.parametrize("first", [True, False])
def test_cache_distinguishes_mask_and_scale(tmp_path, lazy_files, first):
    from marine_extremes.streaming import open_path_dataset

    for path in lazy_files:
        with xr.open_dataset(path) as ds:
            data = ds.sst.load().fillna(0)
        data.attrs["scale_factor"] = np.float32(2)
        data.to_netcdf(path)
    for decode in (first, not first):
        with open_path_dataset(lazy_files, mask_and_scale=decode)[0] as ds:
            with mx.open_spool(ds.sst, cache_dir=tmp_path / "cache") as handle:
                assert not handle.cache_hit
                np.testing.assert_array_equal(np.fromfile(handle.spool._strips[0][2], handle.tile_dtype),
                                              ds.sst.values.ravel())


@pytest.mark.parametrize("transpose", [False, True])
def test_cropped_masked_cache_reuse(tmp_path, lazy_files, transpose):
    from marine_extremes.streaming import open_path_dataset

    with open_path_dataset(lazy_files)[0] as ds:
        data = ds.sst.isel(lat=slice(1, 4), lon=slice(1, 4))
        if transpose:
            data = data.transpose("lon", "lat", "time")
        mask = np.eye(3, dtype=bool)
        mask[0] = False
        for hit in (False, True):
            with mx.open_spool(data, mask=mask, cache_dir=tmp_path / "cache") as handle:
                assert handle.cache_hit == hit
                actual = np.fromfile(handle.spool._strips[0][2], handle.tile_dtype)
                np.testing.assert_array_equal(actual, np.where(mask, data.transpose("time", ...), np.nan).ravel())


@pytest.mark.parametrize("limit", ["handles", "cpus", "child"])
def test_serial_spool_limits(lazy_files, monkeypatch, limit):
    import multiprocessing

    from marine_extremes import spool

    monkeypatch.setenv("MX_SPOOL_WORKERS", "2")
    if limit == "handles":
        monkeypatch.setattr(runtime_mod, "_max_open_spool_handles", lambda: 1)
        monkeypatch.setattr(api_mod, "estimate_max_tile_pixels", lambda *args, **kwargs: 5)
    elif limit == "cpus":
        monkeypatch.setenv("SLURM_CPUS_PER_TASK", "1")
        monkeypatch.setenv("RAYON_NUM_THREADS", "4")
    else:
        monkeypatch.setattr(multiprocessing.current_process(), "name", "SpawnProcess-1")
    monkeypatch.setattr(spool, "ProcessPoolExecutor", lambda **kwargs: pytest.fail("expected batched reader"))
    with mx.open_spool(lazy_files) as handle:
        assert handle.spool._strips

def _grid():
    values = (np.arange(64 * 3 * 4) % 60).astype("i2").reshape(64, 3, 4)
    values[11:22] = 78
    values[25:27] = -1
    values[42:46] = -2
    return xr.DataArray(
        values, dims=("time", "lat", "lon"), name="sst",
        coords={"time": xr.date_range("2001", periods=64), "lat": [1, 2, 3], "lon": [101, 102, 103, 104]},
        attrs={"valid_range": np.array([1, 80], "i2"), "_Unsigned": "true", "_FillValue": np.int16(-1),
               "scale_factor": np.float32(0.25), "add_offset": np.float32(5)},
    )

@pytest.fixture(scope="module")
def inputs(tmp_path_factory):
    root = tmp_path_factory.mktemp("packed")
    result = {}
    for n in (1, 2, 64):
        paths = [root / f"set{n}-{n-i:02}.nc" for i in range(n)]
        for i, path in enumerate(paths):
            _grid()[i * 64 // n:(i + 1) * 64 // n].to_netcdf(
                path, encoding={"sst": {"zlib": True, "chunksizes": (1, 3, 4)}}
            )
        result[n] = paths[0] if n == 1 else paths[::-1]
    return result

# From test_v1_m4_perf_plan.py
@pytest.mark.parametrize("count", [1, 2, 64])
@pytest.mark.parametrize("budget", ["1MiB", "12KiB"])
def test_exact_strategies(inputs, count, budget, tmp_path, monkeypatch):
    monkeypatch.delenv("MX_SPOOL_WORKERS", raising=False)
    monkeypatch.setattr(runtime, "pool_cpu_count", lambda: 2)
    options = dict(
        event="both", baseline=mx.FixedThreshold(18, 9, 12), min_duration=2,
        memory_limit=budget, region={"lat": [1, 2], "lon": [102, 104]},
        spool_dir=tmp_path, return_diagnostics=True, return_event_category_ts=True,
    )
    with mx.detect(inputs[1], io_strategy="tile", **options) as reference:
        fields = reference.to_dataset()
        events = reference.events.to_pandas()
        assert len(events)
        for strategy in ("tile", "preread", "transpose_spool", "auto"):
            estimate = mx.plan(inputs[count], io_strategy=strategy, **options)
            with mx.detect(inputs[count], io_strategy=strategy, **options) as actual:
                xr.testing.assert_equal(fields, actual.to_dataset())
                pd.testing.assert_frame_equal(events, actual.events.to_pandas(), check_exact=True)
                for key in ("source_file_count", "io_workers", "io_strategy", "n_tiles"):
                    assert actual.metadata[key] == getattr(estimate, key)
                assert actual.metadata["timing_breakdown"]["io_strategy"] == estimate.io_strategy
                assert actual.metadata["io_reason"]
                assert estimate.source_file_count == count
                if strategy != "auto":
                    assert estimate.io_strategy == strategy
                elif budget == "1MiB":
                    assert estimate.n_tiles == 1
                    assert estimate.io_strategy == "tile"
                elif count == 64:
                    assert estimate.n_tiles > 1
                if count == 64 and strategy != "tile":
                    # B-26 enforces per-worker memory allowance (256 MiB/worker), so tiny budgets stay serial.
                    assert estimate.io_workers == 1
    assert not list(tmp_path.iterdir())

# From test_v1_m4_perf_plan.py
@pytest.mark.parametrize("event,tails", [("high", 2), ("low", 2), ("both", 3)])
def test_resident_grid_matches_sink(event, tails):
    data = _grid().astype("float32")
    data.attrs.clear()
    opts = dict(event=event, shard="0/2", return_valid_count=True, return_diagnostics=True,
                return_event_category=True, clim_dtype="float32", intensity_dtype="float32")
    estimate = mx.plan(data, **opts)
    assert estimate.spatial_shape == (3, 4) and estimate.shard_spatial_shape == (2, 4)
    assert estimate.resident_grid_bytes == 8 * (366 * (tails * 4 + 4) + 64 * (tails * 4 + 2 + 13))
    opts["return_event_category_ts"] = opts.pop("return_event_category")
    with mx.detect(data, **opts) as result:
        assert sum(v.nbytes for v in result.to_dataset().data_vars.values()) == estimate.resident_grid_bytes
    assert estimate.estimated_peak_rss_bytes >= estimate.resident_grid_bytes + estimate.working_buffer_bytes
    assert estimate.estimated_events_bytes_range is None and estimate.events_estimate_reason
    assert "I/O strategy" in estimate.summary()
    json.dumps(estimate.to_dict())

# From test_v1_m4_perf_plan.py
def test_read_only_cli(inputs, tmp_path, monkeypatch, capsys):
    import xarray.backends.netCDF4_ as backend

    dest = tmp_path / "missing"
    cfg = dict(data=list(map(str, inputs[2])), var="sst", cache_dir=str(dest / "cache"),
               out=str(dest / "events.parquet"), clim_out=str(dest / "clim.nc"),
               mask={"valid_range": [6, 19], "scope": "pixel"}, region={"lat": [1, 2]})
    path = tmp_path / "config.json"
    path.write_text(json.dumps(cfg))
    before = list(streaming._PROBE_CACHE)
    original = backend.NetCDF4ArrayWrapper.__getitem__

    def guarded(self, key):
        assert self.variable_name != "sst"
        return original(self, key)

    def fail(*args, **kwargs):
        pytest.fail("unexpected field read, detection or output creation")

    monkeypatch.setattr(backend.NetCDF4ArrayWrapper, "__getitem__", guarded)
    monkeypatch.setattr(streaming, "_read_netcdf_slice", fail)
    monkeypatch.setattr(api, "run_tiles", fail)
    monkeypatch.setattr(config, "detect", fail)
    monkeypatch.setattr(api, "create_result_sink", fail)
    monkeypatch.setattr(spool, "ProcessPoolExecutor", fail)
    config.main([str(path), "--dry-run", "--json", "--shard", "0/2"])
    estimate = json.loads(capsys.readouterr().out)
    assert estimate["io_strategy"] == "transpose_spool"
    assert estimate["shard_spatial_shape"] == [1, 4]
    assert estimate["source_file_count"] == 2
    assert estimate["spool_disk_bytes"] > 0 and estimate["output_disk_bytes_est"] > 0
    config.main([str(path), "--dry-run"])
    assert "execution plan" in capsys.readouterr().out
    with pytest.raises(SystemExit, match="2"):
        config.main([str(path), "--dry-run", "--init-zarr", "--shards", "2"])
    assert list(tmp_path.iterdir()) == [path]
    assert before == list(streaming._PROBE_CACHE)

# From test_v1_m4_perf_plan.py
def test_quota_network_and_empty_shard(inputs, tmp_path, monkeypatch):
    host = runtime.probe_host_resources()
    host.update(hard_cap_bytes=512, auto_budget_bytes=409, avail_bytes=1024)
    monkeypatch.setattr(runtime, "probe_host_resources", lambda: host)
    monkeypatch.setattr(runtime, "is_network_filesystem", lambda path: (True, "nfs"))
    plan = mx.plan(inputs[1], io_strategy="transpose_spool", spool_dir=tmp_path / "missing")
    assert not plan.feasible and plan.tile_budget_bytes == 409
    assert all(any(keyword in msg for msg in plan.warnings) for keyword in ("R01", "network", "resident grids"))
    assert plan.recommendations and not list(tmp_path.iterdir())
    empty = mx.plan(inputs[2], shard="15/16")
    assert empty.io_reason == "empty shard" and empty.n_tiles == 0

# From test_v1_m4_perf_plan.py
def test_invalid_time_or_science_and_cache_reuse(inputs, tmp_path):
    with pytest.raises(ValueError, match="duplicate|overlap"):
        mx.plan([inputs[1], inputs[1]])
    with pytest.raises(ValueError, match="missing calendar"):
        mx.plan(inputs[64][::2])
    with pytest.raises(ValueError, match="min_duration"):
        mx.plan(inputs[1], min_duration=0)
    with mx.open_spool(inputs[2], cache_dir=tmp_path) as handle:
        estimate = mx.plan(handle)
        assert estimate.spool_disk_bytes == 0 and estimate.source_file_count == 2
        assert "reusing" in estimate.io_reason and not handle.closed
    assert mx.plan(inputs[2], cache_dir=tmp_path).spool_disk_bytes == 0

# From test_v1_m4_perf_plan.py
def test_large_grid_plan_does_not_allocate_tiles_or_read_data(monkeypatch):
    host = runtime.probe_host_resources()
    host.update(hard_cap_bytes=2**30, avail_bytes=2**30)
    monkeypatch.setattr(runtime, "probe_host_resources", lambda: host)

    class HugeArray:
        shape = (30, 10_000, 10_000)
        dtype = np.dtype("float64")

        def __array__(self, *args, **kwargs):
            pytest.fail("planner attempted to materialize a field")

    estimate = mx.plan(HugeArray(), time=xr.date_range("2001", periods=30), memory_limit=512)
    assert estimate.n_tiles == 100_000_000
    assert not estimate.feasible and estimate.resident_grid_bytes > 2**30

# From test_v1_m4_perf_plan.py
def test_dynamic_mask_and_thread_caps(inputs, monkeypatch, tmp_path):
    monkeypatch.setattr(runtime, "pool_cpu_count", lambda: 2)
    monkeypatch.setenv("MX_SPOOL_WORKERS", "99")
    with streaming.open_path_dataset(inputs[2])[0] as ds:
        mask = mx.build_mask(data=ds.sst, valid_range=(7, 21))
        opts = dict(mask=mask, return_diagnostics=True, spool_dir=tmp_path, working_dtype="float32")
        with mx.detect(ds.sst, io_strategy="tile", **opts) as serial:
            for strategy in ["preread", "transpose_spool"]:
                with mx.detect(ds.sst, io_strategy=strategy, **opts) as parallel:
                    assert parallel.metadata["io_workers"] == 2
                    xr.testing.assert_equal(serial.to_dataset(), parallel.to_dataset())
                    pd.testing.assert_frame_equal(serial.events.to_pandas(), parallel.events.to_pandas(), check_exact=True)
    resources = runtime.probe_host_resources()
    resources["nofile_soft"] = 20
    monkeypatch.setattr(runtime, "probe_host_resources", lambda: resources)
    assert mx.plan(inputs[2]).io_workers == 1

# From test_v1_m4_perf_plan.py
def test_timeline_and_spool_threshold(inputs, monkeypatch):
    monkeypatch.setattr(runtime, "pool_cpu_count", lambda: 2)
    monkeypatch.setenv("MX_SPOOL_WORKERS", "2")
    opened = streaming.open_data_input(inputs[2])
    try:
        tiles = list(streaming.iter_spatial_tiles(opened.spatial_dims, opened.spatial_shape, 100))
        budget = 2 * 1024 * 1024 * 1024
        assert api.choose_io_strategy(opened, "auto", None, budget, int(budget * 0.60), tiles)[0] == "transpose_spool"
        direct = spool._plan_direct_multifile(opened, 12, np.dtype("f4"))
        direct["intersecting"].pop(0)
        with pytest.raises(ValueError, match="Gap or overlap"):
            list(spool._direct_tasks(direct, 1, 12, np.dtype("f4")))
    finally:
        opened.close()

# From test_v1_m4_perf_plan.py
@pytest.mark.parametrize("years", [0, 10])
def test_short_detection_external_reference_budget(monkeypatch, tmp_path, years):
    host = runtime.probe_host_resources()
    host.update(hard_cap_bytes=2**30, avail_bytes=2**30)
    monkeypatch.setattr(runtime, "probe_host_resources", lambda: host)
    data = xr.DataArray(np.broadcast_to(1., (5, 3600, 7200)), dims=("time", "y", "x"),
                        coords={"time": xr.date_range("2001", periods=5)})
    curve = xr.DataArray(np.ones(366), dims="doy")
    if years:
        curve = curve.expand_dims(year=np.arange(2000, 2000 + years))
    estimate = mx.plan(data, baseline=mx.ExternalClimatology(curve, curve, curve),
                       memory_limit="128MiB", out=tmp_path / "events.parquet")
    slots = 2 * years * 366 + 3 * 5 if years else 4 * 366
    assert estimate.n_tiles >= 3600 * 7200 * slots * 8 / 2**27
    assert estimate.baseline_and_mask_bytes >= 3600 * 7200 / estimate.n_tiles * slots * 8
    assert estimate.baseline_and_mask_bytes <= 2**27
    assert estimate.feasible and estimate.estimated_peak_rss_bytes <= 2**30

# From test_v1_m4_perf_plan.py
def test_climatology_tile_reserves_grid_and_masks(monkeypatch):
    from marine_extremes import baselines

    data = _grid().astype("f8")
    outputs = 12 * 366 * 3 * 8
    mask = xr.ones_like(data, dtype=bool)
    minimum = (2 * 64 * 8 + 16 + 366 * 3 * 8) * 3 // 2
    with pytest.raises(MemoryError, match="minimum tile"):
        mx.compute_climatology(data, mask=mask, memory_limit=outputs + mask.size + minimum - 1)

    sizes = []
    load = baselines.load_tile_as_pixels_x_time

    def record(opened, tile, *args, **kwargs):
        sizes.append(tile.n_pixels)
        return load(opened, tile, *args, **kwargs)

    monkeypatch.setattr(baselines, "load_tile_as_pixels_x_time", record)
    mx.compute_climatology(data, mask=mask, memory_limit=outputs + mask.size + minimum)
    assert sizes == [1] * 12

# From test_v1_m4_perf_plan.py
def test_plan_defers_lazy_scalar_ordering():
    da = pytest.importorskip("dask.array")
    from dask import delayed

    calls = []

    @delayed
    def high():
        calls.append(True)
        return np.array(1.)

    base = mx.FixedThreshold(xr.DataArray(da.from_delayed(high(), shape=(), dtype=float)), 2.)
    estimate = mx.plan(_grid(), event="both", baseline=base)
    assert not calls and any("scalar threshold" in warning for warning in estimate.warnings)
    with pytest.raises(ValueError, match="threshold_high"):
        mx.detect(_grid(), event="both", baseline=base)
    assert calls

# From test_v1_m4_perf_plan.py
def test_lazy_execution_layout_and_alignment(monkeypatch):
    from marine_extremes import execution

    da = pytest.importorskip("dask.array")
    data = xr.DataArray(da.zeros((5, 10000, 10000), chunks=(5, 10000, 10000)), dims=("time", "y", "x"),
                        coords={"time": xr.date_range("2001", periods=5)})
    data.encoding.update(original_shape=data.shape, preferred_chunks={"y": 1, "x": 1})
    opened = streaming.open_data_input(data)
    flat = execution._TileLayout(opened, 3, (9998, 10005))
    assert json.dumps([tile.flat_end for tile in flat]) == "[10000, 10003, 10005]"
    layout = execution._TileLayout(opened, 1, None)
    assert len(layout) == 100_000_000
    assert layout[0].flat_start == 0 and layout[-1].flat_end == len(layout)
    monkeypatch.setattr(execution, "direct_reader_limits", lambda *a, **kw: (1, 0, ""))
    monkeypatch.setattr(execution._TileLayout, "__iter__", lambda self: pytest.fail("enumerated tiles"))
    assert execution.choose_io_strategy(opened, "auto", None, 100, 1, layout)[0] == "tile"
    data.encoding["preferred_chunks"]["x"] = 2
    assert execution.choose_io_strategy(opened, "auto", None, 100, 1, layout)[0] == "preread"

_SCHEDULER_ENV_VARS = (
    "SLURM_MEM_PER_NODE",
    "SLURM_MEM_PER_CPU",
    "SLURM_CPUS_PER_TASK",
    "SLURM_CPUS_ON_NODE",
    "SLURM_NTASKS_PER_NODE",
    "SLURM_TASKS_PER_NODE",
    "SLURM_NODEID",
    "SLURM_STEP_NUM_TASKS",
    "PBS_RESC_MEM",
    "PBS_NP",
    "NCPUS",
    "OMPI_COMM_WORLD_LOCAL_SIZE",
    "PMI_LOCAL_SIZE",
)

def _clear_scheduler_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for var in _SCHEDULER_ENV_VARS:
        monkeypatch.delenv(var, raising=False)

def _forbid_cgroup_reads(monkeypatch: pytest.MonkeyPatch) -> None:

    def raise_oserror(self: Path, **kwargs: Any) -> str:
        raise OSError('no cgroup fixture')
    monkeypatch.setattr(_r01g03release_runtime.Path, 'read_text', raise_oserror)

def _patch_meminfo(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, meminfo_kb: int) -> None:
    meminfo = tmp_path / 'meminfo'
    meminfo.write_text(f'MemTotal: {meminfo_kb} kB\nMemAvailable: {meminfo_kb} kB\n', encoding='ascii')
    real_open = builtins.open

    def fake_open(file: Any, *args: Any, **kwargs: Any) -> Any:
        if str(file) == '/proc/meminfo':
            return real_open(meminfo, *args, **kwargs)
        return real_open(file, *args, **kwargs)
    monkeypatch.setattr(builtins, 'open', fake_open)

# From test_v1_r01_g03_release.py
def test_r01_pbs_resc_mem_cap_smaller_than_floor_is_hard_ceiling(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _clear_scheduler_env(monkeypatch)
    _patch_meminfo(monkeypatch, tmp_path, 64 * 1024 * 1024)
    _forbid_cgroup_reads(monkeypatch)
    monkeypatch.setenv('PBS_RESC_MEM', '256mb')
    allowed = _r01g03release_runtime.parse_memory_limit('auto')
    assert 0 < allowed <= 256 * 1024 ** 2
    assert allowed == int(256 * 1000 ** 2 * 0.8)
    probe = _r01g03release_runtime.probe_host_resources()
    assert set(probe) == {'avail_bytes', 'hard_cap_bytes', 'scheduler_cap_bytes', 'cgroup_cap_bytes', 'auto_budget_bytes', 'cpu_quota', 'nofile_soft', 'nofile_hard'}
    assert probe['avail_bytes'] == 64 * 1024 ** 3
    assert probe['scheduler_cap_bytes'] == 256 * 1000 ** 2
    assert probe['cgroup_cap_bytes'] is None
    assert probe['hard_cap_bytes'] == 256 * 1000 ** 2
    assert probe['auto_budget_bytes'] == allowed

# From test_v1_r01_g03_release.py
def test_r01_cgroup_cap_precedence_and_kernel_sentinels(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _clear_scheduler_env(monkeypatch)
    _patch_meminfo(monkeypatch, tmp_path, 64 * 1024 * 1024)
    monkeypatch.setenv('SLURM_MEM_PER_NODE', '1024')
    cgroup_values = {'/sys/fs/cgroup/memory.max': 'max\n', '/sys/fs/cgroup/memory/memory.limit_in_bytes': '9223372036854771712\n'}

    def fake_read_text(self: Path, **kwargs: Any) -> str:
        key = str(self)
        if key in cgroup_values:
            return cgroup_values[key]
        raise OSError(key)
    monkeypatch.setattr(_r01g03release_runtime.Path, 'read_text', fake_read_text)
    probe = _r01g03release_runtime.probe_host_resources()
    assert probe['cgroup_cap_bytes'] is None
    assert probe['scheduler_cap_bytes'] == 1024 * 1024 ** 2
    assert probe['hard_cap_bytes'] == 1024 * 1024 ** 2
    assert probe['auto_budget_bytes'] == int(1024 * 1024 ** 2 * 0.8)
    cgroup_values['/sys/fs/cgroup/memory.max'] = '536870912\n'
    probe = _r01g03release_runtime.probe_host_resources()
    assert probe['cgroup_cap_bytes'] == 512 * 1024 ** 2
    assert probe['hard_cap_bytes'] == 512 * 1024 ** 2
    assert probe['auto_budget_bytes'] == int(512 * 1024 ** 2 * 0.8)
    assert probe['auto_budget_bytes'] <= probe['hard_cap_bytes']

# From test_v1_r01_g03_release.py
def test_r01_hard_cap_never_exceeded_when_available_memory_is_tiny(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _clear_scheduler_env(monkeypatch)
    _patch_meminfo(monkeypatch, tmp_path, 1000)
    _forbid_cgroup_reads(monkeypatch)
    monkeypatch.setenv('SLURM_MEM_PER_NODE', '4096')
    allowed = _r01g03release_runtime.parse_memory_limit('auto')
    assert 0 < allowed <= 1000 * 1024
    assert allowed == int(1000 * 1024 * 0.8)

# From test_v1_r01_g03_release.py
@pytest.mark.parametrize('value', [True, False, 0, -1, float('nan'), float('inf'), float('-inf'), 'nan', 'inf', '1' * 400 + 'GB', '-1GB', '0', 'automatic', None, object()])
def test_r01_parse_memory_limit_rejects_invalid_values(value: Any) -> None:
    with pytest.raises(ValueError):
        _r01g03release_runtime.parse_memory_limit(value)

# From test_v1_r01_g03_release.py
def test_r01_nested_cgroup_usage_and_multitask_quotas(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _clear_scheduler_env(monkeypatch)
    _patch_meminfo(monkeypatch, tmp_path, 64 * 1024 * 1024)
    gib = 1024 ** 3
    cgroup_files = {'/proc/self/cgroup': '0::/kubepods.slice/pod123\n', '/sys/fs/cgroup/memory.max': 'max\n', '/sys/fs/cgroup/kubepods.slice/memory.max': str(10 * gib) + '\n', '/sys/fs/cgroup/kubepods.slice/memory.current': str(9 * gib) + '\n', '/sys/fs/cgroup/kubepods.slice/pod123/memory.max': 'max\n'}

    def fake_read_text(self: Path, **kwargs: Any) -> str:
        key = str(self)
        if key in cgroup_files:
            return cgroup_files[key]
        raise OSError(key)
    monkeypatch.setattr(_r01g03release_runtime.Path, 'read_text', fake_read_text)
    probe = _r01g03release_runtime.probe_host_resources()
    assert probe['cgroup_cap_bytes'] == 10 * gib
    assert probe['avail_bytes'] == 1 * gib
    assert probe['auto_budget_bytes'] == _r01g03release_runtime._auto_memory_bytes() == int(1 * gib * 0.8)
    monkeypatch.setenv('SLURM_MEM_PER_NODE', '0MB')
    monkeypatch.setenv('SLURM_MEM_PER_CPU', '512')
    assert _r01g03release_runtime._scheduler_memory_bytes() is None
    _clear_scheduler_env(monkeypatch)
    monkeypatch.setattr(_r01g03release_runtime.os, 'cpu_count', lambda: 64)
    if hasattr(_r01g03release_runtime.os, 'sched_getaffinity'):
        monkeypatch.setattr(_r01g03release_runtime.os, 'sched_getaffinity', lambda pid: set(range(32)))
    monkeypatch.setenv('SLURM_NTASKS_PER_NODE', '4')
    monkeypatch.setenv('SLURM_CPUS_ON_NODE', '32')
    assert _r01g03release_runtime._cpu_quota() == 8
    _clear_scheduler_env(monkeypatch)
    monkeypatch.setenv('PBS_NP', '56')
    monkeypatch.setenv('PBS_NUM_NODES', '2')
    assert _r01g03release_runtime._cpu_quota() == 28

# From test_v1_r01_g03_release.py
def test_r01_unconstrained_auto_budget_unchanged(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _clear_scheduler_env(monkeypatch)
    _forbid_cgroup_reads(monkeypatch)
    _patch_meminfo(monkeypatch, tmp_path, 64 * 1024 * 1024)
    assert _r01g03release_runtime.parse_memory_limit('auto') == int(64 * 1024 ** 3 * 0.8)

# From test_v1_r01_g03_release.py
@pytest.mark.parametrize('variable', ['SLURM_CPUS_ON_NODE', 'PBS_NP', 'NCPUS'])
def test_node_quota_before_rank_affinity(monkeypatch, variable):
    _clear_scheduler_env(monkeypatch)
    monkeypatch.setenv('PBS_NUM_NODES', '1')
    monkeypatch.setenv('OMPI_COMM_WORLD_LOCAL_SIZE', '4')
    monkeypatch.setenv(variable, '32')
    for pinned in (8, 32, 4):
        monkeypatch.setattr(_r01g03release_runtime.os, 'sched_getaffinity', lambda pid, n=pinned: set(range(n)), raising=False)
        assert _r01g03release_runtime._cpu_quota() == min(8, pinned)

# From test_v1_r1_core_runtime_config_fixes.py
def test_r1_m03_cgroup_auto_budget_ignores_reclaimable_page_cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cg = tmp_path / 'cg'
    cg.mkdir()
    gib = 1024 ** 3
    (cg / 'memory.max').write_text(str(64 * gib), encoding='ascii')
    (cg / 'memory.current').write_text(str(63 * gib), encoding='ascii')
    (cg / 'memory.stat').write_text(f'anon {3 * gib}\nfile {60 * gib}\n', encoding='ascii')
    monkeypatch.setattr(_r1coreruntimeconfigfixes_runtime, '_cgroup_memory_dirs', lambda: [(cg, 'memory.max', 'memory.current')])
    cap, avail = _r1coreruntimeconfigfixes_runtime._cgroup_memory_limits()
    assert cap == 64 * gib
    assert avail == 61 * gib
    budget = _r1coreruntimeconfigfixes_runtime._compute_auto_memory_budget(avail, cap)
    assert budget == int(61 * gib * 0.8)

# From test_v1_r1_core_runtime_config_fixes.py
def test_r1_m04_zarr_dir_fingerprint_skips_chunk_files(tmp_path: Path) -> None:
    store = tmp_path / 'big.zarr'
    (store / 'sst' / 'c' / '0').mkdir(parents=True)
    (store / 'zarr.json').write_text('{"zarr_format": 3, "node_type": "group"}', encoding='utf-8')
    (store / 'sst' / 'zarr.json').write_text('{"zarr_format": 3, "node_type": "array"}', encoding='utf-8')
    for i in range(200):
        (store / 'sst' / 'c' / '0' / str(i)).write_bytes(b'x')
    fp1 = _files([store])
    assert len(fp1) == 1 and fp1[0][1] == 'zarr_meta_sha256'
    (store / 'sst' / 'c' / '0' / '999').write_bytes(b'y')
    fp2 = _files([store])
    assert fp2 == fp1
    (store / 'sst' / 'zarr.json').write_text('{"zarr_format": 3, "node_type": "array", "v": 2}', encoding='utf-8')
    fp3 = _files([store])
    assert fp3 != fp1

# From test_v1_r1_core_runtime_config_fixes.py
def test_r1_m12_tile_sizing_accounts_for_high_frequency_events() -> None:
    cap_normal = estimate_max_tile_pixels(1024 ** 3, 0, 1000, return_clim=False, return_intensity_ts=False, return_daily_category_ts=False, return_event_category_ts=False, extra_curves_count=3, n_input_time=1000, min_duration=5, n_event_dirs=1)
    cap_dense = estimate_max_tile_pixels(1024 ** 3, 0, 1000, return_clim=False, return_intensity_ts=False, return_daily_category_ts=False, return_event_category_ts=False, extra_curves_count=3, n_input_time=1000, min_duration=1, n_event_dirs=2)
    assert cap_dense < 10000
    assert cap_dense < cap_normal

# From test_v1_r1_core_runtime_config_fixes.py
def test_r1_m16_float32_spool_handle_hash_distinct_from_float64(tmp_path: Path) -> None:
    time = pd.date_range('2000-01-01', periods=365, freq='D')
    da_f64 = xr.DataArray(np.full((365, 2, 2), 20.0 + 1e-08, dtype=np.float64), dims=('time', 'lat', 'lon'), coords={'time': time, 'lat': [0.0, 1.0], 'lon': [10.0, 11.0]}, name='sst')
    ref_f64 = xr.full_like(da_f64, 19.0, dtype=np.float64)
    base = mx.FixedBaseline(clim_data=ref_f64)
    r_direct = mx.detect(da_f64, baseline=base, working_dtype='auto')
    with mx.open_spool(da_f64, working_dtype='float32', spool_dir=tmp_path) as sp:
        r_spool = mx.detect(sp, baseline=base, working_dtype='auto')
    assert r_spool.metadata['experiment_hash'] != r_direct.metadata['experiment_hash']
    r_direct.close()
    r_spool.close()

# From test_v1_r1_core_runtime_config_fixes.py
def test_r1_s02_and_s04_flat_shard_bounded_preread_and_stale_spool_sweep(tmp_path: Path) -> None:
    time = pd.date_range('2000-01-01', periods=30, freq='D')
    da = xr.DataArray(np.arange(30 * 2 * 6, dtype=np.float32).reshape(30, 2, 6), dims=('time', 'lat', 'lon'), coords={'time': time, 'lat': [0.0, 1.0], 'lon': np.arange(6, dtype=float)}, name='sst')
    nc = tmp_path / 'flat.nc'
    da.to_netcdf(nc)
    r_tile = mx.detect(nc, baseline=mx.FixedBaseline('2000', '2000'), shard='2/4', io_strategy='tile', return_clim=True)
    r_pre = mx.detect(nc, baseline=mx.FixedBaseline('2000', '2000'), shard='2/4', io_strategy='preread', return_clim=True)
    r_sp = mx.detect(nc, baseline=mx.FixedBaseline('2000', '2000'), shard='2/4', io_strategy='transpose_spool', spool_dir=tmp_path, return_clim=True)
    assert np.allclose(r_tile.clim.values, r_pre.clim.values, equal_nan=True)
    assert np.allclose(r_tile.clim.values, r_sp.clim.values, equal_nan=True)
    r_tile.close()
    r_pre.close()
    r_sp.close()
    stale = tmp_path / '.mx_spool_old_crash'
    stale.mkdir()
    old_t = 1000000000.0
    os.utime(stale, (old_t, old_t))
    cached = tmp_path / '.mx_spool_cached_keep'
    cached.mkdir()
    (cached / 'manifest.json').write_text('{}', encoding='utf-8')
    os.utime(cached, (old_t, old_t))
    removed = _r1coreruntimeconfigfixes_runtime.sweep_stale_spools(tmp_path)
    assert removed == 1
    assert not stale.exists()
    assert cached.exists()

# From test_v1_r1_io_sharding_fixes.py
def test_stale_sweep_excludes_locked_fresh_and_unrelated_files(tmp_path):
    target = tmp_path / "result.nc"
    old, locked, fresh, staged = [common._staging_path(target, object()) for _ in range(4)]
    other = common._staging_path(tmp_path / "result.mat", object())
    for path in (old, locked, fresh, staged, other):
        path.write_text("data")
        if path != fresh:
            os.utime(path, (1, 1))
    with common._output_lock(locked):
        common.publish_staged_outputs([(staged, target)])
    assert not old.exists()
    assert all(p.exists() for p in (target, locked, fresh, other))

# From test_v1_r1_io_sharding_fixes.py
def test_stale_sweep_skips_direct_file_lock(tmp_path):
    fcntl = pytest.importorskip("fcntl")
    target = tmp_path / "result.nc"
    locked = common._staging_path(target, object())
    with locked.open("wb") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        os.utime(locked, (1, 1))
        common._sweep_stale_stages(target.parent, {(target.stem, target.suffix)}, set())
        assert locked.exists()

def _assert_same_result(actual, expected) -> None:
    pd.testing.assert_frame_equal(actual.events.to_pandas(), expected.events.to_pandas(), check_exact=True)
    for name in ("clim", "thresh_high", "n_valid"):
        left, right = getattr(actual, name), getattr(expected, name)
        if left is not None or right is not None:
            np.testing.assert_array_equal(left.values, right.values)

def _r2coreruntimegeofixes_grid(*, n_time: int=40, n_lat: int=4, n_lon: int=2, dtype=np.float64) -> xr.DataArray:
    values = np.arange(n_time * n_lat * n_lon, dtype=dtype).reshape(n_time, n_lat, n_lon)
    values = dtype(20) + np.sin(values / 17)
    return xr.DataArray(values, dims=('time', 'lat', 'lon'), coords={'time': pd.date_range('2000-01-01', periods=n_time), 'lat': np.arange(n_lat, dtype=float), 'lon': np.arange(n_lon, dtype=float) + 100}, name='sst')

# From test_v1_r2_core_runtime_geo_fixes.py
def test_r2_01_flat_shard_preread_uses_baked_absolute_mask_rows(tmp_path: Path) -> None:
    data = _r2coreruntimegeofixes_grid(n_lat=2, n_lon=6)
    mask = np.ones((2, 6), dtype=bool)
    mask[1, 2] = False
    mask[0, 5] = False
    for shard in range(4):
        options = dict(baseline=mx.FixedThreshold(20.0), mask=mask, region={'lon': [100, 103]}, shard=(shard, 4), return_clim=True, min_duration=1)
        with mx.detect(data, io_strategy='tile', **options) as expected:
            with mx.detect(data, io_strategy='preread', **options) as actual:
                assert actual.metadata['timing_breakdown']['io_strategy'] == 'preread'
                _assert_same_result(actual, expected)
    assert not list(tmp_path.iterdir())

# From test_v1_r2_core_runtime_geo_fixes.py
def test_r2_02_packed_auto_spool_matches_zarr_region_identity(tmp_path: Path) -> None:
    path = tmp_path / 'packed.nc'
    _r2coreruntimegeofixes_grid().to_netcdf(path, encoding={'sst': {'dtype': 'int16', 'scale_factor': 0.01, 'add_offset': 20.0}})
    baseline = mx.FixedThreshold(20.0)
    store = mx.init_zarr_output(path, tmp_path / 'packed.zarr', shard_count=2, baseline=baseline)
    for rank in range(2):
        with mx.open_spool(path, shard=(rank, 2), spool_dir=tmp_path / f'spool-{rank}') as spool:
            assert not spool.forced_float32
            with mx.detect(spool, baseline=baseline, shard=(rank, 2), out=store, zarr_region=True, return_clim=True):
                pass

# From test_v1_r2_core_runtime_geo_fixes.py
def test_r2_02_f32_spool_with_f64_external_climatology_matches_zarr(tmp_path: Path) -> None:
    data = _r2coreruntimegeofixes_grid()
    clim = mx.compute_climatology(data, baseline=mx.FixedBaseline('2000', '2000'))
    external = mx.ExternalClimatology.from_dataset(clim)
    with mx.open_spool(data, working_dtype='float32', spool_dir=tmp_path / 'init-spool') as full_spool:
        store = mx.init_zarr_output(full_spool, tmp_path / 'external.zarr', shard_count=2, baseline=external, working_dtype='auto')
    for rank in range(2):
        with mx.open_spool(data, working_dtype='float32', shard=(rank, 2), spool_dir=tmp_path / f'worker-{rank}') as spool:
            with mx.detect(spool, baseline=external, working_dtype='auto', shard=(rank, 2), out=store, zarr_region=True, return_clim=True):
                pass

def _write_v3_array(path: Path, chunks: dict[str, bytes]) -> None:
    (path / 'sst').mkdir(parents=True)
    (path / 'zarr.json').write_text('{"zarr_format":3,"node_type":"group"}')
    (path / 'sst' / 'zarr.json').write_text('{"zarr_format":3,"node_type":"array"}')
    for name, content in chunks.items():
        chunk = path / 'sst' / name
        chunk.parent.mkdir(parents=True, exist_ok=True)
        chunk.write_bytes(content)

def _zarr_identity(path: Path) -> str:
    return spool_cache._files([path], include_zarr_chunks=True)[0][2]

# From test_v1_r2_core_runtime_geo_fixes.py
def test_r2_03_v3_slash_chunk_overwrite_invalidates_identity(tmp_path: Path) -> None:
    _write_v3_array(tmp_path / 'v3.zarr', {'c/0/0/0': b'before'})
    before = _zarr_identity(tmp_path / 'v3.zarr')
    (tmp_path / 'v3.zarr' / 'sst' / 'c' / '0' / '0' / '0').write_bytes(b'after!')
    assert _zarr_identity(tmp_path / 'v3.zarr') != before

# From test_v1_r2_core_runtime_geo_fixes.py
def test_r2_03_v2_chunk_and_variable_named_c_are_hashed(tmp_path: Path) -> None:
    root = tmp_path / 'v2.zarr'
    for variable in ('sst', 'c'):
        (root / variable).mkdir(parents=True)
        (root / variable / '.zarray').write_text('{"zarr_format":2}')
        (root / variable / '0.0').write_bytes(b'before')
    (root / '.zgroup').write_text('{"zarr_format":2}')
    before = _zarr_identity(root)
    (root / 'sst' / '0.0').write_bytes(b'after!')
    assert _zarr_identity(root) != before
    before = _zarr_identity(root)
    (root / 'c' / '0.0').write_bytes(b'after!')
    assert _zarr_identity(root) != before

# From test_v1_r2_core_runtime_geo_fixes.py
def test_r2_03_overwrite_after_16384_chunks_invalidates_identity(tmp_path: Path) -> None:
    root = tmp_path / 'large.zarr'
    _write_v3_array(root, {'c/0': b'a', 'c/99999': b'b'})
    chunks = root / 'sst' / 'c'
    for i in range(1, 16384):
        (chunks / str(i)).hardlink_to(chunks / '0')
    before = _zarr_identity(root)
    (chunks / '99999').write_bytes(b'c')
    assert _zarr_identity(root) != before

# From test_v1_r2_core_runtime_geo_fixes.py
@pytest.mark.parametrize('lazy', [False, True])
def test_r2_04_external_threshold_validity_attrs_change_baseline_identity(lazy: bool) -> None:
    threshold = xr.DataArray(np.full((2, 3), 20.0), dims=('lat', 'lon'), name='threshold')
    if lazy:
        threshold = threshold.chunk({})
    base = mx.FixedThreshold(threshold_high=threshold, climatology=10.0)
    before = spool_cache.baseline_identity(base, None)
    threshold.attrs['valid_range'] = [2, 30]
    assert spool_cache.baseline_identity(base, None) != before

# From test_v1_r2_core_runtime_geo_fixes.py
def test_r2_05_cgroup_v2_counts_shmem_and_nonreclaimable_file(tmp_path: Path, monkeypatch) -> None:
    gib = 1024 ** 3
    (tmp_path / 'memory.max').write_text(str(8 * gib))
    (tmp_path / 'memory.current').write_text(str(7 * gib))
    (tmp_path / 'memory.stat').write_text(f'anon {gib}\nshmem {6 * gib}\nfile {6 * gib}\ninactive_file 0\nactive_file 0\n')
    monkeypatch.setattr(_r2coreruntimegeofixes_runtime, '_cgroup_memory_dirs', lambda: [(tmp_path, 'memory.max', 'memory.current')])
    cap, available = _r2coreruntimegeofixes_runtime._cgroup_memory_limits()
    assert cap == 8 * gib
    assert available is not None and available <= gib

# From test_v1_r2_core_runtime_geo_fixes.py
def test_r2_06_locked_live_spool_survives_stale_sweep(tmp_path: Path, monkeypatch) -> None:
    root = tmp_path / 'spools'
    root.mkdir()
    with mx.open_spool(_r2coreruntimegeofixes_grid(n_lat=2), spool_dir=root):
        live = next(root.glob('.mx_spool_*'))
        abandoned = root / '.mx_spool_abandoned'
        abandoned.mkdir()
        (abandoned / '.mx.lock').write_bytes(b'\x00')
        (abandoned / 'tile.bin').write_bytes(b'old')
        old = time.time() - 26 * 3600
        for directory in (live, abandoned):
            for path in (directory, *directory.iterdir()):
                os.utime(path, (old, old))
        monkeypatch.setattr(time, 'time', lambda: old + 26 * 3600)
        _r2coreruntimegeofixes_runtime.resolve_spool_root(root, None, 1)
        assert live.is_dir()
        assert not abandoned.exists()

# From test_v1_r2_core_runtime_geo_fixes.py
def test_r2_07_event_budget_allows_zero_directions_and_bounds_dense_events() -> None:
    common = dict(n_clim_time=400, n_det_time=400, return_clim=True, return_intensity_ts=True, return_daily_category_ts=True, return_event_category_ts=True, input_itemsize=8)
    dense = _r2coreruntimegeofixes_streaming.estimate_max_tile_pixels(8 * 1024 ** 2, n_event_dirs=2, **common)
    no_events = _r2coreruntimegeofixes_streaming.estimate_max_tile_pixels(8 * 1024 ** 2, n_event_dirs=0, **common)
    assert dense >= 1
    assert no_events > dense

# From test_v1_r2_core_runtime_geo_fixes.py
@pytest.mark.parametrize('fraction', [0.75, 0.8, 0.85])
def test_r2_07_explicit_preread_never_plans_over_budget(fraction: float, monkeypatch) -> None:
    data = _r2coreruntimegeofixes_grid(n_time=120, n_lat=32, n_lon=16)
    array_bytes = data.size * np.dtype(np.float64).itemsize
    budget = int(array_bytes / fraction)
    budgets = []
    estimate = _r2coreruntimegeofixes_streaming.estimate_max_tile_pixels

    def record_budget(memory_limit_bytes, *args, **kwargs):
        budgets.append(memory_limit_bytes)
        return estimate(memory_limit_bytes, *args, **kwargs)
    monkeypatch.setattr(_r2coreruntimegeofixes_streaming, 'estimate_max_tile_pixels', record_budget)
    plan = mx.plan(data, baseline=mx.FixedThreshold(20.0), io_strategy='preread', memory_limit=budget, return_clim=False, return_intensity=False, return_daily_category=False, return_event_category=False)
    assert plan.feasible
    assert budgets[-1] == budget - array_bytes
    assert plan.estimated_peak_rss_bytes <= budget

# From test_v1_r2_core_runtime_geo_fixes.py
def test_r2_07_flat_shard_preread_plan_is_feasible() -> None:
    plan = mx.plan(_r2coreruntimegeofixes_grid(n_lat=2, n_lon=6), baseline=mx.FixedThreshold(20.0), io_strategy='preread', shard='3/4', memory_limit='8MiB')
    assert plan.feasible

# From test_v1_r2_core_runtime_geo_fixes.py
def test_r2_08_full_grid_threshold_slices_region_before_shard() -> None:
    data = _r2coreruntimegeofixes_grid()
    threshold = xr.DataArray(np.full(data.shape[1:], 20.0), dims=('lat', 'lon'), coords={'lat': data.lat, 'lon': data.lon})
    baseline = mx.FixedThreshold(threshold_high=threshold, climatology=10.0)
    region = {'lat': [1, 2]}
    with mx.detect(data, baseline=baseline, region=region, return_clim=True) as expected:
        parts = []
        for rank in range(2):
            part = mx.detect(data, baseline=baseline, region=region, shard=(rank, 2), return_clim=True)
            parts.append(part)
        actual_events = pd.concat([part.events.to_pandas() for part in parts], ignore_index=True)
        expected_events = expected.events.to_pandas()
        by = ['date_start', 'lat', 'lon']
        pd.testing.assert_frame_equal(actual_events.sort_values(by).reset_index(drop=True), expected_events.sort_values(by).reset_index(drop=True), check_exact=True)
        for part in parts:
            part.close()

# From test_v1_r2_core_runtime_geo_fixes.py
def test_r2_11_large_heatwaver_moving_plan_is_bounded() -> None:
    data = _r2coreruntimegeofixes_grid(n_time=45 * 365, n_lat=2, n_lon=2, dtype=np.float32)
    plan = mx.plan(data, baseline=mx.MovingBaseline(window_years=1), compat='heatwaveR', window_half_width=16500, memory_limit='64MiB', return_clim=False, return_intensity_ts=False)
    assert plan.feasible

# From test_v1_r2_core_runtime_geo_fixes.py
def test_r2_12_release_tile_is_indexed_not_quadratic(tmp_path: Path) -> None:
    store = TileSpoolStore.__new__(TileSpoolStore)
    store.cache_path = None
    store._cached_strip = None
    paths = []
    for index in range(128):
        path = tmp_path / f'{index}.bin'
        path.touch()
        paths.append(path)
    store._tile_paths = {i: (paths[i], 1) for i in range(128)}
    store._strips = [(i, i + 1, paths[i]) for i in range(128)]
    store._strip_indices = {i: i for i in range(128)}
    strips = store._strips
    for index in range(128):
        store.release_tile(index)
    assert store._strips is strips and len(store._strips) == 128
    assert not store._tile_paths and (not store._strip_indices)
    assert not any(path.exists() for path in paths)

OPTIONS = dict(
    baseline=mx.FixedThreshold(0), return_clim=False, return_intensity_ts=True, return_daily_category_ts=False
)

@pytest.fixture
def grid():
    return make_grid_da(shape=(4, 3)).isel(time=slice(12)).assign_coords(lat=np.arange(4))

# From test_v1_r2_io_sharding_parity_fixes.py
def test_live_zarr_stage_survives_stale_sweep_and_publishes(tmp_path, grid):
    target = tmp_path / "live.zarr"
    with mx.detect(grid, **OPTIONS) as result:
        spec = common.OutputSpec.from_result(result, "zarr")[0]
        writer = _ZarrWriter(target, spec)
        try:
            tile = next(iter(iter_spatial_tiles(spec.spatial_dims, spec.spatial_shape, 12)))
            writer.write_grid_tile("intensity_ts", tile, result.intensity_ts.values, 1)
            # Nested chunk writes never touch the staging root mtime: a >24h-old directory looks abandoned.
            os.utime(writer._tmp_path, (1, 1))
            stage = writer._tmp_path

            competitor = common._staging_path(target, object())  # a concurrent publisher on the same target
            competitor.mkdir()
            (competitor / ".zgroup").write_text('{"zarr_format": 2}')
            common.publish_staged_outputs([(competitor, target)])
            assert stage.is_dir(), "a live writer's staging directory was swept"
            shutil.rmtree(target)  # the competitor won the destination; the live writer republishes below

            writer.finalize(None, np.zeros(int(np.prod(spec.spatial_shape)) + 1, dtype=np.int64))
        finally:
            writer.close()
        expected = np.asarray(result.intensity_ts.values)

    reopened = mx.open(target)
    assert np.array_equal(np.asarray(reopened.intensity_ts.values), expected)
    recorded = json.loads(zarr.open_group(target, mode="r").attrs["marine_extremes_grid_chunks"])
    chunks = [rel for entries in recorded.values() for rel, _size in entries]
    assert chunks and all((target / rel).is_file() for rel in chunks)
    assert not list(tmp_path.glob(".live.zarr.tmp.*")), "staging leftovers after publish"

# From test_v1_r2_io_sharding_parity_fixes.py
def test_abandoned_stage_of_dead_pid_is_swept(tmp_path):
    target = tmp_path / "out.zarr"
    dead_pid = 2**31 - 1  # above any kernel pid_max: os.kill(pid, 0) raises ProcessLookupError
    stage = common._staging_path(target, object())
    stage.mkdir()
    abandoned = stage.with_name(stage.name.replace(f".tmp.{os.getpid()}.", f".tmp.{dead_pid}."))
    stage.rename(abandoned)
    os.utime(abandoned, (1, 1))

    other = common._staging_path(target, object())
    other.write_bytes(b"new")
    common.publish_staged_outputs([(other, target)])
    assert not abandoned.exists()
    assert target.read_bytes() == b"new"

# From test_v1_r2_io_sharding_parity_fixes.py
@pytest.mark.parametrize(("auto_limit", "expected"), [(10 * 2**30, 2**29), (64 * 2**20, 64 * 2**20)])
def test_save_tile_budget_skips_event_dirs_and_caps(tmp_path, grid, monkeypatch, auto_limit, expected):
    seen = {}

    def fake_estimate(mem_bytes, *args, **kwargs):
        seen.update(mem_bytes=mem_bytes, args=args)
        return 4

    monkeypatch.setattr(streaming_mod, "estimate_max_tile_pixels", fake_estimate)
    monkeypatch.setattr(runtime_mod, "parse_memory_limit", lambda spec: auto_limit if spec == "auto" else 2**29)
    with mx.detect(grid, **OPTIONS) as result:
        result.save(tmp_path / "copy.zarr")
    assert seen["args"][0] == 0  # n_event_dirs: save() streams events instead of detecting them
    assert seen["mem_bytes"] == expected
    assert (tmp_path / "copy.zarr").is_dir()

# From test_v1_rc2_io_geo.py
def test_reader_uses_one_allowance(monkeypatch):
    mib = 1024 ** 2
    da = SimpleNamespace(_in_memory=False, encoding={'_mx_source_paths': [Path('a.nc')]}, sizes={'time': 128}, nbytes=128 * mib)
    opened = SimpleNamespace(da=da, source_file_count=128, time_dim='time')
    monkeypatch.setenv('MX_SPOOL_WORKERS', '8')
    monkeypatch.setattr(_rc2iogeo_runtime, 'pool_cpu_count', lambda: 8)
    monkeypatch.setattr(_rc2iogeo_spool, 'detect_compressed_fullframe_netcdf', lambda *_: False)
    monkeypatch.setattr(Path, 'read_text', lambda self: '0 0')
    resources = {'avail_bytes': 4096 * mib, 'hard_cap_bytes': 512 * mib}
    assert _rc2iogeo_spool.direct_reader_limits(opened, 4096 * mib, da.nbytes, resources=resources)[:2] == (1, 0)
    resources['hard_cap_bytes'] = 4096 * mib
    assert _rc2iogeo_spool.direct_reader_limits(opened, 512 * mib, da.nbytes, resources=resources)[:2] == (1, 0)
    workers, steps, _ = _rc2iogeo_spool.direct_reader_limits(opened, 900 * mib, da.nbytes, resources=resources)
    assert workers == 2 and steps > 0
    assert 256 + workers * (256 + 8 * steps) <= 900


def test_publication_sweeps_once_and_ignores_foreign_pid(tmp_path, monkeypatch):
    from marine_extremes.io import staging

    pairs = []
    for name in ("a.nc", "b.nc"):
        target = tmp_path / name
        stage = common._staging_path(target, object())
        stage.write_bytes(b"new")
        pairs.append((stage, target))
    foreign = tmp_path / f".a.tmp.{os.getppid()}.0123456789abcdef.123.12345678.nc"
    foreign.write_bytes(b"old")
    os.utime(foreign, (1, 1))
    unrelated = tmp_path / ".a.nc.tmp.123.456.12345678"
    unrelated.write_bytes(b"keep")
    os.utime(unrelated, (1, 1))
    scans = []
    original = Path.iterdir

    def counted(path):
        scans.append(path)
        return original(path)

    monkeypatch.setattr(Path, "iterdir", counted)
    monkeypatch.setattr(staging, "_HOST_ID", "fedcba9876543210")
    common.publish_staged_outputs(pairs)
    assert scans == [tmp_path.resolve()]
    assert not foreign.exists()
    assert unrelated.exists()
    assert all(target.read_bytes() == b"new" for _, target in pairs)
