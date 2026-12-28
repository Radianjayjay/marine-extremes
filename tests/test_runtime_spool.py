"""Tests for memory budget auto-detection, mount/FS probing, TileSpoolStore, and SpoolHandle."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import xarray as xr
import yaml

import marine_extremes as mx
from conftest import make_grid as _make_grid
from conftest import make_sst_sic_grid as _make_sst_sic_grid
from marine_extremes import api as api_mod
from marine_extremes import runtime as runtime_mod
from marine_extremes.streaming import SpatialTile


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
