from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import xarray as xr

import marine_extremes as mx
from marine_extremes import api as api_mod
from marine_extremes import runtime as runtime_mod
from marine_extremes.spool import TileSpoolStore
from marine_extremes.streaming import SpatialTile
from tests.support.synthetic import make_grid


def test_open_spool_progress_and_prealloc_cross_strip_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    da = make_grid(n_years=4, n_lat=8, n_lon=6)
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


def test_spool_fallocate_gate_keep_open_false_cache_and_edge_layouts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:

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


def test_spool_bounded_strip_cache_streams_oversized_strip(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Oversized spool strips stream sub-columns via Rust without caching the full strip in RAM."""
    from marine_extremes import spool as spool_mod
    from marine_extremes.spool import TileSpoolStore
    from marine_extremes.streaming import open_data_input

    da = make_grid(n_years=2, n_lat=2, n_lon=4, seed=77)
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
