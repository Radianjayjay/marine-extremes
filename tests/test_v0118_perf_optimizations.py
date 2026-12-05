"""Regression and bit-exactness tests for v0.1.18 performance optimizations."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import xarray as xr

import marine_extremes as mx
from marine_extremes import _core


def test_find_active_rows_f32_f64_and_or() -> None:
    for dtype in (np.float32, np.float64):
        # Include >64 columns to exercise the 64-element SIMD chunk loop on all-NaN land rows
        a = np.full((7, 140), np.nan, dtype=dtype)
        a[1, 0] = 1.5
        a[3, 139] = -2.0
        a[4, 70] = np.inf  # non-finite must NOT count as active
        a[6, 65] = 0.0
        got = _core.find_active_rows(a)
        np.testing.assert_array_equal(got, np.array([1, 3, 6], dtype=np.int64))

        b = np.full((7, 5), np.nan, dtype=dtype)
        b[0, 2] = 3.0
        b[4, 1] = -0.5
        got_or = _core.find_active_rows(a, b)
        np.testing.assert_array_equal(got_or, np.array([0, 1, 3, 4, 6], dtype=np.int64))

        # 0-dim edge cases
        np.testing.assert_array_equal(_core.find_active_rows(np.empty((0, 5), dtype=dtype)), np.empty(0, dtype=np.int64))
        np.testing.assert_array_equal(_core.find_active_rows(np.empty((5, 0), dtype=dtype)), np.empty(0, dtype=np.int64))

        # Validation: mismatched nrows and non-contiguous input rejected
        with pytest.raises(ValueError, match="same number of rows"):
            _core.find_active_rows(a, np.zeros((3, 5), dtype=dtype))
        with pytest.raises(ValueError, match="C-contiguous"):
            _core.find_active_rows(np.asfortranarray(a))

    # Mixed f32 + f64 OR
    af = np.full((4, 10), np.nan, dtype=np.float32)
    af[1, 3] = 1.0
    bd = np.full((4, 8), np.nan, dtype=np.float64)
    bd[3, 7] = -1.0
    np.testing.assert_array_equal(_core.find_active_rows(af, bd), np.array([1, 3], dtype=np.int64))


def test_transpose_into_blocked_f32_f64_and_bounds() -> None:
    rng = np.random.default_rng(18)
    for dtype in (np.float32, np.float64):
        src = rng.standard_normal((137, 91)).astype(dtype)
        dst = np.full((100, 137), np.nan, dtype=dtype)
        _core.transpose_into(src, dst, 5, 10, 77)
        np.testing.assert_array_equal(dst[5:72, :], src[:, 10:77].T)
        assert np.all(np.isnan(dst[:5, :]))
        assert np.all(np.isnan(dst[72:, :]))

        # Full copy + zero-length/0-dim no-ops
        dst_full = np.empty((91, 137), dtype=dtype)
        _core.transpose_into(src, dst_full)
        np.testing.assert_array_equal(dst_full, src.T)
        _core.transpose_into(src, dst, 0, 5, 5)  # empty column slice
        _core.transpose_into(np.empty((0, 4), dtype=dtype), np.empty((4, 0), dtype=dtype))
        _core.transpose_into(np.empty((4, 0), dtype=dtype), np.empty((0, 4), dtype=dtype))

    # Error handling: dtype mismatch, out of bounds, overflow, Fortran-order, aliased, read-only dst
    with pytest.raises(ValueError, match="matching"):
        _core.transpose_into(np.zeros((4, 3), dtype=np.float32), np.zeros((3, 4), dtype=np.float64))
    with pytest.raises(ValueError, match="out of bounds"):
        _core.transpose_into(np.zeros((4, 5), dtype=np.float32), np.zeros((3, 4), dtype=np.float32), 1, 0, 5)
    with pytest.raises(ValueError, match="out of bounds"):
        _core.transpose_into(np.zeros((4, 2), dtype=np.float32), np.zeros((3, 4), dtype=np.float32), (1 << 64) - 1, 0, 2)
    with pytest.raises(ValueError, match="C-contiguous"):
        _core.transpose_into(np.asfortranarray(np.zeros((4, 3), dtype=np.float32)), np.zeros((3, 4), dtype=np.float32))
    sq = np.zeros((4, 4), dtype=np.float32)
    with pytest.raises(TypeError, match="already borrowed"):  # rust-numpy dynamic borrow rejects aliased mutable dst
        _core.transpose_into(sq, sq)
    ro = np.zeros((3, 4), dtype=np.float32)
    ro.setflags(write=False)
    with pytest.raises(TypeError, match="not writeable"):
        _core.transpose_into(np.zeros((4, 3), dtype=np.float32), ro)


def test_indexed_rows_and_moving_incremental_parity(tmp_path: Path) -> None:
    rng = np.random.default_rng(42)
    dates = pd.date_range("2000-01-01", "2014-12-31", freq="D")
    nt = len(dates)
    doy = dates.dayofyear.to_numpy()
    seasonal = 16.0 + 4.5 * np.sin(2.0 * np.pi * doy / 365.25)
    arr = np.empty((nt, 4, 5), dtype=np.float32)
    for j in range(4):
        for i in range(5):
            if (j + i) % 3 == 0:
                arr[:, j, i] = np.nan  # land pixels interspersed
            else:
                trend = 0.0002 * np.arange(nt)
                arr[:, j, i] = (seasonal + trend + rng.normal(0, 1.3, nt)).astype(np.float32)
    # Inject seasonal sea-ice NaNs & exact ties on a subset of pixels
    arr[:1500, 0, 1] = np.nan
    arr[500:700, 1, 2] = -1.8

    sic = np.zeros((nt, 4, 5), dtype=np.uint8)
    sic[2000:2600, 2, 3] = 80  # masked out by aux_max=15

    sst_path = tmp_path / "sst.nc"
    sic_path = tmp_path / "sic.nc"
    coords = {"time": dates, "lat": np.arange(4, dtype=np.float32), "lon": np.arange(5, dtype=np.float32)}
    xr.Dataset({"sst": (("time", "lat", "lon"), arr)}, coords=coords).to_netcdf(sst_path)
    xr.Dataset({"sic": (("time", "lat", "lon"), sic)}, coords=coords).to_netcdf(sic_path)

    ds_sst = xr.open_dataset(sst_path)
    ds_sic = xr.open_dataset(sic_path)
    try:
        sst_da = ds_sst["sst"]
        sic_da = ds_sic["sic"]
        mask = mx.build_mask(
            sst_da,
            aux=sic_da,
            aux_max=15,
            aux_nan_as_valid=True,
            valid_range=(-5.0, 45.0),
        )
        assert isinstance(mask, mx.LazyMask)

        # Compare direct tile read vs open_spool (time_first + posix_fallocate + transpose_into)
        # across FixedBaseline (sub-period + full), DetrendedBaseline, and MovingBaseline (clamp + shrink, type5 + type7).
        baselines = [
            ("fixed_full", mx.FixedBaseline("2000-01-01", "2010-12-31"), None, "standard", "percentile"),
            ("fixed_sub", mx.FixedBaseline("2000-01-01", "2008-12-31"), ("2006-01-01", "2014-12-31"), "m_mhw", "percentile"),
            ("detrend", mx.DetrendedBaseline("linear", "2000-01-01", "2010-12-31"), None, "standard", "percentile"),
            ("mov_clamp", mx.MovingBaseline(window_years=5, center=True, boundary="clamp"), None, "standard", "percentile"),
            ("mov_shrink_mhw", mx.MovingBaseline(window_years=5, center=True, boundary="shrink"), ("2003-01-01", "2012-12-31"), "m_mhw", "percentile"),
            ("mov_oliver", mx.MovingBaseline(window_years=5, center=True, boundary="clamp"), None, "oliver", "percentile"),
            ("mov_std", mx.MovingBaseline(window_years=5, center=True, boundary="clamp"), None, "standard", "std"),
        ]

        with mx.open_spool(sst_da, mask=mask, working_dtype="float32", spool_dir=tmp_path) as sp:
            for label, base, det_per, compat, tm in baselines:
                kw = dict(
                    event="both",
                    baseline=base,
                    detect_period=det_per,
                    compat=compat,
                    threshold_method=tm,
                    working_dtype="float32",
                    return_clim=True,
                    return_valid_count=True,
                )
                r_tile = mx.detect(sst_da, mask=mask, io_strategy="tile", **kw)
                r_sp = mx.detect(sp, **kw)
                pd.testing.assert_frame_equal(
                    r_sp.events.to_pandas(), r_tile.events.to_pandas(), check_exact=True
                )
                for attr in ("clim", "thresh_high", "thresh_low", "n_valid"):
                    a_tile = getattr(r_tile, attr)
                    a_sp = getattr(r_sp, attr)
                    assert a_tile is not None and a_sp is not None
                    np.testing.assert_array_equal(a_sp.values, a_tile.values, err_msg=f"{label}:{attr}")
    finally:
        ds_sst.close()
        ds_sic.close()


def test_direct_core_indexed_rows_validation() -> None:
    years = np.repeat(np.arange(2000, 2003, dtype=np.int32), 10)
    doys = np.tile(np.arange(1, 11, dtype=np.uint16), 3)
    in_p = np.ones(30, dtype=np.uint8)
    fp = _core.FixedPlan(
        years, doys, in_p, 10, 0.9, 0.1, 1, 1, 0.0, "type7", "window_direct", "omit", det_doys=doys, event_mode="both"
    )
    arr = np.full((4, 30), np.nan, dtype=np.float32)
    arr[1] = np.linspace(10.0, 20.0, 30, dtype=np.float32)
    arr[3] = np.linspace(20.0, 10.0, 30, dtype=np.float32)
    idx = np.array([1, 3], dtype=np.int64)

    # FixedPlan shared + separate clim_data + empty active_idx
    r_packed = fp.run_tile(None, arr[idx].copy(), idx, 4, clim_slice_start=0, clim_slice_stop=30, indexed_rows=False)
    r_indexed = fp.run_tile(None, arr, idx, 4, clim_slice_start=0, clim_slice_stop=30, indexed_rows=True)
    r_sep = fp.run_tile(arr, arr, idx, 4, indexed_rows=True)
    np.testing.assert_array_equal(r_indexed["events"]["grid_offsets"], r_packed["events"]["grid_offsets"])
    np.testing.assert_array_equal(r_indexed["events"]["int_max"], r_packed["events"]["int_max"])
    np.testing.assert_array_equal(r_sep["events"]["int_max"], r_packed["events"]["int_max"])
    r_empty = fp.run_tile(None, arr, np.empty(0, dtype=np.int64), 4, clim_slice_start=0, clim_slice_stop=30, indexed_rows=True)
    assert r_empty["events"]["int_max"].size == 0

    with pytest.raises(ValueError, match="total_grid_pixels"):
        fp.run_tile(None, arr[:2].copy(), idx, 4, clim_slice_start=0, clim_slice_stop=30, indexed_rows=True)
    with pytest.raises(ValueError, match="matching row count"):
        fp.run_tile(arr[:2].copy(), arr, idx, 4, indexed_rows=True)

    # FixedPlan detrended with indexed_rows=True
    fp_det = _core.FixedPlan(
        years, doys, in_p, 10, 0.9, 0.1, 1, 1, 0.0, "type7", "window_direct", "omit",
        det_doys=doys, event_mode="both", detrend_order="linear", fit_mask=in_p,
        clim_slice_start=0, clim_slice_stop=30, det_slice_start=0, det_slice_stop=30,
    )
    rd_p = fp_det.run_detrended_tile(arr[idx].copy(), idx, 4, indexed_rows=False)
    rd_i = fp_det.run_detrended_tile(arr, idx, 4, indexed_rows=True)
    np.testing.assert_array_equal(rd_i["events"]["int_max"], rd_p["events"]["int_max"])

    # MovingPlan with det_data=None, separate det_data, and missing det_doys guard
    mp = _core.MovingPlan(
        years, doys, years, 10, 2, True, "clamp", 0.9, 0.1, 1, 1, 0.0, "type7", "window_direct", "omit",
        det_doys=doys, event_mode="both",
    )
    rm_p = mp.run_tile(arr[idx].copy(), arr[idx].copy(), idx, 4, indexed_rows=False)
    rm_none = mp.run_tile(arr, None, idx, 4, det_slice_start=0, det_slice_stop=30, indexed_rows=True)
    rm_sep = mp.run_tile(arr, arr, idx, 4, indexed_rows=True)
    np.testing.assert_array_equal(rm_none["events"]["int_max"], rm_p["events"]["int_max"])
    np.testing.assert_array_equal(rm_sep["events"]["int_max"], rm_p["events"]["int_max"])

    mp_no_det = _core.MovingPlan(
        years, doys, years, 10, 2, True, "clamp", 0.9, 0.1, 1, 1, 0.0, "type7", "window_direct", "omit",
    )
    with pytest.raises(ValueError, match="without det_doys"):
        mp_no_det.run_tile(arr, None, idx, 4, return_clim=True, det_slice_start=0, det_slice_stop=0, indexed_rows=True)


def test_spool_fallocate_gate_keep_open_false_cache_and_edge_layouts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import os
    import marine_extremes.api as api_mod
    import marine_extremes.streaming as st_mod

    rng = np.random.default_rng(7)
    dates = pd.date_range("2000-01-01", "2004-12-31", freq="D")
    nt = len(dates)
    raw_3d = rng.normal(18.0, 2.5, (nt, 4, 4)).astype(np.float32)

    # 1. posix_fallocate gate: called on ext4, skipped on nfs4
    if hasattr(os, "posix_fallocate"):
        calls: list[int] = []
        monkeypatch.setattr(os, "posix_fallocate", lambda fd, off, length: calls.append(length))
        da_small = xr.DataArray(raw_3d, dims=("time", "lat", "lon"), coords={"time": dates})

        monkeypatch.setattr(st_mod, "filesystem_type_for_path", lambda p: "ext4")
        with mx.open_spool(da_small, working_dtype="float32", spool_dir=tmp_path):
            pass
        assert len(calls) >= 1

        calls.clear()
        monkeypatch.setattr(st_mod, "filesystem_type_for_path", lambda p: "nfs4")
        with pytest.warns(UserWarning, match="network filesystem"):
            with mx.open_spool(da_small, working_dtype="float32", spool_dir=tmp_path):
                pass
        assert calls == []
        monkeypatch.setattr(st_mod, "filesystem_type_for_path", lambda p: "ext4")

    # 2. keep_open=False path + sequential sub-tile strip cache hit (1 read per strip) + dtype/step fallbacks
    monkeypatch.setattr(api_mod, "_OPEN_SPOOL_STRIP_MAX_BYTES", 32 * 1024)
    monkeypatch.setattr(st_mod, "_max_open_spool_handles", lambda: 2)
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
        t1 = st_mod.SpatialTile(isel_dict={}, flat_start=s0_start, flat_end=mid, tile_shape=(mid - s0_start,))
        t2 = st_mod.SpatialTile(isel_dict={}, flat_start=mid, flat_end=s0_end, tile_shape=(s0_end - mid,))
        arr1 = sp.spool.read_tile(t1, None, dtype=np.float32)
        assert sp.spool._cached_strip is not None
        arr2 = sp.spool.read_tile(t2, None, dtype=np.float32)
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
