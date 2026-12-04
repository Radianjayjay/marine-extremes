"""Regression tests for v0.1.16 performance, spool routing, shared-slice FixedPlan, and cached summary."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pytest
import xarray as xr

import marine_extremes as mx
from marine_extremes import api as api_mod
from marine_extremes import streaming as streaming_mod


def _make_grid(n_years: int = 5, n_lat: int = 6, n_lon: int = 8, seed: int = 42) -> xr.DataArray:
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2001-01-01", f"{2000 + n_years}-12-31", freq="D")
    n_t = len(dates)
    doy = dates.dayofyear.to_numpy(dtype=np.float64)
    seasonal = 15.0 + 4.0 * np.sin(2.0 * np.pi * doy / 365.25)
    vals = (
        seasonal[:, None, None]
        + rng.normal(0.0, 1.2, size=(n_t, n_lat, n_lon))
        + np.linspace(0.0, 0.8, n_t)[:, None, None]
    ).astype(np.float32)
    # Inject clear MHW and MCS spells and one all-NaN land pixel.
    vals[180:195, 1, 2] += 6.0
    vals[520:535, 1, 2] -= 6.0
    vals[:, 0, 0] = np.nan
    return xr.DataArray(
        vals,
        dims=("time", "lat", "lon"),
        coords={
            "time": dates,
            "lat": np.linspace(-10.0, 10.0, n_lat, dtype=np.float32),
            "lon": np.linspace(120.0, 140.0, n_lon, dtype=np.float32),
        },
        name="sst",
        attrs={"units": "Celsius"},
    )


@pytest.mark.parametrize("events_dtype", ["float32", "float64"])
def test_online_and_parquet_cached_summary_matches_column_scan(tmp_path: Path, events_dtype: str) -> None:
    da = _make_grid(n_years=5)
    pq_path = tmp_path / f"events_{events_dtype}.parquet"
    with mx.detect(
        da,
        event="both",
        baseline=mx.FixedBaseline(start="2001-01-01", end="2003-12-31"),
        compat="m_mhw",
        events_dtype=events_dtype,
        out=pq_path,
    ) as res:
        assert res.events is not None
        assert res.events._cached_summary is not None
        sum_online = res.events.summary()
        assert sum_online["n_events"] > 0
        assert res.summary()["n_events"] == sum_online["n_events"]

    pf = pq.ParquetFile(pq_path)
    assert b"marine_extremes_summary" in (pf.metadata.metadata or {})

    with mx.DetectResult.open(pq_path) as reopened:
        assert reopened.events is not None
        assert reopened.events._cached_summary is not None
        sum_cached = reopened.events.summary()
        assert sum_cached == sum_online

        # Force legacy column-projected PyArrow fallback scan and verify exact parity.
        reopened.events._cached_summary = None
        sum_scanned = reopened.events.summary(chunk_rows=17)
        assert sum_scanned == sum_online

    # Empty catalog case (all-NaN input) also caches and matches identically.
    da_empty = xr.full_like(da, np.nan)
    pq_empty = tmp_path / f"empty_{events_dtype}.parquet"
    with mx.detect(da_empty, event="both", events_dtype=events_dtype, out=pq_empty) as res_e:
        assert res_e.events is not None
        s_e = res_e.events.summary()
        assert s_e["n_events"] == 0
        assert s_e["duration"] == {"min": None, "mean": None, "max": None}
        assert s_e["max_abs_intensity"] is None
    with mx.DetectResult.open(pq_empty) as re_e:
        assert re_e.events is not None
        re_e.events._cached_summary = None
        assert re_e.events.summary() == s_e


def test_resolve_spool_root_prefers_local_temp_and_warns_on_network_fs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    local_tmp = tmp_path / "local_tmp"
    nfs_out_dir = tmp_path / "nfs_out"
    local_tmp.mkdir()
    nfs_out_dir.mkdir()
    nfs_out = nfs_out_dir / "events.parquet"

    monkeypatch.setattr(streaming_mod.tempfile, "gettempdir", lambda: str(local_tmp))

    def fake_is_net(p: Path) -> tuple[bool, str | None]:
        if str(p).startswith(str(nfs_out_dir)):
            return True, "nfs4"
        return False, "ext4"

    monkeypatch.setattr(streaming_mod, "is_network_filesystem", fake_is_net)
    monkeypatch.setattr(streaming_mod, "check_spool_disk_space", lambda p, n: (True, n, n * 10))

    # 1. Local temp with space wins over NFS out_path.parent
    root, is_net, fs = streaming_mod.resolve_spool_root(None, nfs_out, 1024)
    assert root == local_tmp
    assert is_net is False
    assert fs == "ext4"

    # 2. If local temp lacks space, falls back to out_path.parent and flags network FS
    monkeypatch.setattr(
        streaming_mod,
        "check_spool_disk_space",
        lambda p, n: (str(p).startswith(str(nfs_out_dir)), n, n * 10 if str(p).startswith(str(nfs_out_dir)) else 0),
    )
    root2, is_net2, fs2 = streaming_mod.resolve_spool_root(None, nfs_out, 1024)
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


def test_fixed_baseline_shared_slice_zero_copy_matches_external_clim() -> None:
    da = _make_grid(n_years=5, n_lat=5, n_lon=6)
    # Shared-slice path (_clim_in_det=True): clim 2002-2004 inside det 2001-2005
    b_shared = mx.FixedBaseline(start="2002-01-01", end="2004-12-31")
    # External clim path (_clim_in_det=False): forces separate clim_data copy
    b_ext = mx.FixedBaseline(start="2002-01-01", end="2004-12-31", clim_data=da)

    with mx.detect(da, event="both", baseline=b_shared, compat="m_mhw", return_valid_count=True) as r1:
        with mx.detect(da, event="both", baseline=b_ext, compat="m_mhw", return_valid_count=True) as r2:
            pd.testing.assert_frame_equal(r1.events.to_pandas(), r2.events.to_pandas())
            np.testing.assert_array_equal(
                np.isnan(r1.clim.values), np.isnan(r2.clim.values)
            )
            np.testing.assert_allclose(r1.clim.values, r2.clim.values, rtol=0.0, atol=0.0, equal_nan=True)
            np.testing.assert_allclose(r1.thresh_high.values, r2.thresh_high.values, rtol=0.0, atol=0.0, equal_nan=True)
            np.testing.assert_allclose(r1.thresh_low.values, r2.thresh_low.values, rtol=0.0, atol=0.0, equal_nan=True)
            np.testing.assert_array_equal(r1.n_valid.values, r2.n_valid.values)


@pytest.mark.parametrize("compat", ["m_mhw", "standard", "heatwaveR"])
def test_moving_baseline_compact_runs_and_zero_alloc_parity(compat: str) -> None:
    da = _make_grid(n_years=6, n_lat=4, n_lon=5)
    base = mx.MovingBaseline(window_years=3, center=True, boundary="clamp")
    clim_ds = mx.compute_climatology(da, baseline=base, compat=compat, return_valid_count=True)

    with mx.detect(
        da, event="both", baseline=base, compat=compat, return_clim=True, return_valid_count=True
    ) as r_with_clim:
        with mx.detect(da, event="both", baseline=base, compat=compat, return_clim=False) as r_no_clim:
            pd.testing.assert_frame_equal(r_with_clim.events.to_pandas(), r_no_clim.events.to_pandas())
            np.testing.assert_allclose(
                r_with_clim.clim.values, clim_ds["seas"].values, rtol=0.0, atol=0.0, equal_nan=True
            )
            np.testing.assert_allclose(
                r_with_clim.thresh_high.values, clim_ds["thresh_high"].values, rtol=0.0, atol=0.0, equal_nan=True
            )
            np.testing.assert_allclose(
                r_with_clim.thresh_low.values, clim_ds["thresh_low"].values, rtol=0.0, atol=0.0, equal_nan=True
            )
            np.testing.assert_array_equal(r_with_clim.n_valid.values, clim_ds["n_valid"].values)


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
    assert streaming_mod.filesystem_type_for_path(sub, mounts_file=mounts) == "nfs4"
    assert streaming_mod.filesystem_type_for_path(tmp_path, mounts_file=mounts) == "ext4"

    # resolve_spool_root falls back cleanly when disk_usage raises OSError on temp dir.
    bad_tmp = tmp_path / "bad_tmp"
    good_out = tmp_path / "good_out"
    bad_tmp.mkdir()
    good_out.mkdir()
    monkeypatch.setattr(streaming_mod.tempfile, "gettempdir", lambda: str(bad_tmp))
    monkeypatch.setattr(streaming_mod, "is_network_filesystem", lambda p: (False, "ext4"))

    def flaky_disk_usage(p: Path, n: int) -> tuple[bool, int, int]:
        if str(p).startswith(str(bad_tmp)):
            raise PermissionError("inaccessible TMPDIR")
        return True, n, n * 10

    monkeypatch.setattr(streaming_mod, "check_spool_disk_space", flaky_disk_usage)
    root, is_net, fs = streaming_mod.resolve_spool_root(None, good_out / "ev.parquet", 1024)
    assert root == good_out
    assert is_net is False
    assert fs == "ext4"


def test_cftime_summary_corrupted_footer_and_save_persists_summary(tmp_path: Path) -> None:
    import cftime

    rng = np.random.default_rng(11)
    dates = [cftime.Datetime360Day(y, m, d) for y in range(2001, 2005) for m in range(1, 13) for d in range(1, 31)]
    n_t = len(dates)
    vals = (15.0 + rng.normal(0.0, 1.0, (n_t, 2, 2))).astype(np.float32)
    vals[100:115, 0, 1] += 5.5
    vals[420:435, 1, 0] -= 5.5
    da = xr.DataArray(
        vals,
        dims=("time", "lat", "lon"),
        coords={"time": dates, "lat": [0.0, 1.0], "lon": [10.0, 11.0]},
        name="sst",
    )

    # 1. Detect in memory, save to Parquet -> marine_extremes_summary is persisted.
    pq_saved = tmp_path / "cftime_saved.parquet"
    with mx.detect(da, event="both", calendar="360_day") as res:
        sum_mem = res.events.summary()
        assert sum_mem["n_events"] > 0
        # Also test saving when _cached_summary was cleared (accumulates during streaming save).
        res.events._cached_summary = None
        res.save(pq_saved)

    pf = pq.ParquetFile(pq_saved)
    assert b"marine_extremes_summary" in (pf.metadata.metadata or {})
    with mx.DetectResult.open(pq_saved) as re_ok:
        assert re_ok.events is not None
        assert re_ok.events._cached_summary is not None
        assert re_ok.events.summary() == sum_mem
        # Fallback cftime Arrow column scan matches identically.
        re_ok.events._cached_summary = None
        assert re_ok.events.summary(chunk_rows=3) == sum_mem
        with pytest.raises(ValueError, match="chunk_rows must be >= 1"):
            re_ok.events.summary(chunk_rows=0)
        with pytest.raises(ValueError, match="chunk_rows must be >= 1"):
            re_ok.events._cached_summary = None
            re_ok.events.summary(chunk_rows=0)
        # Same-target save preserves marine_extremes_summary cleanly.
        re_ok.save(pq_saved)

    with mx.DetectResult.open(pq_saved) as re_same:
        assert re_same.events is not None
        assert re_same.events._cached_summary is not None
        assert re_same.events.summary() == sum_mem

    # Empty catalog saved via EventCatalog.save() also persists valid marine_extremes_summary.
    pq_empty_saved = tmp_path / "empty_saved.parquet"
    with mx.detect(xr.full_like(da, np.nan), event="both", calendar="360_day") as res_empty:
        res_empty.save(pq_empty_saved)
    with mx.DetectResult.open(pq_empty_saved) as re_empty:
        assert re_empty.events is not None
        assert re_empty.events._cached_summary is not None
        assert re_empty.events.summary()["n_events"] == 0

    # 2. Corrupted footers (bool n_events OR non-dict by_event_type) are rejected and fall back cleanly.
    tbl = pq.read_table(pq_saved)
    for idx, bad_payload in enumerate(
        (
            b'{"n_events": true}',
            (
                f'{{"n_events": {tbl.num_rows}, "spatial_dims": ["lat", "lon"], "spatial_shape": [2, 2], '
                f'"spatial_counts": {{"n_pixels": 4, "pixels_with_events": 1, "max_events_per_pixel": 1, "mean_events_per_pixel": 0.25}}, '
                f'"by_event_type": ["not", "a", "dict"], "by_category_max": {{}}, "by_start_year": {{}}, '
                f'"duration": {{"min": 5, "mean": 5.0, "max": 5}}, "max_abs_intensity": 1.0}}'
            ).encode("utf-8"),
        )
    ):
        pq_bad = tmp_path / f"bad_summary_{idx}.parquet"
        meta = dict(pf.metadata.metadata or {})
        meta[b"marine_extremes_summary"] = bad_payload
        with pq.ParquetWriter(pq_bad, tbl.schema) as w:
            w.write_table(tbl)
            w.add_key_value_metadata(meta)
        with mx.DetectResult.open(pq_bad) as re_bad:
            assert re_bad.events is not None
            assert re_bad.events._cached_summary is None
            assert re_bad.events.summary() == sum_mem


def test_auto_io_strategy_oserror_falls_back_to_tile(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    da = _make_grid(n_years=2, n_lat=4, n_lon=4)
    nc_path = tmp_path / "compressed.nc"
    da.to_dataset(name="sst").to_netcdf(
        nc_path, encoding={"sst": {"zlib": True, "complevel": 1, "chunksizes": (1, 4, 4)}}
    )

    monkeypatch.setattr(api_mod, "estimate_max_tile_pixels", lambda *a, **k: 4)
    monkeypatch.setattr(
        streaming_mod.tempfile, "gettempdir", lambda: (_ for _ in ()).throw(FileNotFoundError("no tmpdir"))
    )

    with pytest.warns(UserWarning, match="falling back to io_strategy='tile'"):
        with mx.detect(nc_path, var="sst", event="high", memory_limit="4KB", io_strategy="auto") as res:
            assert res.metadata["timing_breakdown"]["io_strategy"] == "tile"
            assert res.events is not None


def test_fixed_baseline_non_subset_clim_and_rust_bounds_validation() -> None:
    from marine_extremes import _core

    da = _make_grid(n_years=5, n_lat=3, n_lon=4)
    # detect_period (2003-2005) is narrower than clim baseline (2001-2004) -> _clim_in_det=False.
    b_full = mx.FixedBaseline(start="2001-01-01", end="2004-12-31")
    b_ext = mx.FixedBaseline(start="2001-01-01", end="2004-12-31", clim_data=da)
    with mx.detect(da, event="both", baseline=b_full, detect_period=("2003-01-01", "2005-12-31"), return_valid_count=True) as r1:
        with mx.detect(da, event="both", baseline=b_ext, detect_period=("2003-01-01", "2005-12-31"), return_valid_count=True) as r2:
            pd.testing.assert_frame_equal(r1.events.to_pandas(), r2.events.to_pandas())
            np.testing.assert_allclose(r1.clim.values, r2.clim.values, rtol=0.0, atol=0.0, equal_nan=True)
            np.testing.assert_array_equal(r1.n_valid.values, r2.n_valid.values)

    # Rust FixedPlan.run_tile rejects ambiguous clim_data + clim_slice bounds and invalid bounds.
    yrs = np.full(10, 2001, dtype=np.int32)
    doys = np.arange(1, 11, dtype=np.uint16)
    in_p = np.ones(10, dtype=np.uint8)
    plan = _core.FixedPlan(yrs, doys, in_p, 366, 0.9, 0.1, 1, 1, 0.0, "type7", "interp_59_61", "omit", det_doys=doys)
    arr = np.ones((1, 10), dtype=np.float64)
    idx = np.array([0], dtype=np.int64)
    with pytest.raises(ValueError, match="Cannot pass clim_slice_start/clim_slice_stop"):
        plan.run_tile(arr, arr, idx, 1, clim_slice_start=0, clim_slice_stop=10)
    with pytest.raises(ValueError, match="clim_slice bounds invalid"):
        plan.run_tile(None, arr, idx, 1, clim_slice_start=2, clim_slice_stop=10)
    with pytest.raises(ValueError, match="required when clim_data is None"):
        plan.run_tile(None, arr, idx, 1)
