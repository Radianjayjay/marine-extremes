"""Tests for multi-file glob streaming, tile memory budgeting, preread, and auto I/O strategy."""

from __future__ import annotations

import gc
import os
import shutil
import warnings
from collections import namedtuple
from pathlib import Path
from unittest.mock import patch

import netCDF4
import numpy as np
import pandas as pd
import pytest
import xarray as xr

import marine_extremes as mx
from marine_extremes import api as api_mod
from marine_extremes import runtime as runtime_mod
from marine_extremes import streaming as streaming_mod
from synthetic_data import make_grid as _make_grid
from synthetic_data import make_sst_sic_grid as _make_sst_sic_grid


def test_multifile_glob_streaming_matches_inmemory_bit_for_bit(tmp_path: Path):
    """Write yearly NetCDF files, stream with tiny memory_limit forcing many tiles, verify exact parity."""
    rng = np.random.default_rng(123)
    lats = np.linspace(-20.0, -15.0, 6)
    lons = np.linspace(140.0, 146.0, 7)
    depths = np.array([0.0, 100.0])

    nc_dir = tmp_path / "yearly_nc"
    nc_dir.mkdir()
    full_parts = []

    for year in range(2000, 2010):
        dates = pd.date_range(f"{year}-01-01", f"{year}-12-31", freq="D")
        nt = dates.size
        doy = dates.dayofyear.to_numpy()
        seas = 22.0 + 3.0 * np.sin(2.0 * np.pi * doy / 365.25)[:, None, None, None]
        noise = rng.normal(0.0, 0.7, size=(nt, depths.size, lats.size, lons.size))
        # Simple temporal smoothing to generate multi-day events
        for t in range(1, nt):
            noise[t] = 0.8 * noise[t - 1] + 0.5 * noise[t]
        arr = seas + noise
        # Add land pixels & a pure-land slice
        arr[:, :, 0, :] = np.nan
        arr[:, 1, 2, 3] = np.nan

        ds = xr.Dataset(
            {"sst": (("time", "depth", "lat", "lon"), arr)},
            coords={"time": dates, "depth": depths, "lat": lats, "lon": lons},
        )
        ds.to_netcdf(nc_dir / f"sst_{year}.nc")
        full_parts.append(ds["sst"])

    full_da = xr.concat(full_parts, dim="time")

    res_mem = mx.detect(
        full_da,
        event="both",
        baseline=mx.FixedBaseline("2000-01-01", "2009-12-31"),
        return_event_category_ts=True,
        memory_limit="2GB",
    )

    out_file = tmp_path / "stream_out.nc"
    # Tiny memory_limit forces multiple spatial/depth tiles!
    res_disk = mx.detect(
        str(nc_dir / "sst_*.nc"),
        var="sst",
        event="both",
        baseline=mx.FixedBaseline("2000-01-01", "2009-12-31"),
        return_event_category_ts=True,
        memory_limit="1MB",
        out=out_file,
    )

    assert out_file.is_file()
    assert res_disk.events.is_disk_backed
    assert len(res_disk.events) == len(res_mem.events)
    assert len(res_disk.events) > 20

    pd.testing.assert_frame_equal(res_disk.events.to_pandas(), res_mem.events.to_pandas())
    np.testing.assert_array_equal(res_disk.events.count_map().values, res_mem.events.count_map().values)

    # Verify O(1) disk-backed sel/isel matches in-memory
    pd.testing.assert_frame_equal(
        res_disk.events.isel(depth=0, lat=3, lon=4).reset_index(drop=True),
        res_mem.events.isel(depth=0, lat=3, lon=4).reset_index(drop=True),
    )
    assert len(res_disk.events.isel(depth=0, lat=0, lon=0)) == 0

    # Verify single-file NetCDF gridded outputs match bit-for-bit
    np.testing.assert_allclose(res_disk.clim.values, res_mem.clim.values, equal_nan=True)
    np.testing.assert_allclose(res_disk.thresh_high.values, res_mem.thresh_high.values, equal_nan=True)
    np.testing.assert_allclose(res_disk.thresh_low.values, res_mem.thresh_low.values, equal_nan=True)
    np.testing.assert_allclose(res_disk.intensity_ts.values, res_mem.intensity_ts.values, equal_nan=True)
    np.testing.assert_array_equal(res_disk.daily_category_ts.values, res_mem.daily_category_ts.values)
    np.testing.assert_array_equal(res_disk.event_category_ts.values, res_mem.event_category_ts.values)

    # Verify mx.open() / DetectResult.open() reloads cleanly
    reopened = mx.open(out_file)
    assert len(reopened.events) == len(res_mem.events)
    pd.testing.assert_frame_equal(
        reopened.events.sel(depth=0.0, lat=-17.0, lon=143.0).reset_index(drop=True),
        res_mem.events.sel(depth=0.0, lat=-17.0, lon=143.0).reset_index(drop=True),
    )


def test_time_masked_preread_and_transpose_spool_parity_and_auto_trigger(tmp_path: Path, monkeypatch) -> None:
    """P0-2 Level 1 (time-masked preread) and Level 2 (transpose_spool) match tile mode bit-for-bit."""
    sst_da, sic_da = _make_sst_sic_grid(start="2001-01-01", end="2005-12-31", n_lat=8, n_lon=6)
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
        runtime_mod.tempfile, "gettempdir", lambda: (_ for _ in ()).throw(FileNotFoundError("no tmpdir"))
    )

    with pytest.warns(UserWarning, match="falling back to io_strategy='tile'"):
        with mx.detect(nc_path, var="sst", event="high", memory_limit="4KB", io_strategy="auto") as res:
            assert res.metadata["timing_breakdown"]["io_strategy"] == "tile"
            assert "inaccessible" in res.metadata["io_reason"]
            assert res.events is not None


def test_auto_uses_spatially_aligned_chunks_without_spooling(tmp_path, monkeypatch):
    data = _make_grid(n_years=2, n_lat=8, n_lon=6)
    monkeypatch.setattr(api_mod, "estimate_max_tile_pixels", lambda *a, **k: 12)
    for rows, expected in [(8, "transpose_spool"), (2, "tile")]:
        path = tmp_path / f"chunks_{rows}.nc"
        data.to_dataset(name="sst").to_netcdf(
            path, encoding={"sst": {"zlib": True, "chunksizes": (1, rows, 6)}}
        )
        with mx.detect(path, memory_limit=data.nbytes, spool_dir=tmp_path) as result:
            timing = result.metadata["timing_breakdown"]
            assert timing["io_strategy"] == expected
            if rows == 8:
                reference = result.events.to_pandas()
            else:
                assert "aligned" in result.metadata["io_reason"]
                pd.testing.assert_frame_equal(reference, result.events.to_pandas(), check_exact=True)


def _write_mf_grid(
    path: Path,
    raw_times,
    *,
    units: str = "days since 2000-01-01",
    calendar: str | None = "standard",
    values=None,
    var_name: str = "sst",
    lat=(0.0, 1.0),
    lon=(10.0, 11.0),
    time_dtype: str = "f8",
    scale_factor: float | None = None,
    add_offset: float | None = None,
    static_vars: dict | None = None,
) -> Path:
    """Write a compact 3-D NetCDF file with controllable raw CF time metadata."""
    raw = np.asarray(raw_times, dtype=np.float64)
    n_t, n_lat, n_lon = raw.size, len(lat), len(lon)
    data = np.ones((n_t, n_lat, n_lon), dtype=np.float64) if values is None else np.asarray(values, dtype=np.float64)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        with netCDF4.Dataset(path, "w") as nc:
            nc.createDimension("time", n_t)
            nc.createDimension("lat", n_lat)
            nc.createDimension("lon", n_lon)
            tv = nc.createVariable("time", time_dtype, ("time",))
            tv[:] = raw
            tv.units = units
            if calendar is not None:
                tv.calendar = calendar
            if scale_factor is not None:
                tv.scale_factor = scale_factor
            if add_offset is not None:
                tv.add_offset = add_offset
            lv = nc.createVariable("lat", "f8", ("lat",))
            lv[:] = np.asarray(lat, dtype=np.float64)
            lon_v = nc.createVariable("lon", "f8", ("lon",))
            lon_v[:] = np.asarray(lon, dtype=np.float64)
            dv = nc.createVariable(var_name, "f8", ("time", "lat", "lon"))
            dv[:] = data.reshape(n_t, n_lat, n_lon)
            for name, (dims, arr) in (static_vars or {}).items():
                np_arr = np.asarray(arr)
                for d in dims:
                    if d not in nc.dimensions:
                        nc.createDimension(d, int(np_arr.shape[list(dims).index(d)]))
                sv = nc.createVariable(name, "f8" if np_arr.dtype.kind == "f" else "i4", tuple(dims))
                sv[:] = np_arr
    return path


def test_open_path_dataset_single_pass_and_slice_reads_only_intersecting_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    paths = []
    for i in range(3):
        p = tmp_path / f"chunk_{i}.nc"
        _write_mf_grid(
            p,
            np.arange(2 * i, 2 * i + 2),
            values=np.full((2, 2, 2), float(i + 1)),
        )
        paths.append(p)
    streaming_mod._PROBE_CACHE.clear()

    opens: dict[str, int] = {}
    base_open = netCDF4.Dataset
    base_xr_open = xr.open_dataset

    def _record(filename) -> None:
        key = str(Path(filename).resolve())
        opens[key] = opens.get(key, 0) + 1

    def counting_nc_open(filename, *args, **kwargs):
        _record(filename)
        return base_open(filename, *args, **kwargs)

    def counting_xr_open(filename, *args, **kwargs):
        if isinstance(filename, (str, Path)):
            _record(filename)
        return base_xr_open(filename, *args, **kwargs)

    class _NetCDF4Proxy:
        def __getattr__(self, name):
            return getattr(netCDF4, name)

        @staticmethod
        def Dataset(filename, *args, **kwargs):
            return counting_nc_open(filename, *args, **kwargs)

    monkeypatch.setattr(streaming_mod, "_netCDF4", _NetCDF4Proxy())
    monkeypatch.setattr(xr, "open_dataset", counting_xr_open)
    ds, resolved = streaming_mod.open_path_dataset(str(tmp_path / "chunk_*.nc"))
    try:
        assert len(resolved) == 3
        assert {p.resolve() for p in resolved} == {p.resolve() for p in paths}
        assert all(opens.get(str(p.resolve()), 0) == 1 for p in paths)
        assert sum(opens.values()) == 3
        assert list(ds._mx_multifile_manifest.ordered_paths) == paths
        np.testing.assert_array_equal(ds._mx_multifile_manifest.time_cum_offsets, [0, 2, 4, 6])

        opens.clear()
        got = ds["sst"].isel(time=slice(1, 3)).values
        assert opens.get(str(paths[0].resolve()), 0) == 1
        assert opens.get(str(paths[1].resolve()), 0) == 1
        assert opens.get(str(paths[2].resolve()), 0) == 0
        np.testing.assert_array_equal(got[:, 0, 0], [1.0, 2.0])

        opens.clear()
        got_last = ds["sst"].isel(time=slice(4, 6)).values
        assert set(opens) == {str(paths[2].resolve())}
        assert opens[str(paths[2].resolve())] == 1
        np.testing.assert_array_equal(got_last[:, 0, 0], [3.0, 3.0])
    finally:
        ds.close()


def test_multifile_xarray_probe_fallback_without_netcdf4(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for i in range(2):
        _write_mf_grid(tmp_path / f"f{i}.nc", [2 * i, 2 * i + 1], values=np.full((2, 2, 2), float(i)))
    monkeypatch.setattr(streaming_mod, "_netCDF4", None)
    streaming_mod._PROBE_CACHE.clear()
    ds, paths = streaming_mod.open_path_dataset(str(tmp_path / "*.nc"))
    try:
        assert len(paths) == 2
        assert ds["sst"].isel(time=slice(1, 3)).values[:, 0, 0].tolist() == [0.0, 1.0]
    finally:
        ds.close()


def test_multifile_out_of_order_names_mixed_epochs_packed_time_and_calendars(tmp_path: Path) -> None:
    import cftime

    # Lexicographic order puts NRT before REP, but REP covers the earlier year.
    rep = tmp_path / "a_nrt_2001.nc"
    nrt = tmp_path / "z_rep_2000.nc"
    rep_raw = cftime.date2num(
        [cftime.DatetimeGregorian(2000, 1, 1), cftime.DatetimeGregorian(2000, 1, 2)],
        "days since 1900-01-01",
        "standard",
    )
    _write_mf_grid(rep, rep_raw, units="days since 1900-01-01", calendar="standard", values=np.full((2, 2, 2), 2.0))
    nrt_days = cftime.date2num(
        [cftime.DatetimeGregorian(2001, 1, 1), cftime.DatetimeGregorian(2001, 1, 2)],
        "days since 2000-01-01",
        "standard",
    )
    nrt_raw = (np.asarray(nrt_days) - 10.0) / 0.5
    _write_mf_grid(
        nrt,
        nrt_raw,
        units="days since 2000-01-01",
        calendar="standard",
        time_dtype="i4",
        scale_factor=0.5,
        add_offset=10.0,
        values=np.ones((2, 2, 2)),
    )
    ds, _ = streaming_mod.open_path_dataset(str(tmp_path / "*.nc"))
    try:
        assert list(ds._mx_multifile_manifest.ordered_paths) == [rep, nrt]
        assert [str(t)[:10] for t in ds["time"].values] == ["2000-01-01", "2000-01-02", "2001-01-01", "2001-01-02"]
        np.testing.assert_array_equal(ds["sst"].isel(time=slice(0, 4)).values[:, 0, 0], [2.0, 2.0, 1.0, 1.0])
    finally:
        ds.close()

    for cal, year_days in (("360_day", 360), ("noleap", 365)):
        cal_dir = tmp_path / cal
        cal_dir.mkdir()
        _write_mf_grid(
            cal_dir / "f0.nc", [0, 1], units="days since 2000-01-01", calendar=cal, values=np.ones((2, 2, 2))
        )
        _write_mf_grid(
            cal_dir / "f1.nc",
            [year_days, year_days + 1],
            units="days since 2000-01-01",
            calendar=cal,
            values=np.full((2, 2, 2), 2.0),
        )
        ds_cal, _ = streaming_mod.open_path_dataset(str(cal_dir / "*.nc"))
        try:
            tvals = ds_cal["time"].values
            assert all(getattr(t, "calendar", None) == cal for t in tvals)
            assert [(t.year, t.month, t.day) for t in tvals] == [
                (2000, 1, 1),
                (2000, 1, 2),
                (2001, 1, 1),
                (2001, 1, 2),
            ]
            np.testing.assert_array_equal(
                ds_cal["sst"].isel(time=slice(0, 4)).values[:, 0, 0], [1.0, 1.0, 2.0, 2.0]
            )
        finally:
            ds_cal.close()

    std_dir = tmp_path / "std"
    pro_dir = tmp_path / "pro"
    std_dir.mkdir()
    pro_dir.mkdir()
    _write_mf_grid(std_dir / "f.nc", [0, 1], units="days since 1500-01-01", calendar="standard")
    _write_mf_grid(pro_dir / "f.nc", [0, 1], units="days since 1500-01-01", calendar="proleptic_gregorian")
    ds_std, _ = streaming_mod.open_path_dataset(str(std_dir / "*.nc"))
    try:
        ds_pro, _ = streaming_mod.open_path_dataset(str(pro_dir / "*.nc"))
        try:
            assert str(ds_std["time"].values[0]).startswith("1500-01-01")
            assert str(ds_pro["time"].values[0]).startswith("1500-01-01")
            assert isinstance(ds_std["time"].values[0], cftime.datetime)
            assert not isinstance(ds_pro["time"].values[0], cftime.datetime)
            assert np.asarray(ds_pro["time"].values).dtype.kind == "M"
            assert ds_std["time"].encoding["calendar"] == "standard"
            assert ds_pro["time"].encoding["calendar"] == "proleptic_gregorian"
        finally:
            ds_pro.close()
    finally:
        ds_std.close()

    mixed_dir = tmp_path / "mixed"
    mixed_dir.mkdir()
    _write_mf_grid(mixed_dir / "a.nc", [0, 1], units="days since 1500-01-01", calendar="standard")
    _write_mf_grid(mixed_dir / "b.nc", [2, 3], units="days since 1500-01-01", calendar="proleptic_gregorian")
    with pytest.raises(ValueError, match="Incompatible CF calendars"):
        streaming_mod.open_path_dataset(str(mixed_dir / "*.nc"))


@pytest.mark.parametrize(("label", "bad_times"), [("nonmonotonic", [0, 2, 1]), ("descending", [2, 1, 0])])
def test_intra_file_nonmonotonic_time_rejected(tmp_path: Path, label: str, bad_times: list[int]) -> None:
    single_dir = tmp_path / f"{label}_single"
    single_dir.mkdir()
    _write_mf_grid(
        single_dir / "only.nc", bad_times, values=np.ones((len(bad_times), 2, 2))
    )
    with pytest.raises(ValueError, match="not strictly increasing"):
        streaming_mod.open_path_dataset(str(single_dir / "*.nc"))

    worker_dir = tmp_path / f"{label}_worker"
    worker_dir.mkdir()
    _write_mf_grid(worker_dir / "a.nc", [0, 1], values=np.ones((2, 2, 2)))
    _write_mf_grid(worker_dir / "b.nc", bad_times, values=np.ones((len(bad_times), 2, 2)))
    with pytest.raises(ValueError, match="Invalid time coordinate|strictly increasing"):
        streaming_mod.open_path_dataset(str(worker_dir / "*.nc"))


def test_duplicate_and_overlapping_same_grid_timestamps_raise(tmp_path: Path) -> None:
    dup_dir = tmp_path / "dup"
    dup_dir.mkdir()
    _write_mf_grid(dup_dir / "a.nc", [0], values=np.ones((1, 2, 2)))
    _write_mf_grid(dup_dir / "b.nc", [0], values=np.full((1, 2, 2), 2.0))
    _write_mf_grid(dup_dir / "c.nc", [1], values=np.full((1, 2, 2), 3.0))
    with pytest.raises(ValueError, match="Overlapping or duplicate timestamps"):
        streaming_mod.open_path_dataset(str(dup_dir / "*.nc"))

    overlap_dir = tmp_path / "overlap"
    overlap_dir.mkdir()
    _write_mf_grid(overlap_dir / "a.nc", [0, 1], values=np.ones((2, 2, 2)))
    _write_mf_grid(overlap_dir / "b.nc", [1, 2], values=np.full((2, 2, 2), 2.0))
    with pytest.raises(ValueError, match="Overlapping or duplicate timestamps"):
        streaming_mod.open_path_dataset(str(overlap_dir / "*.nc"))


def test_per_file_static_mask_mismatch_is_not_silently_overridden(tmp_path: Path) -> None:
    data_dir = tmp_path / "data_var_mask"
    data_dir.mkdir()
    _write_mf_grid(
        data_dir / "a.nc",
        [0, 1],
        static_vars={"mask": (("lon",), np.array([1.0, 1.0]))},
    )
    _write_mf_grid(
        data_dir / "b.nc",
        [2, 3],
        static_vars={"mask": (("lon",), np.array([1.0, 0.0]))},
    )
    with pytest.raises(ValueError, match="differs across files|refusing"):
        streaming_mod.open_path_dataset(str(data_dir / "*.nc"))

    coord_dir = tmp_path / "coord_mask"
    coord_dir.mkdir()
    for i, mask in enumerate(([1.0, 1.0], [1.0, 0.0])):
        dates = pd.date_range("2000-01-01", periods=2) + pd.Timedelta(days=2 * i)
        ds_bad = xr.Dataset(
            {"sst": (("time", "lat", "lon"), np.ones((2, 2, 2)))},
            coords={
                "time": dates,
                "lat": [0.0, 1.0],
                "lon": [10.0, 11.0],
                "mask": (("lon",), np.asarray(mask)),
            },
        )
        ds_bad.to_netcdf(coord_dir / f"f{i}.nc")
    with pytest.raises(ValueError, match="conflicting values|differs across files|refusing"):
        streaming_mod.open_path_dataset(str(coord_dir / "*.nc"))


def test_4d_static_nav_lat_lon_opens_without_futurewarning_or_materialization(tmp_path: Path) -> None:
    d4 = tmp_path / "4d"
    d4.mkdir()
    ny = nx = 130
    y = np.arange(ny, dtype=np.float64)
    x = np.arange(nx, dtype=np.float64)
    nav_lat = np.broadcast_to(y[:, None], (ny, nx)).copy()
    nav_lon = np.broadcast_to(x[None, :], (ny, nx)).copy()
    for i in range(2):
        dates = pd.date_range("2000-01-01", periods=3) + pd.Timedelta(days=3 * i)
        arr = np.full((3, 2, ny, nx), float(i), dtype=np.float32)
        ds4 = xr.Dataset(
            {"temp": (("time", "depth", "y", "x"), arr)},
            coords={
                "time": dates,
                "depth": [0.0, 100.0],
                "y": y,
                "x": x,
                "nav_lat": (("y", "x"), nav_lat),
                "nav_lon": (("y", "x"), nav_lon),
            },
        )
        ds4.to_netcdf(d4 / f"f{i}.nc")

    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        ds_open, _ = streaming_mod.open_path_dataset(str(d4 / "*.nc"))
        try:
            assert dict(ds_open.sizes) == {"time": 6, "depth": 2, "y": ny, "x": nx}
            sub = ds_open["temp"].isel(time=slice(2, 4), y=slice(0, 2), x=slice(0, 2)).values
            assert sub.shape == (2, 2, 2, 2)
            np.testing.assert_array_equal(sub[0], 0.0)
            np.testing.assert_array_equal(sub[1], 1.0)
            np.testing.assert_array_equal(ds_open["nav_lat"].isel(y=slice(0, 2), x=slice(0, 3)).values, [[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]])
            streaming_mod._PROBE_CACHE.clear()
        finally:
            ds_open.close()


@pytest.mark.skipif(not Path("/proc/self/fd").is_dir(), reason="requires Linux /proc/self/fd")
def test_multifile_end_to_end_lifecycle_and_failure_paths_leak_no_fds(tmp_path: Path) -> None:
    da = _make_grid(n_years=2, n_lat=3, n_lon=4)
    d_dir = tmp_path / "lifecycle"
    d_dir.mkdir()
    nt = da.sizes["time"]
    boundaries = [0, nt // 3, 2 * nt // 3, nt]
    for i in range(3):
        da.isel(time=slice(boundaries[i], boundaries[i + 1])).to_dataset(name="sst").to_netcdf(
            d_dir / f"part_{i}.nc"
        )

    bad_dir = tmp_path / "bad_lifecycle"
    bad_dir.mkdir()
    _write_mf_grid(bad_dir / "a.nc", [0, 1], values=np.ones((2, 2, 2)))
    _write_mf_grid(bad_dir / "b.nc", [2, 1], values=np.ones((2, 2, 2)))

    def fd_count() -> int:
        return len(os.listdir("/proc/self/fd"))

    gc.collect()
    baseline_fds = fd_count()
    for _ in range(3):
        ds_life, _ = streaming_mod.open_path_dataset(str(d_dir / "*.nc"))
        try:
            window = ds_life["sst"].isel(time=slice(5, 10)).values
            assert window.shape == (5, 3, 4)
        finally:
            ds_life.close()
        gc.collect()
        assert fd_count() == baseline_fds

        with mx.detect(
            str(d_dir / "*.nc"),
            var="sst",
            event="high",
            baseline=mx.FixedBaseline("2001-01-01", "2002-12-31"),
            return_valid_count=True,
        ) as res:
            assert len(res.events) > 0
        gc.collect()
        assert fd_count() == baseline_fds

        with pytest.raises(KeyError):
            streaming_mod.open_data_input(str(d_dir / "*.nc"), var="does_not_exist")
        gc.collect()
        assert fd_count() == baseline_fds

        with pytest.raises(ValueError, match="Invalid time coordinate|strictly increasing"):
            streaming_mod.open_path_dataset(str(bad_dir / "*.nc"))
        gc.collect()
        assert fd_count() == baseline_fds


def _write_custom_mf_file(
    path: Path,
    times,
    values,
    *,
    time_dtype: str = "f8",
    time_units: str | None = "days since 2000-01-01",
    var_dtype: str = "f8",
    var_attrs: dict | None = None,
    extra_vars: dict[str, np.ndarray] | None = None,
) -> Path:
    t = np.asarray(times)
    arr = np.asarray(values, dtype=var_dtype)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        with netCDF4.Dataset(path, "w") as nc:
            nc.createDimension("time", len(t))
            nc.createDimension("lat", 2)
            nc.createDimension("lon", 2)
            tv = nc.createVariable("time", time_dtype, ("time",))
            tv[:] = t
            if time_units is not None:
                tv.units = time_units
            lv = nc.createVariable("lat", "f8", ("lat",))
            lv[:] = [0.0, 1.0]
            lonv = nc.createVariable("lon", "f8", ("lon",))
            lonv[:] = [0.0, 1.0]
            dv = nc.createVariable("sst", var_dtype, ("time", "lat", "lon"))
            dv[:] = arr.reshape(len(t), 2, 2)
            for key, val in (var_attrs or {}).items():
                setattr(dv, key, val)
            for name, extra in (extra_vars or {}).items():
                ev = nc.createVariable(name, extra.dtype, ("lat", "lon"))
                ev[:] = extra
    return path


def test_large_static_variable_differences_are_hashed_in_chunks(tmp_path: Path) -> None:
    n = 16385
    base = np.arange(n, dtype=np.float64)
    changed = base.copy()
    changed[-1] += 1.0
    p0 = _write_mf_grid(tmp_path / "a.nc", [0], static_vars={"big": (("x",), base)})
    p1 = _write_mf_grid(tmp_path / "b.nc", [1], static_vars={"big": (("x",), changed)})
    streaming_mod._PROBE_CACHE.clear()
    with pytest.raises(ValueError, match="Static non-time variable 'big' differs"):
        streaming_mod.open_path_dataset([p0, p1])
    # Identical large static data still opens normally.
    p2 = _write_mf_grid(tmp_path / "c.nc", [2], static_vars={"big": (("x",), base)})
    streaming_mod._PROBE_CACHE.clear()
    ds, _ = streaming_mod.open_path_dataset([p0, p2])
    try:
        np.testing.assert_array_equal(ds["big"].isel(x=[0, n - 1]).values, [base[0], base[-1]])
    finally:
        ds.close()


def test_schema_mismatch_does_not_bypass_duplicate_timestamp_validation(tmp_path: Path) -> None:
    p0 = _write_mf_grid(tmp_path / "a.nc", [0])
    p1 = _write_mf_grid(tmp_path / "b.nc", [0])
    p2 = _write_mf_grid(tmp_path / "c.nc", [1])
    p3 = _write_mf_grid(
        tmp_path / "d.nc",
        [2],
        static_vars={"extra": (("lat", "lon"), np.ones((2, 2)))},
    )
    streaming_mod._PROBE_CACHE.clear()
    with pytest.raises(ValueError, match="Overlapping or duplicate timestamps"):
        streaming_mod.open_path_dataset([p0, p1, p2, p3])


def test_cf_dtype_promotion_and_valid_range_are_not_truncated(tmp_path: Path) -> None:
    p0 = _write_custom_mf_file(
        tmp_path / "a.nc",
        [0, 1],
        [[[1, 1], [1, 1]], [[2, 2], [2, 2]]],
        var_dtype="i2",
    )
    p1 = _write_custom_mf_file(
        tmp_path / "b.nc",
        [2, 3],
        [[[3, 3], [3, 3]], [[5, 5], [5, 5]]],
        var_dtype="i2",
        var_attrs={"scale_factor": 0.5},
    )
    p_valid = _write_custom_mf_file(
        tmp_path / "valid.nc",
        [0, 1],
        [[[1, 1], [1, 1]], [[999, 999], [999, 999]]],
        var_dtype="i2",
        var_attrs={"valid_max": 10},
    )
    streaming_mod._PROBE_CACHE.clear()
    ds, _ = streaming_mod.open_path_dataset([p0, p1])
    try:
        assert ds["sst"].dtype == np.dtype(np.float64)
        np.testing.assert_array_equal(ds["sst"].values[:, 0, 0], [1.0, 2.0, 1.5, 2.5])
    finally:
        ds.close()
    streaming_mod._PROBE_CACHE.clear()
    ds_valid, _ = streaming_mod.open_path_dataset([p_valid])
    try:
        vals = ds_valid["sst"].values[:, 0, 0]
        assert np.issubdtype(ds_valid["sst"].dtype, np.floating)
        assert vals[0] == 1.0 and np.isnan(vals[1])
    finally:
        ds_valid.close()


def test_probe_cache_is_context_aware_and_bounded(tmp_path: Path) -> None:
    aux = np.ones((2, 2))
    p0 = _write_mf_grid(tmp_path / "a1.nc", [0], static_vars={"aux": (("lat", "lon"), aux)})
    p1 = _write_mf_grid(tmp_path / "a2.nc", [1], static_vars={"aux": (("lat", "lon"), aux)})
    p_subset = _write_mf_grid(tmp_path / "subset.nc", [2])
    streaming_mod._PROBE_CACHE.clear()
    ds, _ = streaming_mod.open_path_dataset([p0, p1])
    ds.close()
    assert p1.resolve() in {Path(k[0]).resolve() for k in streaming_mod._PROBE_CACHE}
    # Different template schema must not accept cached extra-variable probe as compatible.
    res = streaming_mod._open_time_concatenated([p_subset, p1], mask_and_scale=True)
    if res is not None:
        res.close()
        raise AssertionError("stale probe accepted extra variable")
    # mask_and_scale is part of the probe cache key and must not mix decoded/raw probes.
    raw_p = _write_custom_mf_file(
        tmp_path / "packed.nc",
        [0, 1],
        [[[3, 3], [3, 3]], [[5, 5], [5, 5]]],
        var_dtype="i2",
        var_attrs={"scale_factor": 0.5},
    )
    streaming_mod._PROBE_CACHE.clear()
    ds_scaled, _ = streaming_mod.open_path_dataset([raw_p], mask_and_scale=True)
    ds_raw, _ = streaming_mod.open_path_dataset([raw_p], mask_and_scale=False)
    try:
        np.testing.assert_array_equal(ds_scaled["sst"].values[:, 0, 0], [1.5, 2.5])
        np.testing.assert_array_equal(ds_raw["sst"].values[:, 0, 0], [3, 5])
    finally:
        ds_scaled.close()
        ds_raw.close()
    assert streaming_mod._PROBE_CACHE_MAX_ENTRIES == 65536


def test_numeric_and_cf_fractional_time_are_preserved_and_strictly_increasing(
    tmp_path: Path,
) -> None:
    p0 = _write_custom_mf_file(tmp_path / "n0.nc", [0], [[[1, 1], [1, 1]]], time_dtype="i4", time_units=None)
    p1 = _write_custom_mf_file(
        tmp_path / "n1.nc",
        [1.5, 1.75],
        [[[2, 2], [2, 2]], [[2, 2], [2, 2]]],
        time_dtype="f8",
        time_units=None,
    )
    streaming_mod._PROBE_CACHE.clear()
    ds, _ = streaming_mod.open_path_dataset([p0, p1])
    try:
        assert ds["time"].dtype.kind == "f"
        np.testing.assert_allclose(ds["time"].values, [0.0, 1.5, 1.75])
    finally:
        ds.close()
    c0 = _write_mf_grid(tmp_path / "c0.nc", [0], units="seconds since 2000-01-01")
    c1 = _write_mf_grid(tmp_path / "c1.nc", [1.5, 1.75], units="seconds since 2000-01-01")
    streaming_mod._PROBE_CACHE.clear()
    ds_cf, _ = streaming_mod.open_path_dataset([c0, c1])
    try:
        expected = np.array(["2000-01-01T00:00:00", "2000-01-01T00:00:01.5", "2000-01-01T00:00:01.75"], dtype="datetime64[ns]")
        np.testing.assert_array_equal(ds_cf["time"].values.astype("datetime64[ns]"), expected)
    finally:
        ds_cf.close()


def test_empty_sparse_selection_corrupt_error_and_parallel_probe(tmp_path, monkeypatch) -> None:
    pool_calls = []
    monkeypatch.setenv("SLURM_CPUS_PER_TASK", "2")

    class Pool(streaming_mod.concurrent.futures.ProcessPoolExecutor):
        def map(self, *args, **kwargs):
            results = list(super().map(*args, **kwargs))
            pool_calls.append((self._max_workers, len(results)))
            return results

    monkeypatch.setattr(streaming_mod.concurrent.futures, "ProcessPoolExecutor", Pool)
    paths = []
    for i in range(65):
        paths.append(_write_mf_grid(tmp_path / f"p{i:02d}.nc", [i], values=np.full((1, 2, 2), float(i))))
    streaming_mod._PROBE_CACHE.clear()
    ds, _ = streaming_mod.open_path_dataset(paths)
    try:
        assert pool_calls == [(2, 64)]
        assert ds.sizes["time"] == 65
        np.testing.assert_array_equal(ds["sst"].isel(time=[0, 35, 10]).values[:, 0, 0], [0.0, 35.0, 10.0])
        empty = ds["sst"].isel(time=np.array([], dtype=int)).values
        assert empty.shape == (0, 2, 2)
        all_false = ds["sst"].isel(time=np.zeros(65, dtype=bool)).values
        assert all_false.shape == (0, 2, 2)
    finally:
        ds.close()
    corrupt_dir = tmp_path / "corrupt"
    corrupt_dir.mkdir()
    good = _write_mf_grid(corrupt_dir / "good.nc", [0])
    bad = corrupt_dir / "bad.nc"
    bad.write_bytes(b"not a netcdf file")
    monkeypatch_open = streaming_mod._open_mfdataset_fallback
    called = {"n": 0}

    def _forbid_fallback(*args, **kwargs):
        called["n"] += 1
        return monkeypatch_open(*args, **kwargs)

    old = streaming_mod._open_mfdataset_fallback
    streaming_mod._open_mfdataset_fallback = _forbid_fallback
    try:
        with pytest.raises(OSError, match="Failed to read input file"):
            streaming_mod.open_path_dataset([good, bad])
    finally:
        streaming_mod._open_mfdataset_fallback = old
    assert called["n"] == 0


def test_pool_spawn_failure_falls_back_to_serial_probe(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    paths = [_write_mf_grid(tmp_path / f"s{i:02d}.nc", [i], values=np.full((1, 2, 2), float(i))) for i in range(65)]
    streaming_mod._PROBE_CACHE.clear()

    pool_calls = []
    monkeypatch.setenv("SLURM_CPUS_PER_TASK", "2")

    class _BrokenPool:
        def __init__(self, *args, **kwargs):
            pool_calls.append(kwargs["max_workers"])
            raise OSError("spawn failed")

    monkeypatch.setattr(streaming_mod.concurrent.futures, "ProcessPoolExecutor", _BrokenPool)
    ds, _ = streaming_mod.open_path_dataset(paths)
    try:
        assert ds.sizes["time"] == 65
        assert pool_calls == [2]
        np.testing.assert_array_equal(ds["sst"].isel(time=[0, 31]).values[:, 0, 0], [0.0, 31.0])
    finally:
        ds.close()


def test_duplicate_timestamps_rejected_even_when_template_has_extra_bounds_dim(tmp_path: Path) -> None:
    p0 = tmp_path / "f0.nc"
    p1 = tmp_path / "f1.nc"
    p2 = tmp_path / "f2.nc"
    p3 = tmp_path / "f3.nc"
    lat = np.array([0.0, 1.0])
    lon = np.array([10.0, 11.0])
    xr.Dataset(
        {
            "sst": (("time", "lat", "lon"), np.full((1, 2, 2), 10.0)),
            "time_bnds": (("time", "nv"), np.array([[-1.5, -0.5]])),
        },
        coords={"time": [-1], "lat": lat, "lon": lon},
    ).to_netcdf(p0)
    for path, tval, val in ((p1, 0, 11.0), (p2, 0, 12.0), (p3, 1, 13.0)):
        xr.Dataset(
            {"sst": (("time", "lat", "lon"), np.full((1, 2, 2), val))},
            coords={"time": [tval], "lat": lat, "lon": lon},
        ).to_netcdf(path)
    streaming_mod._PROBE_CACHE.clear()
    with pytest.raises(ValueError, match="Overlapping or duplicate timestamps"):
        streaming_mod.open_path_dataset([p0, p1, p2, p3])


def test_hash_variable_bounds_inner_axes_and_preserves_int64_above_2p53() -> None:
    v_a = xr.Variable(("z", "y", "x"), np.zeros((1, 16, 16), dtype=np.int64))
    arr_b = np.zeros((1, 16, 16), dtype=np.int64)
    arr_b[0, 0, 0] = (1 << 53) + 1
    arr_c = np.zeros((1, 16, 16), dtype=np.int64)
    arr_c[0, 0, 0] = 1 << 53
    h_b = streaming_mod._hash_variable(xr.Variable(("z", "y", "x"), arr_b), max_chunk_bytes=256)
    h_c = streaming_mod._hash_variable(xr.Variable(("z", "y", "x"), arr_c), max_chunk_bytes=256)
    assert h_b != h_c
    slices = list(streaming_mod._iter_bounded_slices((1, 4096, 4096), max_elems=131072))
    assert len(slices) == 128
    assert all((s[0].stop - s[0].start) * (s[1].stop - s[1].start) * (s[2].stop - s[2].start) <= 131072 for s in slices)
    assert streaming_mod._hash_variable(v_a, max_chunk_bytes=256) != h_b


def test_optional_cf_time_bounds_mixed_across_files_stays_on_fast_lazy_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """ORAS5 CONS/OPER regression: newer files add `time_counter_bnds(time_counter, bnds)`."""
    lat = np.array([[12.0, 12.0], [18.0, 18.0]], dtype=np.float32)
    lon = np.array([[112.0, 118.0], [112.0, 118.0]], dtype=np.float32)
    deptht = np.array([0.5, 50.0], dtype=np.float32)
    p_cons = tmp_path / "oras_199301_CONS.nc"
    p_oper = tmp_path / "oras_202312_OPER.nc"
    xr.Dataset(
        {"votemper": (("time_counter", "deptht", "y", "x"), np.full((1, 2, 2, 2), 20.0, dtype=np.float32))},
        coords={
            "time_counter": pd.to_datetime(["1993-01-16"]),
            "deptht": deptht,
            "nav_lat": (("y", "x"), lat),
            "nav_lon": (("y", "x"), lon),
        },
    ).to_netcdf(p_cons)
    xr.Dataset(
        {
            "votemper": (("time_counter", "deptht", "y", "x"), np.full((1, 2, 2, 2), 25.0, dtype=np.float32)),
            "time_counter_bnds": (
                ("time_counter", "bnds"),
                np.array([[pd.Timestamp("2023-12-01"), pd.Timestamp("2024-01-01")]]),
            ),
        },
        coords={
            "time_counter": pd.to_datetime(["2023-12-16"]),
            "deptht": deptht,
            "nav_lat": (("y", "x"), lat),
            "nav_lon": (("y", "x"), lon),
        },
    ).to_netcdf(p_oper)

    def _forbid_fallback(*args, **kwargs):
        raise AssertionError("ORAS5 mixed time_counter_bnds must stay on fast lazy path, never open_mfdataset")

    monkeypatch.setattr(streaming_mod, "_open_mfdataset_fallback", _forbid_fallback)
    for order in ([p_cons, p_oper], [p_oper, p_cons]):
        streaming_mod._PROBE_CACHE.clear()
        ds, resolved = streaming_mod.open_path_dataset(order)
        try:
            assert isinstance(ds, streaming_mod._LazyMultiFileDataset)
            assert [p.name for p in ds._mx_multifile_manifest.ordered_paths] == [
                "oras_199301_CONS.nc",
                "oras_202312_OPER.nc",
            ]
            assert "votemper" in ds.data_vars
            assert "time_counter_bnds" not in ds.variables
            np.testing.assert_allclose(ds["votemper"].isel(deptht=0, y=0, x=0).values, [20.0, 25.0])
        finally:
            ds.close()


def test_fast_netcdf4_probe_avoids_xarray_on_homogeneous_packed_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """ME-06 C3S regression: homogeneous packed NetCDF4 files probe via direct netCDF4 without xarray."""
    paths = []
    for i in range(4):
        p = _write_custom_mf_file(
            tmp_path / f"c3s_{i:02d}.nc",
            [i * 86400 + 43200],
            [[[100 + i, 100 + i], [100 + i, 100 + i]]],
            var_dtype="i2",
            var_attrs={"scale_factor": np.float32(0.01), "add_offset": np.float32(273.15)},
            time_dtype="i4",
            time_units="seconds since 1981-01-01 00:00:00",
        )
        paths.append(p)
    streaming_mod._PROBE_CACHE.clear()
    xr_probe_calls = {"n": 0}
    orig_xr_probe = streaming_mod._probe_file_xarray

    def _count_xr_probe(*args, **kwargs):
        xr_probe_calls["n"] += 1
        return orig_xr_probe(*args, **kwargs)

    monkeypatch.setattr(streaming_mod, "_probe_file_xarray", _count_xr_probe)
    ds, _ = streaming_mod.open_path_dataset(paths)
    try:
        assert xr_probe_calls["n"] == 0
        assert ds.sizes["time"] == 4
        expected_t = np.array(
            [f"1981-01-0{d}T12:00:00" for d in range(1, 5)],
            dtype="datetime64[ns]",
        )
        np.testing.assert_array_equal(ds["time"].values.astype("datetime64[ns]"), expected_t)
        np.testing.assert_allclose(
            ds["sst"].isel(lat=0, lon=0).values,
            [274.15, 274.16, 274.17, 274.18],
            rtol=1e-5,
            atol=1e-5,
        )
    finally:
        ds.close()


def test_fast_netcdf4_probe_edge_cases_match_xarray_and_reject_unsafe_aux(tmp_path: Path) -> None:
    """Codex 6.3 hotfix review regressions: ms-since units, int16+_FillValue static hash, strict aux shape, bounds attr."""
    # 1. Sub-second CF time (`milliseconds since ...`) must delegate to xarray, never misclassify as numeric.
    ms0 = _write_custom_mf_file(
        tmp_path / "ms0.nc",
        [0, 1000],
        [[[1, 1], [1, 1]], [[2, 2], [2, 2]]],
        time_dtype="i8",
        time_units="milliseconds since 2000-01-01 00:00:00",
    )
    ms1 = _write_custom_mf_file(
        tmp_path / "ms1.nc",
        [2000, 3000],
        [[[3, 3], [3, 3]], [[4, 4], [4, 4]]],
        time_dtype="i8",
        time_units="milliseconds since 2000-01-01 00:00:00",
    )
    streaming_mod._PROBE_CACHE.clear()
    ds_ms, _ = streaming_mod.open_path_dataset([ms0, ms1])
    try:
        assert ds_ms.sizes["time"] == 4
        assert np.issubdtype(ds_ms["time"].dtype, np.datetime64)
    finally:
        ds_ms.close()

    # 2. Static int16 variable with _FillValue (no missing samples) must hash identically in netCDF4 and xarray.
    p_f0 = tmp_path / "fill0.nc"
    p_f1 = tmp_path / "fill1.nc"
    for p, tval in ((p_f0, 0), (p_f1, 1)):
        with netCDF4.Dataset(p, "w") as nc:
            nc.createDimension("time", 1)
            nc.createDimension("lat", 2)
            nc.createDimension("lon", 2)
            tv = nc.createVariable("time", "f8", ("time",))
            tv.units = "days since 2000-01-01"
            tv[:] = [tval]
            lv = nc.createVariable("lat", "f8", ("lat",))
            lv[:] = [0.0, 1.0]
            lonv = nc.createVariable("lon", "f8", ("lon",))
            lonv[:] = [0.0, 1.0]
            sv = nc.createVariable("static_i16", "i2", ("lat", "lon"), fill_value=-9999)
            sv[:] = [[1, 2], [3, 4]]
            dv = nc.createVariable("sst", "f4", ("time", "lat", "lon"))
            dv[:] = np.full((1, 2, 2), float(tval), dtype=np.float32)
    streaming_mod._PROBE_CACHE.clear()
    ds_fill, _ = streaming_mod.open_path_dataset([p_f0, p_f1])
    try:
        assert isinstance(ds_fill, streaming_mod._LazyMultiFileDataset)
        np.testing.assert_array_equal(ds_fill["static_i16"].values, [[1.0, 2.0], [3.0, 4.0]])
    finally:
        ds_fill.close()

    # 3. 3-D scientific var named average_T1 or time_temperature_bounds is NOT optional; retained bnds vertex mismatch rejects fast path.
    assert not streaming_mod._is_optional_cf_time_aux("average_T1", ("time", "lat", "lon"), "time")
    assert not streaming_mod._is_optional_cf_time_aux("time_temperature_bounds", ("time", "lat", "lon", "nv"), "time")
    assert streaming_mod._is_optional_cf_time_aux("time_counter_bnds", ("time_counter", "bnds"), "time_counter")
    assert not streaming_mod._is_optional_cf_time_aux("time_bounds", ("time", "lat"), "time")
    assert streaming_mod._is_optional_cf_time_aux("average_DT", ("Time",), "Time")

    # 4. Dropped template time_bnds also strips dangling time.attrs['bounds'].
    b0 = tmp_path / "b0.nc"
    b1 = tmp_path / "b1.nc"
    lat = np.array([0.0, 1.0])
    lon = np.array([10.0, 11.0])
    ds0 = xr.Dataset(
        {
            "sst": (("time", "lat", "lon"), np.full((1, 2, 2), 10.0)),
            "time_bnds": (("time", "bnds"), np.array([[0.0, 1.0]])),
        },
        coords={"time": [0.0], "lat": lat, "lon": lon},
    )
    ds0["time"].attrs["bounds"] = "time_bnds"
    ds0.to_netcdf(b0)
    xr.Dataset(
        {"sst": (("time", "lat", "lon"), np.full((1, 2, 2), 11.0))},
        coords={"time": [1.0], "lat": lat, "lon": lon},
    ).to_netcdf(b1)
    streaming_mod._PROBE_CACHE.clear()
    ds_b, _ = streaming_mod.open_path_dataset([b0, b1])
    try:
        assert "time_bnds" not in ds_b.variables
        assert "bounds" not in ds_b["time"].attrs
        assert "bounds" not in ds_b["time"].encoding
    finally:
        ds_b.close()


@pytest.mark.parametrize("time_first", [False, True])
def test_sparse_lazy_mask_skips_empty_tile_and_crops_auxiliary(monkeypatch, tmp_path, request, time_first):
    data = xr.DataArray(np.ones((4, 6, 8)), dims=("time", "y", "x"), name="primary")
    aux = data.copy().rename("quality")
    aux[:, 4, 3] = 2
    aux.to_netcdf(tmp_path / "quality.nc")
    source = xr.open_dataarray(tmp_path / "quality.nc")
    request.addfinalizer(source.close)
    mask = mx.build_mask(aux=source, aux_max=1, aux_nan_as_valid=False)
    keep = np.zeros((6, 8), bool)
    keep[4:6, 2:5] = True
    reads = []
    original = xr.DataArray.isel

    def spy(self, indexers=None, **kwargs):
        if self.name in ("primary", "quality"):
            reads.append((self.name, indexers["y"], indexers["x"]))
        return original(self, indexers, **kwargs)

    monkeypatch.setattr(xr.DataArray, "isel", spy)
    tiles = streaming_mod.iter_spatial_tiles(("y", "x"), (6, 8), 24)
    for tile in tiles:
        out = streaming_mod._load_tile_2d(
            data, tile, "time", slice(1, 3), np.float64, mask, time_first=time_first, region_mask=keep,
        )
        expected = np.where(keep & (aux.values[0] <= 1), 1.0, np.nan)[tile.isel_dict["y"]]
        np.testing.assert_array_equal((out.T if time_first else out).reshape(3, 8, 2),
                                      np.repeat(expected[..., None], 2, axis=-1))
    assert sorted(reads) == [(name, slice(4, 6), slice(2, 5)) for name in ("primary", "quality")]


def test_mixed_precision_auto_events_are_order_independent(tmp_path):
    a = _write_custom_mf_file(tmp_path / "a.nc", [0], np.ones(4), var_dtype="f4")
    b = _write_custom_mf_file(tmp_path / "b.nc", range(1, 7), np.full(24, 1.00000001))
    for paths in ([a, b], [b, a]):
        with mx.detect(paths, working_dtype="auto", baseline=mx.FixedThreshold(1.0)) as result:
            assert len(result.events) == 4


def test_temperature_unit_aliases_and_mismatch(tmp_path):
    a, b, c = [
        _write_custom_mf_file(tmp_path / f"{i}.nc", [i], np.ones(4), var_attrs={"units": units})
        for i, units in enumerate(["°C", "degrees_Celsius", "K"])
    ]
    with streaming_mod.open_path_dataset([a, b])[0] as ds:
        assert ds.sizes["time"] == 2
    with pytest.raises(ValueError, match="units.*sst"):
        streaming_mod.open_path_dataset([a, c])


def test_spatial_cf_axis_cannot_be_dropped_as_optional_bounds(tmp_path):
    paths = [tmp_path / "a.nc", tmp_path / "b.nc"]
    ds = xr.Dataset({"sst": (("time", "row"), np.ones((1, 2)))}, coords={"time": [0], "row": [1, 2]})
    ds.row.attrs["axis"] = "Y"
    ds.to_netcdf(paths[0])
    ds["time_bounds"] = ds.sst
    ds.assign_coords(time=[1]).to_netcdf(paths[1])
    for order in (paths, paths[::-1]):
        assert streaming_mod._open_time_concatenated(order, mask_and_scale=True) is None


def test_equal_sized_longitude_mosaic(tmp_path):
    paths = [_write_mf_grid(tmp_path / f"{i}.nc", [0], lon=np.arange(i, i + 4)) for i in (0, 4)]
    with streaming_mod.open_path_dataset(paths)[0] as ds:
        np.testing.assert_array_equal(ds.lon, np.arange(8))


def test_wrapped_selection_reads_only_requested_runs(tmp_path, monkeypatch):
    paths = [_write_mf_grid(tmp_path / f"{i}.nc", [i], lon=np.arange(360),
                            values=np.tile(np.arange(360), (1, 2, 1))) for i in range(2)]
    reads = []
    read = streaming_mod._LazyMultiFileArray._read_file_raw

    def record(self, path, key, file_i):
        reads.append((file_i, list(range(360)[key[-1]])))
        return read(self, path, key, file_i)

    monkeypatch.setattr(streaming_mod._LazyMultiFileArray, "_read_file_raw", record)
    with streaming_mod.open_path_dataset(paths)[0] as ds:
        cropped = streaming_mod.slice_region(ds.sst, {"lon": [350, 10]}, time_dim="time")
        assert not reads
        np.testing.assert_array_equal(cropped.isel(time=1, lat=0, lon=slice(8, 12)), [358, 359, 0, 1])
        assert sorted(reads) == [(1, [0, 1]), (1, [358, 359])]


def test_native_read_holds_xarray_lock_and_fallback_releases_it(tmp_path, monkeypatch):
    from xarray.backends.locks import HDF5_LOCK

    path = _write_mf_grid(tmp_path / "a.nc", [0])
    locked = []

    class FailingReader:
        @staticmethod
        def Dataset(*args):
            locked.append(HDF5_LOCK.locked())
            raise RuntimeError("use fallback")

    with streaming_mod.open_path_dataset([path])[0] as ds:
        monkeypatch.setattr(streaming_mod, "_netCDF4", FailingReader)
        np.testing.assert_array_equal(ds.sst.values, np.ones((1, 2, 2)))
    assert locked == [True]


@pytest.mark.parametrize("packed", [False, True])
def test_integer_fill_and_packed_range_in_both_readers(tmp_path, monkeypatch, packed):
    from marine_extremes.spool import _spool_direct_worker

    attrs = {"valid_range": np.array([0, 10], "i2"), "scale_factor": 0.5, "add_offset": 20.0} if packed else {}
    path = _write_custom_mf_file(tmp_path / "data.nc", [0], [-32767, 0, 10, 11], var_dtype="i2", var_attrs=attrs)
    expected = [np.nan, 20, 25, np.nan] if packed else [-32767, 0, 10, 11]
    with streaming_mod.open_path_dataset([path])[0] as ds:
        if packed:
            monkeypatch.setattr(streaming_mod, "_netCDF4", None)
        np.testing.assert_array_equal(ds.sst.values.ravel(), expected)
        task = (str(path), "sst", True, "netcdf_range" if packed else "netcdf",
                ((0, 1), (0, 2), (0, 2)), 0, 0, 1, (0, 1, 2), ds.sst.dtype, "f8", 4)
        np.testing.assert_array_equal(_spool_direct_worker(task).ravel(), expected)


def test_unguarded_script_runs_once(tmp_path):
    import subprocess
    import sys

    for i in range(65):
        _write_mf_grid(tmp_path / f"{i}.nc", [i])
    script = tmp_path / "caller.py"
    script.write_text("""
from pathlib import Path
import marine_extremes as mx
from marine_extremes.streaming import open_path_dataset
with open("runs", "a") as f:
    f.write("x")
paths = sorted(Path(".").glob("*.nc"))
with open_path_dataset(paths)[0] as ds, mx.open_spool(ds.sst) as handle:
    assert ds.sizes["time"] == 65
""")
    proc = subprocess.run([sys.executable, "-Wdefault", script], cwd=tmp_path, timeout=90, check=True,
                          env=dict(os.environ, MX_SPOOL_WORKERS="2", SLURM_CPUS_PER_TASK="2"),
                          capture_output=True, text=True)
    assert "fork()" not in proc.stderr
    assert (tmp_path / "runs").read_text() == "x"


def test_full_shard_uses_streaming_tile_iterator():
    with patch.object(streaming_mod, "iter_spatial_tiles", wraps=streaming_mod.iter_spatial_tiles) as iterator:
        tiles = list(streaming_mod.iter_shard_tiles(("lat", "lon"), (4, 4), 4, 0, 16))
    iterator.assert_called_once_with(("lat", "lon"), (4, 4), 4)
    assert [(tile.flat_start, tile.flat_end) for tile in tiles] == [(0, 4), (4, 8), (8, 12), (12, 16)]


def test_preread_uses_streaming_tile_loader():
    data = xr.DataArray(
        np.arange(12.0).reshape(6, 2), dims=("time", "x"), coords={"time": pd.date_range("2001", periods=6)}
    )
    opened = streaming_mod.open_data_input(data)
    try:
        with patch.object(streaming_mod, "load_tile_as_pixels_x_time", wraps=streaming_mod.load_tile_as_pixels_x_time) as load:
            streaming_mod.preread_time_batched(opened, np.dtype("float64"), 16 * 1024**2)
        load.assert_called_once()
        np.testing.assert_array_equal(opened.da.values, data.values.T)
    finally:
        opened.close()


def test_probe_time_budget_evicts_lru_and_skips_oversized_entries(monkeypatch):
    from collections import OrderedDict

    from marine_extremes.inputs import probe

    monkeypatch.setattr(probe, "_PROBE_CACHE", OrderedDict())
    monkeypatch.setattr(probe, "_probe_time_bytes", 0)
    monkeypatch.setattr(probe, "_PROBE_TIME_LIMIT", 16)
    for key in "aba":
        probe._probe_cache_put((key,), probe._FileProbe(key, np.zeros(1)))
    probe._probe_cache_put(("c",), probe._FileProbe("c", np.zeros(1)))
    probe._probe_cache_put(("d",), probe._FileProbe("d", np.zeros(3)))
    assert list(probe._PROBE_CACHE) == [("a",), ("c",)]
    assert probe._probe_time_bytes == 16
