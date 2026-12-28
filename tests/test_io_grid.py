"""Tests for gridded single-file outputs (.nc, .zarr, .npz), clim_out, chunks, and atomic overwrite guards."""

from __future__ import annotations

import dataclasses
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import xarray as xr
import yaml

import marine_extremes as mx
from marine_extremes import (
    CATEGORY_MISSING,
    DetectResult,
    DetrendedBaseline,
    EventCatalog,
    FixedBaseline,
    MovingBaseline,
)
from marine_extremes.io import OutputSpec, _compute_bounded_chunks, open_file_writer
from synthetic_data import make_grid_da
from synthetic_data import make_grid_da as _make_grid_da
from synthetic_data import make_sst_sic_grid as _make_sst_sic_grid


def _make_io_grid(
    *,
    n_years: int = 8,
    lat: int = 4,
    lon: int = 5,
    noon_timestamps: bool = False,
    seed: int = 123,
) -> xr.DataArray:
    rng = np.random.default_rng(seed)
    start = "2010-01-01 12:00:00" if noon_timestamps else "2010-01-01"
    end = f"{2010 + n_years - 1}-12-31 12:00:00" if noon_timestamps else f"{2010 + n_years - 1}-12-31"
    times = pd.date_range(start, end, freq="D")
    n_t = len(times)
    doy = times.dayofyear.to_numpy()
    seasonal = 16.0 + 4.5 * np.sin(2.0 * np.pi * (doy - 30) / 365.25)

    data = np.empty((n_t, lat, lon), dtype=np.float64)
    for i in range(lat):
        for j in range(lon):
            if i == 0:
                # Entire first lat row is land (exercises pure-land tile branch)
                data[:, i, j] = np.nan
            else:
                noise = rng.normal(0.0, 0.7, size=n_t)
                series = seasonal + 0.5 * i - 0.3 * j + noise
                series[120:132] += 4.2
                series[450:462] -= 4.0
                series[900:910] += 3.8
                data[:, i, j] = series

    return xr.DataArray(
        data,
        dims=("time", "lat", "lon"),
        coords={
            "time": times,
            "lat": np.linspace(-44.0, -41.0, lat),
            "lon": np.linspace(145.0, 149.0, lon),
        },
        name="sst",
        attrs={"units": "degC"},
    )



@pytest.mark.parametrize(
    "filename,mat_layout,has_grids,disk_backed",
    [
        ("run.nc", "v73", True, True),
        ("run_v73.mat", "v73", True, True),
        ("run_detectc.mat", "detectc", True, False),
        ("run.zarr", "v73", True, True),
        ("run.npz", "v73", True, False),
        ("events.parquet", "v73", False, True),
        ("events.feather", "v73", False, False),
        ("events.csv", "v73", False, False),
    ],
)
def test_strictly_single_file_detect_and_reopen(
    tmp_path: Path,
    filename: str,
    mat_layout: str,
    has_grids: bool,
    disk_backed: bool,
) -> None:
    da = _make_io_grid(noon_timestamps=True)
    ref = mx.detect(
        da,
        event="both",
        baseline=FixedBaseline("2010-01-01", "2015-12-31"),
        return_event_category_ts=True,
    )

    sub = tmp_path / f"case_{filename}_{mat_layout}"
    sub.mkdir()
    out_file = sub / filename

    res = mx.detect(
        da,
        event="both",
        baseline=FixedBaseline("2010-01-01", "2015-12-31"),
        return_event_category_ts=True,
        out=out_file,
        mat_layout=mat_layout,
        memory_limit="2MB",  # force multiple spatial tiles including pure-land tile
    )

    # STRICT SINGLE-TARGET INVARIANT: exactly 1 entry inside sub/, zero sidecars!
    entries = list(sub.iterdir())
    assert entries == [out_file]
    if filename.endswith(".zarr"):
        assert out_file.is_dir()
    else:
        assert out_file.is_file()
    assert res.out_path == out_file

    reopened = mx.open(out_file)
    assert reopened.events is not None
    assert reopened.events.is_disk_backed == disk_backed
    assert len(reopened.events) == len(ref.events) > 0

    # O(1) CSR cell lookup matches reference
    ref_cell = ref.events.isel(lat=2, lon=3)
    got_cell = reopened.events.isel(lat=2, lon=3)
    assert len(got_cell) == len(ref_cell) > 0
    np.testing.assert_array_equal(got_cell["duration"].to_numpy(), ref_cell["duration"].to_numpy())
    np.testing.assert_allclose(got_cell["int_max"].to_numpy(), ref_cell["int_max"].to_numpy(), atol=1e-12)
    np.testing.assert_allclose(got_cell["int_mean"].to_numpy(), ref_cell["int_mean"].to_numpy(), atol=1e-12)
    np.testing.assert_array_equal(got_cell["category_max"].to_numpy(), ref_cell["category_max"].to_numpy())
    np.testing.assert_array_equal(
        got_cell["event_type"].astype(str).to_numpy(),
        ref_cell["event_type"].astype(str).to_numpy(),
    )
    np.testing.assert_array_equal(
        pd.to_datetime(got_cell["date_start"]).to_numpy(dtype="datetime64[D]"),
        pd.to_datetime(ref_cell["date_start"]).to_numpy(dtype="datetime64[D]"),
    )

    if filename != "events.csv":
        np.testing.assert_array_equal(reopened.events.count_map().values, ref.events.count_map().values)

    if not has_grids:
        assert reopened.clim is None
        assert reopened.intensity_ts is None
        assert reopened.daily_category_ts is None
        return

    # Full gridded parity
    np.testing.assert_allclose(reopened.clim.values, ref.clim.values, rtol=0, atol=1e-12, equal_nan=True)
    np.testing.assert_allclose(reopened.thresh_high.values, ref.thresh_high.values, rtol=0, atol=1e-12, equal_nan=True)
    np.testing.assert_allclose(reopened.thresh_low.values, ref.thresh_low.values, rtol=0, atol=1e-12, equal_nan=True)
    np.testing.assert_allclose(reopened.intensity_ts.values, ref.intensity_ts.values, rtol=0, atol=1e-12, equal_nan=True)

    assert reopened.daily_category_ts.dtype == np.int8
    assert reopened.event_category_ts.dtype == np.int8
    np.testing.assert_array_equal(reopened.daily_category_ts.values, ref.daily_category_ts.values)
    np.testing.assert_array_equal(reopened.event_category_ts.values, ref.event_category_ts.values)
    assert np.all(reopened.daily_category_ts.values[0, :, :] == CATEGORY_MISSING)
    assert np.all(reopened.event_category_ts.values[0, :, :] == CATEGORY_MISSING)

    # Noon timestamps (12:00:00) survive roundtrip intact
    np.testing.assert_array_equal(
        reopened.intensity_ts.coords["time"].values.astype("datetime64[s]"),
        ref.intensity_ts.coords["time"].values.astype("datetime64[s]"),
    )

    # NetCDF and Zarr stores are directly readable with plain xarray (root grids)
    if filename == "run.nc":
        with xr.open_dataset(out_file) as ds_root:
            assert "clim" in ds_root and "intensity_ts" in ds_root and "events" not in ds_root
        with xr.open_dataset(out_file, group="events") as ds_ev:
            assert "int_max" in ds_ev and "grid_offsets" in ds_ev
            assert ds_ev.sizes["event"] == len(ref.events)
    if filename == "run.zarr":
        with xr.open_zarr(out_file, consolidated=False) as ds_root:
            assert "clim" in ds_root and "intensity_ts" in ds_root and ds_root["daily_category_ts"].dtype == np.int8


def test_result_save_and_catalog_save_single_files(tmp_path: Path) -> None:
    da = _make_io_grid()
    res = mx.detect(
        da,
        event="high",
        baseline=DetrendedBaseline(method="linear", start="2010-01-01", end="2015-12-31"),
        return_event_category_ts=True,
    )

    for fname, lay in [("s.nc", "v73"), ("s_v73.mat", "v73"), ("s_det.mat", "detectc"), ("s.zarr", "v73"), ("s.npz", "v73")]:
        d = tmp_path / f"save_{fname}"
        d.mkdir()
        p = res.save(d / fname, mat_layout=lay)
        assert list(d.iterdir()) == [p]
        r2 = DetectResult.open(p)
        assert r2.trend is not None
        np.testing.assert_allclose(r2.trend["slope_per_step"].values, res.trend["slope_per_step"].values, equal_nan=True)
        np.testing.assert_allclose(r2.clim.values, res.clim.values, equal_nan=True)
        assert len(r2.events) == len(res.events)

    # EventCatalog.save() across all formats
    for fname, lay in [
        ("c.parquet", "v73"),
        ("c.feather", "v73"),
        ("c.csv", "v73"),
        ("c.nc", "v73"),
        ("c_v73.mat", "v73"),
        ("c_det.mat", "detectc"),
        ("c.zarr", "v73"),
        ("c.npz", "v73"),
    ]:
        d = tmp_path / f"cat_{fname}"
        d.mkdir()
        p = res.events.save(d / fname, mat_layout=lay)
        assert list(d.iterdir()) == [p]
        c2 = EventCatalog.open(p)
        assert len(c2) == len(res.events)
        np.testing.assert_allclose(
            c2.isel(lat=1, lon=2)["int_cum"].to_numpy(),
            res.events.isel(lat=1, lon=2)["int_cum"].to_numpy(),
        )


def test_zero_events_1d_moving_4d_and_cftime_single_files(tmp_path: Path) -> None:
    # 1. Zero-event runs across ALL 7 single-file formats
    da = _make_io_grid(n_years=6, lat=2, lon=2)
    da_flat = xr.full_like(da, 20.0)
    for fname, lay in [
        ("z.nc", "v73"),
        ("z_v73.mat", "v73"),
        ("z_det.mat", "detectc"),
        ("z.zarr", "v73"),
        ("z.npz", "v73"),
        ("z.parquet", "v73"),
        ("z.feather", "v73"),
        ("z.csv", "v73"),
    ]:
        p = tmp_path / fname
        r = mx.detect(
            da_flat,
            event="high",
            baseline=FixedBaseline("2010-01-01", "2014-12-31"),
            out=p,
            mat_layout=lay,
        )
        assert p.exists()
        assert len(r.events) == 0
        if fname != "z.csv":
            assert r.events.isel(lat=0, lon=0).empty

    # 2. 1D time series with DetrendedBaseline -> .nc, .mat (v73 & detectc), .zarr, .npz
    s1d = da.isel(lat=1, lon=1).drop_vars(["lat", "lon"])
    r1d_mem = mx.detect(s1d, event="high", baseline=DetrendedBaseline(method="linear", start="2010-01-01", end="2014-12-31"))
    for fname, lay in [("d1.nc", "v73"), ("d1_v73.mat", "v73"), ("d1_det.mat", "detectc"), ("d1.zarr", "v73"), ("d1.npz", "v73")]:
        r1d = mx.detect(
            s1d,
            event="high",
            baseline=DetrendedBaseline(method="linear", start="2010-01-01", end="2014-12-31"),
            out=tmp_path / fname,
            mat_layout=lay,
        )
        assert len(r1d.events) == len(r1d_mem.events) > 0
        np.testing.assert_allclose(r1d.clim.values, r1d_mem.clim.values, equal_nan=True)
        assert r1d.trend is not None

    # 3. MovingBaseline (year, doy) -> .nc, .mat (v73), .zarr, .npz
    r_mov_mem = mx.detect(da, event="high", baseline=MovingBaseline(window_years=3, boundary="clamp"))
    for fname in ("mov.nc", "mov.mat", "mov.zarr", "mov.npz"):
        r_mov = mx.detect(
            da,
            event="high",
            baseline=MovingBaseline(window_years=3, boundary="clamp"),
            out=tmp_path / fname,
        )
        assert r_mov.clim.dims == ("lat", "lon", "year", "doy")
        np.testing.assert_allclose(r_mov.clim.values, r_mov_mem.clim.values, equal_nan=True)

    # 4. 4D (time, depth, lat, lon) -> .nc, .mat (v73 & detectc), .zarr
    da4 = xr.concat([da, da - 2.0], dim=xr.DataArray([5.0, 50.0], dims=["depth"], name="depth")).transpose(
        "time", "depth", "lat", "lon"
    )
    r4 = mx.detect(da4, event="high", baseline=FixedBaseline("2010-01-01", "2014-12-31"))
    p4_det = r4.to_mat(tmp_path / "four_d_detectc.mat", layout="detectc")
    p4_v73 = r4.to_mat(tmp_path / "four_d_v73.mat", layout="v73")
    p4_nc = r4.save(tmp_path / "four_d.nc")
    p4_zarr = r4.save(tmp_path / "four_d.zarr")
    assert p4_det.is_file() and p4_v73.is_file() and p4_nc.is_file() and p4_zarr.is_dir()
    assert mx.open(p4_nc).clim.dims == ("depth", "lat", "lon", "doy")
    assert mx.open(p4_zarr).clim.dims == ("depth", "lat", "lon", "doy")

    # 5. CMIP6 360_day cftime calendar roundtrip through .nc, .mat, .zarr
    pytest.importorskip("cftime")
    t360 = xr.date_range("2010-01-01", "2015-12-30", freq="D", calendar="360_day", use_cftime=True)
    rng = np.random.default_rng(77)
    arr360 = 18.0 + 3.0 * np.sin(2.0 * np.pi * np.arange(len(t360)) / 360.0) + rng.normal(0, 0.5, len(t360))
    arr360[50:62] += 4.0  # spans Feb 21..Mar 2 including Feb 30 in 360_day!
    da360 = xr.DataArray(arr360, dims=("time",), coords={"time": t360}, name="tos")
    for fname in ("cmip_360.nc", "cmip_360.mat", "cmip_360.zarr"):
        r360 = mx.detect(da360, event="high", out=tmp_path / fname)
        assert r360.clim.sizes["doy"] == 360
        assert len(r360.events) >= 1


def test_invalid_formats_and_directory_rejected(tmp_path: Path) -> None:
    da = _make_io_grid(n_years=4, lat=2, lon=2)
    with pytest.raises(ValueError, match="Cannot infer output format"):
        mx.detect(da, out=tmp_path / "bad_no_ext")
    with pytest.raises(ValueError, match="Unsupported out_format"):
        mx.detect(da, out=tmp_path / "out.xlsx", out_format="xlsx")
    with pytest.raises(ValueError, match="Unsupported mat_layout"):
        mx.detect(da, out=tmp_path / "out.mat", mat_layout="unknown")
    with pytest.raises(IsADirectoryError):
        mx.open(tmp_path)


@pytest.mark.parametrize("ext", [".nc", ".mat", ".zarr"])
def test_b1_inplace_save_same_path_preserves_data(tmp_path: Path, ext: str):
    da = _make_grid_da()
    p = tmp_path / f"inplace{ext}"
    r0 = mx.detect(da, baseline=("2000-01-01", "2002-12-31"), out=p)
    n_ev0 = len(r0.events)
    clim0 = r0.clim.values.copy()
    assert n_ev0 > 0
    r0.close()

    with mx.open(p) as r_lazy:
        r_lazy.save(p)

    with mx.open(p) as r_after:
        assert len(r_after.events) == n_ev0
        np.testing.assert_allclose(r_after.clim.values, clim0, equal_nan=True)
    # Zero leftover staging files
    leftovers = [f for f in tmp_path.iterdir() if ".tmp." in f.name]
    assert leftovers == []


def test_b1_failed_writer_preserves_existing_file(tmp_path: Path):
    da = _make_grid_da()
    p = tmp_path / "existing.nc"
    r = mx.detect(da, baseline=("2000-01-01", "2002-12-31"), out=p)
    orig_size = p.stat().st_size
    r.close()

    spec = OutputSpec(
        spatial_dims=("lat", "lon"),
        spatial_shape=(2, 3),
        spatial_coords={"lat": np.array([10.0, 11.0]), "lon": np.array([120.0, 121.0, 122.0])},
        det_time=da.coords["time"].values,
        write_clim=True,
        write_events=True,
    )
    w = open_file_writer(p, "netcdf", spec)
    # Abort without finalize -> existing file untouched, temp file removed
    w.close()
    assert p.stat().st_size == orig_size
    assert [f for f in tmp_path.iterdir() if ".tmp." in f.name] == []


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


def test_b3_context_manager_and_no_fd_leak(tmp_path: Path):
    da = _make_grid_da()
    nc_p = tmp_path / "fd_test.nc"
    mat_p = tmp_path / "fd_test.mat"
    with mx.detect(da, baseline=("2000-01-01", "2002-12-31"), out=nc_p) as r:
        r.save(mat_p)

    if os.path.isdir("/proc/self/fd"):
        before = len(os.listdir("/proc/self/fd"))
        for _ in range(20):
            with mx.open(nc_p, events_in_memory=True) as r1:
                assert len(r1.events) > 0
            with mx.open(mat_p, events_in_memory=True) as r2:
                assert len(r2.events) > 0
            cat = mx.EventCatalog.open(nc_p)
            assert len(cat) > 0
        after = len(os.listdir("/proc/self/fd"))
        assert after - before <= 2


def test_b9_npz_forbids_pickle_and_roundtrips_strings(tmp_path: Path):
    # Craft an NPZ containing a pickled object array
    evil_p = tmp_path / "evil.npz"
    np.savez(evil_p, marine_extremes_meta_json=np.array([{"evil": 1}], dtype=object))
    with pytest.raises(ValueError, match="Object arrays cannot be loaded when allow_pickle=False"):
        mx.open(evil_p)

    dates = pd.date_range("2000-01-01", "2001-12-31", freq="D")
    vals = np.full((dates.size, 2), 20.0)
    vals[60:70, 0] = 26.0
    da = xr.DataArray(vals, dims=("time", "station"), coords={"time": dates, "station": np.array(["ST_A", "ST_B"], dtype=object)})
    ok_p = tmp_path / "safe.npz"
    mx.detect(da, baseline=mx.FixedThreshold(threshold_high=23.0, climatology=20.0), out=ok_p)
    r = mx.open(ok_p)
    assert len(r.events.sel(station="ST_A")) == 1


def test_r2_string_coords_with_events_no_sigsegv_zarr_csv_and_none_slot(tmp_path: Path):
    dates = pd.date_range("2000-01-01", "2001-12-31", freq="D")
    vals = np.full((dates.size, 2), 20.0)
    vals[60:72, 0] = 26.0  # only S1 has an event; S2 has 0 events
    da = xr.DataArray(vals, dims=("time", "station"), coords={"time": dates, "station": ["S1", "S2"]})

    # All formats with events > 0 + string coords: NetCDF (no SIGSEGV!), Zarr (no StringDType crash!), CSV (keeps S2!)
    for ext in (".nc", ".zarr", ".npz", ".parquet", ".feather", ".csv"):
        p = tmp_path / f"str_events{ext}"
        with mx.detect(da, baseline=mx.FixedThreshold(threshold_high=23.0, climatology=20.0), out=p) as r:
            assert len(r.events) == 1
            for _ in range(5):
                df1 = r.events.sel(station="S1")
                df2 = r.events.sel(station="S2")
                df_all = r.events.to_pandas()
                assert len(df1) == 1 and str(df1["station"].iloc[0]) == "S1"
                assert len(df2) == 0
                assert len(df_all) == 1

    # Zero-event Zarr & CSV: isel/to_pandas & CSV->MAT export must not crash
    da0 = xr.DataArray(np.full((dates.size, 2), 20.0), dims=("time", "station"), coords={"time": dates, "station": ["S1", "S2"]})
    z0 = tmp_path / "zero_str_read.zarr"
    with mx.detect(da0, baseline=mx.FixedThreshold(threshold_high=25.0, climatology=20.0), out=z0) as rz0:
        assert len(rz0.events.isel(station=0)) == 0
        assert len(rz0.events.to_pandas()) == 0

    c0 = tmp_path / "zero_ev.csv"
    mx.detect(_make_grid_da() * 0.0 + 20.0, baseline=mx.FixedThreshold(threshold_high=25.0, climatology=20.0), out=c0)
    r_c0 = mx.open(c0)
    r_c0.events.to_mat(tmp_path / "zero_from_csv.mat")

    # CSV unpopulated string slot must NOT match sel(station="None")
    vals2 = np.full((dates.size, 2), 20.0)
    vals2[60:70, 1] = 26.0  # slot 0 has no events -> None in reopened CSV
    da2 = xr.DataArray(vals2, dims=("time", "station"), coords={"time": dates, "station": ["S0", "S1"]})
    c2 = tmp_path / "gap_str.csv"
    mx.detect(da2, baseline=mx.FixedThreshold(threshold_high=23.0, climatology=20.0), out=c2)
    cat_c2 = mx.EventCatalog.open(c2)
    with pytest.raises(KeyError):
        cat_c2.sel(station="None")


def test_code_review_012_fixes_zarr_5digit_iso_chunks_and_cf_time_da(tmp_path: Path) -> None:
    from marine_extremes.calendar import _parse_iso_strings_to_dt64, parse_csv_date_series
    from marine_extremes.catalog import DiskEventStore, MemoryEventStore

    # 1. FixedBaseline and DetrendedBaseline support clim_dtype="float32"
    dates = pd.date_range("2000-01-01", "2001-12-31", freq="D")
    rng = np.random.default_rng(19)
    arr = (20.0 + rng.normal(0.0, 0.5, (dates.size, 2, 2))).astype(np.float32)
    arr[20:30] += 5.0
    da = xr.DataArray(arr, dims=("time", "lat", "lon"), coords={"time": dates, "lat": [0.0, 1.0], "lon": [0.0, 1.0]}, name="sst")
    r_fix32 = mx.detect(da, baseline=mx.FixedBaseline(), clim_dtype="float32")
    r_det32 = mx.detect(da, baseline=mx.DetrendedBaseline("linear"), clim_dtype="float32")
    assert r_fix32.clim is not None and r_fix32.clim.dtype == np.dtype(np.float32)
    assert r_det32.clim is not None and r_det32.clim.dtype == np.dtype(np.float32)

    # 2. 5-digit ISO strings preserve time-of-day and timezone offsets (roll over to next UTC day)
    parsed_utc = _parse_iso_strings_to_dt64(["10000-01-01T23:00:00-05:00", "10000-01-02T23:00:00-05:00"])
    assert str(parsed_utc[0]) == "10000-01-02T04:00:00"
    assert str(parsed_utc[1]) == "10000-01-03T04:00:00"
    vals_y10k = np.full(40, 20.0)
    vals_y10k[5:12] = 28.0
    with pytest.raises(ValueError, match="unique calendar dates"):
        mx.detect(vals_y10k[:2], time=["10000-01-01T00:00:00", "10000-01-01T12:00:00"], baseline=mx.FixedThreshold(threshold_high=25.0))

    # 3. Year >= 10000 Zarr round-trip and CSV reopen preserve expected dtypes
    t_10k = pd.Series(parse_csv_date_series(pd.Series(["10000-01-01", "10000-01-02"]))).to_numpy()
    assert t_10k.dtype == np.dtype("datetime64[s]")
    dates_10k = np.array([np.datetime64("10000-01-01", "s") + np.timedelta64(i, "D") for i in range(40)])
    zarr_p = tmp_path / "year10000.zarr"
    csv_p = tmp_path / "year10000.csv"
    with mx.detect(vals_y10k, time=dates_10k, baseline=mx.FixedThreshold(threshold_high=25.0, climatology=20.0), out=zarr_p) as rz:
        assert len(rz.events) == 1
        assert str(rz.events.to_pandas()["date_start"].iloc[0]).startswith("10000-01-06")
    with mx.open(zarr_p) as rz2:
        assert len(rz2.events) == 1
        assert rz2.intensity_ts is not None
    with mx.detect(vals_y10k, time=dates_10k, baseline=mx.FixedThreshold(threshold_high=25.0, climatology=20.0), out=csv_p) as rc:
        assert rc.events.to_pandas()["date_start"].dtype == np.dtype("datetime64[s]")
    with mx.open(csv_p) as rc2:
        assert rc2.events.to_pandas()["date_start"].dtype == np.dtype("datetime64[s]")

    # 4. MemoryEventStore.iter_chunks respects chunk_rows and both stores validate chunk_rows >= 1
    assert len(list(r_fix32.events.iter_chunks(chunk_rows=2))) >= 2
    with pytest.raises(ValueError, match="chunk_rows"):
        list(r_fix32.events.iter_chunks(chunk_rows=0))
    mem_store = MemoryEventStore(r_fix32.events._store.to_arrow())
    assert len(list(mem_store.iter_chunks(len(r_fix32.events), chunk_rows=1))) == max(1, len(r_fix32.events))
    disk_store = DiskEventStore(zarr_p, slice_fn=lambda s, e: mem_store.slice_rows(s, e), read_all_fn=lambda: mem_store.to_arrow())
    with pytest.raises(ValueError, match="chunk_rows"):
        list(disk_store.iter_chunks(len(r_fix32.events), chunk_rows=0))

    # 5. Raw ndarray + CF numeric DataArray time= preserves units/calendar attrs
    cf_time_da = xr.DataArray(
        np.arange(40, dtype=np.float64),
        dims=("time",),
        attrs={"units": "days since 2000-01-01 00:00:00", "calendar": "noleap"},
    )
    r_cf_np = mx.detect(vals_y10k, time=cf_time_da, baseline=mx.FixedThreshold(threshold_high=25.0, climatology=20.0))
    assert r_cf_np.metadata["calendar"] == "noleap"
    assert len(r_cf_np.events) == 1


def test_clim_out_and_return_valid_count_exact_parity_across_baselines(tmp_path: Path, monkeypatch) -> None:
    """detect(..., clim_out=..., return_valid_count=True) matches compute_climatology at rtol=0, atol=0."""
    sst_da, _ = _make_sst_sic_grid(start="2001-01-01", end="2006-12-31", n_lat=6, n_lon=4)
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
    sst_da, _ = _make_sst_sic_grid(start="2001-01-01", end="2002-12-31", n_lat=3, n_lon=2)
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


def test_review_round2_mask_overwrite_mcp_clim_out_formats_and_config_squeeze(tmp_path: Path) -> None:
    """Regression tests for round-2 review items 1, 4, 5, 7, 8, and 9."""
    import json

    import netCDF4

    from marine_extremes import mcp_server
    from marine_extremes.streaming import detect_compressed_fullframe_netcdf

    sst_da, sic_da = _make_sst_sic_grid(start="2001-01-01", end="2003-12-31", n_lat=8, n_lon=6)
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


def test_event_catalog_filter_and_iter_filtered_stream_in_source_order(monkeypatch: pytest.MonkeyPatch):
    from marine_extremes.catalog import EventCatalog

    catalog = mx.detect(_make_io_grid(n_years=3, lat=2, lon=2), event="both").events
    source = catalog.to_pandas()
    expected_filter = source[(source["event_type"] == "high") & (source["duration"] >= 5)].reset_index(drop=True)
    expected_iter = source[source["duration"] >= 5].reset_index(drop=True)

    def _unexpected(*args: object, **kwargs: object) -> object:
        raise AssertionError("streaming catalog filtering must not load or traverse the full catalog")

    monkeypatch.setattr(EventCatalog, "to_pandas", _unexpected)
    filtered = catalog.filter(event_type="mhw", min_duration=5)
    pd.testing.assert_frame_equal(filtered.reset_index(drop=True), expected_filter)

    chunks = list(catalog.iter_filtered(min_duration=5, chunk_rows=2))
    assert chunks and all(isinstance(chunk, pd.DataFrame) for chunk in chunks)
    pd.testing.assert_frame_equal(pd.concat(chunks, ignore_index=True), expected_iter)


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


def test_async_writer_overlap_order_exception_and_netcdf_guard(monkeypatch: pytest.MonkeyPatch) -> None:
    import threading
    import time as time_mod
    from types import SimpleNamespace

    from marine_extremes.execution import _can_overlap_writes, run_tiles
    from marine_extremes.streaming import iter_spatial_tiles

    class _Sink:
        fmt = "zarr"

        def __init__(self, fail_on: int | None = None):
            self.order: list[int] = []
            self.fail_on = fail_on
            self.first_write_started = threading.Event()
            self.second_compute_entered = threading.Event()
            self.overlap: list[bool] = []

        def record_tile(self, tile, active_local, cal_det, **kwargs):
            idx = len(self.order)
            if idx == 0:
                self.first_write_started.set()
                self.overlap.append(self.second_compute_entered.wait(timeout=2.0))
            if self.fail_on == idx:
                raise RuntimeError("sink boom")
            if idx == 0:
                time_mod.sleep(0.01)
            self.order.append(tile.flat_start)

    class _Prepared:
        def __init__(self, opened, sink: _Sink):
            self.ctx = SimpleNamespace(
                opened=opened, cal_det="cal", return_diagnostics=False
            )
            self.last_tile_io_sec = 0.01
            self.last_tile_prep_sec = 0.02
            self.last_tile_compute_sec = 0.03
            self._i = 0
            self._sink = sink

        def run_tile(self, tile):
            if self._i == 1:
                self._sink.first_write_started.wait(timeout=2.0)
                self._sink.second_compute_entered.set()
            self._i += 1
            return np.zeros(tile.n_pixels, dtype=np.int32), None

    opened = SimpleNamespace(spool=None, owns_spool=False)
    tiles = list(iter_spatial_tiles(("lat", "lon"), (4, 4), 4))
    assert len(tiles) == 4
    sink = _Sink()
    prepared = _Prepared(opened, sink)
    logs: list[str] = []
    io_s, prep_s, comp_s, write_s = run_tiles(
        prepared, tiles, sink, None, {}, time_mod.perf_counter(), logs.append
    )
    assert sink.order == [t.flat_start for t in tiles]
    assert sink.overlap == [True], f"expected overlapping async write, got {sink.overlap}"
    assert write_s >= 0.0 and io_s > 0.0 and prep_s > 0.0 and comp_s > 0.0
    assert logs and all("write=" in line for line in logs)
    assert not [t for t in threading.enumerate() if t.name.startswith("mx-writer")]

    # Writer exception must propagate cleanly and join the writer thread.
    bad_sink = _Sink(fail_on=1)
    bad_prepared = _Prepared(opened, bad_sink)
    with pytest.raises(RuntimeError, match="sink boom"):
        run_tiles(bad_prepared, tiles, bad_sink, None, {}, time_mod.perf_counter(), lambda _s: None)
    assert not [t for t in threading.enumerate() if t.name.startswith("mx-writer")]

    # NetCDF/MAT (HDF5-backed) writers are never overlapped because external baselines/masks may read HDF5.
    nc_sink = SimpleNamespace(fmt="netcdf")
    assert not _can_overlap_writes(nc_sink, None, opened)
    assert not _can_overlap_writes(nc_sink, None, SimpleNamespace(spool=object()))
    assert not _can_overlap_writes(SimpleNamespace(fmt="mat"), None, SimpleNamespace(spool=object()))
    assert _can_overlap_writes(SimpleNamespace(fmt="zarr"), None, opened)
    assert _can_overlap_writes(SimpleNamespace(fmt="parquet"), None, opened)
    # NetCDF clim side-writer is also never overlapped on a background thread.
    nc_clim = SimpleNamespace(_fmt="netcdf")
    assert not _can_overlap_writes(SimpleNamespace(fmt="parquet"), nc_clim, opened)
    assert not _can_overlap_writes(SimpleNamespace(fmt="parquet"), nc_clim, SimpleNamespace(spool=object()))
    monkeypatch.setenv("MX_ASYNC_WRITE", "0")
    assert not _can_overlap_writes(SimpleNamespace(fmt="zarr"), None, opened)


def test_completed_tile_arrays_released_before_next_compute():
    import time
    import weakref
    from types import SimpleNamespace

    from marine_extremes.execution import run_tiles
    from marine_extremes.streaming import iter_spatial_tiles

    refs = []

    def compute(tile):
        assert all(ref() is None for ref in refs)
        arrays = dict(events={}, anomalies=np.ones((2, 2)), diagnostic_bits=np.ones(2, "u1"), clim=np.ones(2))
        refs.extend(weakref.ref(a) for a in list(arrays.values())[1:])
        return np.arange(tile.n_pixels), arrays

    prepared = SimpleNamespace(
        ctx=SimpleNamespace(opened=SimpleNamespace(spool=None), cal_det=None, return_diagnostics=True),
        run_tile=compute, last_tile_io_sec=0, last_tile_prep_sec=0, last_tile_compute_sec=0,
    )
    sink = SimpleNamespace(fmt="netcdf", record_tile=lambda *args, **kwargs: None)
    run_tiles(prepared, list(iter_spatial_tiles(("x",), (2,), 1)), sink, None, {}, time.perf_counter(), print)

def _grid():
    return xr.DataArray(
        np.full((10, 2, 2), 2.), dims=("time", "j", "i"), name="sst",
        coords={"time": xr.date_range("2001", periods=10), "j": [0, 1], "i": [1, 2],
                "nav_lat": (("j", "i"), [[13., 13.], [14., 14.]]),
                "nav_lon": (("j", "i"), [[-170., 120.], [-170., 120.]])},
    )

# From test_v1_m2_science.py
@pytest.mark.parametrize("squeeze", [True, "depth"])
def test_squeezed_alias_and_broadcast(tmp_path, squeeze):
    data = _grid().expand_dims(depth=[0.], axis=1)
    data.depth.attrs["units"] = "m"
    other = data.rename(depth="zlev")
    static = data.isel(time=0, depth=0, drop=True) > 0
    with mx.detect(data, mask=static, baseline=mx.FixedBaseline(clim_data=other), squeeze_singleton=squeeze):
        pass
    with (mx.detect(data, mask=static, baseline=mx.FixedThreshold(1)) as labeled,
          mx.detect(data, mask=static.values, baseline=mx.FixedThreshold(1)) as positional):
        assert labeled.events.to_pandas().equals(positional.events.to_pandas())
    wrong = other.assign_coords(zlev=[100.])
    unit_conflict = other.copy(deep=True)
    unit_conflict.zlev.attrs["units"] = "km"
    opts = dict(squeeze_singleton=squeeze, shard=(0, 2))
    with pytest.raises(ValueError, match="coordinate 'depth'"):
        mx.detect(data, mask=wrong > 0, **opts)
    with pytest.raises(ValueError, match="units"):
        mx.detect(data, baseline=mx.FixedBaseline(clim_data=unit_conflict), **opts)
    ds = mx.compute_climatology(wrong, squeeze_singleton=True)
    with pytest.raises(ValueError, match="coordinate 'depth'"):
        mx.compute_climatology(data, baseline=mx.FixedBaseline(clim_data=wrong), **opts)
    path = tmp_path / "side.nc"
    with mx.detect(wrong, squeeze_singleton=True, clim_out=path):
        pass
    with xr.open_dataset(path) as side, pytest.raises(ValueError, match="coordinate 'depth'"):
        mx.detect(data, baseline=mx.ExternalClimatology.from_dataset(side), **opts)
    with mx.open_spool(wrong, squeeze_singleton=True, spool_dir=tmp_path, shard=(0, 2)) as spool:
        for base in (mx.FixedBaseline(clim_data=spool), mx.FixedBaseline(clim_data=wrong),
                     mx.FixedThreshold(wrong.isel(time=0, drop=True)), mx.ExternalClimatology.from_dataset(ds)):
            with pytest.raises(ValueError, match="coordinate 'depth'"):
                mx.detect(data, baseline=base, **opts)

TH = mx.FixedThreshold(1)

T = np.arange("2001-01-01", "2001-01-11", dtype="datetime64[D]")

def field(axis: str = "x", labels=(0, 1), values: float = 2.0) -> xr.DataArray:
    """Ten-day field that yields exactly one event per cell."""
    data = np.full((T.size, len(labels)), values, dtype=np.float64)
    return xr.DataArray(
        data, dims=("time", axis), coords={"time": T, axis: list(labels)}, name="sst"
    )

# From test_v1_m3_geo_catalog.py
@pytest.mark.parametrize("fmt", ["nc", "parquet"])
def test_events_group_name_collision(tmp_path, fmt):
    path = tmp_path / f"collision.{fmt}"
    with mx.detect(field("events", [1, 2]), out=path, baseline=TH):
        pass
    with mx.open(path) as result:
        assert result.events.sel(coord_events=2).pixel_idx.tolist() == [1]

OPTIONS = dict(
    baseline=mx.FixedThreshold(0), return_clim=False, return_intensity_ts=True, return_daily_category_ts=False
)

CLIM_OPTIONS = {**OPTIONS, "baseline": mx.FixedBaseline(), "return_clim": True}

@pytest.fixture
def grid():
    return make_grid_da(shape=(4, 3)).isel(time=slice(12)).assign_coords(lat=np.arange(4))

# From test_v1_r2_io_sharding_parity_fixes.py
@pytest.mark.parametrize(
    ("rename", "options"),
    [
        ({"lat": "doy"}, CLIM_OPTIONS),
        ({"lat": "year"}, {**CLIM_OPTIONS, "baseline": mx.MovingBaseline(window_years=2, center=True, boundary="clamp")}),
        ({"lat": "clim"}, CLIM_OPTIONS),
        ({"lat": "intensity_ts"}, OPTIONS),
    ],
)
def test_colliding_spatial_dim_rejected_upfront(grid, rename, options):
    with pytest.raises(ValueError, match="collide with output variable or dimension names"):
        mx.detect(grid.rename(**rename), **options)

# From test_v1_r2_io_sharding_parity_fixes.py
def test_to_dataset_rejects_colliding_spatial_dim(grid):
    with mx.detect(grid, **CLIM_OPTIONS) as result:
        colliding = dataclasses.replace(result, intensity_ts=result.intensity_ts.rename(lat="clim"))
        with pytest.raises(ValueError, match="collide with output variable names"):
            colliding.to_dataset()

# From test_v1_r2_io_sharding_parity_fixes.py
@pytest.mark.parametrize("fmt", ["mat_detectc", "feather"])
def test_reserved_spatial_dim_reopens(tmp_path, grid, fmt):
    renamed = grid.rename(lon="pixel")
    out = tmp_path / ("events.mat" if fmt == "mat_detectc" else "events.feather")
    with mx.detect(renamed, out=out, out_format=fmt, **OPTIONS):
        pass
    reopened = mx.open(out)
    assert reopened.events.spatial_dims == ("lat", "pixel")
    assert set(reopened.events.spatial_coords["pixel"].tolist()) <= set(np.asarray(renamed["pixel"].values).tolist())

# From test_v1_r2_io_sharding_parity_fixes.py
def test_netcdf_event_table_keeps_reserved_long_string_coords(tmp_path, grid):
    lat_vals = [f"station-{i}-" + "é" * 130 for i in range(4)]  # > 256 UTF-8 bytes each
    da = grid.assign_coords(lat=np.array(lat_vals)).rename(lat="event_type", lon="coord_event_type")
    out = tmp_path / "e.nc"
    with mx.detect(da, out=out, **OPTIONS):
        pass
    reopened = mx.open(out)
    assert reopened.events.spatial_dims == ("event_type", "coord_event_type")
    assert reopened.events.spatial_coords["event_type"].tolist() == lat_vals
    table = reopened.events.to_arrow()  # the /events string columns are sized per event-table column name
    assert set(table["coord_event_type"].to_pylist()) == set(lat_vals)
    assert set(table["coord_coord_event_type"].to_pylist()) == set(np.asarray(da.coord_event_type.values).tolist())
