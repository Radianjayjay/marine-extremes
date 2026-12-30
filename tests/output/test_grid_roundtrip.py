from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import xarray as xr

import marine_extremes as mx
from marine_extremes import (
    CATEGORY_MISSING,
    DetectResult,
    DetrendedBaseline,
    EventCatalog,
    FixedBaseline,
    MovingBaseline,
)
from tests.support.grid_outputs import _make_io_grid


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
