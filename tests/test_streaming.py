"""Tests for multi-file glob streaming, tile memory budgeting, preread, and auto I/O strategy."""

from __future__ import annotations

import shutil
from collections import namedtuple
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import xarray as xr

import marine_extremes as mx
from marine_extremes import api as api_mod
from marine_extremes import runtime as runtime_mod


def _make_sst_sic_grid(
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
            assert res.events is not None
