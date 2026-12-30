from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import xarray as xr

import marine_extremes as mx
from marine_extremes.sharding import (
    init_zarr_output,
    merge_shards,
)
from tests.support.shards import _make_test_grid


def test_crossed_threshold_steps_reach_companions_and_merge(tmp_path):
    da = _make_test_grid(n_lat=4, n_lon=4, seed=1201)
    # _ZarrRegionWriter preserves post-loop crossed_threshold_steps & timing_breakdown in companion Parquet
    ext_cross = mx.ExternalClimatology(
        seas=xr.DataArray(np.full((4, 4, 366), 18.0), dims=("lat", "lon", "doy"), coords={"lat": da.lat, "lon": da.lon, "doy": np.arange(1, 367)}),
        thresh_high=xr.DataArray(np.full((4, 4, 366), 17.0), dims=("lat", "lon", "doy"), coords={"lat": da.lat, "lon": da.lon, "doy": np.arange(1, 367)}),
        thresh_low=xr.DataArray(np.full((4, 4, 366), 19.0), dims=("lat", "lon", "doy"), coords={"lat": da.lat, "lon": da.lon, "doy": np.arange(1, 367)}),
    )
    z_cross = init_zarr_output(da, tmp_path / "z_cross.zarr", shard_count=2, event="both", baseline=ext_cross)
    ev_cross_paths = []
    for i in range(2):
        with pytest.warns(UserWarning, match="thresh_high < thresh_low"):
            with mx.detect(da, event="both", baseline=ext_cross, out=z_cross, shard=f"{i}/2", zarr_region=True) as rc:
                ev_cross_paths.append(Path(rc.metadata["zarr_region_events_path"]))
                expected_c = rc.metadata["crossed_threshold_steps"]
        with mx.open(ev_cross_paths[-1]) as r_disk:
            assert r_disk.metadata["crossed_threshold_steps"] == expected_c > 0
            assert "timing_breakdown" in r_disk.metadata
    merged_cross = merge_shards(ev_cross_paths, tmp_path / "z_cross_ev.parquet")
    with mx.open(merged_cross) as r_mc:
        assert r_mc.metadata["crossed_threshold_steps"] > 0


def test_cftime_region_matches_single_and_rejects_incompatible_stores(tmp_path):
    import cftime
    da = _make_test_grid(n_lat=4, n_lon=4, seed=1201)
    b1 = mx.FixedBaseline("2000-01-01", "2002-12-31")
    # CMIP6 cftime DatetimeGregorian zarr_region roundtrip + strict init/var-set guards
    cf_times = np.array(
        [cftime.DatetimeGregorian(t.year, t.month, t.day) for t in pd.date_range("2000-01-01", "2002-12-31", freq="D")],
        dtype=object,
    )
    da_cf = xr.DataArray(
        da.values[: len(cf_times)],
        dims=("time", "lat", "lon"),
        coords={"time": cf_times, "lat": da.lat.values, "lon": da.lon.values},
        name="sst",
    )
    b_cf = mx.FixedBaseline("2000-01-01", "2001-12-31")
    z_cf = init_zarr_output(da_cf, tmp_path / "z_cftime.zarr", shard_count=2, event="both", baseline=b_cf)
    # Extra-variable guard: store initialized for event="both" rejects shard with event="high"
    with pytest.raises(ValueError, match="grid variable"):
        mx.detect(da_cf, event="high", baseline=b_cf, out=z_cf, shard="0/2", zarr_region=True)
    for i in range(2):
        with mx.detect(da_cf, event="both", baseline=b_cf, out=z_cf, shard=f"{i}/2", zarr_region=True):
            pass
    with mx.detect(da_cf, event="both", baseline=b_cf) as ref_cf, mx.open(z_cf) as got_cf:
        np.testing.assert_array_equal(got_cf.clim.values, ref_cf.clim.values)
        np.testing.assert_array_equal(got_cf.daily_category_ts.values, ref_cf.daily_category_ts.values)

    # Non-initialized single-process Zarr store must be rejected by zarr_region=True
    z_single = tmp_path / "single.zarr"
    with mx.detect(da, event="high", baseline=b1, out=z_single):
        pass
    with pytest.raises(ValueError, match="not initialized for zarr_region"):
        mx.detect(da, event="high", baseline=b1, out=z_single, shard="0/2", zarr_region=True)


@pytest.mark.parametrize("year", ["2001", "-0050"])
def test_zarr_region_sharding_supports_negative_and_positive_years(tmp_path: Path, year: str) -> None:
    dates = np.datetime64(f"{year}-01-01", "s") + np.arange(40) * np.timedelta64(1, "D")
    da = xr.DataArray(
        np.ones((40, 4), dtype=np.float64),
        dims=("time", "x"),
        coords={"time": dates, "x": np.arange(4)},
        name="sst",
    )
    out = tmp_path / f"y_{year}.zarr"
    opts = dict(baseline=mx.FixedThreshold(0.5))
    mx.init_zarr_output(da, out, shard_count=2, **opts)
    for i in range(2):
        with mx.detect(da, out=out, shard=(i, 2), zarr_region=True, **opts) as res:
            assert len(res.events) == 2
    with mx.open(out) as reopened:
        assert reopened.metadata["shard_completion"]["status"] == "complete"
        assert reopened.daily_category_ts.shape == (4, 40)
