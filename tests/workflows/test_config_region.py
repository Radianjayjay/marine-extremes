import numpy as np
import pandas as pd
import pytest
import xarray as xr
import yaml

import marine_extremes as mx
from marine_extremes.config import (
    run_from_config,
)


def test_monthly_std_threshold_fixed_detrended_moving_and_config(tmp_path):
    """Monthly input with mean +/- k*std detects exact months across baselines and YAML config."""
    times = pd.date_range("2000-01-01", periods=20 * 12, freq="MS")
    rng = np.random.default_rng(7)
    months = np.arange(len(times)) % 12
    base_curve = 18.0 + 4.0 * np.sin(2.0 * np.pi * months / 12.0)
    vals = base_curve + rng.normal(0.0, 0.5, size=len(times))
    # Inject a strong warm event in 2015-07 (idx = 15*12 + 6) and cold event in 2016-01 (idx = 16*12)
    vals[15 * 12 + 6] += 4.5
    vals[16 * 12 + 0] -= 4.5
    da = xr.DataArray(
        vals[:, None, None],
        dims=("time", "lat", "lon"),
        coords={"time": times, "lat": [5.0], "lon": [190.0]},
        name="sst",
    )

    # Exact climatology check (ddof=1 default and ddof=0 via oliver)
    clim_ds = mx.compute_climatology(
        da, baseline=("2000-01-01", "2014-12-31"), freq="monthly",
        threshold_method="std", std_high=1.0, std_low=1.5, working_dtype="float64",
    )
    ref_mat = vals[: 15 * 12].reshape(15, 12)
    np.testing.assert_allclose(clim_ds["seas"].values[0, 0], ref_mat.mean(axis=0), rtol=1e-12)
    np.testing.assert_allclose(clim_ds["thresh_high"].values[0, 0], ref_mat.mean(axis=0) + 1.0 * ref_mat.std(axis=0, ddof=1), rtol=1e-12)
    np.testing.assert_allclose(clim_ds["thresh_low"].values[0, 0], ref_mat.mean(axis=0) - 1.5 * ref_mat.std(axis=0, ddof=1), rtol=1e-12)

    clim_ddof0 = mx.compute_climatology(
        da, baseline=("2000-01-01", "2014-12-31"), freq="monthly",
        threshold_method="std", std_high=1.0, std_low=1.0, compat="oliver", working_dtype="float64",
    )
    np.testing.assert_allclose(clim_ddof0["thresh_high"].values[0, 0], ref_mat.mean(axis=0) + ref_mat.std(axis=0, ddof=0), rtol=1e-12)

    # Detection via FixedBaseline, DetrendedBaseline, MovingBaseline, and YAML config
    nc_path = tmp_path / "monthly.nc"
    da.to_dataset().to_netcdf(nc_path)
    cfg = {
        "data": str(nc_path),
        "var": "sst",
        "out": str(tmp_path / "monthly_entries.csv"),
        "out_format": "csv_entries",
        "freq": "monthly",
        "event": "both",
        "baseline": {"kind": "fixed", "start": "2000-01-01", "end": "2014-12-31"},
        "threshold_method": "std",
        "std_high": 1.0,
        "std_low": 1.0,
        "min_duration": 1,
        "max_gap": 0,
    }
    cfg_path = tmp_path / "monthly.yaml"
    cfg_path.write_text(yaml.dump(cfg))
    with run_from_config(cfg_path) as res:
        assert res.metadata["threshold_method"] == "std"
        df = res.events.to_pandas()
        assert ((df["event_type"] == "high") & (df["date_start"].astype(str).str.startswith("2015-07"))).any()
        assert ((df["event_type"] == "low") & (df["date_start"].astype(str).str.startswith("2016-01"))).any()

    with mx.detect(da, freq="monthly", event="both", baseline=mx.DetrendedBaseline("linear"), threshold_method="std", std_high=1.0, std_low=1.0) as r_det:
        assert len(r_det.events) > 0
    with mx.detect(da, freq="monthly", event="both", baseline=mx.MovingBaseline(window_years=11), threshold_method="std", std_high=1.0, std_low=1.0) as r_mov:
        assert len(r_mov.events) > 0

    with pytest.raises(ValueError, match="threshold_method"):
        mx.detect(da, freq="monthly", threshold_method="zscore")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="std_high"):
        mx.detect(da, freq="monthly", threshold_method="std", std_high=0.0)

    # Single-year monthly pool (valid == 1) with ddof=1 leaves std thresholds NaN while seas stays finite
    one_yr = da.isel(time=slice(0, 12))
    c_one = mx.compute_climatology(one_yr, freq="monthly", threshold_method="std", std_high=1.0, std_low=1.0)
    assert np.all(np.isfinite(c_one["seas"].values))
    assert np.all(np.isnan(c_one["thresh_high"].values))
    assert np.all(np.isnan(c_one["thresh_low"].values))


def test_region_aliases_and_longitude_wraparound(tmp_path):
    """region resolves lat/latitude & lon/longitude aliases, converts 0..360/-180..180, and wraps 180°/0°."""
    times = pd.date_range("2010-01-01", periods=120)
    rng = np.random.default_rng(11)

    # 1. 0..360 longitude with latitude/longitude dim names
    lats = np.array([-20.0, -10.0, 0.0, 10.0, 20.0])
    lons_360 = np.arange(0.0, 360.0, 10.0)
    da_360 = xr.DataArray(
        20.0 + rng.normal(0.0, 0.5, (len(times), len(lats), len(lons_360))),
        dims=("time", "latitude", "longitude"),
        coords={"time": times, "latitude": lats, "longitude": lons_360},
        name="sst",
    )
    # Alias lat/lon + negative bounds [-170, -120] on 0..360 grid -> [190..240]
    with mx.detect(da_360, region={"lat": [-10.0, 10.0], "lon": [-170.0, -120.0]}, memory_limit="1GB") as r1:
        assert r1.events.spatial_dims == ("latitude", "longitude")
        np.testing.assert_allclose(r1.events.spatial_coords["latitude"], [-10.0, 0.0, 10.0])
        np.testing.assert_allclose(r1.events.spatial_coords["longitude"], [190.0, 200.0, 210.0, 220.0, 230.0, 240.0])

    # Wrap across prime meridian [350, 20] on 0..360 grid -> [350, 0, 10, 20]
    with mx.detect(da_360, region={"lat": [0.0, 10.0], "lon": [350.0, 20.0]}, memory_limit="1GB") as r2:
        np.testing.assert_allclose(r2.events.spatial_coords["longitude"], [350.0, 0.0, 10.0, 20.0])

    # 2. -180..180 longitude wrapping across antimeridian [170, -170] with matching DataArray mask
    lons_180 = np.arange(-175.0, 180.0, 10.0)
    da_180 = xr.DataArray(
        20.0 + rng.normal(0.0, 0.5, (len(times), len(lats), len(lons_180))),
        dims=("time", "latitude", "longitude"),
        coords={"time": times, "latitude": lats, "longitude": lons_180},
        name="sst",
    )
    # Alias mask dims (lat/lon) against latitude/longitude data dims + descending lon wraparound
    mask_alias = xr.DataArray(
        np.ones((len(lats), len(lons_180)), dtype=bool),
        dims=("lat", "lon"),
        coords={"lat": lats, "lon": lons_180},
    )
    with mx.detect(da_180, region={"lat": [0.0, 10.0], "lon": [170.0, -170.0]}, mask=mask_alias, memory_limit="1GB") as r3:
        np.testing.assert_allclose(r3.events.spatial_coords["longitude"], [175.0, -175.0])

    da_desc = da_180.isel(longitude=slice(None, None, -1))
    with mx.detect(da_desc, region={"lat": [0.0, 10.0], "lon": [170.0, -170.0]}, memory_limit="1GB") as r4:
        np.testing.assert_allclose(r4.events.spatial_coords["longitude"], [175.0, -175.0])


def test_csv_entries_and_to_entries_chronological_format(tmp_path):
    """csv_entries and EventCatalog.to_entries() export chronological YYYYMMDD-YYYYMMDD + N/S/E/W rows."""
    times = pd.date_range("2001-01-01", periods=365)
    vals = np.full((365, 2, 2), 20.0)
    # Create an earlier event on pixel (1, 1) and a later event on pixel (0, 0) to verify chronological sort
    vals[10:16, 1, 1] = 28.0  # 20010111-20010116 at -33.5°S, 150.5°E
    vals[40:46, 0, 0] = 29.0  # 20010210-20010215 at 5°N, 170°W (lon=190.0)
    da = xr.DataArray(
        vals,
        dims=("time", "lat", "lon"),
        coords={"time": times, "lat": [5.0, -33.5], "lon": [190.0, 150.5]},
        name="sst",
    )
    out_csv = tmp_path / "events_entries.nc"
    with mx.detect(
        da, event="high", baseline=mx.FixedThreshold(threshold_high=25.0, climatology=20.0),
        out=out_csv, out_format="csv_entries",
    ) as res:
        assert res.out_path == tmp_path / "events_entries.csv"
        assert len(res.events) == 2
        df_disk = pd.read_csv(res.out_path)
        assert list(df_disk["period"]) == ["20010111-20010116", "20010210-20010215"]
        assert list(df_disk["location"]) == ["33.5°S, 150.5°E", "5°N, 170°W"]
        pd.testing.assert_frame_equal(df_disk, res.events.to_entries(), check_dtype=False)

    # 1D station (no lat/lon) omits location column cleanly
    with mx.detect(
        vals[:, 0, 0], time=times, event="high",
        baseline=mx.FixedThreshold(threshold_high=25.0, climatology=20.0),
        out=tmp_path / "station_entries.csv", out_format="entries",
    ) as res_1d:
        df_1d = pd.read_csv(res_1d.out_path)
        assert "location" not in df_1d.columns
        assert list(df_1d["period"]) == ["20010210-20010215"]

    # Reopening csv_entries via mx.open() parses YYYYMMDD integer dates cleanly (including pre-1000 years)
    with mx.open(tmp_path / "events_entries.csv") as reopened:
        assert len(reopened.events) == 2
        assert str(reopened.events.to_pandas()["date_start"].iloc[0]).startswith("2001-01-11")
    from marine_extremes.calendar import parse_csv_date_series
    early = parse_csv_date_series(pd.Series([5000101, 5000110]), calendar="noleap")
    assert early.to_pylist() == ["0500-01-01", "0500-01-10"]

    # Zero events, string coordinates, and projected x/y coordinates never crash or emit fake degrees
    with mx.detect(
        da, event="high", baseline=mx.FixedThreshold(threshold_high=99.0, climatology=20.0),
        out=tmp_path / "empty_entries.csv", out_format="csv_entries",
    ) as res_empty:
        assert len(res_empty.events) == 0
        assert len(pd.read_csv(res_empty.out_path)) == 0

    da_str = xr.DataArray(
        vals[:, :, 0], dims=("time", "lat"), coords={"time": times, "lat": ["A", "B"]}, name="sst"
    )
    with mx.detect(da_str, event="high", baseline=mx.FixedThreshold(threshold_high=25.0, climatology=20.0)) as r_str:
        e_str = r_str.events.to_entries()
        assert "location" not in e_str.columns and len(e_str) == 1

    da_xy = xr.DataArray(
        vals, dims=("time", "y", "x"),
        coords={"time": times, "y": [500000.0, 600000.0], "x": [100000.0, 200000.0]}, name="sst",
    )
    with mx.detect(da_xy, event="high", baseline=mx.FixedThreshold(threshold_high=25.0, climatology=20.0)) as r_xy:
        assert "location" not in r_xy.events.to_entries().columns


def test_run_from_config_region_preslices_aux_mask_including_wrap(tmp_path, monkeypatch):
    """run_from_config keeps mask.aux lazy through build_mask and region-slices it (including wrapped lon) before evaluation."""
    import marine_extremes.config as cfg_mod
    from marine_extremes.masking import LazyMask

    times = pd.date_range("2000-01-01", "2002-12-31", freq="D")
    nt = len(times)
    lats = np.arange(-20.0, 80.0, 10.0)   # 10 lats
    lons = np.arange(0.0, 360.0, 10.0)    # 36 lons in 0..360
    rng = np.random.default_rng(7)
    sst = 20.0 + rng.normal(0.0, 0.3, size=(nt, lats.size, lons.size))
    sst[40:50, 8:10, 0] = 28.0   # lat=60,70 lon=0
    sst[40:50, 8:10, 35] = 28.0  # lat=60,70 lon=350 (-10)
    ice = np.full((nt, lats.size, lons.size), np.nan, dtype=np.float32)
    ice[:, 9, 0] = 0.5  # mask out lat=70, lon=0

    nc_path = tmp_path / "global_ice.nc"
    xr.Dataset(
        {
            "sst": (("time", "lat", "lon"), sst),
            "ice": (("time", "lat", "lon"), ice),
        },
        coords={"time": times, "lat": lats, "lon": lons},
    ).to_netcdf(nc_path)

    built_masks: list[object] = []
    orig_build_mask = cfg_mod.build_mask

    def spy_build_mask(*args, **kwargs):
        out = orig_build_mask(*args, **kwargs)
        built_masks.append(out)
        return out

    seen_eval_aux_shapes: list[tuple[int, ...]] = []
    orig_eval = LazyMask.eval_tile_for_rust_inplace

    def spy_eval(self, *args, **kwargs):
        if self._aux_arr is not None:
            seen_eval_aux_shapes.append(tuple(self._aux_arr.shape))
        return orig_eval(self, *args, **kwargs)

    monkeypatch.setattr(cfg_mod, "build_mask", spy_build_mask)
    monkeypatch.setattr(LazyMask, "eval_tile_for_rust_inplace", spy_eval)

    cfg_path = tmp_path / "wrap_ice.yaml"
    out_path = tmp_path / "wrap_ice.parquet"
    cfg_path.write_text(
        f"data: {nc_path}\n"
        "var: sst\n"
        f"out: {out_path}\n"
        "event: high\n"
        "region: {lat: [60, 70], lon: [-10, 10]}\n"
        "baseline:\n  kind: threshold\n  threshold_high: 25.0\n  climatology: 20.0\n"
        "mask:\n  aux: ice\n  aux_max: 0.15\n  aux_nan_as_valid: true\n  scope: step\n",
        encoding="utf-8",
    )

    with mx.run_from_config(cfg_path) as res:
        # Must stay lazy in config.py (hash parity with Python API) and slice to (nt, 2 lats, 3 lons: 350, 0, 10) before evaluation
        assert len(built_masks) == 1 and isinstance(built_masks[0], LazyMask)
        assert seen_eval_aux_shapes and set(seen_eval_aux_shapes) == {(nt, 2, 3)}
        df = res.events.to_pandas()
        # lat=60,70 at lon=350 (2 events) + lat=60 at lon=0 (1 event); lat=70 at lon=0 is ice-masked
        assert len(df) == 3
        assert not ((df["lat"] == 70.0) & (df["lon"] == 0.0)).any()
