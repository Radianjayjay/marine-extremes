"""Regression coverage for optional per-time-step detection diagnostics."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import xarray as xr

import marine_extremes as mx


def _diagnostic_input() -> xr.DataArray:
    time = pd.date_range("2001-01-01", periods=24, freq="D")
    # Cell 0 has a high event bridged across two missing days; cell 1 is cold;
    # cell 2 is inactive, and cell 3 is entirely invalid.
    values = np.zeros((24, 2, 2), dtype=float)
    values[4:11, 0, 0] = 3.0
    values[7:9, 0, 0] = np.nan
    values[13:20, 0, 1] = -3.0
    values[:, 1, 0] = 0.5
    values[:, 1, 1] = np.nan
    return xr.DataArray(
        values,
        dims=("time", "lat", "lon"),
        coords={"time": time, "lat": [0.0, 1.0], "lon": [10.0, 11.0]},
        name="sst",
    )


def _run_diagnostics(data: xr.DataArray, **kwargs):
    return mx.detect(
        data,
        event="both",
        baseline=mx.FixedThreshold(threshold_high=1.0, threshold_low=-1.0, climatology=0.0),
        min_duration=5,
        max_gap=2,
        max_pad_length=2,
        return_diagnostics=True,
        **kwargs,
    )


@pytest.mark.l1
def test_diagnostics_values_and_detection_semantics():
    data = _diagnostic_input()
    result = _run_diagnostics(data)

    expected = {
        "anomaly_ts",
        "standardized_anomaly_ts",
        "valid_ts",
        "exceedance_high_ts",
        "exceedance_low_ts",
        "event_high_ts",
        "event_low_ts",
    }
    assert all(getattr(result, name) is not None for name in expected)
    for name in expected:
        assert getattr(result, name).dims == ("lat", "lon", "time")
    anomaly = result.anomaly_ts.values
    z = result.standardized_anomaly_ts.values
    ref = data.values[:, 0, 0]
    np.testing.assert_allclose(anomaly[0, 0], ref)
    np.testing.assert_allclose(z[0, 0], (ref - np.nanmean(ref)) / np.nanstd(ref))
    assert np.isnan(z[1, 1]).all() and np.isnan(z[1, 0]).all()
    np.testing.assert_array_equal(result.valid_ts[0, 0], np.isfinite(ref))
    for name in expected - {"anomaly_ts", "standardized_anomaly_ts"}:
        assert getattr(result, name).dtype == np.int8
        assert not getattr(result, name)[1, 1].any()
    assert result.event_high_ts[0, 0].sum() == 7
    assert result.exceedance_high_ts[0, 0, 7:9].all()
    assert result.event_low_ts[0, 1].sum() == 7
    assert not result.event_high_ts[0, 1].any()
    assert not result.event_low_ts[0, 0].any()


def test_diagnostics_gap_short_run_and_bounds():
    data = _diagnostic_input()
    data[:, 0, 0] = [3] * 5 + [0] + [3] * 5 + [0] * 4 + [3] * 2 + [0] * 7
    result = _run_diagnostics(data, detect_period=("2001-01-01", "2001-01-20"), lower_bound=-1, bound_policy="mask")
    assert result.valid_ts.sizes["time"] == 20
    assert not result.exceedance_high_ts[0, 0, 5] and result.event_high_ts[0, 0, 5]
    assert result.exceedance_high_ts[0, 0, 15] and not result.event_high_ts[0, 0, 15]
    assert result.valid_ts[0, 1, 14] and not result.exceedance_low_ts[0, 1, 14]


@pytest.mark.parametrize("suffix,layout", [("nc", "v73"), ("zarr", "v73"), ("npz", "v73"), ("mat", "v73")])
def test_diagnostics_roundtrip_in_single_file(tmp_path: Path, suffix: str, layout: str):
    result = _run_diagnostics(_diagnostic_input())
    path = result.save(tmp_path / f"diagnostics.{suffix}", mat_layout=layout)
    reopened = mx.open(path)
    for name in (
        "anomaly_ts",
        "standardized_anomaly_ts",
        "valid_ts",
        "exceedance_high_ts",
        "exceedance_low_ts",
        "event_high_ts",
        "event_low_ts",
    ):
        np.testing.assert_allclose(getattr(reopened, name).values, getattr(result, name).values, equal_nan=True)


def test_diagnostics_support_time_only_and_are_opt_in():
    data = _diagnostic_input().isel(lat=0, lon=0, drop=True)
    ordinary = mx.detect(
        data,
        event="high",
        baseline=mx.FixedThreshold(threshold_high=1.0, climatology=0.0),
        return_intensity_ts=False,
        return_daily_category_ts=False,
    )
    for name in ("anomaly_ts", "standardized_anomaly_ts", "valid_ts", "event_high_ts"):
        assert getattr(ordinary, name, None) is None

    diagnosed = mx.detect(
        data,
        event="high",
        baseline=mx.FixedThreshold(threshold_high=1.0, climatology=0.0),
        return_intensity_ts=False,
        return_daily_category_ts=False,
        return_diagnostics=True,
    )
    assert diagnosed.anomaly_ts.dims == ("time",)
    assert diagnosed.event_high_ts.dims == ("time",)
    assert diagnosed.event_low_ts.values.sum() == 0


def test_diagnostics_reject_tabular_output(tmp_path: Path):
    with pytest.raises(ValueError, match="diagnostic|tabular"):
        _run_diagnostics(_diagnostic_input(), out=tmp_path / "events.csv")


def test_diagnostics_zarr_shards_match_unsharded(tmp_path: Path):
    data = _diagnostic_input()
    options = dict(
        event="both",
        baseline=mx.FixedThreshold(threshold_high=1.0, threshold_low=-1.0, climatology=0.0),
        min_duration=5,
        max_gap=2,
        max_pad_length=2,
        return_diagnostics=True,
    )
    reference = mx.detect(data, **options)
    out = mx.init_zarr_output(data, tmp_path / "diagnostics_sharded.zarr", shard_count=2, **options)
    for worker in range(2):
        mx.detect(data, shard=(worker, 2), out=out, zarr_region=True, **options)
    reopened = mx.open(out)
    for name in (
        "anomaly_ts",
        "standardized_anomaly_ts",
        "valid_ts",
        "exceedance_high_ts",
        "exceedance_low_ts",
        "event_high_ts",
        "event_low_ts",
    ):
        np.testing.assert_allclose(getattr(reopened, name).values, getattr(reference, name).values, equal_nan=True)


@pytest.mark.parametrize("suffix", ["nc", "zarr", "npz", "mat"])
def test_empty_diagnostic_tile(tmp_path, suffix):
    data = _diagnostic_input()
    data[:] = np.nan
    with _run_diagnostics(data, out=tmp_path / f"empty.{suffix}") as result:
        assert np.isnan(result.anomaly_ts).all()
        assert np.isnan(result.standardized_anomaly_ts).all()
        for name in ("valid_ts", "exceedance_high_ts", "event_low_ts"):
            assert (getattr(result, name) == 0).all()


@pytest.mark.parametrize(
    "baseline",
    [
        mx.FixedBaseline(),
        mx.MovingBaseline(window_years=3),
        mx.DetrendedBaseline(),
    ],
)
def test_baseline_events_unchanged(baseline):
    time = pd.date_range("2000-01-01", "2004-12-31")
    data = xr.DataArray(np.random.default_rng(42).normal(size=len(time)), dims="time", coords={"time": time})
    data[101:109] = 10
    data[501:514] = -10
    original = mx.detect(data, baseline=baseline, event="both")
    diagnosed = mx.detect(data, baseline=baseline, event="both", return_diagnostics=True)
    assert original.events.to_arrow().equals(diagnosed.events.to_arrow())
    assert diagnosed.event_high_ts[101:109].all() and diagnosed.event_low_ts[501:514].all()


@pytest.mark.parametrize("suffix", ["nc", "npz", "zarr", "mat"])
def test_save_only_supplied_diagnostic_fields(tmp_path, suffix):
    data = _diagnostic_input().transpose("lat", "lon", "time")
    result = mx.DetectResult(events=None, anomaly_ts=data, event_low_ts=(data < -1).astype("int8"))
    path = result.save(tmp_path / f"some.{suffix}")
    with mx.open(path) as reopened:
        np.testing.assert_equal(reopened.anomaly_ts.values, data.values)
        np.testing.assert_equal(reopened.event_low_ts.values, result.event_low_ts.values)
        assert reopened.valid_ts is None and reopened.event_high_ts is None
        assert reopened.standardized_anomaly_ts is None
