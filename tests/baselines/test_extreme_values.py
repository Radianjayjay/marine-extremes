from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import xarray as xr

import marine_extremes as mx
from tests.support.synthetic import make_series


def test_r1_m01_constant_float64_std_baseline_no_false_events() -> None:
    time = pd.date_range("1991-01-01", periods=30 * 12, freq="MS")
    da = xr.DataArray(
        np.full((time.size, 2, 1), 20.1, dtype=np.float64),
        dims=("time", "lat", "lon"),
        coords={"time": time, "lat": [0.0, 1.0], "lon": [10.0]},
        name="sst",
    )
    for ev in ("low", "high", "both"):
        res = mx.detect(
            da,
            baseline=mx.FixedBaseline("1991", "2020"),
            freq="monthly",
            event=ev,
            threshold_method="std",
            std_high=0.5,
            std_low=0.5,
            working_dtype="float64",
            return_clim=True,
        )
        assert len(res.events) == 0, f"Unexpected events for constant series under event={ev}"
        assert np.all(res.clim.values == 20.1)
        if res.thresh_high is not None:
            assert np.all(res.thresh_high.values == 20.1)
        if res.thresh_low is not None:
            assert np.all(res.thresh_low.values == 20.1)
        res.close()


def test_r2_14_constant_series_ulp_migration_is_documented(repo_root: Path) -> None:
    for path in (repo_root / "CHANGELOG.md", repo_root / "docs" / "reference.md", repo_root / "docs" / "reference.zh-CN.md"):
        text = path.read_text(encoding="utf-8")
        assert "1 ULP" in text
        assert re.search(r"sd\s*=\s*0\.0", text)


@pytest.mark.parametrize("amp,k,events", [(1.4e308, .5, 1), (1e-200, 1., 0)])
def test_std_threshold_extreme_scale(amp, k, events):
    data = make_series(np.repeat([-amp, amp], 12), pd.date_range("2000", periods=24, freq="MS"))
    opts = dict(freq="monthly", working_dtype="float64", threshold_method="std", std_high=k, std_low=k,
                smooth_width=1, window_half_width=0)
    ds = mx.compute_climatology(data, **opts)
    np.testing.assert_allclose(ds.thresh_high / amp, k * np.sqrt(2.))
    np.testing.assert_allclose(ds.thresh_low / amp, -k * np.sqrt(2.))
    with mx.detect(data, return_diagnostics=True, **opts) as result:
        assert len(result.events) == events
        np.testing.assert_allclose(result.standardized_anomaly_ts, data / amp)


def test_tiny_event_std():
    values = np.tile([1e-200, 2e-200], 3)
    with mx.detect(make_series(values), working_dtype="float64",
                   baseline=mx.FixedThreshold(threshold_high=0., climatology=0.)) as result:
        assert result.events.to_pandas().int_std.iloc[0] / 1e-200 == pytest.approx(np.std(values / 1e-200, ddof=1))


def test_overflowing_anomaly_preserves_validity_peak_and_category():
    base = mx.FixedThreshold(threshold_high=0., climatology=-1e308)
    with mx.detect(make_series(np.tile([1.2e308, 1.4e308], 3)), baseline=base,
                   working_dtype="float64", return_diagnostics=True) as result:
        np.testing.assert_array_equal(result.valid_ts, 1)
        np.testing.assert_allclose(result.standardized_anomaly_ts, np.tile([-1., 1.], 3))
        event = result.events.to_pandas().iloc[0]
        assert (event.index_peak, event.category_max) == (1, 2)
        assert event.rate_onset == pytest.approx(2e307)


@pytest.mark.parametrize("days", [6, 7])
def test_overflowing_anomaly_sum_preserves_tiny_relative_metrics(days):
    base = mx.FixedThreshold(threshold_high=0., climatology=-1.4e308)
    with mx.detect(make_series(np.full(days, 1e-200)), baseline=base, working_dtype="float64") as result:
        event = result.events.to_pandas().iloc[0]
        assert event.int_std == 0.
        np.testing.assert_allclose([event.int_mean_rel_thresh, event.int_cum_rel_thresh], [1e-200, days * 1e-200], atol=0.)
