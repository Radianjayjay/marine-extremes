from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import marine_extremes as mx


@pytest.mark.parametrize("compat", ["standard", "m_mhw"])
def test_frozen_winter_mask_matches_double_precision(compat):
    dates = pd.date_range("2001", "2004", inclusive="left")
    winter = dates.month <= 3
    values = np.where(winter, -1.8, 4.0)
    opts = dict(time=dates, event="low", lower_bound=-1.8, bound_policy="mask", compat=compat,
                window_half_width=0, smooth_width=1)
    with mx.detect(values, **opts) as single, mx.detect(values, working_dtype="float64", **opts) as double:
        assert single.metadata["working_dtype"] == "float32"
        for result in (single, double):
            np.testing.assert_array_equal(np.isnan(result.intensity_ts), winter)
            assert not (result.events.to_pandas()["date_start"].dt.month <= 3).any()


def test_mask_keeps_both_threshold_guards():
    dates = pd.date_range("2001", periods=730)
    values = np.full(len(dates), -1.8)
    opts = dict(time=dates, event="both", lower_bound=-1.8, bound_policy="mask", compat="m_mhw")
    with mx.detect(values, **opts) as result:
        assert len(result.events) == 0
        assert result.metadata["degenerate_threshold_steps"] == len(dates)
    crossed = mx.ExternalClimatology(seas=np.zeros(366), thresh_high=np.full(366, -1.9),
                                     thresh_low=np.full(366, -1.8))
    with pytest.warns(UserWarning, match="thresh_high < thresh_low"), mx.detect(values, baseline=crossed, **opts) as result:
        assert len(result.events) == 0
        assert result.metadata["crossed_threshold_steps"] == len(dates)


@pytest.mark.parametrize("event", ["low", "both"])
def test_mask_zero_bound_preserves_small_units(event):
    values = np.full(6, 1e-7)
    opts = dict(time=pd.date_range("2001", periods=6, freq="MS"), freq="monthly", event=event,
                baseline=mx.FixedThreshold(threshold_high=4e-7, threshold_low=2e-7, climatology=3e-7),
                lower_bound=0., bound_policy="mask")
    with mx.detect(values, **opts) as single, mx.detect(values, working_dtype="float64", **opts) as double:
        assert single.metadata["working_dtype"] == "float32"
        for result in (single, double):
            assert result.events.to_pandas().duration.tolist() == [6]
            np.testing.assert_allclose(result.intensity_low_ts, -2e-7)
