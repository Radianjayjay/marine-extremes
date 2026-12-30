from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import xarray as xr

import marine_extremes as mx


@pytest.mark.l1
def test_missing_days_months_and_gregorian_reform():
    import cftime
    t = pd.date_range("2000-01-01", "2004-12-31", freq="D")
    # 2. Missing calendar day / month rejected across Gregorian, 360_day, noleap; 1582 standard transition allowed.
    t_gap = np.delete(t.to_numpy(), 100)
    with pytest.raises(ValueError, match="missing calendar day"):
        mx.detect(np.zeros(t_gap.size), time=t_gap)

    t_mon_gap = pd.date_range("2000-01-01", periods=24, freq="MS").delete(5)
    with pytest.raises(ValueError, match="missing calendar month"):
        mx.detect(np.zeros(t_mon_gap.size), time=t_mon_gap, freq="monthly")

    t360_gap = xr.date_range("2000-01-01", periods=30, freq="D", calendar="360_day", use_cftime=True).delete(10)
    with pytest.raises(ValueError, match="missing calendar day"):
        mx.detect(np.zeros(len(t360_gap)), time=t360_gap, calendar="360_day")

    # Standard/Gregorian calendar skips 1582-10-05..14 by definition (1582-10-04 -> 1582-10-15 is 1 day).
    t1582 = np.array([
        cftime.DatetimeGregorian(1582, 10, 3),
        cftime.DatetimeGregorian(1582, 10, 4),
        cftime.DatetimeGregorian(1582, 10, 15),
        cftime.DatetimeGregorian(1582, 10, 16),
    ], dtype=object)
    res_1582 = mx.detect(np.zeros(4), time=t1582, baseline=mx.FixedThreshold(threshold_high=1.0), min_duration=1)
    assert len(res_1582.events) == 0


def test_submillisecond_midnight_boundary():
    import cftime
    # R7: cftime timestamp 50 us before midnight does not trigger false missing-day error
    t_us = np.array([
        cftime.DatetimeGregorian(2000, 1, 1, 23, 59, 59, 999950),
        cftime.DatetimeGregorian(2000, 1, 2, 0, 0, 0, 0),
    ], dtype=object)
    r_us = mx.detect(np.zeros(2), time=t_us, baseline=mx.FixedThreshold(threshold_high=1.0), min_duration=1)
    assert len(r_us.events) == 0
