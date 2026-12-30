from __future__ import annotations

import numpy as np
import pytest
import xarray as xr
from hypothesis import given, settings
from hypothesis import strategies as st

from marine_extremes.calendar import cf_days_to_time, encode_time_axis, time_to_cf_days

pytestmark = pytest.mark.property


@settings(max_examples=50)
@given(
    calendar=st.sampled_from(["standard", "noleap", "360_day"]),
    n_time=st.integers(8, 40),
    first=st.integers(2, 10),
    length=st.integers(1, 8),
)
def test_daily_calendar_ordinals_and_five_day_buffer_round_trip(calendar, n_time, first, length):
    last = min(n_time, first + length)
    assume = first < last
    if not assume:
        return
    time = xr.date_range("2000-01-01", periods=n_time, freq="D", calendar=calendar, use_cftime=True)
    info = encode_time_axis(time, calendar=calendar)
    days, units, returned_calendar = time_to_cf_days(time.values)
    restored = cf_days_to_time(days, units, returned_calendar)
    np.testing.assert_array_equal(encode_time_axis(restored, calendar=calendar).ymd_keys, info.ymd_keys)
    sl, mask = info.slice_with_window_buffer(time[first], time[last - 1], 5)
    assert sl.start == max(0, first - 5)
    assert sl.stop == min(n_time, last + 5)
    np.testing.assert_array_equal(mask, np.array([int(first <= i < last) for i in range(sl.start, sl.stop)], dtype=np.uint8))


@settings(max_examples=50)
@given(n_months=st.integers(8, 40), first=st.integers(2, 10), length=st.integers(1, 8))
def test_monthly_calendar_ordinal_and_buffer_round_trip(n_months, first, length):
    last = min(n_months, first + length)
    if first >= last:
        return
    time = xr.date_range("2000-01-01", periods=n_months, freq="MS", use_cftime=True)
    info = encode_time_axis(time, freq="monthly")
    days, units, calendar = time_to_cf_days(time.values)
    restored = cf_days_to_time(days, units, calendar)
    np.testing.assert_array_equal(encode_time_axis(restored, freq="monthly").ymd_keys, info.ymd_keys)
    sl, mask = info.slice_with_window_buffer(time[first], time[last - 1], 5)
    assert (sl.start, sl.stop) == (max(0, first - 5), min(n_months, last + 5))
    np.testing.assert_array_equal(mask, np.array([int(first <= i < last) for i in range(sl.start, sl.stop)], dtype=np.uint8))
