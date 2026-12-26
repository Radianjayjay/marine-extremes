"""F2/F3 plus calendar, partition, and Zarr disjointness proofs."""

from __future__ import annotations

import math
import warnings

import numpy as np
import pyarrow as pa
import pytest
import xarray as xr
from hypothesis import given, settings
from hypothesis import strategies as st

import marine_extremes as mx
from marine_extremes.calendar import cf_days_to_time, encode_time_axis, time_to_cf_days
from marine_extremes.catalog import EventCatalog, validate_csr_offsets
from marine_extremes.sharding.partition import ShardSpec, compute_shard_spatial_bounds
from marine_extremes.sharding.region import _shard_aligned_zarr_chunks

from .conftest import make_data_array


def _malformed_offsets(case: str) -> np.ndarray:
    return {
        "nonzero_start": np.array([1, 1, 0], dtype=np.int64),
        "negative": np.array([0, -1, 0], dtype=np.int64),
        "decreasing": np.array([0, 1, 0], dtype=np.int64),
        "terminal": np.array([0, 0, 1], dtype=np.int64),
        "float": np.array([0.0, 0.0, 0.0]),
        "bool": np.array([False, False, False]),
        "timedelta": np.array([0, 0, 0], dtype="timedelta64[D]"),
        "uint64_overflow": np.array([0, 0, np.iinfo(np.uint64).max], dtype=np.uint64),
    }[case]


@settings(max_examples=50)
@given(case=st.sampled_from(["nonzero_start", "negative", "decreasing", "terminal", "float", "bool", "timedelta", "uint64_overflow"]))
def test_f2_every_malformed_csr_is_rejected_at_both_boundaries(case):
    offsets = _malformed_offsets(case)
    table = pa.table({"pixel": pa.array([], type=pa.int64())})
    with pytest.raises(ValueError):
        EventCatalog(table, offsets, ("cell",), (2,), {"cell": np.arange(2)})
    with pytest.raises(ValueError):
        validate_csr_offsets(offsets, 2, 0)


@settings(max_examples=50)
@given(n_pixels=st.integers(0, 100), n_shards=st.integers(1, 130))
def test_divmod_partitions_are_disjoint_exact_and_allow_empty_shards(n_pixels, n_shards):
    covered = []
    previous_end = 0
    for rank in range(n_shards):
        bounds = compute_shard_spatial_bounds((n_pixels,), ShardSpec(rank, n_shards))
        q, r = divmod(n_pixels, n_shards)
        expected_start = rank * q + min(rank, r)
        expected_stop = expected_start + q + int(rank < r)
        assert (bounds.flat_start, bounds.flat_end) == (expected_start, expected_stop)
        assert bounds.flat_start == previous_end
        previous_end = bounds.flat_end
        covered.extend(range(bounds.flat_start, bounds.flat_end))
    assert previous_end == n_pixels
    assert covered == list(range(n_pixels))


@settings(max_examples=50)
@given(widths=st.lists(st.integers(1, 50), min_size=1, max_size=8), inner=st.integers(1, 20))
def test_zarr_outer_chunks_divide_every_shard_width(widths, inner):
    outer = sum(widths)
    gcd = math.gcd(*widths)
    chunks = _shard_aligned_zarr_chunks((outer, inner), 8, gcd)
    assert chunks[0] > 0 and gcd % chunks[0] == 0
    occupied = set()
    start = 0
    for width in widths:
        chunk_ids = {i // chunks[0] for i in range(start, start + width)}
        assert occupied.isdisjoint(chunk_ids)
        occupied.update(chunk_ids)
        start += width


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


@settings(max_examples=20)
@given(
    values=st.lists(st.floats(-3, 3, allow_nan=False, allow_infinity=False), min_size=5, max_size=20),
    high=st.floats(-2, -0.01, allow_nan=False, allow_infinity=False),
    low=st.floats(0.01, 2, allow_nan=False, allow_infinity=False),
)
def test_f3_crossed_external_curves_suppress_both_on_every_day(values, high, low):
    da = make_data_array(np.asarray(values, dtype=np.float64))
    baseline = mx.ExternalClimatology(
        seas=np.zeros(366),
        thresh_high=np.full(366, high),
        thresh_low=np.full(366, low),
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        result = mx.detect(da, event="both", baseline=baseline, min_duration=1)
    assert len(result.events) == 0
    assert result.metadata["crossed_threshold_steps"] == len(values)
