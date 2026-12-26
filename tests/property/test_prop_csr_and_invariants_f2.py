"""F2/F3 plus calendar, partition, and Zarr disjointness proofs."""

from __future__ import annotations

import math
import tempfile
import warnings
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import xarray as xr
from hypothesis import given, settings
from hypothesis import strategies as st

import marine_extremes as mx
from marine_extremes.calendar import cf_days_to_time, encode_time_axis, time_to_cf_days
from marine_extremes.catalog import DiskEventStore, EventCatalog
from marine_extremes.io.tabular import _ParquetAdapter
from marine_extremes.sharding.partition import ShardSpec, compute_shard_spatial_bounds
from marine_extremes.sharding.region import _shard_aligned_zarr_chunks
from marine_extremes.sharding.validation import _extract_shard_csr_slice, _ShardInfo

from .conftest import make_data_array


@settings(max_examples=60)
@given(
    case=st.sampled_from(
        [
            "nonzero_start",
            "negative",
            "decreasing",
            "terminal",
            "float",
            "bool",
            "timedelta",
            "uint64_overflow",
        ]
    ),
    global_layout=st.booleans(),
    data=st.data(),
)
def test_f2_every_malformed_csr_is_rejected_at_both_boundaries(case, global_layout, data):
    n_pixels = data.draw(st.integers(2, 7))
    flat_start = data.draw(st.integers(1, 3)) if global_layout else 0
    trailing = data.draw(st.integers(1, 3)) if global_layout else 0
    total_pixels = flat_start + n_pixels + trailing
    counts = data.draw(st.lists(st.integers(0, 4), min_size=total_pixels, max_size=total_pixels))
    offsets = np.concatenate(([0], np.cumsum(counts, dtype=np.int64)))
    total_events = int(offsets[-1])
    shard_events = int(offsets[flat_start + n_pixels] - offsets[flat_start]) if global_layout else total_events
    if case == "nonzero_start":
        offsets[0] = 1
    elif case == "negative":
        offsets[data.draw(st.integers(1, len(offsets) - 2))] = -1
    elif case == "decreasing":
        index = data.draw(st.integers(1, len(offsets) - 2))
        offsets[index] = total_events + 1
    elif case == "terminal":
        offsets[-1] += 1
        if global_layout:
            # Make the shard's own terminal mismatch shard_events too.
            offsets[flat_start + n_pixels] += 1
    elif case == "uint64_overflow":
        offsets = offsets.astype(np.uint64)
        offsets[-1] = np.iinfo(np.uint64).max
    elif case == "timedelta":
        offsets = offsets.astype("timedelta64[D]")
    elif case == "float":
        offsets = offsets.astype(np.float64)
    elif case == "bool":
        offsets = offsets.astype(np.bool_)
    spatial_shape = (total_pixels if global_layout else n_pixels,)
    catalog_events = total_events if global_layout else shard_events
    table = pa.table({"pixel": pa.array(np.zeros(catalog_events, dtype=np.int64), type=pa.int64())})
    with pytest.raises(ValueError):
        EventCatalog(table, offsets, ("cell",), spatial_shape, {"cell": np.arange(spatial_shape[0])})
    inf = _ShardInfo(
        path=Path("randomized-invalid.nc"),
        index=0,
        count=1,
        flat_start=flat_start,
        flat_end=flat_start + n_pixels,
        total_pixels=total_pixels,
        outer_start=None,
        outer_end=None,
        spatial_dims=("cell",),
        full_spatial_shape=(total_pixels,),
        shard_spatial_shape=(n_pixels,),
        spatial_coords={"cell": np.arange(n_pixels)},
        config_hash="property",
        metadata={},
    )
    with pytest.raises(ValueError):
        _extract_shard_csr_slice(offsets, inf, total_pixels, shard_events, "property")


@settings(max_examples=40)
@given(
    mode=st.sampled_from(["inside_negative_cancels_on_rebase", "outside_prefix_corrupt", "outside_suffix_corrupt"]),
    flat_start=st.integers(1, 4),
    n_pixels=st.integers(2, 6),
    trailing=st.integers(1, 4),
    data=st.data(),
)
def test_f2_global_shard_offsets_reject_corruption_masked_by_rebasing(mode, flat_start, n_pixels, trailing, data):
    """Raw global CSR must be validated BEFORE subtracting offsets[flat_start].

    In every generated case, the rebased slice `offsets[flat_start:flat_end+1] - offsets[flat_start]`
    is a completely valid CSR array whose terminal equals `expected_rows`; only pre-rebase
    validation of the raw global array catches the corruption.
    """
    total_pixels = flat_start + n_pixels + trailing
    local_counts = data.draw(st.lists(st.integers(0, 4), min_size=n_pixels, max_size=n_pixels))
    local_csr = np.concatenate(([0], np.cumsum(local_counts, dtype=np.int64)))
    expected_rows = int(local_csr[-1])

    offsets = np.zeros(total_pixels + 1, dtype=np.int64)
    if mode == "inside_negative_cancels_on_rebase":
        shift = -data.draw(st.integers(1, 5))
        offsets[flat_start : flat_start + n_pixels + 1] = local_csr + shift
        offsets[flat_start + n_pixels + 1 :] = offsets[flat_start + n_pixels]
    elif mode == "outside_prefix_corrupt":
        base = data.draw(st.integers(1, 5))
        offsets[flat_start : flat_start + n_pixels + 1] = local_csr + base
        offsets[flat_start + n_pixels + 1 :] = offsets[flat_start + n_pixels]
        # Corrupt strictly before flat_start (either nonzero start or decrease before slice).
        offsets[0] = data.draw(st.sampled_from([-1, 1, base + 2]))
    else:
        base = data.draw(st.integers(0, 5))
        offsets[:flat_start] = 0
        offsets[flat_start : flat_start + n_pixels + 1] = local_csr + base
        # Corrupt strictly after flat_end with a drop below the slice terminal.
        offsets[flat_start + n_pixels + 1 :] = offsets[flat_start + n_pixels] - 1

    # Confirm the rebased slice alone WOULD pass validation with expected_rows.
    rebased = offsets[flat_start : flat_start + n_pixels + 1] - offsets[flat_start]
    assert int(rebased[0]) == 0 and np.all(rebased[1:] >= rebased[:-1]) and int(rebased[-1]) == expected_rows

    inf = _ShardInfo(
        path=Path("pre-rebase-corrupt.nc"),
        index=1,
        count=3,
        flat_start=flat_start,
        flat_end=flat_start + n_pixels,
        total_pixels=total_pixels,
        outer_start=None,
        outer_end=None,
        spatial_dims=("cell",),
        full_spatial_shape=(total_pixels,),
        shard_spatial_shape=(n_pixels,),
        spatial_coords={"cell": np.arange(n_pixels)},
        config_hash="property",
        metadata={},
    )
    with pytest.raises(ValueError, match="before rebasing"):
        _extract_shard_csr_slice(offsets, inf, total_pixels, expected_rows, "property")


@settings(max_examples=12)
@given(
    counts=st.lists(st.integers(0, 8), min_size=2, max_size=8),
    bad_delta=st.sampled_from([0, 1, -1]),
)
def test_f2_parquet_csr_validation_uses_o1_metadata_without_reading_rows(counts, bad_delta):
    offsets = np.concatenate(([0], np.cumsum(counts, dtype=np.int64)))
    n_events = int(offsets[-1])
    if bad_delta != 0:
        offsets[-1] += bad_delta
    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / "events.parquet"
        table = pa.table({"pixel": pa.array(np.zeros(n_events, dtype=np.int64), type=pa.int64())})
        pq.write_table(table, path)

        def forbid_read(*args, **kwargs):
            raise AssertionError("CSR validation must use O(1) Parquet metadata, never read row groups")

        with patch("pyarrow.parquet.ParquetFile.read", side_effect=forbid_read):
            with patch("pyarrow.parquet.ParquetFile.read_row_group", side_effect=forbid_read):
                with patch("pyarrow.parquet.read_table", side_effect=forbid_read):
                    pf = pq.ParquetFile(path)
                    store = DiskEventStore(
                        path,
                        slice_fn=lambda s, e: _ParquetAdapter._slice_events(path, s, e),
                        read_all_fn=lambda: pq.read_table(path),
                        num_rows=int(pf.metadata.num_rows),
                    )
                    if bad_delta == 0:
                        cat = EventCatalog(
                            None,
                            offsets,
                            ("cell",),
                            (len(counts),),
                            {"cell": np.arange(len(counts))},
                            store=store,
                        )
                        assert len(cat) == n_events
                    else:
                        with pytest.raises(ValueError):
                            EventCatalog(
                                None,
                                offsets,
                                ("cell",),
                                (len(counts),),
                                {"cell": np.arange(len(counts))},
                                store=store,
                            )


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
        with mx.detect(da, event="both", baseline=baseline, min_duration=1) as result:
            assert len(result.events) == 0
            assert result.metadata["crossed_threshold_steps"] == len(values)
