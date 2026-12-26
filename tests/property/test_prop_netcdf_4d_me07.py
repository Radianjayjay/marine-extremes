"""ME-07: rank-preserving NetCDF4, Zarr, and Parquet round trips."""

from __future__ import annotations

import numpy as np
from hypothesis import given, settings
from hypothesis import strategies as st
from hypothesis.extra import numpy as hynp

import marine_extremes as mx

from .conftest import assert_result_equal, make_data_array

_SHAPES = st.one_of(
    st.tuples(st.integers(6, 18), st.integers(1, 5)),
    st.tuples(st.integers(6, 18), st.integers(1, 3), st.integers(1, 4)),
    st.tuples(st.integers(6, 18), st.just(1), st.integers(1, 3), st.integers(1, 4)),
    st.tuples(st.integers(6, 18), st.integers(2, 3), st.integers(1, 2), st.integers(1, 3)),
)


@settings(max_examples=8)
@given(extension=st.sampled_from(["nc", "zarr", "parquet"]), data=st.data())
def test_every_rank_and_sink_preserves_events_csr_and_grids(tmp_path, extension, data):
    shape = data.draw(_SHAPES)
    values = data.draw(hynp.arrays(np.float64, shape, elements=st.floats(-3, 3, allow_nan=False, allow_infinity=False)))
    nan_mask = data.draw(hynp.arrays(np.bool_, shape, elements=st.integers(0, 7).map(lambda x: x == 0)))
    values[nan_mask] = np.nan
    values.reshape(-1)[0] = np.nan  # Include an all-NaN land pixel in every example.
    da = make_data_array(values)
    baseline = mx.FixedThreshold(threshold_high=1.0, threshold_low=-1.0, climatology=0.0)
    expected = mx.detect(da, event="both", baseline=baseline, min_duration=1, max_gap=0)
    path = tmp_path / f"result.{extension}"
    mx.detect(da, event="both", baseline=baseline, min_duration=1, max_gap=0, out=path)
    with mx.open(path) as actual:
        assert_result_equal(actual, expected, grids=extension != "parquet")
