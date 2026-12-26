"""ME-13: order-independent, chunk-aligned shard merge parity across all sinks."""

from __future__ import annotations

import numpy as np
from hypothesis import given, settings
from hypothesis import strategies as st
from hypothesis.extra import numpy as hynp

import marine_extremes as mx

from .conftest import assert_catalog_equal, assert_result_equal, make_data_array


@settings(max_examples=5)
@given(
    extension=st.sampled_from(["nc", "zarr", "parquet"]),
    shape=st.tuples(
        st.integers(12, 24),
        st.sampled_from([(5, 7), (7, 11), (13, 9), (1, 2)]),
    ),
    n_shards=st.integers(2, 5),
    values=hynp.arrays(np.float64, (24, 13, 11), elements=st.floats(-3, 3, allow_nan=False, allow_infinity=False)),
    data=st.data(),
)
def test_shuffled_shards_merge_to_single_node_and_open_shards(
    tmp_path, extension, shape, n_shards, values, data
):
    n_time, (n_lat, n_lon) = shape
    values = values[:n_time, :n_lat, :n_lon].copy()
    nan_mask = data.draw(hynp.arrays(np.bool_, values.shape, elements=st.integers(0, 7).map(lambda x: x == 0)))
    values[nan_mask] = np.nan
    da = make_data_array(values)
    da.values.reshape(n_time, -1)[:, 0] = np.nan
    options = dict(
        event="both",
        baseline=mx.FixedThreshold(threshold_high=1.0, threshold_low=-1.0, climatology=0.0),
        min_duration=1,
        max_gap=0,
    )
    expected = mx.detect(da, **options)
    paths = []
    for rank in range(n_shards):
        out = tmp_path / f"part-{rank}.{extension}"
        with mx.detect(da, shard=(rank, n_shards), out=out, **options) as result:
            paths.append(result.out_path)
    permutation = data.draw(st.permutations(list(range(n_shards))))
    shuffled = [paths[i] for i in permutation]
    direct = mx.open_shards(shuffled) if extension == "parquet" else None
    if direct is not None:
        assert_catalog_equal(direct, expected.events)
    merged_path = mx.merge_shards(shuffled, tmp_path / f"merged.{extension}")
    with mx.open(merged_path) as merged:
        assert_result_equal(merged, expected, grids=extension != "parquet")
        if direct is not None:
            assert_catalog_equal(direct, merged.events)
