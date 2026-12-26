"""ME-13: order-independent, chunk-aligned shard merge parity across all sinks."""

from __future__ import annotations

import itertools
import tempfile
from pathlib import Path
from unittest.mock import patch

import numpy as np
from hypothesis import given, settings
from hypothesis import strategies as st
from hypothesis.extra import numpy as hynp

import marine_extremes as mx

from .conftest import assert_catalog_equal, assert_result_equal, make_data_array

_SPATIAL_SHAPES = st.one_of(
    st.tuples(st.sampled_from([2, 3, 5, 7]), st.sampled_from([2, 3, 5, 7])),
    st.tuples(
        st.sampled_from([2, 3, 5]),
        st.sampled_from([2, 3, 5, 7]),
        st.sampled_from([2, 3, 5, 7]),
    ),
)


@settings(max_examples=2)
@given(
    extension=st.sampled_from(["nc", "zarr", "parquet"]),
    n_time=st.integers(12, 24),
    spatial_shape=_SPATIAL_SHAPES,
    data=st.data(),
)
def test_shuffled_shards_merge_to_single_node_and_open_shards(extension, n_time, spatial_shape, data):
    n_shards = data.draw(st.sampled_from([d for d in range(2, spatial_shape[0] + 1) if spatial_shape[0] % d == 0]))
    shape = (n_time, *spatial_shape)
    values = data.draw(hynp.arrays(np.float64, shape, elements=st.floats(-3, 3, allow_nan=False, allow_infinity=False)))
    nan_mask = data.draw(hynp.arrays(np.bool_, shape, elements=st.integers(0, 7).map(lambda x: x == 0)))
    values[nan_mask] = np.nan
    values.reshape(n_time, -1)[:, 0] = np.nan
    da = make_data_array(values)
    options = dict(
        event="both",
        baseline=mx.FixedThreshold(threshold_high=1.0, threshold_low=-1.0, climatology=0.0),
        min_duration=1,
        max_gap=0,
        working_dtype="float64",
    )
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        with mx.detect(da, **options) as expected:
            paths = []
            for rank in range(n_shards):
                out = root / f"part-{rank}.{extension}"
                with mx.detect(da, shard=(rank, n_shards), out=out, **options) as result:
                    paths.append(result.out_path)
            permutation = data.draw(st.permutations(list(range(n_shards))))
            shuffled = [paths[i] for i in permutation]
            direct = mx.open_shards(shuffled) if extension == "parquet" else None
            if direct is not None:
                assert_catalog_equal(direct, expected.events)
            # 64 bytes forces the (c0, c1, ...) inner-subdivision branch for every
            # randomized rank-3/rank-4 grid. itertools.product is imported only in
            # that branch, so this counter is an execution assertion, not a guess.
            with patch("marine_extremes.sharding.merge._MERGE_SLAB_BYTES", 64):
                with patch("itertools.product", wraps=itertools.product) as product:
                    merged_path = mx.merge_shards(shuffled, root / f"merged.{extension}")
                    ordered_path = mx.merge_shards(paths, root / f"ordered.{extension}")
            if extension != "parquet":
                assert product.call_count > 0
            with mx.open(merged_path) as merged:
                with mx.open(ordered_path) as ordered:
                    assert_result_equal(merged, expected, grids=extension != "parquet")
                    assert_result_equal(ordered, merged, grids=extension != "parquet")
                    if direct is not None:
                        assert_catalog_equal(direct, merged.events)
