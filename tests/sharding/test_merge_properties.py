"""ME-13: order-independent, chunk-aligned shard merge parity across all sinks."""

from __future__ import annotations

import tempfile
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from hypothesis.extra import numpy as hynp

import marine_extremes as mx
from tests.support.comparison import assert_catalog_equal, assert_result_equal
from tests.support.synthetic import make_data_array

pytestmark = pytest.mark.property


_SHAPES_BY_RANK = {
    3: st.tuples(st.sampled_from([2, 3, 5, 7]), st.sampled_from([2, 3, 5, 7])),
    4: st.tuples(
        st.sampled_from([2, 3, 5]),
        st.sampled_from([2, 3, 5]),
        st.sampled_from([2, 3, 5]),
    ),
}


@pytest.mark.parametrize("extension", ["nc", "zarr", "parquet"])
@pytest.mark.parametrize("rank", [3, 4])
@settings(max_examples=2)
@given(
    n_time=st.integers(12, 20),
    data=st.data(),
)
def test_shuffled_shards_merge_to_single_node_and_open_shards(extension, rank, n_time, data):
    spatial_shape = data.draw(_SHAPES_BY_RANK[rank])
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
            for shard_rank in range(n_shards):
                out = root / f"part-{shard_rank}.{extension}"
                with mx.detect(da, shard=(shard_rank, n_shards), out=out, **options) as result:
                    paths.append(result.out_path)
            permutation = data.draw(st.permutations(list(range(n_shards))))
            shuffled = [paths[i] for i in permutation]
            direct = mx.open_shards(shuffled) if extension == "parquet" else None
            if direct is not None:
                assert_catalog_equal(direct, expected.events)
            # 64 bytes forces the (c0, c1, ...) inner-subdivision branch for every
            # randomized 3D/4D grid. Record every slab array written by _copy_var_chunked
            # to verify actual inner-axis subdivision, not a global stdlib side-effect.
            written_slabs: list[tuple[tuple[int, ...], int]] = []
            real_ascontig = np.ascontiguousarray

            def record_slab(arr, *args, **kwargs):
                out_arr = real_ascontig(arr, *args, **kwargs)
                written_slabs.append((tuple(int(s) for s in out_arr.shape), int(out_arr.nbytes)))
                return out_arr

            with patch("marine_extremes.sharding.merge._MERGE_SLAB_BYTES", 64):
                with patch("marine_extremes.sharding.merge.np.ascontiguousarray", side_effect=record_slab):
                    merged_path = mx.merge_shards(shuffled, root / f"merged.{extension}")
                    ordered_path = mx.merge_shards(paths, root / f"ordered.{extension}")
            if extension != "parquet":
                # Every gridded merge must have written multiple sub-tiled slabs where
                # at least one inner spatial axis was strictly smaller than full width.
                sub_tiled_slabs = [
                    (sl_shape, nbytes)
                    for sl_shape, nbytes in written_slabs
                    if len(sl_shape) >= len(spatial_shape)
                    and any(sl_shape[ax] < spatial_shape[ax] for ax in range(1, len(spatial_shape)))
                ]
                assert len(sub_tiled_slabs) >= 2
            with mx.open(merged_path) as merged:
                with mx.open(ordered_path) as ordered:
                    assert_result_equal(merged, expected, grids=extension != "parquet")
                    assert_result_equal(ordered, merged, grids=extension != "parquet")
                    if direct is not None:
                        assert_catalog_equal(direct, merged.events)
