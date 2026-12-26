"""ME-07: multi-tile, rank-preserving NetCDF4, Zarr, and Parquet round trips."""

from __future__ import annotations

import tempfile
from pathlib import Path
from unittest.mock import patch

import numpy as np
from hypothesis import given, settings
from hypothesis import strategies as st
from hypothesis.extra import numpy as hynp

import marine_extremes as mx
from marine_extremes import api as api_module

from .conftest import assert_result_equal, make_data_array

_PRIMES = st.sampled_from([1, 2, 3, 5])
_SHAPES = st.one_of(
    st.tuples(st.integers(6, 18), st.sampled_from([2, 3, 5]), _PRIMES),
    st.tuples(st.integers(6, 18), st.sampled_from([2, 3, 5]), _PRIMES, _PRIMES),
).filter(lambda shape: np.prod(shape[1:]) >= 3)


@settings(max_examples=4)
@given(extension=st.sampled_from(["nc", "zarr", "parquet"]), data=st.data())
def test_every_rank_and_sink_preserves_events_csr_and_grids(extension, data):
    shape = data.draw(_SHAPES)
    values = data.draw(hynp.arrays(np.float64, shape, elements=st.floats(-3, 3, allow_nan=False, allow_infinity=False)))
    ocean = values[(slice(None), *([-1] * (values.ndim - 1)))].copy()
    nan_mask = data.draw(hynp.arrays(np.bool_, shape, elements=st.integers(0, 7).map(lambda x: x == 0)))
    values[nan_mask] = np.nan
    values[(slice(None), *([0] * (values.ndim - 1)))] = np.nan
    values[(slice(None), *([-1] * (values.ndim - 1)))] = ocean
    da = make_data_array(values)
    baseline = mx.FixedThreshold(threshold_high=1.0, threshold_low=-1.0, climatology=0.0)
    options = dict(event="both", baseline=baseline, min_duration=1, max_gap=0, working_dtype="float64")
    real_iter_tiles = api_module.iter_spatial_tiles
    tile_counts = []

    def count_tiles(*args, **kwargs):
        tiles = list(real_iter_tiles(*args, **kwargs))
        tile_counts.append(len(tiles))
        return iter(tiles)

    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / f"result.{extension}"
        with mx.detect(da, **options) as expected:
            with patch("marine_extremes.api.iter_spatial_tiles", side_effect=count_tiles):
                with mx.detect(da, **options, out=path, memory_limit=4096, io_strategy="tile"):
                    pass
            assert tile_counts and max(tile_counts) >= 2
            with mx.open(path) as actual:
                assert_result_equal(actual, expected, grids=extension != "parquet")
