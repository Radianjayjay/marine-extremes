from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from marine_extremes.sharding.partition import ShardSpec, compute_shard_spatial_bounds
from marine_extremes.sharding.region import _shard_aligned_zarr_chunks
from marine_extremes.sharding.validation import _extract_shard_csr_slice, _ShardInfo

pytestmark = pytest.mark.property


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
