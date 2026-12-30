from __future__ import annotations

import tempfile
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from marine_extremes.catalog import DiskEventStore, EventCatalog
from marine_extremes.io.tabular import _ParquetAdapter
from marine_extremes.sharding.validation import _extract_shard_csr_slice, _ShardInfo

pytestmark = pytest.mark.property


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
