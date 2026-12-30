from __future__ import annotations

import base64
import re
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import marine_extremes as mx
from marine_extremes import catalog as catalog_mod
from marine_extremes.catalog import EventSummaryAccumulator
from marine_extremes.io import common
from marine_extremes.io.common import (
    _decode_csr_counts,
    _encode_csr_counts,
)
from tests.support.synthetic import make_grid


@pytest.mark.l1
@pytest.mark.parametrize(
    ("offsets", "spatial_shape", "n_rows", "match"),
    [
        (np.array([1, 0]), (1,), 0, "start at 0"),
        (np.array([0, 2]), (1,), 1, "event count"),
        (np.array([0, -1]), (1,), 0, "non-negative"),
        (np.array([0, 1, 0]), (2,), 1, "non-decreasing"),
        (np.array([0, 0, 1]), (1,), 1, "length"),
        (np.array([0.0, 1.0]), (1,), 1, "integers"),
        (np.array([[0, 1]]), (1,), 1, "1D"),
    ],
)
def test_event_catalog_rejects_invalid_csr_offsets(offsets, spatial_shape, n_rows, match):
    table = pa.table({"value": np.arange(n_rows)})
    with pytest.raises(ValueError, match=match):
        mx.EventCatalog(
            table,
            offsets,
            spatial_dims=("x",),
            spatial_shape=spatial_shape,
            spatial_coords={"x": np.arange(spatial_shape[0])},
        )


def test_event_catalog_disk_csr_count_uses_bounded_probe():
    from marine_extremes.catalog import DiskEventStore

    table = pa.table({"value": [1]})
    store = DiskEventStore(
        Path("unused.parquet"),
        slice_fn=lambda start, stop: table.slice(start, stop - start),
        read_all_fn=lambda: pytest.fail("CSR validation must not load the full disk table"),
    )
    kwargs = dict(
        spatial_dims=("x",),
        spatial_shape=(1,),
        spatial_coords={"x": np.array([0])},
        store=store,
    )
    catalog = mx.EventCatalog(None, np.array([0, 1]), **kwargs)
    assert len(catalog) == 1
    with pytest.raises(ValueError, match="event row count"):
        mx.EventCatalog(None, np.array([0, 2]), **kwargs)


def test_csr_rejects_timedelta_and_uint64_overflow_and_avoids_parquet_rowgroup_read(tmp_path, monkeypatch):
    import pyarrow as pa
    import pyarrow.parquet as pq

    tbl = pa.table({"x": [1]})
    with pytest.raises(ValueError, match="integers"):
        mx.EventCatalog(tbl, np.array([0, 1], dtype="timedelta64[ns]"), ("x",), (1,), {})
    with pytest.raises(ValueError, match="int64 max"):
        mx.EventCatalog(tbl, np.array([0, np.iinfo(np.uint64).max], dtype=np.uint64), ("x",), (1,), {})

    da = make_grid(n_years=3, n_lat=3, n_lon=4, seed=7)
    out = tmp_path / "o1_open.parquet"
    with mx.detect(da, out=out) as result:
        offsets = result.events.grid_offsets.copy()

    def _forbid_row_group(*args, **kwargs):
        raise AssertionError("mx.open(parquet) must validate CSR via metadata without reading row groups")

    monkeypatch.setattr(pq.ParquetFile, "read_row_group", _forbid_row_group)
    with mx.open(out) as reopened:
        np.testing.assert_array_equal(reopened.events.grid_offsets, offsets)
        assert len(reopened.events) == offsets[-1]


@pytest.mark.parametrize("csr", [b"invalid!", b"eJwDAAAAAAE=", None])
@pytest.mark.parametrize("in_memory", [False, True])
def test_parquet_invalid_index_never_reads_whole_column(tmp_path, monkeypatch, csr, in_memory):
    path = tmp_path / "bad.parquet"
    meta = {b"marine_extremes_meta": b'{"spatial_dims":["x"],"spatial_shape":[2]}'}
    if csr is not None:
        meta[b"marine_extremes_csr"] = csr
        monkeypatch.setattr(pq.ParquetFile, "iter_batches", lambda *a, **kw: pytest.fail("unexpected scan"))
    pq.write_table(pa.table({"pixel_idx": [1, 0]}, metadata=meta), path)
    monkeypatch.setattr(pq, "read_table", lambda *a, **kw: pytest.fail("unbounded read"))
    monkeypatch.setattr(pq.ParquetFile, "read", lambda *a, **kw: pytest.fail("unbounded read"))
    with pytest.raises(ValueError, match="CSR|grid_offsets|pixel"):
        mx.open(path, events_in_memory=in_memory)


def test_csr_decode_bounded_across_unaligned_input_and_output_blocks(monkeypatch):
    offsets = np.random.default_rng(7).integers(0, 1 << 24, size=1_100_000, dtype=np.int64).cumsum()
    offsets[0] = 0
    encoded = common._encode_csr_counts(offsets)
    decoder = common.zlib.decompressobj()

    class BoundedDecoder:
        def decompress(self, data, max_length):
            assert 0 < max_length <= 8 << 20
            return decoder.decompress(data, max_length)

        def __getattr__(self, name):
            return getattr(decoder, name)

    monkeypatch.setattr(common.zlib, "decompressobj", BoundedDecoder)
    np.testing.assert_array_equal(common._decode_csr_counts(encoded, offsets.nbytes), offsets)


def test_csr_rejects_trailing_bytes_after_full_output_block():
    offsets = np.zeros((1 << 20) + 2, dtype=np.int64)
    raw = base64.b64decode(common._encode_csr_counts(offsets))
    with pytest.raises(ValueError, match="Trailing"):
        common._decode_csr_counts(base64.b64encode(raw + b"x"), offsets.nbytes)


def test_offset_validation_catches_errors_beyond_block_boundary():
    block = catalog_mod._CSR_BLOCK_PIXELS
    n_pixels = 2 * block + 2
    offsets = np.zeros(n_pixels + 1, dtype=np.int64)
    offsets[block + 5 :] = -1
    with pytest.raises(ValueError, match=re.escape(f"got -1 at index {block + 5}")):
        catalog_mod._validate_csr_offsets_structure(offsets, n_pixels)
    offsets = np.arange(n_pixels + 1, dtype=np.int64)
    offsets[block + 7] = 0
    with pytest.raises(ValueError, match="monotonically non-decreasing"):
        catalog_mod._validate_csr_offsets_structure(offsets, n_pixels)
    offsets = np.arange(n_pixels + 1, dtype=np.uint64)
    offsets[block + 9] = np.uint64(2**63)
    with pytest.raises(ValueError, match="exceeding int64 max"):
        catalog_mod._validate_csr_offsets_structure(offsets, n_pixels)


def test_f04_streaming_csr_encode_and_summary_finalize_exact() -> None:
    counts = np.array([0, 3, 0, 1, 7, 2, 0, 5, 4, 0, 9, 1, 2, 0, 6], dtype=np.int64)
    offsets = np.concatenate(([0], np.cumsum(counts)))
    enc_small = _encode_csr_counts(offsets, block_pixels=4)
    enc_full = _encode_csr_counts(offsets, block_pixels=100)
    assert np.array_equal(_decode_csr_counts(enc_small), offsets)
    assert np.array_equal(_decode_csr_counts(enc_full), offsets)

    acc = EventSummaryAccumulator()
    summary = acc.finalize(offsets, ("lat", "lon"), (3, 5))
    assert summary["n_events"] == int(counts.sum())
    assert summary["spatial_counts"] == {
        "n_pixels": counts.size,
        "pixels_with_events": int(np.count_nonzero(counts)),
        "max_events_per_pixel": int(counts.max()),
        "mean_events_per_pixel": float(counts.mean()),
    }
