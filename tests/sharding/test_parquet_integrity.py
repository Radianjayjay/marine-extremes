from __future__ import annotations

import json

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import marine_extremes as mx
from marine_extremes.io.tabular import _ParquetContentHasher, verify_parquet_shard
from tests.support.shards import _grid, _options


def _digest(values, chunks):
    table = pa.table({"time": values})
    hasher = _ParquetContentHasher(table.schema)
    start = 0
    for size in chunks:
        hasher.update(table.slice(start, size))
        start += size
    assert start == len(values)
    return hasher.hexdigest("experiment")


@pytest.mark.parametrize("unit", ["s", "ms", "us", "ns", "date64"])
def test_temporal_digest_ignores_chunk_boundaries(unit):
    dtype = pa.date64() if unit == "date64" else pa.timestamp(unit)
    ticks = {"s": 1, "ms": 1000, "us": 10**6, "ns": 10**9, "date64": 1000}[unit]
    # Years -50 and 2500 lie outside timestamp[ns]. Include negative fractional ticks.
    years = ("1960", "2030") if unit == "ns" else ("-0050", "2500")
    lo, hi = [int(np.datetime64(year, "s").astype(int)) * ticks for year in years]
    values = pa.array([lo, -86400000 if unit == "date64" else -1, None, 0, hi], type=dtype)
    expected = _digest(values, [5])
    assert _digest(values, [1] * 5) == _digest(values, [2, 3]) == expected
    if unit in ("s", "date64"):
        stored = pa.timestamp("ms") if unit == "s" else pa.date32()
        assert _digest(values.cast(stored), [5]) == expected
    long = values.take(np.arange(65537) % 5)
    assert _digest(long, [65535, 2]) == _digest(long, [65536, 1]) == _digest(long, [65537])


def test_csr_runs_span_batches_and_empty_pixels(tmp_path):
    path = tmp_path / "legacy.parquet"
    pixels = np.repeat([11, 13, 14], [1, 65536, 2])
    pq.write_table(pa.table({"pixel_idx": pixels}), path)
    offsets = np.array([0, 0, 1, 1, 65537, 65539, 65539])
    verify_parquet_shard(path, None, offsets, 6, pixel_start=10)
    for index, value in [(2, 0), (3, 2), (4, 65536), (4, 65538), (5, 65538)]:
        bad = offsets.copy()
        bad[index] = value
        with pytest.raises(ValueError, match="CSR"):
            verify_parquet_shard(path, None, bad, 6, pixel_start=10)


@pytest.mark.parametrize("missing", ["digest", "pixel_idx"])
def test_resume_requires_modern_parquet_integrity_fields(tmp_path, missing):
    data = _grid()
    kwargs = dict(out=tmp_path / "events.parquet", shard=(0, 2), **_options())
    with mx.detect(data, **kwargs) as result:
        path = result.out_path
        offsets = result.events.grid_offsets
        experiment = result.metadata["experiment_hash"]
    table = pq.read_table(path)
    footer = pq.read_metadata(path).metadata
    footer.pop(b"ARROW:schema")
    if missing == "digest":
        footer.pop(b"marine_extremes_data_sha256")
    else:
        table = table.drop(["pixel_idx"])
    pq.write_table(table.replace_schema_metadata(footer), path)
    with pytest.raises(ValueError, match=missing):
        verify_parquet_shard(path, experiment, offsets, len(offsets) - 1)
    with mx.detect(data, resume=True, **kwargs) as result:
        assert not result.metadata.get("resumed")


@pytest.mark.parametrize("change", ["duration", "pixel_idx", "digest", None])
def test_merge_checks_source_before_publication_and_deletion(tmp_path, change):
    data = _grid()
    data.values.fill(20.0)
    out = tmp_path / "events.parquet"
    paths = []
    count = 3 if change is None else 2  # Exercise full-grid CSR on flat shards as well as local CSR.
    for i in range(count):
        with mx.detect(data, out=out, shard=(i, count), **_options()) as result:
            paths.append(result.out_path)
    if change is not None:
        path = paths[-1]
        table = pq.read_table(path)
        footer = pq.read_metadata(path).metadata
        footer.pop(b"ARROW:schema")
        if change == "digest":
            footer.pop(b"marine_extremes_data_sha256")
        else:
            field = table.schema.field(change)
            values = table[change].to_pylist()
            values[0] += 1
            table = table.set_column(table.schema.get_field_index(change), field, pa.array(values, field.type))
        pq.write_table(table.replace_schema_metadata(footer), path)
        out.write_bytes(b"original")
        with pytest.raises(ValueError, match="CSR" if change == "pixel_idx" else "digest"):
            mx.merge_shards(paths, out, delete_shards=True)
        assert out.read_bytes() == b"original" and all(p.exists() for p in paths)
        assert not list(tmp_path.glob(".*.tmp.*"))
        return
    mx.merge_shards(paths, out, delete_shards=True)
    footer = pq.read_metadata(out).metadata
    assert footer[b"marine_extremes_data_sha256_version"] == b"3"
    assert json.loads(footer[b"marine_extremes_meta"])["metadata"]["provenance_schema"] >= 3
    verify_parquet_shard(out, result.metadata["experiment_hash"], np.arange(9), 8)
    assert not any(p.exists() for p in paths)
