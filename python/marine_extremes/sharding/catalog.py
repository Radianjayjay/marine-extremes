"""Validated Parquet shard index shared by direct queries and physical merges."""

from __future__ import annotations

import math
from bisect import bisect_right
from collections import Counter
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from marine_extremes import geography
from marine_extremes.catalog import EventCatalog, _parquet_chunks_for_runs
from marine_extremes.io.common import _decode_csr_counts
from marine_extremes.io.tabular import _parquet_summary, _ParquetAdapter

from .validation import (
    _extract_shard_csr_slice,
    _resolve_shard_inputs,
    _shard_info_from_arrow_blob,
    _ShardInfo,
    _validate_and_order_shards,
)

_COUNT_BLOCK_PIXELS = 1_048_576


def _local_offsets(pf: pq.ParquetFile, info: _ShardInfo, raw: bytes | None) -> np.ndarray:
    n = info.flat_end - info.flat_start
    if raw is not None:
        size = math.prod(info.shard_spatial_shape)
        offsets = _decode_csr_counts(raw.decode("ascii"), max_bytes=(size + 1) * 16)
        if offsets[-1] != pf.metadata.num_rows or np.any(offsets[1:] < offsets[:-1]):
            raise ValueError(f"Invalid CSR in {info.path}")
        return _extract_shard_csr_slice(offsets, info, info.total_pixels, pf.metadata.num_rows, "Parquet").copy()
    # Old files without a footer index need only the pixel column, in bounded batches.
    counts = np.zeros(n + 1, dtype=np.int64)
    previous = 0
    for batch in pf.iter_batches(columns=["pixel_idx"]):
        pix = batch.column(0).to_numpy() - info.flat_start
        if len(pix):
            if pix[0] < previous or pix[-1] >= n or np.any(pix[1:] < pix[:-1]):
                raise ValueError(f"Invalid pixel order or range in {info.path}")
            previous = int(pix[-1])
            np.add.at(counts, pix + 1, 1)
    return counts.cumsum()


def parquet_index(paths: list[Path]) -> tuple[list[_ShardInfo], dict[str, np.ndarray], pa.Schema, np.ndarray]:
    infos = []
    schema = None
    # Pass 1 validates every header before any (shard-sized) offset array is materialized.
    for path in paths:
        with pq.ParquetFile(path) as pf:
            meta = pf.metadata.metadata or {}
            raw = meta.get(b"marine_extremes_meta") or (pf.schema_arrow.metadata or {}).get(b"marine_extremes_meta")
            if not raw:
                raise ValueError(f"Parquet file '{path}' is missing marine_extremes_meta footer.")
            info = _shard_info_from_arrow_blob(path, raw)
            if (
                not info.config_hash
                or math.prod(info.full_spatial_shape) != info.total_pixels
                or not 0 <= info.flat_start <= info.flat_end <= info.total_pixels
            ):
                raise ValueError(f"Invalid shard bounds or configuration in {path}")
            shape = info.full_spatial_shape
            if info.outer_start is not None:
                lo, hi = info.outer_start, info.outer_end
                stride = math.prod(shape[1:])
                if (
                    hi is None
                    or not shape
                    or not 0 <= lo < hi <= shape[0]
                    or (lo * stride, hi * stride) != (info.flat_start, info.flat_end)
                ):
                    raise ValueError(f"Invalid outer bounds in {path}")
                shape = (hi - lo, *shape[1:])
            if (
                shape != info.shard_spatial_shape
                or len(info.spatial_dims) != len(shape)
                or any(
                    d not in info.spatial_coords or info.spatial_coords[d].shape != (n,)
                    for d, n in zip(info.spatial_dims, shape, strict=True)
                )
            ):
                raise ValueError(f"Invalid shard coordinate shape in {path}")
            if schema is None:
                schema = pf.schema_arrow.remove_metadata()
            elif not schema.equals(pf.schema_arrow):
                raise ValueError(f"Parquet Arrow schema mismatch in {path}")
            info.summary = _parquet_summary(meta, info.spatial_dims, info.shard_spatial_shape, pf.metadata.num_rows)
            infos.append(info)

    ordered, coords = _validate_and_order_shards(infos)
    assert schema is not None
    # Pass 2 fills the merged CSR one shard at a time so only one local offset array is alive at once.
    merged = np.zeros(ordered[0].total_pixels + 1, dtype=np.int64)
    for info in ordered:
        with pq.ParquetFile(info.path) as pf:
            local = _local_offsets(pf, info, (pf.metadata.metadata or {}).get(b"marine_extremes_csr"))
        merged[info.flat_start : info.flat_end + 1] = local + merged[info.flat_start]
        del local
    return ordered, coords, schema, merged


def _merge_parquet_summaries(
    ordered: list[_ShardInfo],
    merged_offsets: np.ndarray,
    spatial_dims: tuple[str, ...],
    full_spatial_shape: tuple[int, ...],
) -> dict[str, Any] | None:
    if any(inf.summary is None for inf in ordered):
        return None
    by_type: Counter[str] = Counter()
    by_cat: Counter[int] = Counter()
    by_year: Counter[int] = Counter()
    dur_min: int | None = None
    dur_max: int | None = None
    dur_sum = 0
    max_abs_int: float | None = None

    for inf in ordered:
        s = inf.summary
        assert s is not None
        n_ev = int(s["n_events"])
        if n_ev == 0:
            continue
        for k, v in s["by_event_type"].items():
            if int(v) > 0:
                by_type[str(k)] += int(v)
        for k, v in s["by_category_max"].items():
            if int(v) > 0:
                by_cat[int(k)] += int(v)
        for k, v in s["by_start_year"].items():
            if int(v) > 0:
                by_year[int(k)] += int(v)
        d = s["duration"]
        if d["min"] is not None:
            dm = int(d["min"])
            dur_min = dm if dur_min is None else min(dur_min, dm)
        if d["max"] is not None:
            dx = int(d["max"])
            dur_max = dx if dur_max is None else max(dur_max, dx)
        if d["mean"] is not None:
            dur_sum += int(round(float(d["mean"]) * n_ev))
        mai = s.get("max_abs_intensity")
        if mai is not None:
            f = float(mai)
            max_abs_int = f if max_abs_int is None else max(max_abs_int, f)

    n_pixels = merged_offsets.size - 1
    pixels_with_events = max_per_pixel = 0
    for start in range(0, n_pixels, _COUNT_BLOCK_PIXELS):
        counts = np.diff(merged_offsets[start : min(start + _COUNT_BLOCK_PIXELS, n_pixels) + 1])
        pixels_with_events += int(np.count_nonzero(counts))
        max_per_pixel = max(max_per_pixel, int(counts.max()))
    n_total = int(merged_offsets[-1])
    return {
        "n_events": n_total,
        "spatial_dims": list(spatial_dims),
        "spatial_shape": list(full_spatial_shape),
        "spatial_counts": {
            "n_pixels": n_pixels,
            "pixels_with_events": pixels_with_events,
            "max_events_per_pixel": max_per_pixel,
            "mean_events_per_pixel": (n_total / n_pixels) if n_pixels else 0.0,
        },
        "by_event_type": dict(by_type),
        "by_category_max": {str(k): int(by_cat[k]) for k in sorted(by_cat)},
        "by_start_year": {str(k): int(by_year[k]) for k in sorted(by_year)},
        "duration": {
            "min": dur_min,
            "mean": (dur_sum / n_total) if n_total > 0 else None,
            "max": dur_max,
        },
        "max_abs_intensity": max_abs_int,
    }


class _ShardStore:
    is_disk_backed = True

    def __init__(self, ordered: list[_ShardInfo], schema: pa.Schema, offsets: np.ndarray) -> None:
        self.paths = [x.path for x in ordered]
        self.ends = [int(offsets[x.flat_end]) for x in ordered]
        self.num_rows = self.ends[-1] if self.ends else 0
        self.schema = schema
        self.calendar = ordered[0].metadata.get("calendar")
        self.date_resolution = ordered[0].metadata.get("date_resolution")
        self.storage_label = f"{len(ordered)} Parquet shards"

    def slice_rows(self, start: int, stop: int) -> pa.Table:
        parts = []
        for i in range(bisect_right(self.ends, start), len(self.paths)):
            base = self.ends[i - 1] if i else 0
            if base >= stop:
                break
            end = min(self.ends[i], stop)
            if end > max(start, base):
                part = _ParquetAdapter._slice_events(self.paths[i], max(0, start - base), end - base)
                parts.append(part.replace_schema_metadata(None))
        return pa.concat_tables(parts) if parts else self.schema.empty_table()

    def iter_runs(self, columns, runs, chunk_rows):
        by_shard: dict[int, list[tuple[int, int]]] = {}
        for start, stop in runs:
            for i in range(bisect_right(self.ends, start), len(self.paths)):
                base = self.ends[i - 1] if i else 0
                if base >= stop:
                    break
                by_shard.setdefault(i, []).append((max(start - base, 0), min(stop, self.ends[i]) - base))
        for i, local in by_shard.items():
            base = self.ends[i - 1] if i else 0
            for offset, table, groups in _parquet_chunks_for_runs(self.paths[i], columns, local, chunk_rows):
                yield base + offset, table.replace_schema_metadata(None), groups

    def iter_chunks(
        self, n_rows: int, chunk_rows: int = 200_000, columns: Sequence[str] | None = None,
    ) -> Iterator[pa.Table]:
        if chunk_rows < 1:
            raise ValueError("chunk_rows must be >= 1")
        proj = None if columns is None else [c for c in columns if c in self.schema.names]
        empty = self.schema.empty_table()
        if proj is not None:
            empty = empty.select(proj)
        if not n_rows:
            yield empty
            return
        remaining = int(n_rows)
        for path in self.paths:
            if remaining <= 0:
                break
            with pq.ParquetFile(path, buffer_size=1 << 20) as pf:
                cols = None if proj is None else [c for c in proj if c in pf.schema_arrow.names]
                for batch in pf.iter_batches(batch_size=min(chunk_rows, remaining), columns=cols):
                    tbl = pa.Table.from_batches([batch]).replace_schema_metadata(None)
                    if tbl.num_rows > remaining:
                        tbl = tbl.slice(0, remaining)
                    remaining -= tbl.num_rows
                    yield tbl
                    if remaining <= 0:
                        break

    def to_arrow(self) -> pa.Table:
        return pa.concat_tables(list(self.iter_chunks(self.ends[-1])))


def open_shards(inputs: str | Path | Sequence[str | Path]) -> EventCatalog:
    """Open one complete set of Parquet shards as an indexed catalog without writing a merged file.

    Pass a directory containing one set of named shards, a glob or an unordered list of paths.
    Keep the files unchanged while the catalog is open.
    """
    if isinstance(inputs, (str, Path)) and Path(inputs).is_dir():
        inputs = list(Path(inputs).glob("*.shard_*_of_*.parquet")) + list(Path(inputs).glob("*.shard_*_of_*.pq"))
    ordered, coords, schema, offsets = parquet_index(_resolve_shard_inputs(inputs))
    ref = ordered[0]
    catalog = EventCatalog(
        None,
        offsets,
        ref.spatial_dims,
        ref.full_spatial_shape,
        coords,
        store=_ShardStore(ordered, schema, offsets),
        coord_roles=geography.unpack_coord_roles(ref.metadata.get(geography.COORD_ROLES_ATTR)),
        cached_summary=_merge_parquet_summaries(ordered, offsets, ref.spatial_dims, ref.full_spatial_shape),
    )
    catalog.geographic_coords = geography.merged_coords(ordered)
    return catalog
