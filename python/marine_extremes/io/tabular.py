"""Single-file tabular format adapters: Parquet, Feather, CSV, and csv_entries."""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.csv as pa_csv
import pyarrow.feather as pa_feather
import pyarrow.ipc as pa_ipc
import pyarrow.parquet as pq
import xarray as xr

from marine_extremes import geography, runtime
from marine_extremes.calendar import parse_csv_date_series
from marine_extremes.catalog import (
    CSV_STANDARD_DTYPES,
    DATE_EVENT_COLS,
    EVENT_FIXED_COLS,
    RESERVED_EVENT_COLUMNS,
    DiskEventStore,
    EventCatalog,
    MemoryEventStore,
    format_event_entries,
    spatial_event_columns,
    validate_csr_offsets,
)
from marine_extremes.io.common import (
    OutputSpec,
    _cleanup_path,
    _decode_csr_counts,
    _deserialize_spatial_coords,
    _encode_csr_counts,
    _flatten_dict_cols,
    _fmt_bytes,
    _offsets_from_pixel_idx,
    _serialize_spatial_coords,
    _StageLock,
    _staging_path,
    publish_staged_outputs,
)
from marine_extremes.streaming import SpatialTile

_PARQUET_ROW_GROUP_ROWS = 262144
_DIGEST_VERSION = 3
_PARQUET_FLOAT_METRIC_COLS: frozenset[str] = frozenset(
    name for name, dt in EVENT_FIXED_COLS if dt is np.float64
)


def _parquet_writer_kwargs(schema: pa.Schema) -> dict[str, Any]:
    # Apply BYTE_STREAM_SPLIT to continuous float metric columns (requires disabling dictionary on them);
    # keep dictionary encoding for low-cardinality spatial coords (lat/lon), dates, and event_type.
    bss_cols = [
        f.name
        for f in schema
        if f.name in _PARQUET_FLOAT_METRIC_COLS and pa.types.is_floating(f.type)
    ]
    if not bss_cols:
        return {"compression": "zstd"}
    bss_set = set(bss_cols)
    dict_cols = [f.name for f in schema if f.name not in bss_set]
    return {
        "compression": "zstd",
        "use_dictionary": dict_cols,
        "use_byte_stream_split": bss_cols,
    }


class _ParquetContentHasher:
    """Chunk-boundary-invariant streaming SHA-256 digest over Arrow event tables."""

    def __init__(self, schema: pa.Schema, *, version: int = _DIGEST_VERSION) -> None:
        if version not in (2, _DIGEST_VERSION):
            raise ValueError(f"Unsupported Parquet content digest version {version}.")
        self.version = version
        self.names: tuple[str, ...] = tuple(schema.names)
        self.num_rows: int = 0
        self._cols: dict[str, tuple[Any, Any, Any]] = {
            name: (hashlib.sha256(), hashlib.sha256(), hashlib.sha256()) for name in self.names
        }

    def update(self, batch: pa.Table | pa.RecordBatch) -> None:
        if batch.num_rows == 0:
            return
        self.num_rows += int(batch.num_rows)
        for name in self.names:
            col = batch[name]
            null_h, len_h, val_h = self._cols[name]
            chunks = col.chunks if isinstance(col, pa.ChunkedArray) else (col,)
            for arr in chunks:
                if len(arr) == 0:
                    continue
                if pa.types.is_dictionary(arr.type):
                    arr = arr.dictionary_decode()
                null_h.update(arr.is_null().to_numpy(zero_copy_only=False).view(np.uint8))
                t = arr.type
                if pa.types.is_string(t) or pa.types.is_large_string(t) or pa.types.is_binary(t) or pa.types.is_large_binary(t):
                    fill = "" if (pa.types.is_string(t) or pa.types.is_large_string(t)) else b""
                    filled = pc.fill_null(arr, fill)
                    large = pa.types.is_large_string(t) or pa.types.is_large_binary(t)
                    off_dtype = np.int64 if large else np.int32
                    off_item = 8 if large else 4
                    offsets = np.frombuffer(
                        filled.buffers()[1], dtype=off_dtype, offset=filled.offset * off_item, count=len(filled) + 1
                    )
                    lengths = np.diff(offsets).astype(np.uint64, copy=False)
                    len_h.update(lengths)
                    data_buf = filled.buffers()[2]
                    if data_buf is not None and offsets[-1] > offsets[0]:
                        val_h.update(memoryview(data_buf)[int(offsets[0]) : int(offsets[-1])])
                elif pa.types.is_boolean(t):
                    vals = pc.fill_null(arr, False).to_numpy(zero_copy_only=False).astype(np.uint8, copy=False)
                    val_h.update(np.ascontiguousarray(vals))
                elif pa.types.is_date32(t) and self.version == 2:
                    val_h.update(pc.fill_null(arr.cast(pa.int32()), 0).to_numpy())
                elif pa.types.is_timestamp(t) or pa.types.is_date(t):
                    # Parquet widens timestamp[s] to ms and stores date64 as date32.
                    if pa.types.is_date32(t):
                        arr = arr.cast(pa.date64())
                    unit = t.unit if pa.types.is_timestamp(t) else "ms"
                    ticks = {"s": 1, "ms": 1_000, "us": 1_000_000, "ns": 1_000_000_000}[unit]
                    raw = pc.fill_null(arr.cast(pa.int64()), 0).to_numpy()
                    sec, rem = np.divmod(raw, ticks)
                    val_h.update(sec.astype("<i8", copy=False))
                    # Unversioned v2 interleaved the two streams at each chunk boundary.
                    fractions = val_h if self.version == 2 else len_h
                    fractions.update((rem * (1_000_000_000 // ticks)).astype("<i4"))
                elif pa.types.is_integer(t) or pa.types.is_floating(t):
                    vals = pc.fill_null(arr, 0).to_numpy(zero_copy_only=False)
                    val_h.update(np.ascontiguousarray(vals))
                else:
                    for item in arr.to_pylist():
                        enc = repr(item).encode("utf-8")
                        len_h.update(len(enc).to_bytes(8, "little"))
                        val_h.update(enc)

    def hexdigest(self, experiment_hash: str | None, grid_offsets: np.ndarray | None = None) -> str:
        csr_hex = None
        if grid_offsets is not None:
            csr = hashlib.sha256()
            for start in range(0, len(grid_offsets), 65_536):
                csr.update(memoryview(np.ascontiguousarray(grid_offsets[start : start + 65_536], dtype="<i8")))
            csr_hex = csr.hexdigest()
        payload = {
            "v": self.version,
            "experiment_hash": experiment_hash,
            "num_rows": self.num_rows,
            "csr_sha256": csr_hex,
            "columns": [
                (name, self._cols[name][0].hexdigest(), self._cols[name][1].hexdigest(), self._cols[name][2].hexdigest())
                for name in self.names
            ],
        }
        return hashlib.sha256(json.dumps(payload, separators=(",", ":")).encode("utf-8")).hexdigest()

    def footer(self, experiment_hash: str | None, grid_offsets: np.ndarray | None) -> dict[bytes, bytes]:
        return {
            b"marine_extremes_data_sha256_version": str(self.version).encode("ascii"),
            b"marine_extremes_data_sha256": self.hexdigest(experiment_hash, grid_offsets).encode("ascii"),
        }


def verify_parquet_shard(
    path: Path,
    expected_experiment_hash: str | None,
    grid_offsets: np.ndarray,
    n_pixels: int,
    *,
    pixel_start: int = 0,
) -> None:
    """Stream-verify every Parquet data page, row count, pixel_idx-to-CSR alignment, and content digest."""
    with pq.ParquetFile(path, buffer_size=1 << 20) as pf:
        offsets = validate_csr_offsets(grid_offsets, n_pixels, pf.metadata.num_rows)
        for _ in _verified_parquet_batches(pf, path, expected_experiment_hash, offsets, pixel_start):
            pass


def _verified_parquet_batches(
    pf: pq.ParquetFile, path: Path, experiment_hash: str | None, offsets: np.ndarray, pixel_start: int,
) -> Iterator[pa.RecordBatch]:
    """Consume to exhaustion before publishing; offsets must already be structurally validated."""
    footer = pf.metadata.metadata or {}
    raw = footer.get(b"marine_extremes_meta") or (pf.schema_arrow.metadata or {}).get(b"marine_extremes_meta")
    metadata = json.loads(raw).get("metadata", {}) if raw else {}
    digest = footer.get(b"marine_extremes_data_sha256")
    has_pixels = "pixel_idx" in pf.schema_arrow.names
    if int(metadata.get("provenance_schema", 0)) >= 3:
        if not has_pixels:
            raise ValueError(f"Missing Parquet pixel_idx in '{path}'.")
        if not digest:
            raise ValueError(f"Missing Parquet content digest in '{path}'.")
    version = int(footer.get(b"marine_extremes_data_sha256_version", b"2"))
    del footer, raw, metadata
    hasher = _ParquetContentHasher(pf.schema_arrow, version=version)
    previous = pixel_start
    for batch in pf.iter_batches(batch_size=65_536):
        if has_pixels and batch.num_rows:
            pixels = batch["pixel_idx"].to_numpy(zero_copy_only=False)
            if pixels.dtype.kind not in "iu" or int(pixels[0]) < previous or np.any(pixels[1:] < pixels[:-1]):
                raise ValueError(f"Invalid or non-monotonic Parquet pixel_idx in '{path}'.")
            previous = int(pixels[-1])
            if previous >= pixel_start + len(offsets) - 1:
                raise ValueError(f"Parquet pixel_idx out of shard bounds in '{path}'.")
            px = pixels.astype(np.int64, copy=False) - pixel_start
            # Interior run boundaries must match exactly. The first/last run may span batches.
            changes = np.flatnonzero(px[1:] != px[:-1]) + 1
            rows = hasher.num_rows + changes
            if (offsets[px[0]] > hasher.num_rows or offsets[px[-1] + 1] < hasher.num_rows + len(px)
                    or not np.array_equal(offsets[px[changes]], rows)
                    or not np.array_equal(offsets[px[changes - 1] + 1], rows)):
                raise ValueError(f"Parquet CSR grid_offsets do not match decoded pixel_idx counts in '{path}'.")
        hasher.update(batch)
        yield batch
    if hasher.num_rows != pf.metadata.num_rows:
        raise ValueError(f"Parquet decoded row count {hasher.num_rows} != metadata {pf.metadata.num_rows}.")
    if digest is not None and hasher.hexdigest(experiment_hash, offsets) != digest.decode("ascii"):
        raise ValueError(f"Parquet content digest mismatch in '{path}'.")


class _TabularWriter:
    writes_grids: bool = False

    def __init__(self, path: Path, fmt: Literal["parquet", "feather", "csv"], spec: OutputSpec) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self.fmt = fmt
        self.spec = spec
        self._tmp_path = _staging_path(path, self)
        self._stage_lock = _StageLock(self._tmp_path)
        self._finalized = False
        self._schema: pa.Schema | None = None
        self._writer: Any = None
        self._sink: pa.OSFile | None = None
        self._pq_buf: list[pa.Table] = []
        self._pq_buf_rows: int = 0
        self._pq_hasher: _ParquetContentHasher | None = None
        self._base_meta = {
            "spatial_dims": list(spec.spatial_dims),
            "spatial_shape": list(spec.spatial_shape),
            "spatial_coords": _serialize_spatial_coords(spec.spatial_coords),
            "metadata": spec.attrs,
        }

    def _attach_schema_meta(self, tbl: pa.Table) -> pa.Table:
        existing = dict(tbl.schema.metadata or {})
        existing[b"marine_extremes_meta"] = json.dumps(self._base_meta, default=str).encode("utf-8")
        return tbl.replace_schema_metadata(existing)

    def _flush_parquet_buffer(self) -> None:
        if not self._pq_buf:
            return
        combined = self._pq_buf[0] if len(self._pq_buf) == 1 else pa.concat_tables(self._pq_buf)
        self._pq_buf.clear()
        self._pq_buf_rows = 0
        t_meta = self._attach_schema_meta(combined)
        if self._pq_hasher is None:
            self._pq_hasher = _ParquetContentHasher(t_meta.schema)
        self._pq_hasher.update(t_meta)
        if self._writer is None:
            self._writer = pq.ParquetWriter(self._tmp_path, t_meta.schema, **_parquet_writer_kwargs(t_meta.schema))
        self._writer.write_table(t_meta, row_group_size=_PARQUET_ROW_GROUP_ROWS)

    def write_grid_tile(self, name: str, tile: SpatialTile, data: np.ndarray, extra_ndims: int) -> None:
        return

    def write_empty_tile(self, tile: SpatialTile) -> None:
        return

    def write_events_table(self, tbl: pa.Table) -> None:
        if self._schema is None:
            self._schema = tbl.schema
        if tbl.num_rows == 0:
            return
        if self.fmt == "parquet":
            self._pq_buf.append(tbl)
            self._pq_buf_rows += tbl.num_rows
            if self._pq_buf_rows >= _PARQUET_ROW_GROUP_ROWS:
                self._flush_parquet_buffer()
        elif self.fmt == "feather":
            flat = self._attach_schema_meta(_flatten_dict_cols(tbl))
            if self._writer is None:
                self._sink = pa.OSFile(str(self._tmp_path), "wb")
                self._writer = pa_ipc.new_file(
                    self._sink, flat.schema, options=pa_ipc.IpcWriteOptions(compression="zstd")
                )
            self._writer.write_table(flat)
        else:
            flat = _flatten_dict_cols(tbl)
            if self._writer is None:
                self._sink = pa.OSFile(str(self._tmp_path), "wb")
                self._writer = pa_csv.CSVWriter(self._sink, flat.schema)
            self._writer.write_table(flat)

    def finalize(
        self,
        empty_schema: pa.Schema | None,
        grid_offsets: np.ndarray | None,
        *,
        summary: dict[str, Any] | None = None,
    ) -> None:
        schema = self._schema or empty_schema
        assert schema is not None
        if self.fmt == "parquet":
            if self.spec.zarr_region_events_path is not None and self.spec.attrs.get("clim_out"):
                from marine_extremes.sharding.validation import _record_clim_path

                _record_clim_path(
                    self._base_meta["metadata"], self.spec.zarr_region_events_path, Path(self.spec.attrs["clim_out"])
                )
            self._flush_parquet_buffer()
            if self._writer is None:
                t_empty = self._attach_schema_meta(schema.empty_table())
                if self._pq_hasher is None:
                    self._pq_hasher = _ParquetContentHasher(t_empty.schema)
                self._writer = pq.ParquetWriter(
                    self._tmp_path, t_empty.schema, **_parquet_writer_kwargs(t_empty.schema)
                )
            if self._pq_hasher is None:
                self._pq_hasher = _ParquetContentHasher(schema)
            kv_meta: dict[bytes, bytes] = {
                b"marine_extremes_meta": json.dumps(self._base_meta, default=str).encode("utf-8"),
                **self._pq_hasher.footer(self.spec.attrs.get("experiment_hash"), grid_offsets),
            }
            if grid_offsets is not None:
                kv_meta[b"marine_extremes_csr"] = _encode_csr_counts(grid_offsets).encode("ascii")
            if summary is not None:
                kv_meta[b"marine_extremes_summary"] = json.dumps(summary).encode("utf-8")
            self._writer.add_key_value_metadata(kv_meta)
            self._writer.close()
            self._writer = None
        else:
            if self._writer is not None:
                self._writer.close()
                self._writer = None
            if self._sink is not None:
                self._sink.close()
                self._sink = None
            if not self._tmp_path.exists():
                empty_flat = _flatten_dict_cols(schema.empty_table())
                if self.fmt == "feather":
                    pa_feather.write_feather(self._attach_schema_meta(empty_flat), self._tmp_path, compression="zstd")
                else:
                    with pa.OSFile(str(self._tmp_path), "wb") as sink:
                        with pa_csv.CSVWriter(sink, empty_flat.schema) as w:
                            w.write_table(empty_flat)
        publish_staged_outputs(((self._tmp_path, self.path),))
        self._finalized = True
        self._stage_lock.release()

    def close(self) -> None:
        self._pq_buf.clear()
        self._pq_buf_rows = 0
        for attr in ("_writer", "_sink"):
            obj = getattr(self, attr, None)
            if obj is not None:
                try:
                    obj.close()
                except Exception:
                    pass
                setattr(self, attr, None)
        if not self._finalized:
            _cleanup_path(self._tmp_path)
        self._stage_lock.release()


def _parquet_summary(
    file_meta: dict, spatial_dims: tuple[str, ...], spatial_shape: tuple[int, ...], num_rows: int,
) -> dict[str, Any] | None:
    cached_summary: dict[str, Any] | None = None
    raw_sum = file_meta.get(b"marine_extremes_summary")
    if raw_sum is not None:
        try:
            cand_sum = json.loads(raw_sum.decode("utf-8"))
            req_keys = {
                "n_events",
                "spatial_dims",
                "spatial_shape",
                "spatial_counts",
                "by_event_type",
                "by_category_max",
                "by_start_year",
                "duration",
                "max_abs_intensity",
            }
            if (
                isinstance(cand_sum, dict)
                and req_keys.issubset(cand_sum.keys())
                and type(cand_sum.get("n_events")) is int
                and cand_sum["n_events"] == num_rows
                and cand_sum.get("spatial_dims") == list(spatial_dims)
                and cand_sum.get("spatial_shape") == list(spatial_shape)
                and isinstance(cand_sum.get("spatial_counts"), dict)
                and {
                    "n_pixels",
                    "pixels_with_events",
                    "max_events_per_pixel",
                    "mean_events_per_pixel",
                }.issubset(cand_sum["spatial_counts"].keys())
                and isinstance(cand_sum.get("duration"), dict)
                and {"min", "mean", "max"}.issubset(cand_sum["duration"].keys())
                and all(
                    isinstance(cand_sum.get(k), dict)
                    for k in ("by_event_type", "by_category_max", "by_start_year")
                )
                and (
                    cand_sum.get("max_abs_intensity") is None
                    or (
                        isinstance(cand_sum.get("max_abs_intensity"), (int, float))
                        and not isinstance(cand_sum.get("max_abs_intensity"), bool)
                    )
                )
            ):
                cached_summary = cand_sum
        except Exception:
            cached_summary = None
    return cached_summary


def _read_single_parquet(path: Path) -> pa.Table:
    """Read one Parquet file without Hive partition discovery from its parent directories."""
    with pq.ParquetFile(path) as parquet_file:
        return parquet_file.read()


class _ParquetEventStore(DiskEventStore):
    def iter_chunks(
        self, n_rows: int, chunk_rows: int = 200_000, columns: Sequence[str] | None = None,
    ) -> Iterator[pa.Table]:
        return _ParquetAdapter._iter_columns(self._path, columns, chunk_rows)


class _ParquetAdapter:
    def create_writer(self, path: Path, spec: OutputSpec) -> _TabularWriter:
        return _TabularWriter(path, "parquet", spec)

    @staticmethod
    def _slice_events(path: Path, start: int, stop: int) -> pa.Table:
        pf = pq.ParquetFile(path)
        if stop <= start:
            return pf.schema_arrow.empty_table()
        rg_offset = 0
        parts: list[pa.Table] = []
        for rg_idx in range(pf.num_row_groups):
            rg_rows = pf.metadata.row_group(rg_idx).num_rows
            rg_end = rg_offset + rg_rows
            if rg_end > start and rg_offset < stop:
                rg_tbl = pf.read_row_group(rg_idx)
                s0 = max(0, start - rg_offset)
                s1 = min(rg_rows, stop - rg_offset)
                parts.append(rg_tbl.slice(s0, s1 - s0))
            rg_offset = rg_end
            if rg_offset >= stop:
                break
        return pa.concat_tables(parts) if parts else pf.schema_arrow.empty_table()

    @staticmethod
    def _iter_columns(path: Path, columns: Sequence[str] | None, batch_size: int) -> Iterator[pa.Table]:
        if batch_size < 1:
            raise ValueError(f"chunk_rows must be >= 1, got {batch_size}")
        with pq.ParquetFile(path, buffer_size=1 << 20) as pf:
            names = pf.schema_arrow.names
            cols = names if columns is None else [c for c in columns if c in names]
            if pf.metadata.num_rows == 0:
                yield pf.schema_arrow.empty_table().select(cols)
                return
            for batch in pf.iter_batches(batch_size=int(batch_size), columns=cols):
                yield pa.Table.from_batches([batch])

    def open(self, path: Path, *, events_in_memory: bool) -> tuple[xr.Dataset | None, EventCatalog | None, dict[str, Any], list[Any]]:
        pf = pq.ParquetFile(path)
        schema_meta = pf.schema_arrow.metadata or {}
        file_meta = pf.metadata.metadata or {}
        raw_meta = file_meta.get(b"marine_extremes_meta") or schema_meta.get(b"marine_extremes_meta")
        blob = json.loads(raw_meta.decode("utf-8")) if raw_meta else {}
        metadata = blob.get("metadata", {})
        cal, dres = metadata.get("calendar"), metadata.get("date_resolution")
        spatial_dims = tuple(blob.get("spatial_dims", []))
        spatial_shape = tuple(blob.get("spatial_shape", []))
        spatial_coords = _deserialize_spatial_coords(blob.get("spatial_coords", {}))
        n_pixels = int(math.prod(spatial_shape)) if spatial_shape else 1

        raw_csr = file_meta.get(b"marine_extremes_csr", schema_meta.get(b"marine_extremes_csr"))
        if raw_csr is not None:
            grid_offsets = _decode_csr_counts(raw_csr, max_bytes=(n_pixels + 1) * 8)
        else:
            start = int(metadata.get("shard_flat_start", 0)) if metadata.get("shard_outer_start") is not None else 0
            batches = (b.column(0).to_numpy(zero_copy_only=False) for b in pf.iter_batches(columns=["pixel_idx"]))
            grid_offsets = _offsets_from_pixel_idx(batches, n_pixels, start)

        cached_summary = _parquet_summary(file_meta, spatial_dims, spatial_shape, pf.metadata.num_rows)

        if events_in_memory:
            validate_csr_offsets(grid_offsets, n_pixels, pf.metadata.num_rows)
            store: Any = MemoryEventStore(pf.read(), calendar=cal, date_resolution=dres)
        else:
            store = _ParquetEventStore(
                path,
                slice_fn=lambda s, e: self._slice_events(path, s, e),
                read_all_fn=lambda: _read_single_parquet(path),
                iter_columns_fn=lambda cols, bs: self._iter_columns(path, cols, bs),
                calendar=cal,
                date_resolution=dres,
                num_rows=int(pf.metadata.num_rows),
            )
            store.num_row_groups = pf.num_row_groups
        catalog = EventCatalog(
            None,
            grid_offsets,
            spatial_dims,
            spatial_shape,
            spatial_coords,
            store=store,
            coord_roles=geography.unpack_coord_roles(metadata.get(geography.COORD_ROLES_ATTR)),
            cached_summary=cached_summary,
        )
        return None, catalog, metadata, []


class _FeatherAdapter:
    def create_writer(self, path: Path, spec: OutputSpec) -> _TabularWriter:
        return _TabularWriter(path, "feather", spec)

    def open(self, path: Path, *, events_in_memory: bool) -> tuple[xr.Dataset | None, EventCatalog | None, dict[str, Any], list[Any]]:
        tbl = pa_feather.read_table(path)
        if "event_type" in tbl.column_names:
            ev_idx = tbl.schema.get_field_index("event_type")
            ev_fld = tbl.schema.field(ev_idx)
            if pa.types.is_string(ev_fld.type) or pa.types.is_large_string(ev_fld.type):
                import pyarrow.compute as pc

                col = tbl.column(ev_idx)
                is_high = pc.equal(col, "high")
                is_low = pc.equal(col, "low")
                valid_or_null = pc.or_kleene(pc.is_null(col), pc.or_kleene(is_high, is_low))
                if pc.all(valid_or_null).as_py() is not False:
                    indices = pc.if_else(is_high, pa.scalar(1, type=pa.int8()), pa.scalar(0, type=pa.int8()))
                    ev_dict = pa.DictionaryArray.from_arrays(
                        indices.combine_chunks(), pa.array(["low", "high"], type=pa.string())
                    )
                    tbl = tbl.set_column(ev_idx, "event_type", ev_dict)
        schema_meta = tbl.schema.metadata or {}
        blob = json.loads(schema_meta[b"marine_extremes_meta"].decode("utf-8")) if b"marine_extremes_meta" in schema_meta else {}
        metadata = blob.get("metadata", {})
        cal, dres = metadata.get("calendar"), metadata.get("date_resolution")
        spatial_dims = tuple(blob.get("spatial_dims", []))
        spatial_shape = tuple(blob.get("spatial_shape", []))
        spatial_coords = _deserialize_spatial_coords(blob.get("spatial_coords", {}))
        n_pixels = int(math.prod(spatial_shape)) if spatial_shape else 1
        idx_cols = [spatial_event_columns(spatial_dims)[d][1] for d in spatial_dims]
        if "pixel_idx" in tbl.column_names:
            pix = tbl.column("pixel_idx").to_numpy(zero_copy_only=False)
            if metadata.get("shard_outer_start") is not None and metadata.get("shard_flat_start"):
                pix = pix - int(metadata["shard_flat_start"])
        elif idx_cols and tbl.num_rows > 0 and all(c in tbl.column_names for c in idx_cols):
            idx_tuple = tuple(tbl.column(c).to_numpy(zero_copy_only=False).astype(np.int64) for c in idx_cols)
            pix = np.ravel_multi_index(idx_tuple, spatial_shape).astype(np.int64)
        else:
            pix = np.zeros(tbl.num_rows, dtype=np.int64) if (not spatial_dims and tbl.num_rows > 0) else np.array([], dtype=np.int64)
        catalog = EventCatalog(
            tbl, _offsets_from_pixel_idx((pix,), n_pixels), spatial_dims, spatial_shape, spatial_coords,
            calendar=cal, date_resolution=dres,
            coord_roles=geography.unpack_coord_roles(metadata.get(geography.COORD_ROLES_ATTR)),
        )
        return None, catalog, metadata, []


class _CsvAdapter:
    def create_writer(self, path: Path, spec: OutputSpec) -> _TabularWriter:
        return _TabularWriter(path, "csv", spec)

    @staticmethod
    def _is_plain_numeric_coord_series(series: pd.Series) -> bool:
        return bool(len(series) and series.str.fullmatch(r"[+-]?(?:0|[1-9][0-9]*)(?:[.][0-9]+)?", na=False).all())

    @staticmethod
    def _resolve_csv_spatial_cols(
        column_names: Sequence[str],
    ) -> tuple[tuple[str, ...], dict[str, tuple[str | None, str]]]:
        col_set = set(column_names)
        dims: list[str] = []
        mapping: dict[str, tuple[str | None, str]] = {}
        used: set[str] = set()
        for i, col in enumerate(column_names):
            if col in used or col in RESERVED_EVENT_COLUMNS:
                continue
            match = re.fullmatch(r"(.+)_idx(?:_[0-9]+)?", col)
            if not match:
                continue
            stem = match[1]
            # The writer emits index then coordinate. Replay its escaping for both possible names.
            candidates = []
            for dim in dict.fromkeys((stem, stem.removeprefix("coord_"))):
                if dim in mapping:
                    continue
                coord, index = spatial_event_columns([*dims, dim])[dim]
                if index == col:
                    candidates.append((dim, coord if coord in col_set else None))
            if not candidates:
                raise ValueError(f"Invalid CSV spatial index column {col!r}.")
            following = column_names[i + 1] if i + 1 < len(column_names) else None
            dim, coord_col = max(candidates, key=lambda pair: (
                pair[1] is not None and pair[1] == following, pair[1] is not None,
            ))
            used.update((coord_col, col))
            dims.append(dim)
            mapping[dim] = (coord_col, col)
        return tuple(dims), mapping

    @staticmethod
    def read_events(
        path: Path,
        *,
        calendar: str | None = None,
        date_resolution: str | None = None,
        dtype: dict[str, Any] | None = None,
        keep_default_na: bool | None = None,
        mem_bytes: int | None = None,
    ) -> pa.Table:
        limit = runtime.parse_memory_limit("auto") if mem_bytes is None else mem_bytes
        if path.stat().st_size > limit:
            raise MemoryError("CSV materialization exceeds memory_limit. Use Parquet for lazy queries.")
        header = pd.read_csv(path, nrows=0).columns
        _, mapping = _CsvAdapter._resolve_csv_spatial_cols(header)
        coords = {c for c, _ in mapping.values() if c is not None}
        overrides = dtype or {}
        inferred = coords - overrides.keys()
        # A bare CSV has no type metadata. Numeric station identifiers stay textual unless overridden.
        numeric = {c for c in inferred if c.lower() not in {"station", "station_id"}}
        types = {**dict.fromkeys(inferred, str), **overrides}
        if keep_default_na is None:
            keep_default_na = not types
        chunks = []
        used = 0
        with pd.read_csv(
            path, dtype=types, keep_default_na=keep_default_na, chunksize=max(1, min(65536, limit // 4096))
        ) as reader:
            for df in reader:
                if used + df.memory_usage(deep=True).sum() * 2 > limit:
                    raise MemoryError("CSV materialization exceeds memory_limit. Use Parquet for lazy queries.")
                numeric = {c for c in numeric if _CsvAdapter._is_plain_numeric_coord_series(df[c])}
                for c in inferred:
                    df[c] = df[c].astype("string")
                chunk = _CsvAdapter._convert_chunk(df, types, not keep_default_na, calendar, date_resolution)
                used += chunk.nbytes + chunk.num_rows * (32 + 8 * len(coords))
                if used > limit:
                    raise MemoryError("CSV materialization exceeds memory_limit. Use Parquet for lazy queries.")
                chunks.append(chunk)
        for name in DATE_EVENT_COLS.intersection(header) - overrides.keys():
            if any(pa.types.is_string(c[name].type) or pa.types.is_large_string(c[name].type) for c in chunks):
                for i, chunk in enumerate(chunks):
                    if pa.types.is_timestamp(chunk[name].type):
                        dates = chunk[name].cast(pa.date32()).cast(pa.string())
                        chunks[i] = chunk.set_column(chunk.schema.get_field_index(name), name, dates)
        table = pa.concat_tables(chunks, promote_options="permissive")
        chunks.clear()
        for name in numeric:
            col = table.column(name)
            try:
                values = col.cast(pa.int64())
            except pa.ArrowInvalid:
                values = col.cast(pa.float64())
            table = table.set_column(table.schema.get_field_index(name), name, values)
        return table.replace_schema_metadata(None)

    @staticmethod
    def _convert_chunk(df, types, na_disabled, calendar, date_resolution):
        raw_dates: dict[str, pd.Series] = {}
        for col_name in df.columns:
            if col_name in types:
                continue
            if col_name in CSV_STANDARD_DTYPES:
                target_dt = CSV_STANDARD_DTYPES[col_name]
                series = df[col_name]
                if np.dtype(target_dt) == np.bool_ and not pd.api.types.is_bool_dtype(series.dtype):
                    # An empty or unknown token must never reach bool(): bool(float("nan")) is True.
                    tokens = series.astype(str)
                    series = tokens.map({"True": True, "true": True, "1": True, "False": False, "false": False, "0": False})
                    if series.isna().any():
                        bad = sorted(set(tokens[series.isna()]))
                        raise ValueError(f"Column '{col_name}' has invalid boolean token(s) {bad}; expected True/False/true/false/1/0.")
                elif na_disabled and (series.dtype == object or pd.api.types.is_string_dtype(series.dtype)):
                    if np.issubdtype(np.dtype(target_dt), np.floating):
                        series = pd.to_numeric(series.replace("", np.nan), errors="coerce")
                    elif np.issubdtype(np.dtype(target_dt), np.integer):
                        series = pd.to_numeric(series.replace("", np.nan), errors="raise")
                df[col_name] = series.astype(target_dt)
            elif col_name.endswith("_idx"):
                series = df[col_name]
                if na_disabled and (series.dtype == object or pd.api.types.is_string_dtype(series.dtype)):
                    series = pd.to_numeric(series.replace("", np.nan), errors="raise")
                df[col_name] = series.astype(np.int32)
            elif col_name == "event_type":
                series = df[col_name].replace("", np.nan) if na_disabled else df[col_name]
                df[col_name] = pd.Categorical(series, categories=["low", "high"])
            elif col_name in DATE_EVENT_COLS:
                series = df[col_name].replace("", np.nan) if na_disabled else df[col_name]
                raw_dates[col_name] = series.copy()
                df[col_name] = parse_csv_date_series(series, calendar=calendar, date_resolution=date_resolution)
            elif len(df) == 0 and df[col_name].dtype == object:
                df[col_name] = df[col_name].astype("string")
        if calendar is None and date_resolution is None and raw_dates:
            if any(pd.api.types.is_string_dtype(df[c].dtype) for c in raw_dates):
                for c, orig in raw_dates.items():
                    df[c] = orig.astype("string")
        return pa.Table.from_pandas(df, preserve_index=False)

    def open(
        self,
        path: Path,
        *,
        events_in_memory: bool,
        dtype: dict[str, Any] | None = None,
        keep_default_na: bool | None = None,
        mem_bytes: int | None = None,
    ) -> tuple[xr.Dataset | None, EventCatalog | None, dict[str, Any], list[Any]]:
        if mem_bytes is None:
            mem_bytes = runtime.parse_memory_limit("auto")
        tbl = self.read_events(
            path,
            dtype=dtype,
            keep_default_na=keep_default_na,
            mem_bytes=mem_bytes,
        )
        spatial_dims, col_map = self._resolve_csv_spatial_cols(tbl.column_names)
        if spatial_dims and tbl.num_rows > 0:
            spatial_shape_list: list[int] = []
            spatial_coords: dict[str, np.ndarray] = {}
            for d in spatial_dims:
                coord_col, idx_col = col_map[d]
                idx_vals = tbl.column(idx_col).to_numpy(zero_copy_only=False).astype(np.int64)
                sz = int(idx_vals.max()) + 1
                if idx_vals.min() < 0:
                    raise ValueError(f"Negative CSV spatial index in {idx_col}")
                spatial_shape_list.append(sz)
                # Sparse indices can describe a grid much larger than the file.
                grid_bytes = (sum(spatial_shape_list) + math.prod(spatial_shape_list) + 1) * 8
                if tbl.nbytes + grid_bytes > mem_bytes:
                    raise MemoryError("CSV spatial grid exceeds memory_limit")
                if coord_col is not None and coord_col in tbl.column_names:
                    col = tbl.column(coord_col)
                    numeric = pa.types.is_integer(col.type) or pa.types.is_floating(col.type)
                    coord_arr = np.full(sz, np.nan) if numeric else np.empty(sz, dtype=object)
                    start = 0
                    for chunk in col.iterchunks():
                        stop = start + len(chunk)
                        coord_arr[idx_vals[start:stop]] = chunk.to_numpy(zero_copy_only=False)
                        start = stop
                    spatial_coords[d] = coord_arr
                else:
                    spatial_coords[d] = np.arange(sz, dtype=np.int64)
            spatial_shape = tuple(spatial_shape_list)
        elif spatial_dims:
            spatial_shape = tuple(0 for _ in spatial_dims)
            spatial_coords = {d: np.array([], dtype=np.float64) for d in spatial_dims}
        else:
            spatial_dims, spatial_shape, spatial_coords = (), (), {}

        n_pixels = int(math.prod(spatial_shape)) if spatial_shape else 1
        if spatial_shape and tbl.num_rows > 0:
            idx_tuple = tuple(tbl.column(col_map[d][1]).to_numpy(zero_copy_only=False).astype(np.int64) for d in spatial_dims)
            pix = np.ravel_multi_index(idx_tuple, spatial_shape)
        elif "pixel_idx" in tbl.column_names and tbl.num_rows > 0:
            pix = tbl.column("pixel_idx").to_numpy(zero_copy_only=False)
        elif not spatial_dims and tbl.num_rows > 0:
            pix = np.zeros(tbl.num_rows, dtype=np.int64)
        else:
            pix = np.array([], dtype=np.int64)

        if pix.size > 1 and np.any(pix[1:] < pix[:-1]):
            if 2 * tbl.nbytes + 24 * tbl.num_rows > mem_bytes:
                raise MemoryError("Sorting CSV rows exceeds memory_limit")
            order = np.argsort(pix, kind="stable")
            tbl = tbl.take(pa.array(order))
            pix = pix[order]

        catalog = EventCatalog(tbl, _offsets_from_pixel_idx((pix,), n_pixels), spatial_dims, spatial_shape, spatial_coords)
        return None, catalog, {}, []


class _CsvEntriesWriter:
    """Chronological human-readable CSV writer ('YYYYMMDD-YYYYMMDD', '5°N, 170°W')."""

    writes_grids: bool = False

    def __init__(self, path: Path, spec: OutputSpec, *, mem_bytes: int | None = None) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self.spec = spec
        self._mem_bytes = mem_bytes
        self._event_bytes: int = 0
        self._tmp_path = _staging_path(path, self)
        self._stage_lock = _StageLock(self._tmp_path)
        self._finalized = False
        # shortcut: chronological sorting buffers events up to memory_limit, use streaming CSV or Parquet above it.
        self._chunks: list[pa.Table] = []
        self._schema: pa.Schema | None = None
        self.canonical_table: pa.Table | None = None

    def write_grid_tile(self, name: str, tile: SpatialTile, data: np.ndarray, extra_ndims: int) -> None:
        return

    def write_empty_tile(self, tile: SpatialTile) -> None:
        return

    def write_events_table(self, tbl: pa.Table) -> None:
        if self._schema is None:
            self._schema = tbl.schema
        if tbl.num_rows > 0:
            self._event_bytes += int(tbl.nbytes)
            if self._mem_bytes is not None and self._event_bytes > self._mem_bytes:
                self.close()
                raise MemoryError(
                    f"Buffered csv_entries export exceeded memory_limit ({_fmt_bytes(self._mem_bytes)}) "
                    f"while buffering events (~{_fmt_bytes(self._event_bytes)}). Use streaming '.parquet' or '.csv'."
                )
            self._chunks.append(tbl)

    def finalize(self, empty_schema: pa.Schema | None, grid_offsets: np.ndarray | None) -> None:
        schema = self._schema or empty_schema
        assert schema is not None
        full = pa.concat_tables(self._chunks) if self._chunks else schema.empty_table()
        self._chunks.clear()
        self._event_bytes = 0
        self.canonical_table = full
        df_entries = format_event_entries(full, self.spec.spatial_dims, sort_by="time")
        df_entries.to_csv(self._tmp_path, index=False, encoding="utf-8")
        publish_staged_outputs(((self._tmp_path, self.path),))
        self._finalized = True
        self._stage_lock.release()

    def close(self) -> None:
        self._chunks.clear()
        self._event_bytes = 0
        if not self._finalized:
            _cleanup_path(self._tmp_path)
        self._stage_lock.release()


class _CsvEntriesAdapter:
    def create_writer(self, path: Path, spec: OutputSpec, *, mem_bytes: int | None = None) -> _CsvEntriesWriter:
        return _CsvEntriesWriter(path, spec, mem_bytes=mem_bytes)

    def open(self, path: Path, *, events_in_memory: bool) -> tuple[xr.Dataset | None, EventCatalog | None, dict[str, Any], list[Any]]:
        return _CsvAdapter().open(path, events_in_memory=events_in_memory)
