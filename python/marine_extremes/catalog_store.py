"""Canonical event schema, column codecs, and the EventStore storage adapters."""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Callable, Iterator, Sequence
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc

from marine_extremes import geography
from marine_extremes.calendar import CalendarInfo, date_keys, format_date_column, keys_to_yyyymmdd, yyyymmdd_to_dates

# ---------------------------------------------------------------------------
# Single authoritative event schema & column codecs
# ---------------------------------------------------------------------------

BOOL_EVENT_COLS: frozenset[str] = frozenset({"truncated_start", "truncated_end", "near_lower_bound"})
DATE_EVENT_COLS: frozenset[str] = frozenset({"date_start", "date_peak", "date_end"})

# Canonical ordered non-spatial, non-date, non-event_type columns emitted by the Rust engine.
EVENT_FIXED_COLS: tuple[tuple[str, Any], ...] = (
    ("index_start", np.int32),
    ("index_peak", np.int32),
    ("index_end", np.int32),
    ("duration", np.int32),
    ("int_max", np.float64),
    ("int_mean", np.float64),
    ("int_std", np.float64),
    ("int_var", np.float64),
    ("int_cum", np.float64),
    ("int_max_rel_thresh", np.float64),
    ("int_mean_rel_thresh", np.float64),
    ("int_cum_rel_thresh", np.float64),
    ("rate_onset", np.float64),
    ("rate_decline", np.float64),
    ("category_max", np.int8),
    ("p_moderate", np.float64),
    ("p_strong", np.float64),
    ("p_severe", np.float64),
    ("p_extreme", np.float64),
    ("truncated_start", bool),
    ("truncated_end", bool),
    ("near_lower_bound", bool),
)

CSV_STANDARD_DTYPES: dict[str, Any] = {"pixel_idx": np.int64, **dict(EVENT_FIXED_COLS)}

#: Columns ``aggregate()`` needs; every other event column is skipped by the store pushdown.
AGGREGATE_EVENT_COLS: tuple[str, ...] = ("event_type", "duration", "date_start", "int_max")

#: Canonical event columns that spatial coordinates/index columns must never overwrite (G02).
RESERVED_EVENT_COLUMNS: frozenset[str] = frozenset(
    {"grid_offsets", "events", "pixel_idx", "event_type", *DATE_EVENT_COLS, *(name for name, _ in EVENT_FIXED_COLS)}
)

#: File-attribute name persisting the G02 spatial column mapping across catalog reopen.
SPATIAL_COLUMNS_ATTR = "_spatial_columns"

#: Pixels per block for CSR offset scans; keeps full-grid scratch arrays bounded.
_CSR_BLOCK_PIXELS = 1_048_576


def pack_spatial_columns(mapping: dict[str, tuple[str, str]] | None) -> str:
    """Serialize the G02 spatial column mapping into one JSON attribute value."""
    return json.dumps({str(k): [str(v[0]), str(v[1])] for k, v in (mapping or {}).items()}, sort_keys=True)


def unpack_spatial_columns(payload: Any) -> dict[str, tuple[str, str]]:
    """Parse a persisted G02 spatial column mapping (tolerating missing/foreign payloads)."""
    if not payload:
        return {}
    if isinstance(payload, (bytes, bytearray)):
        payload = payload.decode("utf-8")
    if isinstance(payload, str):
        try:
            payload = json.loads(payload)
        except ValueError:
            return {}
    if not isinstance(payload, dict):
        return {}
    out: dict[str, tuple[str, str]] = {}
    for key, value in payload.items():
        if isinstance(value, (list, tuple)) and len(value) == 2:
            out[str(key)] = (str(value[0]), str(value[1]))
    return out


def spatial_event_columns(spatial_dims: Sequence[str]) -> dict[str, tuple[str, str]]:
    """Map each spatial dim to ``(coordinate column, index column)`` without touching reserved names.

    ``pixel_idx`` and ``event_type`` (and every other canonical event column) always keep their
    canonical meaning; a colliding spatial name is reversibly renamed to ``coord_<dim>`` /
    ``coord_<dim>_idx`` and the mapping is exposed on the catalog.
    """
    dim_names = {str(d) for d in spatial_dims}
    used = set(RESERVED_EVENT_COLUMNS)
    mapping: dict[str, tuple[str, str]] = {}
    for dim in spatial_dims:
        name = str(dim)
        forbidden_coord = used | (dim_names - {name})
        coord_col, attempt = name, 0
        while coord_col in forbidden_coord:
            coord_col = f"coord_{name}" if attempt == 0 else f"coord_{name}_{attempt}"
            attempt += 1
        used.add(coord_col)
        forbidden_idx = used | dim_names
        idx_col, attempt = f"{name}_idx", 0
        while idx_col in forbidden_idx:
            idx_col = f"coord_{name}_idx" if attempt == 0 else f"coord_{name}_idx_{attempt}"
            attempt += 1
        used.add(idx_col)
        mapping[name] = (coord_col, idx_col)
    return mapping


def _attach_coord_roles(
    table: pa.Table, mapping: dict[str, tuple[str, str]], roles: dict[str, dict[str, str]] | None,
) -> pa.Table:
    """Persist CF coordinate roles as Arrow field metadata on the spatial coordinate columns."""
    if not roles or not mapping:
        return table
    by_column = {coord_col: dim for dim, (coord_col, _idx_col) in mapping.items() if dim in roles}
    if not by_column:
        return table
    fields = []
    changed = False
    for field in table.schema:
        dim = by_column.get(field.name)
        meta = geography.role_field_metadata(roles[dim]) if dim is not None else None
        if meta:
            fields.append(field.with_metadata({**(field.metadata or {}), **meta}))
            changed = True
        else:
            fields.append(field)
    if not changed:
        return table
    return pa.Table.from_arrays(table.columns, schema=pa.schema(fields, metadata=table.schema.metadata))


def _parquet_chunks_for_runs(
    path: Path, columns: Sequence[str] | None, runs: Sequence[tuple[int, int]], chunk_rows: int = 200_000,
) -> Iterator[tuple[int, pa.Table, int]]:
    """Read only the Parquet row groups intersecting ``runs``, projected to ``columns``.

    Yields ``(first_row_index, table, row_groups_read)`` in ascending row order.
    """
    import pyarrow.parquet as pq

    with pq.ParquetFile(path, buffer_size=1 << 20) as pf:
        names = list(pf.schema_arrow.names)
        cols = list(names) if columns is None else [c for c in columns if c in names]
        spans: list[tuple[int, int, int]] = []
        offset = 0
        for rg in range(pf.num_row_groups):
            rows = int(pf.metadata.row_group(rg).num_rows)
            spans.append((rg, offset, offset + rows))
            offset += rows
        sorted_runs = sorted((int(a), int(b)) for a, b in runs if int(b) > int(a))
        if not sorted_runs:
            return
        run_idx = 0
        n_runs = len(sorted_runs)
        for rg, begin, end in spans:
            while run_idx < n_runs and sorted_runs[run_idx][1] <= begin:
                run_idx += 1
            if run_idx >= n_runs:
                break
            if sorted_runs[run_idx][0] >= end:
                continue
            rg_flag = 1
            for batch in pf.iter_batches(row_groups=[rg], columns=cols, batch_size=chunk_rows):
                stop = begin + batch.num_rows
                while run_idx < n_runs and sorted_runs[run_idx][0] < stop:
                    lo, hi = sorted_runs[run_idx]
                    first = max(begin, lo)
                    last = min(stop, hi)
                    yield first, pa.Table.from_batches([batch.slice(first - begin, last - first)]), rg_flag
                    rg_flag = 0
                    if hi > stop:
                        break
                    run_idx += 1
                begin = stop
                if run_idx == n_runs or sorted_runs[run_idx][0] >= end:
                    break


def is_str_dtype(dt: Any) -> bool:
    """Return True for Unicode, byte-string, object, or NumPy 2 StringDType ('T') dtypes."""
    return np.dtype(dt).kind in ("U", "S", "O", "T")

def to_str_list(vals: Any) -> list[str]:
    """Decode arbitrary string/bytes/None sequence elements into plain Python UTF-8 strings."""
    out: list[str] = []
    for x in vals:
        if x is None:
            out.append("")
        elif isinstance(x, (bytes, bytearray)):
            out.append(x.decode("utf-8"))
        else:
            out.append(str(x))
    return out

def event_type_to_arrow_dict(codes: np.ndarray) -> pa.DictionaryArray:
    """Convert +1/-1 int8 event_type codes into the canonical DictionaryArray schema."""
    if codes.size > 0:
        return pa.DictionaryArray.from_arrays(
            pa.array((codes > 0).astype(np.int8, copy=False)),
            pa.array(["low", "high"]),
        )
    return pa.DictionaryArray.from_arrays(
        pa.array([], type=pa.int8()),
        pa.array(["low", "high"]),
    )

def encode_event_type_codes(col: Any) -> np.ndarray:
    """Convert Arrow/NumPy 'high'/'low' event_type column to +1/-1 int8 codes."""
    if len(col) == 0:
        return np.array([], dtype=np.int8)
    arr = col.to_numpy(zero_copy_only=False) if isinstance(col, (pa.Array, pa.ChunkedArray)) else np.asarray(col)
    return np.where(arr == "high", 1, -1).astype(np.int8)

def decode_event_column(
    name: str,
    arr: np.ndarray,
    *,
    calendar: str | None = None,
    date_resolution: str | None = None,
) -> Any:
    """Decode one persisted event column back into its canonical Arrow/NumPy representation."""
    if name == "event_type":
        return event_type_to_arrow_dict(np.asarray(arr, dtype=np.int8))
    if name in DATE_EVENT_COLS:
        return yyyymmdd_to_dates(arr, calendar=calendar, date_resolution=date_resolution)
    if name in BOOL_EVENT_COLS:
        return np.asarray(arr, dtype=bool)
    a = np.asarray(arr)
    if a.dtype.kind == "T":
        return pa.array(a.tolist(), type=pa.string())
    if a.dtype.kind == "S":
        return pa.array(to_str_list(a.tolist()), type=pa.string())
    if a.size == 0 and a.dtype.kind in ("U", "O"):
        return pa.array([], type=pa.string())
    return a

def _add_spatial_event_cols(
    cols: dict[str, Any],
    pixel_idx: np.ndarray,
    spatial_dims: tuple[str, ...],
    spatial_shape: tuple[int, ...],
    spatial_coords: dict[str, np.ndarray],
    columns: dict[str, tuple[str, str]] | None = None,
) -> None:
    """Unravel flat pixel indices into per-dimension integer indices and physical coordinate values."""
    if not spatial_shape:
        return
    n_ev = pixel_idx.shape[0]
    mapping = columns if columns is not None else spatial_event_columns(spatial_dims)
    unraveled = (
        np.unravel_index(pixel_idx, spatial_shape)
        if n_ev > 0
        else tuple(np.array([], dtype=np.int64) for _ in spatial_shape)
    )
    for dim, idx_arr in zip(spatial_dims, unraveled, strict=False):
        coord_col, idx_col = mapping[str(dim)]
        cols[idx_col] = idx_arr.astype(np.int32, copy=False)
        coord_vals = spatial_coords[dim]
        if is_str_dtype(coord_vals.dtype):
            vals = to_str_list(coord_vals[idx_arr]) if n_ev > 0 else []
            cols[coord_col] = pa.array(vals, type=pa.string())
        else:
            cols[coord_col] = coord_vals[idx_arr] if n_ev > 0 else np.array([], dtype=coord_vals.dtype)

def build_arrow_table_from_core(
    raw_events: dict[str, np.ndarray],
    cal: CalendarInfo,
    spatial_dims: tuple[str, ...],
    spatial_shape: tuple[int, ...],
    spatial_coords: dict[str, np.ndarray],
    pixel_offset_base: int = 0,
    float_dtype: np.dtype | type = np.float64,
    coord_roles: dict[str, dict[str, str]] | None = None,
) -> pa.Table:
    """Convert Rust SoA output dict into a richly typed PyArrow Table with coordinates and dates."""
    f_dt = np.dtype(float_dtype)
    pixel_idx = raw_events["pixel_idx"].astype(np.int64, copy=False) + int(pixel_offset_base)
    cols: dict[str, Any] = {
        "pixel_idx": pixel_idx,
        "event_type": event_type_to_arrow_dict(raw_events["event_type"]),
    }
    mapping = spatial_event_columns(spatial_dims)
    _add_spatial_event_cols(cols, pixel_idx, spatial_dims, spatial_shape, spatial_coords, columns=mapping)
    cols["date_start"] = format_date_column(cal.raw_time, raw_events["index_start"], cal.is_cftime)
    cols["date_peak"] = format_date_column(cal.raw_time, raw_events["index_peak"], cal.is_cftime)
    cols["date_end"] = format_date_column(cal.raw_time, raw_events["index_end"], cal.is_cftime)
    for name, col_dt in EVENT_FIXED_COLS:
        arr = raw_events[name]
        if col_dt is np.float64 and f_dt != np.float64:
            arr = arr.astype(f_dt, copy=False)
        cols[name] = arr
    return _attach_coord_roles(pa.table(cols), mapping, coord_roles)

def _fmt_lat(v: float) -> str:
    if not np.isfinite(v):
        return ""
    v = 0.0 if abs(v) < 1e-12 else float(v)
    return f"{abs(v):g}\u00b0{'N' if v >= 0.0 else 'S'}"

def _fmt_lon(v: float) -> str:
    if not np.isfinite(v):
        return ""
    w = ((float(v) + 180.0) % 360.0) - 180.0
    if abs(w + 180.0) < 1e-12:
        w = 180.0
    w = 0.0 if abs(w) < 1e-12 else w
    return f"{abs(w):g}\u00b0{'E' if w >= 0.0 else 'W'}"

def format_event_entries(
    table: pa.Table,
    spatial_dims: tuple[str, ...],
    *,
    sort_by: str = "time",
    spatial_columns: dict[str, tuple[str, str]] | None = None,
) -> pd.DataFrame:
    """Format an Arrow event table as chronological human-readable entries (e.g. '20010101-20010106', '5°N, 170°W')."""
    if sort_by not in ("time", "pixel"):
        raise ValueError(f"sort_by must be 'time' or 'pixel', got {sort_by!r}")
    df = table.to_pandas()
    mapping = spatial_columns if spatial_columns is not None else spatial_event_columns(spatial_dims)
    coord_col = {d: mapping[str(d)][0] for d in spatial_dims}

    def _numeric_coord(dim: str) -> bool:
        col = coord_col[dim]
        return col in df.columns and pd.api.types.is_numeric_dtype(df[col].dtype)

    lat_dim = next((d for d in spatial_dims if geography.is_latitude_name(d) and _numeric_coord(d)), None)
    lon_dim = next((d for d in spatial_dims if geography.is_longitude_name(d) and _numeric_coord(d)), None)
    has_loc = lat_dim is not None or lon_dim is not None

    n = len(df)
    has_peak = "date_peak" in df.columns
    if n > 0:
        d_start = date_keys(df["date_start"])
        d_end = date_keys(df["date_end"])
        d_peak = date_keys(df["date_peak"]) if has_peak else None
        if sort_by == "time":
            pix = df["pixel_idx"].to_numpy(dtype=np.int64) if "pixel_idx" in df.columns else np.arange(n, dtype=np.int64)
            order = np.lexsort((pix, d_end, d_start))
            df = df.iloc[order].reset_index(drop=True)
            d_start, d_end = d_start[order], d_end[order]
            if d_peak is not None:
                d_peak = d_peak[order]
        d_start = keys_to_yyyymmdd(d_start).astype(np.int64)
        d_end = keys_to_yyyymmdd(d_end).astype(np.int64)
        if d_peak is not None:
            d_peak = keys_to_yyyymmdd(d_peak).astype(np.int64)
        periods = [
            f"{s:09d}/{e:09d}" if e < 0 else f"{s:09d}/{e:08d}" if s < 0 else f"{s:08d}-{e:08d}"
            for s, e in zip(d_start.tolist(), d_end.tolist(), strict=False)
        ]
    else:
        d_start = np.array([], dtype=np.int64)
        d_end = np.array([], dtype=np.int64)
        d_peak = np.array([], dtype=np.int64) if has_peak else None
        periods = []

    out: dict[str, Any] = {
        "event_type": df["event_type"].astype(str).tolist() if n > 0 else pd.Series([], dtype="string"),
        "period": periods,
    }
    if has_loc:
        if lat_dim is not None and lon_dim is not None:
            lats = df[coord_col[lat_dim]].to_numpy(dtype=np.float64, copy=False) if n > 0 else ()
            lons = df[coord_col[lon_dim]].to_numpy(dtype=np.float64, copy=False) if n > 0 else ()
            out["location"] = [f"{_fmt_lat(la)}, {_fmt_lon(lo)}" for la, lo in zip(lats, lons, strict=False)]
        elif lat_dim is not None:
            out["location"] = [_fmt_lat(la) for la in (df[coord_col[lat_dim]].to_numpy(dtype=np.float64, copy=False) if n > 0 else ())]
        else:
            assert lon_dim is not None
            out["location"] = [_fmt_lon(lo) for lo in (df[coord_col[lon_dim]].to_numpy(dtype=np.float64, copy=False) if n > 0 else ())]

    out["date_start"] = d_start
    out["date_end"] = d_end
    if d_peak is not None:
        out["date_peak"] = d_peak
    for d in spatial_dims:
        col = coord_col[d]
        if col in df.columns:
            out[col] = df[col].to_numpy()
    for col in ("duration", "int_max", "int_mean", "int_cum", "category_max"):
        if col in df.columns:
            out[col] = df[col].to_numpy()
    return pd.DataFrame(out)

def empty_event_table(
    cal: CalendarInfo,
    spatial_dims: tuple[str, ...],
    spatial_shape: tuple[int, ...],
    spatial_coords: dict[str, np.ndarray],
    float_dtype: np.dtype | type = np.float64,
) -> pa.Table:
    """Synthesize a zero-row event table with the exact canonical schema."""
    empty_idx = np.array([], dtype=np.int32)
    raw: dict[str, np.ndarray] = {
        "pixel_idx": np.array([], dtype=np.int64),
        "event_type": np.array([], dtype=np.int8),
        **{name: (empty_idx if dt is np.int32 else np.array([], dtype=dt)) for name, dt in EVENT_FIXED_COLS},
    }
    return build_arrow_table_from_core(
        raw, cal, spatial_dims, spatial_shape, spatial_coords, float_dtype=float_dtype
    )

# ---------------------------------------------------------------------------
# EventStore seam: two concrete adapters (in-memory Arrow vs disk-backed)
# ---------------------------------------------------------------------------

class EventStore(Protocol):
    """Internal storage seam behind EventCatalog."""

    @property
    def is_disk_backed(self) -> bool: ...

    @property
    def storage_label(self) -> str: ...

    @property
    def calendar(self) -> str | None: ...

    @property
    def date_resolution(self) -> str | None: ...

    def slice_rows(self, start: int, stop: int) -> pa.Table: ...

    def to_arrow(self) -> pa.Table: ...

    def iter_chunks(
        self, n_rows: int, chunk_rows: int = 200_000, columns: Sequence[str] | None = None,
    ) -> Iterator[pa.Table]: ...

class _BaseEventStore:
    """Shared calendar metadata and chunk iteration for EventStore adapters."""

    def __init__(self, *, calendar: str | None = None, date_resolution: str | None = None) -> None:
        self._calendar, self._date_resolution = calendar, date_resolution

    @property
    def calendar(self) -> str | None:
        return self._calendar

    @property
    def date_resolution(self) -> str | None:
        return self._date_resolution

    def slice_rows(self, start: int, stop: int) -> pa.Table:
        raise NotImplementedError

    def iter_chunks(
        self, n_rows: int, chunk_rows: int = 200_000, columns: Sequence[str] | None = None,
    ) -> Iterator[pa.Table]:
        if chunk_rows < 1:
            raise ValueError(f"chunk_rows must be >= 1, got {chunk_rows}")
        if n_rows <= 0:
            yield self._project(self.slice_rows(0, 0), columns)
            return
        for s0 in range(0, n_rows, chunk_rows):
            yield self._project(self.slice_rows(s0, min(s0 + chunk_rows, n_rows)), columns)

    @staticmethod
    def _project(table: pa.Table, columns: Sequence[str] | None) -> pa.Table:
        if columns is None:
            return table
        wanted = [c for c in columns if c in table.column_names]
        return table.select(wanted) if wanted != table.column_names else table

class MemoryEventStore(_BaseEventStore):
    """In-memory Arrow-table adapter for EventStore."""

    def __init__(self, table: pa.Table, *, calendar: str | None = None, date_resolution: str | None = None) -> None:
        super().__init__(calendar=calendar, date_resolution=date_resolution)
        self._table = table

    @property
    def is_disk_backed(self) -> bool:
        return False

    @property
    def storage_label(self) -> str:
        return "in-memory"

    def slice_rows(self, start: int, stop: int) -> pa.Table:
        length = stop - start
        if length <= 0:
            return self._table.slice(0, 0)
        return self._table.slice(start, length)

    def to_arrow(self) -> pa.Table:
        return self._table

    def iter_chunks(
        self, n_rows: int, chunk_rows: int = 200_000, columns: Sequence[str] | None = None,
    ) -> Iterator[pa.Table]:
        return super().iter_chunks(self._table.num_rows, chunk_rows=chunk_rows, columns=columns)

SUMMARY_EVENT_COLS: tuple[str, ...] = ("event_type", "category_max", "date_start", "duration", "int_max")

class EventSummaryAccumulator:
    """Online O(1)-memory accumulator matching ``EventCatalog.summary()`` schema exactly."""

    def __init__(self) -> None:
        self.n_events: int = 0
        self.by_type: Counter[str] = Counter()
        self.by_cat: Counter[int] = Counter()
        self.by_year: Counter[int] = Counter()
        self.dur_min: int | None = None
        self.dur_max: int | None = None
        self.dur_sum: int = 0
        self.max_abs_int: float | None = None

    def update_from_rust_summary(
        self, tile_summary: dict[str, Any], *, raw_events: dict[str, np.ndarray] | None = None,
        cal_det: CalendarInfo | None = None, float_dtype: np.dtype | type = np.float64,
    ) -> None:
        """O(1) merge of per-tile summary stats accumulated inline inside Rust `pack_events`."""
        n = int(tile_summary["n_events"])
        if n == 0:
            return
        self.n_events += n
        n_high = int(tile_summary["n_high"])
        n_low = int(tile_summary["n_low"])
        if n_high > 0:
            self.by_type["high"] += n_high
        if n_low > 0:
            self.by_type["low"] += n_low

        for k, v in tile_summary["by_category_max"].items():
            cnt = int(v)
            if cnt > 0:
                self.by_cat[int(k)] += cnt

        by_year = tile_summary.get("by_start_year")
        if by_year is not None:
            for k, v in by_year.items():
                cnt = int(v)
                if cnt > 0:
                    self.by_year[int(k)] += cnt
        elif raw_events is not None and cal_det is not None:
            yrs = cal_det.years[raw_events["index_start"]]
            y_vals, y_cnts = np.unique(yrs, return_counts=True)
            self.by_year.update({int(k): int(v) for k, v in zip(y_vals.tolist(), y_cnts.tolist(), strict=False)})

        d_min = tile_summary["dur_min"]
        d_max = tile_summary["dur_max"]
        if d_min is not None:
            d_min_i = int(d_min)
            self.dur_min = d_min_i if self.dur_min is None else min(self.dur_min, d_min_i)
        if d_max is not None:
            d_max_i = int(d_max)
            self.dur_max = d_max_i if self.dur_max is None else max(self.dur_max, d_max_i)
        self.dur_sum += int(tile_summary["dur_sum"])

        f_dt = np.dtype(float_dtype)
        max_key = "max_abs_intensity_f32" if f_dt == np.float32 else "max_abs_intensity"
        abs_i = tile_summary.get(max_key)
        if abs_i is not None:
            abs_f = float(abs_i)
            self.max_abs_int = abs_f if self.max_abs_int is None else max(self.max_abs_int, abs_f)

    def update_arrow(self, tbl: pa.Table) -> None:
        n = tbl.num_rows
        if n == 0:
            return
        self.n_events += n

        vc = pc.value_counts(tbl["event_type"])
        for entry in vc.to_pylist():
            val = entry["values"]
            cnt = int(entry["counts"])
            if val is not None and cnt > 0:
                self.by_type[str(val)] += cnt

        cats = tbl["category_max"].to_numpy(zero_copy_only=False)
        c_vals, c_cnts = np.unique(cats, return_counts=True)
        self.by_cat.update({int(k): int(v) for k, v in zip(c_vals.tolist(), c_cnts.tolist(), strict=False)})

        dcol = tbl["date_start"]
        if pa.types.is_timestamp(dcol.type) or pa.types.is_date(dcol.type):
            yrs = pc.year(dcol).to_numpy(zero_copy_only=False)
        else:
            yrs = date_keys(dcol.to_pandas()) // 10000
        y_vals, y_cnts = np.unique(yrs, return_counts=True)
        self.by_year.update({int(k): int(v) for k, v in zip(y_vals.tolist(), y_cnts.tolist(), strict=False)})

        durs = tbl["duration"].to_numpy(zero_copy_only=False)
        d_min = int(np.min(durs))
        d_max = int(np.max(durs))
        self.dur_min = d_min if self.dur_min is None else min(self.dur_min, d_min)
        self.dur_max = d_max if self.dur_max is None else max(self.dur_max, d_max)
        self.dur_sum += int(np.sum(durs, dtype=np.int64))

        abs_vals = np.abs(tbl["int_max"].to_numpy(zero_copy_only=False).astype(np.float64, copy=False))
        fin = abs_vals[np.isfinite(abs_vals)]
        if fin.size > 0:
            abs_i = float(np.max(fin))
            self.max_abs_int = abs_i if self.max_abs_int is None else max(self.max_abs_int, abs_i)

    def finalize(self, grid_offsets: np.ndarray, spatial_dims: tuple[str, ...], spatial_shape: tuple[int, ...]) -> dict[str, Any]:
        arr = np.asarray(grid_offsets, dtype=np.int64)
        n_pixels = max(0, int(arr.size - 1))
        n_total = int(arr[-1]) if arr.size else 0
        nonzero = 0
        max_per_px = 0
        block = 1_048_576
        for start in range(0, n_pixels, block):
            stop = min(n_pixels, start + block)
            diff = arr[start + 1 : stop + 1] - arr[start:stop]
            nonzero += int(np.count_nonzero(diff))
            if diff.size:
                bmax = int(np.max(diff))
                if bmax > max_per_px:
                    max_per_px = bmax
        return {
            "n_events": n_total,
            "spatial_dims": list(spatial_dims),
            "spatial_shape": list(spatial_shape),
            "spatial_counts": {
                "n_pixels": n_pixels,
                "pixels_with_events": nonzero,
                "max_events_per_pixel": max_per_px,
                "mean_events_per_pixel": (n_total / n_pixels) if n_pixels else 0.0,
            },
            "by_event_type": dict(self.by_type),
            "by_category_max": {str(k): int(self.by_cat[k]) for k in sorted(self.by_cat)},
            "by_start_year": {str(k): int(self.by_year[k]) for k in sorted(self.by_year)},
            "duration": {
                "min": self.dur_min,
                "mean": (self.dur_sum / n_total) if n_total > 0 else None,
                "max": self.dur_max,
            },
            "max_abs_intensity": self.max_abs_int,
        }

class DiskEventStore(_BaseEventStore):
    """Disk-backed lazy-slicing adapter for EventStore (zero dependency on format internals)."""

    def __init__(
        self, path: Path, *, slice_fn: Callable[[int, int], pa.Table], read_all_fn: Callable[[], pa.Table],
        iter_columns_fn: Callable[[Sequence[str], int], Iterator[pa.Table]] | None = None,
        calendar: str | None = None, date_resolution: str | None = None, num_rows: int | None = None,
    ) -> None:
        super().__init__(calendar=calendar, date_resolution=date_resolution)
        self._path = Path(path)
        self._slice_fn = slice_fn
        self._read_all_fn = read_all_fn
        self._iter_columns_fn = iter_columns_fn
        self._num_rows = int(num_rows) if num_rows is not None else None

    @property
    def num_rows(self) -> int | None:
        return self._num_rows

    @property
    def is_disk_backed(self) -> bool:
        return True

    @property
    def storage_label(self) -> str:
        return f"disk:{self._path}"

    def slice_rows(self, start: int, stop: int) -> pa.Table:
        if stop <= start:
            return self._slice_fn(0, 0)
        return self._slice_fn(start, stop)

    def to_arrow(self) -> pa.Table:
        return self._read_all_fn()

    def iter_chunks(
        self, n_rows: int, chunk_rows: int = 200_000, columns: Sequence[str] | None = None,
    ) -> Iterator[pa.Table]:
        if self._iter_columns_fn is not None and self._num_rows in (None, n_rows) and chunk_rows > 0:
            names = self.slice_rows(0, 0).column_names
            wanted = list(columns) if columns is not None else list(names)
            if all(c in names for c in wanted):
                # Column projection + batch/row-group filtering pushed down to the file reader.
                return self._iter_columns_fn(wanted, chunk_rows)
        return super().iter_chunks(n_rows, chunk_rows=chunk_rows, columns=columns)
