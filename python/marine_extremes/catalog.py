"""Canonical event schema, EventStore seam, and CSR grid-indexed EventCatalog."""

from __future__ import annotations

import copy
from collections import Counter
from collections.abc import Callable, Iterator, Sequence
from pathlib import Path
from typing import Any, Literal, Protocol

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import xarray as xr

from marine_extremes import geography
from marine_extremes.calendar import CalendarInfo, dates_to_yyyymmdd, format_date_column, yyyymmdd_to_dates
from marine_extremes.cf import LAT_DIM_NAMES, LON_DIM_NAMES
from marine_extremes.compat import _normalize_event_mode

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
) -> None:
    """Unravel flat pixel indices into per-dimension integer indices and physical coordinate values."""
    if not spatial_shape:
        return
    n_ev = pixel_idx.shape[0]
    unraveled = (
        np.unravel_index(pixel_idx, spatial_shape)
        if n_ev > 0
        else tuple(np.array([], dtype=np.int64) for _ in spatial_shape)
    )
    for dim, idx_arr in zip(spatial_dims, unraveled, strict=False):
        cols[f"{dim}_idx"] = idx_arr.astype(np.int32, copy=False)
        coord_vals = spatial_coords[dim]
        if is_str_dtype(coord_vals.dtype):
            vals = to_str_list(coord_vals[idx_arr]) if n_ev > 0 else []
            cols[dim] = pa.array(vals, type=pa.string())
        else:
            cols[dim] = coord_vals[idx_arr] if n_ev > 0 else np.array([], dtype=coord_vals.dtype)


def build_arrow_table_from_core(
    raw_events: dict[str, np.ndarray],
    cal: CalendarInfo,
    spatial_dims: tuple[str, ...],
    spatial_shape: tuple[int, ...],
    spatial_coords: dict[str, np.ndarray],
    pixel_offset_base: int = 0,
    float_dtype: np.dtype | type = np.float64,
) -> pa.Table:
    """Convert Rust SoA output dict into a richly typed PyArrow Table with coordinates and dates."""
    f_dt = np.dtype(float_dtype)
    pixel_idx = raw_events["pixel_idx"].astype(np.int64, copy=False) + int(pixel_offset_base)
    cols: dict[str, Any] = {
        "pixel_idx": pixel_idx,
        "event_type": event_type_to_arrow_dict(raw_events["event_type"]),
    }
    _add_spatial_event_cols(cols, pixel_idx, spatial_dims, spatial_shape, spatial_coords)
    cols["date_start"] = format_date_column(cal.raw_time, raw_events["index_start"], cal.is_cftime)
    cols["date_peak"] = format_date_column(cal.raw_time, raw_events["index_peak"], cal.is_cftime)
    cols["date_end"] = format_date_column(cal.raw_time, raw_events["index_end"], cal.is_cftime)
    for name, col_dt in EVENT_FIXED_COLS:
        arr = raw_events[name]
        if col_dt is np.float64 and f_dt != np.float64:
            arr = arr.astype(f_dt, copy=False)
        cols[name] = arr
    return pa.table(cols)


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
) -> pd.DataFrame:
    """Format an Arrow event table as chronological human-readable entries (e.g. '20010101-20010106', '5°N, 170°W')."""
    if sort_by not in ("time", "pixel"):
        raise ValueError(f"sort_by must be 'time' or 'pixel', got {sort_by!r}")
    df = table.to_pandas()
    lat_dim = next(
        (d for d in spatial_dims if d.lower() in LAT_DIM_NAMES and d in df.columns and pd.api.types.is_numeric_dtype(df[d].dtype)),
        None,
    )
    lon_dim = next(
        (d for d in spatial_dims if d.lower() in LON_DIM_NAMES and d in df.columns and pd.api.types.is_numeric_dtype(df[d].dtype)),
        None,
    )
    has_loc = lat_dim is not None or lon_dim is not None

    n = len(df)
    has_peak = "date_peak" in df.columns
    if n > 0:
        d_start = dates_to_yyyymmdd(df["date_start"]).astype(np.int64)
        d_end = dates_to_yyyymmdd(df["date_end"]).astype(np.int64)
        d_peak = dates_to_yyyymmdd(df["date_peak"]).astype(np.int64) if has_peak else None
        if sort_by == "time":
            pix = df["pixel_idx"].to_numpy(dtype=np.int64) if "pixel_idx" in df.columns else np.arange(n, dtype=np.int64)
            order = np.lexsort((pix, d_end, d_start))
            df = df.iloc[order].reset_index(drop=True)
            d_start, d_end = d_start[order], d_end[order]
            if d_peak is not None:
                d_peak = d_peak[order]
        periods = [f"{s:08d}-{e:08d}" for s, e in zip(d_start.tolist(), d_end.tolist(), strict=False)]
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
            lats = df[lat_dim].to_numpy(dtype=np.float64, copy=False) if n > 0 else ()
            lons = df[lon_dim].to_numpy(dtype=np.float64, copy=False) if n > 0 else ()
            out["location"] = [f"{_fmt_lat(la)}, {_fmt_lon(lo)}" for la, lo in zip(lats, lons, strict=False)]
        elif lat_dim is not None:
            out["location"] = [_fmt_lat(la) for la in (df[lat_dim].to_numpy(dtype=np.float64, copy=False) if n > 0 else ())]
        else:
            assert lon_dim is not None
            out["location"] = [_fmt_lon(lo) for lo in (df[lon_dim].to_numpy(dtype=np.float64, copy=False) if n > 0 else ())]

    out["date_start"] = d_start
    out["date_end"] = d_end
    if d_peak is not None:
        out["date_peak"] = d_peak
    for d in spatial_dims:
        if d in df.columns:
            out[d] = df[d].to_numpy()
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

    def iter_chunks(self, n_rows: int, chunk_rows: int = 200_000) -> Iterator[pa.Table]: ...


class MemoryEventStore:
    """In-memory Arrow-table adapter for EventStore."""

    def __init__(
        self,
        table: pa.Table,
        *,
        calendar: str | None = None,
        date_resolution: str | None = None,
    ) -> None:
        self._table = table
        self._calendar = calendar
        self._date_resolution = date_resolution

    @property
    def is_disk_backed(self) -> bool:
        return False

    @property
    def storage_label(self) -> str:
        return "in-memory"

    @property
    def calendar(self) -> str | None:
        return self._calendar

    @property
    def date_resolution(self) -> str | None:
        return self._date_resolution

    def slice_rows(self, start: int, stop: int) -> pa.Table:
        length = stop - start
        if length <= 0:
            return self._table.slice(0, 0)
        return self._table.slice(start, length)

    def to_arrow(self) -> pa.Table:
        return self._table

    def iter_chunks(self, n_rows: int, chunk_rows: int = 200_000) -> Iterator[pa.Table]:
        if chunk_rows < 1:
            raise ValueError(f"chunk_rows must be >= 1, got {chunk_rows}")
        total = self._table.num_rows
        if total <= 0:
            yield self._table.slice(0, 0)
            return
        for s0 in range(0, total, chunk_rows):
            yield self._table.slice(s0, min(chunk_rows, total - s0))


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
        self,
        tile_summary: dict[str, Any],
        *,
        raw_events: dict[str, np.ndarray] | None = None,
        cal_det: CalendarInfo | None = None,
        float_dtype: np.dtype | type = np.float64,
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
            yrs = dates_to_yyyymmdd(dcol.to_pandas()) // 10000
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

    def finalize(
        self,
        grid_offsets: np.ndarray,
        spatial_dims: tuple[str, ...],
        spatial_shape: tuple[int, ...],
    ) -> dict[str, Any]:
        counts = np.diff(grid_offsets)
        n_total = int(grid_offsets[-1])
        return {
            "n_events": n_total,
            "spatial_dims": list(spatial_dims),
            "spatial_shape": list(spatial_shape),
            "spatial_counts": {
                "n_pixels": int(counts.size),
                "pixels_with_events": int(np.count_nonzero(counts)),
                "max_events_per_pixel": int(np.max(counts)) if counts.size else 0,
                "mean_events_per_pixel": float(np.mean(counts)) if counts.size else 0.0,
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


class DiskEventStore:
    """Disk-backed lazy-slicing adapter for EventStore (zero dependency on format internals)."""

    def __init__(
        self,
        path: Path,
        *,
        slice_fn: Callable[[int, int], pa.Table],
        read_all_fn: Callable[[], pa.Table],
        iter_columns_fn: Callable[[Sequence[str], int], Iterator[pa.Table]] | None = None,
        calendar: str | None = None,
        date_resolution: str | None = None,
        num_rows: int | None = None,
    ) -> None:
        self._path = Path(path)
        self._slice_fn = slice_fn
        self._read_all_fn = read_all_fn
        self._iter_columns_fn = iter_columns_fn
        self._calendar = calendar
        self._date_resolution = date_resolution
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

    @property
    def calendar(self) -> str | None:
        return self._calendar

    @property
    def date_resolution(self) -> str | None:
        return self._date_resolution

    def slice_rows(self, start: int, stop: int) -> pa.Table:
        if stop <= start:
            return self._slice_fn(0, 0)
        return self._slice_fn(start, stop)

    def to_arrow(self) -> pa.Table:
        return self._read_all_fn()

    def iter_chunks(self, n_rows: int, chunk_rows: int = 200_000) -> Iterator[pa.Table]:
        if chunk_rows < 1:
            raise ValueError(f"chunk_rows must be >= 1, got {chunk_rows}")
        if n_rows <= 0:
            yield self._slice_fn(0, 0)
            return
        for s0 in range(0, n_rows, chunk_rows):
            yield self._slice_fn(s0, min(s0 + chunk_rows, n_rows))


# ---------------------------------------------------------------------------
# Deep CSR-indexed EventCatalog
# ---------------------------------------------------------------------------


def _validate_csr_offsets_structure(grid_offsets: np.ndarray, n_pixels: int) -> np.ndarray:
    """Validate CSR offset shape and ordering without inspecting event rows."""
    offsets = np.asarray(grid_offsets)
    if offsets.ndim != 1:
        raise ValueError(f"grid_offsets must be a 1D array; got a {offsets.ndim}D array")
    if offsets.dtype.kind not in ("i", "u"):
        raise ValueError(f"grid_offsets must contain integers; got dtype {offsets.dtype}")
    if offsets.dtype.kind == "u":
        int64_max = np.iinfo(np.int64).max
        overflow = np.flatnonzero(offsets > int64_max)
        if overflow.size:
            index = int(overflow[0])
            raise ValueError(
                f"grid_offsets contains unsigned value {int(offsets[index])} at index {index} exceeding int64 max"
            )
    expected_len = n_pixels + 1
    if len(offsets) != expected_len:
        raise ValueError(f"grid_offsets must have length {expected_len} (n_pixels + 1); got {len(offsets)}")
    if int(offsets[0]) != 0:
        raise ValueError(f"grid_offsets must start at 0; got {int(offsets[0])}")
    negative = np.flatnonzero(offsets < 0)
    if negative.size:
        index = int(negative[0])
        raise ValueError(f"grid_offsets must be non-negative; got {int(offsets[index])} at index {index}")
    decreasing = np.flatnonzero(offsets[1:] < offsets[:-1])
    if decreasing.size:
        index = int(decreasing[0])
        raise ValueError(
            "grid_offsets must be monotonically non-decreasing; "
            f"offset at index {index + 1} ({int(offsets[index + 1])}) is smaller than "
            f"the previous offset ({int(offsets[index])})"
        )
    return offsets.astype(np.int64, copy=False)


def validate_csr_offsets(grid_offsets: np.ndarray, n_pixels: int, n_events: int) -> np.ndarray:
    """Validate all CSR axioms at a public or shard trust boundary."""
    offsets = _validate_csr_offsets_structure(grid_offsets, n_pixels)
    if int(offsets[-1]) != n_events:
        raise ValueError(f"grid_offsets final offset {int(offsets[-1])} does not match event count {n_events}")
    return offsets


def _validate_disk_event_count(store: EventStore, n_events: int) -> None:
    """Prove the terminal CSR count with a bounded read of at most two rows."""
    probe = store.slice_rows(max(0, n_events - 1), n_events + 1)
    expected_rows = int(n_events > 0)
    if probe.num_rows != expected_rows:
        raise ValueError(
            f"grid_offsets final offset {n_events} does not match {store.storage_label} event row count "
            f"(bounded probe returned {probe.num_rows} rows; expected {expected_rows})"
        )


def _filter_events_df(
    df: pd.DataFrame,
    *,
    event_type_norm: str | None,
    min_duration: int | None,
    min_category: int | None,
    start_key: int | None = None,
    end_key: int | None = None,
    exclude_truncated: bool = False,
    exclude_near_lower_bound: bool = False,
) -> pd.DataFrame:
    mask = np.ones(len(df), dtype=bool)
    if event_type_norm is not None:
        mask &= df["event_type"].astype(str).to_numpy() == event_type_norm
    if min_duration is not None:
        mask &= df["duration"].to_numpy() >= min_duration
    if min_category is not None:
        mask &= df["category_max"].to_numpy() >= min_category
    if start_key is not None or end_key is not None:
        keys = dates_to_yyyymmdd(df["date_start"])
        if start_key is not None:
            mask &= keys >= start_key
        if end_key is not None:
            mask &= keys <= end_key
    if exclude_truncated:
        if "truncated_start" not in df.columns or "truncated_end" not in df.columns:
            raise KeyError(
                "Catalog does not contain truncated_start/truncated_end columns "
                "(not stored by the MATLAB detectc cell layout)."
            )
        mask &= ~(df["truncated_start"] | df["truncated_end"]).to_numpy()
    if exclude_near_lower_bound:
        if "near_lower_bound" not in df.columns:
            raise KeyError(
                "Catalog does not contain near_lower_bound column "
                "(not stored by the MATLAB detectc cell layout)."
            )
        mask &= ~df["near_lower_bound"].to_numpy()
    return df.loc[mask]


class EventCatalog:
    """Grid-indexed columnar catalog of detected marine extreme events.

    Backed by an ``EventStore`` (either in-memory Arrow or lazy single-file disk storage)
    sorted by flattened spatial pixel index, paired with an ``int64`` CSR offset array
    ``grid_offsets`` of length ``n_pixels + 1``.
    """

    def __init__(
        self,
        table: pa.Table | None,
        grid_offsets: np.ndarray,
        spatial_dims: tuple[str, ...],
        spatial_shape: tuple[int, ...],
        spatial_coords: dict[str, np.ndarray],
        *,
        store: EventStore | None = None,
        calendar: str | None = None,
        date_resolution: str | None = None,
        cached_summary: dict[str, Any] | None = None,
    ) -> None:
        if store is not None:
            self._store: EventStore = store
        elif table is not None:
            self._store = MemoryEventStore(table, calendar=calendar, date_resolution=date_resolution)
        else:
            raise ValueError("EventCatalog requires either `table` or `store`.")

        self.geographic_coords: dict[str, xr.Variable] = {}
        self.spatial_dims = tuple(spatial_dims)
        self.spatial_shape = tuple(spatial_shape)
        self.spatial_coords = {k: np.asarray(v) for k, v in spatial_coords.items()}
        self._cached_summary: dict[str, Any] | None = copy.deepcopy(cached_summary) if cached_summary is not None else None

        expected_pixels = int(np.prod(self.spatial_shape)) if self.spatial_shape else 1
        if self._store.is_disk_backed:
            known_rows = getattr(self._store, "num_rows", None)
            if known_rows is not None:
                offsets = validate_csr_offsets(grid_offsets, expected_pixels, int(known_rows))
            else:
                offsets = _validate_csr_offsets_structure(grid_offsets, expected_pixels)
                _validate_disk_event_count(self._store, int(offsets[-1]))
        else:
            offsets = validate_csr_offsets(grid_offsets, expected_pixels, self._store.to_arrow().num_rows)
        self.grid_offsets = offsets.astype(np.int64, copy=False)

    @property
    def n_pixels(self) -> int:
        return int(self.grid_offsets.shape[0] - 1)

    @property
    def is_disk_backed(self) -> bool:
        return self._store.is_disk_backed

    def __len__(self) -> int:
        return int(self.grid_offsets[-1])

    def __repr__(self) -> str:
        shape_str = (
            ", ".join(f"{d}={n}" for d, n in zip(self.spatial_dims, self.spatial_shape, strict=False))
            if self.spatial_dims
            else "1D"
        )
        return f"EventCatalog(n_events={len(self):,}, grid=({shape_str}), storage={self._store.storage_label})"

    def iter_chunks(self, chunk_rows: int = 200_000) -> Iterator[pa.Table]:
        """Yield Arrow table chunks without loading disk-backed catalogs fully into memory."""
        return self._store.iter_chunks(len(self), chunk_rows=chunk_rows)

    def _slice_rows(self, start: int, stop: int) -> pd.DataFrame:
        return self._store.slice_rows(start, stop).to_pandas()

    def isel(self, **indexers: int) -> pd.DataFrame:
        """O(1) event lookup for a single grid cell by integer indices via CSR grid_offsets."""
        if not self.spatial_dims:
            if indexers:
                raise ValueError(f"1D catalog takes no spatial indexers, got {list(indexers)}")
            return self._slice_rows(int(self.grid_offsets[0]), int(self.grid_offsets[1]))

        missing = [d for d in self.spatial_dims if d not in indexers]
        extra = [d for d in indexers if d not in self.spatial_dims]
        if missing or extra:
            raise KeyError(
                f"Expected indexers for exact spatial dims {self.spatial_dims}; "
                f"missing={missing}, unexpected={extra}"
            )
        idx_tuple = []
        for dim, size in zip(self.spatial_dims, self.spatial_shape, strict=False):
            i = int(indexers[dim])
            if i < 0:
                i += size
            if i < 0 or i >= size:
                raise IndexError(f"Index {indexers[dim]} out of bounds for dim '{dim}' (size {size})")
            idx_tuple.append(i)
        flat = int(np.ravel_multi_index(tuple(idx_tuple), self.spatial_shape))
        return self._slice_rows(int(self.grid_offsets[flat]), int(self.grid_offsets[flat + 1]))

    def sel(self, method: str = "nearest", **coords: Any) -> pd.DataFrame:
        """Look up a cell by dimension coordinates or spherical auxiliary lat/lon."""
        if not self.spatial_dims:
            if coords:
                raise ValueError(f"1D catalog takes no coordinate selectors, got {list(coords)}")
            return self.isel()
        if method not in ("nearest", "exact"):
            raise ValueError("method must be 'nearest' or 'exact'")

        indexers: dict[str, int] = {}
        if self.geographic_coords and {"lat", "lon"} <= coords.keys():
            axes = self.geographic_coords["lat"].dims
            if set(axes).intersection(coords) - {"lat", "lon"}:
                raise KeyError("Choose geographic coordinates or horizontal dimension coordinates.")
            cell = geography.locate(self.geographic_coords, float(coords.pop("lat")), float(coords.pop("lon")), method)
            indexers.update(zip(axes, cell, strict=True))
        missing = [d for d in self.spatial_dims if d not in coords and d not in indexers]
        extra = [d for d in coords if d not in self.spatial_dims]
        if missing or extra:
            raise KeyError(
                f"Expected coordinates for exact spatial dims {self.spatial_dims}; "
                f"missing={missing}, unexpected={extra}"
            )
        for dim, target in coords.items():
            arr = self.spatial_coords[dim]
            is_str_coord = is_str_dtype(arr.dtype)
            if method == "exact" or is_str_coord:
                if is_str_coord:
                    target_s = target.decode("utf-8") if isinstance(target, (bytes, bytearray)) else str(target)
                    matches = np.flatnonzero(
                        [
                            x is not None
                            and (x.decode("utf-8") if isinstance(x, (bytes, bytearray)) else str(x)) == target_s
                            for x in arr.tolist()
                        ]
                    )
                else:
                    matches = np.where(arr == target)[0]
                if matches.size == 0:
                    raise KeyError(f"Value {target!r} not found in coordinate '{dim}'")
                indexers[dim] = int(matches[0])
            else:
                diffs = np.abs(arr.astype(np.float64) - float(target))
                if not np.any(np.isfinite(diffs)):
                    raise KeyError(f"Coordinate '{dim}' has no finite values to match {target!r}")
                indexers[dim] = int(np.nanargmin(diffs))
        return self.isel(**indexers)

    def __getitem__(self, item: int | tuple[int, ...]) -> pd.DataFrame:
        """Positional grid indexing mirroring a MATLAB cell array (``MHW{i, j}``)."""
        if not self.spatial_dims:
            return self.isel()
        if not isinstance(item, tuple):
            item = (item,)
        if len(item) != len(self.spatial_dims):
            raise IndexError(
                f"Expected {len(self.spatial_dims)} indices for dims {self.spatial_dims}, got {len(item)}"
            )
        return self.isel(**dict(zip(self.spatial_dims, item, strict=False)))

    def _local_pixels(self, frame: pd.DataFrame) -> np.ndarray:
        # A single shard stores global pixel IDs but its row offsets describe the local grid.
        return np.searchsorted(self.grid_offsets, frame.index.to_numpy(), side="right") - 1

    def count_map(self, **filters: Any) -> xr.DataArray:
        """Count events per cell. Unfiltered counts use the index without reading event rows."""
        if filters:
            counts = np.zeros(self.n_pixels, dtype=np.int64)
            for frame in self.iter_filtered(**filters):
                if not frame.empty:
                    np.add.at(counts, self._local_pixels(frame), 1)
        else:
            counts = np.diff(self.grid_offsets)
        if not self.spatial_dims:
            return xr.DataArray(int(counts[0]), name="event_count")
        return xr.DataArray(
            counts.reshape(self.spatial_shape),
            dims=self.spatial_dims,
            coords={**self.spatial_coords, **geography.named_coords(self.geographic_coords, self.spatial_dims)},
            name="event_count",
        )

    def summary(self, *, chunk_rows: int = 200_000) -> dict[str, Any]:
        """Aggregate event counts, categories, start years, duration stats, and peak intensity in chunks."""
        if chunk_rows < 1:
            raise ValueError(f"chunk_rows must be >= 1, got {chunk_rows}")
        if self._cached_summary is not None:
            return copy.deepcopy(self._cached_summary)
        acc = EventSummaryAccumulator()
        if isinstance(self._store, DiskEventStore) and self._store._iter_columns_fn is not None:
            chunks: Iterator[pa.Table] = self._store._iter_columns_fn(SUMMARY_EVENT_COLS, chunk_rows)
        else:
            chunks = self.iter_chunks(chunk_rows=chunk_rows)
        for chunk in chunks:
            acc.update_arrow(chunk)
        result = acc.finalize(self.grid_offsets, self.spatial_dims, self.spatial_shape)
        self._cached_summary = copy.deepcopy(result)
        return result

    def to_arrow(self) -> pa.Table:
        """Return the full catalog as a PyArrow Table."""
        return self._store.to_arrow()

    def to_pandas(self) -> pd.DataFrame:
        """Return the full catalog as a Pandas DataFrame."""
        return self.to_arrow().to_pandas()

    def to_entries(self, *, sort_by: str = "time") -> pd.DataFrame:
        """Return a chronological human-readable entry table ('YYYYMMDD-YYYYMMDD', '5°N, 170°W')."""
        return format_event_entries(self.to_arrow(), self.spatial_dims, sort_by=sort_by)

    def filter(
        self,
        *,
        event_type: str | None = None,
        min_duration: int | None = None,
        min_category: int | None = None,
        exclude_truncated: bool = False,
        exclude_near_lower_bound: bool = False,
        region: dict[str, list[float]] | None = None,
    ) -> pd.DataFrame:
        """Collect matching rows. Use iter_filtered for bounded-memory consumption."""
        parts = self.iter_filtered(
            event_type=event_type, min_duration=min_duration, min_category=min_category,
            exclude_truncated=exclude_truncated, exclude_near_lower_bound=exclude_near_lower_bound,
            region=region,
        )
        return pd.concat(parts)

    def iter_filtered(
        self, *, event_type: str | None = None, min_duration: int | None = None,
        min_category: int | None = None, exclude_truncated: bool = False,
        exclude_near_lower_bound: bool = False, chunk_rows: int = 200_000,
        region: dict[str, list[float]] | None = None,
    ) -> Iterator[pd.DataFrame]:
        """Yield matching rows in source order, retaining their original row indices."""
        if chunk_rows < 1:
            raise ValueError("chunk_rows must be >= 1")
        selected = {}
        geo_mask = None
        if region:
            from marine_extremes.streaming import slice_region, split_region

            region, bounds = split_region(region, self.geographic_coords)
            geo_mask = geography.region_mask(self.geographic_coords, bounds, self.spatial_dims, self.spatial_shape)
            grid = xr.DataArray(np.broadcast_to(0, self.spatial_shape), dims=self.spatial_dims, coords=self.spatial_coords)
            subset = slice_region(grid, region, time_dim=None)
            for dim in self.spatial_dims:
                if subset.sizes[dim] != grid.sizes[dim]:
                    selected[dim] = np.isin(self.spatial_coords[dim], subset[dim].values)
        et = _normalize_event_mode(event_type) if event_type is not None else None
        offset = 0
        emitted = False
        for chunk in self.iter_chunks(chunk_rows):
            frame = chunk.to_pandas()
            frame.index = pd.RangeIndex(offset, offset + len(frame))
            offset += len(frame)
            matches = _filter_events_df(
                frame, event_type_norm=None if et == "both" else et,
                min_duration=min_duration, min_category=min_category,
                exclude_truncated=exclude_truncated, exclude_near_lower_bound=exclude_near_lower_bound,
            )
            if (selected or geo_mask is not None) and not matches.empty:
                positions = np.unravel_index(self._local_pixels(matches), self.spatial_shape)
                keep = geo_mask[positions] if geo_mask is not None else np.ones(len(matches), dtype=bool)
                for dim, allowed in selected.items():
                    keep &= allowed[positions[self.spatial_dims.index(dim)]]
                matches = matches.loc[keep]
            if not matches.empty:
                emitted = True
                yield matches
        if not emitted:
            yield self._slice_rows(0, 0)

    def aggregate(
        self, by: Literal["year", "season", "all"] = "year", **filters: Any,
    ) -> pd.DataFrame:
        """Summarize events by start year or start season, keeping high and low separate.

        Whole durations are assigned to the start period, in input time steps.
        Each event has unit weight. Only groups with events appear.
        """
        if by not in ("year", "season", "all"):
            raise ValueError("by must be 'year', 'season' or 'all'")
        keys = ["event_type"] if by == "all" else [by, "event_type"]
        reducers = {"n_events": "sum", "duration_total": "sum", "duration_max": "max", "max_abs_intensity": "max"}
        totals = None
        for frame in self.iter_filtered(**filters):
            if frame.empty:
                continue
            values = frame[["event_type", "duration"]].copy()
            if by != "all":
                dates = dates_to_yyyymmdd(frame["date_start"])
                if by == "year":
                    values["year"] = dates // 10000
                else:
                    month = dates // 100 % 100
                    values["season"] = np.array(["DJF", "MAM", "JJA", "SON"])[month % 12 // 3]
            values["abs_peak"] = frame["int_max"].abs()
            part = values.groupby(keys, observed=True).agg(
                n_events=("duration", "size"), duration_total=("duration", "sum"),
                duration_max=("duration", "max"), max_abs_intensity=("abs_peak", "max"),
            )
            if totals is None:
                totals = part
            else:
                totals = pd.concat([totals, part]).groupby(level=keys, observed=True).agg(reducers)
        if totals is None:
            return pd.DataFrame(columns=[*keys, *reducers, "duration_mean"])
        totals["duration_mean"] = totals.duration_total / totals.n_events
        return totals.reset_index()

    def annual_count_trend(self, years: Sequence[int], *, event_type: str, **filters: Any) -> float:
        """Least-squares slope in events/year over explicitly observed years. Include only complete years."""
        years_arr = np.asarray(years)
        if (years_arr.ndim != 1 or years_arr.dtype.kind not in "iu" or len(years_arr) < 2
                or len(np.unique(years_arr)) != len(years_arr)):
            raise ValueError("Supply at least two distinct, fully observed integer years.")
        if _normalize_event_mode(event_type) == "both":
            raise ValueError("Choose one event_type for the annual count trend.")
        annual = self.aggregate("year", event_type=event_type, **filters)
        counts = annual.set_index("year")["n_events"].reindex(years_arr, fill_value=0).to_numpy(dtype=float)
        centered = years_arr.astype(float) - years_arr.mean()
        return float(centered @ (counts - counts.mean()) / (centered @ centered))

    def save(
        self,
        path: str | Path,
        *,
        fmt: str | None = None,
        mat_layout: str = "v73",
        metadata: dict[str, Any] | None = None,
    ) -> Path:
        """Save this event catalog as ONE single self-contained file."""
        from marine_extremes.io import OutputSpec, align_out_suffix, open_file_writer, resolve_out_format
        from marine_extremes.runtime import parse_memory_limit

        out_path = Path(path)
        out_fmt = resolve_out_format(out_path, out_format=fmt, mat_layout=mat_layout)
        out_path = align_out_suffix(out_path, out_fmt, fmt)
        attrs: dict[str, Any] = dict(metadata) if metadata else {}
        attrs.update(geography.pack(self.geographic_coords, self.spatial_dims))
        attrs["out_format"] = out_fmt
        if self._store.calendar:
            attrs.setdefault("calendar", self._store.calendar)
        if self._store.date_resolution:
            attrs.setdefault("date_resolution", self._store.date_resolution)
        spec = OutputSpec.for_events_only(
            self.spatial_dims,
            self.spatial_shape,
            self.spatial_coords,
            attrs=attrs,
        )
        writer = open_file_writer(out_path, out_fmt, spec, mem_bytes=parse_memory_limit("auto"))
        ev_schema: pa.Schema | None = None
        want_pq_summary = out_fmt == "parquet"
        acc = EventSummaryAccumulator() if (want_pq_summary and self._cached_summary is None) else None
        try:
            for part in self.iter_chunks():
                if ev_schema is None:
                    ev_schema = part.schema
                if acc is not None:
                    acc.update_arrow(part)
                writer.write_events_table(part)
            if want_pq_summary:
                pq_summary = (
                    self._cached_summary
                    if self._cached_summary is not None
                    else acc.finalize(self.grid_offsets, self.spatial_dims, self.spatial_shape)  # type: ignore[union-attr]
                )
                if self._cached_summary is None:
                    self._cached_summary = copy.deepcopy(pq_summary)
                writer.finalize(ev_schema, self.grid_offsets, summary=pq_summary)  # type: ignore[call-arg]
            else:
                writer.finalize(ev_schema, self.grid_offsets)
        finally:
            writer.close()
        return out_path

    def to_mat(self, path: str | Path, layout: str = "v73") -> Path:
        """Export events to a single standalone MATLAB v7.3 ``.mat`` file (``'v73'`` default or ``'detectc'`` cell)."""
        return self.save(path, fmt="mat", mat_layout=layout)

    @classmethod
    def open(cls, path: str | Path, in_memory: bool = False) -> EventCatalog:
        """Open a single-file EventCatalog (``.parquet``, ``.feather``, ``.csv``, ``.nc``, ``.mat``, ``.zarr``, ``.npz``)."""
        from marine_extremes.io import open_single_file

        _, catalog, metadata, closers = open_single_file(path, events_in_memory=in_memory)
        try:
            if catalog is None:
                raise ValueError(f"File '{path}' does not contain an event catalog.")
            catalog.geographic_coords = geography.unpack(metadata.get("_geography"), catalog.spatial_dims, catalog.spatial_shape)
            return catalog
        finally:
            for c in closers:
                try:
                    c.close()
                except Exception:
                    pass
