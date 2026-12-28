"""Deep CSR-indexed EventCatalog query layer over catalog_store."""

from __future__ import annotations

import copy
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
import pyarrow as pa
import xarray as xr

from marine_extremes import geography
from marine_extremes.calendar import dates_to_yyyymmdd
from marine_extremes.catalog_store import (  # noqa: F401
    _CSR_BLOCK_PIXELS,
    AGGREGATE_EVENT_COLS,
    BOOL_EVENT_COLS,
    CSV_STANDARD_DTYPES,
    DATE_EVENT_COLS,
    EVENT_FIXED_COLS,
    RESERVED_EVENT_COLUMNS,
    SPATIAL_COLUMNS_ATTR,
    SUMMARY_EVENT_COLS,
    DiskEventStore,
    EventStore,
    EventSummaryAccumulator,
    MemoryEventStore,
    _add_spatial_event_cols,
    _attach_coord_roles,
    _BaseEventStore,
    _fmt_lat,
    _fmt_lon,
    _parquet_chunks_for_runs,
    build_arrow_table_from_core,
    decode_event_column,
    empty_event_table,
    encode_event_type_codes,
    event_type_to_arrow_dict,
    format_event_entries,
    is_str_dtype,
    pack_spatial_columns,
    spatial_event_columns,
    to_str_list,
    unpack_spatial_columns,
)
from marine_extremes.compat import _normalize_event_mode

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
    expected_len = n_pixels + 1
    if len(offsets) != expected_len:
        raise ValueError(f"grid_offsets must have length {expected_len} (n_pixels + 1); got {len(offsets)}")
    if int(offsets[0]) != 0:
        raise ValueError(f"grid_offsets must start at 0; got {int(offsets[0])}")
    int64_max = np.iinfo(np.int64).max
    for start in range(0, expected_len - 1, _CSR_BLOCK_PIXELS):
        block = offsets[start : start + _CSR_BLOCK_PIXELS + 1]
        if offsets.dtype.kind == "u":
            overflow = np.flatnonzero(block > int64_max)
            if overflow.size:
                index = start + int(overflow[0])
                raise ValueError(
                    f"grid_offsets contains unsigned value {int(block[overflow[0]])} at index {index} exceeding int64 max"
                )
        negative = np.flatnonzero(block < 0)
        if negative.size:
            index = start + int(negative[0])
            raise ValueError(f"grid_offsets must be non-negative; got {int(block[negative[0]])} at index {index}")
        decreasing = np.flatnonzero(block[1:] < block[:-1])
        if decreasing.size:
            index = start + int(decreasing[0])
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
    """Grid-indexed columnar catalog of detected marine extreme events backed by a CSR ``EventStore``."""

    def __init__(
        self, table: pa.Table | None, grid_offsets: np.ndarray, spatial_dims: tuple[str, ...], spatial_shape: tuple[int, ...],
        spatial_coords: dict[str, np.ndarray], *, store: EventStore | None = None, calendar: str | None = None,
        date_resolution: str | None = None, cached_summary: dict[str, Any] | None = None,
        coord_roles: dict[str, dict[str, str]] | None = None,
        spatial_columns: dict[str, tuple[str, str]] | None = None,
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

        # G02: reversible, deterministic spatial column mapping that never shadows a reserved column.
        derived = spatial_event_columns(self.spatial_dims)
        self.spatial_columns: dict[str, tuple[str, str]] = self._resolve_spatial_columns(spatial_columns, derived)

        # G01: recover CF coordinate roles (explicit > persisted field metadata > registry > names).
        self.coord_roles = self._resolve_coord_roles(coord_roles)
        self.longitude_dims: frozenset[str] = frozenset(
            d for d, role in self.coord_roles.items() if geography.role_is_longitude(role)
        )
        self.query_stats: dict[str, Any] = {}
        self._reset_query_stats()

        expected_pixels = int(np.prod(self.spatial_shape)) if self.spatial_shape else 1
        if not self._store.is_disk_backed:
            offsets = validate_csr_offsets(grid_offsets, expected_pixels, self._store.to_arrow().num_rows)
        elif (known_rows := getattr(self._store, "num_rows", None)) is not None:
            offsets = validate_csr_offsets(grid_offsets, expected_pixels, int(known_rows))
        else:
            offsets = _validate_csr_offsets_structure(grid_offsets, expected_pixels)
            _validate_disk_event_count(self._store, int(offsets[-1]))
        self.grid_offsets = offsets.astype(np.int64, copy=False)

    # -- G02 spatial column mapping -----------------------------------------

    def _resolve_spatial_columns(
        self, explicit: dict[str, tuple[str, str]] | None, derived: dict[str, tuple[str, str]],
    ) -> dict[str, tuple[str, str]]:
        """Recover the G02 coordinate/index column names, including renamed (reserved-colliding) ones."""
        if explicit and {str(k) for k in explicit} == set(self.spatial_dims):
            return {str(k): (str(v[0]), str(v[1])) for k, v in explicit.items()}
        mapping = dict(derived)
        try:
            available = set(self._store.slice_rows(0, 0).column_names)
        except Exception:  # pragma: no cover - exotic stores
            return mapping
        if not available:
            return mapping
        for dim in self.spatial_dims:
            coord_col, idx_col = mapping[dim]
            if coord_col in available and idx_col in available:
                continue
            name = str(dim)
            coord_hits = [c for c in (coord_col, f"coord_{name}", *(f"coord_{name}_{i}" for i in range(1, 4))) if c in available]
            idx_hits = [c for c in (idx_col, f"coord_{name}_idx", *(f"coord_{name}_idx_{i}" for i in range(1, 4))) if c in available]
            if coord_hits or idx_hits:
                mapping[dim] = (coord_hits[0] if coord_hits else coord_col, idx_hits[0] if idx_hits else idx_col)
        return mapping

    # -- G01 coordinate roles ------------------------------------------------

    def _resolve_coord_roles(self, explicit: dict[str, dict[str, str]] | None) -> dict[str, dict[str, str]]:
        roles: dict[str, dict[str, str]] = {}
        for dim, role in (explicit or {}).items():
            if role:
                roles[str(dim)] = dict(role)
        dim_columns = {d: self.spatial_columns[d][0] for d in self.spatial_dims if d in self.spatial_columns}
        try:
            schema = self._store.slice_rows(0, 0).schema
        except Exception:  # pragma: no cover - exotic stores
            schema = None
        for dim, role in geography.roles_from_schema(schema, dim_columns).items():
            roles.setdefault(dim, role)
        for dim in self.spatial_dims:
            if dim not in roles:
                role = geography.coord_role(dim, None)
                if role:
                    roles[dim] = role
        return roles

    def is_longitude_dim(self, dim: str) -> bool:
        """True when ``dim`` carries longitude semantics (name or persisted CF metadata)."""
        return str(dim) in self.longitude_dims

    def apply_persisted_metadata(
        self, *, roles: dict[str, dict[str, str]] | None = None,
        spatial_columns: dict[str, tuple[str, str]] | None = None,
    ) -> None:
        """Re-apply persisted G01/G02 file attributes after a reopen (they override name guesses)."""
        if spatial_columns and {str(k) for k in spatial_columns} == set(self.spatial_dims):
            self.spatial_columns = {str(k): (str(v[0]), str(v[1])) for k, v in spatial_columns.items()}
        if roles:
            merged = dict(self.coord_roles)
            for dim, role in roles.items():
                if role:
                    merged[str(dim)] = dict(role)
            self.coord_roles = merged
        self.longitude_dims = frozenset(
            d for d, role in self.coord_roles.items() if geography.role_is_longitude(role)
        )

    def _resolve_dim_key(self, key: str) -> str | None:
        """Resolve a region/selector key to a spatial dim via CF-aware lat/lon/depth aliases."""
        matches = [d for d in self.spatial_dims if key in (d, self.spatial_columns[d][0])]
        if len(matches) > 1:
            raise ValueError(f"Ambiguous coordinate selector '{key}' matching dims {matches}")
        if matches:
            return matches[0]
        lowered = str(key).strip().lower()
        groups = (
            (geography.LATITUDE_COORD_NAMES | {"y"}, "latitude", "Y"),
            (geography.LONGITUDE_COORD_NAMES | {"x"}, "longitude", "X"),
            (frozenset({"depth", "lev", "zlev", "z", "deptht", "olevel"}), "depth", "Z"),
        )
        for names, standard_name, axis in groups:
            if lowered not in names:
                continue
            hits = [d for d in self.spatial_dims if self._dim_matches_axis(d, names, standard_name, axis)]
            if len(hits) == 1:
                return hits[0]
            if len(hits) > 1:
                raise ValueError(f"Ambiguous coordinate alias '{key}' matching dims {hits}; use an exact dim name.")
        return None

    def _dim_matches_axis(self, dim: str, names: frozenset[str], standard_name: str, axis: str) -> bool:
        if str(dim).strip().lower() in names:
            return True
        role = self.coord_roles.get(dim, {})
        if str(role.get("standard_name", "")).strip().lower() == standard_name:
            return True
        if str(role.get("axis", "")).strip().upper() == axis:
            return True
        return (axis == "Y" and geography.coord_attrs_are_latitude(role)) or (
            axis == "X" and geography.coord_attrs_are_longitude(role)
        )

    def _axis_mask(self, dim: str, bounds: Any) -> np.ndarray:
        """Inclusive boolean mask over one spatial coordinate, cyclic for longitude dims."""
        from marine_extremes.streaming import _region_bounds

        b0, b1 = _region_bounds(dim, bounds)
        arr = np.asarray(self.spatial_coords[dim])
        if arr.dtype.kind not in ("i", "u", "f"):
            raise ValueError(f"Region slicing requires a numeric coordinate for '{dim}', got dtype {arr.dtype}.")
        vals = arr.astype(np.float64, copy=False)
        if self.is_longitude_dim(dim):
            idx, _wrap = geography.cyclic_lon_selection(vals, b0, b1)
            mask = np.zeros(vals.size, dtype=bool)
            mask[idx] = True
        else:
            lo, hi = sorted((b0, b1))
            mask = (vals >= lo) & (vals <= hi)
        if not mask.any():
            raise ValueError(f"Region {list(bounds)} selected 0 grid points along '{dim}'.")
        return mask

    def region_pixel_mask(self, region: dict[str, list[float]] | None) -> np.ndarray | None:
        """Flat per-pixel boolean mask for ``region`` (None when no region is given)."""
        if not region:
            return None
        from marine_extremes.streaming import split_region

        axes, bounds = split_region(region, self.geographic_coords)
        n_pixels = self.n_pixels
        keep: np.ndarray | None = None
        if bounds:
            geo_mask = geography.region_mask(self.geographic_coords, bounds, self.spatial_dims, self.spatial_shape)
            keep = np.asarray(geo_mask, dtype=bool).reshape(n_pixels)
        for key, limits in axes.items():
            dim = self._resolve_dim_key(key)
            if dim is None:
                raise ValueError(f"Region dimension '{key}' not in catalog spatial dims {self.spatial_dims}")
            mask = self._axis_mask(dim, limits)
            if not self.spatial_dims:
                keep = mask.reshape(n_pixels)
                continue
            shape = [1] * len(self.spatial_dims)
            shape[self.spatial_dims.index(dim)] = -1
            broad = np.broadcast_to(mask.reshape(shape), self.spatial_shape)
            keep = broad if keep is None else (np.asarray(keep, dtype=bool).reshape(self.spatial_shape) & broad)
            keep = np.asarray(keep, dtype=bool).reshape(n_pixels)
        return keep

    def _row_runs(self, keep_flat: np.ndarray) -> list[tuple[int, int]]:
        """Contiguous CSR row ranges covering exactly the pixels selected by ``keep_flat`` (blockwise scan)."""
        keep = np.asarray(keep_flat, dtype=bool).reshape(-1)
        n_pixels = keep.size
        if n_pixels and bool(keep.all()):
            row_stop = int(self.grid_offsets[-1])
            return [(0, row_stop)] if row_stop > 0 else []
        runs: list[tuple[int, int]] = []
        run_start: int | None = None
        for start in range(0, n_pixels, _CSR_BLOCK_PIXELS):
            block = keep[start : start + _CSR_BLOCK_PIXELS]
            changes = np.diff(np.concatenate(([False], block, [False])).astype(np.int8))
            for edge, delta in zip(np.flatnonzero(changes).tolist(), changes[changes != 0].tolist(), strict=True):
                # changes[i] is the transition between concat[i] and concat[i+1], so edge i is a block index.
                pos = start + edge
                if delta > 0:
                    run_start = pos
                    continue
                if run_start is not None:
                    row_start = int(self.grid_offsets[run_start])
                    row_stop = int(self.grid_offsets[pos])
                    if row_stop > row_start:
                        runs.append((row_start, row_stop))
                run_start = None
        return runs

    def _available_columns(self) -> list[str]:
        try:
            return list(self._store.slice_rows(0, 0).column_names)
        except Exception:  # pragma: no cover - exotic stores
            return []

    # -- M4.2 query pushdown ------------------------------------------------

    def _reset_query_stats(self) -> None:
        """Start a fresh pushdown accounting window (columns/rows/row groups actually read)."""
        self.query_stats = {"queries": 0, "columns_read": 0, "rows_read": 0, "row_groups_read": 0, "full_scan": False}

    def _record_read(self, table: pa.Table, *, row_groups: int = 0, full_scan: bool = False) -> None:
        stats = self.query_stats
        stats["queries"] += 1
        stats["columns_read"] = max(int(stats["columns_read"]), int(table.num_columns))
        stats["rows_read"] += int(table.num_rows)
        stats["row_groups_read"] += int(row_groups)
        stats["full_scan"] = bool(stats["full_scan"] or full_scan)

    def _parquet_path(self) -> Path | None:
        """Single-file Parquet backing path, when the store exposes one."""
        path = getattr(self._store, "_path", None)
        if path is None:
            return None
        candidate = Path(path)
        if candidate.suffix.lower() not in (".parquet", ".pq"):
            return None
        try:
            return candidate if candidate.is_file() else None
        except OSError:  # pragma: no cover - unreadable path
            return None

    @staticmethod
    def _filter_columns(
        *, event_type: Any = None, min_duration: Any = None, min_category: Any = None,
        exclude_truncated: bool = False, exclude_near_lower_bound: bool = False,
    ) -> list[str]:
        """Minimal event columns required to evaluate the row filters."""
        cols = ["pixel_idx"]
        if event_type is not None:
            cols.append("event_type")
        if min_duration is not None:
            cols.append("duration")
        if min_category is not None:
            cols.append("category_max")
        if exclude_truncated:
            cols += ["truncated_start", "truncated_end"]
        if exclude_near_lower_bound:
            cols.append("near_lower_bound")
        return cols

    def _projection(self, columns: Sequence[str] | None) -> list[str] | None:
        if columns is None:
            return None
        available = self._available_columns()
        wanted = list(dict.fromkeys(columns))
        return [c for c in wanted if c in available] if available else wanted

    def _read_rows(self, start: int, stop: int, columns: Sequence[str] | None = None) -> pa.Table:
        """Read one CSR row range, pushing row groups and column projection into Parquet when possible."""
        if stop <= start:
            return _BaseEventStore._project(self._store.slice_rows(0, 0), columns)
        parquet_path = self._parquet_path()
        if parquet_path is not None:
            parts: list[pa.Table] = []
            row_groups = 0
            for _first, table, groups in _parquet_chunks_for_runs(parquet_path, columns, [(int(start), int(stop))]):
                parts.append(table)
                row_groups += groups
            if parts:
                merged = parts[0] if len(parts) == 1 else pa.concat_tables(parts)
                self._record_read(merged, row_groups=row_groups)
                return merged
            empty = _BaseEventStore._project(self._store.slice_rows(0, 0), columns)
            self._record_read(empty)
            return empty
        table = _BaseEventStore._project(self._store.slice_rows(int(start), int(stop)), columns)
        self._record_read(table)
        return table

    def _iter_full_chunks(
        self, columns: Sequence[str] | None, chunk_rows: int,
    ) -> Iterator[tuple[int, pa.Table]]:
        """Full-catalog scan with column projection pushed into the store when it supports it."""
        row_groups = getattr(self._store, "num_row_groups", 0)
        offset = 0
        for chunk in self._store.iter_chunks(len(self), chunk_rows=chunk_rows, columns=columns):
            self._record_read(chunk, row_groups=row_groups, full_scan=True)
            row_groups = 0
            yield offset, chunk
            offset += chunk.num_rows

    def _iter_query_chunks(
        self, columns: Sequence[str] | None, chunk_rows: int, runs: Sequence[tuple[int, int]] | None,
    ) -> Iterator[tuple[int, pa.Table]]:
        """Yield ``(first_row_index, table)`` for a full scan or only the CSR runs of a region."""
        if runs is None:
            yield from self._iter_full_chunks(columns, chunk_rows)
            return
        parquet_path = self._parquet_path()
        iter_runs = getattr(self._store, "iter_runs", None)
        if parquet_path is not None or iter_runs is not None:
            chunks = (_parquet_chunks_for_runs(parquet_path, columns, runs, chunk_rows)
                      if parquet_path is not None else iter_runs(columns, runs, chunk_rows))
            for first, table, groups in chunks:
                self._record_read(table, row_groups=groups)
                yield first, table
            return
        for row_start, row_stop in runs:
            for start in range(row_start, row_stop, chunk_rows):
                yield start, self._read_rows(start, min(start + chunk_rows, row_stop), columns)

    @property
    def n_pixels(self) -> int:
        return int(self.grid_offsets.shape[0] - 1)

    @property
    def is_disk_backed(self) -> bool:
        return self._store.is_disk_backed

    def __len__(self) -> int:
        return int(self.grid_offsets[-1])

    def __repr__(self) -> str:
        shape_str = ", ".join(f"{d}={n}" for d, n in zip(self.spatial_dims, self.spatial_shape, strict=False)) if self.spatial_dims else "1D"
        return f"EventCatalog(n_events={len(self):,}, grid=({shape_str}), storage={self._store.storage_label})"

    def iter_chunks(self, chunk_rows: int = 200_000, columns: Sequence[str] | None = None) -> Iterator[pa.Table]:
        """Yield Arrow table chunks without loading disk-backed catalogs fully into memory."""
        self._reset_query_stats()
        for _start, table in self._iter_full_chunks(columns, chunk_rows):
            yield table

    def _slice_rows(self, start: int, stop: int, columns: Sequence[str] | None = None) -> pd.DataFrame:
        return self._read_rows(start, stop, columns).to_pandas()

    def isel(self, **indexers: int) -> pd.DataFrame:
        """O(1) event lookup for a single grid cell by integer indices via CSR grid_offsets."""
        self._reset_query_stats()
        if not self.spatial_dims:
            if indexers:
                raise ValueError(f"1D catalog takes no spatial indexers, got {list(indexers)}")
            return self._slice_rows(int(self.grid_offsets[0]), int(self.grid_offsets[1]))

        missing = [d for d in self.spatial_dims if d not in indexers]
        extra = [d for d in indexers if d not in self.spatial_dims]
        if missing or extra:
            raise KeyError(f"Expected indexers for exact spatial dims {self.spatial_dims}; missing={missing}, unexpected={extra}")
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
        """Look up a cell by dimension coordinates or spherical auxiliary lat/lon.

        Longitude dimensions recognized through CF metadata use shortest angular distance for
        ``method="nearest"`` and periodic equality for ``method="exact"``.
        """
        self._reset_query_stats()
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

        resolved: dict[str, Any] = {}
        extra: list[str] = []
        for key, target in coords.items():
            dim = self._resolve_dim_key(key)
            if dim is None:
                extra.append(key)
            elif dim in resolved or dim in indexers:
                raise KeyError(f"Duplicate selectors for spatial dim '{dim}'")
            else:
                resolved[dim] = target
        missing = [d for d in self.spatial_dims if d not in resolved and d not in indexers]
        if missing or extra:
            raise KeyError(f"Expected coordinates for exact spatial dims {self.spatial_dims}; missing={missing}, unexpected={extra}")

        for dim, target in resolved.items():
            arr = self.spatial_coords[dim]
            is_str_coord = is_str_dtype(arr.dtype)
            is_lon = self.is_longitude_dim(dim)
            if method == "exact" or is_str_coord:
                if is_str_coord:
                    target_s = target.decode("utf-8") if isinstance(target, (bytes, bytearray)) else str(target)
                    matches = np.flatnonzero([
                        x is not None and (x.decode("utf-8") if isinstance(x, (bytes, bytearray)) else str(x)) == target_s
                        for x in arr.tolist()
                    ])
                elif is_lon:
                    matches = np.flatnonzero(geography.cyclic_angle_distance(arr.astype(np.float64), float(target)) <= 1e-9)
                else:
                    matches = np.where(arr == target)[0]
                if matches.size == 0:
                    raise KeyError(f"Value {target!r} not found in coordinate '{dim}'")
                indexers[dim] = int(matches[0])
            else:
                vals = arr.astype(np.float64)
                diffs = geography.cyclic_angle_distance(vals, float(target)) if is_lon else np.abs(vals - float(target))
                if not np.any(np.isfinite(diffs)):
                    raise KeyError(f"Coordinate '{dim}' has no finite values to match {target!r}")
                # np.nanargmin keeps the first (lowest index) candidate on ties: deterministic.
                indexers[dim] = int(np.nanargmin(diffs))
        return self.isel(**indexers)

    def __getitem__(self, item: int | tuple[int, ...]) -> pd.DataFrame:
        """Positional grid indexing mirroring a MATLAB cell array (``MHW{i, j}``)."""
        if not self.spatial_dims:
            return self.isel()
        if not isinstance(item, tuple):
            item = (item,)
        if len(item) != len(self.spatial_dims):
            raise IndexError(f"Expected {len(self.spatial_dims)} indices for dims {self.spatial_dims}, got {len(item)}")
        return self.isel(**dict(zip(self.spatial_dims, item, strict=False)))

    def _local_pixels(self, frame: pd.DataFrame) -> np.ndarray:
        # A single shard stores global pixel IDs but its row offsets describe the local grid.
        return np.searchsorted(self.grid_offsets, frame.index.to_numpy(), side="right") - 1

    def count_map(self, **filters: Any) -> xr.DataArray:
        """Count events per cell. Unfiltered counts use the index without reading event rows."""
        self._reset_query_stats()
        row_filters = {k: v for k, v in filters.items() if k != "region"}
        if not row_filters:
            # CSR offsets already hold the per-cell counts: zero event rows and zero columns read.
            offsets = self.grid_offsets
            counts = np.empty(len(offsets) - 1, dtype=np.int64)
            for start in range(0, counts.size, _CSR_BLOCK_PIXELS):
                stop = min(counts.size, start + _CSR_BLOCK_PIXELS)
                counts[start:stop] = offsets[start + 1 : stop + 1] - offsets[start:stop]
            keep = self.region_pixel_mask(filters.get("region"))
            if keep is not None:
                counts = np.where(keep, counts, 0)
        else:
            counts = np.zeros(self.n_pixels, dtype=np.int64)
            for frame in self.iter_filtered(columns=["pixel_idx"], **filters):
                if not frame.empty:
                    np.add.at(counts, self._local_pixels(frame), 1)
        if not self.spatial_dims:
            return xr.DataArray(int(counts[0]), name="event_count")
        return xr.DataArray(
            counts.reshape(self.spatial_shape), dims=self.spatial_dims,
            coords={**self.spatial_coords, **geography.named_coords(self.geographic_coords, self.spatial_dims)}, name="event_count",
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
        return format_event_entries(self.to_arrow(), self.spatial_dims, sort_by=sort_by, spatial_columns=self.spatial_columns)

    def filter(
        self, *, event_type: str | None = None, min_duration: int | None = None, min_category: int | None = None,
        exclude_truncated: bool = False, exclude_near_lower_bound: bool = False, region: dict[str, list[float]] | None = None,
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
        columns: Sequence[str] | None = None,
    ) -> Iterator[pd.DataFrame]:
        """Yield matching rows in source order, retaining their original row indices.

        Region queries read only the CSR row ranges of the selected pixels, and ``columns``
        limits both the columns read from the store and the columns of the yielded frames.
        """
        if chunk_rows < 1:
            raise ValueError("chunk_rows must be >= 1")
        self._reset_query_stats()
        et = _normalize_event_mode(event_type) if event_type is not None else None
        keep_flat = self.region_pixel_mask(region)
        runs = self._row_runs(keep_flat) if keep_flat is not None else None
        needed = self._filter_columns(
            event_type=event_type, min_duration=min_duration, min_category=min_category,
            exclude_truncated=exclude_truncated, exclude_near_lower_bound=exclude_near_lower_bound,
        )
        read_cols = None if columns is None else list(dict.fromkeys([*needed, *columns]))
        projection = self._projection(read_cols)
        emitted = False
        for offset, table in self._iter_query_chunks(projection, chunk_rows, runs):
            frame = table.to_pandas()
            frame.index = pd.RangeIndex(offset, offset + len(frame))
            matches = _filter_events_df(
                frame, event_type_norm=None if et == "both" else et,
                min_duration=min_duration, min_category=min_category,
                exclude_truncated=exclude_truncated, exclude_near_lower_bound=exclude_near_lower_bound,
            )
            if keep_flat is not None and not matches.empty:
                matches = matches.loc[keep_flat[self._local_pixels(matches)]]
            if columns is not None and not matches.empty:
                matches = matches[[c for c in columns if c in matches.columns]]
            if not matches.empty:
                emitted = True
                yield matches
        if not emitted:
            fallback = self._read_rows(0, 0, projection).to_pandas()
            if columns is not None:
                fallback = fallback[[c for c in columns if c in fallback.columns]]
            yield fallback

    def aggregate(
        self, by: Literal["year", "season", "all"] = "year", **filters: Any,
    ) -> pd.DataFrame:
        """Summarize events by start year or start season, keeping high and low separate (whole durations; unit weights)."""
        if by not in ("year", "season", "all"):
            raise ValueError("by must be 'year', 'season' or 'all'")
        keys = ["event_type"] if by == "all" else [by, "event_type"]
        reducers = {"n_events": "sum", "duration_total": "sum", "duration_max": "max", "max_abs_intensity": "max"}
        totals = None
        for frame in self.iter_filtered(columns=AGGREGATE_EVENT_COLS, **filters):
            if frame.empty:
                continue
            values = frame[["event_type", "duration"]].copy()
            if by != "all":
                dates = dates_to_yyyymmdd(frame["date_start"])
                if by == "year":
                    values["year"] = dates // 10000
                else:
                    values["season"] = np.array(["DJF", "MAM", "JJA", "SON"])[(dates // 100 % 100) % 12 // 3]
            values["abs_peak"] = frame["int_max"].abs()
            part = values.groupby(keys, observed=True).agg(
                n_events=("duration", "size"), duration_total=("duration", "sum"),
                duration_max=("duration", "max"), max_abs_intensity=("abs_peak", "max"),
            )
            totals = part if totals is None else pd.concat([totals, part]).groupby(level=keys, observed=True).agg(reducers)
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

    def save(self, path: str | Path, *, fmt: str | None = None, mat_layout: str = "v73", metadata: dict[str, Any] | None = None) -> Path:
        """Save this event catalog as ONE single self-contained file."""
        from marine_extremes.io import OutputSpec, align_out_suffix, open_file_writer, resolve_out_format
        from marine_extremes.io.common import validate_save_target
        from marine_extremes.runtime import parse_memory_limit

        out_path = Path(path)
        out_fmt = resolve_out_format(out_path, out_format=fmt, mat_layout=mat_layout)
        out_path = validate_save_target(align_out_suffix(out_path, out_fmt, fmt), fmt=out_fmt)
        attrs: dict[str, Any] = dict(metadata) if metadata else {}
        attrs.update(geography.pack(self.geographic_coords, self.spatial_dims))
        attrs.update(geography.pack_coord_roles(self.coord_roles))
        attrs[SPATIAL_COLUMNS_ATTR] = pack_spatial_columns(self.spatial_columns)
        attrs["out_format"] = out_fmt
        if self._store.calendar:
            attrs.setdefault("calendar", self._store.calendar)
        if self._store.date_resolution:
            attrs.setdefault("date_resolution", self._store.date_resolution)
        spec = OutputSpec.for_events_only(self.spatial_dims, self.spatial_shape, self.spatial_coords, attrs=attrs)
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
    def open(
        cls, path: str | Path, in_memory: bool = False, *,
        dtype: dict[str, Any] | None = None, keep_default_na: bool | None = None,
    ) -> EventCatalog:
        """Open a single-file EventCatalog (``.parquet``, ``.feather``, ``.csv``, ``.nc``, ``.mat``, ``.zarr``, ``.npz``)."""
        from marine_extremes.io import open_single_file

        if dtype is not None or keep_default_na is not None:
            from marine_extremes.io.common import detect_file_format
            from marine_extremes.io.tabular import _CsvAdapter

            if detect_file_format(Path(path)) != "csv":
                raise ValueError("dtype and keep_default_na are supported only for CSV")
            _, catalog, metadata, closers = _CsvAdapter().open(
                Path(path), events_in_memory=in_memory, dtype=dtype, keep_default_na=keep_default_na,
            )
        else:
            _, catalog, metadata, closers = open_single_file(path, events_in_memory=in_memory)
        try:
            if catalog is None:
                raise ValueError(f"File '{path}' does not contain an event catalog.")
            catalog.geographic_coords = geography.unpack(metadata.get("_geography"), catalog.spatial_dims, catalog.spatial_shape)
            catalog.apply_persisted_metadata(
                roles=geography.unpack_coord_roles(metadata.get(geography.COORD_ROLES_ATTR)),
                spatial_columns=unpack_spatial_columns(metadata.get(SPATIAL_COLUMNS_ATTR)),
            )
            return catalog
        finally:
            for c in closers:
                try:
                    c.close()
                except Exception:
                    pass
