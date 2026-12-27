#!/usr/bin/env python3
"""General-purpose streaming parity validator for marine-extremes outputs.

The validator compares a reference output against a candidate output at one of
four escalating evidence levels:

``count``
    Schema, dtypes, event counts / event-type breakdown, spatial shape and
    coordinates, full CSR ``grid_offsets`` equality, and gridded variable
    metadata.  Works for empty zero-event tables.
``spot``
    Everything in ``count`` plus deterministic sampled event rows, sampled
    full grid-cell event blocks, and shard-seam rows/pixels.
``event``
    Everything in ``spot`` plus a bounded-memory, row-aligned streaming
    comparison of every event row.  Integer/index/date/enum/bool columns must
    match exactly; floating-point columns use configurable ``atol`` / ``rtol``.
``grid``
    Everything in ``event`` plus a bounded-memory chunked comparison of every
    shared gridded array (climatology, thresholds, ``n_valid``, intensity and
    category time series, diagnostics, trend arrays, ...) and CSR integrity.

The module is importable as a library (``verify_parity``) and usable as a CLI::

    python benchmarks/verify_parity.py REF CAND --level event --json report.json
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
import sys
import tempfile
from collections import Counter
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

try:  # pyarrow is a core dependency, but keep --help working in minimal envs
    import pyarrow as pa
    import pyarrow.compute as pc
except Exception:  # pragma: no cover - only used for CLI --help fallback
    pa = None  # type: ignore[assignment]
    pc = None  # type: ignore[assignment]


LEVELS = ("count", "spot", "event", "grid")
_LEVEL_INDEX = {name: i for i, name in enumerate(LEVELS)}

_GRID_ALIASES = {
    "seas": "clim",
    "clim": "clim",
}

_BOUNDARY_EVENT_COLUMNS = frozenset({
    "int_max",
    "int_mean",
    "int_cum",
    "rate_onset",
    "rate_decline",
    "p_moderate",
    "p_strong",
    "p_severe",
    "p_extreme",
})
_THRESHOLD_GRID_COLUMNS = frozenset({"clim", "thresh_high", "thresh_low"})
_EVENT_SUFFIXES = {".parquet", ".pq", ".feather", ".csv", ".nc", ".nc4", ".cdf", ".zarr", ".mat", ".npz"}
_GRID_SUFFIXES = {".nc", ".nc4", ".cdf", ".zarr", ".mat", ".npz"}


def _import_mx() -> Any:
    """Import marine_extremes lazily so ``--help`` does not require the Rust core."""
    import marine_extremes as mx

    return mx


def _canonical_grid_name(name: str) -> str:
    return _GRID_ALIASES.get(name, name)


def _to_jsonable(value: Any) -> Any:
    """Convert NumPy / pandas / datetime / non-finite values to strict JSON-safe scalars."""
    if value is None:
        return None
    if isinstance(value, (np.generic,)):
        value = value.item()
    if isinstance(value, float):
        if np.isnan(value):
            return "NaN"
        if np.isposinf(value):
            return "Infinity"
        if np.isneginf(value):
            return "-Infinity"
        return value
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, str)):
        return value
    if isinstance(value, (bytes, bytearray)):
        return value.decode("utf-8", errors="replace")
    if isinstance(value, (tuple, list)):
        return [_to_jsonable(v) for v in value]
    if isinstance(value, dict):
        return {str(k): _to_jsonable(v) for k, v in value.items()}
    # datetime64 / Timestamp / date / time / cftime
    try:
        import pandas as pd

        if pd.isna(value):
            return "NaT"
    except Exception:
        pass
    if hasattr(value, "isoformat"):
        try:
            return value.isoformat()
        except Exception:
            pass
    return str(value)


class _Diagnostics:
    """Accumulate first diff, exact diff count, error distribution and boundary diffs."""

    def __init__(self, *, reservoir_size: int = 16384, boundary_cap: int = 100, seed: int = 0) -> None:
        self.first_diff: dict[str, Any] | None = None
        self.diff_count: int = 0
        self.max_abs_diff: float = 0.0
        self.max_rel_diff: float = 0.0
        self._reservoir_size = int(reservoir_size)
        self._reservoir: list[float] = []
        self._seen_numeric: int = 0
        self._rng = np.random.default_rng(int(seed))
        self.boundary_cap = int(boundary_cap)
        self.threshold_boundary_diffs: list[dict[str, Any]] = []
        self.sections: dict[str, dict[str, Any]] = {}

    def section(self, name: str) -> dict[str, Any]:
        return self.sections.setdefault(name, {"checked": 0, "diffs": 0})

    def add_diff(self, section: str, info: dict[str, Any]) -> None:
        self.diff_count += 1
        self.section(section)["diffs"] += 1
        if self.first_diff is None:
            payload = {"section": section, **info}
            self.first_diff = _to_jsonable(payload)

    def add_structural(self, section: str, info: dict[str, Any]) -> None:
        self.add_diff(section, info)

    def observe_abs(self, abs_values: np.ndarray, rel_values: np.ndarray | None = None) -> None:
        """Observe numeric absolute/relative deviations (including zero matches)."""
        arr = np.asarray(abs_values, dtype=np.float64).ravel()
        arr = arr[np.isfinite(arr)]
        if arr.size == 0:
            return
        if rel_values is not None:
            rel = np.asarray(rel_values, dtype=np.float64).ravel()
            rel = rel[np.isfinite(rel)]
            if rel.size:
                self.max_rel_diff = max(self.max_rel_diff, float(np.max(rel)))
        local_max = float(np.max(arr))
        if local_max > self.max_abs_diff:
            self.max_abs_diff = local_max
        n = int(arr.size)
        cap = self._reservoir_size
        start_seen = self._seen_numeric
        self._seen_numeric += n
        # Algorithm R, drawing one independent slot per remaining stream position.
        take = min(cap - len(self._reservoir), n)
        self._reservoir.extend(arr[:take].tolist())
        if take < n:
            slots = self._rng.integers(np.arange(start_seen + take + 1, self._seen_numeric + 1))
            for i in np.flatnonzero(slots < cap):
                self._reservoir[slots[i]] = float(arr[take + i])

    def observe_scalar(self, abs_diff: float, rel_diff: float) -> None:
        if np.isfinite(abs_diff):
            self.observe_abs(np.array([abs_diff], dtype=np.float64), np.array([rel_diff], dtype=np.float64))

    def add_boundary(self, entry: dict[str, Any]) -> None:
        if len(self.threshold_boundary_diffs) < self.boundary_cap:
            self.threshold_boundary_diffs.append(_to_jsonable(entry))

    def error_distribution(self) -> dict[str, Any]:
        if self._reservoir:
            p95 = float(np.percentile(np.asarray(self._reservoir, dtype=np.float64), 95))
        else:
            p95 = 0.0
        return {
            "max_abs_diff": float(self.max_abs_diff),
            "p95_abs_diff": p95,
            "max_rel_diff": float(self.max_rel_diff),
            "observed_numeric_values": int(self._seen_numeric),
            "p95_method": "exact" if self._seen_numeric <= self._reservoir_size else f"reservoir_{self._reservoir_size}",
        }


# ---------------------------------------------------------------------------
# Input resolution / opening
# ---------------------------------------------------------------------------


@dataclass
class _Side:
    label: str
    raw_path: str
    event_single: Path | None = None
    event_shards: list[Path] | None = None
    grid_source: Path | None = None
    grid_ds: Any = None
    metadata: dict[str, Any] | None = None

    def shard_metadata(self) -> Iterator[dict[str, Any]]:
        import pyarrow.parquet as pq

        for path in self.event_shards or []:
            footer = pq.read_metadata(path).metadata or {}
            yield json.loads(footer.get(b"marine_extremes_meta", b"{}")).get("metadata", {})


def _looks_like_zarr(path: Path) -> bool:
    if not path.is_dir():
        return False
    if (path / ".zgroup").exists() or (path / ".zarray").exists() or (path / "zarr.json").exists():
        return True
    if (path / ".zmetadata").exists():
        return True
    return False


def _shard_files_in_dir(path: Path) -> list[Path]:
    files = list(path.glob("*.shard_*_of_*.parquet")) + list(path.glob("*.shard_*_of_*.pq"))
    if not files:
        files = list(path.glob("*.shard_*.parquet")) + list(path.glob("*.shard_*.pq"))
    return sorted(set(files))


def _derive_grid_candidates(path: Path) -> list[Path]:
    """Candidate grid locations derived from a base, shard, directory, or event path."""
    cands: list[Path] = []
    s = str(path)
    if ".shard_" in s:
        base = Path(s.split(".shard_", 1)[0])
        cands.extend([base, Path(str(base) + ".nc"), Path(str(base) + ".zarr"),
                      base.with_suffix(".nc"), base.with_suffix(".zarr"),
                      base.with_suffix(".mat"), base.with_suffix(".npz")])
    if path.suffix:
        stem = path.with_suffix("")
        cands.extend([stem, stem.with_suffix(".nc"), stem.with_suffix(".zarr"),
                      stem.with_suffix(".mat"), stem.with_suffix(".npz")])
        if path.suffix == "":
            cands.append(path)
    cands.extend([path, Path(str(path) + ".nc"), Path(str(path) + ".zarr"),
                  path.with_suffix(".nc"), path.with_suffix(".zarr"),
                  path.with_suffix(".mat"), path.with_suffix(".npz")])
    if path.is_dir():
        cands.extend(sorted(path.glob("*.nc")) + sorted(path.glob("*.cdf")) +
                     sorted(path.glob("*.zarr")) + sorted(path.glob("*.mat")) + sorted(path.glob("*.npz")))
        cands.extend([path.with_suffix(".nc"), path.with_suffix(".zarr")])
    # preserve order, drop duplicates
    seen: set[str] = set()
    out: list[Path] = []
    for c in cands:
        key = str(c)
        if key not in seen:
            seen.add(key)
            out.append(c)
    return out


def _find_existing_grid(candidates: Iterable[Path]) -> Path | None:
    for c in candidates:
        if c.exists():
            if c.is_dir() and not _looks_like_zarr(c):
                continue
            if c.is_file() and c.suffix.lower() in {".parquet", ".pq", ".feather", ".csv"}:
                continue
            return c
    return None


def _resolve_side(label: str, raw_path: str) -> _Side:
    side = _Side(label=label, raw_path=str(raw_path))
    p = Path(raw_path)
    grid_candidates: list[Path] = []

    if p.exists():
        if p.is_dir():
            if _looks_like_zarr(p):
                side.event_single = p
                grid_candidates.append(p)
            else:
                shards = _shard_files_in_dir(p)
                if shards:
                    side.event_shards = shards
                    grid_candidates.extend(_derive_grid_candidates(p))
                    # Prefer a grid alongside the base name in the parent or a single grid in the dir.
                    for cand in (p.with_suffix(".nc"), p.with_suffix(".zarr"),
                                 Path(str(p) + ".nc"), Path(str(p) + ".zarr")):
                        grid_candidates.insert(0, cand)
                else:
                    # Maybe a base directory containing candidate files named <...>.nc etc.
                    grid = _find_existing_grid(_derive_grid_candidates(p))
                    if grid is not None:
                        grid_candidates.append(grid)
                    # Search for event files inside (single or shards).
                    shards = sorted(p.glob("*.shard_*_of_*.parquet"))
                    if shards:
                        side.event_shards = shards
                    else:
                        ev = [q for q in sorted(p.glob("*")) if q.suffix.lower() in {".parquet", ".pq", ".feather", ".csv"}]
                        if len(ev) == 1:
                            side.event_single = ev[0]
                        elif len(ev) > 1:
                            side.event_shards = ev
        else:
            suf = p.suffix.lower()
            if suf in _EVENT_SUFFIXES:
                side.event_single = p
            else:
                side.event_single = None
            if suf in _GRID_SUFFIXES:
                grid_candidates.append(p)
            else:
                grid_candidates.extend(_derive_grid_candidates(p))
    elif any(ch in str(raw_path) for ch in "*?["):
        matches = sorted(Path(m) for m in glob.glob(str(raw_path)))
        if len(matches) > 1 or (len(matches) == 1 and ".shard_" in str(matches[0])):
            side.event_shards = matches
            grid_candidates.extend(_derive_grid_candidates(Path(str(raw_path).split("*", 1)[0])))
            # Also try grid sidecar in the directory named from the first shard's base.
            if matches:
                grid_candidates.extend(_derive_grid_candidates(matches[0]))
        elif len(matches) == 1:
            return _resolve_side(label, str(matches[0]))
    else:
        # Base-path style invocation (e.g. /out/run, /out/run.parquet).
        # First check for a shard family rooted at the given stem: this supports
        # arbitrary shard counts (1, 2, 3, 4, ...) regardless of zero padding.
        base_stem = p.with_suffix("") if p.suffix.lower() in _EVENT_SUFFIXES else p
        for parent_prefix in dict.fromkeys([str(base_stem), str(p)]):
            found = sorted({Path(m) for m in (
                glob.glob(parent_prefix + ".shard_*_of_*.parquet")
                + glob.glob(parent_prefix + ".shard_*_of_*.pq")
                + glob.glob(parent_prefix + ".shard_*.parquet")
                + glob.glob(parent_prefix + ".shard_*.pq")
            )})
            if found:
                side.event_shards = found
                break
        if side.event_shards is None:
            ev_candidates = [p] if p.suffix.lower() in _EVENT_SUFFIXES else []
            ev_candidates.extend([
                p.with_suffix(".parquet") if p.suffix else Path(str(p) + ".parquet"),
                Path(str(p) + ".parquet"),
                Path(str(base_stem) + ".shard_*_of_*.parquet"),
                Path(str(base_stem) + ".shard_*.parquet"),
                base_stem / "*.shard_*_of_*.parquet" if base_stem.is_dir() else Path(str(p) + ".noop"),
            ])
            shard_glob = None
            for cand in ev_candidates:
                if "*" in str(cand):
                    found = sorted(Path(m) for m in glob.glob(str(cand)))
                    if len(found) > 1 or (len(found) == 1 and ".shard_" in str(found[0])):
                        shard_glob = found
                        break
                    if len(found) == 1 and cand.suffix in {".parquet", ".pq"}:
                        side.event_single = found[0]
                        break
                    continue
                if cand.exists() and cand.is_file() and cand.suffix.lower() in _EVENT_SUFFIXES:
                    side.event_single = cand
                    break
            if shard_glob:
                side.event_shards = shard_glob
        grid_candidates.extend(_derive_grid_candidates(p))
        grid_candidates.extend(_derive_grid_candidates(base_stem))

    # If a single event file was found, allow sibling grids too.
    if side.event_single is not None:
        grid_candidates.extend(_derive_grid_candidates(side.event_single))
        if side.event_single.suffix.lower() in _GRID_SUFFIXES:
            grid_candidates.insert(0, side.event_single)
    # A grid path may itself be a self-contained file containing events too.
    grid_path = _find_existing_grid(grid_candidates)
    if grid_path is not None:
        side.grid_source = grid_path
        if side.event_single is None and side.event_shards is None and grid_path.suffix.lower() in _GRID_SUFFIXES:
            # Single self-contained NetCDF/Zarr/mat/npz may carry an events group/catalog.
            side.event_single = grid_path
    return side


_PACKING_ATTR_KEYS = (
    "scale_factor",
    "add_offset",
    "_FillValue",
    "missing_value",
    "valid_range",
    "valid_min",
    "valid_max",
    "_Unsigned",
)
_EXPLICIT_DECODE_KEYS = (
    "scale_factor",
    "add_offset",
    "valid_range",
    "valid_min",
    "valid_max",
    "_Unsigned",
    "missing_value",
)


def _packing_attrs(da: Any) -> dict[str, Any]:
    out = {k: v for k, v in getattr(da, "encoding", {}).items() if k in _PACKING_ATTR_KEYS}
    out.update({k: v for k, v in getattr(da, "attrs", {}).items() if k in _PACKING_ATTR_KEYS})
    return out


def _is_nan_scalar(val: Any) -> bool:
    try:
        arr = np.asarray(val)
        return arr.dtype.kind == "f" and bool(np.all(np.isnan(arr)))
    except Exception:
        return False


def _needs_packed_decode(da: Any, attrs: dict[str, Any]) -> bool:
    if any(k in attrs for k in _EXPLICIT_DECODE_KEYS):
        return True
    if "_FillValue" in attrs:
        raw_dtype = np.dtype(da.dtype)
        if raw_dtype.kind in "iu" or not _is_nan_scalar(attrs["_FillValue"]):
            return True
    return False


def _packing_signature(da: Any) -> dict[str, Any]:
    attrs = _packing_attrs(da)
    sig: dict[str, Any] = {}
    if "scale_factor" in attrs:
        sf = float(np.asarray(attrs["scale_factor"]).item())
        if sf != 1.0:
            sig["scale_factor"] = sf
    if "add_offset" in attrs:
        ao = float(np.asarray(attrs["add_offset"]).item())
        if ao != 0.0:
            sig["add_offset"] = ao
    if "_Unsigned" in attrs:
        val = str(attrs["_Unsigned"]).strip().lower()
        if val not in ("false", "0", ""):
            sig["_Unsigned"] = val
    for k in ("valid_range", "valid_min", "valid_max"):
        if k in attrs:
            sig[k] = _to_jsonable(attrs[k])
    raw_dtype = np.dtype(da.dtype)
    for k in ("_FillValue", "missing_value"):
        if k not in attrs:
            continue
        if raw_dtype.kind == "f" and not sig and _is_nan_scalar(attrs[k]):
            continue
        sig[k] = _to_jsonable(attrs[k])
    return sig


def _decoded_packed_dtype(raw_dtype: np.dtype, attrs: dict[str, Any]) -> np.dtype:
    from marine_extremes.streaming import _promote_masked_dtype

    if "scale_factor" in attrs or "add_offset" in attrs:
        parts = [np.asarray(attrs[k]).dtype for k in ("scale_factor", "add_offset") if k in attrs]
        common = np.result_type(np.float32 if raw_dtype.itemsize <= 4 else np.float64, *parts)
        return np.dtype(np.float64 if common.itemsize > 4 else np.float32)
    return _promote_masked_dtype(raw_dtype)


class _CsvCatalog:
    """Scan the CSV in file order with bounded run buffers, validating sorted pixel_idx."""

    def __init__(self, path: Path, chunk_rows: int) -> None:
        import pyarrow.csv as csv

        from marine_extremes.catalog import CSV_STANDARD_DTYPES, DATE_EVENT_COLS
        from marine_extremes.io.tabular import _CsvAdapter

        self.path = path
        self.types = {k: pa.from_numpy_dtype(v) for k, v in CSV_STANDARD_DTYPES.items()}
        self.types.update(dict.fromkeys([*DATE_EVENT_COLS, "event_type"], pa.string()))
        with csv.open_csv(path) as reader:
            self.names = names = reader.schema.names
        self.spatial_dims, mapping = _CsvAdapter._resolve_csv_spatial_cols(names)
        axes = {dim: {} for dim in mapping}
        cols = [c for coord, idx in mapping.values() for c in (coord, idx) if c]
        for coord, idx in mapping.values():
            self.types[idx] = pa.int32()
            if coord:
                self.types[coord] = pa.string()
        has_pixel = "pixel_idx" in names
        if has_pixel:
            cols.append("pixel_idx")

        # Accumulate sorted (pixel_idx, count) runs in a bounded int64 buffer, spilling to disk if huge.
        run_cap = 65_536
        buf = np.empty((run_cap, 2), dtype=np.int64)
        buf_len = 0
        spool: Any = None
        prev_pix = -1
        cur_pix = -1
        cur_cnt = 0
        max_pix = -1
        total_no_pixel = 0

        def flush_buf() -> None:
            nonlocal buf_len, spool
            if buf_len == 0:
                return
            if spool is None:
                spool = tempfile.TemporaryFile()
            spool.write(memoryview(buf[:buf_len]).cast("B"))
            buf_len = 0

        def emit_run(pix_id: int, count: int) -> None:
            nonlocal buf_len
            if buf_len == run_cap:
                flush_buf()
            buf[buf_len, 0] = pix_id
            buf[buf_len, 1] = count
            buf_len += 1

        try:
            for table in self.iter_chunks(chunk_rows, cols or names[:1]):
                if not table.num_rows:
                    continue
                for dim, (coord, idx) in mapping.items():
                    indices, first = np.unique(table[idx].to_numpy(), return_index=True)
                    values = table[coord].take(first).to_pylist() if coord else indices
                    axes[dim].update(zip(indices, values, strict=True))
                if has_pixel:
                    pix = table["pixel_idx"].to_numpy(zero_copy_only=False).astype(np.int64, copy=False)
                    if pix[0] < 0 or (prev_pix >= 0 and pix[0] < prev_pix) or bool(np.any(pix[1:] < pix[:-1])):
                        raise ValueError("CSV pixel_idx must be non-negative and sorted in non-decreasing order.")
                    changes = np.flatnonzero(pix[1:] != pix[:-1]) + 1
                    starts = np.concatenate((np.array([0], dtype=np.int64), changes))
                    ends = np.concatenate((changes, np.array([pix.size], dtype=np.int64)))
                    run_p = pix[starts]
                    run_c = ends - starts
                    start_i = 0
                    if cur_pix >= 0:
                        if int(run_p[0]) == cur_pix:
                            cur_cnt += int(run_c[0])
                            start_i = 1
                        if start_i < run_p.size:
                            emit_run(cur_pix, cur_cnt)
                            cur_pix = -1
                            cur_cnt = 0
                    if start_i < run_p.size:
                        last_i = run_p.size - 1
                        if last_i > start_i:
                            n_mid = last_i - start_i
                            pos = start_i
                            while n_mid > 0:
                                space = run_cap - buf_len
                                if space == 0:
                                    flush_buf()
                                    space = run_cap
                                take = min(n_mid, space)
                                buf[buf_len : buf_len + take, 0] = run_p[pos : pos + take]
                                buf[buf_len : buf_len + take, 1] = run_c[pos : pos + take]
                                buf_len += take
                                pos += take
                                n_mid -= take
                        cur_pix = int(run_p[last_i])
                        cur_cnt = int(run_c[last_i])
                    prev_pix = int(pix[-1])
                    if prev_pix > max_pix:
                        max_pix = prev_pix
                else:
                    total_no_pixel += table.num_rows
                    max_pix = 0

            if cur_pix >= 0:
                emit_run(cur_pix, cur_cnt)

            self.spatial_shape = tuple(int(max(axis, default=-1)) + 1 for axis in axes.values())
            self.spatial_coords = {
                dim: np.array([axis.get(i) for i in range(size)], dtype=object)
                for (dim, axis), size in zip(axes.items(), self.spatial_shape, strict=True)
            }
            self.n_pixels = max(math.prod(self.spatial_shape), max_pix + 1)
            self.grid_offsets = np.zeros(self.n_pixels + 1, dtype=np.int64)
            if has_pixel:
                if spool is not None:
                    spool.seek(0)
                    block_bytes = run_cap * 16
                    while True:
                        raw = spool.read(block_bytes)
                        if not raw:
                            break
                        pairs = np.frombuffer(raw, dtype=np.int64).reshape(-1, 2)
                        self.grid_offsets[pairs[:, 0] + 1] = pairs[:, 1]
                if buf_len > 0:
                    self.grid_offsets[buf[:buf_len, 0] + 1] = buf[:buf_len, 1]
            elif total_no_pixel:
                self.grid_offsets[1] = total_no_pixel
            self.grid_offsets.cumsum(out=self.grid_offsets)
        finally:
            if spool is not None:
                spool.close()

    def __len__(self) -> int:
        return int(self.grid_offsets[-1])

    def iter_chunks(self, chunk_rows: int, columns: Sequence[str] | None = None) -> Iterator[Any]:
        import pyarrow.csv as csv

        if columns is not None:
            columns = [name for name in columns if name in self.names]
        opts = csv.ConvertOptions(column_types=self.types, include_columns=columns)
        with csv.open_csv(self.path, convert_options=opts) as reader:
            empty = True
            for batch in reader:
                empty = False
                for start in range(0, batch.num_rows, chunk_rows):
                    yield pa.Table.from_batches([batch.slice(start, chunk_rows)])
            if empty:
                yield reader.schema.empty_table()


def _open_events(side: _Side, chunk_rows: int) -> Any:
    mx = _import_mx()
    if side.event_single is not None:
        if side.event_single.suffix.lower() == ".csv":
            return _CsvCatalog(side.event_single, chunk_rows)
        from marine_extremes import geography

        with mx.open(side.event_single) as result:
            side.metadata = result.metadata
            roles = geography.unpack_coord_roles(result.metadata.get(geography.COORD_ROLES_ATTR))
            if result.events is not None:
                result.events.apply_persisted_metadata(roles=roles)
                return result.events
            completion = result.metadata.get("shard_completion") or {}
            markers = completion.get("shard_markers")
            if (
                completion.get("status") == "complete"
                and isinstance(markers, list)
                and markers
                and all(isinstance(m, dict) and m.get("companion_parquet") for m in markers)
            ):
                side.event_shards = [Path(m["companion_parquet"]) for m in markers]
                cat = mx.open_shards([str(p) for p in side.event_shards])
                cat.apply_persisted_metadata(roles=roles)
                return cat
            raise ValueError("Missing event catalog")
    if side.event_shards:
        return mx.open_shards([str(p) for p in side.event_shards])
    raise FileNotFoundError(f"No event catalog found for {side.label} input '{side.raw_path}'")


def _open_grid(side: _Side) -> Any:
    if side.grid_ds is not None:
        return side.grid_ds
    if side.grid_source is None:
        return None
    path = Path(side.grid_source)
    import xarray as xr

    suf = path.suffix.lower()
    if suf == ".zarr" or _looks_like_zarr(path):
        ds = xr.open_zarr(path, consolidated=False, mask_and_scale=False)
    elif suf in {".nc", ".nc4", ".cdf"}:
        ds = xr.open_dataset(path, mask_and_scale=False)
    else:
        # MATLAB / NPZ grids: reuse package adapter if available.
        from marine_extremes.io import open_single_file

        ds, _cat, _meta, _closers = open_single_file(path)
        if ds is None:
            return None
    aux = [name for name, var in ds.data_vars.items()
           if name in {"lat", "lon", "latitude", "longitude"}
           or var.attrs.get("standard_name") in {"latitude", "longitude"}]
    if aux:
        ds = ds.set_coords(aux)
    if path != side.event_single:
        from marine_extremes import geography

        metadata = json.loads(ds.attrs.get("marine_extremes_metadata_json", "{}"))
        if "_geography" in metadata:
            ds = geography.restore_coords(ds.assign_attrs(_geography=metadata["_geography"]))
    side.grid_ds = ds
    return ds


def _normalized_grid(ds: Any) -> Any:
    """Return a shallow view with legacy variable aliases normalized (seas -> clim)."""
    rename = {}
    existing = set(ds.data_vars) | set(ds.coords)
    for name in list(existing):
        canon = _canonical_grid_name(name)
        if canon != name and canon not in existing:
            rename[name] = canon
    if rename:
        return ds.rename(rename)
    return ds


def _close_side(side: _Side) -> None:
    if side.grid_ds is not None:
        try:
            side.grid_ds.close()
        except Exception:
            pass
        side.grid_ds = None


# ---------------------------------------------------------------------------
# Generic comparison helpers
# ---------------------------------------------------------------------------


def _schema_of_catalog(cat: Any) -> Any:
    # EventCatalog exposes iter_chunks; schema is the first chunk's (possibly empty) schema.
    for chunk in cat.iter_chunks(chunk_rows=1):
        return chunk.schema.remove_metadata() if hasattr(chunk.schema, "remove_metadata") else chunk.schema
    return None


def _compare_event_schema(ref_cat: Any, cand_cat: Any, diag: _Diagnostics) -> None:
    diag.section("event_schema")["checked"] = 1
    ref_schema = _schema_of_catalog(ref_cat)
    cand_schema = _schema_of_catalog(cand_cat)
    if ref_schema is None or cand_schema is None:
        if (ref_schema is None) != (cand_schema is None):
            diag.add_structural("event_schema", {
                "column": "<schema>",
                "ref": None if ref_schema is None else str(ref_schema),
                "cand": None if cand_schema is None else str(cand_schema),
            })
        return
    ref_fields = list(ref_schema)
    cand_fields = list(cand_schema)
    ref_map = {f.name: f for f in ref_fields}
    cand_map = {f.name: f for f in cand_fields}
    all_names = list(dict.fromkeys([f.name for f in ref_fields] + [f.name for f in cand_fields]))
    for name in all_names:
        rf = ref_map.get(name)
        cf = cand_map.get(name)
        if rf is None:
            diag.add_structural("event_schema", {
                "column": name, "ref": "<missing>", "cand": str(cf.type),
            })
        elif cf is None:
            diag.add_structural("event_schema", {
                "column": name, "ref": str(rf.type), "cand": "<missing>",
            })
        elif rf.type != cf.type:
            diag.add_structural("event_schema", {
                "column": name, "ref": str(rf.type), "cand": str(cf.type),
            })


def _compare_spatial_coords(ref_vals: dict[str, np.ndarray], cand_vals: dict[str, np.ndarray],
                            diag: _Diagnostics, section: str = "spatial_coords") -> None:
    all_keys = list(dict.fromkeys(list(ref_vals) + list(cand_vals)))
    for key in all_keys:
        diag.section(section)["checked"] += 1
        if key not in ref_vals:
            diag.add_structural(section, {"column": key, "ref": "<missing>", "cand": f"array{np.shape(cand_vals[key])}"})
            continue
        if key not in cand_vals:
            diag.add_structural(section, {"column": key, "ref": f"array{np.shape(ref_vals[key])}", "cand": "<missing>"})
            continue
        a = np.asarray(ref_vals[key])
        b = np.asarray(cand_vals[key])
        if a.shape != b.shape:
            diag.add_structural(section, {"column": key, "ref": f"shape={a.shape}", "cand": f"shape={b.shape}"})
            continue
        if a.dtype.kind in "iub" and b.dtype.kind in "iub":
            # Integer coordinates compare exactly: float64 would merge values above 2**53.
            bad = a.ravel() != b.ravel()
            if np.any(bad):
                bad_flat = np.flatnonzero(bad)
                for idx in bad_flat[:1000]:
                    diag.add_diff(section, {
                        "column": key, "index": int(idx),
                        "ref": _to_jsonable(a.ravel()[idx]), "cand": _to_jsonable(b.ravel()[idx]),
                    })
                if bad_flat.size > 1000:
                    extra = int(bad_flat.size - 1000)
                    diag.diff_count += extra
                    diag.section(section)["diffs"] += extra
        elif a.dtype.kind in "biufc" and b.dtype.kind in "biufc":
            af = a.astype(np.float64)
            bf = b.astype(np.float64)
            both_nan = np.isnan(af) & np.isnan(bf)
            equal = (af == bf) | both_nan
            bad = ~equal
            if np.any(bad):
                bad_flat = np.flatnonzero(bad.ravel())
                for idx in bad_flat[:1000]:
                    diag.add_diff(section, {
                        "column": key, "index": int(idx),
                        "ref": _to_jsonable(a.ravel()[idx]), "cand": _to_jsonable(b.ravel()[idx]),
                    })
                if bad_flat.size > 1000:
                    extra = int(bad_flat.size - 1000)
                    diag.diff_count += extra
                    diag.section(section)["diffs"] += extra
        else:
            flat_a = a.ravel()
            flat_b = b.ravel()
            for i in range(flat_a.size):
                same = flat_a[i] == flat_b[i]
                if isinstance(flat_a[i], (float, np.floating)) and isinstance(flat_b[i], (float, np.floating)):
                    same = same or (np.isnan(flat_a[i]) and np.isnan(flat_b[i]))
                if not same:
                    diag.add_diff(section, {
                        "column": key, "index": i,
                        "ref": _to_jsonable(flat_a[i]), "cand": _to_jsonable(flat_b[i]),
                    })


def _spatial_shape_coords_from_catalog(cat: Any) -> tuple[tuple[str, ...], tuple[int, ...], dict[str, np.ndarray]]:
    return tuple(cat.spatial_dims), tuple(int(x) for x in cat.spatial_shape), {
        k: np.asarray(v) for k, v in cat.spatial_coords.items()
    }


def _compare_coords(ref: Any, cand: Any, diag: _Diagnostics, section: str, limit: int) -> None:
    for name in dict.fromkeys([*ref, *cand]):
        if name not in ref or name not in cand:
            diag.add_structural(section, {"column": name, "ref": name in ref, "cand": name in cand})
            continue
        a, b = ref[name], cand[name]

        def signature(var: Any) -> tuple[Any, ...]:
            keys = ("standard_name", "axis", "units", "calendar")
            return (var.dims, var.shape, *(var.attrs.get(k, var.encoding.get(k)) for k in keys))

        if signature(a) != signature(b):
            diag.add_structural(section, {"column": name, "ref": signature(a), "cand": signature(b)})
            continue
        # Packed coordinates (scale_factor/add_offset) must decode identically on both sides.
        packs = (_packing_attrs(a), _packing_attrs(b))
        if _packing_signature(a) != _packing_signature(b):
            diag.add_structural(section, {"column": f"{name}:decoding", "ref": _packing_signature(a), "cand": _packing_signature(b)})
            continue
        decodes = tuple(_needs_packed_decode(var, pack) for var, pack in zip((a, b), packs, strict=True))
        for _, slices in _iter_chunk_slices(a.shape, limit):
            vals = []
            for var, pack, packed in zip((a, b), packs, decodes, strict=True):
                v = np.asarray(var[slices].values)
                if packed:
                    from marine_extremes.streaming import _decode_packed as decode_packed

                    v = decode_packed(v, attrs=pack, dtype=_decoded_packed_dtype(np.dtype(var.dtype), pack))
                vals.append(v)
            _compare_spatial_coords({name: vals[0]}, {name: vals[1]}, diag, section)


def _compare_grid_metadata(ref_ds: Any, cand_ds: Any, diag: _Diagnostics, limit: int) -> None:
    """Count-level grid schema/shape/coord comparison."""
    if ref_ds is None and cand_ds is None:
        return
    if ref_ds is None or cand_ds is None:
        diag.add_structural("grid_presence", {
            "column": "<dataset>",
            "ref": "present" if ref_ds is not None else "<missing>",
            "cand": "present" if cand_ds is not None else "<missing>",
        })
        return
    ref_ds = _normalized_grid(ref_ds)
    cand_ds = _normalized_grid(cand_ds)
    ref_vars = list(ref_ds.data_vars)
    cand_vars = list(cand_ds.data_vars)
    diag.section("grid_schema")["checked"] = len(set(ref_vars) | set(cand_vars))
    for name in dict.fromkeys(ref_vars + cand_vars):
        if name not in ref_ds.data_vars:
            diag.add_structural("grid_schema", {"column": name, "ref": "<missing>", "cand": str(cand_ds[name].dims)})
            continue
        if name not in cand_ds.data_vars:
            diag.add_structural("grid_schema", {"column": name, "ref": str(ref_ds[name].dims), "cand": "<missing>"})
            continue
        rv = ref_ds[name]
        cv = cand_ds[name]
        if tuple(rv.dims) != tuple(cv.dims):
            diag.add_structural("grid_schema", {"column": name, "ref": f"dims={rv.dims}", "cand": f"dims={cv.dims}"})
        elif tuple(rv.shape) != tuple(cv.shape):
            diag.add_structural("grid_schema", {"column": name, "ref": f"shape={rv.shape}", "cand": f"shape={cv.shape}"})
        if np.dtype(rv.dtype) != np.dtype(cv.dtype):
            diag.add_structural("grid_schema", {
                "column": name, "ref": f"dtype={rv.dtype}", "cand": f"dtype={cv.dtype}",
            })
        r_sig, c_sig = _packing_signature(rv), _packing_signature(cv)
        if r_sig != c_sig:
            diag.add_structural("grid_schema", {
                "column": f"{name}:decoding", "ref": r_sig, "cand": c_sig,
            })
    _compare_coords(ref_ds.coords, cand_ds.coords, diag, "grid_coords", limit)


def _compare_catalog_spatial(ref_cat: Any, cand_cat: Any, diag: _Diagnostics, limit: int) -> None:
    _compare_coords(getattr(ref_cat, "geographic_coords", {}), getattr(cand_cat, "geographic_coords", {}),
                    diag, "geographic_coords", limit)
    roles = [getattr(cat, "coord_roles", {}) for cat in (ref_cat, cand_cat)]
    if roles[0] != roles[1]:
        diag.add_structural("spatial_coords", {"column": "coord_roles", "ref": roles[0], "cand": roles[1]})
    ref_dims, ref_shape, ref_coords = _spatial_shape_coords_from_catalog(ref_cat)
    cand_dims, cand_shape, cand_coords = _spatial_shape_coords_from_catalog(cand_cat)
    diag.section("spatial_shape")["checked"] = 1
    if ref_dims != cand_dims or ref_shape != cand_shape:
        diag.add_structural("spatial_shape", {
            "column": "spatial",
            "ref": {"dims": ref_dims, "shape": ref_shape},
            "cand": {"dims": cand_dims, "shape": cand_shape},
        })
    _compare_spatial_coords(ref_coords, cand_coords, diag, section="spatial_coords")


def _compare_csr(ref_cat: Any, cand_cat: Any, diag: _Diagnostics) -> None:
    diag.section("csr_grid_offsets")["checked"] = 1
    a = np.asarray(ref_cat.grid_offsets)
    b = np.asarray(cand_cat.grid_offsets)
    if a.ndim != 1 or b.ndim != 1 or a.shape != b.shape:
        diag.add_structural("csr_grid_offsets", {
            "column": "grid_offsets", "ref": f"shape={a.shape}", "cand": f"shape={b.shape}",
        })
        return
    if a.size == 0:
        return
    first = None
    mismatches = 0
    block = 1_000_000
    for start in range(0, a.size, block):
        bad = a[start : start + block] != b[start : start + block]
        count = np.count_nonzero(bad)
        if count and first is None:
            first = start + int(np.argmax(bad))
        mismatches += count
    if first is not None:
        pixel = max(0, first - 1)
        diag.add_diff("csr_grid_offsets", {
            "column": "grid_offsets", "index": first, "pixel": pixel,
            "ref": int(a[first]), "cand": int(b[first]),
        })
        extra = mismatches - 1
        if extra:
            diag.diff_count += extra
            diag.section("csr_grid_offsets")["diffs"] += extra
    # Terminal invariants (catalog constructors already validate, check explicitly here).
    if int(a[-1]) != len(ref_cat):
        diag.add_structural("csr_grid_offsets", {
            "column": "grid_offsets[-1]", "ref": int(a[-1]), "cand": len(ref_cat),
        })
    if int(b[-1]) != len(cand_cat):
        diag.add_structural("csr_grid_offsets", {
            "column": "grid_offsets[-1]", "ref": len(cand_cat), "cand": int(b[-1]),
        })


def _event_type_breakdown(cat: Any, chunk_rows: int) -> dict[str, int]:
    counts: Counter[str] = Counter()
    for chunk in cat.iter_chunks(chunk_rows=chunk_rows, columns=["event_type"]):
        if "event_type" in chunk.column_names:
            for pair in pc.value_counts(chunk.column("event_type")).to_pylist():
                counts[str(_to_jsonable(pair["values"]))] += pair["counts"]
    return dict(sorted(counts.items()))


def _compare_event_counts(ref_cat: Any, cand_cat: Any, diag: _Diagnostics, chunk_rows: int) -> None:
    diag.section("event_count")["checked"] = 1
    rn = len(ref_cat)
    cn = len(cand_cat)
    if rn != cn:
        diag.add_diff("event_count", {"column": "n_events", "row": None, "pixel": None, "ref": rn, "cand": cn})
    rb = _event_type_breakdown(ref_cat, chunk_rows)
    cb = _event_type_breakdown(cand_cat, chunk_rows)
    diag.section("event_type_breakdown")["checked"] = 1
    if rb != cb:
        for key in sorted(set(rb) | set(cb)):
            if rb.get(key, 0) != cb.get(key, 0):
                diag.add_diff("event_type_breakdown", {
                    "column": "event_type", "row": None, "pixel": None,
                    "event_type": key, "ref": rb.get(key, 0), "cand": cb.get(key, 0),
                })


# ---------------------------------------------------------------------------
# Row comparison (spot + event streaming)
# ---------------------------------------------------------------------------


def _is_float_arrow_type(dtype: Any) -> bool:
    if pa is None:
        return False
    return pa.types.is_floating(dtype) or pa.types.is_decimal(dtype)


def _compare_column_values(
    column: str,
    ref_vals: np.ndarray,
    cand_vals: np.ndarray,
    *,
    float_col: bool,
    atol: float,
    rtol: float,
    diag: _Diagnostics,
    row_ids: np.ndarray,
    pixel_ids: np.ndarray | None,
    section: str,
    emit_matches: bool = True,
) -> None:
    """Compare one column across a bounded block of rows."""
    if len(ref_vals) == 0:
        return
    if float_col:
        a = np.asarray(ref_vals, dtype=np.float64)
        b = np.asarray(cand_vals, dtype=np.float64)
        nan_a = np.isnan(a)
        nan_b = np.isnan(b)
        both_nan = nan_a & nan_b
        finite_pair = np.isfinite(a) & np.isfinite(b)
        # equal values including matching infinities
        exact_equal = (a == b) | both_nan
        diff = np.abs(a - b)
        allowed = atol + rtol * np.abs(a)
        mismatch = ~(exact_equal | (finite_pair & (diff <= allowed)))
        if emit_matches and np.any(finite_pair):
            safe_denom = np.where(np.abs(a) > 0.0, np.abs(a), np.nan)
            rel = np.where(finite_pair, diff / safe_denom, 0.0)
            rel = np.where(finite_pair & (np.abs(a) == 0.0), np.where(diff > 0.0, np.inf, 0.0), rel)
            diag.observe_abs(diff[finite_pair], rel[finite_pair])
        bad_idx = np.flatnonzero(mismatch)
        if bad_idx.size:
            for idx in bad_idx:
                i = int(idx)
                row = int(row_ids[i])
                pix = None if pixel_ids is None else int(pixel_ids[i])
                d = float(diff[i]) if finite_pair[i] else None
                tol = float(allowed[i]) if finite_pair[i] else 0.0
                diag.add_diff(section, {
                    "column": column, "row": row, "pixel": pix,
                    "ref": _to_jsonable(a[i]), "cand": _to_jsonable(b[i]),
                    "abs_diff": d, "tolerance": tol,
                })
                if column in _BOUNDARY_EVENT_COLUMNS:
                    near = (d is not None and d <= max(2.0 * tol, 1e-6)) or (
                        abs(a[i]) <= 1e-6 or abs(b[i]) <= 1e-6
                    ) or (a[i] == 0.0 or b[i] == 0.0 or (np.isfinite(a[i]) and np.isfinite(b[i]) and np.sign(a[i]) != np.sign(b[i])))
                    if near:
                        diag.add_boundary({
                            "kind": "event_threshold_boundary",
                            "section": section,
                            "column": column,
                            "row": row,
                            "pixel": pix,
                            "ref": _to_jsonable(a[i]),
                            "cand": _to_jsonable(b[i]),
                            "abs_diff": d,
                            "tolerance": tol,
                        })
    else:
        # exact columns: handle pandas Series for dates/strings/nullables/timestamps
        import pandas as pd

        sa = ref_vals if isinstance(ref_vals, pd.Series) else pd.Series(ref_vals)
        sb = cand_vals if isinstance(cand_vals, pd.Series) else pd.Series(cand_vals)
        same = sa.eq(sb) | (sa.isna() & sb.isna())
        bad_idx = np.flatnonzero(~same.fillna(False).to_numpy())
        if bad_idx.size:
            for idx in bad_idx:
                i = int(idx)
                row = int(row_ids[i])
                pix = None if pixel_ids is None else int(pixel_ids[i])
                diag.add_diff(section, {
                    "column": column, "row": row, "pixel": pix,
                    "ref": _to_jsonable(sa.iloc[i]), "cand": _to_jsonable(sb.iloc[i]),
                })


def _compare_dataframes(
    ref_df: Any,
    cand_df: Any,
    *,
    float_columns: set[str],
    atol: float,
    rtol: float,
    diag: _Diagnostics,
    section: str = "events",
    row_base: int = 0,
) -> int:
    """Compare aligned pandas frames; returns number of rows examined."""
    import pandas as pd

    n = min(len(ref_df), len(cand_df))
    if len(ref_df) != len(cand_df):
        diag.add_diff(section, {
            "column": "<row_count>", "row": int(row_base + n), "pixel": None,
            "ref": int(len(ref_df)), "cand": int(len(cand_df)),
        })
    if n == 0:
        return 0
    ref_df = ref_df.reset_index(drop=True)
    cand_df = cand_df.reset_index(drop=True)
    if "pixel_idx" in ref_df.columns:
        pixel_ids = ref_df["pixel_idx"].to_numpy(dtype=np.int64)
    else:
        pixel_ids = None
    row_ids = np.arange(row_base, row_base + n, dtype=np.int64)
    all_cols = list(dict.fromkeys(list(ref_df.columns) + list(cand_df.columns)))
    for col in all_cols:
        if col not in ref_df.columns or col not in cand_df.columns:
            diag.add_structural(section, {
                "column": col, "row": row_base, "pixel": None,
                "ref": "<present>" if col in ref_df.columns else "<missing>",
                "cand": "<present>" if col in cand_df.columns else "<missing>",
            })
            continue
        rv = ref_df[col]
        cv = cand_df[col]
        is_float = (col in float_columns) or (
            pd.api.types.is_float_dtype(rv.dtype) and pd.api.types.is_float_dtype(cv.dtype)
        )
        _compare_column_values(
            col, rv.to_numpy(), cv.to_numpy(), float_col=is_float,
            atol=atol, rtol=rtol, diag=diag, row_ids=row_ids,
            pixel_ids=pixel_ids, section=section,
        )
    return n


def _aligned_arrow_pairs(ref_cat: Any, cand_cat: Any, chunk_rows: int) -> Iterator[tuple[int, Any, Any]]:
    """Yield row-aligned Arrow table slices from two chunked catalogs (bounded memory)."""
    ref_iter = iter(ref_cat.iter_chunks(chunk_rows=chunk_rows))
    cand_iter = iter(cand_cat.iter_chunks(chunk_rows=chunk_rows))

    def next_nonempty(it: Iterator[Any]) -> Any | None:
        for table in it:
            if table.num_rows > 0:
                return table
        return None

    br = next_nonempty(ref_iter)
    bc = next_nonempty(cand_iter)
    base = 0
    while br is not None and bc is not None:
        n = min(br.num_rows, bc.num_rows)
        yield base, br.slice(0, n), bc.slice(0, n)
        base += n
        br = br.slice(n) if br.num_rows > n else next_nonempty(ref_iter)
        bc = bc.slice(n) if bc.num_rows > n else next_nonempty(cand_iter)


def _float_event_columns(cat: Any) -> set[str]:
    schema = _schema_of_catalog(cat)
    if schema is None or pa is None:
        return set()
    return {f.name for f in schema if _is_float_arrow_type(f.type)}


def _compare_all_event_rows(ref_cat: Any, cand_cat: Any, diag: _Diagnostics,
                            atol: float, rtol: float, chunk_rows: int,
                            metadata: dict[str, Any] | None = None) -> int:
    ref_float_cols = _float_event_columns(ref_cat)
    scanned = 0
    metadata = metadata or {}
    start = int(metadata.get("shard_flat_start", 0))
    end = int(metadata.get("shard_flat_end", cand_cat.n_pixels))
    origin = start if metadata.get("shard_outer_start") is not None else 0
    offsets = cand_cat.grid_offsets
    for base, rt, ct in _aligned_arrow_pairs(ref_cat, cand_cat, chunk_rows):
        rdf = rt.to_pandas()
        cdf = ct.to_pandas()
        # verify candidate pixel order/bounds alongside value comparisons
        if "pixel_idx" in cdf.columns and len(cdf):
            pix = cdf["pixel_idx"].to_numpy(dtype=np.int64)
            local = pix - origin
            rows = np.arange(base, base + pix.size)
            expected = np.searchsorted(offsets, rows, side="right") - 1
            bad = np.flatnonzero((pix < start) | (pix >= end) | (local != expected))
            if bad.size:
                i = int(bad[0])
                diag.add_structural("event_order", {
                    "column": "pixel_idx", "row": base + i, "pixel": int(pix[i]),
                    "ref": int(expected[i] + origin), "cand": int(pix[i]),
                })
        n = _compare_dataframes(
            rdf, cdf, float_columns=ref_float_cols, atol=atol, rtol=rtol,
            diag=diag, section="events", row_base=base,
        )
        scanned += n
    diag.section("events")["checked"] = scanned
    return scanned


# ---------------------------------------------------------------------------
# Sampling (spot)
# ---------------------------------------------------------------------------


def _sample_pixels(n_pixels: int, max_spots: int, seed: int, extra: Sequence[int] = ()) -> list[int]:
    if n_pixels <= 0:
        return []
    selected = {int(p) for p in extra if 0 <= p < n_pixels}
    target = min(n_pixels, max_spots)
    for p in (0, n_pixels - 1, n_pixels // 2, n_pixels // 4, 3 * n_pixels // 4, n_pixels // 8, 7 * n_pixels // 8):
        if len(selected) >= target:
            break
        selected.add(p)
    rng = np.random.default_rng(seed)
    while len(selected) < target:
        selected.add(int(rng.integers(n_pixels)))
    return sorted(selected)


def _shard_seams(side: _Side, cat: Any) -> tuple[list[int], list[int], int]:
    """Return (boundary row indices, boundary pixel indices, number of shard boundaries)."""
    store = getattr(cat, "_store", None)
    paths = list(getattr(store, "paths", []) or [])
    ends = list(getattr(store, "ends", []) or [])
    if not paths:
        return [], [], 0
    boundary_rows: set[int] = {0, max(0, len(cat) - 1)} if len(cat) else set()
    for end in ends[:-1]:
        if 0 <= end < len(cat):
            boundary_rows.add(int(end))
        if 0 <= end - 1 < len(cat):
            boundary_rows.add(int(end - 1))
    boundary_pixels: set[int] = set()
    for meta in side.shard_metadata():
        end = int(meta["shard_flat_end"])
        if 0 < end < cat.n_pixels:
            boundary_pixels.update((end - 1, end))
    return sorted(boundary_rows), sorted(boundary_pixels), max(0, len(paths) - 1)


def _compare_spots(
    ref_cat: Any, cand_cat: Any, rows: list[int], pixels: list[int], diag: _Diagnostics,
    atol: float, rtol: float, chunk_rows: int,
) -> int:
    """Compare the union of sorted row targets and complete CSR intervals once."""
    floats = _float_event_columns(ref_cat)
    ranges = [(int(ref_cat.grid_offsets[p]), int(ref_cat.grid_offsets[p + 1])) for p in pixels]
    ranges.extend((r, r + 1) for r in rows)
    intervals: list[tuple[int, int]] = []
    for start, stop in sorted(ranges):
        if start == stop:
            continue
        if intervals and start <= intervals[-1][1]:
            intervals[-1] = (intervals[-1][0], max(stop, intervals[-1][1]))
        else:
            intervals.append((start, stop))
    scanned = 0
    pos = 0
    for base, rt, ct in _aligned_arrow_pairs(ref_cat, cand_cat, chunk_rows):
        end = base + rt.num_rows
        while pos < len(intervals) and intervals[pos][0] < end:
            lo, hi = intervals[pos]
            start = max(lo, base)
            length = min(hi, end) - start
            scanned += _compare_dataframes(
                rt.slice(start - base, length).to_pandas(), ct.slice(start - base, length).to_pandas(),
                float_columns=floats, atol=atol, rtol=rtol, diag=diag, section="spot_rows", row_base=start,
            )
            if hi > end:
                break
            pos += 1
        if pos == len(intervals):
            break
    if pos < len(intervals):
        diag.add_structural("spot_rows", {"column": "<incomplete scan>", "row": intervals[pos][0]})
    diag.section("spot_rows")["checked"] = scanned
    return scanned


def _spot_row_candidates(n: int, max_spot_rows: int = 2048) -> list[int]:
    if n <= 0 or max_spot_rows <= 0:
        return []
    if n <= max_spot_rows:
        return list(range(n))
    idx = {0, n - 1, n // 2, n // 4, (3 * n) // 4}
    for k in range(min(max_spot_rows, 4096)):
        idx.add((k * (n - 1)) // max(1, max_spot_rows - 1))
    return sorted(i for i in idx if 0 <= i < n)


# ---------------------------------------------------------------------------
# Grid array comparison
# ---------------------------------------------------------------------------


def _iter_chunk_slices(shape: tuple[int, ...], target_elements: int) -> Iterator[tuple[tuple[int, ...], tuple[slice, ...]]]:
    if target_elements < 1:
        raise ValueError("target_elements must be positive")
    if 0 in shape:
        return
    steps = [1] * len(shape)
    for i in reversed(range(len(shape))):
        steps[i] = min(shape[i], target_elements)
        target_elements //= steps[i]
    blocks = tuple((size - 1) // step + 1 for size, step in zip(shape, steps, strict=True))
    for index in np.ndindex(blocks):
        start = tuple(i * step for i, step in zip(index, steps, strict=True))
        yield start, tuple(slice(i, min(i + step, size)) for i, step, size in zip(start, steps, shape, strict=True))


def _flat_index_to_tuple(flat: int, shape: tuple[int, ...]) -> tuple[int, ...]:
    if not shape:
        return ()
    return tuple(int(x) for x in np.unravel_index(int(flat), shape))


def _compare_grid_array(
    ref_da: Any, cand_da: Any, name: str, diag: _Diagnostics,
    atol: float, rtol: float, chunk_elements: int,
    spatial_dims: tuple[str, ...], spatial_shape: tuple[int, ...],
) -> None:
    rshape = tuple(ref_da.shape)
    cshape = tuple(cand_da.shape)
    if rshape != cshape or tuple(ref_da.dims) != tuple(cand_da.dims):
        diag.add_structural("grid_values", {
            "column": name, "ref": f"dims={ref_da.dims},shape={rshape}",
            "cand": f"dims={cand_da.dims},shape={cshape}",
        })
        return
    rdtype = np.dtype(ref_da.dtype)
    cdtype = np.dtype(cand_da.dtype)
    r_pack = _packing_attrs(ref_da)
    c_pack = _packing_attrs(cand_da)
    r_decode = _needs_packed_decode(ref_da, r_pack)
    c_decode = _needs_packed_decode(cand_da, c_pack)
    eff_rdtype = _decoded_packed_dtype(rdtype, r_pack) if r_decode else rdtype
    eff_cdtype = _decoded_packed_dtype(cdtype, c_pack) if c_decode else cdtype
    is_float = eff_rdtype.kind in "fc" and eff_cdtype.kind in "fc"
    if (eff_rdtype.kind in "biufc") != (eff_cdtype.kind in "biufc"):
        diag.add_structural("grid_values", {
            "column": name, "ref": f"dtype={eff_rdtype}", "cand": f"dtype={eff_cdtype}",
        })
        return
    if not is_float and eff_rdtype != eff_cdtype:
        diag.add_structural("grid_values", {
            "column": name, "ref": f"dtype={eff_rdtype}", "cand": f"dtype={eff_cdtype}",
        })

    decode_packed = None
    if r_decode or c_decode:
        from marine_extremes.streaming import _decode_packed as decode_packed

    dims = tuple(ref_da.dims)
    spatial_positions = [dims.index(d) for d in spatial_dims if d in dims]
    has_full_spatial = len(spatial_positions) == len(spatial_dims) and len(spatial_dims) > 0

    for _start_idx, slices in _iter_chunk_slices(rshape, chunk_elements):
        if rshape:
            sel = {d: sl for d, sl in zip(dims, slices, strict=True)}
            a = np.asarray(ref_da.isel(sel).values)
            b = np.asarray(cand_da.isel(sel).values)
        else:
            a = np.asarray(ref_da.values)
            b = np.asarray(cand_da.values)
        if r_decode:
            assert decode_packed is not None
            a = decode_packed(a, attrs=r_pack, dtype=eff_rdtype)
        if c_decode:
            assert decode_packed is not None
            b = decode_packed(b, attrs=c_pack, dtype=eff_cdtype)
        section = diag.section("grid_values")
        section["checked"] += a.size
        if a.size:
            variables = section.setdefault("variables", {})
            variables[name] = variables.get(name, 0) + a.size
        if is_float:
            af = a.astype(np.float64, copy=False)
            bf = b.astype(np.float64, copy=False)
            nan_a = np.isnan(af)
            nan_b = np.isnan(bf)
            both_nan = nan_a & nan_b
            finite_pair = np.isfinite(af) & np.isfinite(bf)
            exact_equal = (af == bf)
            diff = np.abs(af - bf)
            allowed = atol + rtol * np.abs(af)
            within = finite_pair & (diff <= allowed)
            mismatch = ~(both_nan | (exact_equal & ~nan_a & ~nan_b) | within)
            if np.any(finite_pair):
                safe_abs = np.abs(af)
                with np.errstate(divide="ignore", invalid="ignore"):
                    rel = np.where(finite_pair & (safe_abs > 0), diff / safe_abs, 0.0)
                    rel = np.where(finite_pair & (safe_abs == 0), np.where(diff > 0, np.inf, 0.0), rel)
                diag.observe_abs(diff[finite_pair].ravel(), rel[finite_pair].ravel())
            if np.any(mismatch):
                bad_flat = np.flatnonzero(mismatch.ravel())
                extra = int(bad_flat.size - 1)
                # Find first mismatch and report exact multi-index + pixel.
                first_flat = int(bad_flat[0])
                local_tuple = _flat_index_to_tuple(first_flat, tuple(a.shape))
                global_tuple = tuple(int(s.start + local_tuple[i]) if isinstance(s, slice) and s.start is not None
                                     else int(local_tuple[i]) for i, s in enumerate(slices)) if rshape else ()
                pix = None
                if has_full_spatial:
                    spatial_tuple = tuple(global_tuple[pos] for pos in spatial_positions)
                    try:
                        pix = int(np.ravel_multi_index(spatial_tuple, spatial_shape))
                    except Exception:
                        pix = None
                d = float(diff.ravel()[first_flat]) if finite_pair.ravel()[first_flat] else None
                tol = float(allowed.ravel()[first_flat]) if finite_pair.ravel()[first_flat] else 0.0
                diag.add_diff("grid_values", {
                    "column": name, "pixel": pix, "index": list(global_tuple),
                    "ref": _to_jsonable(a.ravel()[first_flat]),
                    "cand": _to_jsonable(b.ravel()[first_flat]),
                    "abs_diff": d, "tolerance": tol,
                })
                if extra:
                    diag.diff_count += extra
                    diag.section("grid_values")["diffs"] += extra
                if name in _THRESHOLD_GRID_COLUMNS:
                    for flat_i in bad_flat[: max(0, diag.boundary_cap - len(diag.threshold_boundary_diffs))]:
                        lt = _flat_index_to_tuple(int(flat_i), tuple(a.shape))
                        gt = tuple(int(s.start + lt[i]) if isinstance(s, slice) and s.start is not None
                                   else int(lt[i]) for i, s in enumerate(slices)) if rshape else ()
                        pp = None
                        if has_full_spatial:
                            try:
                                pp = int(np.ravel_multi_index(tuple(gt[pos] for pos in spatial_positions), spatial_shape))
                            except Exception:
                                pp = None
                        diag.add_boundary({
                            "kind": "grid_threshold_diff",
                            "section": "grid_values",
                            "column": name,
                            "pixel": pp,
                            "index": list(gt),
                            "ref": _to_jsonable(a.ravel()[int(flat_i)]),
                            "cand": _to_jsonable(b.ravel()[int(flat_i)]),
                            "abs_diff": float(diff.ravel()[int(flat_i)]) if finite_pair.ravel()[int(flat_i)] else None,
                        })
        else:
            # integer / bool / string arrays compare exact with null support
            if a.dtype.kind in "biufc" and b.dtype.kind in "biufc":
                mismatch = a != b
                if np.any(mismatch):
                    flat = np.flatnonzero(mismatch.ravel())
                    for flat_i in flat[:1000]:
                        lt = _flat_index_to_tuple(int(flat_i), tuple(a.shape))
                        gt = tuple(int(s.start + lt[i]) if isinstance(s, slice) and s.start is not None
                                   else int(lt[i]) for i, s in enumerate(slices)) if rshape else ()
                        pix = None
                        if has_full_spatial:
                            try:
                                pix = int(np.ravel_multi_index(tuple(gt[pos] for pos in spatial_positions), spatial_shape))
                            except Exception:
                                pix = None
                        diag.add_diff("grid_values", {
                            "column": name, "pixel": pix, "index": list(gt),
                            "ref": _to_jsonable(a.ravel()[int(flat_i)]),
                            "cand": _to_jsonable(b.ravel()[int(flat_i)]),
                        })
                    if flat.size > 1000:
                        diag.diff_count += int(flat.size - 1000)
                        diag.section("grid_values")["diffs"] += int(flat.size - 1000)
            else:
                import pandas as pd

                sa = pd.Series(a.ravel())
                sb = pd.Series(b.ravel())
                same = (sa.eq(sb) | (sa.isna() & sb.isna())).fillna(False).to_numpy()
                if not np.all(same):
                    flat = np.flatnonzero(~same)
                    for flat_i in flat[:1000]:
                        lt = _flat_index_to_tuple(int(flat_i), tuple(a.shape))
                        gt = tuple(int(s.start + lt[i]) if isinstance(s, slice) and s.start is not None
                                   else int(lt[i]) for i, s in enumerate(slices)) if rshape else ()
                        diag.add_diff("grid_values", {
                            "column": name, "pixel": None, "index": list(gt),
                            "ref": _to_jsonable(a.ravel()[int(flat_i)]),
                            "cand": _to_jsonable(b.ravel()[int(flat_i)]),
                        })
                    if flat.size > 1000:
                        diag.diff_count += int(flat.size - 1000)
                        diag.section("grid_values")["diffs"] += int(flat.size - 1000)


def _compare_grid_arrays(
    ref_ds: Any, cand_ds: Any, diag: _Diagnostics, atol: float, rtol: float,
    chunk_elements: int, spatial_dims: tuple[str, ...], spatial_shape: tuple[int, ...],
) -> None:
    if ref_ds is None or cand_ds is None:
        return
    ref_ds = _normalized_grid(ref_ds)
    cand_ds = _normalized_grid(cand_ds)
    from marine_extremes.io.common import ALL_GRID_VAR_NAMES

    for name in sorted(ALL_GRID_VAR_NAMES.intersection(ref_ds.data_vars, cand_ds.data_vars)):
        _compare_grid_array(
            ref_ds[name], cand_ds[name], name, diag, atol=atol, rtol=rtol,
            chunk_elements=chunk_elements, spatial_dims=spatial_dims, spatial_shape=spatial_shape,
        )


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def _report_target(path: Path, sides: Sequence[_Side]) -> Path:
    from marine_extremes.io.common import validate_save_target

    protected: set[Path] = set()
    for side in sides:
        protected.update(side.event_shards or [])
        for src in (Path(side.raw_path), side.event_single, side.grid_source):
            if src is not None:
                protected.add(src)
        for meta in side.shard_metadata() if side.event_shards else (side.metadata,):
            if meta and meta.get("clim_out"):
                companion = Path(meta["clim_out"])
                protected.add(companion)
                protected.add(Path(side.raw_path).parent / companion)
        if side.grid_source and side.grid_source.is_dir():
            for marker in (side.grid_source / ".mx_shards").glob("shard_*.json"):
                companion = json.loads(marker.read_text()).get("companion_parquet")
                if companion:
                    protected.add(Path(companion))
    target = validate_save_target(path, fmt="json", protected_paths=protected)
    if target.exists() and any(src.exists() and target.samefile(src) for src in protected):
        raise ValueError(f"JSON report overlaps an input: {target}")
    return target


def verify_parity(
    ref: str | Path,
    cand: str | Path,
    *,
    level: str = "count",
    atol: float = 1e-9,
    rtol: float = 1e-9,
    json_path: str | Path | None = None,
    chunk_rows: int = 50_000,
    grid_chunk_elements: int = 1_000_000,
    max_spots: int = 32,
    max_spot_rows: int = 2048,
    seed: int = 0,
) -> dict[str, Any]:
    """Compare a reference and candidate ``marine-extremes`` output.

    Parameters
    ----------
    ref, cand:
        Output base prefixes, self-contained files (``.nc``/``.zarr``/``.mat``/
        ``.npz``), single event tables (``.parquet``/``.csv``/``.feather``),
        shard directories/globs, or base stems with sibling outputs.
    level:
        One of ``count``, ``spot``, ``event``, ``grid``.
    atol, rtol:
        Tolerance for floating-point event columns and gridded arrays:
        ``|ref - cand| <= atol + rtol * |ref|``.  Matched NaNs are equal.
    json_path:
        Optional path to write the structured JSON report (``"-"`` for stdout).
    """
    if level not in _LEVEL_INDEX:
        raise ValueError(f"level must be one of {LEVELS!r}; got {level!r}")
    if int(chunk_rows) < 1:
        raise ValueError("chunk_rows must be >= 1")
    if int(grid_chunk_elements) < 1:
        raise ValueError("grid_chunk_elements must be >= 1")
    for name, tol in (("atol", atol), ("rtol", rtol)):
        if not math.isfinite(float(tol)) or float(tol) < 0:
            raise ValueError(f"{name} must be finite and non-negative")

    level_idx = _LEVEL_INDEX[level]
    diag = _Diagnostics()
    ref_side = _resolve_side("ref", str(ref))
    cand_side = _resolve_side("cand", str(cand))
    scanned_rows = 0
    scanned_scope_parts: list[str] = []
    extra: dict[str, Any] = {}
    try:
        # ---- structural availability -------------------------------------
        ref_cat = None
        cand_cat = None
        ref_cat_error = None
        cand_cat_error = None
        try:
            ref_cat = _open_events(ref_side, chunk_rows)
        except Exception as exc:
            ref_cat_error = str(exc)
        try:
            cand_cat = _open_events(cand_side, chunk_rows)
        except Exception as exc:
            cand_cat_error = str(exc)
        if ref_cat is None or cand_cat is None:
            diag.add_structural("event_presence", {
                "column": "<catalog>",
                "ref": "present" if ref_cat is not None else f"<missing: {ref_cat_error}>",
                "cand": "present" if cand_cat is not None else f"<missing: {cand_cat_error}>",
            })
        else:
            # ---- count level ---------------------------------------------
            _compare_event_schema(ref_cat, cand_cat, diag)
            _compare_catalog_spatial(ref_cat, cand_cat, diag, grid_chunk_elements)
            _compare_csr(ref_cat, cand_cat, diag)
            _compare_event_counts(ref_cat, cand_cat, diag, chunk_rows)
            ref_ds = _open_grid(ref_side)
            cand_ds = _open_grid(cand_side)
            _compare_grid_metadata(ref_ds, cand_ds, diag, grid_chunk_elements)
            scanned_scope_parts.append("metadata+schema+csr+event_counts+grid_metadata")
            spatial_dims, spatial_shape = _spatial_shape_coords_from_catalog(ref_cat)[:2]

            # ---- spot level ----------------------------------------------
            if level == "spot":
                n = min(len(ref_cat), len(cand_cat))
                spot_rows = _spot_row_candidates(n, max_spot_rows)
                # shard seam rows/pixels from either side
                seam_rows: list[int] = []
                seam_pixels: list[int] = []
                seam_boundaries = 0
                for side, cat in ((ref_side, ref_cat), (cand_side, cand_cat)):
                    r_seam, p_seam, nb = _shard_seams(side, cat)
                    seam_rows.extend(r_seam)
                    seam_pixels.extend(p_seam)
                    seam_boundaries = max(seam_boundaries, nb)
                rows = sorted(r for r in set(spot_rows) | set(seam_rows) if r < n)
                pixels = _sample_pixels(min(ref_cat.n_pixels, cand_cat.n_pixels), max_spots, seed, extra=seam_pixels)
                if diag.sections["csr_grid_offsets"]["diffs"]:
                    pixels = []
                scanned_rows = _compare_spots(ref_cat, cand_cat, rows, pixels, diag, atol, rtol, chunk_rows)
                diag.section("spot_pixels")["checked"] = len(pixels)
                extra["spot"] = {
                    "sampled_pixels": len(pixels),
                    "sampled_rows": scanned_rows,
                    "shard_boundaries": seam_boundaries,
                    "seam_rows_checked": len(set(rows).intersection(seam_rows)),
                    "seam_pixels_checked": len(set(pixels).intersection(seam_pixels)),
                }
                scanned_scope_parts.append(
                    f"sampled_rows={scanned_rows}+sampled_pixels={len(pixels)}+shard_seams={seam_boundaries}"
                )

            # ---- event level ---------------------------------------------
            if level_idx >= _LEVEL_INDEX["event"]:
                scanned_rows = _compare_all_event_rows(
                    ref_cat, cand_cat, diag, atol=atol, rtol=rtol, chunk_rows=chunk_rows,
                    metadata=cand_side.metadata,
                )
                scanned_scope_parts = [f"all_event_rows={scanned_rows}"]

            # ---- grid level ----------------------------------------------
            if level_idx >= _LEVEL_INDEX["grid"]:
                if ref_ds is None or cand_ds is None:
                    diag.add_structural("grid_presence", {
                        "column": "<dataset>",
                        "ref": "present" if ref_ds is not None else "<missing>",
                        "cand": "present" if cand_ds is not None else "<missing>",
                    })
                else:
                    _compare_grid_arrays(
                        ref_ds, cand_ds, diag, atol=atol, rtol=rtol,
                        chunk_elements=grid_chunk_elements,
                        spatial_dims=spatial_dims, spatial_shape=spatial_shape,
                    )
                if not diag.section("grid_values")["checked"]:
                    diag.add_structural("grid_values", {"column": "<no shared scientific grid variables>"})
                scanned_scope_parts.append("all_shared_grid_arrays+csr_integrity")

            extra["counts"] = {
                "ref_events": len(ref_cat),
                "cand_events": len(cand_cat),
                "grid_sections": len(diag.sections.get("grid_values", {}).get("variables", {})),
            }
            extra["sources"] = {
                "ref": {
                    "raw": ref_side.raw_path,
                    "events": str(ref_side.event_single) if ref_side.event_single else (
                        [str(p) for p in ref_side.event_shards] if ref_side.event_shards else None
                    ),
                    "grid": str(ref_side.grid_source) if ref_side.grid_source is not None else None,
                },
                "cand": {
                    "raw": cand_side.raw_path,
                    "events": str(cand_side.event_single) if cand_side.event_single else (
                        [str(p) for p in cand_side.event_shards] if cand_side.event_shards else None
                    ),
                    "grid": str(cand_side.grid_source) if cand_side.grid_source is not None else None,
                },
            }
        passed = diag.diff_count == 0 and diag.first_diff is None
        report: dict[str, Any] = {
            "evidence_level": level,
            "passed": bool(passed),
            "scanned_rows": int(scanned_rows),
            "scanned_scope": "; ".join(scanned_scope_parts) if scanned_scope_parts else "metadata",
            "first_diff": diag.first_diff,
            "diff_count": int(diag.diff_count),
            "error_distribution": diag.error_distribution(),
            "threshold_boundary_diffs": diag.threshold_boundary_diffs,
            "sections": diag.sections,
            "tolerances": {"atol": float(atol), "rtol": float(rtol)},
            **extra,
        }
    finally:
        _close_side(ref_side)
        _close_side(cand_side)

    if json_path is not None:
        text = json.dumps(_to_jsonable(report), indent=2, sort_keys=False, allow_nan=False)
        if str(json_path) == "-":
            print(text)
        else:
            target = _report_target(Path(json_path), (ref_side, cand_side))
            target.parent.mkdir(parents=True, exist_ok=True)
            tmp = tempfile.NamedTemporaryFile(dir=target.parent, delete=False, mode="w", encoding="utf-8")
            try:
                with tmp:
                    tmp.write(text + "\n")
                os.replace(tmp.name, target)
            finally:
                Path(tmp.name).unlink(missing_ok=True)
    return report


def format_summary(report: dict[str, Any]) -> str:
    """Concise one-screen human summary of a parity report."""
    status = "PASS" if report.get("passed") else "FAIL"
    err = report.get("error_distribution", {})
    lines = [
        f"Parity {status} | level={report.get('evidence_level')} | "
        f"diffs={report.get('diff_count')} | scanned_rows={report.get('scanned_rows')}",
        f"scope: {report.get('scanned_scope')}",
        f"errors: max_abs={err.get('max_abs_diff')} p95_abs={err.get('p95_abs_diff')} "
        f"max_rel={err.get('max_rel_diff')}",
    ]
    fd = report.get("first_diff")
    if fd:
        lines.append(
            "first_diff: "
            + ", ".join(
                f"{k}={fd[k]}" for k in ("section", "row", "pixel", "index", "column", "ref", "cand")
                if k in fd and fd[k] is not None
            )
        )
    boundary = report.get("threshold_boundary_diffs") or []
    if boundary:
        lines.append(f"threshold_boundary_diffs: {len(boundary)} (capped); first={boundary[0]}")
    return "\n".join(lines)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="verify_parity.py",
        description=(
            "Streaming parity validator for marine-extremes outputs. Evidence levels: "
            "count < spot < event < grid."
        ),
    )
    parser.add_argument("ref", help="Reference output (base prefix, file, Zarr, Parquet, or shard directory/glob)")
    parser.add_argument("cand", help="Candidate output (base prefix, file, Zarr, Parquet, or shard dir/glob)")
    parser.add_argument(
        "--level", choices=LEVELS, default="count",
        help="Deepest evidence level to execute (default: count)",
    )
    parser.add_argument("--atol", type=float, default=1e-9, help="Absolute tolerance for float values (default: 1e-9)")
    parser.add_argument("--rtol", type=float, default=1e-9, help="Relative tolerance for float values (default: 1e-9)")
    parser.add_argument(
        "--json", dest="json_path", nargs="?", const="-", default=None,
        metavar="PATH", help="Write structured JSON report to PATH ('-' for stdout)",
    )
    parser.add_argument("--chunk-rows", type=int, default=50_000, help="Streaming event chunk size (default: 50000)")
    parser.add_argument(
        "--grid-chunk-elements", type=int, default=1_000_000,
        help="Maximum grid elements per comparison chunk (default: 1000000)",
    )
    parser.add_argument("--max-spots", type=int, default=32, help="Maximum deterministic spot pixels (default: 32)")
    parser.add_argument("--max-spot-rows", type=int, default=2048, help="Maximum deterministic spot rows (default: 2048)")
    parser.add_argument("--seed", type=int, default=0, help="Deterministic sampling seed (default: 0)")
    parser.add_argument("--quiet", action="store_true", help="Suppress the human-readable summary")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    try:
        report = verify_parity(
            args.ref, args.cand, level=args.level, atol=args.atol, rtol=args.rtol,
            json_path=args.json_path, chunk_rows=args.chunk_rows,
            grid_chunk_elements=args.grid_chunk_elements, max_spots=args.max_spots,
            max_spot_rows=args.max_spot_rows, seed=args.seed,
        )
    except Exception as exc:
        print(f"verify_parity: error: {exc}", file=sys.stderr)
        return 2
    if not args.quiet:
        if args.json_path == "-":
            # JSON was already emitted; keep stdout machine-readable.
            pass
        else:
            print(format_summary(report))
    return 0 if report.get("passed") else 1


if __name__ == "__main__":
    raise SystemExit(main())
