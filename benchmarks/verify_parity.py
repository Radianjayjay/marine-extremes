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
import sys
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
        # Fill the reservoir first, then weighted reservoir replacement.
        room = cap - len(self._reservoir)
        if room > 0:
            take = min(room, n)
            # Deterministic spread over large arrays to preserve tail information.
            if n <= take:
                self._reservoir.extend(float(x) for x in arr)
            else:
                idx = np.linspace(0, n - 1, take).astype(np.int64)
                self._reservoir.extend(float(x) for x in arr[idx])
        if self._seen_numeric > cap:
            # Classic reservoir sampling over a stream of grouped values: draw
            # uniformly from the current chunk with probability proportional to
            # the fraction of new stream positions that belong to this chunk.
            for _ in range(min(8, n)):
                j = int(self._rng.integers(0, self._seen_numeric))
                if j >= start_seen and (j - start_seen) < n:
                    if len(self._reservoir) < cap:
                        self._reservoir.append(float(arr[j - start_seen]))
                    else:
                        slot = int(self._rng.integers(0, cap))
                        self._reservoir[slot] = float(arr[j - start_seen])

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
            "p95_method": "exact" if self._seen_numeric <= self._reservoir_size else "reservoir_16384",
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
    grid_source: Any = None  # Path or ("single", Path)
    catalog: Any = None
    grid_ds: Any = None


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


def _open_events(side: _Side) -> Any:
    if side.catalog is not None:
        return side.catalog
    mx = _import_mx()
    if side.event_single is not None:
        side.catalog = mx.EventCatalog.open(side.event_single)
        return side.catalog
    if side.event_shards:
        side.catalog = mx.open_shards([str(p) for p in side.event_shards])
        return side.catalog
    raise FileNotFoundError(f"No event catalog found for {side.label} input '{side.raw_path}'")


def _open_grid(side: _Side) -> Any:
    if side.grid_ds is not None:
        return side.grid_ds
    if side.grid_source is None:
        return None
    path = Path(side.grid_source)
    import xarray as xr

    suf = path.suffix.lower()
    if path.is_dir() and _looks_like_zarr(path):
        ds = xr.open_zarr(path, consolidated=False, decode_cf=False)
    elif suf == ".zarr":
        ds = xr.open_zarr(path, consolidated=False, decode_cf=False)
    elif suf in {".nc", ".nc4", ".cdf"}:
        ds = xr.open_dataset(path, decode_cf=False, mask_and_scale=False, engine=None)
    else:
        # MATLAB / NPZ grids: reuse package adapter if available.
        from marine_extremes.io import open_single_file

        ds, _cat, _meta, _closers = open_single_file(path)
        if ds is None:
            return None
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
        diag.section(section)["checked"] += 1
        if a.shape != b.shape:
            diag.add_structural(section, {"column": key, "ref": f"shape={a.shape}", "cand": f"shape={b.shape}"})
            continue
        if a.dtype.kind in "biufc" and b.dtype.kind in "biufc":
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


def _grid_spatial_info(ds: Any) -> tuple[tuple[str, ...], tuple[int, ...], dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Infer spatial dimensions and coordinates from a gridded dataset."""

    non_spatial = {"time", "year", "doy", "month", "day", "bnds", "nv", "string", "strlen"}
    dims = []
    for name, var in ds.data_vars.items():
        if name in {"crs", "spatial_ref"}:
            continue
        for d in var.dims:
            if d not in non_spatial and d not in dims:
                dims.append(d)
    # Drop auxiliary dimensions that only appear as trailing extras if a core clim variable exists.
    core_dims: list[str] = []
    for cname in ("clim", "thresh_high", "thresh_low", "n_valid"):
        if cname in ds.data_vars:
            for d in ds[cname].dims:
                if d not in non_spatial and d not in core_dims:
                    core_dims.append(d)
    if core_dims:
        dims = [d for d in core_dims if d in dims] or core_dims
    spatial_dims = tuple(d for d in dims if d in ds.dims)
    shape = tuple(int(ds.sizes[d]) for d in spatial_dims)
    coords: dict[str, np.ndarray] = {}
    for d in spatial_dims:
        if d in ds.coords:
            coords[d] = np.asarray(ds.coords[d].values)
        else:
            coords[d] = np.arange(int(ds.sizes[d]))
    all_coords: dict[str, np.ndarray] = {}
    for name in ds.coords:
        try:
            all_coords[name] = np.asarray(ds.coords[name].values)
        except Exception:
            pass
    return spatial_dims, shape, coords, all_coords


def _compare_grid_metadata(ref_ds: Any, cand_ds: Any, diag: _Diagnostics) -> None:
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
    # All coordinates and their values (bounded; coordinates are 1D axes).
    all_coords = list(dict.fromkeys(list(ref_ds.coords) + list(cand_ds.coords)))
    diag.section("grid_coords")["checked"] = len(all_coords)
    for name in all_coords:
        if name not in ref_ds.coords:
            diag.add_structural("grid_coords", {"column": name, "ref": "<missing>", "cand": "present"})
            continue
        if name not in cand_ds.coords:
            diag.add_structural("grid_coords", {"column": name, "ref": "present", "cand": "<missing>"})
            continue
        a = np.asarray(ref_ds.coords[name].values)
        b = np.asarray(cand_ds.coords[name].values)
        if a.shape != b.shape:
            diag.add_structural("grid_coords", {"column": name, "ref": f"shape={a.shape}", "cand": f"shape={b.shape}"})
            continue
        if a.dtype.kind in "biufc" and b.dtype.kind in "biufc":
            af = a.astype(np.float64)
            bf = b.astype(np.float64)
            equal = (af == bf) | (np.isnan(af) & np.isnan(bf))
            if not np.all(equal):
                bad_flat = np.flatnonzero(~equal.ravel())
                for i in bad_flat[:1000]:
                    diag.add_diff("grid_coords", {
                        "column": name, "index": int(i),
                        "ref": _to_jsonable(a.ravel()[i]), "cand": _to_jsonable(b.ravel()[i]),
                    })
                if bad_flat.size > 1000:
                    diag.diff_count += int(bad_flat.size - 1000)
                    diag.section("grid_coords")["diffs"] += int(bad_flat.size - 1000)
        elif not np.array_equal(a, b):
            for i in range(a.size):
                if a.ravel()[i] != b.ravel()[i]:
                    diag.add_diff("grid_coords", {
                        "column": name, "index": int(i),
                        "ref": _to_jsonable(a.ravel()[i]), "cand": _to_jsonable(b.ravel()[i]),
                    })


def _compare_catalog_spatial(ref_cat: Any, cand_cat: Any, diag: _Diagnostics) -> None:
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
    bad = a != b
    if np.any(bad):
        idxs = np.flatnonzero(bad)
        first = int(idxs[0])
        pixel = max(0, first - 1)
        diag.add_diff("csr_grid_offsets", {
            "column": "grid_offsets", "index": first, "pixel": pixel,
            "ref": int(a[first]), "cand": int(b[first]),
        })
        extra = int(idxs.size - 1)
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
    for chunk in cat.iter_chunks(chunk_rows=chunk_rows):
        if chunk.num_rows == 0 or "event_type" not in chunk.column_names:
            continue
        col = chunk.column("event_type")
        # normalize codepoints / strings / ints to stable JSON keys
        try:
            values = col.to_pylist()
        except Exception:
            values = col.to_pandas().tolist()
        for v in values:
            if isinstance(v, (bytes, bytearray)):
                v = v.decode("utf-8", errors="replace")
            counts[str(v)] += 1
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
        within = np.where(finite_pair, diff <= allowed, exact_equal)
        mismatch = ~(within | (exact_equal & ~finite_pair & ~both_nan & (a == b)))
        # recompute cleanly: nonfinite values only match if identical (or both NaN)
        mismatch = ~(both_nan | ((a == b) & ~nan_a & ~nan_b) | (finite_pair & (diff <= allowed)))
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
        diag.section(section)["checked"] += 1
        if col not in ref_df.columns or col not in cand_df.columns:
            diag.add_structural(section, {
                "column": col, "row": 0, "pixel": None,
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
                            atol: float, rtol: float, chunk_rows: int) -> int:
    ref_float_cols = _float_event_columns(ref_cat)
    diag.section("events")["checked"] = len(ref_cat)
    scanned = 0
    last_pixel = None
    for base, rt, ct in _aligned_arrow_pairs(ref_cat, cand_cat, chunk_rows):
        rdf = rt.to_pandas()
        cdf = ct.to_pandas()
        # verify candidate pixel order/bounds alongside value comparisons
        if "pixel_idx" in cdf.columns and len(cdf):
            pix = cdf["pixel_idx"].to_numpy(dtype=np.int64)
            n_pixels = int(cand_cat.n_pixels)
            if np.any(pix < 0) or np.any(pix >= max(n_pixels, 1)):
                diag.add_structural("event_order", {
                    "column": "pixel_idx", "row": base, "pixel": _to_jsonable(pix[0]),
                    "ref": f"0..{max(n_pixels, 1) - 1}", "cand": int(pix[0]),
                })
            if last_pixel is not None:
                if pix.size and pix[0] < last_pixel:
                    diag.add_structural("event_order", {
                        "column": "pixel_idx", "row": base, "pixel": _to_jsonable(pix[0]),
                        "ref": f">={last_pixel}", "cand": int(pix[0]),
                    })
            if pix.size and (np.any(pix[1:] < pix[:-1])):
                bad = np.flatnonzero(pix[1:] < pix[:-1])
                diag.add_structural("event_order", {
                    "column": "pixel_idx", "row": base + int(bad[0]) + 1, "pixel": _to_jsonable(pix[bad[0] + 1]),
                    "ref": f">={int(pix[bad[0]])}", "cand": int(pix[bad[0] + 1]),
                })
            if pix.size:
                last_pixel = int(pix[-1])
        n = _compare_dataframes(
            rdf, cdf, float_columns=ref_float_cols, atol=atol, rtol=rtol,
            diag=diag, section="events", row_base=base,
        )
        scanned += n
    return scanned


# ---------------------------------------------------------------------------
# Sampling (spot)
# ---------------------------------------------------------------------------


def _sample_rows_streaming(cat: Any, targets: list[int], chunk_rows: int) -> Iterator[tuple[int, Any]]:
    """Yield (global row index, one-row Arrow table) for sorted target row indices."""
    if not targets:
        return
    target_set = list(targets)
    pos = 0
    base = 0
    for chunk in cat.iter_chunks(chunk_rows=chunk_rows):
        if chunk.num_rows == 0:
            continue
        chunk_end = base + chunk.num_rows
        while pos < len(target_set) and target_set[pos] < chunk_end:
            row = target_set[pos]
            yield row, chunk.slice(row - base, 1)
            pos += 1
        base = chunk_end


def _compare_sampled_rows(
    ref_cat: Any, cand_cat: Any, row_indices: list[int], diag: _Diagnostics,
    atol: float, rtol: float, chunk_rows: int,
) -> tuple[int, set[int]]:
    ref_float_cols = _float_event_columns(ref_cat)
    if not row_indices or len(ref_cat) == 0 or len(cand_cat) == 0:
        return 0, set()
    n = min(len(ref_cat), len(cand_cat))
    targets = sorted({int(i) for i in row_indices if 0 <= int(i) < n})
    diag.section("spot_rows")["checked"] = len(targets)
    scanned_rows: set[int] = set()
    ref_gen = _sample_rows_streaming(ref_cat, targets, chunk_rows)
    cand_gen = _sample_rows_streaming(cand_cat, targets, chunk_rows)
    for (r_idx, rt), (c_idx, ct) in zip(ref_gen, cand_gen, strict=False):
        assert r_idx == c_idx
        rdf = rt.to_pandas()
        cdf = ct.to_pandas()
        row_ids = np.array([r_idx], dtype=np.int64)
        pixel_ids = rdf["pixel_idx"].to_numpy(dtype=np.int64) if "pixel_idx" in rdf.columns else None
        for col in list(dict.fromkeys(list(rdf.columns) + list(cdf.columns))):
            diag.section("spot_rows")["checked"] += 1
            if col not in rdf.columns or col not in cdf.columns:
                diag.add_structural("spot_rows", {
                    "column": col, "row": r_idx, "pixel": None,
                    "ref": "<present>" if col in rdf.columns else "<missing>",
                    "cand": "<present>" if col in cdf.columns else "<missing>",
                })
                continue
            is_float = col in ref_float_cols
            _compare_column_values(
                col, rdf[col].to_numpy(), cdf[col].to_numpy(), float_col=is_float,
                atol=atol, rtol=rtol, diag=diag, row_ids=row_ids,
                pixel_ids=pixel_ids, section="spot_rows",
            )
        scanned_rows.add(r_idx)
    return len(scanned_rows), scanned_rows


def _pixel_object_indices(dims: tuple[str, ...], shape: tuple[int, ...], flat: int) -> dict[str, int]:
    if not dims:
        return {}
    idx = np.unravel_index(int(flat), shape)
    return {d: int(i) for d, i in zip(dims, idx, strict=True)}


def _sample_pixels(n_pixels: int, max_spots: int, seed: int, extra: Sequence[int] = ()) -> list[int]:
    if n_pixels <= 0:
        return []
    deterministic = {0, n_pixels - 1, n_pixels // 2}
    for div in (4, 8):
        deterministic.add((n_pixels // div) if n_pixels >= div else 0)
        deterministic.add(((n_pixels * (div - 1)) // div) if n_pixels >= div else n_pixels - 1)
    deterministic.update(int(p) for p in extra if 0 <= int(p) < n_pixels)
    rng = np.random.default_rng(int(seed))
    remaining = max(0, int(max_spots) - len(deterministic))
    if remaining > 0:
        if remaining >= n_pixels:
            deterministic.update(range(n_pixels))
        else:
            draw = rng.choice(n_pixels, size=min(remaining, n_pixels - len(deterministic)), replace=False)
            deterministic.update(int(x) for x in draw)
    return sorted(deterministic)[:max(int(max_spots), len([p for p in extra if 0 <= int(p) < n_pixels]))]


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
    for end in ends:
        if 0 <= end - 1 < len(cat):
            boundary_rows.add(int(end - 1))
    boundary_pixels: set[int] = set()
    # Derive pixel seams from shard parquet metadata (bounded, read only footers).
    try:
        from marine_extremes.sharding.catalog import parquet_index

        infos, _coords, _schema, _offsets = parquet_index([Path(p) for p in paths])
        for info in infos:
            for p in (int(info.flat_start), int(info.flat_end) - 1):
                if 0 <= p < int(cat.n_pixels):
                    boundary_pixels.add(p)
            for p in (int(info.flat_start) - 1, int(info.flat_end)):
                if 0 <= p < int(cat.n_pixels):
                    boundary_pixels.add(p)
    except Exception:
        pass
    return sorted(boundary_rows), sorted(boundary_pixels), max(0, len(paths) - 1)


def _compare_sampled_pixels(
    ref_cat: Any, cand_cat: Any, pixels: list[int], diag: _Diagnostics,
    atol: float, rtol: float, chunk_rows: int, section: str = "spot_pixels",
) -> tuple[int, set[int]]:
    ref_float_cols = _float_event_columns(ref_cat)
    ref_dims, ref_shape, _ = _spatial_shape_coords_from_catalog(ref_cat)
    cand_dims, cand_shape, _ = _spatial_shape_coords_from_catalog(cand_cat)
    if ref_dims != cand_dims or ref_shape != cand_shape:
        return 0, set()
    scanned_rows: set[int] = set()
    for flat in pixels:
        if not 0 <= int(flat) < int(ref_cat.n_pixels):
            continue
        diag.section(section)["checked"] += 1
        indexers = _pixel_object_indices(ref_dims, ref_shape, int(flat))
        try:
            rdf = ref_cat.isel(**indexers)
            cdf = cand_cat.isel(**indexers)
        except Exception as exc:  # structural indexing failure is a parity diff
            diag.add_structural(section, {
                "column": "<isel>", "row": None, "pixel": int(flat),
                "ref": "ok", "cand": f"error: {exc}",
            })
            continue
        if len(rdf) != len(cdf):
            diag.add_diff(section, {
                "column": "<pixel_event_count>", "row": None, "pixel": int(flat),
                "ref": int(len(rdf)), "cand": int(len(cdf)),
            })
        # Bound per-pixel work for pathological pixels while preserving seam coverage.
        max_rows = 500
        if len(rdf) > max_rows or len(cdf) > max_rows:
            rdf_c = rdf.iloc[:max_rows]
            cdf_c = cdf.iloc[:max_rows]
        else:
            rdf_c, cdf_c = rdf, cdf
        row_ids = np.asarray(rdf_c.index, dtype=np.int64) if len(rdf_c) else np.array([], dtype=np.int64)
        if len(rdf_c) and row_ids.min() >= 0:
            scanned_rows.update(int(x) for x in row_ids)
        for local_i, global_row in enumerate(row_ids):
            r_one = rdf_c.iloc[[local_i]].reset_index(drop=True)
            c_one = cdf_c.iloc[[local_i]].reset_index(drop=True) if local_i < len(cdf_c) else cdf_c.iloc[0:0]
            if local_i >= len(cdf_c):
                break
            pixel_ids = np.array([int(flat)], dtype=np.int64)
            r_ids = np.array([int(global_row)], dtype=np.int64)
            for col in list(dict.fromkeys(list(r_one.columns) + list(c_one.columns))):
                diag.section(section)["checked"] += 1
                if col not in r_one.columns or col not in c_one.columns:
                    diag.add_structural(section, {
                        "column": col, "row": int(global_row), "pixel": int(flat),
                        "ref": "<present>" if col in r_one.columns else "<missing>",
                        "cand": "<present>" if col in c_one.columns else "<missing>",
                    })
                    continue
                _compare_column_values(
                    col, r_one[col].to_numpy(), c_one[col].to_numpy(),
                    float_col=col in ref_float_cols, atol=atol, rtol=rtol,
                    diag=diag, row_ids=r_ids, pixel_ids=pixel_ids, section=section,
                )
    return len(scanned_rows), scanned_rows


def _spot_row_candidates(n: int, max_spot_rows: int = 2048) -> list[int]:
    if n <= 0:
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
    if not shape:
        yield (), ()
        return
    total = int(np.prod(shape)) if all(s > 0 for s in shape) else 0
    if total == 0:
        return
    row_elems = int(np.prod(shape[1:])) if len(shape) > 1 else 1
    block = max(1, int(target_elements) // max(1, row_elems))
    block = min(block, shape[0])
    for start in range(0, shape[0], block):
        stop = min(shape[0], start + block)
        start_idx = (start, *([0] * (len(shape) - 1)))
        yield start_idx, (slice(start, stop), *([slice(None)] * (len(shape) - 1)))


def _flat_index_to_tuple(flat: int, shape: tuple[int, ...]) -> tuple[int, ...]:
    if not shape:
        return ()
    return tuple(int(x) for x in np.unravel_index(int(flat), shape))


def _compare_grid_array(
    ref_da: Any, cand_da: Any, name: str, diag: _Diagnostics,
    atol: float, rtol: float, chunk_elements: int,
    spatial_dims: tuple[str, ...], spatial_shape: tuple[int, ...],
) -> None:
    diag.section("grid_values")["checked"] += 1
    rshape = tuple(ref_da.shape)
    cshape = tuple(cand_da.shape)
    if rshape != cshape or tuple(ref_da.dims) != tuple(cand_da.dims):
        diag.add_structural("grid_values", {
            "column": name, "ref": f"dims={ref_da.dims},shape={rshape}",
            "cand": f"dims={cand_da.dims},shape={cshape}",
        })
        return
    if tuple(ref_da.dims) != tuple(cand_da.dims):
        return
    rdtype = np.dtype(ref_da.dtype)
    cdtype = np.dtype(cand_da.dtype)
    is_float = rdtype.kind in "fc" and cdtype.kind in "fc"
    if (rdtype.kind in "biufc") != (cdtype.kind in "biufc"):
        diag.add_structural("grid_values", {
            "column": name, "ref": f"dtype={rdtype}", "cand": f"dtype={cdtype}",
        })
        return
    if not is_float and rdtype != cdtype:
        diag.add_structural("grid_values", {
            "column": name, "ref": f"dtype={rdtype}", "cand": f"dtype={cdtype}",
        })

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
        diag.section("grid_values")["checked"] += int(a.size if a.ndim else 1)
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
    for name in list(dict.fromkeys(list(ref_ds.data_vars) + list(cand_ds.data_vars))):
        if name not in ref_ds.data_vars or name not in cand_ds.data_vars:
            # reported in grid_schema during count
            continue
        _compare_grid_array(
            ref_ds[name], cand_ds[name], name, diag, atol=atol, rtol=rtol,
            chunk_elements=chunk_elements, spatial_dims=spatial_dims, spatial_shape=spatial_shape,
        )


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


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
    if float(atol) < 0 or float(rtol) < 0:
        raise ValueError("atol and rtol must be non-negative")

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
            ref_cat = _open_events(ref_side)
        except Exception as exc:
            ref_cat_error = str(exc)
        try:
            cand_cat = _open_events(cand_side)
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
            _compare_catalog_spatial(ref_cat, cand_cat, diag)
            _compare_csr(ref_cat, cand_cat, diag)
            _compare_event_counts(ref_cat, cand_cat, diag, chunk_rows)
            ref_ds = _open_grid(ref_side)
            cand_ds = _open_grid(cand_side)
            _compare_grid_metadata(ref_ds, cand_ds, diag)
            if ref_ds is not None and cand_ds is not None:
                # Cross-check gridded spatial metadata against event catalog spatial metadata.
                try:
                    r_dims, r_shape, r_coords, _ = _grid_spatial_info(ref_ds)
                    c_dims, c_shape, c_coords, _ = _grid_spatial_info(cand_ds)
                    _compare_spatial_coords(r_coords, c_coords, diag, section="grid_spatial_coords")
                    if r_dims != c_dims or r_shape != c_shape:
                        diag.add_structural("grid_spatial_shape", {
                            "column": "spatial",
                            "ref": {"dims": r_dims, "shape": r_shape},
                            "cand": {"dims": c_dims, "shape": c_shape},
                        })
                except Exception as exc:
                    extra.setdefault("warnings", []).append(f"grid spatial metadata check skipped: {exc}")
            scanned_scope_parts.append("metadata+schema+csr+event_counts+grid_metadata")

            # Determine spatial info for grid-value reporting.
            spatial_dims, spatial_shape = _spatial_shape_coords_from_catalog(ref_cat)[:2]
            if not spatial_dims and ref_ds is not None and cand_ds is not None:
                try:
                    spatial_dims, spatial_shape, _, _ = _grid_spatial_info(ref_ds)
                except Exception:
                    spatial_dims, spatial_shape = (), ()

            # ---- spot level ----------------------------------------------
            if level_idx >= _LEVEL_INDEX["spot"]:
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
                all_spot_rows = sorted(set(spot_rows) | set(seam_rows))
                n_scanned_rows, rows_set = _compare_sampled_rows(
                    ref_cat, cand_cat, all_spot_rows, diag,
                    atol=atol, rtol=rtol, chunk_rows=chunk_rows,
                )
                pixels = _sample_pixels(int(ref_cat.n_pixels), max_spots, seed, extra=seam_pixels)
                n_scanned_pix, pix_rows = _compare_sampled_pixels(
                    ref_cat, cand_cat, pixels, diag, atol=atol, rtol=rtol,
                    chunk_rows=chunk_rows, section="spot_pixels",
                )
                scanned_rows = len(rows_set | pix_rows)
                extra["spot"] = {
                    "sampled_pixels": len(pixels),
                    "sampled_rows": len(all_spot_rows),
                    "shard_boundaries": seam_boundaries,
                    "seam_rows_checked": len(seam_rows),
                    "seam_pixels_checked": len(seam_pixels),
                }
                scanned_scope_parts.append(
                    f"sampled_rows={len(all_spot_rows)}+sampled_pixels={len(pixels)}+shard_seams={seam_boundaries}"
                )

            # ---- event level ---------------------------------------------
            if level_idx >= _LEVEL_INDEX["event"]:
                scanned_rows = _compare_all_event_rows(
                    ref_cat, cand_cat, diag, atol=atol, rtol=rtol, chunk_rows=chunk_rows,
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
                # Re-assert CSR integrity at the deepest evidence level.
                _compare_csr(ref_cat, cand_cat, diag)
                scanned_scope_parts.append("all_shared_grid_arrays+csr_integrity")

            extra["counts"] = {
                "ref_events": len(ref_cat),
                "cand_events": len(cand_cat),
                "grid_sections": diag.sections.get("grid_values", {"checked": 0}).get("checked", 0),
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
            Path(json_path).parent.mkdir(parents=True, exist_ok=True)
            Path(json_path).write_text(text + "\n", encoding="utf-8")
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
