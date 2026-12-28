"""Zarr v3 format adapter (streaming root grids + /events subgroup)."""

from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import re
import stat
import warnings
from collections.abc import Callable, Sequence
from contextlib import ExitStack
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import xarray as xr

from marine_extremes import geography
from marine_extremes.calendar import coerce_time_for_zarr
from marine_extremes.catalog import (
    DATE_EVENT_COLS,
    DiskEventStore,
    EventCatalog,
    MemoryEventStore,
    decode_event_column,
    is_str_dtype,
    to_str_list,
)
from marine_extremes.io.common import (
    ALL_GRID_VAR_NAMES,
    CATEGORY_MISSING,
    DIAGNOSTIC_NAMES,
    OutputSpec,
    _available_name,
    _cleanup_path,
    _common_meta_attrs,
    _compute_bounded_chunks,
    _deserialize_spatial_coords,
    _encode_event_col_numpy,
    _output_lock,
    _replace_directory,
    _StageLock,
    _staging_path,
    grid_var_attrs,
    publish_staged_outputs,
)
from marine_extremes.streaming import SpatialTile


def _create_zarr_grid_shell(
    tmp_path: Path,
    var_items: Sequence[tuple[str, tuple[str, ...], tuple[int, ...], np.dtype, Any, dict[str, Any]]],
    coords: dict[str, Any],
    safe_attrs: dict[str, Any],
    *,
    chunk_fn: Callable[[tuple[int, ...], int], tuple[int, ...]] | None = None,
    precreate_chunk_dirs: bool = False,
    spatial_ndim: int = 0,
) -> None:
    """Create a metadata-only Zarr v3 store shell via ``to_zarr(..., compute=False)``."""
    import dask.array as da_mod

    if chunk_fn is None:
        def resolve_chunks(shp: tuple[int, ...], isz: int) -> tuple[int, ...]:
            return _compute_bounded_chunks(shp, isz, spatial_ndim=spatial_ndim)
    else:
        resolve_chunks = chunk_fn
    data_vars: dict[str, xr.DataArray] = {}
    for name, dims, shape, dt, fill, vattrs in var_items:
        chunks = resolve_chunks(shape, dt.itemsize) if shape else ()
        data_vars[name] = xr.DataArray(
            da_mod.full(shape, fill, chunks=chunks, dtype=dt),
            dims=dims,
            name=name,
            attrs=vattrs,
        )
    xr.Dataset(data_vars, coords=coords, attrs=safe_attrs).to_zarr(
        tmp_path, compute=False, mode="w", consolidated=False
    )
    if precreate_chunk_dirs:
        for name in data_vars:
            (tmp_path / name / "c").mkdir(parents=True, exist_ok=True)


def file_sha256(path: Path) -> str:
    """Hash a companion artifact after its writer has been closed."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def shard_marker_path(zarr_path: Path, index: int, count: int) -> Path:
    return zarr_path / ".mx_shards" / f"shard_{index:04d}_of_{count:04d}.json"


def _shard_bounds_dict(bounds: Any) -> dict[str, Any]:
    return {
        "index": int(bounds.shard.index),
        "count": int(bounds.shard.count),
        "flat_start": int(bounds.flat_start),
        "flat_end": int(bounds.flat_end),
        "outer_start": None if bounds.outer_start is None else int(bounds.outer_start),
        "outer_end": None if bounds.outer_end is None else int(bounds.outer_end),
        "full_spatial_shape": [int(v) for v in bounds.full_spatial_shape],
        "total_pixels": int(bounds.total_pixels),
    }


def _grid_chunk_size(path: Path) -> int:
    info = path.lstat()
    if not stat.S_ISREG(info.st_mode):
        raise ValueError(f"Invalid Zarr grid chunk: '{path}'.")
    return info.st_size


def _shard_grid_chunks(root: Any, path: Path, bounds: Any) -> dict[str, list[tuple[str, int]]]:
    chunks = {}
    for name in ALL_GRID_VAR_NAMES.intersection(root.attrs["zarr_schema_spec"]):
        arr = root[name]
        width = arr.chunks[0]
        entries = chunks[name] = []
        # Coordinator chunks are disjoint across outer slices, including uneven shards.
        for outer in range(bounds.outer_start // width, (bounds.outer_end - 1) // width + 1):
            for rest in np.ndindex(arr.cdata_shape[1:]):
                key = f"{name}/{arr.metadata.encode_chunk_key((outer, *rest))}"
                try:
                    entries.append((key, _grid_chunk_size(path / key)))
                except FileNotFoundError:
                    continue  # Zarr omits all-fill chunks.
    return chunks


def _store_grid_chunks(root: Any, path: Path, *, coordinates_only: bool = False) -> dict[str, list[tuple[str, int]]]:
    """Materialized chunk inventory of a standalone store (grid, coordinate and event chunks)."""
    groups = [("", root)]
    if events_group := root.attrs.get("marine_extremes_events_group"):
        groups.append((f"{events_group}/", root[events_group]))
    chunks = {}
    for prefix, group in groups:
        for name, arr in group.arrays():
            if coordinates_only and name in ALL_GRID_VAR_NAMES:
                continue
            entries = chunks[f"{prefix}{name}"] = []
            for idx in np.ndindex(arr.cdata_shape):
                key = f"{prefix}{name}/{arr.metadata.encode_chunk_key(idx)}"
                try:
                    entries.append((key, _grid_chunk_size(path / key)))
                except FileNotFoundError:
                    continue  # Zarr omits all-fill chunks.
    return chunks


def _verify_grid_chunks(path: Path, chunks: Any) -> None:
    """Raise ``ValueError`` unless every recorded chunk is still a regular file of its recorded size."""
    if not isinstance(chunks, dict) or not all(isinstance(entries, list) for entries in chunks.values()):
        raise ValueError("Invalid Zarr chunk inventory.")
    for name, entries in chunks.items():
        for key, size in entries:
            # A scalar Zarr v3 array stores its only chunk at c, without indices.
            if not re.fullmatch(rf"{re.escape(name)}/c(?:/[0-9]+)*", key) or type(size) is not int or _grid_chunk_size(path / key) != size:
                raise ValueError(f"Missing or corrupt Zarr chunk '{key}'.")


def _verify_store_chunks(root: Any, path: Path, *, required: bool = True) -> None:
    """Allow legacy stores without an inventory only for ordinary reads."""
    recorded = root.attrs.get("marine_extremes_grid_chunks")
    if recorded is None:
        if required:
            raise ValueError(f"Zarr store '{path}' has no grid chunk inventory; it cannot be verified.")
        return
    try:
        chunks = json.loads(recorded)
        names = set(root.array_keys())
        if group := root.attrs.get("marine_extremes_events_group"):
            names.update(f"{group}/{name}" for name in root[group].array_keys())
        if not isinstance(chunks, dict) or chunks.keys() != names:
            raise ValueError("Array inventory mismatch")
        _verify_grid_chunks(path, chunks)
    except (OSError, KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"Invalid Zarr chunk inventory or damaged chunk in '{path}': {exc}") from exc


def _write_shard_marker(spec: OutputSpec, store_path: Path, n_events: int) -> Path:
    """Atomically publish one worker's completion record."""
    attrs = spec.attrs
    index, count = int(attrs["shard_index"]), int(attrs["shard_count"])
    marker_path = shard_marker_path(store_path, index, count)
    marker_path.parent.mkdir(parents=True, exist_ok=True)
    companion = spec.zarr_region_events_path
    if companion is None or not companion.is_file():
        raise ValueError(f"Shard companion Parquet is missing or incomplete: {companion}")
    marker = {
        "status": "complete",
        "run_id": attrs.get("run_id"),
        "experiment_hash": attrs.get("experiment_hash"),
        "n_events": int(n_events),
        "shard_config_hash": attrs["shard_config_hash"],
        "shard_index": index,
        "shard_count": count,
        "companion_parquet": str(companion.resolve()),
        "companion_size": companion.stat().st_size,
        "companion_sha256": file_sha256(companion),
    }
    import zarr

    root = zarr.open_group(str(store_path), mode="r")
    if not attrs.get("run_id") or root.attrs.get("run_id") != attrs["run_id"]:
        raise ValueError("Zarr run_id changed during shard write.")
    bounds = region_plan(root)[index]
    marker["shard_bounds"] = _shard_bounds_dict(bounds)
    marker["grid_chunks"] = _shard_grid_chunks(root, store_path, bounds)
    temporary = marker_path.with_name(f".{marker_path.name}.{os.getpid()}.{id(spec)}.tmp")
    try:
        with temporary.open("x", encoding="utf-8") as handle:
            json.dump(marker, handle, sort_keys=True)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, marker_path)
    finally:
        if temporary.exists():
            temporary.unlink()
    return marker_path


def region_schema(root: Any) -> dict[str, Any]:
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=r".*\.mx_shards.*", category=UserWarning)
        return {k: {"shape": list(a.shape), "dtype": str(a.dtype)} for k, a in root.arrays()}


def region_plan(root: Any, *, verify_coordinates: bool = True) -> list[Any]:
    from marine_extremes.sharding.partition import ShardSpec, compute_shard_spatial_bounds

    attrs = root.attrs
    try:
        if attrs.get("marine_extremes_zarr_region_init") is not True or not attrs.get("run_id"):
            raise ValueError
        meta = json.loads(attrs["marine_extremes_metadata_json"])
        shape = tuple(json.loads(attrs["marine_extremes_spatial_shape"]))
        count = attrs["zarr_shard_count"]
        if (type(count) is not int or not 1 <= count <= shape[0] or count != attrs["marine_extremes_shard_count"]
                or not isinstance(attrs["run_id"], str) or not attrs["experiment_hash"]
                or any(meta[k] != attrs[k] for k in ("run_id", "experiment_hash", "zarr_shard_count",
                                                       "zarr_shard_bounds", "zarr_grid_spec", "zarr_schema_spec"))):
            raise ValueError
        plan = [compute_shard_spatial_bounds(shape, ShardSpec(i, count)) for i in range(count)]
        if attrs["zarr_shard_bounds"] != [_shard_bounds_dict(b) for b in plan]:
            raise ValueError
        if attrs["zarr_grid_spec"] != {
            "spatial_shape": list(shape), "spatial_dims": json.loads(attrs["marine_extremes_spatial_dims"])
        } or attrs["zarr_schema_spec"] != region_schema(root):
            raise ValueError
    except (IndexError, KeyError, TypeError, ValueError) as exc:
        raise ValueError("Zarr store not initialized for zarr_region or invalid run_id, schema or shard plan.") from exc

    if verify_coordinates:
        chunks = attrs.get("zarr_coordinate_chunks")
        try:
            if (not isinstance(chunks, dict) or chunks != meta.get("zarr_coordinate_chunks")
                    or chunks.keys() != set(attrs["zarr_schema_spec"]) - ALL_GRID_VAR_NAMES):
                raise ValueError
            _verify_grid_chunks(Path(root.store.root), chunks)
        except (OSError, TypeError, ValueError) as exc:
            raise ValueError("Missing or invalid Zarr coordinate chunks or inventory. Reinitialize the store.") from exc
    return plan


def verified_marker(path: Path, attrs: Any, bounds: Any) -> dict[str, Any] | None:
    from marine_extremes.sharding.partition import zarr_region_events_path

    shard = bounds.shard
    companion = zarr_region_events_path(path, shard)
    try:
        marker = json.loads(shard_marker_path(path, shard.index, shard.count).read_text(encoding="utf-8"))
        if (isinstance(marker, dict) and marker["status"] == "complete"
                and marker["run_id"] == attrs["run_id"] and marker["experiment_hash"] == attrs["experiment_hash"]
                and marker["shard_index"] == shard.index and marker["shard_count"] == shard.count
                and marker["shard_bounds"] == _shard_bounds_dict(bounds)
                and not companion.is_symlink() and companion.is_file()
                and marker["companion_parquet"] == str(companion.resolve())
                and marker["companion_size"] == companion.stat().st_size
                and marker["companion_sha256"] == file_sha256(companion)):
            with pq.ParquetFile(companion) as pf:
                if marker["n_events"] != pf.metadata.num_rows:
                    return None
            if "grid_chunks" in marker:
                chunks = marker["grid_chunks"]
                if not isinstance(chunks, dict) or chunks.keys() != ALL_GRID_VAR_NAMES.intersection(attrs["zarr_schema_spec"]):
                    return None
                _verify_grid_chunks(path, chunks)
            return marker
    except (OSError, KeyError, TypeError, ValueError):
        pass
    return None


_MODERN_MANIFEST_KEYS = ("run_id", "zarr_shard_bounds", "zarr_grid_spec", "zarr_schema_spec")


def inspect_zarr_shards(root: Any, store_path: Path, *, shard_index: int | None = None) -> dict[str, Any]:
    """Return JSON-safe shard coverage and reject unverified new-format stores."""
    attrs = dict(root.attrs)
    raw_meta = attrs.get("marine_extremes_metadata_json")
    embedded_meta: dict[str, Any] = {}
    if raw_meta is not None:
        try:
            parsed = json.loads(raw_meta)
        except (TypeError, ValueError) as exc:
            raise ValueError("Invalid marine_extremes_metadata_json in Zarr store.") from exc
        if not isinstance(parsed, dict):
            raise ValueError("Invalid marine_extremes_metadata_json in Zarr store.")
        embedded_meta = parsed

    count = int(attrs.get("zarr_shard_count", 0) or 0)
    run_id = attrs.get("run_id")
    is_modern = (
        any(k in attrs for k in _MODERN_MANIFEST_KEYS)
        or any(k in embedded_meta for k in _MODERN_MANIFEST_KEYS)
        or (store_path / ".mx_shards").exists()
    )
    if count <= 0 and not is_modern:
        _verify_store_chunks(root, store_path, required=False)
        return {"status": "not_sharded", "missing_shards": [], "mismatched_shards": []}
    if run_id is None and not is_modern:
        if count > 1:
            warnings.warn(
                "Legacy sharded Zarr store has no per-shard completion markers; completeness is unverified.",
                UserWarning,
                stacklevel=3,
            )
        return {
            "status": "legacy_unverified",
            "shard_count": count,
            "missing_shards": [],
            "mismatched_shards": [],
            "coverage_mask": [True] * count,
        }
    if count < 1:
        raise ValueError("Sharded Zarr metadata contains modern manifest fields but no valid zarr_shard_count.")
    expected_plan = region_plan(root)
    experiment_hash = attrs.get("experiment_hash")
    if shard_index is not None:
        if not isinstance(shard_index, int) or not 0 <= shard_index < count:
            raise ValueError(f"Invalid shard_index={shard_index} for shard_count={count}.")
        path = shard_marker_path(store_path, shard_index, count)
        marker = verified_marker(store_path, attrs, expected_plan[shard_index])
        markers: list[dict[str, Any] | None] = [None] * count
        markers[shard_index] = marker
        coverage = [False] * count
        coverage[shard_index] = marker is not None
        missing = [shard_index] if (marker is None and not path.exists()) else []
        mismatched = [shard_index] if (marker is None and path.exists()) else []
        status = "complete" if (count == 1 and marker is not None) else "incomplete"
        return {
            "status": status,
            "run_id": run_id,
            "experiment_hash": experiment_hash,
            "shard_count": count,
            "missing_shards": missing,
            "mismatched_shards": mismatched,
            "coverage_mask": coverage,
            "shard_markers": markers,
        }
    missing = []
    mismatched = []
    coverage = []
    markers = []
    for index in range(count):
        path = shard_marker_path(store_path, index, count)
        marker = verified_marker(store_path, attrs, expected_plan[index])
        if marker is None:
            (missing if not path.exists() else mismatched).append(index)
            coverage.append(False)
        else:
            coverage.append(True)
        markers.append(marker)
    if len({m["shard_config_hash"] for m in markers if m is not None}) > 1:
        # The store attrs carry no expected hash, so every verified shard of an inconsistent plan is suspect.
        mismatched = sorted({*mismatched, *(i for i, m in enumerate(markers) if m is not None)})
    status = "complete" if not missing and not mismatched else "incomplete"
    return {
        "status": status,
        "run_id": run_id,
        "experiment_hash": experiment_hash,
        "shard_count": count,
        "missing_shards": missing,
        "mismatched_shards": mismatched,
        "coverage_mask": coverage,
        "shard_markers": markers,
    }


class _ZarrWriter:
    writes_grids: bool = True

    def __init__(self, path: Path, spec: OutputSpec) -> None:
        import zarr

        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self.spec = spec
        self._tmp_path = _staging_path(path, self)
        self._stage_lock = _StageLock(self._tmp_path)
        self._finalized = False
        self._schema: pa.Schema | None = None
        self._ev_grp: Any = None
        self._ev_cols_order: list[str] = []

        safe_attrs: dict[str, Any] = {
            k: (v if isinstance(v, (str, int, float, bool)) else json.dumps(v, default=str))
            for k, v in spec.attrs.items()
            if v is not None
        }
        safe_attrs.update(_common_meta_attrs(spec, "zarr"))

        try:
            if spec.has_grids:
                coords: dict[str, Any] = {}
                for d in spec.spatial_dims:
                    cvals = np.asarray(spec.spatial_coords[d])
                    coords[d] = np.asarray(to_str_list(cvals.tolist()), dtype=str) if is_str_dtype(cvals.dtype) else cvals
                if spec.has_clim:
                    coords["doy"] = np.arange(1, spec.year_len + 1, dtype=np.int32)
                    if spec.moving_years is not None:
                        coords["year"] = spec.moving_years.astype(np.int32)
                if spec.has_ts:
                    coords[spec.time_dim] = coerce_time_for_zarr(spec.det_time)

                units_str = str(spec.attrs.get("units", "")).strip()
                var_items = [
                    (name, dims, shape, dt, fill, grid_var_attrs(name, units_str))
                    for name, dims, shape, dt, fill in spec.grid_var_specs()
                ]
                _create_zarr_grid_shell(self._tmp_path, var_items, coords, safe_attrs, spatial_ndim=len(spec.spatial_dims))
                self._group: Any = zarr.open_group(str(self._tmp_path), mode="r+")
            else:
                self._group = zarr.open_group(str(self._tmp_path), mode="w")
                for k, v in safe_attrs.items():
                    self._group.attrs[k] = v
        except BaseException:
            self.close()
            raise

    def _init_events_group(self, schema: pa.Schema) -> None:
        group_name = _available_name("events", (*self.spec.spatial_dims, self.spec.time_dim))
        self._group.attrs["marine_extremes_events_group"] = group_name
        grp = self._group.create_group(group_name)
        self._ev_grp = grp
        self._ev_cols_order = []
        for fld in schema:
            name = fld.name
            if name == "event_type":
                dt: Any = np.int8
            elif name in DATE_EVENT_COLS:
                dt = np.int32
            elif pa.types.is_boolean(fld.type):
                dt = np.bool_
            elif pa.types.is_string(fld.type) or pa.types.is_large_string(fld.type):
                dt = str
            else:
                dt = fld.type.to_pandas_dtype()
            grp.create_array(name, shape=(0,), chunks=(4096,), dtype=dt)
            self._ev_cols_order.append(name)
        grp.attrs["event_columns"] = list(self._ev_cols_order)

    def write_grid_tile(self, name: str, tile: SpatialTile, data: np.ndarray, extra_ndims: int) -> None:
        arr = self._group[name]
        vals = np.asarray(data)
        if self.spec.spatial_dims:
            idx = tuple(tile.isel_dict[d] for d in self.spec.spatial_dims) + (slice(None),) * extra_ndims
            arr[idx] = vals
        elif extra_ndims == 0:
            arr[()] = float(vals.reshape(()))
        else:
            arr[:] = vals

    def write_empty_tile(self, tile: SpatialTile) -> None:
        _write_zarr_empty_tile(self, tile)

    def write_events_table(self, tbl: pa.Table) -> None:
        if self._schema is None:
            self._schema = tbl.schema
        if not self.spec.write_events or tbl.num_rows == 0:
            return
        if self._ev_grp is None:
            self._init_events_group(tbl.schema)
        for fld in tbl.schema:
            vals = _encode_event_col_numpy(fld, tbl.column(fld.name), bool_dtype=np.bool_)
            self._ev_grp[fld.name].append(vals)

    def finalize(self, empty_schema: pa.Schema | None, grid_offsets: np.ndarray | None) -> None:
        if self.spec.write_events and grid_offsets is not None:
            schema = self._schema or empty_schema
            if self._ev_grp is None and schema is not None:
                self._init_events_group(schema)
            if self._ev_grp is not None:
                self._ev_grp.create_array("grid_offsets", data=np.asarray(grid_offsets, dtype=np.int64))
        if self._group is not None:
            for k, v in self.spec.attrs.items():
                if v is not None:
                    self._group.attrs[k] = v if isinstance(v, (str, int, float, bool)) else json.dumps(v, default=str)
            self._group.attrs["marine_extremes_metadata_json"] = json.dumps(self.spec.attrs, default=str)
            self._group.attrs["marine_extremes_grid_chunks"] = json.dumps(_store_grid_chunks(self._group, self._tmp_path))
        self._ev_grp = None
        self._group = None
        _replace_directory(self._tmp_path, self.path)
        self._finalized = True
        self._stage_lock.release()

    def close(self) -> None:
        self._ev_grp = None
        self._group = None
        if not self._finalized:
            _cleanup_path(self._tmp_path)
        self._stage_lock.release()


def _zarr_events_group(root: Any) -> Any:
    import zarr

    group = root.get(root.attrs.get("marine_extremes_events_group", "events"))
    return group if isinstance(group, zarr.Group) else None


def _read_zarr_events_group(
    grp: Any,
    *,
    start: int | None = None,
    stop: int | None = None,
    calendar: str | None = None,
    date_resolution: str | None = None,
) -> pa.Table:
    order = list(grp.attrs.get("event_columns", [k for k in grp.keys() if k != "grid_offsets"]))
    cols: dict[str, Any] = {}
    is_slice = start is not None and stop is not None
    length = (stop - start) if is_slice else None
    for name in order:
        arr_z = grp[name]
        if is_slice:
            assert start is not None and stop is not None and length is not None
            raw = np.asarray(arr_z[start:stop]) if length > 0 else np.array([], dtype=arr_z.dtype)
        else:
            raw = np.asarray(arr_z[:])
        cols[name] = decode_event_column(name, raw, calendar=calendar, date_resolution=date_resolution)
    return pa.table(cols)


def _write_zarr_empty_tile(writer: _ZarrWriter | _ZarrRegionWriter, tile: SpatialTile) -> None:
    # to_zarr(compute=False) uses Zarr's default 0 fill_value for int8; write CATEGORY_MISSING explicitly.
    if not writer.spec.has_ts:
        return
    n_det = int(writer.spec.det_time.shape[0])
    for name, enabled in (
        ("daily_category_ts", writer.spec.write_daily_category_ts),
        ("event_category_ts", writer.spec.write_event_category_ts),
        *((name, name in writer.spec.diagnostic_names) for name in DIAGNOSTIC_NAMES[2:]),
    ):
        if enabled:
            miss = np.full((*tile.tile_shape, n_det), 0 if name in DIAGNOSTIC_NAMES else CATEGORY_MISSING, dtype=np.int8)
            writer.write_grid_tile(name, tile, miss, 1)


class _ZarrRegionWriter:
    """Write one exclusively claimed shard of a shared grid."""

    writes_grids: bool = True

    def __init__(self, path: Path, spec: OutputSpec) -> None:
        import zarr

        from marine_extremes.io.tabular import _TabularWriter

        if spec.zarr_region_outer_start is None or not spec.spatial_dims:
            raise ValueError("_ZarrRegionWriter requires zarr_region_outer_start and non-empty spatial_dims.")
        self.path = path
        self.spec = spec
        self._outer_start = int(spec.zarr_region_outer_start)
        self._outer_dim = spec.spatial_dims[0]
        self._group: Any = zarr.open_group(str(path), mode="r+")
        marker = shard_marker_path(path, spec.attrs["shard_index"], spec.attrs["shard_count"])
        marker.parent.mkdir(exist_ok=True)
        self._claim = ExitStack()
        self._claim.enter_context(_output_lock(marker))
        self._ev_writer = None
        try:
            if not spec.attrs.get("run_id") or self._group.attrs.get("run_id") != spec.attrs["run_id"]:
                raise ValueError("Zarr run_id changed before shard write.")
            marker.unlink(missing_ok=True)
            assert spec.zarr_region_events_path is not None
            self._stage = _staging_path(spec.zarr_region_events_path, self)
            ev_spec = dataclasses.replace(spec, attrs={**spec.attrs, "out_format": "parquet"})
            self._ev_writer = _TabularWriter(self._stage, "parquet", ev_spec)
        except BaseException:
            self._claim.close()
            raise

    def _shifted_index(self, tile: SpatialTile, extra_ndims: int) -> tuple[slice, ...]:
        parts: list[slice] = []
        for d in self.spec.spatial_dims:
            sl = tile.isel_dict[d]
            if d == self._outer_dim:
                parts.append(slice(sl.start + self._outer_start, sl.stop + self._outer_start))
            else:
                parts.append(sl)
        parts.extend([slice(None)] * extra_ndims)
        return tuple(parts)

    def write_grid_tile(self, name: str, tile: SpatialTile, data: np.ndarray, extra_ndims: int) -> None:
        arr = self._group[name]
        arr[self._shifted_index(tile, extra_ndims)] = data

    def write_empty_tile(self, tile: SpatialTile) -> None:
        _write_zarr_empty_tile(self, tile)

    def write_events_table(self, tbl: pa.Table) -> None:
        if self._ev_writer is not None:
            self._ev_writer.write_events_table(tbl)

    def finalize(
        self,
        empty_schema: pa.Schema | None,
        grid_offsets: np.ndarray | None,
        *,
        summary: dict[str, Any] | None = None,
    ) -> None:
        if self._ev_writer is not None:
            # Refresh snapshot so post-loop metadata (crossed/degenerate counts, timing_breakdown) reaches the footer.
            self._ev_writer._base_meta["metadata"] = {**self.spec.attrs, "out_format": "parquet"}
            self._ev_writer.finalize(empty_schema, grid_offsets, summary=summary)
            self._ev_writer = None
        from marine_extremes.result import DetectResult
        from marine_extremes.sharding.validation import verify_clim, verify_shard_identity

        self._group = None
        with DetectResult.open(self._stage) as events:
            verify_shard_identity(events.metadata, self.spec.attrs)
            if events.events is None:
                raise ValueError("Invalid staged shard companion.")
        pairs = [(self._stage, self.spec.zarr_region_events_path)]
        if self.spec.staged_clim is not None:
            verify_clim(self.spec.staged_clim, self.spec)
            pairs.append((self.spec.staged_clim, Path(self.spec.attrs["clim_out"])))

        def complete() -> None:
            # The published companion's footer is the authoritative count (a missing summary must not record 0).
            with pq.ParquetFile(self.spec.zarr_region_events_path) as pf:
                _write_shard_marker(self.spec, self.path, pf.metadata.num_rows)

        publish_staged_outputs(pairs, verify=complete)

    def close(self) -> None:
        if self._ev_writer is not None:
            try:
                self._ev_writer.close()
            except Exception:
                pass
            self._ev_writer = None
        self._group = None
        _cleanup_path(self._stage)
        self._claim.close()


class _ZarrAdapter:
    def create_writer(self, path: Path, spec: OutputSpec) -> _ZarrWriter | _ZarrRegionWriter:
        if spec.zarr_region_outer_start is not None:
            return _ZarrRegionWriter(path, spec)
        return _ZarrWriter(path, spec)

    def _read_events(
        self,
        path: Path,
        *,
        start: int | None = None,
        stop: int | None = None,
        calendar: str | None = None,
        date_resolution: str | None = None,
    ) -> pa.Table:
        import zarr

        root = zarr.open_group(str(path), mode="r")
        meta_json = root.attrs.get("marine_extremes_metadata_json", "{}")
        meta = json.loads(meta_json) if meta_json else {}
        cal = calendar if calendar is not None else meta.get("calendar")
        dres = date_resolution if date_resolution is not None else meta.get("date_resolution")
        return _read_zarr_events_group(_zarr_events_group(root), start=start, stop=stop, calendar=cal, date_resolution=dres)

    def open(
        self,
        path: Path,
        *,
        events_in_memory: bool,
        allow_incomplete: bool = False,
        shard_index: int | None = None,
    ) -> tuple[xr.Dataset | None, EventCatalog | None, dict[str, Any], list[Any]]:
        import zarr

        root = zarr.open_group(str(path), mode="r")
        completion = inspect_zarr_shards(root, path, shard_index=shard_index)
        if completion["status"] == "incomplete" and not allow_incomplete:
            raise ValueError(
                "Incomplete or mismatched sharded Zarr store: "
                f"missing shards={completion['missing_shards']}, "
                f"mismatched shards={completion['mismatched_shards']}. "
                "Finish/resume the shards or explicitly pass allow_incomplete=True."
            )
        meta_json = root.attrs.get("marine_extremes_metadata_json", "{}")
        metadata = json.loads(meta_json) if meta_json else {}
        metadata["shard_completion"] = completion
        metadata["missing_shards"] = completion["missing_shards"]
        metadata["coverage_mask"] = completion.get("coverage_mask")
        cal = metadata.get("calendar")
        dres = metadata.get("date_resolution")
        spatial_dims = tuple(json.loads(root.attrs.get("marine_extremes_spatial_dims", "[]")))
        spatial_shape = tuple(json.loads(root.attrs.get("marine_extremes_spatial_shape", "[]")))
        saved_coords = (
            _deserialize_spatial_coords(json.loads(root.attrs["marine_extremes_spatial_coords_json"]))
            if "marine_extremes_spatial_coords_json" in root.attrs
            else {}
        )
        spatial_coords = {
            d: (np.asarray(root[d][:]) if d in root else saved_coords.get(d, np.arange(n, dtype=np.int64)))
            for d, n in zip(spatial_dims, spatial_shape, strict=False)
        }
        has_grids = any(v in root for v in ALL_GRID_VAR_NAMES)

        catalog = None
        ev_grp = _zarr_events_group(root)
        if ev_grp is not None and "grid_offsets" in ev_grp:
            grid_offsets = ev_grp["grid_offsets"][...]
            if events_in_memory:
                store = MemoryEventStore(
                    _read_zarr_events_group(ev_grp, calendar=cal, date_resolution=dres),
                    calendar=cal,
                    date_resolution=dres,
                )
            else:
                store = DiskEventStore(
                    path,
                    slice_fn=lambda s, e: self._read_events(path, start=s, stop=e, calendar=cal, date_resolution=dres),
                    read_all_fn=lambda: self._read_events(path, calendar=cal, date_resolution=dres),
                    calendar=cal,
                    date_resolution=dres,
                )
            catalog = EventCatalog(
                None, grid_offsets, spatial_dims, spatial_shape, spatial_coords, store=store,
                coord_roles=geography.unpack_coord_roles(metadata.get(geography.COORD_ROLES_ATTR)),
            )

        grids_ds = None
        if has_grids:
            with warnings.catch_warnings():
                warnings.filterwarnings(
                    "ignore",
                    message=r".*\.mx_shards.*",
                    category=UserWarning,
                )
                grids_ds = xr.open_zarr(path, consolidated=False)
        return grids_ds, catalog, metadata, ([grids_ds] if grids_ds is not None else [])
