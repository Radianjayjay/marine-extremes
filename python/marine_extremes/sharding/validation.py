"""Shared shard metadata, ordering and index checks."""

from __future__ import annotations

import json
import warnings
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from marine_extremes.catalog import _validate_csr_offsets_structure, is_str_dtype, to_str_list, validate_csr_offsets
from marine_extremes.io.common import (
    OutputSpec,
    _deserialize_spatial_coords,
)
from marine_extremes.streaming import resolve_input_paths

from .partition import SHARD_META_KEYS, ShardSpec


@dataclass
class _ShardInfo:
    path: Path
    index: int
    count: int
    flat_start: int
    flat_end: int
    total_pixels: int
    outer_start: int | None
    outer_end: int | None
    spatial_dims: tuple[str, ...]
    full_spatial_shape: tuple[int, ...]
    shard_spatial_shape: tuple[int, ...]
    spatial_coords: dict[str, np.ndarray]
    config_hash: str
    metadata: dict[str, Any]
    summary: dict[str, Any] | None = None
    clim_out: str | None = None


def _resolve_shard_inputs(inputs: str | Path | Sequence[str | Path]) -> list[Path]:
    items = [inputs] if isinstance(inputs, (str, Path)) else list(inputs)
    paths: list[Path] = []
    for item in items:
        paths.extend(resolve_input_paths(item)[0])
    if not paths:
        raise ValueError("Expected at least one shard input path.")
    return paths


def _extract_shard_info_from_meta(
    path: Path,
    meta: dict[str, Any],
    *,
    shard_spatial_dims: tuple[str, ...],
    shard_spatial_shape: tuple[int, ...],
    spatial_coords: dict[str, np.ndarray],
    summary: dict[str, Any] | None = None,
) -> _ShardInfo:
    if "shard_index" not in meta or "shard_count" not in meta:
        raise ValueError(f"File '{path}' is missing shard metadata (shard_index / shard_count).")
    idx = int(meta["shard_index"])
    cnt = int(meta["shard_count"])
    ShardSpec(idx, cnt)  # validate bounds
    flat_start = int(meta["shard_flat_start"])
    flat_end = int(meta["shard_flat_end"])
    total_pixels = int(meta["shard_total_pixels"])
    outer_start = None if meta.get("shard_outer_start") is None else int(meta["shard_outer_start"])
    outer_end = None if meta.get("shard_outer_end") is None else int(meta["shard_outer_end"])
    raw_full_shape = meta.get("shard_spatial_shape")
    if isinstance(raw_full_shape, str):
        raw_full_shape = json.loads(raw_full_shape)
    full_shape = tuple(int(x) for x in raw_full_shape) if raw_full_shape is not None else shard_spatial_shape
    raw_dims = meta.get("shard_spatial_dims")
    if isinstance(raw_dims, str):
        raw_dims = json.loads(raw_dims)
    dims = tuple(str(x) for x in raw_dims) if raw_dims is not None else shard_spatial_dims
    cfg_hash = str(meta.get("shard_config_hash", ""))
    clim_out = meta.get("clim_out")
    return _ShardInfo(
        path=path,
        index=idx,
        count=cnt,
        flat_start=flat_start,
        flat_end=flat_end,
        total_pixels=total_pixels,
        outer_start=outer_start,
        outer_end=outer_end,
        spatial_dims=dims,
        full_spatial_shape=full_shape,
        shard_spatial_shape=shard_spatial_shape,
        spatial_coords=spatial_coords,
        config_hash=cfg_hash,
        metadata=dict(meta),
        summary=summary,
        clim_out=str(clim_out) if clim_out is not None else None,
    )


def _coords_equal(a: np.ndarray, b: np.ndarray) -> bool:
    if a.shape != b.shape:
        return False
    if is_str_dtype(a.dtype) and is_str_dtype(b.dtype):
        return to_str_list(a.tolist()) == to_str_list(b.tolist())
    if a.dtype != b.dtype:
        return False
    return bool(np.array_equal(a, b, equal_nan=True) if np.issubdtype(a.dtype, np.floating) else np.array_equal(a, b))


def _shard_info_from_arrow_blob(
    path: Path,
    raw_meta: bytes,
    *,
    summary: dict[str, Any] | None = None,
) -> _ShardInfo:
    blob = json.loads(raw_meta.decode("utf-8"))
    return _extract_shard_info_from_meta(
        path,
        blob.get("metadata", {}),
        shard_spatial_dims=tuple(blob.get("spatial_dims", [])),
        shard_spatial_shape=tuple(int(x) for x in blob.get("spatial_shape", [])),
        spatial_coords=_deserialize_spatial_coords(blob.get("spatial_coords", {})),
        summary=summary,
    )


def _extract_shard_csr_slice(
    shard_off_raw: np.ndarray,
    inf: _ShardInfo,
    total_pixels: int,
    expected_rows: int,
    fmt_label: str,
) -> np.ndarray:
    raw = np.asarray(shard_off_raw)
    shard_n_pix = inf.flat_end - inf.flat_start
    if raw.size == total_pixels + 1 and total_pixels != shard_n_pix:
        try:
            raw = _validate_csr_offsets_structure(raw, total_pixels)
        except ValueError as exc:
            raise ValueError(f"Invalid global CSR grid_offsets before rebasing in {fmt_label} shard '{inf.path}': {exc}") from exc
        raw = raw[inf.flat_start : inf.flat_end + 1] - raw[inf.flat_start]
    try:
        return validate_csr_offsets(raw, shard_n_pix, expected_rows)
    except ValueError as exc:
        raise ValueError(f"Invalid CSR grid_offsets in {fmt_label} shard '{inf.path}': {exc}") from exc


def _validate_and_order_shards(infos: list[_ShardInfo]) -> tuple[list[_ShardInfo], dict[str, np.ndarray]]:
    """Validate completeness, non-duplication, config hash, and spatial continuity; return ordered shards + full coords."""
    if not infos:
        raise ValueError("No shards provided to merge_shards.")
    expected_count = infos[0].count
    for inf in infos[1:]:
        if inf.count != expected_count:
            raise ValueError(
                f"Inconsistent shard_count: '{infos[0].path}' has {expected_count}, '{inf.path}' has {inf.count}."
            )

    by_idx: dict[int, _ShardInfo] = {}
    for inf in infos:
        if inf.index in by_idx:
            raise ValueError(f"Duplicate shard index {inf.index} found in '{by_idx[inf.index].path}' and '{inf.path}'.")
        by_idx[inf.index] = inf

    missing = [i for i in range(expected_count) if i not in by_idx]
    if missing:
        raise ValueError(f"Missing shard(s) {missing} out of {expected_count}; cannot merge incomplete shard set.")

    ordered = [by_idx[i] for i in range(expected_count)]
    ref = ordered[0]
    if not any(inf.metadata.get("experiment_hash") for inf in ordered):
        warnings.warn("Legacy shards lack input fingerprints. Verify their sources and masks before use.", stacklevel=3)
    for inf in ordered[1:]:
        if (inf.config_hash != ref.config_hash
                or inf.metadata.get("experiment_hash") != ref.metadata.get("experiment_hash")):
            raise ValueError(
                f"Shard config hash mismatch between shard 0 ('{ref.path}': {ref.config_hash[:12]}) "
                f"and shard {inf.index} ('{inf.path}': {inf.config_hash[:12]}); "
                "all shards must come from the same detection configuration."
            )
        if inf.spatial_dims != ref.spatial_dims or inf.full_spatial_shape != ref.full_spatial_shape:
            raise ValueError(
                f"Spatial grid mismatch between shard 0 ({ref.spatial_dims}={ref.full_spatial_shape}) "
                f"and shard {inf.index} ({inf.spatial_dims}={inf.full_spatial_shape})."
            )
        if inf.total_pixels != ref.total_pixels:
            raise ValueError(
                f"total_pixels mismatch between shard 0 ({ref.total_pixels}) and shard {inf.index} ({inf.total_pixels})."
            )
        if (inf.outer_start is None) != (ref.outer_start is None):
            raise ValueError("Mixed outer-aligned and flat-split shards cannot be merged.")

    # Verify contiguous flat coverage [0, total_pixels)
    cursor = 0
    for inf in ordered:
        if inf.flat_start != cursor or inf.flat_end < inf.flat_start:
            raise ValueError(
                f"Non-contiguous shard pixel range at shard {inf.index}: "
                f"expected flat_start={cursor}, got [{inf.flat_start}, {inf.flat_end})."
            )
        cursor = inf.flat_end
    if cursor != ref.total_pixels:
        raise ValueError(f"Shards cover {cursor} pixels, expected {ref.total_pixels}.")

    # Reconstruct and validate full spatial coordinates
    full_coords: dict[str, np.ndarray] = {}
    is_outer = ref.outer_start is not None and bool(ref.spatial_dims)
    if is_outer:
        outer_dim = ref.spatial_dims[0]
        row_cursor = 0
        outer_parts: list[np.ndarray] = []
        for inf in ordered:
            assert inf.outer_start is not None and inf.outer_end is not None
            if inf.outer_start != row_cursor:
                raise ValueError(
                    f"Non-contiguous outer row range at shard {inf.index}: "
                    f"expected {row_cursor}, got [{inf.outer_start}, {inf.outer_end})."
                )
            row_cursor = inf.outer_end
            outer_parts.append(inf.spatial_coords[outer_dim])
            for d in ref.spatial_dims[1:]:
                if not _coords_equal(ref.spatial_coords[d], inf.spatial_coords[d]):
                    raise ValueError(f"Coordinate mismatch along '{d}' between shard 0 and shard {inf.index}.")
        if row_cursor != ref.full_spatial_shape[0]:
            raise ValueError(
                f"Shards cover {row_cursor} rows along '{outer_dim}', expected {ref.full_spatial_shape[0]}."
            )
        full_coords[outer_dim] = np.concatenate(outer_parts, axis=0)
        for d in ref.spatial_dims[1:]:
            full_coords[d] = ref.spatial_coords[d]
    else:
        for d in ref.spatial_dims:
            for inf in ordered[1:]:
                if not _coords_equal(ref.spatial_coords[d], inf.spatial_coords[d]):
                    raise ValueError(f"Coordinate mismatch along '{d}' between shard 0 and shard {inf.index}.")
            full_coords[d] = ref.spatial_coords[d]

    return ordered, full_coords


def verify_shard_identity(meta: dict[str, Any], expected: dict[str, Any]) -> None:
    for key in (SHARD_META_KEYS - {"zarr_region_events_path"}) | {"experiment_hash", "run_id"}:
        value = meta.get(key)
        if key in ("shard_spatial_shape", "shard_spatial_dims") and isinstance(value, str):
            value = json.loads(value)
        if value != expected.get(key):
            raise ValueError(f"Shard {key} mismatch.")


def _verify_arrays(
    path: Path, expected: dict[str, tuple[tuple[int, ...], Any]], *, opens_result: bool = False,
) -> dict[str, Any]:
    from contextlib import ExitStack

    with ExitStack() as stack:
        if path.is_dir():
            import zarr

            from marine_extremes.io.zarr import _verify_store_chunks

            root = zarr.open_group(str(path), mode="r")
            arrays = root
            meta = dict(root.attrs)
            # Primary stores are verified by DetectResult.open immediately after schema checks.
            if not opens_result or meta.get("marine_extremes_grid_chunks") is None:
                _verify_store_chunks(root, path)
        else:
            import netCDF4

            from marine_extremes.sharding.merge import _read_nc_shard_meta

            nc = stack.enter_context(netCDF4.Dataset(str(path), "r"))
            arrays = nc.variables
            meta, _ = _read_nc_shard_meta(nc)
        for name, (shape, dtype) in expected.items():
            if name not in arrays or arrays[name].shape != shape or arrays[name].dtype != dtype:
                raise ValueError(f"Missing or incompatible shard array '{name}'.")
        return meta


def verify_clim(
    path: Path,
    spec: OutputSpec,
    *,
    expect_n_valid: bool | None = None,
    expect_trend: bool | None = None,
) -> None:
    import xarray as xr

    from marine_extremes.baselines import _SIDE_TREND_DTYPES, _trend_model
    from marine_extremes.io.common import TREND_VAR_NAMES

    arrays = {"seas": (spec.clim_shape, spec.clim_dtype)}
    for mode in ("high", "low"):
        if spec.attrs["event"] in (mode, "both"):
            arrays[f"thresh_{mode}"] = (spec.clim_shape, spec.clim_dtype)
    need_n_valid = spec.write_n_valid if expect_n_valid is None else bool(expect_n_valid)
    if need_n_valid:
        arrays["n_valid"] = (spec.clim_shape, np.dtype(np.int32))
    need_trend = (
        spec.write_trend
        or "detrend_schema_version" in spec.attrs
        or str(spec.attrs.get("baseline", "")).lower().startswith("detrended")
        if expect_trend is None
        else bool(expect_trend)
    )
    if need_trend:
        arrays.update({name: (spec.spatial_shape, np.dtype(np.float64)) for name in TREND_VAR_NAMES})
        arrays.update({name: (spec.spatial_shape, np.dtype(dt)) for name, dt in _SIDE_TREND_DTYPES.items()})
    verify_shard_identity(_verify_arrays(path, arrays), spec.attrs)
    if need_trend:
        ds = xr.open_zarr(path, consolidated=False) if path.is_dir() else xr.open_dataset(path)
        try:
            if _trend_model(ds) is None:
                raise ValueError("Companion detrended climatology is missing replay model metadata.")
        finally:
            ds.close()


def _resolve_recorded_clim_path(recorded: Any, shard_path: Path) -> Path | None:
    if not recorded:
        return None
    p = Path(str(recorded))
    if p.is_absolute():
        return p.resolve()
    if p.parent != Path(".") and p.exists():
        return p.resolve()
    sibling = shard_path.parent / p.name
    if sibling.exists():
        return sibling.resolve()
    if p.exists():
        return p.resolve()
    return sibling.resolve()


def open_verified_shard(
    out_path: Path,
    bounds: Any,
    spec: OutputSpec,
    *,
    clim_out: Path | None = None,
    zarr_region: bool = False,
    expect_n_valid: bool | None = None,
    expect_trend: bool | None = None,
) -> Any | None:
    """Return a verified shard, or None to recompute missing or corrupt output."""
    from marine_extremes.io.common import detect_file_format
    from marine_extremes.result import DetectResult

    if not out_path.exists():
        return None
    result = None
    try:
        fmt = detect_file_format(out_path)
        if fmt not in ("parquet", "netcdf", "zarr"):
            warnings.warn(f"resume=True does not support {fmt} shards; recomputing '{out_path}' explicitly.",
                          UserWarning, stacklevel=2)
            return None
        if clim_out is not None:
            verify_clim(clim_out, spec, expect_n_valid=expect_n_valid, expect_trend=expect_trend)
        if zarr_region:
            result = DetectResult._open_zarr_shard(out_path, bounds.shard.index)
            marker = result.metadata["shard_completion"]["shard_markers"][bounds.shard.index]
            if not marker or marker.get("shard_config_hash") != spec.attrs["shard_config_hash"]:
                result.close()
                return None
            events = DetectResult.open(spec.zarr_region_events_path)
            result.events = events.events
            result._closers.extend(events._closers)
            verify_shard_identity(events.metadata, spec.attrs)
            result.metadata.update(events.metadata, out_format="zarr")
        else:
            if fmt != "parquet":
                _verify_arrays(out_path, {n: (sh, dt) for n, _, sh, dt, _ in spec.grid_var_specs()}, opens_result=True)
            result = DetectResult.open(out_path)
            verify_shard_identity(result.metadata, spec.attrs)
            if fmt == "parquet":
                import math

                from marine_extremes.io.tabular import verify_parquet_shard

                if result.events is None:
                    raise ValueError("Shard events are missing.")
                n_pixels = int(math.prod(result.events.spatial_shape)) if result.events.spatial_shape else 1
                pixel_start = (
                    int(result.metadata.get("shard_flat_start", 0))
                    if result.metadata.get("shard_outer_start") is not None
                    else 0
                )
                verify_parquet_shard(
                    out_path,
                    spec.attrs.get("experiment_hash"),
                    result.events.grid_offsets,
                    n_pixels,
                    pixel_start=pixel_start,
                )
        if clim_out is not None:
            recorded_clim = _resolve_recorded_clim_path(result.metadata.get("clim_out"), out_path)
            if recorded_clim is None or recorded_clim != clim_out.resolve():
                raise ValueError("Shard companion clim_out path mismatch.")
        if result.events is None:
            raise ValueError("Shard events are missing.")
        result.metadata["resumed"] = True
        result.out_path = out_path
        return result
    except (OSError, ValueError, TypeError, KeyError, IndexError):
        if result is not None:
            result.close()
        return None
