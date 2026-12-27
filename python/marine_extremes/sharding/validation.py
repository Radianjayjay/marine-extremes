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
    _deserialize_spatial_coords,
)
from marine_extremes.streaming import resolve_input_paths

from .partition import ShardSpec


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


def _resume_bounds_match(metadata: dict[str, Any], bounds: Any) -> bool:
    try:
        return (
            int(metadata["shard_index"]) == bounds.shard.index
            and int(metadata["shard_count"]) == bounds.shard.count
            and int(metadata["shard_flat_start"]) == bounds.flat_start
            and int(metadata["shard_flat_end"]) == bounds.flat_end
            and int(metadata["shard_total_pixels"]) == bounds.total_pixels
            and metadata.get("shard_outer_start") == bounds.outer_start
            and metadata.get("shard_outer_end") == bounds.outer_end
        )
    except (KeyError, TypeError, ValueError):
        return False


def verify_zarr_shard_resume(store_path: Path, bounds: Any, experiment_hash: str) -> bool:
    """Verify marker identity, bounds, and companion bytes before skipping work."""
    import zarr

    from marine_extremes.io.zarr import _shard_bounds_dict, file_sha256, shard_marker_path
    from marine_extremes.sharding.partition import zarr_region_events_path

    try:
        root = zarr.open_group(str(store_path), mode="r")
        run_id = root.attrs.get("run_id")
        if not run_id or root.attrs.get("experiment_hash") != experiment_hash:
            return False
        marker_path = shard_marker_path(store_path, bounds.shard.index, bounds.shard.count)
        with marker_path.open(encoding="utf-8") as handle:
            marker = json.load(handle)
        if (
            marker.get("status") != "complete"
            or marker.get("run_id") != run_id
            or marker.get("experiment_hash") != experiment_hash
            or marker.get("shard_bounds") != _shard_bounds_dict(bounds)
        ):
            return False
        companion = zarr_region_events_path(store_path, bounds.shard)
        if not companion.is_file() or Path(marker["companion_parquet"]) != companion.resolve():
            return False
        return (
            companion.stat().st_size == int(marker["companion_size"])
            and file_sha256(companion) == marker["companion_sha256"]
        )
    except (OSError, KeyError, TypeError, ValueError, json.JSONDecodeError):
        return False


def open_verified_shard(
    out_path: Path,
    bounds: Any,
    experiment_hash: str,
    *,
    clim_out: Path | None = None,
    zarr_region: bool = False,
) -> Any | None:
    """Open a reusable shard or return None so the caller recomputes it."""
    from marine_extremes.io.common import detect_file_format
    from marine_extremes.result import DetectResult

    if not out_path.exists():
        return None
    result = None
    clim_result = None
    try:
        if zarr_region:
            result = DetectResult.open(out_path, allow_incomplete=True)
        else:
            fmt = detect_file_format(out_path)
            if fmt not in ("parquet", "netcdf", "zarr"):
                warnings.warn(
                    f"resume=True does not support {fmt} shards; recomputing '{out_path}' explicitly.",
                    UserWarning,
                    stacklevel=2,
                )
                return None
            result = DetectResult.open(out_path)
        identity_matches = result.metadata.get("experiment_hash") == experiment_hash
        # Region-wide Zarr attrs describe the whole store; this shard's bounds
        # were already verified from its completion marker above.
        if not identity_matches or (not zarr_region and not _resume_bounds_match(result.metadata, bounds)):
            result.close()
            return None
        if clim_out is not None:
            clim_result = DetectResult.open(clim_out)
            if (
                clim_result.metadata.get("experiment_hash") != experiment_hash
                or not _resume_bounds_match(clim_result.metadata, bounds)
            ):
                result.close()
                clim_result.close()
                return None
            clim_result.close()
        if zarr_region:
            from marine_extremes.sharding.partition import zarr_region_events_path

            companion = zarr_region_events_path(out_path, bounds.shard)
            events = DetectResult.open(companion)
            result.events = events.events
            result._closers.extend(events._closers)
        result.metadata["resumed"] = True
        result.out_path = out_path
        return result
    except (OSError, ValueError, TypeError, KeyError, json.JSONDecodeError):
        if result is not None:
            result.close()
        if clim_result is not None:
            clim_result.close()
        return None
