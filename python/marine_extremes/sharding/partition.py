"""Shard bounds, scheduler detection and metadata."""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

_SHARD_FILENAME_RE = re.compile(r"\.shard_(\d+)_of_(\d+)(?:\.[^.]+)?$")

SHARD_META_KEYS: frozenset[str] = frozenset(
    {
        "shard_index",
        "shard_count",
        "shard_flat_start",
        "shard_flat_end",
        "shard_total_pixels",
        "shard_outer_start",
        "shard_outer_end",
        "shard_spatial_shape",
        "shard_spatial_dims",
        "shard_config_hash",
        "zarr_region_events_path",
    }
)


@dataclass(frozen=True)
class ShardSpec:
    """Zero-based spatial shard specification (``0 <= index < count``)."""

    index: int
    count: int

    def __post_init__(self) -> None:
        if isinstance(self.index, bool) or isinstance(self.count, bool):
            raise TypeError("ShardSpec index and count must be integers.")
        if not isinstance(self.index, int) or not isinstance(self.count, int):
            raise TypeError("ShardSpec index and count must be integers.")
        if self.count < 1:
            raise ValueError(f"Shard count must be >= 1, got {self.count}.")
        if not (0 <= self.index < self.count):
            raise ValueError(f"Shard index must satisfy 0 <= index < count ({self.count}), got {self.index}.")

    def __str__(self) -> str:
        return f"{self.index}/{self.count}"


@dataclass(frozen=True)
class ShardBounds:
    """Resolved spatial partition bounds for one shard."""

    shard: ShardSpec
    full_spatial_shape: tuple[int, ...]
    total_pixels: int
    outer_start: int | None
    outer_end: int | None
    flat_start: int
    flat_end: int
    is_outer_aligned: bool

    @property
    def flat_filter(self) -> tuple[int, int] | None:
        """Flat pixel limits are needed only when the outer axis was not sliced."""
        return None if self.is_outer_aligned else (self.flat_start, self.flat_end)

    @property
    def n_pixels(self) -> int:
        return self.flat_end - self.flat_start


def _parse_pbs_array_range(raw: str) -> tuple[int, int, int] | None:
    """Parse PBS_ARRAY_RANGE like '1-16' or '0-15:2' into (start, end, step)."""
    s = raw.strip()
    m = re.match(r"^(\d+)\s*-\s*(\d+)(?:\s*:\s*(\d+))?$", s)
    if not m:
        return None
    start, end = int(m.group(1)), int(m.group(2))
    step = int(m.group(3)) if m.group(3) else 1
    if step < 1 or end < start:
        return None
    return start, end, step


def detect_scheduler_shard() -> ShardSpec:
    """Detect zero-based ``ShardSpec`` from Slurm, PBS, or MPI job environment variables."""
    env = os.environ

    # 1. Slurm job array
    slurm_id_raw = env.get("SLURM_ARRAY_TASK_ID", "").strip()
    if slurm_id_raw:
        task_id = int(slurm_id_raw)
        task_min = int(env.get("SLURM_ARRAY_TASK_MIN", "0").strip() or "0")
        task_step = int(env.get("SLURM_ARRAY_TASK_STEP", "1").strip() or "1")
        if task_step < 1:
            raise ValueError(f"Invalid SLURM_ARRAY_TASK_STEP={task_step}.")
        offset = task_id - task_min
        if offset < 0 or offset % task_step != 0:
            raise ValueError(
                f"SLURM_ARRAY_TASK_ID={task_id} is inconsistent with "
                f"SLURM_ARRAY_TASK_MIN={task_min}, SLURM_ARRAY_TASK_STEP={task_step}."
            )
        index = offset // task_step
        count_raw = env.get("SLURM_ARRAY_TASK_COUNT", "").strip()
        max_raw = env.get("SLURM_ARRAY_TASK_MAX", "").strip()
        if count_raw:
            count = int(count_raw)
            if max_raw:
                task_max = int(max_raw)
                if (
                    task_max < task_min
                    or (task_max - task_min) % task_step != 0
                    or ((task_max - task_min) // task_step) + 1 != count
                ):
                    raise ValueError(
                        f"Non-contiguous/sparse Slurm job array detected "
                        f"(min={task_min}, max={task_max}, step={task_step}, count={count}); "
                        "use a contiguous --array range or explicit --shard index/count."
                    )
        else:
            if not max_raw:
                raise ValueError(
                    "SLURM_ARRAY_TASK_ID is set, but neither SLURM_ARRAY_TASK_COUNT nor SLURM_ARRAY_TASK_MAX is set."
                )
            task_max = int(max_raw)
            if task_max < task_min or (task_max - task_min) % task_step != 0:
                raise ValueError(
                    f"SLURM_ARRAY_TASK_MAX={task_max} is inconsistent with "
                    f"SLURM_ARRAY_TASK_MIN={task_min}, SLURM_ARRAY_TASK_STEP={task_step}."
                )
            count = ((task_max - task_min) // task_step) + 1
        return ShardSpec(index=index, count=count)

    # 2. PBS job array
    pbs_id_raw = env.get("PBS_ARRAY_INDEX", "").strip() or env.get("PBS_ARRAYID", "").strip()
    if pbs_id_raw:
        raw_idx = int(pbs_id_raw)
        pbs_min_raw = env.get("PBS_ARRAY_MIN", "").strip()
        pbs_range_raw = env.get("PBS_ARRAY_RANGE", "").strip()
        range_parsed = _parse_pbs_array_range(pbs_range_raw) if pbs_range_raw else None
        pbs_step = range_parsed[2] if range_parsed is not None else 1
        if pbs_min_raw:
            pbs_min = int(pbs_min_raw)
        elif range_parsed is not None:
            pbs_min = range_parsed[0]
        else:
            # Standard PBS array indices are 1-based.
            pbs_min = 1
        offset = raw_idx - pbs_min
        if offset < 0 or offset % pbs_step != 0:
            hint = " (set PBS_ARRAY_MIN=0 for 0-based PBS arrays)" if (raw_idx == 0 and pbs_min == 1) else ""
            raise ValueError(f"PBS array index {raw_idx} is inconsistent with start={pbs_min}, step={pbs_step}{hint}.")
        index = offset // pbs_step
        count_raw = env.get("MX_SHARD_COUNT", "").strip()
        if count_raw:
            count = int(count_raw)
        elif range_parsed is not None:
            r_start, r_end, r_step = range_parsed
            count = ((r_end - r_start) // r_step) + 1
        else:
            raise ValueError("PBS array index detected (PBS_ARRAY_INDEX/PBS_ARRAYID), but MX_SHARD_COUNT is not set.")
        return ShardSpec(index=index, count=count)

    # 3. MPI / srun rank & size
    for rank_var, size_var in (
        ("OMPI_COMM_WORLD_RANK", "OMPI_COMM_WORLD_SIZE"),
        ("PMI_RANK", "PMI_SIZE"),
        ("SLURM_PROCID", "SLURM_NTASKS"),
    ):
        r_raw = env.get(rank_var, "").strip()
        s_raw = env.get(size_var, "").strip()
        if r_raw or s_raw:
            if not (r_raw and s_raw):
                raise ValueError(f"Both {rank_var} and {size_var} must be set for MPI/srun auto-sharding.")
            return ShardSpec(index=int(r_raw), count=int(s_raw))

    raise ValueError(
        "shard='auto' could not detect scheduler array environment variables "
        "(checked Slurm SLURM_ARRAY_TASK_ID/SLURM_PROCID, PBS PBS_ARRAY_INDEX/PBS_ARRAYID, "
        "and MPI OMPI_COMM_WORLD_RANK/PMI_RANK)."
    )


def parse_shard(shard: str | tuple[int, int] | Sequence[int] | ShardSpec | None) -> ShardSpec | None:
    """Parse a shard specification from ``'auto'``, ``'i/N'``, ``(i, N)``, or ``ShardSpec``."""
    if shard is None:
        return None
    if isinstance(shard, ShardSpec):
        return shard
    if isinstance(shard, str):
        s = shard.strip()
        if not s:
            raise ValueError("shard string must be non-empty (expected 'auto' or 'index/count').")
        if s.lower() == "auto":
            return detect_scheduler_shard()
        parts = s.split("/")
        if len(parts) != 2:
            raise ValueError(f"Invalid shard specification {shard!r}; expected 'auto' or 'index/count' (e.g. '0/16').")
        try:
            idx = int(parts[0].strip())
            cnt = int(parts[1].strip())
        except ValueError as exc:
            raise ValueError(f"Invalid integer in shard specification {shard!r}.") from exc
        return ShardSpec(index=idx, count=cnt)
    if isinstance(shard, Sequence) and not isinstance(shard, (bytes, bytearray)):
        if len(shard) != 2:
            raise ValueError(f"shard tuple/sequence must have length 2 (index, count), got {shard!r}.")
        a, b = shard[0], shard[1]
        if (
            isinstance(a, bool)
            or isinstance(b, bool)
            or not isinstance(a, (int, np.integer))
            or not isinstance(b, (int, np.integer))
        ):
            raise TypeError(f"shard tuple elements must be integers, got {shard!r}.")
        return ShardSpec(index=int(a), count=int(b))
    raise TypeError(f"Unsupported shard type {type(shard).__name__}; expected str, (index, count), ShardSpec, or None.")


def compute_shard_spatial_bounds(
    spatial_shape: tuple[int, ...],
    shard: ShardSpec,
    *,
    allow_outer_split: bool = True,
) -> ShardBounds:
    """Partition ``spatial_shape`` into contiguous bounds for ``shard``.

    When ``allow_outer_split=True``, ``spatial_shape`` is non-empty, and ``spatial_shape[0] >= shard.count``,
    partitions cleanly along contiguous rows of axis 0 (yielding aligned Zarr/NetCDF slices and contiguous
    CSR offsets). Otherwise falls back to contiguous flat pixel bounds ``[flat_start, flat_end)``.
    """
    total_pixels = int(math.prod(spatial_shape)) if spatial_shape else 1
    if allow_outer_split and spatial_shape and spatial_shape[0] >= shard.count:
        n0 = int(spatial_shape[0])
        stride = int(math.prod(spatial_shape[1:])) if len(spatial_shape) > 1 else 1
        q, r = divmod(n0, shard.count)
        outer_start = shard.index * q + min(shard.index, r)
        outer_end = (shard.index + 1) * q + min(shard.index + 1, r)
        return ShardBounds(
            shard=shard,
            full_spatial_shape=tuple(int(x) for x in spatial_shape),
            total_pixels=total_pixels,
            outer_start=outer_start,
            outer_end=outer_end,
            flat_start=outer_start * stride,
            flat_end=outer_end * stride,
            is_outer_aligned=True,
        )
    q, r = divmod(total_pixels, shard.count)
    flat_start = shard.index * q + min(shard.index, r)
    flat_end = (shard.index + 1) * q + min(shard.index + 1, r)
    return ShardBounds(
        shard=shard,
        full_spatial_shape=tuple(int(x) for x in spatial_shape),
        total_pixels=total_pixels,
        outer_start=None,
        outer_end=None,
        flat_start=flat_start,
        flat_end=flat_end,
        is_outer_aligned=False,
    )


def shard_output_path(path: Path, shard: ShardSpec) -> Path:
    """Format a shard-specific output path: ``stem.shard_{index:04d}_of_{count:04d}.ext``."""
    p = Path(path)
    tag = f".shard_{shard.index:04d}_of_{shard.count:04d}"
    match = _SHARD_FILENAME_RE.search(p.name)
    if match:
        if tuple(map(int, match.groups())) != (shard.index, shard.count):
            raise ValueError(f"Output path '{p}' conflicts with requested shard {tag}.")
        return p
    if p.suffix:
        return p.with_name(f"{p.stem}{tag}{p.suffix}")
    return p.with_name(f"{p.name}{tag}")


def zarr_region_events_path(zarr_path: Path, shard: ShardSpec) -> Path:
    """Companion per-shard Parquet path for events written during ``zarr_region=True``."""
    return shard_output_path(Path(zarr_path).with_suffix(".parquet"), shard)


def _normalize_hash_value(val: Any) -> Any:
    if val is None or isinstance(val, (bool, int, str)):
        return val
    if isinstance(val, (float, np.floating)):
        f = float(val)
        return None if (math.isnan(f) or math.isinf(f)) else f
    if isinstance(val, np.integer):
        return int(val)
    if isinstance(val, (tuple, list)):
        return [_normalize_hash_value(x) for x in val]
    if isinstance(val, dict):
        return {str(k): _normalize_hash_value(v) for k, v in sorted(val.items(), key=lambda kv: str(kv[0]))}
    return str(val)


def compute_shard_config_hash(params: dict[str, Any]) -> str:
    """Compute a deterministic SHA-256 hex digest of run-defining detection parameters."""
    canonical = json.dumps(_normalize_hash_value(params), sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def shard_metadata_dict(
    bounds: ShardBounds,
    spatial_dims: tuple[str, ...],
    config_hash: str,
) -> dict[str, Any]:
    """Build canonical shard metadata fields embedded in shard results and files."""
    return {
        "shard_index": int(bounds.shard.index),
        "shard_count": int(bounds.shard.count),
        "shard_flat_start": int(bounds.flat_start),
        "shard_flat_end": int(bounds.flat_end),
        "shard_total_pixels": int(bounds.total_pixels),
        "shard_outer_start": int(bounds.outer_start) if bounds.outer_start is not None else None,
        "shard_outer_end": int(bounds.outer_end) if bounds.outer_end is not None else None,
        "shard_spatial_shape": list(bounds.full_spatial_shape),
        "shard_spatial_dims": list(spatial_dims),
        "shard_config_hash": str(config_hash),
    }
