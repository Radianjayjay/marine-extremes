"""Spatial partitioning, merge and concurrent region writes."""

from .catalog import open_shards
from .merge import main_merge, merge_shards
from .partition import (
    SHARD_META_KEYS,
    ShardBounds,
    ShardSpec,
    compute_shard_config_hash,
    compute_shard_spatial_bounds,
    detect_scheduler_shard,
    parse_shard,
    shard_metadata_dict,
    shard_output_path,
    zarr_region_events_path,
)
from .region import validate_zarr_region_store
from .zarr_init import init_zarr_output

__all__ = [
    "ShardSpec",
    "ShardBounds",
    "detect_scheduler_shard",
    "parse_shard",
    "compute_shard_spatial_bounds",
    "shard_output_path",
    "zarr_region_events_path",
    "compute_shard_config_hash",
    "shard_metadata_dict",
    "SHARD_META_KEYS",
    "init_zarr_output",
    "validate_zarr_region_store",
    "main_merge",
    "merge_shards",
    "open_shards",
]
