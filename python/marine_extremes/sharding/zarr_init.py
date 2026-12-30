"""Build and publish immutable Zarr region manifests."""

from __future__ import annotations

import json
import uuid
from pathlib import Path
from typing import Any

from marine_extremes.io.common import _output_lock, publish_staged_outputs, validate_save_target
from marine_extremes.io.zarr import _shard_bounds_dict, _store_grid_chunks, region_plan, region_schema, verified_marker
from marine_extremes.sharding.partition import zarr_region_events_path
from marine_extremes.sharding.region import init_zarr_output as init_zarr_output


def publish_region(stage: Path, path: Path, bounds: list[Any], resume: bool, reinitialize: bool) -> None:
    import zarr

    root = zarr.open_group(str(stage), mode="r+")
    metadata = json.loads(root.attrs["marine_extremes_metadata_json"])
    plan = {
        "run_id": uuid.uuid4().hex,
        "zarr_shard_count": len(bounds),
        "zarr_shard_bounds": [_shard_bounds_dict(b) for b in bounds],
        "zarr_grid_spec": {
            "spatial_shape": list(bounds[0].full_spatial_shape),
            "spatial_dims": json.loads(root.attrs["marine_extremes_spatial_dims"]),
        },
        "zarr_schema_spec": region_schema(root),
        "zarr_coordinate_chunks": _store_grid_chunks(root, stage, coordinates_only=True),
    }
    root.attrs.update({**plan, "marine_extremes_metadata_json": json.dumps({**metadata, **plan})})
    with _output_lock(path.resolve().with_suffix(".region")):
        validate_save_target(path, fmt="zarr", overwrite=resume or reinitialize, allow_region_store=True)
        owned = {}
        if path.exists():
            old = zarr.open_group(str(path), mode="r")
            previous = region_plan(old, verify_coordinates=not reinitialize)
            if not reinitialize:
                for key in ("zarr_shard_count", "event", "freq"):
                    if old.attrs[key] != root.attrs[key]:
                        raise ValueError(f"Existing {key} differs. Use reinitialize=True or a fresh store.")
                if all(old.attrs.get(k) == root.attrs[k] for k in (
                    "experiment_hash", "zarr_schema_spec", "zarr_grid_spec", "events_dtype",
                    "clim_dtype", "intensity_dtype", "working_dtype",
                )):
                    return
            for b in previous:
                companion = zarr_region_events_path(path, b.shard)
                if verified_marker(path, old.attrs, b):
                    owned[companion] = companion.lstat()
        for b in bounds:
            companion = zarr_region_events_path(path, b.shard)
            if companion not in owned and (companion.exists() or companion.is_symlink()):
                raise FileExistsError(f"Refusing to replace unverified companion '{companion}'.")
        publish_staged_outputs([(stage, path)])
        for companion, identity in owned.items():
            if companion.exists() and companion.lstat() == identity:
                companion.unlink()
