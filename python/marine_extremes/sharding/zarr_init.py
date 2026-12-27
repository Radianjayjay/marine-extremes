"""Safety, provenance, and resumable initialization for sharded Zarr output."""

from __future__ import annotations

import json
import shutil
import uuid
from pathlib import Path
from typing import Any

from marine_extremes.io.common import _replace_directory, _staging_path, validate_save_target
from marine_extremes.io.zarr import _shard_bounds_dict
from marine_extremes.sharding.partition import ShardSpec, compute_shard_spatial_bounds
from marine_extremes.sharding.region import init_zarr_output as _init_zarr_output


def _working_dtype_for_baseline(baseline: Any, working_dtype: str) -> str:
    if working_dtype != "auto":
        return working_dtype
    from marine_extremes.baselines import ExternalClimatology, normalize_baseline

    base = normalize_baseline(baseline)
    if isinstance(base, ExternalClimatology):
        dtype = getattr(base.seas, "dtype", None)
        if dtype is not None and str(dtype) in ("float32", "float64"):
            return str(dtype)
    return working_dtype


def init_zarr_output(
    data: Any,
    out: str | Path,
    *,
    shard_count: int,
    working_dtype: str = "auto",
    resume: bool = False,
    reinitialize: bool = False,
    **kwargs: Any,
) -> Path:
    """Initialize one run's store and persist its immutable shard-completion plan.

    Existing stores are never silently reinitialized. With ``resume=True`` they
    must already carry a v1 run identity; per-shard validation remains in detect().
    ``reinitialize=True`` is the explicit changed-configuration path used by
    ``detect(resume=True)``: build a fresh sibling store, then atomically replace
    the old store with recoverable rollback.
    """
    out_path = validate_save_target(Path(out), fmt="zarr", overwrite=bool(resume or reinitialize))
    init_path = out_path
    staged = False
    if out_path.exists():
        if not reinitialize:
            if not resume:
                # Preserve the original initializer's companion-path checks and error.
                return _init_zarr_output(data, out_path, shard_count=shard_count, working_dtype=working_dtype, **kwargs)
            import zarr

            root = zarr.open_group(str(out_path), mode="r")
            if not root.attrs.get("run_id"):
                raise ValueError(
                    f"Cannot resume legacy sharded Zarr store '{out_path}' without run_id; "
                    "initialize a fresh output store."
                )
            existing_count = root.attrs.get("zarr_shard_count")
            if int(existing_count or 0) != int(shard_count):
                raise ValueError(
                    f"Cannot resume sharded Zarr store '{out_path}': existing shard_count="
                    f"{existing_count} != requested shard_count={shard_count}; "
                    "pass reinitialize=True or use a fresh output store."
                )
            req_event = kwargs.get("event")
            if req_event is not None and root.attrs.get("event") not in (None, req_event):
                raise ValueError(
                    f"Cannot resume sharded Zarr store '{out_path}': existing event={root.attrs.get('event')!r} "
                    f"!= requested event={req_event!r}; pass reinitialize=True or use a fresh output store."
                )
            req_freq = kwargs.get("freq")
            if req_freq is not None and root.attrs.get("freq") not in (None, req_freq):
                raise ValueError(
                    f"Cannot resume sharded Zarr store '{out_path}': existing freq={root.attrs.get('freq')!r} "
                    f"!= requested freq={req_freq!r}; pass reinitialize=True or use a fresh output store."
                )
            return out_path
        init_path = _staging_path(out_path, object())
        staged = True

    baseline = kwargs.get("baseline")
    manifest_dtype = working_dtype
    working_dtype = _working_dtype_for_baseline(baseline, working_dtype)
    auto_identity: tuple[str, str] | None = None
    if manifest_dtype == "auto" and working_dtype != "auto":
        # The store arrays use the external reference precision, but workers
        # fingerprint their original (auto) target dtype before promotion.
        from marine_extremes.spool_cache import input_identity
        from marine_extremes.streaming import open_data_input, resolve_working_dtype

        opened = open_data_input(
            data,
            var=kwargs.get("var"),
            time=kwargs.get("time"),
            time_dim=kwargs.get("time_dim", "auto"),
            squeeze_singleton=False if kwargs.get("region") is not None else kwargs.get("squeeze_singleton", False),
        )
        try:
            auto_identity = (
                input_identity(
                    opened,
                    data,
                    kwargs.get("mask"),
                    kwargs.get("align_time", "exact"),
                    kwargs.get("region"),
                    working_dtype="auto",
                ),
                str(resolve_working_dtype(opened.da, "auto")),
            )
        finally:
            opened.close()
    try:
        result = _init_zarr_output(
            data,
            init_path,
            shard_count=shard_count,
            working_dtype=working_dtype,
            **kwargs,
        )
        if staged:
            _replace_directory(Path(result), out_path)
            result = out_path
            # Old companion Parquet files belong to the previous run_id.
            for companion in out_path.parent.glob(f"{out_path.stem}.shard_*_of_*.parquet"):
                if companion.is_file() and not companion.is_symlink():
                    companion.unlink()
    except BaseException:
        if staged and init_path.exists():
            shutil.rmtree(init_path, ignore_errors=True)
        raise

    import zarr

    root = zarr.open_group(str(result), mode="r+")
    meta_json = root.attrs.get("marine_extremes_metadata_json", "{}")
    metadata = json.loads(meta_json) if meta_json else {}
    if auto_identity is not None:
        from marine_extremes.sharding.partition import compute_shard_config_hash

        input_hash, identity_dtype = auto_identity
        keys = (
            "event", "freq", "compat", "compat_profile", "threshold_method",
            "pctile_high", "pctile_low", "std_high", "std_low",
            "window_half_width", "smooth_width", "min_duration", "max_gap",
            "max_pad_length", "min_valid_fraction", "min_valid_count",
            "lower_bound", "bound_policy", "marine_extremes_version",
            "provenance_schema", "working_dtype", "calendar", "detect_period",
            "det_time_len", "input_hash", "baseline_hash",
        )
        fields = {key: root.attrs[key] for key in keys if key in root.attrs}
        if root.attrs.get("threshold_method") == "std":
            fields.pop("pctile_high", None)
            fields.pop("pctile_low", None)
        else:
            fields.pop("std_high", None)
            fields.pop("std_low", None)
        fields.update(working_dtype=identity_dtype, input_hash=input_hash)
        fields.setdefault("lower_bound", None)
        if isinstance(fields.get("detect_period"), str):
            fields["detect_period"] = json.loads(fields["detect_period"])
        experiment_hash = compute_shard_config_hash(fields)
        root.attrs["input_hash"] = input_hash
        root.attrs["experiment_hash"] = experiment_hash
        metadata.update(input_hash=input_hash, experiment_hash=experiment_hash)
    run_id = uuid.uuid4().hex
    spatial_shape = json.loads(root.attrs.get("marine_extremes_spatial_shape", "[]"))
    bounds = [
        _shard_bounds_dict(compute_shard_spatial_bounds(tuple(spatial_shape), ShardSpec(i, shard_count)))
        for i in range(shard_count)
    ]
    schema = {
        name: {
            "shape": list(root[name].shape),
            "dtype": str(root[name].dtype),
        }
        for name in root.array_keys()
    }
    plan = {
        "run_id": run_id,
        "zarr_shard_count": int(shard_count),
        "zarr_shard_bounds": bounds,
        "zarr_grid_spec": {
            "spatial_shape": spatial_shape,
            "spatial_dims": json.loads(root.attrs.get("marine_extremes_spatial_dims", "[]")),
        },
        "zarr_schema_spec": schema,
    }
    metadata.update(plan)
    root.attrs["marine_extremes_metadata_json"] = json.dumps(metadata, default=str)
    for key, value in plan.items():
        root.attrs[key] = value
    stale_markers = result / ".mx_shards"
    if stale_markers.exists():
        shutil.rmtree(stale_markers)
    return result
