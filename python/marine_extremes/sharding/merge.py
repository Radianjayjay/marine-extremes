"""Stream validated shards into a single output."""

from __future__ import annotations

import argparse
import errno
import os
import shutil
import sys
import tempfile
import warnings
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

# Patched through ``marine_extremes.sharding.merge.np`` by the slab-copy property test.
import numpy as np  # noqa: F401

from marine_extremes.io.common import (
    _cleanup_path,
    _output_lock,
    _staging_path,
    detect_file_format,
    publish_staged_outputs,
    publish_verification,
    resolve_out_format,
    validate_save_target,
)
from marine_extremes.sharding.merge_formats import (  # noqa: F401
    _SHARD_FILENAME_RE,
    _copy_grid_var_shard,
    _dst_chunk_shape,
    _kway_merge_csv_entries,
    _merge_csv_shards,
    _merge_feather_shards,
    _merge_metadata_dicts,
    _merge_netcdf_shards,
    _merge_parquet_shards,
    _merge_zarr_shards,
    _read_nc_coord,
    _read_nc_shard_meta,
    _scan_grid_shards,
    _shard_identity,
    _stitch_grid_events,
    _tabular_meta_header,
    _validate_grid_shard_schemas,
    _verify_shard_identities,
)
from marine_extremes.sharding.validation import _resolve_shard_inputs, _ShardInfo
from marine_extremes.streaming import _paths_overlap, validate_output_path

_MERGE_SLAB_BYTES = 64 * 1024 * 1024
_MERGE_LOCAL_STAGE_MIN_BYTES = 64 * 1024 * 1024
_CSV_MERGE_MAX_FANIN = 256

def _select_netcdf_staging_path(out_path: Path, paths: list[Path]) -> Path:
    """Choose a staging path, optionally in TMPDIR when it is on a different/faster local fs.

    Only stages locally when the local temp filesystem has at least 2x the total input
    bytes free, so a large output (e.g. 56 GiB merged OSTIA file) can never exhaust /tmp.
    MX_MERGE_LOCAL_STAGE can force-disable (0/false) or explicitly enable (1/true) the
    local staging attempt (safety checks still apply).
    """
    default = _staging_path(out_path, object())
    env = os.environ.get("MX_MERGE_LOCAL_STAGE")
    enabled: bool | None = None
    if env is not None:
        v = env.strip().lower()
        if v in ("0", "false", "no", "off", ""):
            enabled = False
        elif v in ("1", "true", "yes", "on"):
            enabled = True
    if enabled is False:
        return default
    try:
        total_bytes = sum(int(p.stat().st_size) for p in paths)
    except OSError:
        total_bytes = 0
    if enabled is None and total_bytes < _MERGE_LOCAL_STAGE_MIN_BYTES:
        return default
    try:
        tmpdir = Path(tempfile.gettempdir())
        if not tmpdir.is_dir():
            return default
        if os.stat(tmpdir).st_dev == os.stat(out_path.parent).st_dev:
            return default
        if int(shutil.disk_usage(tmpdir).free) < 2 * max(0, total_bytes):
            return default
    except OSError:
        return default
    return _staging_path(tmpdir / out_path.name, object())

def _resolve_clim_shard_path(inf: _ShardInfo) -> Path | None:
    """Resolve companion clim_out path, preferring explicit relative subpaths and otherwise the shard's own directory."""
    if not inf.clim_out:
        return None
    p = Path(inf.clim_out)
    if p.is_absolute():
        return p
    if p.parent != Path(".") and p.exists():
        return p
    sibling = inf.path.parent / p.name
    if sibling.exists():
        return sibling
    if p.exists():
        return p
    return sibling

def _stage_merge(
    paths: list[Path],
    out_path: Path,
    fmt: str,
    *,
    clim_out_path: Path | None = None,
    on_ordered: Callable[[list[_ShardInfo]], None] | None = None,
    identities: dict[Path, tuple[tuple[int, ...], ...]] | None = None,
) -> tuple[list[_ShardInfo], list[Path], Path]:
    if fmt == "parquet":
        ordered_infos, tmp = _merge_parquet_shards(
            paths, out_path, clim_out_path=clim_out_path, on_ordered=on_ordered, identities=identities
        )
        return ordered_infos, [inf.path for inf in ordered_infos], tmp
    if fmt == "netcdf":
        ordered_infos, tmp = _merge_netcdf_shards(paths, out_path, clim_out_path=clim_out_path, on_ordered=on_ordered)
        return ordered_infos, [inf.path for inf in ordered_infos], tmp
    if fmt == "feather":
        ordered_infos, tmp = _merge_feather_shards(paths, out_path, clim_out_path=clim_out_path, on_ordered=on_ordered)
        return ordered_infos, [inf.path for inf in ordered_infos], tmp
    if fmt == "csv":
        ordered_paths, tmp = _merge_csv_shards(paths, out_path)
        return [], ordered_paths, tmp
    ordered_infos, tmp = _merge_zarr_shards(paths, out_path, clim_out_path=clim_out_path, on_ordered=on_ordered)
    return ordered_infos, [inf.path for inf in ordered_infos], tmp

def _destination_stage(tmp_path: Path, dst_path: Path) -> Path:
    """Finish cross-filesystem copies before publishing either output."""
    if tmp_path.parent == dst_path.parent:
        return tmp_path
    sibling = _staging_path(dst_path, object())
    try:
        os.replace(tmp_path, sibling)
    except OSError as exc:
        if exc.errno != errno.EXDEV:
            raise
        try:
            with open(tmp_path, "rb") as src, open(sibling, "wb") as dst_f:
                shutil.copyfileobj(src, dst_f, length=16 * 1024 * 1024)
        except BaseException:
            _cleanup_path(sibling)
            raise
        _cleanup_path(tmp_path)
    return sibling

def merge_shards(
    inputs: str | Path | Sequence[str | Path],
    out: str | Path,
    *,
    clim_out: str | Path | None = None,
    delete_shards: bool = False,
) -> Path:
    """Losslessly merge a complete set of spatial shard outputs into a single output file.

    Supports Parquet (O(1)-RAM row-group streaming + CSR offset stitching + O(1) summary merge),
    NetCDF (full grids + ``/events`` + ``clim_out``), Zarr, Feather, and CSV.
    """
    paths = _resolve_shard_inputs(inputs)
    out_path = Path(out)
    clim_out_path = Path(clim_out) if clim_out is not None else None
    validate_output_path(out_path, paths)

    identities = {p: _shard_identity(p) for p in paths}
    formats = {detect_file_format(p) for p in paths}
    if len(formats) != 1:
        raise ValueError(f"All shard inputs must have the same format, got {sorted(formats)}.")
    fmt = next(iter(formats))
    if fmt not in ("parquet", "netcdf", "zarr", "feather", "csv"):
        raise ValueError(
            f"merge_shards does not support format '{fmt}'. "
            "Supported formats: 'parquet', 'netcdf', 'zarr', 'feather', 'csv'."
        )
    if out_path.suffix:
        try:
            out_fmt = resolve_out_format(out_path)
        except ValueError:
            out_fmt = fmt
        if out_fmt != fmt:
            raise ValueError(
                f"Output path '{out_path}' implies format '{out_fmt}', which does not match shard format '{fmt}'."
            )
    if clim_out_path is not None:
        if fmt == "csv":
            raise ValueError(
                "clim_out merging is not supported for CSV shards; CSV files do not record clim_out metadata."
            )
        if _paths_overlap(out_path, clim_out_path):
            raise ValueError(f"clim_out '{clim_out_path}' must not overlap out '{out_path}'.")
    validate_save_target(
        out_path,
        fmt=fmt,
        protected_paths=paths,
        companion_paths=() if clim_out_path is None else (clim_out_path,),
    )
    if clim_out_path is not None:
        validate_output_path(clim_out_path, paths)

    clim_shard_paths: list[Path] = []
    clim_fmt: str | None = None

    def _validate_and_collect_clim(ordered: list[_ShardInfo]) -> None:
        nonlocal clim_shard_paths, clim_fmt
        if clim_out_path is None:
            return
        resolved_clim = [_resolve_clim_shard_path(inf) for inf in ordered]
        if any(cp is None for cp in resolved_clim):
            raise ValueError(
                "clim_out was requested in merge_shards, but not all input shards recorded a companion clim_out path."
            )
        clim_paths = [cp for cp in resolved_clim if cp is not None]
        missing_clim = [str(cp) for cp in clim_paths if not cp.exists()]
        if missing_clim:
            raise FileNotFoundError(f"Companion clim_out shard path(s) do not exist: {missing_clim}")
        validate_output_path(out_path, clim_paths)
        validate_output_path(clim_out_path, clim_paths)
        identities.update((p, _shard_identity(p)) for p in clim_paths)
        clim_fmts = {detect_file_format(cp) for cp in clim_paths}
        if len(clim_fmts) != 1:
            raise ValueError(f"All companion clim_out shards must have the same format, got {sorted(clim_fmts)}.")
        cfmt = next(iter(clim_fmts))
        if cfmt not in ("netcdf", "zarr"):
            raise ValueError(f"Unsupported companion clim_out shard format '{cfmt}'; expected 'netcdf' or 'zarr'.")
        if clim_out_path.suffix:
            try:
                clim_out_fmt = resolve_out_format(clim_out_path)
            except ValueError:
                clim_out_fmt = cfmt
            if clim_out_fmt != cfmt:
                raise ValueError(
                    f"clim_out path '{clim_out_path}' implies format '{clim_out_fmt}', "
                    f"which does not match companion clim shard format '{cfmt}'."
                )
        clim_shard_paths = clim_paths
        clim_fmt = cfmt

    primary_tmp: Path | None = None
    clim_tmp: Path | None = None
    try:
        primary_ordered, ordered_paths, primary_tmp = _stage_merge(
            paths,
            out_path,
            fmt,
            clim_out_path=clim_out_path,
            on_ordered=_validate_and_collect_clim if clim_out_path is not None else None,
            identities=identities,
        )
        if clim_out_path is not None:
            assert clim_fmt is not None
            clim_ordered, _, clim_tmp = _stage_merge(clim_shard_paths, clim_out_path, clim_fmt, identities=identities)
            if primary_ordered and clim_ordered:
                p0, c0 = primary_ordered[0], clim_ordered[0]
                if (
                    c0.config_hash != p0.config_hash
                    or c0.count != p0.count
                    or c0.spatial_dims != p0.spatial_dims
                    or c0.full_spatial_shape != p0.full_spatial_shape
                ):
                    raise ValueError(
                        f"Companion clim_out shards do not match primary shards "
                        f"(config_hash {c0.config_hash[:12]} vs {p0.config_hash[:12]}, "
                        f"grid {c0.spatial_dims}={c0.full_spatial_shape} vs {p0.spatial_dims}={p0.full_spatial_shape})."
                    )
        pairs: list[tuple[Path, Path]] = []
        if clim_out_path is not None and clim_tmp is not None:
            clim_tmp = _destination_stage(clim_tmp, clim_out_path)
            pairs.append((clim_tmp, clim_out_path))
        primary_tmp = _destination_stage(primary_tmp, out_path)
        pairs.append((primary_tmp, out_path))
        with publish_verification(lambda: _verify_shard_identities(identities, [*ordered_paths, *clim_shard_paths])):
            publish_staged_outputs(pairs)
        clim_tmp = None
        primary_tmp = None
    except BaseException:
        _cleanup_path(clim_tmp)
        _cleanup_path(primary_tmp)
        raise

    if delete_shards:
        for p in sorted((*ordered_paths, *clim_shard_paths)):
            try:
                with _output_lock(p, transient=True):
                    if _shard_identity(p) != identities[p]:
                        raise ValueError("shard changed during merge")
                    _cleanup_path(p)
            except (OSError, ValueError) as exc:
                warnings.warn(f"Skipping deletion of '{p}': {exc}", UserWarning, stacklevel=2)

    return out_path

def main_merge(argv: Sequence[str] | None = None) -> None:
    """CLI entry point for ``marine-extremes-merge``."""
    parser = argparse.ArgumentParser(
        prog="marine-extremes-merge",
        description="Losslessly merge sharded marine-extremes outputs into a single file.",
    )
    parser.add_argument(
        "inputs",
        nargs="+",
        help="Shard file paths or glob pattern(s), e.g. 'out.shard_*_of_0016.parquet'.",
    )
    parser.add_argument(
        "-o",
        "--out",
        required=True,
        help="Merged output file path.",
    )
    parser.add_argument(
        "--clim-out",
        default=None,
        help="Optional merged climatology side output path (uses companion clim_out recorded in shards).",
    )
    parser.add_argument(
        "--delete-shards",
        action="store_true",
        help="Delete input shard files after the merged output has been atomically written.",
    )
    args = parser.parse_args(argv)
    inp: Any = args.inputs[0] if len(args.inputs) == 1 else args.inputs
    merged = merge_shards(
        inp,
        args.out,
        clim_out=args.clim_out,
        delete_shards=bool(args.delete_shards),
    )
    print(f"Merged shards -> {merged}", file=sys.stdout)
