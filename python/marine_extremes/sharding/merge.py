"""Stream validated shards into a single output."""

from __future__ import annotations

import argparse
import contextlib
import csv
import errno
import heapq
import json
import math
import os
import re
import shutil
import sys
import tempfile
import warnings
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.ipc as pa_ipc
import pyarrow.parquet as pq
import xarray as xr

from marine_extremes import geography, runtime
from marine_extremes.catalog import is_str_dtype, to_str_list
from marine_extremes.io.common import (
    ALL_GRID_VAR_NAMES,
    CATEGORY_MISSING,
    _available_name,
    _cleanup_path,
    _compute_bounded_chunks,
    _deserialize_spatial_coords,
    _encode_csr_counts,
    _output_lock,
    _serialize_spatial_coords,
    _staging_path,
    _str_to_s1_2d,
    detect_file_format,
    publish_staged_outputs,
    publish_verification,
    resolve_out_format,
    validate_save_target,
)
from marine_extremes.io.netcdf import _nc_events_group, _set_nc_attrs, _write_nc_spatial_coords
from marine_extremes.io.tabular import _PARQUET_ROW_GROUP_ROWS, _parquet_writer_kwargs
from marine_extremes.io.zarr import (
    _create_zarr_grid_shell,
    _store_grid_chunks,
    _verify_store_chunks,
    _zarr_events_group,
)
from marine_extremes.streaming import _paths_overlap, iter_shard_tiles, validate_output_path

from .catalog import _merge_parquet_summaries, parquet_index
from .partition import SHARD_META_KEYS, ShardSpec
from .validation import (
    _coords_equal,
    _extract_shard_csr_slice,
    _extract_shard_info_from_meta,
    _resolve_shard_inputs,
    _shard_info_from_arrow_blob,
    _ShardInfo,
    _validate_and_order_shards,
)

_SHARD_FILENAME_RE = re.compile(r"\.shard_(\d+)_of_(\d+)(?:\.[^.]+)?$")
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

def _validate_grid_shard_schemas(
    paths: list[Path],
    is_detect_flags: list[bool],
    var_sigs: list[dict[str, Any]],
    has_events_list: list[bool],
    non_sp_coords_list: list[dict[str, np.ndarray]],
    fmt_label: str,
) -> None:
    if len(set(is_detect_flags)) != 1:
        raise ValueError(f"Cannot merge mixed detect() {fmt_label} and clim_out {fmt_label} files.")
    for i in range(1, len(paths)):
        if var_sigs[i] != var_sigs[0]:
            raise ValueError(f"{fmt_label} variable schema mismatch between '{paths[0]}' and '{paths[i]}'.")
        if has_events_list[i] != has_events_list[0]:
            raise ValueError(f"Inconsistent /events group presence between '{paths[0]}' and '{paths[i]}'.")
        if set(non_sp_coords_list[i]) != set(non_sp_coords_list[0]):
            raise ValueError(f"Non-spatial coordinate mismatch between '{paths[0]}' and '{paths[i]}'.")
        for ck in non_sp_coords_list[0]:
            if not _coords_equal(non_sp_coords_list[0][ck], non_sp_coords_list[i][ck]):
                raise ValueError(f"Coordinate '{ck}' mismatch between '{paths[0]}' and '{paths[i]}'.")

def _scan_grid_shards(
    paths: list[Path],
    scan_one: Callable[[Path], tuple[dict[str, Any], bool, tuple[str, ...], tuple[int, ...], dict[str, np.ndarray], dict[str, Any], dict[str, np.ndarray], bool, Any]],
    fmt_label: str,
) -> tuple[list[_ShardInfo], list[bool], bool, list[Any]]:
    infos: list[_ShardInfo] = []
    var_sigs: list[dict[str, Any]] = []
    non_sp_coords_list: list[dict[str, np.ndarray]] = []
    has_events_list: list[bool] = []
    is_detect_flags: list[bool] = []
    extras: list[Any] = []
    for p in paths:
        meta, is_det, sp_dims, sp_shape, sp_coords, vsig, non_sp, has_ev, extra = scan_one(p)
        is_detect_flags.append(is_det)
        infos.append(
            _extract_shard_info_from_meta(
                p, meta, shard_spatial_dims=sp_dims, shard_spatial_shape=sp_shape, spatial_coords=sp_coords
            )
        )
        var_sigs.append(vsig)
        non_sp_coords_list.append(non_sp)
        has_events_list.append(has_ev)
        extras.append(extra)
    _validate_grid_shard_schemas(paths, is_detect_flags, var_sigs, has_events_list, non_sp_coords_list, fmt_label)
    return infos, is_detect_flags, has_events_list[0], extras

def _stitch_grid_events(
    ordered: list[_ShardInfo],
    ref: _ShardInfo,
    *,
    fmt_label: str,
    open_shard: Callable[[_ShardInfo], Any],
    copy_grid: Callable[[_ShardInfo, Any], None],
    has_events: bool,
    read_events: Callable[[Any], tuple[np.ndarray, int]] | None = None,
    write_chunk: Callable[[Any, int, int, int], None] | None = None,
    finalize_events: Callable[[np.ndarray], None] | None = None,
) -> None:
    merged_offsets = np.zeros(ref.total_pixels + 1, dtype=np.int64)
    ev_cursor = 0
    ev_chunk = 262144
    for inf in ordered:
        with open_shard(inf) as src:
            copy_grid(inf, src)
            if has_events:
                assert read_events is not None and write_chunk is not None
                shard_off, n_ev = read_events(src)
                sub_off = _extract_shard_csr_slice(shard_off, inf, ref.total_pixels, n_ev, fmt_label)
                merged_offsets[inf.flat_start : inf.flat_end + 1] = sub_off + ev_cursor
                if n_ev > 0:
                    for c0 in range(0, n_ev, ev_chunk):
                        c1 = min(n_ev, c0 + ev_chunk)
                        write_chunk(src, c0, c1, ev_cursor)
                    ev_cursor += n_ev
    if has_events:
        assert finalize_events is not None
        finalize_events(merged_offsets)

def _tabular_meta_header(
    ref: _ShardInfo,
    full_coords: dict[str, np.ndarray],
    merged_meta: dict[str, Any],
    ref_schema: pa.Schema,
    *,
    base_meta: dict[bytes, bytes] | None = None,
) -> tuple[pa.Schema, bytes]:
    header = {
        "spatial_dims": list(ref.spatial_dims),
        "spatial_shape": list(ref.full_spatial_shape),
        "spatial_coords": _serialize_spatial_coords(full_coords),
        "metadata": merged_meta,
    }
    meta_bytes = json.dumps(header, default=str).encode("utf-8")
    schema_meta = dict(base_meta or {})
    schema_meta[b"marine_extremes_meta"] = meta_bytes
    return ref_schema.with_metadata(schema_meta), meta_bytes

def _dst_chunk_shape(dv: Any) -> tuple[int, ...] | None:
    """Best-effort target chunk shape for netCDF4 and Zarr variables."""
    chunks: tuple[int, ...] | None = None
    chunking = getattr(dv, "chunking", None)
    if callable(chunking):
        try:
            res = chunking()
        except Exception:
            res = None
        if isinstance(res, (tuple, list)):
            chunks = tuple(int(x) for x in res)
    if chunks is None:
        ch = getattr(dv, "chunks", None)
        if callable(ch):
            try:
                ch = ch()
            except Exception:
                ch = None
        if isinstance(ch, (tuple, list)):
            chunks = tuple(int(x) for x in ch)
        elif isinstance(ch, (int, np.integer)):
            chunks = (int(ch),)
    if chunks is None or any(c <= 0 for c in chunks):
        return None
    return chunks

def _copy_grid_var_shard(
    sv: Any,
    dv: Any,
    inf: _ShardInfo,
    spatial_dims: tuple[str, ...],
    full_spatial_shape: tuple[int, ...],
    is_outer: bool,
) -> None:
    """Copy a single shard's spatial contribution for one NetCDF or Zarr grid variable with bounded RAM."""
    if getattr(sv, "ndim", 0) == 0:
        if inf.flat_start == 0 and inf.flat_end == 1:
            if hasattr(dv, "assignValue"):
                dv.assignValue(sv[()])
            else:
                dv[()] = sv[()]
        return
    if is_outer:
        assert inf.outer_start is not None and inf.outer_end is not None
        n_rows = inf.outer_end - inf.outer_start
        ndim = len(sv.shape)
        itemsize = max(1, int(np.dtype(sv.dtype).itemsize))
        bytes_per_row = (int(math.prod(sv.shape[1:])) if ndim > 1 else 1) * itemsize
        dst_chunks = _dst_chunk_shape(dv)
        c0 = 1
        if dst_chunks and len(dst_chunks) >= 1 and dst_chunks[0] > 1:
            c0 = int(dst_chunks[0])
        slab_budget = max(1, int(_MERGE_SLAB_BYTES))
        n_sp = min(len(spatial_dims), ndim)
        trailing_all = (slice(None),) * (ndim - 1)
        sub_tile = n_sp >= 2 and c0 * bytes_per_row > slab_budget
        inner_steps: list[int] = []
        if sub_tile:
            import itertools

            trailing_bytes = (int(math.prod(sv.shape[n_sp:])) if ndim > n_sp else 1) * itemsize
            inner_steps = [int(sv.shape[ax]) for ax in range(1, n_sp)]
            inner_chunks = [
                int(dst_chunks[ax]) if (dst_chunks and len(dst_chunks) > ax and dst_chunks[ax] > 1) else 1
                for ax in range(1, n_sp)
            ]
            # Shrink inner spatial axes outermost-first along target chunk multiples so
            # every N-D slab fits inside slab_budget with zero HDF5 chunk RMW.
            for idx_k in range(len(inner_steps)):
                cur_bytes = c0 * int(math.prod(inner_steps)) * trailing_bytes
                if cur_bytes <= slab_budget:
                    break
                other_elems = int(math.prod(inner_steps[j] for j in range(len(inner_steps)) if j != idx_k))
                ck = inner_chunks[idx_k]
                max_k = slab_budget // max(1, c0 * other_elems * trailing_bytes)
                if max_k >= ck:
                    inner_steps[idx_k] = min(inner_steps[idx_k], max(ck, (max_k // ck) * ck))
                elif idx_k < len(inner_steps) - 1:
                    # Clamp this axis to one chunk and let deeper spatial axes subdivide further.
                    inner_steps[idx_k] = min(inner_steps[idx_k], ck)
                else:
                    inner_steps[idx_k] = min(inner_steps[idx_k], max(1, max_k))

        def _write_outer_rows(r0: int, r1: int) -> None:
            if not sub_tile:
                dst_rows = slice(inf.outer_start + r0, inf.outer_start + r1)
                dv[(dst_rows, *trailing_all)] = np.ascontiguousarray(sv[r0:r1, ...])
                return
            trailing_rest = (slice(None),) * (ndim - n_sp)
            dst_rows = slice(inf.outer_start + r0, inf.outer_start + r1)
            src_rows = slice(r0, r1)
            ranges = [range(0, int(sv.shape[ax]), inner_steps[ax - 1]) for ax in range(1, n_sp)]
            for starts in itertools.product(*ranges):
                inner_slices = tuple(
                    slice(s, min(int(sv.shape[ax]), s + inner_steps[ax - 1]))
                    for ax, s in enumerate(starts, start=1)
                )
                dv[(dst_rows, *inner_slices, *trailing_rest)] = np.ascontiguousarray(
                    sv[(src_rows, *inner_slices, *trailing_rest)]
                )

        local_start = 0
        # Align the first write to a target outer chunk boundary so every later
        # write starts on an exact c0 boundary (no HDF5 chunk read-modify-write).
        if c0 > 1 and (inf.outer_start % c0) != 0:
            lead = min(n_rows, c0 - (inf.outer_start % c0))
            if lead > 0:
                _write_outer_rows(0, lead)
                local_start = lead

        if sub_tile:
            # OSTIA-scale case: even a single outer chunk row-block exceeds the
            # RAM budget. Keep outer step exactly c0 and sub-tile inner axis 1 in
            # c1-aligned slabs so each (c0, c1, ...) target chunk is written once.
            for r0 in range(local_start, n_rows, c0):
                r1 = min(n_rows, r0 + c0)
                _write_outer_rows(r0, r1)
            return

        if c0 > 1 and c0 * bytes_per_row <= 2 * slab_budget:
            # Exact positive multiple of the outer chunk size.
            factor = max(1, slab_budget // max(1, c0 * bytes_per_row))
            row_step = max(c0, factor * c0)
        else:
            # Single spatial dimension (or tiny/unusable chunks): bound by bytes_per_row.
            row_step = max(1, min(64, slab_budget // max(1, bytes_per_row)))
        for r0 in range(local_start, n_rows, row_step):
            r1 = min(n_rows, r0 + row_step)
            _write_outer_rows(r0, r1)
        return
    if not spatial_dims:
        if inf.flat_start == 0 and inf.flat_end == 1:
            dv[:] = np.ascontiguousarray(sv[:])
        return
    # Flat-split shard: decompose [flat_start, flat_end) into disjoint hyper-rectangular tiles
    # so only this shard's pixels are read and written (never loading full sv[:] or dv[:]).
    extra_shape = tuple(int(s) for s in sv.shape[len(spatial_dims) :])
    elem_per_pix = max(1, int(math.prod(extra_shape))) if extra_shape else 1
    itemsize = max(1, int(np.dtype(sv.dtype).itemsize))
    max_tile_pix = max(1, _MERGE_SLAB_BYTES // (elem_per_pix * itemsize))
    for tile in iter_shard_tiles(spatial_dims, full_spatial_shape, max_tile_pix, inf.flat_start, inf.flat_end):
        idx = tuple(tile.isel_dict[d] for d in spatial_dims) + (slice(None),) * len(extra_shape)
        dv[idx] = np.ascontiguousarray(sv[idx])

def _merge_metadata_dicts(ordered: list[_ShardInfo], *, clim_out_path: Path | None = None) -> dict[str, Any]:
    merged = {k: v for k, v in ordered[0].metadata.items() if k not in SHARD_META_KEYS}
    merged.update(geography.pack(geography.merged_coords(ordered), ordered[0].spatial_dims))
    merged.pop("timing_breakdown", None)
    crossed = sum(int(inf.metadata.get("crossed_threshold_steps", 0) or 0) for inf in ordered)
    degen = sum(int(inf.metadata.get("degenerate_threshold_steps", 0) or 0) for inf in ordered)
    if crossed > 0:
        merged["crossed_threshold_steps"] = crossed
    else:
        merged.pop("crossed_threshold_steps", None)
    if degen > 0:
        merged["degenerate_threshold_steps"] = degen
    else:
        merged.pop("degenerate_threshold_steps", None)
    if clim_out_path is not None:
        merged["clim_out"] = str(clim_out_path)
    else:
        merged.pop("clim_out", None)
    return merged

def _merge_parquet_shards(
    paths: list[Path],
    out_path: Path,
    *,
    clim_out_path: Path | None = None,
    on_ordered: Callable[[list[_ShardInfo]], None] | None = None,
    identities: dict[Path, tuple[tuple[int, ...], ...]] | None = None,
) -> tuple[list[_ShardInfo], Path]:
    ordered, full_coords, ref_schema, merged_offsets = parquet_index(paths)
    ref = ordered[0]
    if on_ordered is not None:
        on_ordered(ordered)

    merged_meta = _merge_metadata_dicts(ordered, clim_out_path=clim_out_path)
    target_schema, meta_bytes = _tabular_meta_header(ref, full_coords, merged_meta, ref_schema)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = _staging_path(out_path, object())
    writer: pq.ParquetWriter | None = None
    buf: list[pa.Table] = []
    buf_rows = 0
    try:
        writer = pq.ParquetWriter(tmp_path, target_schema, **_parquet_writer_kwargs(target_schema))

        def _flush() -> None:
            nonlocal buf_rows
            if not buf:
                return
            assert writer is not None
            comb = buf[0] if len(buf) == 1 else pa.concat_tables(buf)
            buf.clear()
            buf_rows = 0
            writer.write_table(
                comb.replace_schema_metadata(target_schema.metadata), row_group_size=_PARQUET_ROW_GROUP_ROWS
            )

        for inf in ordered:
            _verify_shard_identities(identities, [inf.path])
            pf = pq.ParquetFile(inf.path)
            for rg_i in range(pf.num_row_groups):
                rg_tbl = pf.read_row_group(rg_i)
                if rg_tbl.num_rows == 0:
                    continue
                buf.append(rg_tbl.replace_schema_metadata(target_schema.metadata))
                buf_rows += rg_tbl.num_rows
                if buf_rows >= _PARQUET_ROW_GROUP_ROWS:
                    _flush()
            _verify_shard_identities(identities, [inf.path])

        _flush()
        merged_summary = _merge_parquet_summaries(ordered, merged_offsets, ref.spatial_dims, ref.full_spatial_shape)
        kv_meta: dict[bytes, bytes] = {
            b"marine_extremes_meta": meta_bytes,
            b"marine_extremes_csr": _encode_csr_counts(merged_offsets).encode("ascii"),
        }
        if merged_summary is not None:
            kv_meta[b"marine_extremes_summary"] = json.dumps(merged_summary).encode("utf-8")
        writer.add_key_value_metadata(kv_meta)
        writer.close()
        writer = None
        return ordered, tmp_path
    except BaseException:
        if writer is not None:
            try:
                writer.close()
            except Exception:
                pass
        _cleanup_path(tmp_path)
        raise

def _read_nc_coord(nc: Any, dim: str, size: int) -> np.ndarray:
    if dim not in nc.variables:
        return np.arange(size, dtype=np.int64)
    v = nc.variables[dim]
    raw = np.asarray(v[:])
    if v.dtype == np.dtype("S1") and v.ndim == 2:
        if raw.ndim == 1:
            return np.array(to_str_list(raw.tolist()), dtype=object)
        strs = [bytes(row).rstrip(b"\x00").decode("utf-8") for row in raw]
        return np.array(strs, dtype=object)
    return raw

def _read_nc_shard_meta(nc: Any) -> tuple[dict[str, Any], bool]:
    """Return (metadata_dict, is_detect_file) from a NetCDF4 shard file (detect output or clim_out)."""
    meta_json = getattr(nc, "marine_extremes_metadata_json", None)
    if meta_json:
        return json.loads(meta_json), True
    meta: dict[str, Any] = {}
    for k in nc.ncattrs():
        v = nc.getncattr(k)
        if isinstance(v, (np.integer,)):
            v = int(v)
        elif isinstance(v, (np.floating,)):
            v = float(v)
        meta[k] = v
    return meta, False

def _merge_netcdf_shards(
    paths: list[Path],
    out_path: Path,
    *,
    clim_out_path: Path | None = None,
    on_ordered: Callable[[list[_ShardInfo]], None] | None = None,
) -> tuple[list[_ShardInfo], Path]:
    import netCDF4 as nc4

    def _scan_one(p: Path):
        with nc4.Dataset(str(p), "r") as nc:
            meta, is_det = _read_nc_shard_meta(nc)
            if is_det:
                sp_dims = tuple(json.loads(getattr(nc, "marine_extremes_spatial_dims", "[]")))
                sp_shape = tuple(int(x) for x in json.loads(getattr(nc, "marine_extremes_spatial_shape", "[]")))
            else:
                raw_dims = meta.get("shard_spatial_dims")
                sp_dims = tuple(json.loads(raw_dims)) if isinstance(raw_dims, str) else tuple(raw_dims or ())
                sp_shape = tuple(int(nc.dimensions[d].size) for d in sp_dims)
            sp_coords = {d: _read_nc_coord(nc, d, n) for d, n in zip(sp_dims, sp_shape, strict=False)}
            sp_set = set(sp_dims)
            time_dim = str(getattr(nc, "marine_extremes_time_dim", "time"))
            coord_names = sp_set | {"doy", "year", "time", time_dim}
            vsig = {
                vname: (tuple(v.dimensions), str(v.dtype))
                for vname, v in nc.variables.items()
                if vname not in coord_names
            }
            non_sp = {
                c: np.asarray(nc.variables[c][:])
                for c in ("doy", "year", time_dim)
                if c in nc.variables and c not in sp_set
            }
            grp = _nc_events_group(nc)
            has_ev = grp is not None
            ev_str_max: dict[str, int] = {}
            if has_ev:
                for vname, v in grp.variables.items():
                    if vname != "grid_offsets" and v.dtype == np.dtype("S1") and v.ndim == 2:
                        ev_str_max[vname] = max(ev_str_max.get(vname, 1), int(v.shape[1]))
            return meta, is_det, sp_dims, sp_shape, sp_coords, vsig, non_sp, has_ev, ev_str_max

    infos, is_detect_flags, has_events, extras = _scan_grid_shards(paths, _scan_one, "NetCDF")
    ev_str_max: dict[str, int] = {}
    for per_shard in extras:
        for vname, width in per_shard.items():
            ev_str_max[vname] = max(ev_str_max.get(vname, 1), width)
    is_detect = is_detect_flags[0]

    ordered, full_coords = _validate_and_order_shards(infos)
    if on_ordered is not None:
        on_ordered(ordered)
    ref = ordered[0]
    merged_meta = _merge_metadata_dicts(ordered, clim_out_path=clim_out_path)
    is_outer = ref.outer_start is not None and bool(ref.spatial_dims)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = _select_netcdf_staging_path(out_path, paths)
    dst: Any = None
    try:
        with nc4.Dataset(str(ref.path), "r") as src0:
            dst = nc4.Dataset(str(tmp_path), mode="w", format="NETCDF4")
            _set_nc_attrs(dst, merged_meta)
            if is_detect:
                dst.setncattr("marine_extremes_format", "netcdf")
                dst.setncattr("marine_extremes_metadata_json", json.dumps(merged_meta, default=str))
                dst.setncattr("marine_extremes_spatial_dims", json.dumps(list(ref.spatial_dims)))
                dst.setncattr("marine_extremes_spatial_shape", json.dumps(list(ref.full_spatial_shape)))
                for attr_name in (
                    "marine_extremes_time_dim",
                    "marine_extremes_year_len",
                    "marine_extremes_has_moving_years",
                ):
                    if attr_name in src0.ncattrs():
                        dst.setncattr(attr_name, src0.getncattr(attr_name))

            _write_nc_spatial_coords(dst, ref.spatial_dims, ref.full_spatial_shape, full_coords)

            # Copy non-spatial dimensions and coordinates
            sp_set = set(ref.spatial_dims)
            sp_strlen_dims = {f"{d}_strlen" for d in ref.spatial_dims}
            for dname, dim_obj in src0.dimensions.items():
                if dname in sp_set or dname in sp_strlen_dims:
                    continue
                dst.createDimension(dname, None if dim_obj.isunlimited() else int(dim_obj.size))

            time_dim = str(getattr(src0, "marine_extremes_time_dim", "time"))
            non_sp_coord_names = {"doy", "year", time_dim}
            for cname in ("doy", "year", time_dim):
                if cname in src0.variables and cname not in sp_set:
                    sv = src0.variables[cname]
                    dv = dst.createVariable(cname, sv.dtype, sv.dimensions)
                    for ak in sv.ncattrs():
                        if ak != "_FillValue":
                            dv.setncattr(ak, sv.getncattr(ak))
                    dv[:] = sv[:]

            # Create full-grid data variables
            grid_vars: list[str] = []
            for vname, sv in src0.variables.items():
                if vname in sp_set or vname in non_sp_coord_names:
                    continue
                grid_vars.append(vname)
                dims = tuple(sv.dimensions)
                full_shape = tuple(int(dst.dimensions[d].size) for d in dims)
                dt = np.dtype(sv.dtype)
                chunks = _compute_bounded_chunks(full_shape, dt.itemsize, spatial_ndim=len(ref.spatial_dims)) if dims else None
                kw: dict[str, Any] = {"zlib": True, "complevel": 1} if dims else {}
                if chunks:
                    kw["chunksizes"] = chunks
                if "_FillValue" in sv.ncattrs():
                    kw["fill_value"] = sv.getncattr("_FillValue")
                dv = dst.createVariable(vname, dt, dims, **kw)
                for ak in sv.ncattrs():
                    if ak != "_FillValue":
                        dv.setncattr(ak, sv.getncattr(ak))

            # Create /events group if present
            dst_ev_grp: Any = None
            ev_var_names: list[str] = []
            if has_events:
                src_ev = _nc_events_group(src0)
                group_name = _available_name("events", dst.variables)
                dst.setncattr("marine_extremes_events_group", group_name)
                dst_ev_grp = dst.createGroup(group_name)
                dst_ev_grp.createDimension("event", None)
                for vname, sv in src_ev.variables.items():
                    if vname == "grid_offsets":
                        continue
                    ev_var_names.append(vname)
                    if vname in ev_str_max:
                        sdim = f"{vname}_ev_strlen"
                        dst_ev_grp.createDimension(sdim, ev_str_max[vname])
                        dv = dst_ev_grp.createVariable(vname, "S1", ("event", sdim), zlib=True, complevel=1)
                        dv._Encoding = "utf-8"
                    else:
                        dv = dst_ev_grp.createVariable(vname, sv.dtype, ("event",), zlib=True, complevel=1)
                    for ak in sv.ncattrs():
                        if ak not in ("_FillValue", "_Encoding"):
                            dv.setncattr(ak, sv.getncattr(ak))

        def _copy_grid(inf: _ShardInfo, src: Any) -> None:
            for vname in grid_vars:
                _copy_grid_var_shard(
                    src.variables[vname],
                    dst.variables[vname],
                    inf,
                    ref.spatial_dims,
                    ref.full_spatial_shape,
                    is_outer,
                )

        def _read_events(src: Any) -> tuple[np.ndarray, int]:
            src_ev = _nc_events_group(src)
            return (
                src_ev.variables["grid_offsets"][:],
                int(src_ev.dimensions["event"].size),
            )

        def _write_chunk(src: Any, c0: int, c1: int, ev_cursor: int) -> None:
            src_ev = _nc_events_group(src)
            sl_dst = slice(ev_cursor + c0, ev_cursor + c1)
            for vname in ev_var_names:
                sv = src_ev.variables[vname]
                dv = dst_ev_grp.variables[vname]
                if vname in ev_str_max:
                    raw_s = np.asarray(sv[c0:c1, :])
                    if raw_s.ndim == 1:
                        dv[sl_dst, :] = _str_to_s1_2d(to_str_list(raw_s.tolist()), ev_str_max[vname])
                    elif raw_s.shape[1] == ev_str_max[vname]:
                        dv[sl_dst, :] = raw_s
                    else:
                        padded = np.zeros((c1 - c0, ev_str_max[vname]), dtype="S1")
                        padded[:, : raw_s.shape[1]] = raw_s
                        dv[sl_dst, :] = padded
                else:
                    dv[sl_dst] = sv[c0:c1]

        def _finalize_events(merged_offsets: np.ndarray) -> None:
            dst_ev_grp.createDimension("grid_offsets", int(merged_offsets.shape[0]))
            dst_ev_grp.createVariable("grid_offsets", "i8", ("grid_offsets",), zlib=True, complevel=1)[:] = (
                merged_offsets
            )

        # Copy grid slices & /events shard by shard
        _stitch_grid_events(
            ordered,
            ref,
            fmt_label="NetCDF",
            open_shard=lambda inf: nc4.Dataset(str(inf.path), "r"),
            copy_grid=_copy_grid,
            has_events=has_events and dst_ev_grp is not None,
            read_events=_read_events,
            write_chunk=_write_chunk,
            finalize_events=_finalize_events,
        )

        dst.close()
        dst = None
        return ordered, tmp_path
    except BaseException:
        if dst is not None:
            try:
                dst.close()
            except Exception:
                pass
        _cleanup_path(tmp_path)
        raise

def _merge_feather_shards(
    paths: list[Path],
    out_path: Path,
    *,
    clim_out_path: Path | None = None,
    on_ordered: Callable[[list[_ShardInfo]], None] | None = None,
) -> tuple[list[_ShardInfo], Path]:
    infos: list[_ShardInfo] = []
    schemas: dict[Path, pa.Schema] = {}
    raw_metas: dict[Path, dict[bytes, bytes]] = {}
    for p in paths:
        with pa.OSFile(str(p), "rb") as src_f:
            reader = pa_ipc.open_file(src_f)
            schema_meta = reader.schema.metadata or {}
            raw_metas[p] = dict(schema_meta)
            raw_meta = schema_meta.get(b"marine_extremes_meta")
            if not raw_meta:
                raise ValueError(f"Feather file '{p}' is missing marine_extremes_meta schema metadata.")
            infos.append(_shard_info_from_arrow_blob(p, raw_meta))
            schemas[p] = reader.schema.remove_metadata()

    ordered, full_coords = _validate_and_order_shards(infos)
    ref = ordered[0]
    ref_schema = schemas[ref.path]
    for inf in ordered[1:]:
        if schemas[inf.path] != ref_schema:
            raise ValueError(f"Feather schema mismatch between shard 0 and shard {inf.index}.")
    if on_ordered is not None:
        on_ordered(ordered)

    merged_meta = _merge_metadata_dicts(ordered, clim_out_path=clim_out_path)
    # Keep non-marine metadata (e.g. the pandas key that restores Categorical event_type) from shard 0.
    target_schema, _ = _tabular_meta_header(
        ref, full_coords, merged_meta, ref_schema, base_meta=raw_metas[ref.path]
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = _staging_path(out_path, object())
    sink: pa.OSFile | None = None
    writer: Any = None
    try:
        sink = pa.OSFile(str(tmp_path), "wb")
        writer = pa_ipc.new_file(sink, target_schema, options=pa_ipc.IpcWriteOptions(compression="zstd"))
        for inf in ordered:
            with pa.OSFile(str(inf.path), "rb") as src_f:
                reader = pa_ipc.open_file(src_f)
                for bi in range(reader.num_record_batches):
                    batch = reader.get_batch(bi)
                    if batch.num_rows > 0:
                        writer.write_batch(batch)
        writer.close()
        writer = None
        sink.close()
        sink = None
        return ordered, tmp_path
    except BaseException:
        for obj in (writer, sink):
            if obj is not None:
                try:
                    obj.close()
                except Exception:
                    pass
        _cleanup_path(tmp_path)
        raise

def _kway_merge_csv_entries(
    src_paths: Sequence[Path],
    dst_path: Path,
    hdr_row: list[str],
    i_s: int,
    i_e: int,
    lt: str,
) -> None:
    with contextlib.ExitStack() as stack:
        readers = []
        for p in src_paths:
            fh = stack.enter_context(open(p, encoding="utf-8", newline=""))
            fh.readline()
            readers.append(csv.reader(fh))
        with open(dst_path, "w", encoding="utf-8", newline="") as dst:
            w = csv.writer(dst, lineterminator=lt)
            w.writerow(hdr_row)
            for row in heapq.merge(*readers, key=lambda r: (int(r[i_s]), int(r[i_e]))):
                w.writerow(row)

def _merge_csv_shards(paths: list[Path], out_path: Path) -> tuple[list[Path], Path]:
    warnings.warn("CSV shards lack experiment metadata. Verify their sources and settings before merging.", stacklevel=3)
    parsed: list[tuple[int, int, Path]] = []
    for p in paths:
        m = _SHARD_FILENAME_RE.search(p.name)
        if not m:
            raise ValueError(f"CSV shard filename '{p.name}' does not match '*.shard_XXXX_of_YYYY.csv' pattern.")
        idx, cnt = int(m.group(1)), int(m.group(2))
        ShardSpec(idx, cnt)
        parsed.append((idx, cnt, p))
    expected_count = parsed[0][1]
    by_idx: dict[int, Path] = {}
    for idx, cnt, p in parsed:
        if cnt != expected_count:
            raise ValueError(f"Inconsistent shard count in CSV shard '{p}': {cnt} != {expected_count}.")
        if idx in by_idx:
            raise ValueError(f"Duplicate CSV shard index {idx}: '{by_idx[idx]}' and '{p}'.")
        by_idx[idx] = p
    missing = [i for i in range(expected_count) if i not in by_idx]
    if missing:
        raise ValueError(f"Missing CSV shard(s) {missing} out of {expected_count}.")
    ordered_paths = [by_idx[i] for i in range(expected_count)]

    # Validate identical headers across all shards before writing anything.
    header: str | None = None
    for i, p in enumerate(ordered_paths):
        with open(p, encoding="utf-8", newline="") as src:
            first = src.readline()
            if header is None:
                header = first
            elif first != header:
                raise ValueError(f"CSV header mismatch between shard 0 and shard {i} ('{p}').")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = _staging_path(out_path, object())
    try:
        is_entries = False
        hdr_row: list[str] = []
        if header is not None and header.startswith("event_type,period,"):
            hdr_row = next(csv.reader([header]), [])
            is_entries = "date_start" in hdr_row and "date_end" in hdr_row

        if is_entries and header is not None:
            # Each csv_entries shard is already sorted by (date_start, date_end, pixel_idx);
            # stream bounded-fanin k-way merge directly into tmp_path so large arrays never hit RLIMIT_NOFILE.
            i_s = hdr_row.index("date_start")
            i_e = hdr_row.index("date_end")
            lt = "\r\n" if header.endswith("\r\n") else "\n"
            fanin = max(2, min(_CSV_MERGE_MAX_FANIN, runtime._max_open_spool_handles()))
            if len(ordered_paths) <= fanin:
                _kway_merge_csv_entries(ordered_paths, tmp_path, hdr_row, i_s, i_e, lt)
            else:
                with tempfile.TemporaryDirectory(prefix=".mx_csv_merge_", dir=str(out_path.parent)) as stage_dir:
                    cur = list(ordered_paths)
                    pass_i = 0
                    while len(cur) > fanin:
                        nxt: list[Path] = []
                        for b_i in range(0, len(cur), fanin):
                            batch = cur[b_i : b_i + fanin]
                            if len(batch) == 1:
                                nxt.append(batch[0])
                            else:
                                mid = Path(stage_dir) / f"p{pass_i}_{b_i}.csv"
                                _kway_merge_csv_entries(batch, mid, hdr_row, i_s, i_e, lt)
                                nxt.append(mid)
                        cur = nxt
                        pass_i += 1
                    _kway_merge_csv_entries(cur, tmp_path, hdr_row, i_s, i_e, lt)
        else:
            with open(tmp_path, "w", encoding="utf-8", newline="") as dst:
                if header is not None:
                    dst.write(header)
                for p in ordered_paths:
                    with open(p, encoding="utf-8", newline="") as src:
                        src.readline()
                        shutil.copyfileobj(src, dst, length=1024 * 1024)
        return ordered_paths, tmp_path
    except BaseException:
        _cleanup_path(tmp_path)
        raise

def _merge_zarr_shards(
    paths: list[Path],
    out_path: Path,
    *,
    clim_out_path: Path | None = None,
    on_ordered: Callable[[list[_ShardInfo]], None] | None = None,
) -> tuple[list[_ShardInfo], Path]:
    import zarr

    def _scan_one(p: Path):
        root = zarr.open_group(str(p), mode="r")
        _verify_store_chunks(root, p)
        meta_json = root.attrs.get("marine_extremes_metadata_json")
        is_det = bool(meta_json)
        meta = json.loads(meta_json) if meta_json else dict(root.attrs)
        if "marine_extremes_spatial_dims" in root.attrs:
            sp_dims = tuple(json.loads(root.attrs["marine_extremes_spatial_dims"]))
            sp_shape = tuple(int(x) for x in json.loads(root.attrs["marine_extremes_spatial_shape"]))
        else:
            raw_dims = meta.get("shard_spatial_dims")
            sp_dims = tuple(json.loads(raw_dims)) if isinstance(raw_dims, str) else tuple(raw_dims or ())
            sp_shape = tuple(int(root[d].shape[0]) for d in sp_dims)
        saved_coords = (
            _deserialize_spatial_coords(json.loads(root.attrs["marine_extremes_spatial_coords_json"]))
            if "marine_extremes_spatial_coords_json" in root.attrs
            else {}
        )
        sp_coords = {
            d: (np.asarray(root[d][:]) if d in root else saved_coords.get(d, np.arange(n, dtype=np.int64)))
            for d, n in zip(sp_dims, sp_shape, strict=False)
        }
        sp_set = set(sp_dims)
        time_dim = str(root.attrs.get("marine_extremes_time_dim", "time"))
        coord_names = sp_set | {"doy", "year", "time", time_dim}
        vsig: dict[str, tuple[tuple[int, ...], str]] = {}
        for k in root.array_keys():
            if k not in coord_names:
                arr = root[k]
                extra_sh = (
                    tuple(int(x) for x in arr.shape[len(sp_dims) :]) if arr.ndim >= len(sp_dims) else tuple(arr.shape)
                )
                vsig[k] = (extra_sh, str(arr.dtype))
        has_grids = any(v in root for v in ALL_GRID_VAR_NAMES) or bool(vsig)
        non_sp = {c: np.asarray(root[c][:]) for c in ("doy", "year", time_dim) if c in root and c not in sp_set}
        events = _zarr_events_group(root)
        has_ev = events is not None
        if has_ev and "shard_index" in meta:
            names = set(events.array_keys()) - {"grid_offsets"}
            columns = events.attrs.get("event_columns", list(names))
            if (
                "grid_offsets" not in events or "pixel_idx" not in names or not isinstance(columns, list)
                or not all(isinstance(c, str) for c in columns) or len(columns) != len(names) or set(columns) != names
            ):
                raise ValueError(f"Invalid Zarr event columns in '{p}'")
            offsets = events["grid_offsets"]
            lo, hi = int(meta["shard_flat_start"]), int(meta["shard_flat_end"])
            if offsets.ndim != 1 or offsets.dtype.kind not in "iu":
                raise ValueError(f"Invalid Zarr grid_offsets in '{p}'")
            if offsets.size == hi - lo + 1:
                n_events = int(offsets[-1])
            elif offsets.size == int(meta["shard_total_pixels"]) + 1 and 0 <= lo < hi < offsets.size:
                n_events = int(offsets[hi]) - int(offsets[lo])
            else:
                raise ValueError(f"Invalid Zarr grid_offsets length in '{p}'")
            for name in columns:
                col = events[name]
                if col.shape != (n_events,):
                    raise ValueError(f"Invalid Zarr event column '{name}' shape {col.shape} in '{p}', expected ({n_events},)")
                vsig[f"events/{name}"] = ((), str(col.dtype))
        return meta, is_det, sp_dims, sp_shape, sp_coords, vsig, non_sp, has_ev, has_grids

    infos, is_detect_flags, has_events, extras = _scan_grid_shards(paths, _scan_one, "Zarr")
    has_grids = bool(extras[0])

    ordered, full_coords = _validate_and_order_shards(infos)
    if on_ordered is not None:
        on_ordered(ordered)
    ref = ordered[0]
    merged_meta = _merge_metadata_dicts(ordered, clim_out_path=clim_out_path)
    merged_meta.pop("marine_extremes_grid_chunks", None)
    is_outer = ref.outer_start is not None and bool(ref.spatial_dims)

    tmp_path = _staging_path(out_path, object())
    try:
        src0_root = zarr.open_group(str(ref.path), mode="r")
        safe_attrs: dict[str, Any] = {
            k: (v if isinstance(v, (str, int, float, bool)) else json.dumps(v, default=str))
            for k, v in merged_meta.items()
            if v is not None
        }
        safe_attrs["marine_extremes_format"] = "zarr"
        if is_detect_flags[0]:
            safe_attrs["marine_extremes_metadata_json"] = json.dumps(merged_meta, default=str)
            safe_attrs["marine_extremes_spatial_dims"] = json.dumps(list(ref.spatial_dims))
            safe_attrs["marine_extremes_spatial_shape"] = json.dumps(list(ref.full_spatial_shape))
            safe_attrs["marine_extremes_spatial_coords_json"] = json.dumps(_serialize_spatial_coords(full_coords))
            for attr_name in (
                "marine_extremes_time_dim",
                "marine_extremes_year_len",
                "marine_extremes_has_moving_years",
            ):
                if attr_name in src0_root.attrs:
                    safe_attrs[attr_name] = src0_root.attrs[attr_name]

        grid_vars: list[str] = []
        out_path.parent.mkdir(parents=True, exist_ok=True)
        if has_grids:
            with xr.open_zarr(ref.path, consolidated=False) as ds0:
                coords: dict[str, Any] = {}
                for d in ref.spatial_dims:
                    cvals = np.asarray(full_coords[d])
                    coords[d] = (
                        np.asarray(to_str_list(cvals.tolist()), dtype=str) if is_str_dtype(cvals.dtype) else cvals
                    )
                for cname, cda in ds0.coords.items():
                    if str(cname) not in coords:
                        coords[str(cname)] = cda.values
                grid_vars = list(ds0.data_vars)
                var_items = []
                for vname in grid_vars:
                    v = ds0[vname]
                    dims = tuple(str(d) for d in v.dims)
                    shape = tuple(
                        ref.full_spatial_shape[ref.spatial_dims.index(d)] if d in ref.spatial_dims else int(v.sizes[d])
                        for d in dims
                    )
                    dt = np.dtype(v.dtype)
                    fill: Any = (
                        np.int8(CATEGORY_MISSING)
                        if dt == np.dtype(np.int8)
                        else (np.int32(0) if dt == np.dtype(np.int32) else np.nan)
                    )
                    var_items.append((vname, dims, shape, dt, fill, dict(v.attrs)))
                _create_zarr_grid_shell(tmp_path, var_items, coords, safe_attrs, spatial_ndim=len(ref.spatial_dims))
            dst_root = zarr.open_group(str(tmp_path), mode="r+")
        else:
            dst_root = zarr.open_group(str(tmp_path), mode="w")
            for k, v in safe_attrs.items():
                dst_root.attrs[k] = v

        dst_ev: Any = None
        ev_cols: list[str] = []
        if has_events:
            src0_ev = _zarr_events_group(src0_root)
            group_name = _available_name("events", (*ref.spatial_dims, safe_attrs.get("marine_extremes_time_dim")))
            dst_root.attrs["marine_extremes_events_group"] = group_name
            dst_ev = dst_root.create_group(group_name)
            ev_cols = list(src0_ev.attrs.get("event_columns", [k for k in src0_ev.keys() if k != "grid_offsets"]))
            for cname in ev_cols:
                dst_ev.create_array(cname, shape=(0,), chunks=(4096,), dtype=src0_ev[cname].dtype)
            dst_ev.attrs["event_columns"] = list(ev_cols)

        def _copy_grid(inf: _ShardInfo, sr: Any) -> None:
            for vname in grid_vars:
                _copy_grid_var_shard(
                    sr[vname],
                    dst_root[vname],
                    inf,
                    ref.spatial_dims,
                    ref.full_spatial_shape,
                    is_outer,
                )

        def _read_events(sr: Any) -> tuple[np.ndarray, int]:
            s_ev = _zarr_events_group(sr)
            n_ev = int(s_ev[ev_cols[0]].shape[0]) if ev_cols else 0
            return s_ev["grid_offsets"][...], n_ev

        def _write_chunk(sr: Any, c0: int, c1: int, ev_cursor: int) -> None:
            s_ev = _zarr_events_group(sr)
            for cname in ev_cols:
                dst_ev[cname].append(np.asarray(s_ev[cname][c0:c1]))

        def _finalize_events(merged_offsets: np.ndarray) -> None:
            dst_ev.create_array("grid_offsets", data=merged_offsets)

        _stitch_grid_events(
            ordered,
            ref,
            fmt_label="Zarr",
            open_shard=lambda inf: contextlib.nullcontext(zarr.open_group(str(inf.path), mode="r")),
            copy_grid=_copy_grid,
            has_events=has_events and dst_ev is not None,
            read_events=_read_events,
            write_chunk=_write_chunk,
            finalize_events=_finalize_events,
        )

        dst_root.attrs["marine_extremes_grid_chunks"] = json.dumps(_store_grid_chunks(dst_root, tmp_path))
        return ordered, tmp_path
    except BaseException:
        _cleanup_path(tmp_path)
        raise

def _resolve_clim_shard_path(inf: _ShardInfo) -> Path | None:
    """Resolve companion clim_out path, preferring the shard's own directory for relative paths."""
    if not inf.clim_out:
        return None
    p = Path(inf.clim_out)
    if p.is_absolute():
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


def _shard_identity(path: Path) -> tuple[tuple[int, ...], ...]:
    stats = [path.lstat()]
    if path.is_dir():
        metadata = path / ("zarr.json" if (path / "zarr.json").exists() else ".zattrs")
        stats.append(metadata.lstat())
    return tuple((s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns) for s in stats)


def _verify_shard_identities(identities: dict[Path, tuple[tuple[int, ...], ...]] | None, paths: Sequence[Path]) -> None:
    """Abort a merge whose input was replaced while being read (stale offsets next to new rows)."""
    if identities is None:
        return
    for p in paths:
        if identities[p] != _shard_identity(p):
            raise ValueError(f"Shard '{p}' changed during merge; refusing to publish merged output.")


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
