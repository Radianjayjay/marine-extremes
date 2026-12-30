"""Partition a completed NetCDF detection without restarting events at file boundaries."""

import os
from dataclasses import dataclass, replace
from itertools import product
from pathlib import Path

import numpy as np

from marine_extremes import geography, runtime
from marine_extremes.catalog_store import spatial_event_columns
from marine_extremes.io.common import _offsets_from_pixel_idx, validate_save_target
from marine_extremes.io.netcdf import _nc_events_group, _NetCDFWriter
from marine_extremes.io.staging import _ProtectedPaths
from marine_extremes.parameters import validate_int_param


@dataclass(frozen=True)
class Part:
    path: Path
    dim: str
    start: int
    stop: int


def output_parts(layout, rows, path, fmt, shard, ctx, protected):
    if layout != "latitude" and rows is not None:
        raise ValueError("lat_chunk_size requires output_layout='latitude'")
    if layout == "single":
        return []
    if layout not in ("latitude", "yearly", "monthly", "input"):
        raise ValueError("output_layout must be single, yearly, monthly, input or latitude")
    if path is None or fmt != "netcdf" or shard is not None:
        raise ValueError("Split output_layout requires a NetCDF out without shard")
    _batch_limit()
    opened = ctx.opened
    cal = ctx.cal_det
    dim = opened.time_dim
    if layout == "latitude":
        size = validate_int_param("lat_chunk_size", 20 if rows is None else rows, minimum=1)
        roles = geography.coord_roles_from_da(opened.da, opened.spatial_dims)
        axes = [d for d in opened.spatial_dims if roles.get(d, {}).get("role") == "latitude"]
        if len(axes) != 1:
            raise ValueError("latitude output requires one identifiable latitude dimension")
        dim = axes[0]
        length = opened.da.sizes[dim]
        spans = [(f"lat_{i+1:03d}", a, min(a + size, length)) for i, a in enumerate(range(0, length, size))]
    elif layout == "input":
        manifest = next((x._mx_multifile_manifest for x in opened.closers if hasattr(x, "_mx_multifile_manifest")), None)
        if manifest is None:
            if opened.source_file_count != 1:
                raise ValueError("input layout requires file input with known time boundaries")
            spans = [("input_001", 0, len(cal.years))]
        else:
            edges = np.clip(manifest.time_cum_offsets - (ctx.det_slice.start or 0), 0, len(cal.years))
            spans = [(f"input_{i+1:03d}", int(a), int(b)) for i, (a, b) in enumerate(zip(edges[:-1], edges[1:], strict=True)) if a < b]
    else:
        keys = cal.ymd_keys // (10000 if layout == "yearly" else 100)
        starts = np.r_[0, np.flatnonzero(np.diff(keys)) + 1]
        spans = []
        for a, b in zip(starts, np.r_[starts[1:], len(keys)], strict=True):
            label = f"{cal.years[a]:04d}" + (f"_{cal.months[a]:02d}" if layout == "monthly" else "")
            spans.append((label, int(a), int(b)))
    protected = _ProtectedPaths(protected)
    parts = []
    for label, a, b in spans:
        target = path.with_name(f"{path.stem}_{label}{path.suffix}")
        validate_save_target(target, protected_paths=protected, overwrite=False)
        parts.append(Part(target, dim, a, b))
    return parts


def _copy_grids(source, dest, spec, part):
    # Use output chunks so a full global time slice never needs to fit in RAM.
    for name, dims, shape, _, _ in spec.grid_var_specs():
        src, dst = source[name], dest[name]
        chunks = dst.chunking() if dims else ()
        for starts in product(*(range(0, n, step) for n, step in zip(shape, chunks, strict=True))):
            key = tuple(slice(i, min(i + step, n)) for i, step, n in zip(starts, chunks, shape, strict=True))
            read = tuple(slice(s.start + part.start, s.stop + part.start) if d == part.dim else s
                         for d, s in zip(dims, key, strict=True))
            dst[key] = src[read]


def _part_spec(spec, part, layout, cal):
    attrs = dict(spec.attrs, output_layout=layout, output_slice=[part.start, part.stop], output_dimension=part.dim)
    section = slice(part.start, part.stop)
    if part.dim == spec.time_dim:
        attrs["output_period"] = [str(cal.raw_time[part.start]), str(cal.raw_time[part.stop - 1])]
        return replace(spec, attrs=attrs, det_time=spec.det_time[section])
    coords = dict(spec.spatial_coords)
    coords[part.dim] = coords[part.dim][section]
    shape = tuple(len(coords[d]) for d in spec.spatial_dims)
    if "_geography" in attrs:
        geo = geography.unpack(attrs.pop("_geography"), spec.spatial_dims, spec.spatial_shape)
        attrs.update(geography.pack({k: v.isel({part.dim: section}, missing_dims="ignore") for k, v in geo.items()}, spec.spatial_dims))
    return replace(spec, attrs=attrs, spatial_coords=coords, spatial_shape=shape)


def _batch_limit() -> int:
    soft, _ = runtime._nofile_limits()
    if soft is None:
        return 16
    try:
        used = len(os.listdir("/proc/self/fd"))
    except (FileNotFoundError, PermissionError):
        used = 0
    # Each writer holds a file and a staging lock. Reserve space for the source,
    # companion, publication locks and stale-stage inspection.
    limit = (soft - used - 8) // 2
    if limit < 1:
        raise OSError(f"Split NetCDF export needs at least 10 free file descriptors (RLIMIT_NOFILE={soft}).")
    return min(16, limit)


def _iter_pixel_idx(ev_grp):
    n = len(ev_grp.dimensions["event"])
    var = ev_grp.variables["pixel_idx"]
    for start in range(0, n, 65536):
        yield np.asarray(var[start:start + 65536])


def _fanout_events(src, writers, spec):
    part0 = writers[0][2]
    temporal = part0.dim == spec.time_dim
    col = "index_start" if temporal else spatial_event_columns(spec.spatial_dims)[part0.dim][1]
    starts = np.array([w[2].start for w in writers], dtype=np.int64)
    stops = np.array([w[2].stop for w in writers], dtype=np.int64)
    batch_lo, batch_hi = int(starts[0]), int(stops[-1])
    cursors = [0] * len(writers)
    var_names = list(writers[0][0]._ev_grp.variables.keys())
    axis = None if temporal else spec.spatial_dims.index(part0.dim)
    n_events = len(src.dimensions["event"])
    for start in range(0, n_events, 65536):
        sl = slice(start, start + 65536)
        values = np.asarray(src[col][sl])
        in_batch = (values >= batch_lo) & (values < batch_hi)
        if not in_batch.any():
            continue
        idx = np.searchsorted(stops, values, side="right")
        valid = in_batch & (idx < len(writers))
        if valid.any():
            valid &= values >= starts[np.minimum(idx, len(writers) - 1)]
        if not valid.any():
            continue
        hit_parts = []
        for i in np.unique(idx[valid]):
            p_idx = int(i)
            mask = valid & (idx == p_idx)
            cnt = int(mask.sum())
            if cnt:
                hit_parts.append((p_idx, mask, cnt))
        if not hit_parts:
            continue
        for name in var_names:
            chunk = values if name == col else np.asarray(src[name][sl])
            for p_idx, mask, cnt in hit_parts:
                writer, _, part = writers[p_idx]
                data = chunk[mask]
                if not temporal:
                    if name == col:
                        data = data.copy()
                        data -= part.start
                    elif name == "pixel_idx":
                        coords = list(np.unravel_index(data, spec.spatial_shape))
                        coords[axis] = coords[axis] - part.start
                        shape = list(spec.spatial_shape)
                        shape[axis] = part.stop - part.start
                        data = np.ravel_multi_index(coords, shape)
                c = cursors[p_idx]
                dst_var = writer._ev_grp.variables[name]
                if dst_var.ndim == 2:
                    dst_var[c:c + cnt, :] = data
                else:
                    dst_var[c:c + cnt] = data
        for p_idx, _, cnt in hit_parts:
            cursors[p_idx] += cnt


def export_parts(source, staged_parts, spec, schema, layout, cal):
    """Export split NetCDF parts in bounded batches, scanning events once per batch."""
    batch_size = _batch_limit()
    for offset in range(0, len(staged_parts), batch_size):
        batch = staged_parts[offset:offset + batch_size]
        writers = []
        try:
            for stage, part in batch:
                sub = _part_spec(spec, part, layout, cal)
                writer = _NetCDFWriter(stage, sub)
                writers.append((writer, sub, part))
                writer._init_events_group(schema)
                writer._ev_grp.set_auto_chartostring(False)
            _fanout_events(_nc_events_group(source), writers, spec)
            for writer, sub, part in writers:
                _copy_grids(source, writer._ds, sub, part)
                writer.finalize(schema, _offsets_from_pixel_idx(_iter_pixel_idx(writer._ev_grp), sub.total_pixels))
        finally:
            for writer, _, _ in writers:
                writer.close()
