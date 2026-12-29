"""Partition a completed NetCDF detection without restarting events at file boundaries."""

from dataclasses import dataclass, replace
from itertools import product
from pathlib import Path

import numpy as np

from marine_extremes import geography
from marine_extremes.catalog_store import spatial_event_columns
from marine_extremes.io.common import _offsets_from_pixel_idx, validate_save_target
from marine_extremes.io.netcdf import _nc_events_group, _NetCDFWriter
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


def _copy_events(src, dst, spec, part):
    temporal = part.dim == spec.time_dim
    col = "index_start" if temporal else spatial_event_columns(spec.spatial_dims)[part.dim][1]
    cursor = 0
    for start in range(0, len(src.dimensions["event"]), 65536):
        sl = slice(start, start + 65536)
        values = src[col][sl]
        keep = (values >= part.start) & (values < part.stop)
        count = int(keep.sum())
        if not count:
            continue
        pixels = None
        for name, var in dst.variables.items():
            data = src[name][sl][keep]
            if not temporal:
                if name == col:
                    data -= part.start
                elif name == "pixel_idx":
                    coords = list(np.unravel_index(data, spec.spatial_shape))
                    axis = spec.spatial_dims.index(part.dim)
                    coords[axis] -= part.start
                    shape = list(spec.spatial_shape)
                    shape[axis] = part.stop - part.start
                    data = np.ravel_multi_index(coords, shape)
            var[cursor:cursor + count] = data
            if name == "pixel_idx":
                pixels = data
        cursor += count
        assert pixels is not None
        yield pixels


def write_part(source, stage, spec, schema, part, layout, cal):
    attrs = dict(spec.attrs, output_layout=layout, output_slice=[part.start, part.stop], output_dimension=part.dim)
    section = slice(part.start, part.stop)
    if part.dim == spec.time_dim:
        attrs["output_period"] = [str(cal.raw_time[part.start]), str(cal.raw_time[part.stop - 1])]
        sub = replace(spec, attrs=attrs, det_time=spec.det_time[section])
    else:
        coords = dict(spec.spatial_coords)
        coords[part.dim] = coords[part.dim][section]
        shape = tuple(len(coords[d]) for d in spec.spatial_dims)
        if "_geography" in attrs:
            geo = geography.unpack(attrs.pop("_geography"), spec.spatial_dims, spec.spatial_shape)
            attrs.update(geography.pack({k: v.isel({part.dim: section}, missing_dims="ignore") for k, v in geo.items()}, spec.spatial_dims))
        sub = replace(spec, attrs=attrs, spatial_coords=coords, spatial_shape=shape)
    writer = _NetCDFWriter(stage, sub)
    try:
        _copy_grids(source, writer._ds, sub, part)
        writer._init_events_group(schema)
        writer._ev_grp.set_auto_chartostring(False)
        batches = _copy_events(_nc_events_group(source), writer._ev_grp, spec, part)
        writer.finalize(schema, _offsets_from_pixel_idx(batches, sub.total_pixels))
    finally:
        writer.close()
