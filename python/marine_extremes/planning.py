"""Metadata-only estimates for the same inputs, schedules and sinks used by detect."""

from __future__ import annotations

import math
import os
from contextlib import ExitStack
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from marine_extremes import api, runtime, streaming
from marine_extremes.baselines import (
    _SIDE_TREND_DTYPES,
    ExternalClimatology,
    FixedThreshold,
    RunContext,
    normalize_baseline,
    prepare_baseline,
)
from marine_extremes.calendar import effective_feb29_mode, encode_time_axis
from marine_extremes.compat import _normalize_event_mode, _resolve_float_dtype, resolve_compat
from marine_extremes.execution import (
    _ASYNC_SAFE_SINK_FORMATS,
    _is_severe_spool_fallback,
    _TileLayout,
    choose_io_strategy,
    float32_spool_hint,
    prepare_output,
)
from marine_extremes.io import GRID_CAPABLE_FORMATS, align_out_suffix, resolve_out_format
from marine_extremes.masking import LazyMask, unwrap_lazy_mask_spec
from marine_extremes.parameters import _detection_params
from marine_extremes.sharding import parse_shard, shard_output_path
from marine_extremes.spool import SpoolHandle, _plan_direct_multifile, direct_reader_limits
from marine_extremes.spool_cache import cache_identity, cache_path, read_manifest


@dataclass(frozen=True)
class ExecutionPlan:
    """Byte estimates exclude interpreter overhead, allocator fragmentation and unknown event rows."""

    source_file_count: int
    spatial_dims: tuple[str, ...]
    spatial_shape: tuple[int, ...]
    shard_spatial_shape: tuple[int, ...]
    time_len: int
    time_start: str
    time_end: str
    calendar: str
    decoded_dtype: str
    working_dtype: str
    io_strategy: str
    io_reason: str
    io_workers: int
    rayon_threads: int
    n_tiles: int
    tile_budget_bytes: int
    working_buffer_bytes: int
    resident_grid_bytes: int
    baseline_and_mask_bytes: int
    write_queue_bytes: int
    estimated_peak_rss_bytes: int
    estimated_events_bytes_range: tuple[int, int] | None
    events_estimate_reason: str
    spool_disk_bytes: int
    output_disk_bytes_est: int
    host_resources: dict[str, int | None]
    feasible: bool
    warnings: list[str]
    recommendations: list[str]

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable snapshot."""
        return asdict(self)

    def summary(self) -> str:
        """Render a compact table with byte units and any feasibility problems."""
        rows = [
            ("Input files", self.source_file_count),
            ("Grid", f"{self.spatial_dims} {self.spatial_shape}  shard {self.shard_spatial_shape}"),
            ("Time", f"{self.time_start} to {self.time_end}  ({self.time_len}, {self.calendar})"),
            ("Decoded dtype", self.decoded_dtype),
            ("Working dtype", self.working_dtype),
            ("I/O strategy", f"{self.io_strategy}  {self.io_reason}"),
            ("Concurrency", f"{self.io_workers} reader(s), {self.rayon_threads} Rayon thread(s), {self.n_tiles} tile(s)"),
        ]
        for name, value in self.to_dict().items():
            if name.endswith("_bytes") or name == "output_disk_bytes_est":
                rows.append((name.split("_bytes")[0].replace("_", " ").capitalize(), f"{value:,} bytes"))
        rows.extend([
            ("Event bytes", self.events_estimate_reason),
            ("Available RAM", self.host_resources.get("avail_bytes")),
            ("Hard cap", self.host_resources.get("hard_cap_bytes") or "unknown"),
            ("Feasible", "yes" if self.feasible else "no"),
        ])
        return "\n".join(["marine-extremes execution plan",
                          *(f"{name:<23} {value}" for name, value in rows),
                          *(f"Warning   {msg}" for msg in self.warnings),
                          *(f"Consider  {msg}" for msg in self.recommendations)])


def _outputs(data, mask, base, out, out_format, mat_layout, clim_out, shard, zarr_region):
    paths = streaming.detection_input_paths(data, mask, base) if out is not None or clim_out is not None else []
    primary = Path(out) if out is not None else None
    side = Path(clim_out) if clim_out is not None else None
    fmt = None
    if primary is not None:
        fmt = resolve_out_format(primary, out_format=out_format, mat_layout=mat_layout)
        primary = align_out_suffix(primary, fmt, out_format)
        if shard and not zarr_region:
            primary = shard_output_path(primary, shard)
        streaming.validate_output_path(primary, paths)
    if zarr_region and (shard is None or fmt != "zarr"):
        raise ValueError("zarr_region=True requires shard=... and a .zarr output path.")
    if side is not None:
        if side.suffix.lower() not in (".nc", ".nc4", ".cdf", ".zarr"):
            raise ValueError("clim_out must end with .nc, .nc4, .cdf, or .zarr.")
        if shard:
            side = shard_output_path(side, shard)
        streaming.validate_output_path(side, paths)
        if primary is not None and streaming._paths_overlap(primary, side):
            raise ValueError("clim_out must not overlap primary output path.")
    return primary, side, fmt


def _scratch_path(spool_dir, out, size):
    return runtime._select_spool_root(spool_dir, out, size)[0]


def _tiles(prepared, spec, budget):
    """Use detect's current tile sizing, including its single-tail budgeting convention."""
    ctx = prepared.ctx
    moving = prepared.moving_years
    moving_n_years = (
        0 if moving is None or not (prepared.want_clim_out or prepared.want_n_valid_out) else len(moving)
    )
    cap = streaming.estimate_max_tile_pixels(
        budget, prepared.n_clim_eff, len(ctx.cal_det.years),
        return_clim=prepared.want_clim_out, return_valid_count=prepared.want_n_valid_out,
        return_intensity_ts=ctx.eff_return_int, return_daily_category_ts=ctx.eff_return_dcat,
        return_event_category_ts=ctx.eff_return_ecat, return_diagnostics=ctx.return_diagnostics,
        moving_n_years=moving_n_years, year_len=spec.year_len,
        input_itemsize=ctx.tile_dtype.itemsize, clim_itemsize=spec.clim_dtype.itemsize,
        intensity_itemsize=spec.intensity_dtype.itemsize, n_intensity_arrays=3 if ctx.ev_mode == "both" else 1,
        extra_curves_count=prepared.extra_curves_count, n_input_time=prepared.n_input_eff,
        min_duration=ctx.min_dur, n_event_dirs=2 if ctx.ev_mode == "both" else 1,
    )
    flat = ctx.shard_bounds.flat_filter if ctx.shard_bounds else None
    return _TileLayout(spec, cap, flat)


def _estimate(prepared, spec, *, data, region, shard, budget, host, fmt, primary, side, requested,
              spool_dir, cache_dir, pixel_mask, warnings):
    ctx = prepared.ctx
    opened = ctx.opened
    dtype = ctx.tile_dtype
    nt = len(ctx.cal_full.years)
    nd = len(ctx.cal_det.years)
    flat_bounds = ctx.shard_bounds.flat_filter if ctx.shard_bounds else None
    read_tile, _, _ = streaming._bounding_rows_tile(opened, flat_bounds)
    size = read_tile.n_pixels * nt * dtype.itemsize
    budget -= prepared.schedule_bytes
    tiles = _tiles(prepared, spec, budget)
    selected = tiles.stop - tiles.start
    feasible = True
    recommendations = []
    if cache_dir is not None:
        strategy, reason = "transpose_spool", "persistent cache requested"
    else:
        try:
            strategy, reason = choose_io_strategy(opened, requested, fmt, budget, size, tiles, resources=host, selected_pixels=selected)
        except MemoryError as exc:
            feasible = False
            strategy, reason = requested, "preread exceeds memory budget"
            warnings.append(str(exc))
            recommendations.append("Use io_strategy='transpose_spool' or increase memory_limit.")
    preread = spool = 0
    if strategy == "preread":
        preread = size
        tiles = _tiles(prepared, spec, budget - size)
    elif strategy == "reuse":
        strategy = "transpose_spool"
    elif strategy == "transpose_spool" and selected:
        spool = selected * nt * dtype.itemsize
        if cache_dir is not None:
            root = Path(cache_dir)
            if opened.closers and opened.mask is None and not pixel_mask:
                key = cache_identity(opened, data, dtype, region, shard)
                cache = cache_path(root, key)
                if cache.exists():
                    read_manifest(cache, key, tiles.start, tiles.stop, nt * dtype.itemsize)
                    spool, reason = 0, "persistent cache hit"
            else:
                warnings.append("Disk estimate assumes a cache miss to avoid hashing field or mask values.")
        else:
            root = _scratch_path(spool_dir, primary, spool)
        network, fs = runtime.is_network_filesystem(root)
        if network:
            warnings.append(f"Spool path {root} is on a network filesystem ({fs}).")
            recommendations.append("Use node-local scratch for spool_dir.")
        if spool:
            try:
                ok_space, required, free = runtime.check_spool_disk_space(root, spool)
            except OSError:
                ok_space, required, free = False, math.ceil(1.15 * spool), 0
            reason += f" [spool_root='{root}', free={free / 2**20:.1f} MiB, req={required / 2**20:.1f} MiB]"
            if not (ok_space and runtime._safe_spool_space_ok(root, spool)):
                severe = _is_severe_spool_fallback(spool, len(tiles), opened.source_file_count)
                warnings.append(
                    f"Spool needs ~{required / 2**20:.1f} MiB free in a writable directory at '{root}' "
                    f"(available {free / 2**20:.1f} MiB; checked on this host — if planning on a login node, "
                    "run --dry-run on a compute node or pass spool_dir=...)."
                )
                recommendations.append("Choose a writable spool directory with more free space or use io_strategy='tile'.")
                if requested == "auto" and cache_dir is None and not severe:
                    strategy, reason, spool = "tile", "spool directory inaccessible or insufficient disk space", 0
                else:
                    feasible = False

    workers = 1
    if preread or spool:
        workers, _, detail = direct_reader_limits(opened, budget, preread or spool, resources=host)
        if workers > 1:
            pixels = read_tile.n_pixels if preread else selected
            if preread and read_tile.n_pixels != spec.total_pixels:
                workers, detail = 1, "serial reader (flat shards preread their bounding rows)"
            elif spool and len(tiles) > runtime._max_open_spool_handles():
                workers, detail = 1, "serial reader (spool handle limit)"
            elif _plan_direct_multifile(opened, pixels, dtype) is None:
                workers, detail = 1, "serial reader (selection cannot use direct hyperslabs)"
        if detail and detail not in reason:
            reason += f" ({detail})"

    # Canonical grid specs include both the general intensity and the per-tail arrays.
    grids = sum(math.prod(shape) * dt.itemsize for _, _, shape, dt, _ in spec.grid_var_specs())
    buffered = fmt in ("npz", "mat_detectc")
    resident = grids if fmt is None or buffered else 0
    disk = grids if primary is not None else 0
    slots = spec.year_len * (len(spec.moving_years) if spec.moving_years is not None else 1)
    curves = 1 + int(prepared.want_hi_out) + int(prepared.want_lo_out) if prepared.want_clim_out else 0
    side_pixel = slots * (curves * spec.clim_dtype.itemsize + 4 * prepared.want_n_valid_out)
    if prepared.want_trend_out:
        side_pixel += 16 + sum(np.dtype(dt).itemsize for dt in _SIDE_TREND_DTYPES.values())
    if side is not None:
        disk += spec.total_pixels * side_pixel

    largest = tiles.largest
    # Include a raw/active copy and Rust outputs before casts. Only one async write may be pending.
    loaded = prepared.n_input_eff or nd
    nc = prepared.n_clim_eff
    copied = loaded if nc == 0 or nc == nd == loaded else nc + nd
    result_pixel = slots * (8 * curves + 4 * prepared.want_n_valid_out)
    result_pixel += nd * (8 * (3 if ctx.ev_mode == "both" else 2) * ctx.eff_return_int
                          + ctx.eff_return_dcat + ctx.eff_return_ecat + 21 * ctx.return_diagnostics)
    result_pixel += 24 * prepared.want_trend_out
    work_pixel = max(1024, math.ceil(1.5 * (dtype.itemsize * (loaded + copied) + result_pixel)))
    mask_bytes = 0 if opened.region_mask is None else opened.region_mask.nbytes
    if opened.mask is not None or pixel_mask:
        mask_bytes += spec.total_pixels if pixel_mask else math.prod(opened.mask.shape)
    extra_pixel = 8 * prepared.extra_curves_count * nd
    baseline_mask = int(mask_bytes + largest * extra_pixel + prepared.schedule_bytes)
    # A raw external reference and the target are separate reads. Include its active
    # buffer in the baseline column, leaving the total unchanged.
    reference = 0
    if getattr(prepared, "_ext_opened", None) is not None:
        reference = largest * nc * dtype.itemsize
        baseline_mask += reference
    work = largest * work_pixel + preread - reference
    async_write = os.getenv("MX_ASYNC_WRITE", "").strip().lower() not in ("0", "false", "no", "off")
    queued = (len(tiles) > 1 and fmt in _ASYNC_SAFE_SINK_FORMATS and async_write
              and (side is None or side.suffix.lower() == ".zarr"))
    queue = largest * (result_pixel + 8) if queued else 0
    offsets = 8 * (spec.total_pixels + 1)
    # Bounded block buffer (up to 8 MiB) used by EventSummaryAccumulator & streaming CSR zlib compression.
    csr_scratch = min(8 * 1_048_576, offsets)
    peak = work + baseline_mask + resident + queue + offsets + csr_scratch
    if spool:
        # Spooling precedes grid allocation. Match _compute_time_batch_steps's
        # serial-fallback per-step memory (raw + working + mask/index overhead).
        raw_item = opened.da.dtype.itemsize
        tile_item = dtype.itemsize
        frame = read_tile.n_pixels * (max(raw_item, tile_item) + tile_item + 4)
        batch_budget = min(2 * 1024**3, max(8 * 1024**2, budget // 4))
        peak = max(peak, mask_bytes + prepared.schedule_bytes + max(frame, min(2 * size, batch_budget)))
    cap = host.get("hard_cap_bytes")
    available = host.get("avail_bytes")
    limit = min(v for v in (cap, available) if v is not None)
    if cap is not None and budget + prepared.schedule_bytes > cap:
        warnings.append(f"Explicit tile budget {budget + prepared.schedule_bytes} bytes exceeds hard quota {cap} bytes.")
        recommendations.append("Use memory_limit='auto' or request a larger allocation.")
        feasible = False
    minimum = work_pixel + extra_pixel
    if selected and minimum > limit:
        warnings.append(f"R01 minimal tile requires about {minimum} bytes, above available RAM or hard quota {limit}.")
        recommendations.append("Reduce the time range or requested outputs, or increase the memory quota.")
        feasible = False
    if resident > limit or (buffered and resident > budget - preread):
        warnings.append(f"Full resident grids ({resident} bytes) exceed available RAM or the archive budget.")
        recommendations.append("Stream grids to .nc or .zarr, or disable intensity and category outputs.")
        feasible = False
    if peak > limit:
        warnings.append(f"Estimated peak RSS exceeds available RAM or hard quota ({limit} bytes).")
        recommendations.append("Reduce memory_limit for smaller tiles or use spatial shards.")
        feasible = False
    if selected and minimum > budget:
        warnings.append(f"The minimum tile estimate ({minimum} bytes) exceeds the tile budget.")
    if spool >= 8 * 1024**3 or preread >= 8 * 1024**3 or not feasible:
        if hint := float32_spool_hint(opened, dtype):
            recommendations.append(hint)
    if primary is not None or side is not None:
        warnings.append("Output bytes are uncompressed grid payloads only. Event rows, coordinates and headers are excluded.")
    threads = runtime._parse_leading_positive_int(os.getenv("RAYON_NUM_THREADS")) or host.get("cpu_quota") or os.cpu_count() or 1
    return ExecutionPlan(
        source_file_count=opened.source_file_count, spatial_dims=opened.spatial_dims,
        spatial_shape=ctx.full_spatial_shape,
        shard_spatial_shape=opened.spatial_shape if tiles.regular else (selected,),
        time_len=nt, time_start=str(ctx.cal_full.raw_time[0]), time_end=str(ctx.cal_full.raw_time[-1]),
        calendar=ctx.cal_full.calendar, decoded_dtype=opened.decoded_dtype, working_dtype=str(dtype), io_strategy=strategy, io_reason=reason,
        io_workers=workers, rayon_threads=threads, n_tiles=len(tiles), tile_budget_bytes=budget,
        working_buffer_bytes=work, resident_grid_bytes=resident, baseline_and_mask_bytes=baseline_mask,
        write_queue_bytes=queue, estimated_peak_rss_bytes=peak, estimated_events_bytes_range=None,
        events_estimate_reason="Unknown without field values. Peak RSS excludes event rows and worker processes.",
        spool_disk_bytes=spool, output_disk_bytes_est=disk,
        host_resources=host, feasible=feasible, warnings=warnings, recommendations=recommendations,
    )


@streaming.metadata_only()
def plan(
    data, *, var=None, baseline=None, event="high", freq="daily", region=None, mask=None, shard=None,
    out=None, clim_out=None, out_format=None, memory_limit="auto", io_strategy="auto", working_dtype="float32",
    spool_dir=None, cache_dir=None, return_clim=None, return_intensity=None, return_daily_category=None,
    return_event_category=None, return_diagnostics=False, return_valid_count=False, zarr_region=False,
    time=None, time_dim="auto", squeeze_singleton=False, detect_period=None, compat="standard", calendar=None,
    align_time="exact", mat_layout="v73", clim_dtype="float64", intensity_dtype="float64", events_dtype="float64",
    progress=False, provenance="full", resume=False, output_layout="single", lat_chunk_size=None, **kwargs,
) -> ExecutionPlan:
    """Estimate a detection run from coordinates and metadata, without opening any output.

    Accepts detect's *_ts output switches as aliases. Time describes the full read axis.
    The peak estimate covers array payloads, not library overhead or unknown event tables.
    """
    def flag(name, value, default):
        if value is not None and name in kwargs:
            raise TypeError(f"Specify only one of {name} and {name.removesuffix('_ts')}")
        return kwargs.pop(name, default if value is None else value)

    intensity = flag("return_intensity_ts", return_intensity, True)
    daily = flag("return_daily_category_ts", return_daily_category, True)
    category = flag("return_event_category_ts", return_event_category, False)
    shard = api._input_shard(data, parse_shard(shard))
    mode = _normalize_event_mode(event)
    base = normalize_baseline(baseline)
    if provenance not in ("full", "minimal", "off"):
        raise ValueError("provenance must be 'full', 'minimal', or 'off'.")
    if not isinstance(resume, bool):
        raise TypeError("resume must be a boolean.")
    if resume and (shard is None or out is None):
        raise ValueError("resume=True requires both shard=... and a sharded out=... target.")
    if provenance == "off" and (shard is not None or zarr_region or resume):
        raise ValueError("Sharded/resumed detection requires experiment provenance; use provenance='full' or 'minimal'.")
    prof = resolve_compat(compat)
    if io_strategy not in api._IO_STRATEGIES:
        raise ValueError(f"Unknown io_strategy {io_strategy!r}")
    if cache_dir is not None:
        if isinstance(data, SpoolHandle) or spool_dir is not None or io_strategy not in ("auto", "transpose_spool"):
            raise ValueError("cache_dir requires raw input, no spool_dir and io_strategy='auto' or 'transpose_spool'")
        api._validate_cache_dir(Path(cache_dir), streaming._collect_source_paths(data) + streaming._collect_source_paths(mask))
    if isinstance(base, (FixedThreshold, ExternalClimatology)) and (clim_out is not None or return_valid_count):
        raise ValueError("clim_out and return_valid_count require a climatology-producing baseline.")
    primary, side, fmt = _outputs(data, mask, base, out, out_format, mat_layout, clim_out, shard, zarr_region)
    grids = fmt is None or fmt in GRID_CAPABLE_FORMATS
    if return_diagnostics and (not grids or fmt == "mat_detectc"):
        raise ValueError("return_diagnostics requires in-memory, NetCDF, Zarr, NPZ or MATLAB v7.3 grid output.")
    params = _detection_params(freq, mode, compat=prof, **kwargs)
    key = "std" if params["threshold_method"] == "std" else "pctile"
    dtypes = [_resolve_float_dtype(value, name) for name, value in
              (("clim_dtype", clim_dtype), ("intensity_dtype", intensity_dtype), ("events_dtype", events_dtype))]
    host = runtime.probe_host_resources()
    budget = (host["auto_budget_bytes"] if isinstance(memory_limit, str) and memory_limit.strip().lower() == "auto"
              else runtime.parse_memory_limit(memory_limit))
    warnings = []
    raw_mask = unwrap_lazy_mask_spec(mask)
    pixel_mask = isinstance(raw_mask, LazyMask) and raw_mask.scope == "pixel"
    if pixel_mask and isinstance(data, SpoolHandle):
        raise ValueError("Cannot pass mask=... when data is already a SpoolHandle.")
    if pixel_mask:
        warnings.append("Pixel mask reduction and validation are deferred until detection.")
    if zarr_region:
        warnings.append("The initialized Zarr store and experiment fingerprint are validated at execution.")
    with ExitStack() as stack:
        opened, _, bounds, dtype, coords = api._open_and_prepare_input(
            data, var=var, time=time, time_dim=time_dim, squeeze_singleton=squeeze_singleton,
            mask=None if pixel_mask else mask, align_time=align_time, working_dtype=working_dtype,
            mem_bytes=budget, region=region, shard_spec=shard, compute_hash=False,
        )
        stack.callback(opened.close)
        outer = None
        if bounds and bounds.is_outer_aligned:
            outer = (opened.spatial_dims[0], slice(bounds.outer_start, bounds.outer_end))
        if zarr_region and outer is None:
            raise ValueError("zarr_region=True requires outer-dimension aligned sharding.")
        cal = encode_time_axis(opened.da.coords[opened.time_dim], freq=freq, calendar=calendar)
        period = cal.extract_period_slice(*(detect_period if detect_period is not None else (None, None)))
        ctx = RunContext(
            opened=opened, cal_full=cal, cal_det=cal.slice(period), det_slice=period, tile_dtype=dtype,
            prof=prof, feb29=effective_feb29_mode(cal, prof.feb29_mode), freq=freq, calendar=calendar,
            var=var, time_dim=time_dim, squeeze_singleton=squeeze_singleton, ev_mode=mode, event_raw=event,
            p_hi=params.get(key + "_high", np.nan), p_lo=params.get(key + "_low", np.nan),
            threshold_method=params["threshold_method"], w_half=params["window_half_width"],
            sm_w=params["smooth_width"], min_dur=params["min_duration"], mgap=params["max_gap"],
            max_pad_length=params["max_pad_length"], min_valid_fraction=params["min_valid_fraction"],
            min_valid_count=params["min_valid_count"], lower_bound=params["lower_bound"], bound_policy=params["bound_policy"],
            eff_return_clim=grids and (return_clim is None or return_clim), eff_return_int=grids and intensity,
            eff_return_dcat=grids and daily, eff_return_ecat=grids and category, return_diagnostics=return_diagnostics,
            writes_grids=grids, full_spatial_coords=coords, auto_dtype=working_dtype == "auto",
            eff_return_n_valid=return_valid_count and (grids or side is not None), has_clim_out=side is not None,
            shard_outer_slice=outer, full_spatial_shape=bounds.full_spatial_shape if bounds else opened.spatial_shape,
            shard_bounds=bounds, planning_warnings=warnings,
            memory_limit=budget,
        )
        from marine_extremes.io.layout import output_parts

        parts = output_parts(output_layout, lat_chunk_size, primary, fmt, shard, ctx, [side] if side else [])
        if parts:
            temporal = parts[0].dim == opened.time_dim
            extra = f" plus {len(parts)} copies of climatology/trend grids" if temporal else ""
            warnings.append(
                f"{len(parts)} NetCDF files: {parts[0].path} ... {parts[-1].path}. "
                f"Before atomic publish, the temporary combined file and all split files coexist on disk{extra}; "
                "disk estimate excludes that temporary staging footprint."
            )
        # Construct calendar schedules only. Do not inherit/materialize a mask on an external spool.
        aligned_mask, opened.mask = opened.mask, None
        prepared = prepare_baseline(base, ctx)
        stack.callback(prepared.close)
        opened.mask = aligned_mask
        spec = prepare_output(prepared, {}, coords, *dtypes, zarr_region=False,
                              out_path=primary, clim_out_path=side, input_paths=[])
        return _estimate(prepared, spec, data=data, region=region, shard=shard, budget=budget, host=host,
                         fmt=fmt, primary=primary, side=side, requested=io_strategy, spool_dir=spool_dir,
                         cache_dir=cache_dir, pixel_mask=pixel_mask, warnings=warnings)
