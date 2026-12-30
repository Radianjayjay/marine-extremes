"""I/O strategy selection, output layout and streamed tile execution."""

from __future__ import annotations

import math
import os
import time as time_mod
import warnings
from collections.abc import Callable, Iterable, Sized
from concurrent.futures import Future, ThreadPoolExecutor
from itertools import islice
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import xarray as xr

from marine_extremes import streaming
from marine_extremes.baselines import PreparedBaseline
from marine_extremes.io import (
    ClimSideWriter,
    OutFormat,
    OutputSpec,
)
from marine_extremes.io.common import DIAGNOSTIC_NAMES
from marine_extremes.io.sinks import _BaseResultSink
from marine_extremes.runtime import resolve_spool_root
from marine_extremes.sharding import (
    validate_zarr_region_store,
    zarr_region_events_path,
)
from marine_extremes.spool import _plan_direct_multifile, check_spool_disk_space, direct_reader_limits
from marine_extremes.streaming import (
    OpenedInput,
    SpatialTile,
    _paths_overlap,
    _static_tile_selection,
    detect_compressed_fullframe_netcdf,
    validate_output_path,
)


def warn_if_network_spool(spool_root: Path, is_net: bool, fs_type: str | None) -> None:
    if is_net:
        warnings.warn(
            f"Spool directory '{spool_root}' is on network filesystem ({fs_type}); "
            "pass spool_dir=... on local disk (e.g. /tmp or $TMPDIR) for faster I/O.",
            UserWarning,
            stacklevel=3,
        )


class _TileLayout:
    """Count regular and flat-shard tiles in O(ndim) without materializing slice dictionaries."""

    def __init__(self, spec, cap, flat):
        self.args = (spec.spatial_dims, spec.spatial_shape, cap)
        total = math.prod(spec.spatial_shape)
        self.start, self.stop = flat or (0, total)
        self.regular = self.start == 0 and self.stop == total
        if total == 0 or self.start >= self.stop:
            self.widths = spec.spatial_shape
            self.largest = 0
            self.counts = (0,)
            self.count = 0
        elif self.regular:
            first = next(iter(self))
            self.widths = first.tile_shape
            self.largest = first.n_pixels
            # All but the last step on each axis have the first tile's extent.
            self.counts = tuple((n + w - 1) // w for n, w in zip(spec.spatial_shape, self.widths, strict=True))
            self.count = math.prod(self.counts)
        else:
            self.count, self.largest = _count_shard_tiles(spec.spatial_shape, cap, self.start, self.stop)

    def __iter__(self):
        if getattr(self, "count", None) == 0:
            return iter(())
        if self.regular:
            return streaming.iter_spatial_tiles(*self.args)
        # unravel_index can promote flat offsets to NumPy scalars. Cache manifests require JSON integers.
        return (SpatialTile(t.isel_dict, int(t.flat_start), int(t.flat_end), t.tile_shape)
                for t in streaming.iter_shard_tiles(*self.args, self.start, self.stop))

    def __getitem__(self, index):
        # Persistent spool reads the first and last tile to obtain flat bounds.
        if index < 0:
            index += self.count
        if not 0 <= index < self.count:
            raise IndexError(index)
        if self.regular:
            dims, shape, _ = self.args
            starts = tuple(int(i) * w for i, w in zip(np.unravel_index(index, self.counts), self.widths, strict=True))
            slices = {d: slice(i, min(i + w, n)) for d, i, w, n in zip(dims, starts, self.widths, shape, strict=True)}
            size = tuple(sl.stop - sl.start for sl in slices.values())
            start = int(np.ravel_multi_index(starts, shape))
            return SpatialTile(slices, start, start + math.prod(size), size)
        return next(islice(self, index, None))

    def __len__(self):
        return self.count


def _count_shard_tiles(spatial_shape: tuple[int, ...], max_tile_pixels: int, flat_start: int, flat_end: int) -> tuple[int, int]:
    """Compute exact (tile_count, largest_tile_pixels) matching streaming.iter_shard_tiles in O(ndim)."""
    if flat_start >= flat_end:
        return 0, 0
    if not spatial_shape:
        return (1, 1) if (flat_start == 0 and flat_end == 1) else (0, 0)
    cap = max(1, int(max_tile_pixels))
    ndim = len(spatial_shape)
    strides = [1] * ndim
    for a in range(ndim - 2, -1, -1):
        strides[a] = strides[a + 1] * spatial_shape[a + 1]

    cur = int(flat_start)
    end = int(flat_end)
    count = 0
    largest = 0
    while cur < end:
        rem = end - cur
        coords = [0] * ndim
        tmp = cur
        for a in range(ndim):
            coords[a], tmp = divmod(tmp, strides[a])
        split_axis = ndim - 1
        for a in range(ndim):
            if all(coords[j] == 0 for j in range(a + 1, ndim)) and strides[a] <= rem and strides[a] <= cap:
                split_axis = a
                break
        stride = strides[split_axis]
        tile_steps = max(1, cap // stride)
        avail_steps = min(spatial_shape[split_axis] - coords[split_axis], rem // stride)
        full = avail_steps // tile_steps
        if full >= 1:
            count += full
            largest = max(largest, tile_steps * stride)
            cur += full * tile_steps * stride
        else:
            count += 1
            largest = max(largest, avail_steps * stride)
            cur += avail_steps * stride
    return count, largest


class _Tiles(Iterable[SpatialTile], Sized, Protocol):
    """Sized, re-iterable tile source."""


def choose_io_strategy(
    opened: OpenedInput,
    requested: str,
    fmt: OutFormat | None,
    budget: int,
    array_bytes: int,
    tiles: _Tiles,
    *, resources: dict | None = None, selected_pixels: int | None = None,
) -> tuple[str, str]:
    if opened.spool is not None:
        return "reuse", "reusing open spool"
    if not tiles:
        return "tile", "empty shard"
    if requested == "preread":
        # Preread still needs one compute pixel and one input+output time-batch frame.
        n_time = opened.da.sizes[opened.time_dim]
        required = array_bytes + 16 * n_time + 8
        if required > budget:
            raise MemoryError(
                f"io_strategy='preread' needs {required / (1024**2):.1f} MiB "
                f"(array + compute/read headroom), budget is {budget / (1024**2):.1f} MiB. "
                "Use io_strategy='transpose_spool', io_strategy='tile', or raise memory_limit."
            )
        return requested, "explicit strategy"
    if requested != "auto":
        return requested, "explicit strategy"
    if opened.da._in_memory:
        return "tile", "in memory"
    if isinstance(tiles, _TileLayout):
        selected_pixels = tiles.stop - tiles.start
    workers, _, detail = direct_reader_limits(opened, budget, array_bytes, resources=resources)
    if workers > 1:
        pixels = selected_pixels if selected_pixels is not None else sum(t.n_pixels for t in tiles)
        if _plan_direct_multifile(opened, pixels, opened.da.dtype) is None:
            detail = "selection cannot use direct NetCDF hyperslabs"
        elif len(tiles) == 1:
            if array_bytes <= int(budget * 0.50):
                return "preread", f"parallel single tile fits half the memory budget ({detail})"
            return "transpose_spool", f"single tile exceeds half the memory budget ({detail})"
        elif detect_compressed_fullframe_netcdf(opened.da, opened.time_dim):
            return "transpose_spool", f"compressed full-frame input across multiple tiles ({detail})"
        elif array_bytes > int(budget * 0.50):
            return "transpose_spool", f"multi-file input exceeds half the memory budget ({detail})"
    if len(tiles) == 1:
        return "tile", detail or "fits one tile"
    # A tile boundary on a source chunk boundary never decompresses that chunk twice.
    # Crops may have an unknown origin, so only use this shortcut for the original shape.
    enc = opened.da.encoding
    chunks = enc.get("preferred_chunks")
    if isinstance(chunks, dict) and tuple(enc.get("original_shape", ())) == opened.da.shape:
        if isinstance(tiles, _TileLayout):
            aligned = tiles.regular and all(
                width == n or (chunks.get(d) and width % chunks[d] == 0)
                for d, n, width in zip(opened.spatial_dims, opened.spatial_shape, tiles.widths, strict=True)
            )
        else:
            aligned = all(chunks.get(d) and sl.start % chunks[d] == 0
                          for tile in tiles for d, sl in tile.isel_dict.items())
        if aligned:
            return "tile", "tiles aligned with spatial chunks"
    if fmt not in ("npz", "mat_detectc") and array_bytes <= int(budget * 0.50):
        return "preread", "fits half the memory budget"
    if len(tiles) >= 4 and detect_compressed_fullframe_netcdf(opened.da, opened.time_dim):
        return "transpose_spool", "compressed full-frame input across multiple tiles"
    return "tile", "spatial chunks or few tiles"


def _is_severe_spool_fallback(size: int, n_tiles: int, source_file_count: int) -> bool:
    return n_tiles > 1 and (
        (n_tiles >= 16 and size >= 256 * 1024**2)
        or source_file_count * n_tiles >= 1024
    )


def float32_spool_hint(opened: OpenedInput, dtype: np.dtype) -> str:
    if dtype != np.float64:
        return ""
    if opened.decoded_dtype == "float32":
        tradeoff = "without losing input precision"
    elif opened.da.encoding.get("dtype") in streaming._COMPACT_DTYPES:
        tradeoff = "with possible rounding near thresholds"
    else:
        return ""
    return f"Use working_dtype='float32' to halve spool size {tradeoff}."


def available_spool_root(
    spool_dir: str | Path | None,
    out_path: Path | None,
    size: int,
    automatic: bool,
    n_tiles: int,
    *,
    source_file_count: int = 1,
    f32_hint: str = "",
) -> Path | None:
    root = None
    strict = not automatic or _is_severe_spool_fallback(size, n_tiles, source_file_count)
    try:
        root, is_net, fs_type = resolve_spool_root(spool_dir, out_path, size)
        ok, required, free = check_spool_disk_space(root, size)
    except OSError as exc:
        if strict:
            raise
        location = f"'{root}'" if root is not None else "spool directory"
        reason = f"checking {location} failed ({exc})"
    else:
        if ok:
            warn_if_network_spool(root, is_net, fs_type)
            return root
        if strict:
            raise OSError(
                f"Insufficient free disk space in '{root}' for io_strategy='transpose_spool': "
                f"need ~{required / 2**20:.1f} MiB, available {free / 2**20:.1f} MiB "
                f"({n_tiles} tiles, {source_file_count} source file(s)). "
                f"Pass spool_dir=... on a larger filesystem, use io_strategy='tile'. {f32_hint}".rstrip()
            )
        reason = (
            f"free disk space in '{root}' ({free / 2**20:.1f} MiB) is below "
            f"~{required / 2**20:.1f} MiB required for transpose_spool"
        )
    warnings.warn(
        f"NetCDF spool requested ({n_tiles} tiles) but {reason}; falling back to io_strategy='tile'. "
        "Pass spool_dir=... on an accessible local disk to avoid repeated decompression.",
        UserWarning,
        stacklevel=3,
    )
    return None


def prepare_output(
    prepared: PreparedBaseline,
    metadata: dict[str, Any],
    full_spatial_coords: dict[str, np.ndarray],
    clim_out_dtype: np.dtype,
    int_out_dtype: np.dtype,
    ev_out_dtype: np.dtype,
    *,
    zarr_region: bool,
    out_path: Path | None,
    clim_out_path: Path | None,
    input_paths: list[Path],
) -> OutputSpec:
    ctx = prepared.ctx
    opened, ev_mode, shard_bounds = ctx.opened, ctx.ev_mode, ctx.shard_bounds
    if opened.spool is not None:
        strategy = "transpose_spool"
    elif opened.preread_bytes:
        strategy = "preread"
    else:
        strategy = "tile"
    metadata.update(io_strategy=strategy, io_workers=opened.io_workers,
                    source_file_count=opened.source_file_count)
    if opened.io_detail and opened.io_detail not in metadata.get("io_reason", ""):
        metadata["io_reason"] = f"{metadata.get('io_reason', strategy)} ({opened.io_detail})"
    primary_write_clim = ctx.eff_return_clim and prepared.produces_clim
    primary_write_nv = ctx.eff_return_n_valid and ctx.writes_grids and prepared.produces_clim
    event_pixel_base = (
        int(shard_bounds.flat_start) if (shard_bounds is not None and ctx.shard_outer_slice is not None) else 0
    )
    zarr_ev_path: Path | None = None
    if zarr_region:
        assert out_path is not None and shard_bounds is not None
        zarr_ev_path = zarr_region_events_path(out_path, shard_bounds.shard)
        validate_output_path(zarr_ev_path, input_paths)
        if clim_out_path is not None and _paths_overlap(clim_out_path, zarr_ev_path):
            raise ValueError(f"clim_out '{clim_out_path}' must not overlap zarr_region events path '{zarr_ev_path}'.")
        metadata["zarr_region_events_path"] = str(zarr_ev_path)
    spec = OutputSpec(
        spatial_dims=opened.spatial_dims,
        spatial_shape=opened.spatial_shape,
        spatial_coords=opened.spatial_coords,
        det_time=ctx.cal_det.raw_time,
        time_dim=opened.time_dim,
        year_len=ctx.cal_full.year_len,
        moving_years=prepared.moving_years,
        write_clim=primary_write_clim,
        write_thresh_high=primary_write_clim and ev_mode in ("high", "both"),
        write_thresh_low=primary_write_clim and ev_mode in ("low", "both"),
        write_n_valid=primary_write_nv,
        clim_dtype=clim_out_dtype,
        write_intensity_ts=ctx.eff_return_int,
        write_intensity_high_ts=ctx.eff_return_int and ev_mode in ("high", "both"),
        write_intensity_low_ts=ctx.eff_return_int and ev_mode in ("low", "both"),
        intensity_dtype=int_out_dtype,
        write_daily_category_ts=ctx.eff_return_dcat,
        write_event_category_ts=ctx.eff_return_ecat,
        diagnostic_names=DIAGNOSTIC_NAMES if ctx.return_diagnostics else (),
        write_trend=ctx.writes_grids and prepared.produces_trend,
        write_events=True,
        events_dtype=ev_out_dtype,
        attrs=metadata,
        event_pixel_base=event_pixel_base,
        event_spatial_shape=ctx.full_spatial_shape if ctx.shard_outer_slice is not None else None,
        event_spatial_coords=full_spatial_coords if ctx.shard_outer_slice is not None else None,
        zarr_region_outer_start=(
            int(shard_bounds.outer_start)
            if (zarr_region and shard_bounds is not None and shard_bounds.outer_start is not None)
            else None
        ),
        zarr_region_events_path=zarr_ev_path,
    )
    if zarr_region:
        assert out_path is not None and shard_bounds is not None
        full_n0 = shard_bounds.full_spatial_shape[0]
        expected_var_specs = [
            (name, (full_n0, *sh[1:]) if sh else (), dt) for name, _, sh, dt, _ in spec.grid_var_specs()
        ]
        validate_zarr_region_store(
            out_path,
            shard_bounds,
            opened.spatial_dims,
            expected_var_specs,
            experiment_hash=metadata["experiment_hash"],
            output_dtypes={
                k: metadata[k] for k in ("clim_dtype", "intensity_dtype", "events_dtype", "working_dtype")
            },
            spatial_coords=opened.spatial_coords,
            time_dim=opened.time_dim,
            det_time=ctx.cal_det.raw_time,
            moving_years=prepared.moving_years,
            calendar=ctx.cal_full.calendar,
        )
    return spec


_ASYNC_SAFE_SINK_FORMATS: frozenset[str] = frozenset(
    {"parquet", "feather", "csv", "csv_entries", "zarr", "npz"}
)


def _writer_hdf5_safe(sink: _BaseResultSink, clim_writer: ClimSideWriter | None, opened: OpenedInput) -> bool:
    """Return True when background tile writes cannot touch libhdf5/h5py concurrently with the main thread."""
    del opened
    fmt = getattr(sink, "fmt", None)
    if fmt not in _ASYNC_SAFE_SINK_FORMATS:
        return False
    clim_fmt = getattr(clim_writer, "_fmt", None) if clim_writer is not None else None
    if clim_fmt in ("netcdf", "mat", "mat_detectc"):
        return False
    return True


def _can_overlap_writes(sink: _BaseResultSink, clim_writer: ClimSideWriter | None, opened: OpenedInput) -> bool:
    env = os.environ.get("MX_ASYNC_WRITE")
    if env is not None and env.strip().lower() in ("0", "false", "no", "off"):
        return False
    return _writer_hdf5_safe(sink, clim_writer, opened)


def _run_tile_write(
    tile: SpatialTile,
    active_local: np.ndarray,
    cal_det: Any,
    sink: _BaseResultSink,
    clim_writer: ClimSideWriter | None,
    sink_kwargs: dict[str, Any] | None,
) -> float:
    """Execute one tile's sink + clim side-writer writes and return elapsed wall time."""
    tw0 = time_mod.perf_counter()
    if sink_kwargs is None:
        sink.record_tile(tile, active_local, cal_det)
        if clim_writer is not None:
            clim_writer.record_tile(tile, active_local)
    else:
        sink.record_tile(tile, active_local, cal_det, **sink_kwargs)
        if clim_writer is not None:
            clim_writer.record_tile(
                tile,
                active_local,
                clim=sink_kwargs.get("clim"),
                thresh_high=sink_kwargs.get("thresh_high"),
                thresh_low=sink_kwargs.get("thresh_low"),
                n_valid=sink_kwargs.get("n_valid"),
                trend=sink_kwargs.get("trend"),
            )
    return time_mod.perf_counter() - tw0


def run_tiles(
    prepared: PreparedBaseline,
    tiles: _Tiles,
    sink: _BaseResultSink,
    clim_writer: ClimSideWriter | None,
    metadata: dict[str, Any],
    t_total_start: float,
    emit: Callable[[str], None],
) -> tuple[float, float, float, float]:
    opened, cal_det = prepared.ctx.opened, prepared.ctx.cal_det
    n_tiles = len(tiles)
    metadata["n_tiles"] = n_tiles
    # Compound lazy rules are evaluated by the reader, including any static operand.
    region_mask = getattr(opened, "region_mask", None)
    mask = getattr(opened, "mask", None)
    static_mask = mask if isinstance(mask, xr.DataArray) and mask._in_memory else None
    # 3. Stream contiguous spatial tiles through Rust and assemble results.
    crossed_steps = 0
    degenerate_steps = 0
    io_sec = 0.0
    prep_sec = 0.0
    compute_sec = 0.0
    write_sec = 0.0
    t_loop_start = time_mod.perf_counter()
    last_log_t = t_loop_start

    executor: ThreadPoolExecutor | None = None
    use_async = n_tiles > 1 and _can_overlap_writes(sink, clim_writer, opened)
    if use_async:
        try:
            executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="mx-writer")
        except Exception:
            executor = None
    pending: Future[float] | None = None

    def _drain_pending() -> None:
        nonlocal pending, write_sec
        if pending is not None:
            fut = pending
            pending = None
            write_sec += fut.result()

    try:
        for tile_i, tile in enumerate(tiles, 1):
            keep = None
            if region_mask is not None or static_mask is not None:
                keep = _static_tile_selection(tile, opened.spatial_dims, opened.time_dim, static_mask, region_mask)
            if keep is not None and not keep.any():
                active_local, res_core = np.empty(0, dtype=np.int64), None
            else:
                active_local, res_core = prepared.run_tile(tile)
                io_sec += prepared.last_tile_io_sec
                prep_sec += prepared.last_tile_prep_sec
                compute_sec += prepared.last_tile_compute_sec
            if opened.spool is not None and opened.owns_spool:
                opened.spool.release_tile(tile.flat_start)

            sink_kwargs: dict[str, Any] | None = None
            if res_core is not None:
                crossed_steps += int(res_core.pop("crossed_threshold_steps", 0))
                degenerate_steps += int(res_core.pop("degenerate_threshold_steps", 0))
                diagnostics = None
                if prepared.ctx.return_diagnostics:
                    anomalies = res_core.pop("anomalies")
                    bits = res_core.pop("diagnostic_bits")
                    diagnostics = {"anomaly_ts": anomalies[:, 0], "standardized_anomaly_ts": anomalies[:, 1]}
                    for bit, name in enumerate(
                        ("valid_ts", "exceedance_high_ts", "exceedance_low_ts", "event_high_ts", "event_low_ts")
                    ):
                        diagnostics[name] = (bits >> bit) & 1
                    del anomalies, bits
                sink_kwargs = {
                    "diagnostics": diagnostics,
                    "raw_events": res_core.pop("events"),
                    "tile_summary": res_core.pop("tile_summary", None),
                    "clim": res_core.pop("clim", None),
                    "thresh_high": res_core.pop("thresh_high", None),
                    "thresh_low": res_core.pop("thresh_low", None),
                    "n_valid": res_core.pop("n_valid", None),
                    "intensity_ts": res_core.pop("intensity_ts", None),
                    "intensity_high_ts": res_core.pop("intensity_high_ts", None),
                    "intensity_low_ts": res_core.pop("intensity_low_ts", None),
                    "daily_category_ts": res_core.pop("daily_category_ts", None),
                    "event_category_ts": res_core.pop("event_category_ts", None),
                    "trend": res_core.pop("trend", None),
                }
                del diagnostics
            del res_core

            if executor is not None:
                # Wait for the previous in-flight write before submitting the next so at most
                # one write future (and its tile arrays) is live at a time.
                _drain_pending()
                pending = executor.submit(
                    _run_tile_write, tile, active_local, cal_det, sink, clim_writer, sink_kwargs
                )
            else:
                tw0 = time_mod.perf_counter()
                _run_tile_write(tile, active_local, cal_det, sink, clim_writer, sink_kwargs)
                write_sec += time_mod.perf_counter() - tw0

            del sink_kwargs, active_local
            now = time_mod.perf_counter()
            if tile_i == 1 or tile_i == n_tiles or (now - last_log_t) >= 1.0:
                elapsed_loop = now - t_loop_start
                eta = (elapsed_loop / tile_i) * (n_tiles - tile_i) if tile_i < n_tiles else 0.0
                emit(
                    f"[marine_extremes] tile {tile_i}/{n_tiles} ({100.0 * tile_i / n_tiles:.1f}%) "
                    f"elapsed={now - t_total_start:.2f}s eta={eta:.2f}s "
                    f"io={io_sec:.2f}s prep={prep_sec:.2f}s compute={compute_sec:.2f}s write={write_sec:.2f}s"
                )
                last_log_t = now
        _drain_pending()
    finally:
        if executor is not None:
            executor.shutdown(wait=True)
        if pending is not None:
            try:
                _drain_pending()
            except Exception:
                pass

    if crossed_steps > 0:
        metadata["crossed_threshold_steps"] = crossed_steps
        warnings.warn(
            f"Suppressed exceedance on {crossed_steps} pixel-step(s) where thresh_high < thresh_low.",
            UserWarning,
            stacklevel=3,
        )
    if degenerate_steps > 0:
        metadata["degenerate_threshold_steps"] = degenerate_steps

    return io_sec, prep_sec, compute_sec, write_sec
