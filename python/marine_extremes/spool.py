"""Temporary and persistent input strips and reusable SpoolHandle."""

from __future__ import annotations

import copy
import json
import math
import os
import shutil
import tempfile
import time as time_mod
import weakref
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import xarray as xr

from marine_extremes import _core, runtime
from marine_extremes.runtime import _FALLOCATE_SAFE_FS, check_spool_disk_space
from marine_extremes.spool_cache import cache_path, read_manifest
from marine_extremes.streaming import (
    OpenedInput,
    SpatialTile,
    _compute_time_batch_steps,
    _full_spatial_tile,
    _load_tile_2d,
    iter_shard_tiles,
)

__all__ = [
    "SpoolHandle",
    "TileSpoolStore",
    "check_spool_disk_space",
]

# Cap cached sub-tile strip memory so large pre-built strips stream via Rust instead of spiking RSS.
_MAX_CACHED_STRIP_BYTES = 256 * 1024 * 1024


class TileSpoolStore:
    """Temporary uncompressed per-tile binary spool written once in sequential time batches."""

    def __init__(
        self,
        opened: OpenedInput,
        tiles: Sequence[SpatialTile],
        tile_dtype: np.dtype,
        mem_bytes: int,
        spool_root: Path,
        *,
        progress_cb: Callable[[str], None] | None = None,
        cache_key: Callable[[], dict] | None = None,
    ) -> None:
        # shortcut: spools full 0..n_time so slice indices (det_slice/clim_slice/fit_mask) stay unchanged
        self._dtype = np.dtype(tile_dtype)
        self._n_time = int(opened.da.sizes[opened.time_dim])
        self._tile_paths: dict[int, tuple[Path, int]] = {}
        self._strips: list[tuple[int, int, Path]] = []
        # Retain at most one partially consumed strip across consecutive sub-tiles to prevent read amplification.
        self._cached_strip: tuple[Path, tuple[int, int, int] | None, np.ndarray] | None = None
        self._dir: Path | None = None
        self.cache_path: Path | None = None
        self.cache_hit = False
        if not tiles:
            return
        if cache_key is not None:
            key = cache_key()
            self.cache_path = cache_path(spool_root, key)
            start, stop = tiles[0].flat_start, tiles[-1].flat_end
            stride = self._n_time * self._dtype.itemsize
            if self.cache_path.exists():
                self._attach_cache(key, start, stop, stride)
                self.cache_hit = True
                if progress_cb:
                    progress_cb(f"[marine_extremes] cache hit {self.cache_path}")
                return
            # Future consumers can use smaller tiles. Bound each persistent strip so
            # a partial strip can be reused across consecutive reads without rereading it.
            cap = max(1, _MAX_CACHED_STRIP_BYTES // stride)
            if any(t.n_pixels > cap for t in tiles):
                tiles = list(iter_shard_tiles(opened.spatial_dims, opened.spatial_shape, cap, start, stop))
            ok, required, free = check_spool_disk_space(spool_root, (stop - start) * stride)
            if not ok:
                raise OSError(f"Insufficient free disk space for cache_dir: need {required} bytes, have {free}")
        spool_root.mkdir(parents=True, exist_ok=True)
        self._dir = Path(tempfile.mkdtemp(prefix=".mx_spool_", dir=str(spool_root)))
        writer: Any = None
        try:
            total_pixels = int(math.prod(opened.spatial_shape)) if opened.spatial_shape else 1
            spooled_pixels = sum(t.n_pixels for t in tiles)
            full_tile = _full_spatial_tile(opened)
            batch_budget = min(2 * 1024**3, max(8 * 1024**2, int(mem_bytes * 0.25)))
            batch_steps = _compute_time_batch_steps(
                total_pixels,
                self._n_time,
                np.dtype(opened.da.dtype).itemsize,
                self._dtype.itemsize,
                batch_budget,
                time_first=True,
            )

            keep_open = len(tiles) <= runtime._max_open_spool_handles()
            # Gate fallocate(2) & posix_fadvise on local filesystems with native fallocate to avoid NFS/FUSE stalls.
            can_fallocate = hasattr(os, "posix_fallocate") and (
                runtime.filesystem_type_for_path(spool_root) in _FALLOCATE_SAFE_FS
            )
            # Bound aggregate write buffers across open strip handles to <= mem_bytes / 16 (64 KiB..4 MiB each).
            buf_bytes = min(4 * 1024**2, max(64 * 1024, (mem_bytes // 16) // max(1, len(tiles))))
            strip_paths: list[str] = []
            strip_bounds: list[tuple[int, int]] = []
            for idx, tile in enumerate(tiles):
                p = self._dir / f"tile_{idx:05d}.bin"
                self._tile_paths[tile.flat_start] = (p, tile.n_pixels)
                self._strips.append((tile.flat_start, tile.flat_end, p))
                strip_paths.append(str(p))
                strip_bounds.append((tile.flat_start, tile.flat_end))

            total_bytes = spooled_pixels * self._n_time * self._dtype.itemsize
            t_start = time_mod.perf_counter()
            last_log = t_start
            writer = _core.SpoolWriter(
                strip_paths,
                strip_bounds,
                self._n_time,
                self._dtype.itemsize,
                preallocate=can_fallocate,
                # Spools are read back immediately. Let Linux reclaim these
                # pages on demand. Only advise eviction above two thirds of the auto budget.
                advise_dontneed=can_fallocate and total_bytes > runtime.parse_memory_limit("auto") * 2 // 3,
                keep_open=keep_open,
                buf_bytes=buf_bytes,
            )
            for t0 in range(0, self._n_time, batch_steps):
                t1 = min(self._n_time, t0 + batch_steps)
                batch_t_px = _load_tile_2d(
                    opened.da, full_tile, opened.time_dim, slice(t0, t1), self._dtype, opened.mask,
                    time_first=True, region_mask=opened.region_mask,
                )
                writer.submit_batch(batch_t_px)
                del batch_t_px
                if progress_cb is not None:
                    now = time_mod.perf_counter()
                    if t0 == 0 or t1 == self._n_time or (now - last_log) >= 5.0:
                        elapsed = max(now - t_start, 1e-6)
                        written_b = spooled_pixels * t1 * self._dtype.itemsize
                        frac = t1 / max(1, self._n_time)
                        eta = (elapsed / frac) * (1.0 - frac) if t1 < self._n_time else 0.0
                        progress_cb(
                            f"[marine_extremes] spool {t1}/{self._n_time} ({100.0 * frac:.1f}%) "
                            f"written={written_b / (1024**3):.2f}/{total_bytes / (1024**3):.2f} GiB "
                            f"rate={written_b / (1024**2) / elapsed:.1f} MiB/s eta={eta:.1f}s"
                        )
                        last_log = now

            writer.finish()
            writer = None
            if self.cache_path is not None and cache_key is not None:
                if key != cache_key():
                    raise ValueError("Spool source changed during cache construction")
                doc = {"key": key, "ends": [end for _, end, _ in self._strips]}
                (self._dir / "manifest.json").write_text(json.dumps(doc))
                read_manifest(self._dir, key, start, stop, stride)
                try:
                    self._dir.rename(self.cache_path)
                    self._dir = None
                except OSError:
                    # A concurrent writer may have published its complete directory first.
                    if not self.cache_path.is_dir():
                        raise
                    self.close()
                    self.cache_hit = True
                self._attach_cache(key, start, stop, stride)
                if progress_cb:
                    progress_cb(f"[marine_extremes] cache ready {self.cache_path}")
        except BaseException:
            # Deterministically join the writer thread and close all strip fds before rmtree (Windows lock safety).
            try:
                if writer is not None:
                    try:
                        writer.close()
                    except Exception:
                        pass
                    writer = None
            finally:
                self.close()
            raise

    def _attach_cache(self, key: dict, start: int, stop: int, stride: int) -> None:
        assert self.cache_path is not None
        self._strips = read_manifest(self.cache_path, key, start, stop, stride)
        self._tile_paths = {lo: (path, hi - lo) for lo, hi, path in self._strips}

    def spatial_view(self, start: int, stop: int) -> TileSpoolStore:
        """Rebase a full cache for a shard, preserving on-disk widths even at split strips."""
        assert self.cache_path is not None and self._dir is None
        view = copy.copy(self)
        view._cached_strip = None
        view._strips = [(lo - start, hi - start, p) for lo, hi, p in self._strips if lo < stop and hi > start]
        view._tile_paths = {lo: (p, hi - lo) for lo, hi, p in view._strips}
        return view

    def _time_slice_len(self, time_slice: slice | np.ndarray | None) -> int:
        if time_slice is None:
            return self._n_time
        if isinstance(time_slice, slice):
            start, stop, step = time_slice.indices(self._n_time)
            return len(range(start, stop, step))
        arr = np.asarray(time_slice)
        return int(np.count_nonzero(arr)) if arr.dtype == np.bool_ else int(arr.size)

    def _read_strip(
        self,
        path: Path,
        n_pix: int,
        time_slice: slice | np.ndarray | None,
    ) -> np.ndarray:
        item = self._dtype.itemsize
        if time_slice is None:
            return np.fromfile(path, dtype=self._dtype).reshape(self._n_time, n_pix)
        if isinstance(time_slice, slice):
            start, stop, step = time_slice.indices(self._n_time)
            if step == 1:
                count_t = max(0, stop - start)
                with open(path, "rb") as fh:
                    fh.seek(start * n_pix * item)
                    return np.fromfile(fh, dtype=self._dtype, count=count_t * n_pix).reshape(count_t, n_pix)
            return np.fromfile(path, dtype=self._dtype).reshape(self._n_time, n_pix)[time_slice]
        return np.fromfile(path, dtype=self._dtype).reshape(self._n_time, n_pix)[time_slice]

    def read_tile(
        self,
        tile: SpatialTile,
        time_slice: slice | np.ndarray | None,
        *,
        dtype: np.dtype | type,
    ) -> np.ndarray:
        out_dtype = np.dtype(dtype)
        use_rust = out_dtype == self._dtype and out_dtype in (np.dtype(np.float32), np.dtype(np.float64))
        t_bounds: tuple[int, int] | None = None
        if time_slice is None:
            t_bounds = (0, self._n_time)
        elif isinstance(time_slice, slice):
            start, stop, step = time_slice.indices(self._n_time)
            if step == 1:
                t_bounds = (start, max(start, stop))

        entry = self._tile_paths.get(tile.flat_start)
        if entry is not None and entry[1] == tile.n_pixels:
            if use_rust and t_bounds is not None:
                out = np.empty((tile.n_pixels, t_bounds[1] - t_bounds[0]), dtype=out_dtype)
                _core.read_spool_strip_into(
                    str(entry[0]),
                    self._n_time,
                    entry[1],
                    out,
                    0,
                    0,
                    tile.n_pixels,
                    t_bounds[0],
                    t_bounds[1],
                )
                return out
            raw = self._read_strip(entry[0], entry[1], time_slice)
            if use_rust and raw.flags.c_contiguous:
                out = np.empty((tile.n_pixels, raw.shape[0]), dtype=out_dtype)
                _core.transpose_into(raw, out, 0, 0, tile.n_pixels)
                return out
            return np.ascontiguousarray(raw.T, dtype=out_dtype)
        # Preallocate (n_pixels, n_t) once and stream full strips via Rust read+transpose (zero full-strip buffer)
        # while retaining at most one partially consumed strip for consecutive sub-tiles when it fits.
        n_t = self._time_slice_len(time_slice)
        out = np.empty((tile.n_pixels, n_t), dtype=out_dtype)
        slice_key: tuple[int, int, int] | None | bool = (
            None if time_slice is None else (time_slice.indices(self._n_time) if isinstance(time_slice, slice) else False)
        )
        covered = tile.flat_start
        for s_start, s_end, path in self._strips:
            if s_end <= tile.flat_start:
                continue
            if s_start >= tile.flat_end:
                break
            lo = max(tile.flat_start, s_start)
            hi = min(tile.flat_end, s_end)
            if lo != covered:
                raise KeyError(f"Spool gap covering [{tile.flat_start}, {tile.flat_end}) at pixel {covered}")
            strip_width = s_end - s_start
            strip_bytes = strip_width * n_t * self._dtype.itemsize
            is_cached = (
                slice_key is not False
                and self._cached_strip is not None
                and self._cached_strip[0] == path
                and self._cached_strip[1] == slice_key
            )
            if (
                not is_cached
                and use_rust
                and t_bounds is not None
                and ((lo == s_start and hi == s_end) or strip_bytes > _MAX_CACHED_STRIP_BYTES)
            ):
                self._cached_strip = None
                _core.read_spool_strip_into(
                    str(path),
                    self._n_time,
                    strip_width,
                    out,
                    lo - tile.flat_start,
                    lo - s_start,
                    hi - s_start,
                    t_bounds[0],
                    t_bounds[1],
                )
                covered = hi
                continue
            if is_cached:
                assert self._cached_strip is not None
                strip = self._cached_strip[2]
            else:
                self._cached_strip = None
                strip = self._read_strip(path, strip_width, time_slice)
            if use_rust and strip.flags.c_contiguous:
                _core.transpose_into(strip, out, lo - tile.flat_start, lo - s_start, hi - s_start)
            else:
                out[lo - tile.flat_start : hi - tile.flat_start, :] = strip[:, lo - s_start : hi - s_start].T
            if slice_key is not False and hi < s_end and strip.nbytes <= _MAX_CACHED_STRIP_BYTES:
                self._cached_strip = (path, slice_key, strip)
            else:
                self._cached_strip = None
            del strip
            covered = hi
        if covered != tile.flat_end:
            raise KeyError(f"Spool tile missing for flat_range=[{tile.flat_start}, {tile.flat_end})")
        return out

    def release_tile(self, flat_start: int) -> None:
        """Delete a finished tile's spool file immediately to reclaim disk space."""
        if self.cache_path is not None:
            return
        entry = self._tile_paths.pop(flat_start, None)
        if entry is not None:
            if self._cached_strip is not None and self._cached_strip[0] == entry[0]:
                self._cached_strip = None
            self._strips = [s for s in self._strips if s[0] != flat_start]
            try:
                entry[0].unlink(missing_ok=True)
            except OSError:
                pass

    def close(self) -> None:
        self._cached_strip = None
        self._tile_paths.clear()
        self._strips.clear()
        if self._dir is not None:
            shutil.rmtree(self._dir, ignore_errors=True)
            self._dir = None


class SpoolHandle:
    """Reusable masked transpose-spool handle passed as ``data`` across multiple ``detect`` calls."""

    def __init__(
        self,
        *,
        da_meta: xr.DataArray,
        time_dim: str,
        spatial_dims: tuple[str, ...],
        spatial_shape: tuple[int, ...],
        spatial_coords: dict[str, np.ndarray],
        tile_dtype: np.dtype,
        spool: TileSpoolStore,
        n_bytes: int,
        preread_sec: float,
        input_hash: str,
        source_dtype: np.dtype,
        source_paths: Sequence[Path] = (),
        shard_bounds: Any | None = None,
        full_spatial_coords: dict[str, np.ndarray] | None = None,
        spatial_selection: np.ndarray | None = None,
    ) -> None:
        self.da = da_meta
        self.time_dim = time_dim
        self.spatial_dims = spatial_dims
        self.spatial_shape = spatial_shape
        self.spatial_coords = spatial_coords
        self.tile_dtype = np.dtype(tile_dtype)
        self.spool: TileSpoolStore | None = spool
        self.cache_hit = spool.cache_hit
        self.cache_path = spool.cache_path
        self.n_bytes = int(n_bytes)
        self.preread_sec = float(preread_sec)
        self.input_hash = input_hash
        self.source_dtype = source_dtype
        self.source_paths: tuple[Path, ...] = tuple(Path(p) for p in source_paths)
        self.shard_bounds: Any | None = shard_bounds
        self.spatial_selection = spatial_selection
        self.full_spatial_coords: dict[str, np.ndarray] | None = (
            {k: np.asarray(v) for k, v in full_spatial_coords.items()} if full_spatial_coords is not None else None
        )
        self._finalizer = weakref.finalize(self, spool.close)

    @property
    def closed(self) -> bool:
        return self.spool is None

    def as_opened(self) -> OpenedInput:
        if self.spool is None:
            raise RuntimeError("SpoolHandle has already been closed.")
        return OpenedInput(
            da=self.da,
            time_dim=self.time_dim,
            spatial_dims=self.spatial_dims,
            spatial_shape=self.spatial_shape,
            spatial_coords=dict(self.spatial_coords),
            closers=[],
            mask=None,
            spool=self.spool,
            owns_spool=False,
            region_mask=self.spatial_selection,
        )

    def close(self) -> None:
        if self.spool is not None:
            self.spool = None
            self._finalizer()

    def __enter__(self) -> SpoolHandle:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def __repr__(self) -> str:
        state = "closed" if self.closed else "open"
        return (
            f"SpoolHandle(shape={self.da.shape}, dtype={self.tile_dtype}, "
            f"size_mib={self.n_bytes / (1024**2):.1f}, state={state})"
        )
