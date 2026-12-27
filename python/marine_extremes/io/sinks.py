"""Unified tile output sinks (in-memory and single-file) and buffered grid writer base."""

from __future__ import annotations

import dataclasses
import math
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import xarray as xr

from marine_extremes import geography
from marine_extremes.calendar import CalendarInfo
from marine_extremes.catalog import (
    EventCatalog,
    EventSummaryAccumulator,
    build_arrow_table_from_core,
    empty_event_table,
    is_str_dtype,
    spatial_event_columns,
)
from marine_extremes.io.common import (
    CATEGORY_MISSING,
    DIAGNOSTIC_NAMES,
    TREND_VAR_KEYS,
    TREND_VAR_NAMES,
    OutFormat,
    OutputSpec,
    _FileWriter,
    _fmt_bytes,
    _is_identity_local,
    _staging_path,
    grid_var_attrs,
)
from marine_extremes.io.tabular import _CsvAdapter, _CsvEntriesWriter, _TabularWriter
from marine_extremes.io.zarr import _ZarrRegionWriter
from marine_extremes.result import DetectResult
from marine_extremes.streaming import SpatialTile


class _BufferedGridWriter:
    """Shared in-memory grid/event buffer for archive-style formats (MAT v7.3 detectc cell & NPZ)."""

    writes_grids: bool = True

    def __init__(self, path: Path, spec: OutputSpec, *, mem_bytes: int | None = None) -> None:
        self.path = path
        self.spec = spec
        self._mem_bytes = mem_bytes
        self._schema: pa.Schema | None = None
        self._event_tables: list[pa.Table] = []
        self._event_bytes: int = 0
        self._grids: dict[str, np.ndarray] = {}

        var_specs = spec.grid_var_specs()
        self._grid_bytes = sum(int(math.prod(shape)) * np.dtype(dt).itemsize for _, _, shape, dt, _ in var_specs)
        if mem_bytes is not None and self._grid_bytes > mem_bytes:
            raise MemoryError(
                f"Buffered output format ({path.suffix or 'archive'}) requires ~{_fmt_bytes(self._grid_bytes)} "
                f"in RAM for gridded outputs, exceeding memory_limit ({_fmt_bytes(mem_bytes)}). "
                "Use streaming '.nc', '.zarr', '.parquet', or mat_layout='v73' (or disable return_intensity_ts / raise memory_limit)."
            )

        path.parent.mkdir(parents=True, exist_ok=True)
        self._grids = {
            name: np.full(shape, fill, dtype=dt) for name, _, shape, dt, fill in var_specs
        }

    def write_grid_tile(self, name: str, tile: SpatialTile, data: np.ndarray, extra_ndims: int) -> None:
        buf = self._grids[name]
        if self.spec.spatial_dims:
            idx = tuple(tile.isel_dict[d] for d in self.spec.spatial_dims) + (slice(None),) * extra_ndims
            buf[idx] = data
        elif extra_ndims == 0:
            buf[()] = np.asarray(data).reshape(())
        else:
            buf[...] = data

    def write_empty_tile(self, tile: SpatialTile) -> None:
        return  # Buffers are pre-filled with NaN / CATEGORY_MISSING

    def write_events_table(self, tbl: pa.Table) -> None:
        if self._schema is None:
            self._schema = tbl.schema
        if self.spec.write_events and tbl.num_rows > 0:
            self._event_bytes += int(tbl.nbytes)
            if self._mem_bytes is not None and (self._grid_bytes + self._event_bytes) > self._mem_bytes:
                self.close()
                raise MemoryError(
                    f"Buffered output format ({self.path.suffix or 'archive'}) exceeded memory_limit "
                    f"({_fmt_bytes(self._mem_bytes)}) while buffering grids + events "
                    f"(~{_fmt_bytes(self._grid_bytes + self._event_bytes)}). "
                    "Use streaming '.nc', '.zarr', '.parquet', or mat_layout='v73'."
                )
            self._event_tables.append(tbl)

    def _concat_events(self, empty_schema: pa.Schema | None) -> pa.Table:
        schema = self._schema or empty_schema
        assert schema is not None
        out = pa.concat_tables(self._event_tables) if self._event_tables else schema.empty_table()
        self._event_tables.clear()
        self._event_bytes = 0
        return out

    def close(self) -> None:
        self._grids.clear()
        self._event_tables.clear()
        self._event_bytes = 0


# ============================================================================
# ResultSink seam: unified tile output consumer (in-memory vs single-file)
# ============================================================================


class _BaseResultSink:
    """Shared tile-ingestion base accumulating global CSR grid_offsets across spatial tiles."""
    writes_grids: bool = True

    def __init__(self, spec: OutputSpec) -> None:
        self.spec = spec
        self._coord_roles = geography.unpack_coord_roles(spec.attrs.get(geography.COORD_ROLES_ATTR))
        self._offsets = np.zeros(spec.total_pixels + 1, dtype=np.int64)
        self._running_events = 0
        self._last_flat_end = 0
        self._empty_schema: pa.Schema | None = None
        self._summary_acc = EventSummaryAccumulator()

    def _finalize_offsets(self) -> None:
        if self._last_flat_end < self.spec.total_pixels:
            self._offsets[self._last_flat_end + 1 :] = self._running_events

    def _build_summary(self) -> dict[str, Any]:
        self._finalize_offsets()
        return self._summary_acc.finalize(self._offsets, self.spec.spatial_dims, self.spec.spatial_shape)

    def record_tile(
        self,
        tile: SpatialTile,
        active_local: np.ndarray,
        cal_det: CalendarInfo,
        *,
        raw_events: dict[str, np.ndarray] | None = None,
        tile_summary: dict[str, Any] | None = None,
        clim: np.ndarray | None = None,
        thresh_high: np.ndarray | None = None,
        thresh_low: np.ndarray | None = None,
        n_valid: np.ndarray | None = None,
        intensity_ts: np.ndarray | None = None,
        intensity_high_ts: np.ndarray | None = None,
        intensity_low_ts: np.ndarray | None = None,
        daily_category_ts: np.ndarray | None = None,
        event_category_ts: np.ndarray | None = None,
        diagnostics: dict[str, np.ndarray] | None = None,
        trend: np.ndarray | None = None,
    ) -> None:
        if active_local.size == 0:
            self._offsets[tile.flat_start : tile.flat_end + 1] = self._running_events
            self._last_flat_end = max(self._last_flat_end, tile.flat_end)
            self._on_empty_tile(tile)
            return

        assert raw_events is not None
        tile_offsets = raw_events["grid_offsets"]
        self._offsets[tile.flat_start : tile.flat_end + 1] = tile_offsets + self._running_events
        self._running_events += int(tile_offsets[-1])
        self._last_flat_end = max(self._last_flat_end, tile.flat_end)
        assert tile_summary is not None
        self._summary_acc.update_from_rust_summary(
            tile_summary,
            raw_events=raw_events,
            cal_det=cal_det,
            float_dtype=self.spec.events_dtype,
        )

        ev_shape = self.spec.event_spatial_shape if self.spec.event_spatial_shape is not None else self.spec.spatial_shape
        ev_coords = self.spec.event_spatial_coords if self.spec.event_spatial_coords is not None else self.spec.spatial_coords
        tile_tbl = build_arrow_table_from_core(
            raw_events,
            cal_det,
            self.spec.spatial_dims,
            ev_shape,
            ev_coords,
            coord_roles=self._coord_roles,
            pixel_offset_base=self.spec.event_pixel_base + tile.flat_start,
            float_dtype=self.spec.events_dtype,
        )
        if self._empty_schema is None:
            self._empty_schema = tile_tbl.schema
        self._on_events(tile_tbl)
        self._on_grids(
            tile,
            active_local,
            clim=clim,
            thresh_high=thresh_high,
            thresh_low=thresh_low,
            n_valid=n_valid,
            intensity_ts=intensity_ts,
            intensity_high_ts=intensity_high_ts,
            intensity_low_ts=intensity_low_ts,
            daily_category_ts=daily_category_ts,
            event_category_ts=event_category_ts,
            **(diagnostics or {}),
            trend=trend,
        )

    def _resolve_empty_schema(self, cal_det: CalendarInfo) -> pa.Schema:
        if self._empty_schema is not None:
            return self._empty_schema
        ev_shape = self.spec.event_spatial_shape if self.spec.event_spatial_shape is not None else self.spec.spatial_shape
        ev_coords = self.spec.event_spatial_coords if self.spec.event_spatial_coords is not None else self.spec.spatial_coords
        return empty_event_table(
            cal_det,
            self.spec.spatial_dims,
            ev_shape,
            ev_coords,
            float_dtype=self.spec.events_dtype,
        ).schema

    def _on_empty_tile(self, tile: SpatialTile) -> None: ...
    def _on_events(self, tbl: pa.Table) -> None: ...
    def _on_grids(self, tile: SpatialTile, active_local: np.ndarray, **arrays: np.ndarray | None) -> None: ...
    def finalize(self, cal_det: CalendarInfo) -> DetectResult: ...
    def close(self) -> None: ...


class InMemoryResultSink(_BaseResultSink):
    """In-memory ResultSink adapter owning flat grid buffers and xarray DetectResult assembly."""

    writes_grids: bool = True

    def __init__(self, spec: OutputSpec) -> None:
        super().__init__(spec)
        n_pix = spec.total_pixels
        n_det = int(spec.det_time.shape[0])
        c_shape = (
            (n_pix, int(spec.moving_years.shape[0]), spec.year_len)
            if spec.moving_years is not None
            else (n_pix, spec.year_len)
        )
        self._events: list[pa.Table] = []
        self._clim = np.full(c_shape, np.nan, dtype=spec.clim_dtype) if spec.write_clim else None
        self._hi = np.full(c_shape, np.nan, dtype=spec.clim_dtype) if spec.write_thresh_high else None
        self._lo = np.full(c_shape, np.nan, dtype=spec.clim_dtype) if spec.write_thresh_low else None
        self._n_valid = np.zeros(c_shape, dtype=np.int32) if spec.write_n_valid else None
        self._int = np.full((n_pix, n_det), np.nan, dtype=spec.intensity_dtype) if spec.write_intensity_ts else None
        self._int_hi = np.full((n_pix, n_det), np.nan, dtype=spec.intensity_dtype) if spec.write_intensity_high_ts else None
        self._int_lo = np.full((n_pix, n_det), np.nan, dtype=spec.intensity_dtype) if spec.write_intensity_low_ts else None
        self._dcat = np.full((n_pix, n_det), CATEGORY_MISSING, dtype=np.int8) if spec.write_daily_category_ts else None
        self._ecat = np.full((n_pix, n_det), CATEGORY_MISSING, dtype=np.int8) if spec.write_event_category_ts else None
        self._diagnostics = {
            name: np.full((n_pix, n_det), np.nan if i < 2 else 0, dtype=spec.intensity_dtype if i < 2 else np.int8)
            for i, name in enumerate(DIAGNOSTIC_NAMES) if name in spec.diagnostic_names
        }
        self._trend = np.full((n_pix, 3), np.nan, dtype=np.float64) if spec.write_trend else None

    def _on_empty_tile(self, tile: SpatialTile) -> None:
        return

    def _on_events(self, tbl: pa.Table) -> None:
        if tbl.num_rows > 0:
            self._events.append(tbl)

    def _on_grids(self, tile: SpatialTile, active_local: np.ndarray, **arrays: np.ndarray | None) -> None:
        act = active_local + tile.flat_start
        for name, buffer in self._diagnostics.items():
            buffer[act] = arrays[name]
        for buf, val in (
            (self._clim, arrays.get("clim")),
            (self._hi, arrays.get("thresh_high")),
            (self._lo, arrays.get("thresh_low")),
            (self._n_valid, arrays.get("n_valid")),
            (self._int, arrays.get("intensity_ts")),
            (self._int_hi, arrays.get("intensity_high_ts")),
            (self._int_lo, arrays.get("intensity_low_ts")),
            (self._dcat, arrays.get("daily_category_ts")),
            (self._ecat, arrays.get("event_category_ts")),
            (self._trend, arrays.get("trend")),
        ):
            if buf is not None and val is not None:
                buf[act] = val

    def finalize(self, cal_det: CalendarInfo) -> DetectResult:
        spec = self.spec
        schema = self._resolve_empty_schema(cal_det)
        full_table = pa.concat_tables(self._events) if self._events else schema.empty_table()
        catalog = EventCatalog(
            full_table,
            self._offsets,
            spec.spatial_dims,
            spec.spatial_shape,
            spec.spatial_coords,
            calendar=spec.attrs.get("calendar"),
            date_resolution=spec.attrs.get("date_resolution"),
            coord_roles=self._coord_roles,
            cached_summary=self._build_summary(),
        )
        sp_coords: dict[str, Any] = {d: spec.spatial_coords[d] for d in spec.spatial_dims}
        doy_coord = np.arange(1, spec.year_len + 1, dtype=np.int32)
        clim_coords = (
            {**sp_coords, "year": spec.moving_years, "doy": doy_coord}
            if spec.moving_years is not None
            else {**sp_coords, "doy": doy_coord}
        )
        ts_coords = {**sp_coords, spec.time_dim: spec.det_time}
        units_str = str(spec.attrs.get("units", "")).strip()

        def _da(buf: np.ndarray | None, name: str, dims: tuple[str, ...], shape: tuple[int, ...], coords: dict[str, Any]) -> xr.DataArray | None:
            return xr.DataArray(buf.reshape(shape), dims=dims, coords=coords, name=name, attrs=grid_var_attrs(name, units_str)) if buf is not None else None

        trend_ds = None
        if self._trend is not None:
            trend_ds = xr.Dataset(
                {
                    short: (spec.spatial_dims, self._trend[:, i].reshape(spec.spatial_shape), grid_var_attrs(full_name, units_str))
                    for i, (short, full_name) in enumerate(TREND_VAR_KEYS)
                },
                coords=sp_coords,
            )

        return DetectResult(
            events=catalog,
            clim=_da(self._clim, "clim", spec.clim_dims, spec.clim_shape, clim_coords),
            thresh_high=_da(self._hi, "thresh_high", spec.clim_dims, spec.clim_shape, clim_coords),
            thresh_low=_da(self._lo, "thresh_low", spec.clim_dims, spec.clim_shape, clim_coords),
            n_valid=_da(self._n_valid, "n_valid", spec.clim_dims, spec.clim_shape, clim_coords),
            intensity_ts=_da(self._int, "intensity_ts", spec.ts_dims, spec.ts_shape, ts_coords),
            intensity_high_ts=_da(self._int_hi, "intensity_high_ts", spec.ts_dims, spec.ts_shape, ts_coords),
            intensity_low_ts=_da(self._int_lo, "intensity_low_ts", spec.ts_dims, spec.ts_shape, ts_coords),
            daily_category_ts=_da(self._dcat, "daily_category_ts", spec.ts_dims, spec.ts_shape, ts_coords),
            event_category_ts=_da(self._ecat, "event_category_ts", spec.ts_dims, spec.ts_shape, ts_coords),
            **{name: _da(buf, name, spec.ts_dims, spec.ts_shape, ts_coords) for name, buf in self._diagnostics.items()},
            trend=trend_ds,
            metadata=dict(spec.attrs),
        )

    def close(self) -> None:
        return


class FileResultSink(_BaseResultSink):
    """Single-file ResultSink adapter delegating to a format writer with atomic staging."""

    def __init__(self, path: Path, fmt: OutFormat, spec: OutputSpec, *, mem_bytes: int | None = None) -> None:
        super().__init__(spec)
        self.path = path
        self.fmt = fmt
        self._mem_bytes = mem_bytes
        self._staged_path = _staging_path(path, self) if spec.defer_publish else None
        writer_path = self._staged_path or path
        writer_spec = dataclasses.replace(spec, defer_publish=False)
        from marine_extremes.io import open_file_writer

        self._writer: _FileWriter | None = open_file_writer(writer_path, fmt, writer_spec, mem_bytes=mem_bytes)
        self.writes_grids = self._writer.writes_grids

    def _on_empty_tile(self, tile: SpatialTile) -> None:
        if self._writer is not None and self.writes_grids:
            self._writer.write_empty_tile(tile)

    def _on_events(self, tbl: pa.Table) -> None:
        assert self._writer is not None
        self._writer.write_events_table(tbl)

    def _on_grids(self, tile: SpatialTile, active_local: np.ndarray, **arrays: np.ndarray | None) -> None:
        if self._writer is None or not self.writes_grids:
            return
        spec = self.spec
        clim_extra_shape = (
            (int(spec.moving_years.shape[0]), spec.year_len) if spec.moving_years is not None else (spec.year_len,)
        )

        n_pixels = tile.n_pixels
        identity_active = _is_identity_local(active_local, n_pixels)

        def _scatter_write(name: str, val: np.ndarray | None, enabled: bool, extra_shape: tuple[int, ...], dtype: Any, fill: Any) -> None:
            if not enabled or val is None:
                return
            target_dt = np.dtype(dtype)
            vals = np.asarray(val)
            if vals.dtype != target_dt:
                vals = vals.astype(target_dt, copy=False)
            if identity_active and vals.shape[0] == n_pixels:
                assert self._writer is not None
                self._writer.write_grid_tile(name, tile, vals.reshape((*tile.tile_shape, *extra_shape)), len(extra_shape))
                return
            full = np.full((n_pixels, *extra_shape), fill, dtype=target_dt)
            full[active_local] = vals
            assert self._writer is not None
            self._writer.write_grid_tile(name, tile, full.reshape((*tile.tile_shape, *extra_shape)), len(extra_shape))
            del full

        _scatter_write("clim", arrays.pop("clim", None), spec.write_clim, clim_extra_shape, spec.clim_dtype, np.nan)
        _scatter_write("thresh_high", arrays.pop("thresh_high", None), spec.write_thresh_high, clim_extra_shape, spec.clim_dtype, np.nan)
        _scatter_write("thresh_low", arrays.pop("thresh_low", None), spec.write_thresh_low, clim_extra_shape, spec.clim_dtype, np.nan)
        _scatter_write("n_valid", arrays.pop("n_valid", None), spec.write_n_valid, clim_extra_shape, np.int32, np.int32(0))
        n_det = int(spec.det_time.shape[0])
        _scatter_write("intensity_ts", arrays.pop("intensity_ts", None), spec.write_intensity_ts, (n_det,), spec.intensity_dtype, np.nan)
        _scatter_write("intensity_high_ts", arrays.pop("intensity_high_ts", None), spec.write_intensity_high_ts, (n_det,), spec.intensity_dtype, np.nan)
        _scatter_write("intensity_low_ts", arrays.pop("intensity_low_ts", None), spec.write_intensity_low_ts, (n_det,), spec.intensity_dtype, np.nan)
        _scatter_write("daily_category_ts", arrays.pop("daily_category_ts", None), spec.write_daily_category_ts, (n_det,), np.int8, CATEGORY_MISSING)
        _scatter_write("event_category_ts", arrays.pop("event_category_ts", None), spec.write_event_category_ts, (n_det,), np.int8, CATEGORY_MISSING)
        for i, name in enumerate(DIAGNOSTIC_NAMES):
            _scatter_write(name, arrays.pop(name, None), name in spec.diagnostic_names, (n_det,), spec.intensity_dtype if i < 2 else np.int8, np.nan if i < 2 else np.int8(0))
        trend_arr = arrays.pop("trend", None)
        if spec.write_trend and trend_arr is not None:
            for ci, tname in enumerate(TREND_VAR_NAMES):
                _scatter_write(tname, trend_arr[:, ci], True, (), np.float64, np.nan)

    def finalize(self, cal_det: CalendarInfo) -> DetectResult:
        assert self._writer is not None
        schema = self._resolve_empty_schema(cal_det)
        cached_summary = self._build_summary()
        canonical_tbl: pa.Table | None = None
        is_zarr_region = isinstance(self._writer, _ZarrRegionWriter)
        try:
            if (isinstance(self._writer, _TabularWriter) and self.fmt == "parquet") or is_zarr_region:
                self._writer.finalize(schema, self._offsets, summary=cached_summary)
                self._offsets = np.empty(0, dtype=np.int64)
            else:
                self._writer.finalize(schema, self._offsets)
            if isinstance(self._writer, _CsvEntriesWriter):
                canonical_tbl = self._writer.canonical_table
        finally:
            self.close()
        read_path = self._staged_path or self.path
        if is_zarr_region:
            # Internal finalization verifies only this worker's shard (avoids O(N^2) hashing across workers).
            res = DetectResult._open_zarr_shard(
                self.path, int(self.spec.attrs["shard_index"]), events_in_memory=False
            )
            try:
                if self.spec.zarr_region_events_path is not None and self.spec.zarr_region_events_path.exists():
                    ev_res = DetectResult.open(self.spec.zarr_region_events_path, events_in_memory=False)
                    res.events = ev_res.events
                    res._closers.extend(ev_res._closers)
                res.metadata = {k: v for k, v in self.spec.attrs.items() if k != "_geography"}
                if res.events is not None and res.events._cached_summary is None:
                    res.events._cached_summary = cached_summary
                return res
            except BaseException:
                res.close()
                raise
        if self.fmt == "csv_entries":
            cal = self.spec.attrs.get("calendar")
            dres = self.spec.attrs.get("date_resolution")
            tbl = canonical_tbl if canonical_tbl is not None else schema.empty_table()
            cat = EventCatalog(
                tbl,
                self._offsets,
                self.spec.spatial_dims,
                self.spec.spatial_shape,
                self.spec.spatial_coords,
                calendar=cal,
                date_resolution=dres,
                coord_roles=self._coord_roles,
                cached_summary=cached_summary,
            )
            return DetectResult(events=cat, metadata=dict(self.spec.attrs), out_path=self.path)
        if self.fmt == "csv":
            # CSV files do not embed full spatial metadata/empty cells; preserve the run's full grid here.
            cal = self.spec.attrs.get("calendar")
            dres = self.spec.attrs.get("date_resolution")
            mapping = spatial_event_columns(self.spec.spatial_dims)
            coord_dtypes = {
                mapping[name][0]: str if is_str_dtype(values.dtype) else values.dtype
                for name, values in self.spec.spatial_coords.items()
            }
            tbl_csv = _CsvAdapter.read_events(
                read_path,
                calendar=cal,
                date_resolution=dres,
                mem_bytes=self._mem_bytes,
                dtype=coord_dtypes,
                keep_default_na=str not in coord_dtypes.values(),
            )
            cat = EventCatalog(
                tbl_csv,
                self._offsets,
                self.spec.spatial_dims,
                self.spec.spatial_shape,
                self.spec.spatial_coords,
                calendar=cal,
                date_resolution=dres,
                coord_roles=self._coord_roles,
                cached_summary=cached_summary,
            )
            return DetectResult(events=cat, metadata=dict(self.spec.attrs), out_path=self.path)
        res = DetectResult.open(read_path, events_in_memory=False)
        res.out_path = self.path
        if res.events is not None:
            res.events.apply_persisted_metadata(roles=self._coord_roles)
        if res.events is not None and res.events._cached_summary is None:
            res.events._cached_summary = cached_summary
        return res

    def close(self) -> None:
        if self._writer is not None:
            try:
                self._writer.close()
            except Exception:
                pass
            self._writer = None


def create_result_sink(
    out_path: Path | None,
    resolved_fmt: OutFormat | None,
    spec: OutputSpec,
    *,
    mem_bytes: int | None = None,
) -> InMemoryResultSink | FileResultSink:
    """Create either the in-memory or single-file ResultSink adapter."""
    if out_path is not None:
        assert resolved_fmt is not None
        return FileResultSink(out_path, resolved_fmt, spec, mem_bytes=mem_bytes)
    return InMemoryResultSink(spec)
