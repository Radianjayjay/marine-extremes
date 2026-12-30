"""NetCDF4 format adapter (streaming grids + /events subgroup) and ClimSideWriter."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import xarray as xr

from marine_extremes import geography
from marine_extremes.calendar import encode_cf_time_for_storage
from marine_extremes.catalog import (
    DATE_EVENT_COLS,
    DiskEventStore,
    EventCatalog,
    MemoryEventStore,
    decode_event_column,
    is_str_dtype,
    spatial_event_columns,
    to_str_list,
)
from marine_extremes.io.common import (
    ALL_GRID_VAR_NAMES,
    CATEGORY_MISSING,
    DIAGNOSTIC_NAMES,
    TREND_VAR_NAMES,
    OutputSpec,
    _available_name,
    _cleanup_path,
    _common_meta_attrs,
    _compute_bounded_chunks,
    _encode_event_col_numpy,
    _is_identity_local,
    _StageLock,
    _staging_path,
    _str_to_s1_2d,
    grid_var_attrs,
    publish_staged_outputs,
)
from marine_extremes.streaming import SpatialTile


def _set_nc_attrs(ds: Any, attrs: dict[str, Any], *, skip_existing: bool = False) -> None:
    """Write metadata attributes onto a NetCDF4 Dataset, converting bool/complex values safely."""
    existing = set(ds.ncattrs()) if skip_existing else ()
    for k, v in attrs.items():
        if v is None or k in existing:
            continue
        ds.setncattr(
            k,
            int(v)
            if isinstance(v, bool)
            else (v if isinstance(v, (str, int, float)) else json.dumps(v, default=str)),
        )


def _netcdf_complevel() -> int:
    """Return the zlib compression level for NetCDF4 variables (default 1)."""
    raw = os.environ.get("MX_NETCDF_COMPLEVEL")
    if raw is None:
        return 1
    try:
        level = int(raw.strip())
    except (TypeError, ValueError):
        return 1
    return max(0, min(9, level))


def _netcdf_compress_kwargs() -> dict[str, Any]:
    level = _netcdf_complevel()
    return {"zlib": True, "complevel": level} if level > 0 else {}


def _write_nc_spatial_coords(
    ds: Any,
    spatial_dims: tuple[str, ...],
    spatial_shape: tuple[int, ...],
    spatial_coords: dict[str, np.ndarray],
) -> dict[str, int]:
    """Create NetCDF4 spatial dimensions and 1D/S1-string coordinate variables."""
    str_max_bytes: dict[str, int] = {}
    for d, n in zip(spatial_dims, spatial_shape, strict=False):
        ds.createDimension(d, int(n))
        cvals = np.asarray(spatial_coords[d])
        if is_str_dtype(cvals.dtype):
            strs = to_str_list(cvals.tolist())
            max_b = max(1, max((len(s.encode("utf-8")) for s in strs), default=1))
            str_max_bytes[d] = max_b
            sdim = f"{d}_strlen"
            ds.createDimension(sdim, max_b)
            v = ds.createVariable(d, "S1", (d, sdim))
            v._Encoding = "utf-8"
            v[:] = _str_to_s1_2d(strs, max_b)
        else:
            v = ds.createVariable(d, cvals.dtype, (d,))
            v[:] = cvals
    return str_max_bytes


class _NetCDFWriter:
    writes_grids: bool = True

    def __init__(self, path: Path, spec: OutputSpec) -> None:
        import netCDF4 as nc4

        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self.spec = spec
        self._tmp_path = _staging_path(path, self)
        self._stage_lock = _StageLock(self._tmp_path)
        self._finalized = False
        self._schema: pa.Schema | None = None
        self._ev_grp: Any = None
        self._ev_cursor: int = 0
        self._str_coord_max_bytes: dict[str, int] = {}
        self._ev_str_max_bytes: dict[str, int] = {}

        ds = nc4.Dataset(str(self._tmp_path), mode="w", format="NETCDF4")
        self._ds = ds
        try:
            _set_nc_attrs(ds, spec.attrs)
            _set_nc_attrs(ds, _common_meta_attrs(spec, "netcdf", include_coords=False))

            self._str_coord_max_bytes = _write_nc_spatial_coords(
                ds, spec.spatial_dims, spec.spatial_shape, spec.spatial_coords
            )

            if spec.has_clim:
                ds.createDimension("doy", int(spec.year_len))
                ds.createVariable("doy", "i4", ("doy",))[:] = np.arange(1, spec.year_len + 1, dtype=np.int32)
                if spec.moving_years is not None:
                    ds.createDimension("year", int(spec.moving_years.shape[0]))
                    ds.createVariable("year", "i4", ("year",))[:] = spec.moving_years.astype(np.int32)

            if spec.has_ts:
                ds.createDimension(spec.time_dim, int(spec.det_time.shape[0]))
                t_vals, t_units, t_cal = encode_cf_time_for_storage(spec.det_time)
                v_t = ds.createVariable(spec.time_dim, "i8" if t_vals.dtype == np.int64 else "f8", (spec.time_dim,))
                v_t.units = t_units
                v_t.calendar = t_cal
                v_t[:] = t_vals

            units_str = str(spec.attrs.get("units", "")).strip()
            for name, dims, shape, dt, fill in spec.grid_var_specs():
                chunks = _compute_bounded_chunks(shape, dt.itemsize, spatial_ndim=len(spec.spatial_dims)) if dims else None
                kw: dict[str, Any] = _netcdf_compress_kwargs() if dims else {}
                if chunks:
                    kw["chunksizes"] = chunks
                if dt == np.dtype(np.int8):
                    # Omit _FillValue on int8 category vars so xarray.open_dataset does not upcast int8 -> float.
                    v = ds.createVariable(name, "i1", dims, **kw)
                elif dt == np.dtype(np.int32):
                    # Omit _FillValue on int32 n_valid so xarray.open_dataset keeps int32 (not float64).
                    v = ds.createVariable(name, "i4", dims, **kw)
                else:
                    code = "f4" if dt == np.dtype(np.float32) else "f8"
                    v = ds.createVariable(name, code, dims, fill_value=fill, **kw)
                for ak, av in grid_var_attrs(name, units_str).items():
                    v.setncattr(ak, np.int8(av) if ak == "missing_value_code" else av)
        except BaseException:
            self.close()
            raise

    def _init_events_group(self, schema: pa.Schema) -> None:
        assert self._ds is not None
        group_name = _available_name("events", self._ds.variables)
        if group_name != "events":
            self._ds.setncattr("marine_extremes_events_group", group_name)
        grp = self._ds.createGroup(group_name)
        grp.createDimension("event", None)
        self._ev_grp = grp
        # String coordinate widths are recorded per spatial dim; the event table names that column via spatial_event_columns().
        coord_widths = {
            col: self._str_coord_max_bytes[d]
            for d, (col, _) in spatial_event_columns(self.spec.spatial_dims).items()
            if d in self._str_coord_max_bytes
        }
        for fld in schema:
            name = fld.name
            if name == "event_type":
                v = grp.createVariable(name, "i1", ("event",), **_netcdf_compress_kwargs())
                v.description = "+1 = high (MHW), -1 = low (MCS)"
            elif name in DATE_EVENT_COLS:
                v = grp.createVariable(name, "i4", ("event",), **_netcdf_compress_kwargs())
                v.format = "YYYYMMDD"
            elif pa.types.is_boolean(fld.type):
                grp.createVariable(name, "i1", ("event",), **_netcdf_compress_kwargs())
            elif pa.types.is_string(fld.type) or pa.types.is_large_string(fld.type):
                max_b = coord_widths.get(name, 256)
                self._ev_str_max_bytes[name] = max_b
                sdim = f"{name}_ev_strlen"
                grp.createDimension(sdim, max_b)
                v = grp.createVariable(name, "S1", ("event", sdim), **_netcdf_compress_kwargs())
                v._Encoding = "utf-8"
            else:
                grp.createVariable(name, fld.type.to_pandas_dtype(), ("event",), **_netcdf_compress_kwargs())

    def write_grid_tile(self, name: str, tile: SpatialTile, data: np.ndarray, extra_ndims: int) -> None:
        assert self._ds is not None
        v = self._ds.variables[name]
        arr = np.asarray(data)
        if arr.dtype != v.dtype:
            arr = arr.astype(v.dtype, copy=False)
        if self.spec.spatial_dims:
            idx = tuple(tile.isel_dict[d] for d in self.spec.spatial_dims) + (slice(None),) * extra_ndims
            v[idx] = arr
        elif extra_ndims == 0:
            v.assignValue(float(arr.reshape(())))
        else:
            v[:] = arr

    def write_empty_tile(self, tile: SpatialTile) -> None:
        # NetCDF int8 category vars and int32 n_valid omit _FillValue; fill pure-land tiles explicitly here.
        if self.spec.write_n_valid:
            clim_extra = (
                (int(self.spec.moving_years.shape[0]), self.spec.year_len)
                if self.spec.moving_years is not None
                else (self.spec.year_len,)
            )
            zeros = np.zeros((*tile.tile_shape, *clim_extra), dtype=np.int32)
            self.write_grid_tile("n_valid", tile, zeros, len(clim_extra))
        if not self.spec.has_ts:
            return
        n_det = int(self.spec.det_time.shape[0])
        for name, enabled in (
            ("daily_category_ts", self.spec.write_daily_category_ts),
            ("event_category_ts", self.spec.write_event_category_ts),
            *((name, name in self.spec.diagnostic_names) for name in DIAGNOSTIC_NAMES[2:]),
        ):
            if enabled:
                miss = np.full((*tile.tile_shape, n_det), 0 if name in DIAGNOSTIC_NAMES else CATEGORY_MISSING, dtype=np.int8)
                self.write_grid_tile(name, tile, miss, 1)

    def write_events_table(self, tbl: pa.Table) -> None:
        if self._schema is None:
            self._schema = tbl.schema
        if not self.spec.write_events or tbl.num_rows == 0:
            return
        if self._ev_grp is None:
            self._init_events_group(tbl.schema)
        n = tbl.num_rows
        sl = slice(self._ev_cursor, self._ev_cursor + n)
        for fld in tbl.schema:
            name = fld.name
            max_b = self._ev_str_max_bytes.get(name)
            vals = _encode_event_col_numpy(fld, tbl.column(name), bool_dtype=np.int8, str_max_bytes=max_b)
            if max_b is not None:
                self._ev_grp.variables[name][sl, :] = vals
            else:
                self._ev_grp.variables[name][sl] = vals
        self._ev_cursor += n

    def finalize(self, empty_schema: pa.Schema | None, grid_offsets: np.ndarray | None) -> None:
        if self._ds is None:
            return
        if self.spec.write_events and grid_offsets is not None:
            schema = self._schema or empty_schema
            if self._ev_grp is None and schema is not None:
                self._init_events_group(schema)
            if self._ev_grp is not None:
                self._ev_grp.createDimension("grid_offsets", int(grid_offsets.shape[0]))
                self._ev_grp.createVariable("grid_offsets", "i8", ("grid_offsets",), **_netcdf_compress_kwargs())[:] = grid_offsets
        self._ds.setncattr("marine_extremes_metadata_json", json.dumps(self.spec.attrs, default=str))
        _set_nc_attrs(self._ds, self.spec.attrs, skip_existing=True)
        self._ds.close()
        self._ds = None
        self._ev_grp = None
        publish_staged_outputs(((self._tmp_path, self.path),))
        self._finalized = True
        self._stage_lock.release()

    def close(self) -> None:
        if self._ds is not None:
            try:
                self._ds.close()
            except Exception:
                pass
            self._ds = None
            self._ev_grp = None
        if not self._finalized:
            _cleanup_path(self._tmp_path)
        self._stage_lock.release()


def _nc_events_group(nc: Any) -> Any:
    return nc.groups.get(getattr(nc, "marine_extremes_events_group", "events"))


def _read_nc_events_group(
    grp: Any,
    *,
    start: int | None = None,
    stop: int | None = None,
    calendar: str | None = None,
    date_resolution: str | None = None,
) -> pa.Table:
    cols: dict[str, Any] = {}
    is_slice = start is not None and stop is not None
    length = (stop - start) if is_slice else None
    for name, v in grp.variables.items():
        if name == "grid_offsets":
            continue
        is_char = v.dtype == np.dtype("S1") and v.ndim == 2
        if is_slice:
            assert start is not None and stop is not None and length is not None
            raw = np.asarray(v[start:stop]) if length > 0 else np.array([], dtype=str if is_char else v.dtype)
        else:
            raw = np.asarray(v[:]) if v.shape[0] > 0 else np.array([], dtype=str if is_char else v.dtype)
        cols[name] = decode_event_column(name, raw, calendar=calendar, date_resolution=date_resolution)
    return pa.table(cols)


class _NetCDFAdapter:
    def create_writer(self, path: Path, spec: OutputSpec) -> _NetCDFWriter:
        return _NetCDFWriter(path, spec)

    def _read_events(
        self,
        path: Path,
        *,
        start: int | None = None,
        stop: int | None = None,
        calendar: str | None = None,
        date_resolution: str | None = None,
    ) -> pa.Table:
        import netCDF4 as nc4

        with nc4.Dataset(str(path), "r") as ds:
            meta_json = getattr(ds, "marine_extremes_metadata_json", "{}")
            meta = json.loads(meta_json) if meta_json else {}
            cal = calendar if calendar is not None else meta.get("calendar")
            dres = date_resolution if date_resolution is not None else meta.get("date_resolution")
            return _read_nc_events_group(_nc_events_group(ds), start=start, stop=stop, calendar=cal, date_resolution=dres)

    def open(self, path: Path, *, events_in_memory: bool) -> tuple[xr.Dataset | None, EventCatalog | None, dict[str, Any], list[Any]]:
        import netCDF4 as nc4

        with nc4.Dataset(str(path), "r") as nc:
            meta_json = getattr(nc, "marine_extremes_metadata_json", "{}")
            metadata = json.loads(meta_json) if meta_json else {}
            cal = metadata.get("calendar")
            dres = metadata.get("date_resolution")
            spatial_dims = tuple(json.loads(getattr(nc, "marine_extremes_spatial_dims", "[]")))
            spatial_shape = tuple(json.loads(getattr(nc, "marine_extremes_spatial_shape", "[]")))
            spatial_coords = {
                d: (np.asarray(nc.variables[d][:]) if d in nc.variables else np.arange(n))
                for d, n in zip(spatial_dims, spatial_shape, strict=False)
            }
            has_grids = any(v in nc.variables for v in ALL_GRID_VAR_NAMES)

            catalog = None
            ev_grp = _nc_events_group(nc)
            if ev_grp is not None:
                grid_offsets = ev_grp.variables["grid_offsets"][:]
                if events_in_memory:
                    store = MemoryEventStore(
                        _read_nc_events_group(ev_grp, calendar=cal, date_resolution=dres),
                        calendar=cal,
                        date_resolution=dres,
                    )
                else:
                    store = DiskEventStore(
                        path,
                        slice_fn=lambda s, e: self._read_events(path, start=s, stop=e, calendar=cal, date_resolution=dres),
                        read_all_fn=lambda: self._read_events(path, calendar=cal, date_resolution=dres),
                        calendar=cal,
                        date_resolution=dres,
                    )
                catalog = EventCatalog(
                    None, grid_offsets, spatial_dims, spatial_shape, spatial_coords, store=store,
                    coord_roles=geography.unpack_coord_roles(metadata.get(geography.COORD_ROLES_ATTR)),
                )

        grids_ds = xr.open_dataset(path) if has_grids else None
        return grids_ds, catalog, metadata, ([grids_ds] if grids_ds is not None else [])


# ============================================================================
# Side-output streaming climatology writer (detect(..., clim_out=...))
# ============================================================================

_CLIM_OUT_NC_SUFFIXES: frozenset[str] = frozenset({".nc", ".nc4", ".cdf"})


class ClimSideWriter:
    """Streaming lightweight climatology side writer (.nc/.zarr) matching compute_climatology() schema."""

    def __init__(
        self,
        path: Path,
        *,
        spatial_dims: tuple[str, ...],
        spatial_shape: tuple[int, ...],
        spatial_coords: dict[str, np.ndarray],
        year_len: int,
        moving_years: np.ndarray | None,
        write_thresh_high: bool,
        write_thresh_low: bool,
        write_n_valid: bool,
        write_trend: bool,
        clim_dtype: np.dtype,
        attrs: dict[str, Any],
    ) -> None:
        suffix = path.suffix.lower()
        if suffix in _CLIM_OUT_NC_SUFFIXES:
            self._fmt = "netcdf"
        elif suffix == ".zarr":
            self._fmt = "zarr"
        else:
            raise ValueError(
                f"clim_out must end with .nc, .nc4, .cdf, or .zarr, got '{path}'."
            )

        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self._tmp_path = _staging_path(path, self)
        self._stage_lock = _StageLock(self._tmp_path)
        self._finalized = False
        self._spatial_dims = spatial_dims
        self._spatial_shape = spatial_shape
        self._year_len = int(year_len)
        self._moving_years = moving_years
        self._write_hi = bool(write_thresh_high)
        self._write_lo = bool(write_thresh_low)
        self._write_nv = bool(write_n_valid)
        self._write_trend = bool(write_trend)
        self._clim_dtype = np.dtype(clim_dtype)
        self._ds: Any = None
        self._group: Any = None

        clim_dims = (*spatial_dims, "year", "doy") if moving_years is not None else (*spatial_dims, "doy")
        clim_shape = (
            (*spatial_shape, int(moving_years.shape[0]), self._year_len)
            if moving_years is not None
            else (*spatial_shape, self._year_len)
        )
        self._clim_extra_shape = (
            (int(moving_years.shape[0]), self._year_len) if moving_years is not None else (self._year_len,)
        )

        var_specs: list[tuple[str, str, tuple[str, ...], tuple[int, ...], np.dtype, Any]] = [
            ("seas", "clim", clim_dims, clim_shape, self._clim_dtype, np.nan),
        ]
        if self._write_hi:
            var_specs.append(("thresh_high", "thresh_high", clim_dims, clim_shape, self._clim_dtype, np.nan))
        if self._write_lo:
            var_specs.append(("thresh_low", "thresh_low", clim_dims, clim_shape, self._clim_dtype, np.nan))
        if self._write_nv:
            var_specs.append(("n_valid", "n_valid", clim_dims, clim_shape, np.dtype(np.int32), np.int32(0)))
        if self._write_trend:
            for tname in TREND_VAR_NAMES:
                var_specs.append((tname, tname, spatial_dims, spatial_shape, np.dtype(np.float64), np.nan))

        units_str = str(attrs.get("units", "")).strip()
        clean_attrs: dict[str, Any] = {
            k: (int(v) if isinstance(v, bool) else (v if isinstance(v, (str, int, float)) else json.dumps(v, default=str)))
            for k, v in attrs.items()
            if v is not None
        }

        try:
            if self._fmt == "netcdf":
                import netCDF4 as nc4

                ds = nc4.Dataset(str(self._tmp_path), mode="w", format="NETCDF4")
                self._ds = ds
                for k, v in clean_attrs.items():
                    ds.setncattr(k, v)
                _write_nc_spatial_coords(ds, spatial_dims, spatial_shape, spatial_coords)
                ds.createDimension("doy", self._year_len)
                ds.createVariable("doy", "i4", ("doy",))[:] = np.arange(1, self._year_len + 1, dtype=np.int32)
                if moving_years is not None:
                    ds.createDimension("year", int(moving_years.shape[0]))
                    ds.createVariable("year", "i4", ("year",))[:] = moving_years.astype(np.int32)
                for name, meta_key, dims, shape, dt, fill in var_specs:
                    chunks = _compute_bounded_chunks(shape, dt.itemsize, spatial_ndim=len(spatial_dims)) if dims else None
                    kw: dict[str, Any] = _netcdf_compress_kwargs() if dims else {}
                    if chunks:
                        kw["chunksizes"] = chunks
                    if dt == np.dtype(np.int32):
                        v = ds.createVariable(name, "i4", dims, **kw)
                    else:
                        code = "f4" if dt == np.dtype(np.float32) else "f8"
                        v = ds.createVariable(name, code, dims, fill_value=fill, **kw)
                    for ak, av in grid_var_attrs(meta_key, units_str).items():
                        v.setncattr(ak, av)
            else:
                import zarr

                from marine_extremes.io.zarr import _create_zarr_grid_shell

                coords: dict[str, Any] = {}
                for d in spatial_dims:
                    cvals = np.asarray(spatial_coords[d])
                    coords[d] = np.asarray(to_str_list(cvals.tolist()), dtype=str) if is_str_dtype(cvals.dtype) else cvals
                coords["doy"] = np.arange(1, self._year_len + 1, dtype=np.int32)
                if moving_years is not None:
                    coords["year"] = moving_years.astype(np.int32)
                var_items = [
                    (name, dims, shape, dt, fill, grid_var_attrs(meta_key, units_str))
                    for name, meta_key, dims, shape, dt, fill in var_specs
                ]
                clean_attrs["marine_extremes_format"] = "zarr"
                _create_zarr_grid_shell(self._tmp_path, var_items, coords, clean_attrs, spatial_ndim=len(spatial_dims))
                self._group = zarr.open_group(str(self._tmp_path), mode="r+")
        except BaseException:
            self.close()
            raise

    def _write_var(self, name: str, tile: SpatialTile, data: np.ndarray, extra_ndims: int) -> None:
        if self._fmt == "netcdf":
            assert self._ds is not None
            v = self._ds.variables[name]
            arr = np.asarray(data)
            if arr.dtype != v.dtype:
                arr = arr.astype(v.dtype, copy=False)
            if self._spatial_dims:
                idx = tuple(tile.isel_dict[d] for d in self._spatial_dims) + (slice(None),) * extra_ndims
                v[idx] = arr
            elif extra_ndims == 0:
                v.assignValue(float(arr.reshape(())))
            else:
                v[:] = arr
        else:
            assert self._group is not None
            arr = self._group[name]
            if self._spatial_dims:
                idx = tuple(tile.isel_dict[d] for d in self._spatial_dims) + (slice(None),) * extra_ndims
                arr[idx] = data
            elif extra_ndims == 0:
                arr[()] = float(np.asarray(data).reshape(()))
            else:
                arr[:] = data

    def record_tile(
        self,
        tile: SpatialTile,
        active_local: np.ndarray,
        *,
        clim: np.ndarray | None = None,
        thresh_high: np.ndarray | None = None,
        thresh_low: np.ndarray | None = None,
        n_valid: np.ndarray | None = None,
        trend: np.ndarray | None = None,
    ) -> None:
        extra = self._clim_extra_shape
        if active_local.size == 0:
            if self._write_nv and self._fmt == "netcdf":
                self._write_var("n_valid", tile, np.zeros((*tile.tile_shape, *extra), dtype=np.int32), len(extra))
            return

        identity_active = _is_identity_local(active_local, tile.n_pixels)

        def _scatter(name: str, val: np.ndarray | None, enabled: bool, extra_shape: tuple[int, ...], dt: Any, fill: Any) -> None:
            if not enabled or val is None:
                return
            target_dt = np.dtype(dt)
            vals = np.asarray(val)
            if vals.dtype != target_dt:
                vals = vals.astype(target_dt, copy=False)
            if identity_active and vals.shape[0] == tile.n_pixels:
                data = vals.reshape((*tile.tile_shape, *extra_shape))
                self._write_var(name, tile, data, len(extra_shape))
                return
            full = np.full((tile.n_pixels, *extra_shape), fill, dtype=target_dt)
            full[active_local] = vals
            self._write_var(name, tile, full.reshape((*tile.tile_shape, *extra_shape)), len(extra_shape))

        _scatter("seas", clim, True, extra, self._clim_dtype, np.nan)
        _scatter("thresh_high", thresh_high, self._write_hi, extra, self._clim_dtype, np.nan)
        _scatter("thresh_low", thresh_low, self._write_lo, extra, self._clim_dtype, np.nan)
        _scatter("n_valid", n_valid, self._write_nv, extra, np.int32, np.int32(0))
        if self._write_trend and trend is not None:
            for ci, tname in enumerate(TREND_VAR_NAMES):
                _scatter(tname, trend[:, ci], True, (), np.float64, np.nan)

    def finalize(self) -> Path:
        if self._fmt == "netcdf":
            if self._ds is not None:
                self._ds.close()
                self._ds = None
        else:
            from marine_extremes.io.zarr import _store_grid_chunks

            assert self._group is not None
            self._group.attrs["marine_extremes_grid_chunks"] = json.dumps(_store_grid_chunks(self._group, self._tmp_path))
            self._group = None
        publish_staged_outputs(((self._tmp_path, self.path),))
        self._finalized = True
        self._stage_lock.release()
        return self.path

    def close(self) -> None:
        if self._ds is not None:
            try:
                self._ds.close()
            except Exception:
                pass
            self._ds = None
        self._group = None
        if not self._finalized:
            _cleanup_path(self._tmp_path)
        self._stage_lock.release()
