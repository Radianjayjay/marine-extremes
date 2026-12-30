"""MATLAB v7.3 HDF5 format adapters (streaming v7.3 layout and detectc cell layout)."""

from __future__ import annotations

import json
import struct
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import xarray as xr

from marine_extremes.calendar import (
    CF_TIME_UNITS,
    cf_days_to_time,
    dates_to_yyyymmdd,
    encode_cf_time_for_storage,
    yyyymmdd_to_dates,
)
from marine_extremes.catalog import (
    DATE_EVENT_COLS,
    DiskEventStore,
    EventCatalog,
    EventStore,
    MemoryEventStore,
    decode_event_column,
    encode_event_type_codes,
    event_type_to_arrow_dict,
    is_str_dtype,
    spatial_event_columns,
)
from marine_extremes.io.common import (
    _MATLAB_CLASS_TO_NP,
    _NP_TO_MATLAB_CLASS,
    ALL_GRID_VAR_NAMES,
    CLIM_VAR_NAMES,
    DIAGNOSTIC_NAMES,
    TREND_VAR_NAMES,
    TS_VAR_NAMES,
    OutputSpec,
    _available_name,
    _cleanup_path,
    _common_meta_attrs,
    _compute_bounded_chunks,
    _deserialize_spatial_coords,
    _encode_event_col_numpy,
    _serialize_spatial_coords,
    _StageLock,
    _staging_path,
    grid_var_attrs,
    publish_staged_outputs,
)
from marine_extremes.io.sinks import _BufferedGridWriter
from marine_extremes.streaming import SpatialTile


def _write_mat_v73_header(path: Path) -> None:
    """Overwrite the 512-byte HDF5 userblock prefix with a valid 128-byte MATLAB v7.3 header."""
    desc = b"MATLAB 7.3 MAT-file, Platform: GLNXA64, Created by marine-extremes"
    header = desc.ljust(116, b" ") + (b"\x00" * 8) + struct.pack("<H", 0x0200) + b"IM"
    assert len(header) == 128
    with open(path, "r+b") as fh:
        fh.seek(0)
        fh.write(header)

def _tag_matlab_dataset(ds: Any, np_dtype: np.dtype) -> None:
    """Attach MATLAB_class (and logical decode flag) attrs required by MATLAB load()."""
    dt = np.dtype(np_dtype)
    ds.attrs["MATLAB_class"] = np.bytes_(_NP_TO_MATLAB_CLASS.get(dt, b"double"))
    if dt == np.dtype(np.bool_):
        ds.attrs["MATLAB_int_decode"] = np.int32(1)

def _write_matlab_struct_attrs(grp: Any, field_names: list[str]) -> None:
    """Mark an HDF5 group as a MATLAB struct with ordered variable-length field names."""
    import h5py

    grp.attrs["MATLAB_class"] = np.bytes_(b"struct")
    if field_names:
        vlen_s1 = h5py.vlen_dtype(np.dtype("S1"))
        arr = np.empty(len(field_names), dtype=object)
        for i, fn in enumerate(field_names):
            arr[i] = np.frombuffer(fn.encode("ascii"), dtype="S1")
        grp.attrs.create("MATLAB_fields", arr, dtype=vlen_s1)

def _read_matlab_struct_field_order(grp: Any) -> list[str]:
    if "MATLAB_fields" in grp.attrs:
        order: list[str] = []
        for entry in grp.attrs["MATLAB_fields"]:
            name = b"".join(entry).decode("ascii")
            if name in grp:
                order.append(name)
        for k in grp.keys():
            if k not in order:
                order.append(k)
        return order
    return list(grp.keys())

def _write_mat_v73_dataset(
    parent: Any,
    name: str,
    arr: np.ndarray,
    *,
    logical_dtype: np.dtype | None = None,
    compress: bool = True,
) -> Any:
    a = np.asarray(arr)
    eff_dt = np.dtype(logical_dtype) if logical_dtype is not None else np.dtype(a.dtype)
    if a.size == 0:
        mat_dims = np.array([0, 0] if a.ndim == 0 else ([0, 1] if a.ndim == 1 else list(a.shape)), dtype=np.uint64)
        ds = parent.create_dataset(name, data=mat_dims)
        _tag_matlab_dataset(ds, eff_dt)
        ds.attrs["MATLAB_empty"] = np.uint8(1)
        return ds

    a2 = a.reshape(1, 1) if a.ndim == 0 else (a.reshape(1, -1) if a.ndim == 1 else np.transpose(a))
    if eff_dt == np.dtype(np.bool_) and a2.dtype != np.dtype(np.uint8):
        a2 = a2.astype(np.uint8, copy=False)
    ds = (
        parent.create_dataset(name, data=a2, compression="gzip", compression_opts=1)
        if (compress and a2.size >= 16)
        else parent.create_dataset(name, data=a2)
    )
    _tag_matlab_dataset(ds, eff_dt)
    return ds

def _write_mat_v73_char(parent: Any, name: str, text: str) -> Any:
    units = np.frombuffer(text.encode("utf-16-le"), dtype=np.uint16)
    ds = parent.create_dataset(
        name, data=units.reshape(-1, 1) if units.size else np.array([0, 0], dtype=np.uint64)
    )
    ds.attrs["MATLAB_class"] = np.bytes_(b"char")
    ds.attrs["MATLAB_int_decode"] = np.int32(2)
    if units.size == 0:
        ds.attrs["MATLAB_empty"] = np.uint8(1)
    return ds

def _write_mat_v73_cell_dataset(parent: Any, name: str, shape: tuple[int, ...], make_element: Any) -> Any:
    """Write a MATLAB v7.3 cell: refs dataset + per-element targets under /#refs# (MATLAB convention)."""
    import h5py

    refs_grp = parent.require_group("#refs#")
    empty = refs_grp.create_dataset(
        f"{name}_empty", data=np.array([0, 0], dtype=np.uint64)
    )
    empty.attrs["MATLAB_class"] = np.bytes_(b"canonical empty")
    empty.attrs["MATLAB_empty"] = np.uint8(1)
    refs = np.empty(shape[::-1], dtype=h5py.ref_dtype)
    refs.fill(empty.ref)
    for flat_idx in range(int(np.prod(shape))):
        elem = make_element(refs_grp, f"{name}_{flat_idx}")
        if elem is not None:
            refs[np.unravel_index(flat_idx, shape)[::-1]] = elem.ref
    ds = parent.create_dataset(name, data=refs)
    ds.attrs["MATLAB_class"] = np.bytes_(b"cell")
    return ds

class _H5TransposedBackendArray(xr.backends.BackendArray):
    """Lazy xarray BackendArray wrapping a transposed MATLAB v7.3 HDF5 dataset."""

    def __init__(self, ds: Any, logical_shape: tuple[int, ...]) -> None:
        self._ds = ds
        self.shape = tuple(int(s) for s in logical_shape)
        self.dtype = np.dtype(ds.dtype)

    def _raw_indexing_method(self, key: tuple[int | slice, ...]) -> np.ndarray:
        if not self.shape:
            return np.asarray(self._ds[...]).reshape(())
        pos_key: list[int | slice] = []
        flips: list[bool] = []
        for k, dim_len in zip(key, self.shape, strict=False):
            if isinstance(k, slice) and k.step is not None and k.step < 0:
                idx = np.arange(*k.indices(dim_len))
                if idx.size == 0:
                    pos_key.append(slice(0, 0, 1))
                    flips.append(False)
                else:
                    pos_key.append(slice(int(idx[-1]), int(idx[0]) + 1, abs(k.step)))
                    flips.append(True)
            else:
                pos_key.append(k)
                flips.append(False)

        if len(self.shape) == 1 and self._ds.ndim == 2:
            arr = np.asarray(self._ds[pos_key[0], 0])
            return arr[::-1] if (flips[0] and arr.ndim == 1) else arr

        arr = np.transpose(np.asarray(self._ds[tuple(pos_key[::-1])]))
        flip_slices = [
            slice(None, None, -1) if do_flip else slice(None)
            for k, do_flip in zip(pos_key, flips, strict=False)
            if not isinstance(k, (int, np.integer))
        ]
        return arr[tuple(flip_slices)] if any(s.step == -1 for s in flip_slices) else arr

    def __getitem__(self, key: Any) -> np.ndarray:
        from xarray.core import indexing

        return indexing.explicit_indexing_adapter(
            key, self.shape, indexing.IndexingSupport.BASIC, self._raw_indexing_method
        )

class _MatV73Writer:
    writes_grids: bool = True

    def __init__(self, path: Path, spec: OutputSpec) -> None:
        import h5py

        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self.spec = spec
        self._tmp_path = _staging_path(path, self)
        self._stage_lock = _StageLock(self._tmp_path)
        self._finalized = False
        self._schema: pa.Schema | None = None
        self._ev_grp: Any = None
        self._ev_cursor: int = 0
        self._ev_field_dtypes: dict[str, np.dtype] = {}

        f = h5py.File(str(self._tmp_path), "w", userblock_size=512)
        self._f = f
        try:
            def _write_vec(name: str, arr: np.ndarray) -> None:
                if not is_str_dtype(arr.dtype):
                    _write_mat_v73_dataset(f, name, np.asarray(arr).reshape(-1), compress=False)

            for d in spec.spatial_dims:
                _write_vec(d, np.asarray(spec.spatial_coords[d]))
            if spec.has_clim:
                _write_vec("doy", np.arange(1, spec.year_len + 1, dtype=np.int32))
                if spec.moving_years is not None:
                    _write_vec("year", spec.moving_years.astype(np.int32))

            t_units = CF_TIME_UNITS
            t_cal = str(spec.attrs.get("calendar", "proleptic_gregorian"))
            if spec.has_ts:
                t_vals, t_units, t_cal = encode_cf_time_for_storage(spec.det_time)
                _write_vec(spec.time_dim, t_vals)
                _write_vec(f"{spec.time_dim}_yyyymmdd", dates_to_yyyymmdd(spec.det_time))

            for name, _, shape, dt, fill in spec.grid_var_specs():
                logical_shape = shape if shape else (1,)
                eff_shape = logical_shape if len(logical_shape) >= 2 else (1, logical_shape[0])
                if 0 in eff_shape:
                    ds = f.create_dataset(name, shape=eff_shape[::-1], dtype=dt, fillvalue=fill)
                else:
                    h5_chunks = _compute_bounded_chunks(eff_shape, dt.itemsize)[::-1]
                    ds = f.create_dataset(
                        name,
                        shape=eff_shape[::-1],
                        dtype=dt,
                        chunks=h5_chunks,
                        compression="gzip",
                        compression_opts=1,
                        fillvalue=fill,
                    )
                _tag_matlab_dataset(ds, dt)

            for k, v in _common_meta_attrs(spec, "mat", include_coords=False).items():
                f.attrs[k] = v
            str_coords = {
                d: spec.spatial_coords[d]
                for d in spec.spatial_dims
                if is_str_dtype(np.asarray(spec.spatial_coords[d]).dtype)
            }
            if str_coords:
                f.attrs["marine_extremes_spatial_coords_json"] = json.dumps(_serialize_spatial_coords(str_coords))
            f.attrs["marine_extremes_time_units"] = t_units
            f.attrs["marine_extremes_time_calendar"] = t_cal
        except BaseException:
            self.close()
            raise

    def _init_events_group(self, schema: pa.Schema) -> None:
        assert self._f is not None
        group_name = _available_name("events", (*self.spec.spatial_dims, *self._f))
        self._f.attrs["marine_extremes_events_group"] = group_name
        grp = self._f.create_group(group_name)
        self._ev_grp = grp
        self._ev_field_dtypes = {}
        for fld in schema:
            name = fld.name
            if name == "event_type":
                dt, tag_dt = np.dtype(np.int8), np.dtype(np.int8)
            elif name in DATE_EVENT_COLS:
                dt, tag_dt = np.dtype(np.int32), np.dtype(np.int32)
            elif pa.types.is_boolean(fld.type):
                dt, tag_dt = np.dtype(np.uint8), np.dtype(np.bool_)
            elif pa.types.is_string(fld.type) or pa.types.is_large_string(fld.type):
                warnings.warn(
                    f"MATLAB v7.3 events struct skips string column '{name}'; "
                    "use NetCDF/Zarr/Parquet/NPZ to preserve string columns.",
                    UserWarning,
                    stacklevel=2,
                )
                continue
            else:
                dt = tag_dt = np.dtype(fld.type.to_pandas_dtype())
            ds = grp.create_dataset(
                name, shape=(1, 0), maxshape=(1, None), chunks=(1, 4096),
                dtype=dt, compression="gzip", compression_opts=1,
            )
            _tag_matlab_dataset(ds, tag_dt)
            self._ev_field_dtypes[name] = tag_dt
        _write_matlab_struct_attrs(grp, list(self._ev_field_dtypes.keys()))

    def write_grid_tile(self, name: str, tile: SpatialTile, data: np.ndarray, extra_ndims: int) -> None:
        assert self._f is not None
        ds = self._f[name]
        if self.spec.spatial_dims:
            if len(self.spec.spatial_dims) + extra_ndims == 1:
                ds[tile.isel_dict[self.spec.spatial_dims[0]], 0] = data.reshape(-1)
            else:
                logical_idx = tuple(tile.isel_dict[d] for d in self.spec.spatial_dims) + (slice(None),) * extra_ndims
                ds[logical_idx[::-1]] = np.transpose(data)
        elif extra_ndims == 0:
            ds[0, 0] = data.reshape(())
        elif extra_ndims == 1:
            ds[:, 0] = data.reshape(-1)
        else:
            ds[...] = np.transpose(data)

    def write_empty_tile(self, tile: SpatialTile) -> None:
        return  # HDF5 datasets are created with fillvalue=NaN / CATEGORY_MISSING

    def write_events_table(self, tbl: pa.Table) -> None:
        if self._schema is None:
            self._schema = tbl.schema
        if not self.spec.write_events or tbl.num_rows == 0:
            return
        if self._ev_grp is None:
            self._init_events_group(tbl.schema)
        new_total = self._ev_cursor + tbl.num_rows
        for fld in tbl.schema:
            name = fld.name
            if name not in self._ev_grp:
                continue
            ds = self._ev_grp[name]
            ds.resize((1, new_total))
            ds[0, self._ev_cursor : new_total] = _encode_event_col_numpy(fld, tbl.column(name), bool_dtype=np.uint8)
        self._ev_cursor = new_total

    def finalize(self, empty_schema: pa.Schema | None, grid_offsets: np.ndarray | None) -> None:
        if self._f is None:
            return
        if self.spec.write_events and grid_offsets is not None:
            schema = self._schema or empty_schema
            if self._ev_grp is None and schema is not None:
                self._init_events_group(schema)
            if self._ev_grp is not None and self._ev_cursor == 0:
                for fname, fdt in self._ev_field_dtypes.items():
                    del self._ev_grp[fname]
                    _write_mat_v73_dataset(
                        self._ev_grp, fname, np.empty((0,), dtype=fdt), logical_dtype=fdt, compress=False
                    )
            offsets_name = _available_name("grid_offsets", (*self.spec.spatial_dims, *self._f))
            self._f.attrs["marine_extremes_grid_offsets_name"] = offsets_name
            _write_mat_v73_dataset(self._f, offsets_name, grid_offsets.reshape(-1), compress=False)
        self._f.attrs["marine_extremes_metadata_json"] = json.dumps(self.spec.attrs, default=str)
        self._f.close()
        self._f = None
        self._ev_grp = None
        _write_mat_v73_header(self._tmp_path)
        publish_staged_outputs(((self._tmp_path, self.path),))
        self._finalized = True
        self._stage_lock.release()

    def close(self) -> None:
        if self._f is not None:
            try:
                self._f.close()
            except Exception:
                pass
            self._f = None
            self._ev_grp = None
        if not self._finalized:
            _cleanup_path(self._tmp_path)
        self._stage_lock.release()

def _mat_meta_blob(fh: Any) -> dict[str, Any]:
    """Decode unified MATLAB metadata for v7.3 struct attrs or detectc char-JSON layouts."""
    if "marine_extremes_meta_json" in fh:
        raw = json.loads(_decode_mat_v73_char(fh["marine_extremes_meta_json"]))
    else:
        metadata = json.loads(fh.attrs["marine_extremes_metadata_json"]) if "marine_extremes_metadata_json" in fh.attrs else {}
        raw = {
            "spatial_dims": json.loads(fh.attrs["marine_extremes_spatial_dims"]) if "marine_extremes_spatial_dims" in fh.attrs else [],
            "spatial_shape": json.loads(fh.attrs["marine_extremes_spatial_shape"]) if "marine_extremes_spatial_shape" in fh.attrs else [],
            "spatial_coords": json.loads(fh.attrs["marine_extremes_spatial_coords_json"]) if "marine_extremes_spatial_coords_json" in fh.attrs else {},
            "time_dim": str(fh.attrs.get("marine_extremes_time_dim", "time")),
            "has_moving_years": bool(fh.attrs.get("marine_extremes_has_moving_years", False)),
            "time_calendar": str(fh.attrs["marine_extremes_time_calendar"]) if "marine_extremes_time_calendar" in fh.attrs else None,
            "time_units": str(fh.attrs.get("marine_extremes_time_units", CF_TIME_UNITS)),
            "metadata": metadata,
        }
    metadata = raw.get("metadata", {}) or {}
    raw["metadata"] = metadata
    raw["meta_calendar"] = metadata.get("calendar") or raw.get("time_calendar")
    raw["date_resolution"] = metadata.get("date_resolution") or raw.get("date_resolution")
    return raw

def _build_catalog_from_store(
    store: EventStore,
    grid_offsets: np.ndarray,
    spatial_dims: tuple[str, ...],
    spatial_shape: tuple[int, ...],
    spatial_coords: dict[str, np.ndarray],
) -> EventCatalog:
    if grid_offsets.ndim == 2 and 1 in grid_offsets.shape:
        grid_offsets = grid_offsets.ravel()
    return EventCatalog(None, grid_offsets, spatial_dims, spatial_shape, spatial_coords, store=store)

def _decode_matlab_empty(ds: Any) -> np.ndarray:
    cls = bytes(ds.attrs.get("MATLAB_class", b"double"))
    logical_dims = tuple(int(v) for v in np.asarray(ds[...]).reshape(-1))
    return np.empty(logical_dims, dtype=_MATLAB_CLASS_TO_NP.get(cls, np.dtype(np.float64)))

def _read_mat_v73_events_group(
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
    for name in _read_matlab_struct_field_order(grp):
        ds_h = grp[name]
        if (is_slice and (length is None or length <= 0)) or bool(ds_h.attrs.get("MATLAB_empty", 0)):
            mcls = bytes(ds_h.attrs.get("MATLAB_class", b"double"))
            raw = np.empty((0,), dtype=_MATLAB_CLASS_TO_NP.get(mcls, np.float64))
        elif is_slice:
            assert start is not None and stop is not None
            raw = np.asarray(ds_h[0, start:stop]).reshape(-1)
        else:
            raw = np.asarray(ds_h[:]).reshape(-1)
        cols[name] = decode_event_column(name, raw, calendar=calendar, date_resolution=date_resolution)
    return pa.table(cols)

class _MatV73Adapter:
    def create_writer(self, path: Path, spec: OutputSpec) -> _MatV73Writer:
        return _MatV73Writer(path, spec)

    def _read_events(
        self,
        path: Path,
        *,
        start: int | None = None,
        stop: int | None = None,
        calendar: str | None = None,
        date_resolution: str | None = None,
    ) -> pa.Table:
        import h5py

        with h5py.File(str(path), "r") as f:
            blob = _mat_meta_blob(f)
            cal = calendar if calendar is not None else blob["meta_calendar"]
            dres = date_resolution if date_resolution is not None else blob["date_resolution"]
            group_name = f.attrs.get("marine_extremes_events_group", "events")
            return _read_mat_v73_events_group(f[group_name], start=start, stop=stop, calendar=cal, date_resolution=dres)

    def open(self, path: Path, *, events_in_memory: bool) -> tuple[xr.Dataset | None, EventCatalog | None, dict[str, Any], list[Any]]:
        import h5py
        from xarray.core import indexing

        f = h5py.File(str(path), "r")
        try:
            blob = _mat_meta_blob(f)
            metadata = blob["metadata"]
            cal, dres = blob["meta_calendar"], blob["date_resolution"]
            spatial_dims = tuple(blob["spatial_dims"])
            spatial_shape = tuple(blob["spatial_shape"])
            saved_coords = _deserialize_spatial_coords(blob["spatial_coords"]) if blob["spatial_coords"] else {}
            spatial_coords = {
                d: (f[d][:].reshape(-1) if d in f else saved_coords.get(d, np.arange(n, dtype=np.int64)))
                for d, n in zip(spatial_dims, spatial_shape, strict=False)
            }

            catalog = None
            group_name = f.attrs.get("marine_extremes_events_group", "events")
            offsets_name = f.attrs.get("marine_extremes_grid_offsets_name", "grid_offsets")
            if group_name in f and isinstance(f[group_name], h5py.Group) and offsets_name in f:
                grid_offsets = f[offsets_name][...]
                if events_in_memory:
                    store = MemoryEventStore(
                        _read_mat_v73_events_group(f[group_name], calendar=cal, date_resolution=dres),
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
                catalog = _build_catalog_from_store(store, grid_offsets, spatial_dims, spatial_shape, spatial_coords)

            grids_ds = None
            if any(g in f for g in ALL_GRID_VAR_NAMES):
                time_dim = blob["time_dim"]
                has_mov = blob["has_moving_years"]
                coords: dict[str, Any] = dict(spatial_coords)
                if "doy" in f:
                    coords["doy"] = f["doy"][:].reshape(-1)
                t_cal = blob["time_calendar"] or "proleptic_gregorian"
                if time_dim in f:
                    coords[time_dim] = cf_days_to_time(f[time_dim][:], blob["time_units"], t_cal)
                elif f"{time_dim}_yyyymmdd" in f:
                    coords[time_dim] = yyyymmdd_to_dates(
                        f[f"{time_dim}_yyyymmdd"][:].reshape(-1), calendar=t_cal
                    )
                if has_mov and "year" in f:
                    coords["year"] = f["year"][:].reshape(-1)

                clim_dims = (*spatial_dims, "year", "doy") if has_mov else (*spatial_dims, "doy")
                ts_dims = (*spatial_dims, time_dim)
                units_str = str(metadata.get("units", "")).strip()
                data_vars: dict[str, xr.DataArray] = {}
                for names, dims in ((CLIM_VAR_NAMES, clim_dims), (TS_VAR_NAMES, ts_dims), (TREND_VAR_NAMES, spatial_dims)):
                    for vname in names:
                        if vname in f:
                            logical_shape = tuple(int(len(coords[d])) for d in dims)
                            lazy = indexing.LazilyIndexedArray(_H5TransposedBackendArray(f[vname], logical_shape))
                            data_vars[vname] = xr.DataArray(
                                lazy, dims=dims, name=vname, attrs=grid_var_attrs(vname, units_str)
                            )
                grids_ds = xr.Dataset(data_vars, coords=coords)
        except BaseException:
            try:
                f.close()
            except Exception:
                pass
            raise
        if grids_ds is not None:
            return grids_ds, catalog, metadata, [f]
        f.close()
        return None, catalog, metadata, []

# ============================================================================
# Format Adapter 4: MATLAB v7.3 detectc cell layout
# ============================================================================

def _build_detectc_matrix(
    table: pa.Table,
    spatial_dims: tuple[str, ...],
) -> tuple[np.ndarray, list[str]]:
    """Pack events into the m_mhw1.0 detectc.m column layout (dates as yyyymmdd, 1-based locs)."""
    col_names = (
        ["mhw_onset", "mhw_end", "mhw_dur", "int_max", "int_mean", "int_std", "int_cum"]
        + [f"{d}_loc" for d in spatial_dims]
        + ["category", "event_type"]
    )
    if table.num_rows > 0:
        onset = dates_to_yyyymmdd(table.column("date_start")).astype(np.float64)
        end = dates_to_yyyymmdd(table.column("date_end")).astype(np.float64)
        num_cols = [
            table.column(c).to_numpy(zero_copy_only=False).astype(np.float64)
            for c in ("duration", "int_max", "int_mean", "int_std", "int_cum")
        ]
        locs = [
            table.column(idx_col).to_numpy(zero_copy_only=False).astype(np.float64) + 1.0
            for idx_col in (spatial_event_columns(spatial_dims)[d][1] for d in spatial_dims)
        ]
        cat = table.column("category_max").to_numpy(zero_copy_only=False).astype(np.float64)
        ev_t = encode_event_type_codes(table.column("event_type")).astype(np.float64)
        full_mat = np.column_stack([onset, end, *num_cols, *locs, cat, ev_t])
    else:
        full_mat = np.empty((0, len(col_names)), dtype=np.float64)
    return full_mat, col_names

def _table_from_detectc_mat(
    mat: dict[str, Any],
    *,
    spatial_shape: tuple[int, ...] = (),
    calendar: str | None = None,
    date_resolution: str | None = None,
) -> pa.Table:
    col_names = [str(c.item()) if isinstance(c, np.ndarray) else str(c) for c in mat["MHW_columns"].ravel()]
    blocks = [b for b in mat["MHW"].ravel() if isinstance(b, np.ndarray) and b.size > 0]
    stacked = np.vstack(blocks) if blocks else np.empty((0, len(col_names)), dtype=np.float64)
    cols: dict[str, Any] = {}
    loc_dims: list[str] = []
    for i, cname in enumerate(col_names):
        v = stacked[:, i]
        if cname == "mhw_onset":
            cols["date_start"] = yyyymmdd_to_dates(v.astype(np.int64), calendar=calendar, date_resolution=date_resolution)
        elif cname == "mhw_end":
            cols["date_end"] = yyyymmdd_to_dates(v.astype(np.int64), calendar=calendar, date_resolution=date_resolution)
        elif cname == "mhw_dur":
            cols["duration"] = v.astype(np.int32)
        elif cname == "category":
            cols["category_max"] = v.astype(np.int8)
        elif cname == "event_type":
            cols["event_type"] = event_type_to_arrow_dict(v.astype(np.int8))
        elif cname.endswith("_loc"):
            dim = cname.removesuffix("_loc")
            loc_dims.append(dim)
            cols[f"{dim}_idx"] = v.astype(np.int32) - 1
        else:
            cols[cname] = v
    if stacked.shape[0] == 0:
        pixel_idx = np.array([], dtype=np.int64)
    elif spatial_shape and len(loc_dims) == len(spatial_shape):
        pixel_idx = np.ravel_multi_index(
            tuple(cols[f"{d}_idx"].astype(np.int64) for d in loc_dims), spatial_shape
        ).astype(np.int64)
    else:
        pixel_idx = np.zeros(stacked.shape[0], dtype=np.int64)
    return pa.table({"pixel_idx": pixel_idx, **cols})

class _MatDetectcWriter(_BufferedGridWriter):
    def __init__(self, path: Path, spec: OutputSpec, *, mem_bytes: int | None = None) -> None:
        super().__init__(path, spec, mem_bytes=mem_bytes)

    def finalize(self, empty_schema: pa.Schema | None, grid_offsets: np.ndarray | None) -> None:
        import h5py

        spec = self.spec
        payload: dict[str, Any] = {
            d: np.asarray(vals) for d, vals in spec.spatial_coords.items() if not is_str_dtype(vals.dtype)
        }
        if any(k in self._grids for k in CLIM_VAR_NAMES):
            payload["doy"] = np.arange(1, spec.year_len + 1, dtype=np.int32)
            if spec.moving_years is not None:
                payload["year"] = spec.moving_years.astype(np.int32)

        t_units = CF_TIME_UNITS
        t_cal = str(spec.attrs.get("calendar", "proleptic_gregorian"))
        if spec.det_time.size > 0 and any(k in self._grids for k in TS_VAR_NAMES):
            t_vals, t_units, t_cal = encode_cf_time_for_storage(spec.det_time)
            payload[spec.time_dim] = t_vals
            payload[f"{spec.time_dim}_yyyymmdd"] = dates_to_yyyymmdd(spec.det_time)

        rename = {
            "clim": "mclim",
            "thresh_high": "m90",
            "thresh_low": "m10",
            "intensity_ts": "mhw_ts",
        }
        for src_k, dst_k in rename.items():
            if src_k in self._grids:
                payload[dst_k] = self._grids[src_k]
        for extra_k in ("n_valid", "intensity_high_ts", "intensity_low_ts", *DIAGNOSTIC_NAMES):
            if extra_k in self._grids:
                payload[extra_k] = self._grids[extra_k]
        if "event_category_ts" in self._grids:
            payload["category_ts"] = self._grids["event_category_ts"]
            payload["event_category_ts"] = self._grids["event_category_ts"]
        elif "daily_category_ts" in self._grids:
            payload["category_ts"] = self._grids["daily_category_ts"]
        if "daily_category_ts" in self._grids:
            payload["daily_category_ts"] = self._grids["daily_category_ts"]
        for tname in TREND_VAR_NAMES:
            if tname in self._grids:
                payload[tname] = self._grids[tname]

        if spec.write_events and grid_offsets is not None:
            full_tbl = self._concat_events(empty_schema)
            full_mat, col_names = _build_detectc_matrix(full_tbl, spec.spatial_dims)
            del full_tbl
            payload["MHW"] = (full_mat, col_names, grid_offsets)
            payload["grid_offsets"] = grid_offsets

        meta_blob = {
            "format": "mat_detectc",
            "spatial_dims": list(spec.spatial_dims),
            "spatial_shape": list(spec.spatial_shape),
            "spatial_coords": _serialize_spatial_coords(spec.spatial_coords),
            "time_dim": spec.time_dim,
            "year_len": spec.year_len,
            "has_moving_years": spec.moving_years is not None,
            "time_units": t_units,
            "time_calendar": t_cal,
            "has_daily_category_ts": "daily_category_ts" in self._grids,
            "has_event_category_ts": "event_category_ts" in self._grids,
            "has_events": bool(spec.write_events and grid_offsets is not None),
            "metadata": spec.attrs,
        }
        meta_json = json.dumps(meta_blob, default=str)

        tmp_path = _staging_path(self.path, self)
        try:
            with h5py.File(str(tmp_path), "w", userblock_size=512) as fh:
                for name, value in payload.items():
                    if name == "MHW":
                        full_mat, col_names, offsets = value
                        cell_shape = spec.spatial_shape if spec.spatial_shape else (1, 1)

                        def _make_block(
                            refs_grp: Any,
                            key: str,
                            _offsets: np.ndarray = offsets,
                            _full_mat: np.ndarray = full_mat,
                        ) -> Any:
                            pixel = int(key.rsplit("_", 1)[1])
                            start, stop = int(_offsets[pixel]), int(_offsets[pixel + 1])
                            if stop <= start:
                                return None
                            return _write_mat_v73_dataset(refs_grp, key, _full_mat[start:stop])

                        _write_mat_v73_cell_dataset(fh, "MHW", cell_shape, _make_block)
                        _write_mat_v73_cell_dataset(
                            fh,
                            "MHW_columns",
                            (1, len(col_names)),
                            lambda refs_grp, key, _col_names=col_names: _write_mat_v73_char(
                                refs_grp, key, _col_names[int(key.rsplit("_", 1)[1])]
                            ),
                        )
                    else:
                        arr = np.asarray(value)
                        if arr.ndim == 1:
                            arr = arr.reshape(1, -1)
                        _write_mat_v73_dataset(fh, name, arr)
                _write_mat_v73_char(fh, "marine_extremes_meta_json", meta_json)
            _write_mat_v73_header(tmp_path)
            publish_staged_outputs(((tmp_path, self.path),))
        except BaseException:
            _cleanup_path(tmp_path)
            raise
        self.close()

def _decode_mat_v73_char(ds: Any) -> str:
    if ds.attrs.get("MATLAB_empty", 0):
        return ""
    units = np.asarray(ds[...]).reshape(-1).astype(np.uint16)
    return units.tobytes().decode("utf-16-le")

def _read_mat_v73_array(fh: Any, name: str) -> np.ndarray:
    ds = fh[name]
    cls = bytes(ds.attrs.get("MATLAB_class", b""))
    if ds.attrs.get("MATLAB_empty", 0):
        return _decode_matlab_empty(ds)
    if cls == b"char":
        return np.array(_decode_mat_v73_char(ds))
    return np.transpose(np.asarray(ds[...]))

def _read_mat_v73_cell(fh: Any, name: str) -> np.ndarray:
    refs = np.asarray(fh[name][...])
    out = np.empty(refs.shape[::-1], dtype=object)
    for idx in np.ndindex(refs.shape):
        target = fh[refs[idx]]
        cls = bytes(target.attrs.get("MATLAB_class", b""))
        if cls == b"canonical empty":
            out[idx[::-1]] = np.empty((0, 0), dtype=np.float64)
        elif target.attrs.get("MATLAB_empty", 0):
            out[idx[::-1]] = _decode_matlab_empty(target)
        elif cls == b"char":
            out[idx[::-1]] = _decode_mat_v73_char(target)
        else:
            out[idx[::-1]] = np.transpose(np.asarray(target[...]))
    return out

class _MatDetectcAdapter:
    def create_writer(self, path: Path, spec: OutputSpec, *, mem_bytes: int | None = None) -> _MatDetectcWriter:
        return _MatDetectcWriter(path, spec, mem_bytes=mem_bytes)

    def open(self, path: Path, *, events_in_memory: bool) -> tuple[xr.Dataset | None, EventCatalog | None, dict[str, Any], list[Any]]:
        import h5py

        fh = h5py.File(str(path), "r")
        try:
            blob = _mat_meta_blob(fh)
            mat = {name: _read_mat_v73_array(fh, name) for name in fh.keys() if name not in ("MHW", "#refs#")}
            if "MHW" in fh:
                mat["MHW"] = _read_mat_v73_cell(fh, "MHW")
                mat["MHW_columns"] = _read_mat_v73_cell(fh, "MHW_columns")
        finally:
            fh.close()
        metadata = blob["metadata"]
        cal, dres = blob["meta_calendar"], blob["date_resolution"]
        spatial_dims = tuple(blob.get("spatial_dims", []))
        spatial_shape = tuple(blob.get("spatial_shape", []))
        time_dim = str(blob.get("time_dim", "time"))
        has_mov = bool(blob.get("has_moving_years", False))
        spatial_coords = _deserialize_spatial_coords(blob.get("spatial_coords", {}))
        for d, n in zip(spatial_dims, spatial_shape, strict=False):
            if d not in spatial_coords:
                spatial_coords[d] = mat[d].reshape(-1) if d in mat else np.arange(n)

        coords: dict[str, Any] = dict(spatial_coords)
        if "doy" in mat:
            coords["doy"] = mat["doy"].reshape(-1)
        if has_mov and "year" in mat:
            coords["year"] = mat["year"].reshape(-1)
        if time_dim in mat:
            coords[time_dim] = cf_days_to_time(
                mat[time_dim],
                str(blob.get("time_units", CF_TIME_UNITS)),
                str(blob.get("time_calendar", "proleptic_gregorian")),
            )

        def _unwrap_mat(arr: np.ndarray, dims: tuple[str, ...]) -> xr.DataArray:
            a = np.asarray(arr)
            if len(dims) == 1 and a.ndim == 2 and a.shape[0] == 1:
                a = a.reshape(-1)
            elif len(dims) == 0:
                a = a.reshape(())
            return xr.DataArray(a, dims=dims)

        units_str = str(metadata.get("units", "")).strip()
        data_vars: dict[str, xr.DataArray] = {}
        clim_dims = (*spatial_dims, "year", "doy") if has_mov else (*spatial_dims, "doy")
        for mat_k, std_k in (("mclim", "clim"), ("m90", "thresh_high"), ("m10", "thresh_low"), ("n_valid", "n_valid")):
            if mat_k in mat:
                da_v = _unwrap_mat(mat[mat_k], clim_dims)
                da_v.attrs = grid_var_attrs(std_k, units_str)
                data_vars[std_k] = da_v
        ts_dims = (*spatial_dims, time_dim)
        if "mhw_ts" in mat:
            da_v = _unwrap_mat(mat["mhw_ts"], ts_dims)
            da_v.attrs = grid_var_attrs("intensity_ts", units_str)
            data_vars["intensity_ts"] = da_v
        for extra_k in ("intensity_high_ts", "intensity_low_ts", *DIAGNOSTIC_NAMES):
            if extra_k in mat:
                da_v = _unwrap_mat(mat[extra_k], ts_dims)
                da_v.attrs = grid_var_attrs(extra_k, units_str)
                data_vars[extra_k] = da_v
        if "daily_category_ts" in mat and blob.get("has_daily_category_ts", True):
            da_v = _unwrap_mat(mat["daily_category_ts"], ts_dims)
            da_v.attrs = grid_var_attrs("daily_category_ts", units_str)
            data_vars["daily_category_ts"] = da_v
        if "event_category_ts" in mat and blob.get("has_event_category_ts", True):
            da_v = _unwrap_mat(mat["event_category_ts"], ts_dims)
            da_v.attrs = grid_var_attrs("event_category_ts", units_str)
            data_vars["event_category_ts"] = da_v
        elif "category_ts" in mat and "daily_category_ts" not in data_vars and "event_category_ts" not in data_vars:
            da_v = _unwrap_mat(mat["category_ts"], ts_dims)
            da_v.attrs = grid_var_attrs("daily_category_ts", units_str)
            data_vars["daily_category_ts"] = da_v
        for trname in TREND_VAR_NAMES:
            if trname in mat:
                da_v = _unwrap_mat(mat[trname], spatial_dims)
                da_v.attrs = grid_var_attrs(trname, units_str)
                data_vars[trname] = da_v

        grids_ds = xr.Dataset(data_vars, coords=coords) if data_vars else None
        catalog = None
        if "MHW" in mat and "grid_offsets" in mat:
            tbl = _table_from_detectc_mat(mat, spatial_shape=spatial_shape, calendar=cal, date_resolution=dres)
            store = MemoryEventStore(tbl, calendar=cal, date_resolution=dres)
            catalog = _build_catalog_from_store(store, mat["grid_offsets"], spatial_dims, spatial_shape, spatial_coords)
        return grids_ds, catalog, metadata, []
