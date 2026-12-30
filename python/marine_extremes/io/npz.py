"""NumPy .npz format adapter (allow_pickle=False)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import xarray as xr

from marine_extremes.calendar import CF_TIME_UNITS, cf_days_to_time, encode_cf_time_for_storage
from marine_extremes.catalog import EventCatalog, decode_event_column, is_str_dtype, to_str_list
from marine_extremes.io.common import (
    CLIM_VAR_NAMES,
    TREND_VAR_NAMES,
    TS_VAR_NAMES,
    OutputSpec,
    _cleanup_path,
    _encode_event_col_numpy,
    _staging_path,
    grid_var_attrs,
    publish_staged_outputs,
)
from marine_extremes.io.sinks import _BufferedGridWriter


class _NpzWriter(_BufferedGridWriter):
    def finalize(self, empty_schema: pa.Schema | None, grid_offsets: np.ndarray | None) -> None:
        spec = self.spec
        payload: dict[str, Any] = dict(self._grids)
        for d, vals in spec.spatial_coords.items():
            carr = np.asarray(vals)
            payload[f"coord__{d}"] = np.asarray(to_str_list(carr.tolist()), dtype=str) if is_str_dtype(carr.dtype) else carr

        if any(k in self._grids for k in CLIM_VAR_NAMES):
            payload["doy"] = np.arange(1, spec.year_len + 1, dtype=np.int32)
            if spec.moving_years is not None:
                payload["year"] = spec.moving_years.astype(np.int32)

        t_units = CF_TIME_UNITS
        t_cal = str(spec.attrs.get("calendar", "proleptic_gregorian"))
        if spec.det_time.size > 0 and any(k in self._grids for k in TS_VAR_NAMES):
            t_vals, t_units, t_cal = encode_cf_time_for_storage(spec.det_time)
            payload[f"coord__{spec.time_dim}"] = t_vals

        event_cols_order: list[str] = []
        if spec.write_events and grid_offsets is not None:
            full_tbl = self._concat_events(empty_schema)
            payload["grid_offsets"] = grid_offsets
            for fld in full_tbl.schema:
                event_cols_order.append(fld.name)
                payload[f"event__{fld.name}"] = _encode_event_col_numpy(fld, full_tbl.column(fld.name), bool_dtype=np.bool_)
            del full_tbl

        meta_blob = {
            "format": "npz",
            "spatial_dims": list(spec.spatial_dims),
            "spatial_shape": list(spec.spatial_shape),
            "time_dim": spec.time_dim,
            "year_len": spec.year_len,
            "has_moving_years": spec.moving_years is not None,
            "time_units": t_units,
            "time_calendar": t_cal,
            "has_events": bool(spec.write_events and grid_offsets is not None),
            "event_columns": event_cols_order,
            "metadata": spec.attrs,
        }
        payload["marine_extremes_meta_json"] = np.frombuffer(json.dumps(meta_blob, default=str).encode("utf-8"), dtype=np.uint8)

        tmp_path = _staging_path(self.path, self)
        try:
            with open(tmp_path, "wb") as fh:
                np.savez_compressed(fh, **payload)
            publish_staged_outputs(((tmp_path, self.path),))
        except BaseException:
            _cleanup_path(tmp_path)
            raise
        self.close()


class _NpzAdapter:
    def create_writer(self, path: Path, spec: OutputSpec, *, mem_bytes: int | None = None) -> _NpzWriter:
        return _NpzWriter(path, spec, mem_bytes=mem_bytes)

    def open(self, path: Path, *, events_in_memory: bool) -> tuple[xr.Dataset | None, EventCatalog | None, dict[str, Any], list[Any]]:
        with np.load(path, allow_pickle=False) as npz:
            blob = json.loads(bytes(npz["marine_extremes_meta_json"].tobytes()).decode("utf-8"))
            metadata = blob.get("metadata", {})
            cal = metadata.get("calendar") or blob.get("time_calendar")
            dres = metadata.get("date_resolution")
            spatial_dims = tuple(blob.get("spatial_dims", []))
            spatial_shape = tuple(blob.get("spatial_shape", []))
            time_dim = str(blob.get("time_dim", "time"))
            has_mov = bool(blob.get("has_moving_years", False))
            spatial_coords = {d: npz[f"coord__{d}"] for d in spatial_dims if f"coord__{d}" in npz.files}

            coords: dict[str, Any] = dict(spatial_coords)
            if "doy" in npz.files:
                coords["doy"] = npz["doy"]
            if has_mov and "year" in npz.files:
                coords["year"] = npz["year"]
            if f"coord__{time_dim}" in npz.files:
                coords[time_dim] = cf_days_to_time(
                    npz[f"coord__{time_dim}"],
                    str(blob.get("time_units", CF_TIME_UNITS)),
                    str(blob.get("time_calendar", "proleptic_gregorian")),
                )

            units_str = str(metadata.get("units", "")).strip()
            clim_dims = (*spatial_dims, "year", "doy") if has_mov else (*spatial_dims, "doy")
            ts_dims = (*spatial_dims, time_dim)
            data_vars: dict[str, xr.DataArray] = {}
            for names, dims in ((CLIM_VAR_NAMES, clim_dims), (TS_VAR_NAMES, ts_dims), (TREND_VAR_NAMES, spatial_dims)):
                for vname in names:
                    if vname in npz.files:
                        arr = np.asarray(npz[vname])
                        if not dims:
                            arr = arr.reshape(())
                        data_vars[vname] = xr.DataArray(arr, dims=dims, name=vname, attrs=grid_var_attrs(vname, units_str))
            grids_ds = xr.Dataset(data_vars, coords=coords) if data_vars else None

            catalog = None
            if blob.get("has_events") and "grid_offsets" in npz.files:
                cols = {
                    cname: decode_event_column(cname, npz[f"event__{cname}"], calendar=cal, date_resolution=dres)
                    for cname in blob.get("event_columns", [])
                    if f"event__{cname}" in npz.files
                }
                catalog = EventCatalog(
                    pa.table(cols),
                    npz["grid_offsets"],
                    spatial_dims,
                    spatial_shape,
                    spatial_coords,
                    calendar=cal,
                    date_resolution=dres,
                )
            return grids_ds, catalog, metadata, []
