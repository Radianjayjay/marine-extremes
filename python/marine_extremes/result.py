"""Structured DetectResult container with strictly single-file persistence."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import xarray as xr

from marine_extremes import geography
from marine_extremes.catalog import SPATIAL_COLUMNS_ATTR, EventCatalog, unpack_spatial_columns


@dataclass
class DetectResult:
    """Unified output container for ``marine_extremes.detect()``."""

    events: EventCatalog | None
    clim: xr.DataArray | None = None
    thresh_high: xr.DataArray | None = None
    thresh_low: xr.DataArray | None = None
    n_valid: xr.DataArray | None = None
    intensity_ts: xr.DataArray | None = None
    intensity_high_ts: xr.DataArray | None = None
    intensity_low_ts: xr.DataArray | None = None
    daily_category_ts: xr.DataArray | None = None
    event_category_ts: xr.DataArray | None = None
    trend: xr.Dataset | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    out_path: Path | None = None
    _closers: list[Any] = field(default_factory=list, repr=False, compare=False)
    anomaly_ts: xr.DataArray | None = None
    standardized_anomaly_ts: xr.DataArray | None = None
    valid_ts: xr.DataArray | None = None
    exceedance_high_ts: xr.DataArray | None = None
    exceedance_low_ts: xr.DataArray | None = None
    event_high_ts: xr.DataArray | None = None
    event_low_ts: xr.DataArray | None = None

    def __post_init__(self) -> None:
        if self.events is not None:
            self.events.apply_persisted_metadata(
                roles=geography.unpack_coord_roles(self.metadata.get(geography.COORD_ROLES_ATTR)),
                spatial_columns=unpack_spatial_columns(self.metadata.get(SPATIAL_COLUMNS_ATTR)),
            )
        payload = self.metadata.pop("_geography", None)
        if payload is None:
            return
        dims = tuple(payload["dims"])
        grids = {k: v for k, v in vars(self).items() if isinstance(v, (xr.DataArray, xr.Dataset))}
        if self.events is not None:
            dims, shape = self.events.spatial_dims, self.events.spatial_shape
        elif grids:
            grid = next(iter(grids.values()))
            shape = tuple(grid.sizes[d] for d in dims)
        else:
            return
        geo = geography.unpack(payload, dims, shape)
        if self.events is not None:
            self.events.geographic_coords = geo
        for key, grid in grids.items():
            setattr(self, key, grid.assign_coords(geography.named_coords(geo, dims)))

    def close(self) -> None:
        """Release any open disk file handles held by lazily opened gridded arrays."""
        for obj in self._closers:
            try:
                obj.close()
            except Exception:
                pass
        self._closers.clear()

    def __enter__(self) -> DetectResult:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def __repr__(self) -> str:
        from marine_extremes.io import CLIM_VAR_NAMES, TS_VAR_NAMES

        grids = [k for k in (*CLIM_VAR_NAMES, *TS_VAR_NAMES, "trend") if getattr(self, k) is not None]
        storage = f"out_path={str(self.out_path)!r}" if self.out_path is not None else "in-memory"
        return f"DetectResult(\n  events={self.events!r},\n  grids={grids},\n  {storage}\n)"

    def to_dataset(self) -> xr.Dataset:
        """Bundle all present gridded DataArrays into a single ``xarray.Dataset``."""
        from marine_extremes.io import CLIM_VAR_NAMES, TS_VAR_NAMES

        data_vars = {k: arr for k in (*CLIM_VAR_NAMES, *TS_VAR_NAMES) if (arr := getattr(self, k)) is not None}
        if self.trend is not None:
            for k, v in self.trend.data_vars.items():
                data_vars[f"trend_{k}"] = v
        if clashes := sorted(set(data_vars) & {d for arr in data_vars.values() for d in arr.dims}):
            raise ValueError(
                f"Spatial dimension name(s) {clashes} collide with output variable names; "
                "rename the conflicting spatial dimension."
            )
        clean_attrs = {
            k: (int(v) if isinstance(v, bool) else (json.dumps(v, default=str) if isinstance(v, dict) else v))
            for k, v in self.metadata.items()
            if v is not None
        }
        return xr.Dataset(data_vars, attrs=clean_attrs)

    def save(
        self,
        path: str | Path,
        *,
        out_format: str | None = None,
        mat_layout: str = "v73",
    ) -> Path:
        """Save this result as ONE single self-contained file.

        Note: When overwriting ``self.out_path`` in place, lazy disk handles on ``self`` are
        closed prior to atomic replacement; reopen with ``marine_extremes.open(path)`` to read
        the updated file.
        """
        from marine_extremes.io import (
            TABULAR_ONLY_FORMATS,
            OutputSpec,
            align_out_suffix,
            open_file_writer,
            resolve_out_format,
        )
        from marine_extremes.runtime import parse_memory_limit
        from marine_extremes.streaming import estimate_max_tile_pixels, iter_spatial_tiles

        completion = self.metadata.get("shard_completion")
        if (
            isinstance(completion, dict)
            and completion.get("status") == "incomplete"
            and (completion.get("missing_shards") or completion.get("mismatched_shards"))
        ):
            raise ValueError(
                "Cannot export an incomplete sharded result as a standalone file "
                f"(missing shards={completion.get('missing_shards', [])}, "
                f"mismatched shards={completion.get('mismatched_shards', [])}). "
                "Finish or resume the remaining shards first."
            )

        out_file = Path(path)
        fmt = resolve_out_format(out_file, out_format=out_format, mat_layout=mat_layout)
        out_file = align_out_suffix(out_file, fmt, out_format)
        from marine_extremes.io.common import standalone_metadata, validate_save_target

        out_file = validate_save_target(out_file, fmt=fmt)

        if fmt in TABULAR_ONLY_FORMATS:
            if self.events is None:
                raise ValueError(f"Cannot save format '{fmt}' because DetectResult.events is None.")
            return self.events.save(out_file, fmt=fmt, mat_layout=mat_layout, metadata=standalone_metadata(self.metadata))

        spec, grid_sources = OutputSpec.from_result(self, fmt)
        same_target = self.out_path is not None and out_file.resolve() == self.out_path.resolve()
        grid_offsets = self.events.grid_offsets.copy() if self.events is not None else None

        mem_bytes = parse_memory_limit("auto")
        writer = open_file_writer(out_file, fmt, spec, mem_bytes=mem_bytes)
        n_int_arrays = sum(1 for v in (self.intensity_ts, self.intensity_high_ts, self.intensity_low_ts) if v is not None)
        max_tile = (
            estimate_max_tile_pixels(
                min(mem_bytes, parse_memory_limit("512MB")),
                0,
                int(spec.det_time.size),
                return_clim=spec.has_clim,
                return_intensity_ts=n_int_arrays > 0,
                return_daily_category_ts=spec.write_daily_category_ts,
                return_event_category_ts=spec.write_event_category_ts,
                return_diagnostics=bool(spec.diagnostic_names),
                moving_n_years=int(spec.moving_years.size) if spec.moving_years is not None else 0,
                year_len=spec.year_len,
                clim_itemsize=spec.clim_dtype.itemsize,
                intensity_itemsize=spec.intensity_dtype.itemsize,
                n_intensity_arrays=n_int_arrays,
                n_event_dirs=0,  # save() streams events; it never runs event detection.
            )
            if spec.spatial_dims
            else 1
        )
        try:
            for tile in iter_spatial_tiles(spec.spatial_dims, spec.spatial_shape, max_tile):
                for gname, gda, target_dims in grid_sources:
                    sub = gda.isel(tile.isel_dict) if spec.spatial_dims else gda
                    if target_dims and tuple(sub.dims) != target_dims:
                        sub = sub.transpose(*target_dims)
                    gextra = len(target_dims) - len(spec.spatial_dims)
                    writer.write_grid_tile(gname, tile, np.asarray(sub.values), gextra)

            ev_schema = None
            if self.events is not None:
                for part in self.events.iter_chunks():
                    if ev_schema is None:
                        ev_schema = part.schema
                    writer.write_events_table(part)

            if same_target:
                self.close()
            writer.finalize(ev_schema, grid_offsets)
        finally:
            writer.close()
        return out_file

    def to_mat(self, path: str | Path, layout: str = "v73") -> Path:
        """Export a single standalone MATLAB v7.3 ``.mat`` file (``'v73'`` default or ``'detectc'`` cell)."""
        return self.save(path, out_format="mat", mat_layout=layout)

    def summary(self, *, chunk_rows: int = 200_000) -> dict[str, Any]:
        """Return bounded-chunk summary metrics without loading the full catalog into memory."""
        if self.events is None:
            raise ValueError("DetectResult contains no event catalog.")
        return {
            "out_path": str(self.out_path) if self.out_path is not None else None,
            "metadata": dict(self.metadata),
            **self.events.summary(chunk_rows=chunk_rows),
        }

    @classmethod
    def open(
        cls,
        path: str | Path,
        events_in_memory: bool = False,
        *,
        allow_incomplete: bool = False,
        dtype: dict[str, Any] | None = None,
        keep_default_na: bool | None = None,
    ) -> DetectResult:
        """Reopen an output, optionally exposing a partial sharded Zarr store or CSV dtype overrides."""
        from marine_extremes.io import CLIM_VAR_NAMES, TREND_VAR_KEYS, TS_VAR_NAMES, open_single_file
        from marine_extremes.io.common import detect_file_format

        p = Path(path)
        fmt = detect_file_format(p)
        if (dtype is not None or keep_default_na is not None) and fmt != "csv":
            raise ValueError("dtype and keep_default_na are supported only when opening CSV event tables.")
        if fmt == "zarr":
            from marine_extremes.io.zarr import _ZarrAdapter

            ds, events, metadata, closers = _ZarrAdapter().open(
                p, events_in_memory=events_in_memory, allow_incomplete=allow_incomplete
            )
        else:
            if allow_incomplete:
                raise ValueError("allow_incomplete=True is supported only for sharded Zarr stores.")
            if fmt == "csv" and (dtype is not None or keep_default_na is not None):
                from marine_extremes.io.tabular import _CsvAdapter

                ds, events, metadata, closers = _CsvAdapter().open(
                    p, events_in_memory=events_in_memory, dtype=dtype, keep_default_na=keep_default_na
                )
            else:
                ds, events, metadata, closers = open_single_file(p, events_in_memory=events_in_memory)

        grids = {} if ds is None else {k: ds[k] for k in (*CLIM_VAR_NAMES, *TS_VAR_NAMES) if k in ds}
        trend_vars = {} if ds is None else {short: ds[full] for short, full in TREND_VAR_KEYS if full in ds}
        return cls(
            events=events,
            **grids,
            trend=xr.Dataset(trend_vars) if trend_vars else None,
            metadata=metadata,
            out_path=p,
            _closers=closers,
        )

    @classmethod
    def _open_zarr_shard(cls, path: str | Path, shard_index: int, *, events_in_memory: bool = False) -> DetectResult:
        """Internal worker reopen verifying only one shard's marker/companion (avoids O(N^2) hashing)."""
        from marine_extremes.io import CLIM_VAR_NAMES, TREND_VAR_KEYS, TS_VAR_NAMES
        from marine_extremes.io.zarr import _ZarrAdapter

        p = Path(path)
        ds, events, metadata, closers = _ZarrAdapter().open(
            p, events_in_memory=events_in_memory, allow_incomplete=True, shard_index=shard_index
        )
        bounds = metadata["zarr_shard_bounds"][shard_index]
        outer = metadata["zarr_grid_spec"]["spatial_dims"][0]
        if ds is not None:
            # Restore full-grid geographic coordinates before taking this worker's slice.
            ds = geography.restore_coords(ds).isel({outer: slice(bounds["outer_start"], bounds["outer_end"])})
            metadata.pop("_geography", None)
        grids = {} if ds is None else {k: ds[k] for k in (*CLIM_VAR_NAMES, *TS_VAR_NAMES) if k in ds}
        trend_vars = {} if ds is None else {short: ds[full] for short, full in TREND_VAR_KEYS if full in ds}
        return cls(
            events=events,
            **grids,
            trend=xr.Dataset(trend_vars) if trend_vars else None,
            metadata=metadata,
            out_path=p,
            _closers=closers,
        )
