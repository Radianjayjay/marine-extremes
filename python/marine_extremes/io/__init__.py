"""Single-file persistence subpackage: OutputSpec, ResultSink seam, and format adapters."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import xarray as xr

from marine_extremes.catalog import EventCatalog
from marine_extremes.io.common import (
    ALL_GRID_VAR_NAMES,
    CATEGORY_MISSING,
    CLIM_VAR_NAMES,
    GRID_CAPABLE_FORMATS,
    TABULAR_ONLY_FORMATS,
    TREND_VAR_KEYS,
    TREND_VAR_NAMES,
    TS_VAR_NAMES,
    MatLayout,
    OutFormat,
    OutputSpec,
    _cleanup_path,
    _compute_bounded_chunks,
    _FileWriter,
    _fmt_bytes,
    _replace_directory,
    _staging_path,
    align_out_suffix,
    detect_file_format,
    grid_var_attrs,
    normalize_mat_layout,
    resolve_out_format,
)
from marine_extremes.io.matlab import _MatDetectcAdapter, _MatDetectcWriter, _MatV73Adapter, _MatV73Writer
from marine_extremes.io.netcdf import ClimSideWriter, _NetCDFAdapter, _NetCDFWriter
from marine_extremes.io.npz import _NpzAdapter, _NpzWriter
from marine_extremes.io.sinks import (
    FileResultSink,
    InMemoryResultSink,
    _BaseResultSink,
    _BufferedGridWriter,
    create_result_sink,
)
from marine_extremes.io.tabular import (
    _CsvAdapter,
    _CsvEntriesAdapter,
    _CsvEntriesWriter,
    _FeatherAdapter,
    _ParquetAdapter,
    _TabularWriter,
)
from marine_extremes.io.zarr import _ZarrAdapter, _ZarrRegionWriter, _ZarrWriter

_FORMAT_ADAPTERS: dict[OutFormat, Any] = {
    "netcdf": _NetCDFAdapter(),
    "mat": _MatV73Adapter(),
    "mat_detectc": _MatDetectcAdapter(),
    "zarr": _ZarrAdapter(),
    "npz": _NpzAdapter(),
    "parquet": _ParquetAdapter(),
    "feather": _FeatherAdapter(),
    "csv": _CsvAdapter(),
    "csv_entries": _CsvEntriesAdapter(),
}


def open_file_writer(path: Path, fmt: OutFormat, spec: OutputSpec, *, mem_bytes: int | None = None) -> _FileWriter:
    """Create a format-specific single-file writer from a compact OutputSpec."""
    if fmt not in _FORMAT_ADAPTERS:
        raise ValueError(f"Unsupported single-file format: {fmt}")
    if fmt in ("mat_detectc", "npz", "csv_entries"):
        return _FORMAT_ADAPTERS[fmt].create_writer(path, spec, mem_bytes=mem_bytes)
    return _FORMAT_ADAPTERS[fmt].create_writer(path, spec)


def open_single_file(
    path: str | Path,
    *,
    events_in_memory: bool = False,
) -> tuple[xr.Dataset | None, EventCatalog | None, dict[str, Any], list[Any]]:
    """Open any single-file ``marine-extremes`` output into ``(grids_ds, EventCatalog | None, metadata, closers)``."""
    p = Path(path)
    fmt = detect_file_format(p)
    return _FORMAT_ADAPTERS[fmt].open(p, events_in_memory=events_in_memory)


__all__ = [
    "ALL_GRID_VAR_NAMES",
    "CATEGORY_MISSING",
    "CLIM_VAR_NAMES",
    "GRID_CAPABLE_FORMATS",
    "TABULAR_ONLY_FORMATS",
    "TREND_VAR_KEYS",
    "TREND_VAR_NAMES",
    "TS_VAR_NAMES",
    "ClimSideWriter",
    "FileResultSink",
    "InMemoryResultSink",
    "MatLayout",
    "OutFormat",
    "OutputSpec",
    "_BaseResultSink",
    "_BufferedGridWriter",
    "_CsvAdapter",
    "_CsvEntriesAdapter",
    "_CsvEntriesWriter",
    "_FeatherAdapter",
    "_FileWriter",
    "_FORMAT_ADAPTERS",
    "_MatDetectcAdapter",
    "_MatDetectcWriter",
    "_MatV73Adapter",
    "_MatV73Writer",
    "_NetCDFAdapter",
    "_NetCDFWriter",
    "_NpzAdapter",
    "_NpzWriter",
    "_ParquetAdapter",
    "_TabularWriter",
    "_ZarrAdapter",
    "_ZarrRegionWriter",
    "_ZarrWriter",
    "_cleanup_path",
    "_compute_bounded_chunks",
    "_fmt_bytes",
    "_replace_directory",
    "_staging_path",
    "align_out_suffix",
    "create_result_sink",
    "detect_file_format",
    "grid_var_attrs",
    "normalize_mat_layout",
    "open_file_writer",
    "open_single_file",
    "resolve_out_format",
]
