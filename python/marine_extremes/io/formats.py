"""Output format names, suffix alignment, and file-format detection."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

OutFormat = Literal["netcdf", "mat", "mat_detectc", "zarr", "npz", "parquet", "feather", "csv", "csv_entries"]
MatLayout = Literal["v73", "detectc"]

GRID_CAPABLE_FORMATS: frozenset[str] = frozenset({"netcdf", "mat", "mat_detectc", "zarr", "npz"})
TABULAR_ONLY_FORMATS: frozenset[str] = frozenset({"parquet", "feather", "csv", "csv_entries"})

_EXT_TO_FORMAT: dict[str, OutFormat] = {
    ".nc": "netcdf",
    ".nc4": "netcdf",
    ".cdf": "netcdf",
    ".mat": "mat",
    ".zarr": "zarr",
    ".npz": "npz",
    ".parquet": "parquet",
    ".pq": "parquet",
    ".feather": "feather",
    ".ipc": "feather",
    ".csv": "csv",
}

# ============================================================================
# Format normalization & magic-byte detection
# ============================================================================

def normalize_mat_layout(mat_layout: str) -> MatLayout:
    lay = str(mat_layout).lower()
    if lay in ("v73", "hdf5", "struct"):
        return "v73"
    if lay in ("detectc", "cell"):
        return "detectc"
    raise ValueError(f"Unsupported mat_layout='{mat_layout}'. Expected 'v73' or 'detectc'.")

def resolve_out_format(
    path: str | Path,
    out_format: str | None = None,
    mat_layout: str = "v73",
) -> OutFormat:
    """Resolve single-file output format from explicit ``out_format`` or file extension."""
    lay = normalize_mat_layout(mat_layout)
    if out_format is not None:
        f = str(out_format).lower().lstrip(".")
        mat_fmt: OutFormat = "mat_detectc" if lay == "detectc" else "mat"
        aliases: dict[str, OutFormat] = {
            k: v for ks, v in (
                (("netcdf", "nc", "nc4", "netcdf4"), "netcdf"), (("mat", "mat73", "matlab"), mat_fmt),
                (("mat_detectc", "mat_cell", "detectc"), "mat_detectc"), (("zarr",), "zarr"),
                (("npz", "numpy"), "npz"), (("parquet", "pq"), "parquet"),
                (("feather", "ipc", "arrow"), "feather"), (("csv",), "csv"),
                (("csv_entries", "entries"), "csv_entries"),
            ) for k in ks
        }
        if f in aliases:
            return aliases[f]
        raise ValueError(
            f"Unsupported out_format='{out_format}'. Supported formats: "
            "'netcdf' (.nc), 'mat' (.mat v7.3), 'mat_detectc' (.mat v7.3 cell), 'zarr' (.zarr), "
            "'npz' (.npz), 'parquet' (.parquet), 'feather' (.feather), 'csv' (.csv), 'csv_entries' (.csv)."
        )

    suffix = Path(path).suffix.lower()
    if suffix not in _EXT_TO_FORMAT:
        raise ValueError(
            f"Cannot infer output format from path '{path}'. "
            "Use a supported extension (.nc, .mat, .zarr, .npz, .parquet, .feather, .csv) "
            "or specify out_format explicitly."
        )
    fmt = _EXT_TO_FORMAT[suffix]
    return "mat_detectc" if (fmt == "mat" and lay == "detectc") else fmt

_FORMAT_TO_EXT: dict[OutFormat, str] = {
    "netcdf": ".nc",
    "mat": ".mat",
    "mat_detectc": ".mat",
    "zarr": ".zarr",
    "npz": ".npz",
    "parquet": ".parquet",
    "feather": ".feather",
    "csv": ".csv",
    "csv_entries": ".csv",
}

def align_out_suffix(path: Path, fmt: OutFormat, out_format: str | None) -> Path:
    """With an explicit out_format, make the extension match so name and content agree."""
    if out_format is None or not str(path).strip() or not path.name:
        return path
    ext, suffix = _FORMAT_TO_EXT[fmt], path.suffix.lower()
    if suffix == ext:
        return path
    return path.with_suffix(ext) if suffix in _EXT_TO_FORMAT else path.with_name(path.name + ext)

def detect_file_format(path: Path) -> OutFormat:
    """Detect format of an existing marine-extremes output using magic bytes, Zarr markers, or extension."""
    if not path.exists():
        raise FileNotFoundError(f"Output path does not exist: {path}")
    if path.is_dir():
        if (path / "zarr.json").exists() or (path / ".zgroup").exists():
            return "zarr"
        raise IsADirectoryError(
            f"Expected a marine-extremes output file or .zarr store, got plain directory '{path}'."
        )
    with open(path, "rb") as fh:
        head = fh.read(16)
    if head.startswith(b"MATLAB 5.0"):
        raise ValueError(
            f"'{path}' is a legacy MATLAB v5 file; marine-extremes reads only v7.3 .mat files. "
            "Re-run detection to produce a v7.3 file, or convert it in MATLAB: "
            "load the file, then save(..., '-v7.3')."
        )
    for magic, fmt in (
        (b"PAR1", "parquet"),
        (b"ARROW1", "feather"),
        (b"PK\x03\x04", "npz"),
        (b"\x89HDF\r\n\x1a\n", "netcdf"),
        (b"CDF", "netcdf"),
    ):
        if head.startswith(magic):
            return fmt  # type: ignore[return-value]
    if head.startswith(b"MATLAB 7.3"):
        import h5py

        try:
            with h5py.File(str(path), "r") as fh:
                if "MHW" in fh and "marine_extremes_meta_json" in fh:
                    return "mat_detectc"
        except OSError:
            pass
        return "mat"
    suffix = path.suffix.lower()
    if suffix in _EXT_TO_FORMAT:
        return _EXT_TO_FORMAT[suffix]
    raise ValueError(f"Unable to detect marine-extremes file format for '{path}'.")
