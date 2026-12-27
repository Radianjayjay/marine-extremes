"""Shared persistence constants, OutputSpec, staging helpers, and format resolution."""

from __future__ import annotations

import base64
import json
import math
import os
import re
import shutil
import time
import uuid
import zlib
from collections.abc import Callable, Container, Iterable, Iterator
from contextlib import ExitStack, contextmanager, nullcontext
from contextvars import ContextVar
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, Protocol

import numpy as np
import pyarrow as pa
import xarray as xr

from marine_extremes import _core, geography
from marine_extremes.calendar import dates_to_yyyymmdd
from marine_extremes.catalog import DATE_EVENT_COLS, encode_event_type_codes, is_str_dtype, to_str_list
from marine_extremes.streaming import SpatialTile

if TYPE_CHECKING:
    from marine_extremes.result import DetectResult

CATEGORY_MISSING: int = int(_core.CATEGORY_MISSING)

OutFormat = Literal["netcdf", "mat", "mat_detectc", "zarr", "npz", "parquet", "feather", "csv", "csv_entries"]
MatLayout = Literal["v73", "detectc"]

GRID_CAPABLE_FORMATS: frozenset[str] = frozenset({"netcdf", "mat", "mat_detectc", "zarr", "npz"})
TABULAR_ONLY_FORMATS: frozenset[str] = frozenset({"parquet", "feather", "csv", "csv_entries"})

TREND_VAR_KEYS: tuple[tuple[str, str], ...] = (
    ("intercept", "trend_intercept"),
    ("slope_per_step", "trend_slope_per_step"),
    ("quadratic_per_step2", "trend_quadratic_per_step2"),
)
CLIM_VAR_NAMES: tuple[str, ...] = ("clim", "thresh_high", "thresh_low", "n_valid")
DIAGNOSTIC_NAMES: tuple[str, ...] = (
    "anomaly_ts",
    "standardized_anomaly_ts",
    "valid_ts",
    "exceedance_high_ts",
    "exceedance_low_ts",
    "event_high_ts",
    "event_low_ts",
)
TS_VAR_NAMES: tuple[str, ...] = (
    "intensity_ts",
    "intensity_high_ts",
    "intensity_low_ts",
    "daily_category_ts",
    "event_category_ts",
    *DIAGNOSTIC_NAMES,
)
TREND_VAR_NAMES: tuple[str, ...] = tuple(full for _, full in TREND_VAR_KEYS)
ALL_GRID_VAR_NAMES: frozenset[str] = frozenset((*CLIM_VAR_NAMES, *TS_VAR_NAMES, *TREND_VAR_NAMES))

_GRID_VAR_META: dict[str, tuple[str, str, bool]] = {
    "clim": ("Seasonal climatology", "Baseline seasonal climatology computed per calendar day-of-year or month.", True),
    "thresh_high": ("Upper extreme threshold", "Upper percentile or fixed threshold defining high extreme events (e.g., MHWs).", True),
    "thresh_low": ("Lower extreme threshold", "Lower percentile or fixed threshold defining low extreme events (e.g., MCSs).", True),
    "n_valid": ("Valid climatology sample count", "Number of finite observations contributing to each day-of-year (or month) climatology window.", False),
    "intensity_ts": ("Combined extreme event intensity anomaly (value - clim)", "Hobday-convention intensity anomaly (value - clim) inside active high or low events; 0.0 on non-event active steps, NaN on land/missing (active exceedance overrides opposite-tail gaps; high wins on gap ties).", True),
    "intensity_high_ts": ("High extreme event intensity anomaly (value - clim)", "Hobday-convention intensity anomaly (value - clim) inside active upper-tail events (e.g., MHWs); 0.0 on non-event active steps, NaN on land/missing.", True),
    "intensity_low_ts": ("Low extreme event intensity anomaly (value - clim)", "Hobday-convention intensity anomaly (value - clim) inside active lower-tail events (e.g., MCSs, negative values); 0.0 on non-event active steps, NaN on land/missing/masked.", True),
    "daily_category_ts": ("Daily Hobday event severity category", "+1..+4 high Cat I-IV, -1..-4 low Cat I-IV, 0 normal, -128 missing", False),
    "event_category_ts": ("Event peak severity category", "Event peak category (+1..+4 high, -1..-4 low) mapped across event span; 0 normal, -128 missing", False),
    "anomaly_ts": ("Input anomaly", "Input value minus seasonal baseline before event selection.", True),
    "standardized_anomaly_ts": ("Standardized input anomaly", "Anomaly centered and scaled over finite detection-period samples (ddof=0).", False),
    "valid_ts": ("Valid input step", "1 when finite input and seasonal value exist before padding; otherwise 0.", False),
    "exceedance_high_ts": ("High threshold exceedance", "1 where the high threshold is exceeded; otherwise 0.", False),
    "exceedance_low_ts": ("Low threshold exceedance", "1 where the low threshold is exceeded; otherwise 0.", False),
    "event_high_ts": ("High event membership", "1 within a high event including merged gaps; otherwise 0.", False),
    "event_low_ts": ("Low event membership", "1 within a low event including merged gaps; otherwise 0.", False),
    "trend_intercept": ("Detrended baseline OLS intercept", "Ordinary least-squares intercept fitted per pixel before climatology computation.", True),
    "trend_slope_per_step": ("Detrended baseline linear slope per step", "Ordinary least-squares linear trend per time step.", True),
    "trend_quadratic_per_step2": ("Detrended baseline quadratic coefficient per step squared", "Ordinary least-squares quadratic trend coefficient per squared step.", True),
}

def grid_var_attrs(name: str, units: str = "") -> dict[str, Any]:
    """Build CF-friendly long_name, description, optional units, and category sentinel attributes."""
    meta = _GRID_VAR_META.get(name)
    if meta is None:
        return {}
    long_name, desc, has_units = meta
    attrs: dict[str, Any] = {"long_name": long_name, "description": desc}
    clean_u = units.strip()
    if has_units and clean_u:
        if name == "trend_slope_per_step":
            attrs["units"] = f"{clean_u} step-1"
        elif name == "trend_quadratic_per_step2":
            attrs["units"] = f"{clean_u} step-2"
        else:
            attrs["units"] = clean_u
    if name in DIAGNOSTIC_NAMES[1:]:
        attrs["units"] = "1"
    if name in ("daily_category_ts", "event_category_ts"):
        attrs["missing_value_code"] = CATEGORY_MISSING
    return attrs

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

_NP_TO_MATLAB_CLASS: dict[np.dtype, bytes] = {
    np.dtype(t): c
    for t, c in (
        (np.float64, b"double"), (np.float32, b"single"), (np.int8, b"int8"),
        (np.uint8, b"uint8"), (np.int16, b"int16"), (np.uint16, b"uint16"),
        (np.int32, b"int32"), (np.uint32, b"uint32"), (np.int64, b"int64"),
        (np.uint64, b"uint64"), (np.bool_, b"logical"),
    )
}
_MATLAB_CLASS_TO_NP: dict[bytes, np.dtype] = {v: k for k, v in _NP_TO_MATLAB_CLASS.items()}

# ============================================================================
# Canonical OutputSpec & shared staging / codec helpers
# ============================================================================

@dataclass(frozen=True)
class OutputSpec:
    """Compact specification replacing wide 19-parameter persistence constructors."""

    spatial_dims: tuple[str, ...]
    spatial_shape: tuple[int, ...]
    spatial_coords: dict[str, np.ndarray]
    det_time: np.ndarray = field(default_factory=lambda: np.array([], dtype="datetime64[ns]"))
    time_dim: str = "time"
    year_len: int = 366
    moving_years: np.ndarray | None = None
    write_clim: bool = False
    write_thresh_high: bool = False
    write_thresh_low: bool = False
    write_n_valid: bool = False
    clim_dtype: np.dtype = field(default_factory=lambda: np.dtype(np.float64))
    write_intensity_ts: bool = False
    write_intensity_high_ts: bool = False
    write_intensity_low_ts: bool = False
    intensity_dtype: np.dtype = field(default_factory=lambda: np.dtype(np.float64))
    write_daily_category_ts: bool = False
    write_event_category_ts: bool = False
    diagnostic_names: tuple[str, ...] = ()
    write_trend: bool = False
    write_events: bool = True
    events_dtype: np.dtype = field(default_factory=lambda: np.dtype(np.float64))
    attrs: dict[str, Any] = field(default_factory=dict)
    event_pixel_base: int = 0
    event_spatial_shape: tuple[int, ...] | None = None
    event_spatial_coords: dict[str, np.ndarray] | None = None
    zarr_region_outer_start: int | None = None
    zarr_region_events_path: Path | None = None
    defer_publish: bool = False
    staged_clim: Path | None = None

    def __post_init__(self) -> None:
        # A spatial dim sharing a name with an output variable or a generated dim silently drops that variable.
        specs = self.grid_var_specs()
        generated = ({"doy", "year"} & set(self.clim_dims)) if self.has_clim else set()
        generated |= {self.time_dim} if self.has_ts else set()
        taken = {name for name, *_ in specs} | generated | {d for _, dims, *_ in specs for d in dims if d not in self.spatial_dims}
        if clashes := sorted(set(self.spatial_dims) & taken):
            raise ValueError(
                f"Spatial dimension name(s) {clashes} collide with output variable or dimension names; "
                "rename the conflicting spatial dimension."
            )

    @property
    def total_pixels(self) -> int:
        return int(math.prod(self.spatial_shape)) if self.spatial_shape else 1

    @property
    def has_clim(self) -> bool:
        return self.write_clim or self.write_thresh_high or self.write_thresh_low or self.write_n_valid

    @property
    def has_ts(self) -> bool:
        return bool(
            self.write_intensity_ts or self.write_intensity_high_ts or self.write_intensity_low_ts
            or self.write_daily_category_ts or self.write_event_category_ts or self.diagnostic_names
        ) and self.det_time.size > 0

    @property
    def has_grids(self) -> bool:
        return self.has_clim or self.has_ts or self.write_trend

    @property
    def clim_extra_ndims(self) -> int:
        return 2 if self.moving_years is not None else 1

    @property
    def clim_dims(self) -> tuple[str, ...]:
        return (*self.spatial_dims, "year", "doy") if self.moving_years is not None else (*self.spatial_dims, "doy")

    @property
    def clim_shape(self) -> tuple[int, ...]:
        if self.moving_years is not None:
            return (*self.spatial_shape, int(self.moving_years.shape[0]), int(self.year_len))
        return (*self.spatial_shape, int(self.year_len))

    @property
    def ts_dims(self) -> tuple[str, ...]:
        return (*self.spatial_dims, self.time_dim)

    @property
    def ts_shape(self) -> tuple[int, ...]:
        return (*self.spatial_shape, int(self.det_time.shape[0]))

    def grid_var_specs(self) -> list[tuple[str, tuple[str, ...], tuple[int, ...], np.dtype, Any]]:
        """Canonical ordered list of (name, dims, shape, dtype, fill_value) to persist."""
        out: list[tuple[str, tuple[str, ...], tuple[int, ...], np.dtype, Any]] = []
        if self.has_clim:
            for flag, name in (
                (self.write_clim, "clim"),
                (self.write_thresh_high, "thresh_high"),
                (self.write_thresh_low, "thresh_low"),
            ):
                if flag:
                    out.append((name, self.clim_dims, self.clim_shape, np.dtype(self.clim_dtype), np.nan))
            if self.write_n_valid:
                out.append(("n_valid", self.clim_dims, self.clim_shape, np.dtype(np.int32), np.int32(0)))
        if self.has_ts:
            for flag, name in (
                (self.write_intensity_ts, "intensity_ts"),
                (self.write_intensity_high_ts, "intensity_high_ts"),
                (self.write_intensity_low_ts, "intensity_low_ts"),
            ):
                if flag:
                    out.append((name, self.ts_dims, self.ts_shape, np.dtype(self.intensity_dtype), np.nan))
            if self.write_daily_category_ts:
                out.append(("daily_category_ts", self.ts_dims, self.ts_shape, np.dtype(np.int8), np.int8(CATEGORY_MISSING)))
            if self.write_event_category_ts:
                out.append(("event_category_ts", self.ts_dims, self.ts_shape, np.dtype(np.int8), np.int8(CATEGORY_MISSING)))
            if self.diagnostic_names:
                out.extend((name, self.ts_dims, self.ts_shape,
                    np.dtype(self.intensity_dtype) if i < 2 else np.dtype(np.int8),
                    np.nan if i < 2 else np.int8(0)) for i, name in enumerate(DIAGNOSTIC_NAMES) if name in self.diagnostic_names)
        if self.write_trend:
            for name in TREND_VAR_NAMES:
                out.append((name, self.spatial_dims, self.spatial_shape, np.dtype(np.float64), np.nan))
        return out

    @classmethod
    def for_events_only(
        cls,
        spatial_dims: tuple[str, ...],
        spatial_shape: tuple[int, ...],
        spatial_coords: dict[str, np.ndarray],
        *,
        attrs: dict[str, Any] | None = None,
    ) -> OutputSpec:
        return cls(
            spatial_dims=spatial_dims,
            spatial_shape=spatial_shape,
            spatial_coords=spatial_coords,
            write_events=True,
            attrs=dict(attrs or {}),
        )

    @classmethod
    def from_result(
        cls,
        result: DetectResult,
        fmt: OutFormat,
    ) -> tuple[OutputSpec, list[tuple[str, xr.DataArray, tuple[str, ...]]]]:
        """Extract an OutputSpec and ordered (name, DataArray, target_dims) sources from a DetectResult."""
        time_dim = "time"
        det_time = np.array([], dtype="datetime64[ns]")
        ref_da = None
        for name in (*TS_VAR_NAMES, *CLIM_VAR_NAMES):
            ref_da = getattr(result, name)
            if ref_da is None:
                continue
            if name in TS_VAR_NAMES:
                time_dim = ref_da.dims[-1]
                if result.events is not None:
                    extra = [d for d in ref_da.dims if d not in result.events.spatial_dims]
                    if extra:
                        time_dim = extra[-1]
                det_time = np.asarray(ref_da.coords[time_dim].values)
            break

        if result.events is not None:
            spatial_dims = result.events.spatial_dims
            spatial_shape = result.events.spatial_shape
            spatial_coords = result.events.spatial_coords
        elif ref_da is not None:
            non_spatial = {"doy", "year", "time", "pixel", time_dim}
            spatial_dims = tuple(d for d in ref_da.dims if d not in non_spatial)
            spatial_shape = tuple(int(ref_da.sizes[d]) for d in spatial_dims)
            spatial_coords = {d: np.asarray(ref_da.coords[d].values) for d in spatial_dims}
        else:
            spatial_dims, spatial_shape, spatial_coords = (), (), {}

        clim_float_ref = result.clim if result.clim is not None else (result.thresh_high if result.thresh_high is not None else result.thresh_low)
        clim_ref = clim_float_ref if clim_float_ref is not None else result.n_valid
        year_len = int(clim_ref.sizes["doy"]) if (clim_ref is not None and "doy" in clim_ref.dims) else 366
        moving_years = (
            np.asarray(clim_ref.coords["year"].values, dtype=np.int32)
            if (clim_ref is not None and "year" in clim_ref.dims)
            else None
        )
        clim_dtype = np.dtype(clim_float_ref.dtype) if clim_float_ref is not None else np.dtype(np.float64)
        int_ref = next((da for da in (result.intensity_ts, result.intensity_high_ts, result.intensity_low_ts, result.anomaly_ts, result.standardized_anomaly_ts) if da is not None), None)
        int_dtype = np.dtype(int_ref.dtype) if int_ref is not None else np.dtype(np.float64)
        meta_out = {**standalone_metadata(result.metadata), "out_format": fmt}
        if result.events is not None:
            meta_out.update(geography.pack_coord_roles(result.events.coord_roles))
            geo = result.events.geographic_coords
        elif ref_da is not None:
            geo = geography.geographic_coords(ref_da, spatial_dims)
        else:
            geo = None
        if geo is not None:
            meta_out.update(geography.pack(geo, spatial_dims))

        spec = cls(
            spatial_dims=spatial_dims,
            spatial_shape=spatial_shape,
            spatial_coords=spatial_coords,
            det_time=det_time,
            time_dim=time_dim,
            year_len=year_len,
            moving_years=moving_years,
            write_clim=result.clim is not None,
            write_thresh_high=result.thresh_high is not None,
            write_thresh_low=result.thresh_low is not None,
            write_n_valid=result.n_valid is not None,
            clim_dtype=clim_dtype,
            write_intensity_ts=result.intensity_ts is not None,
            write_intensity_high_ts=result.intensity_high_ts is not None,
            write_intensity_low_ts=result.intensity_low_ts is not None,
            intensity_dtype=int_dtype,
            write_daily_category_ts=result.daily_category_ts is not None,
            write_event_category_ts=result.event_category_ts is not None,
            diagnostic_names=tuple(name for name in DIAGNOSTIC_NAMES if getattr(result, name) is not None),
            write_trend=result.trend is not None,
            write_events=result.events is not None,
            attrs=meta_out,
        )

        grid_sources: list[tuple[str, xr.DataArray, tuple[str, ...]]] = []
        for names, dims in ((CLIM_VAR_NAMES, spec.clim_dims), (TS_VAR_NAMES, spec.ts_dims)):
            for name in names:
                if (da := getattr(result, name)) is not None:
                    grid_sources.append((name, da, dims))
        if result.trend is not None:
            for short, full in TREND_VAR_KEYS:
                if short in result.trend:
                    grid_sources.append((full, result.trend[short], spec.spatial_dims))
        if result.events is not None:
            from marine_extremes.sharding.validation import _coords_equal

            for name, grid, _ in grid_sources:
                for dim, size in zip(spatial_dims, spatial_shape, strict=True):
                    if grid.sizes.get(dim) != size or not _coords_equal(grid.coords[dim].values, spatial_coords[dim]):
                        raise ValueError(f"Grid '{name}' spatial shape or coordinates differ from the catalog on '{dim}'.")
        return spec, grid_sources


def _available_name(name: str, occupied: Container[str]) -> str:
    while name in occupied:
        name = "_" + name
    return name


def _is_identity_local(active_local: np.ndarray, n_pixels: int) -> bool:
    if active_local.size != n_pixels:
        return False
    if n_pixels <= 1:
        return True
    arr = np.asarray(active_local)
    return int(arr[0]) == 0 and int(arr[-1]) == n_pixels - 1 and bool(np.all(arr[1:] == arr[:-1] + 1))


def standalone_metadata(metadata: dict[str, Any]) -> dict[str, Any]:
    region_keys = {
        "run_id", "zarr_shard_count", "zarr_shard_bounds", "marine_extremes_zarr_region_init",
        "zarr_region_init", "zarr_grid_spec", "zarr_schema_spec", "zarr_region_events_path",
        "shard_completion", "missing_shards", "coverage_mask", "marine_extremes_shard_count",
    }
    return {k: v for k, v in metadata.items() if k not in region_keys}


def _staging_path(path: Path, owner: Any) -> Path:
    """Build a unique sibling temp path for atomic replacement on finalize."""
    suffix = path.suffix
    stem = path.name[: -len(suffix)] if suffix else path.name
    return path.parent / f".{stem}.tmp.{os.getpid()}.{id(owner)}.{uuid.uuid4().hex[:8]}{suffix}"

def _cleanup_path(path: Path | None) -> None:
    """Best-effort removal of an uncommitted staging file, symlink, or directory."""
    if path is None or not (path.exists() or path.is_symlink()):
        return
    try:
        if path.is_dir() and not path.is_symlink():
            shutil.rmtree(path, ignore_errors=True)
        else:
            path.unlink(missing_ok=True)
    except Exception:
        pass

def _paths_overlap(a: Path, b: Path) -> bool:
    """Return whether two resolved paths are identical or nested."""
    ar, br = a.resolve(strict=False), b.resolve(strict=False)
    return ar == br or ar in br.parents or br in ar.parents


def _zarr_store_attrs(path: Path) -> dict[str, Any]:
    """Read root attributes from a Zarr v2/v3 directory without opening it for writing."""
    try:
        if (path / "zarr.json").is_file():
            raw = json.loads((path / "zarr.json").read_text(encoding="utf-8"))
            attrs = raw.get("attributes", {}) if isinstance(raw, dict) else {}
        elif (path / ".zattrs").is_file():
            attrs = json.loads((path / ".zattrs").read_text(encoding="utf-8"))
        else:
            return {}
    except (OSError, ValueError, TypeError):
        return {}
    return attrs if isinstance(attrs, dict) else {}


def _zarr_store_is_owned(path: Path) -> bool:
    """Recognize stores written by marine-extremes without opening them for writing."""
    attrs = _zarr_store_attrs(path)
    return any(
        key in attrs
        for key in ("marine_extremes_format", "marine_extremes_metadata_json", "marine_extremes_zarr_region_init")
    )


def _zarr_store_is_region(path: Path) -> bool:
    """Return True when a Zarr directory is a coordinator-initialized region store."""
    attrs = _zarr_store_attrs(path)
    if attrs.get("marine_extremes_zarr_region_init") is True or "zarr_shard_bounds" in attrs:
        return True
    try:
        meta = json.loads(attrs.get("marine_extremes_metadata_json", "{}"))
    except (TypeError, ValueError):
        meta = {}
    return isinstance(meta, dict) and (
        meta.get("marine_extremes_zarr_region_init") is True or "zarr_shard_bounds" in meta
    )


def validate_save_target(
    path: str | Path,
    *,
    fmt: str | None = None,
    protected_paths: Iterable[str | Path] = (),
    companion_paths: Iterable[str | Path] = (),
    overwrite: bool = True,
    allow_region_store: bool = False,
) -> Path:
    """Validate an output and its companions before creating staging artifacts.

    The guard rejects input/output collisions, nested outputs, final-component symlinks,
    plain directories, and existing Zarr stores not owned by marine-extremes. It never
    mutates the target. Public ``EventCatalog.save()`` integrations should call this
    helper immediately after converting their destination to ``Path``.
    """
    raw = Path(path).expanduser()
    if raw.is_symlink():
        raise ValueError(f"Output target '{raw}' is a symlink; refusing to replace it.")
    resolved = raw.resolve(strict=False)
    effective_fmt = fmt or _EXT_TO_FORMAT.get(raw.suffix.lower())
    companions = tuple(Path(p).expanduser() for p in companion_paths)
    protected = tuple(Path(p).expanduser().resolve(strict=False) for p in protected_paths)
    targets = [resolved, *(p.resolve(strict=False) for p in companions)]
    for i, target in enumerate(targets):
        original = raw if i == 0 else companions[i - 1]
        target_fmt = effective_fmt if i == 0 else _EXT_TO_FORMAT.get(original.suffix.lower())
        if original.is_symlink():
            raise ValueError(f"Output target '{original}' is a symlink; refusing to replace it.")
        for pp in protected:
            if _paths_overlap(target, pp):
                raise ValueError(f"Output target '{target}' overlaps protected input/companion path '{pp}'.")
        for previous in targets[:i]:
            if _paths_overlap(target, previous):
                raise ValueError(f"Output targets '{previous}' and '{target}' must not overlap.")
        if not target.exists():
            continue
        if not overwrite:
            raise FileExistsError(f"Output target already exists: '{target}'.")
        if target.is_dir():
            if target_fmt != "zarr":
                raise ValueError(f"Output target '{target}' is a directory, not a {target_fmt or 'file'} output.")
            if not _zarr_store_is_owned(target):
                raise FileExistsError(
                    f"Refusing to overwrite foreign or unrecognized Zarr directory '{target}'. "
                    "Choose a fresh path or remove it explicitly after verifying its contents."
                )
            if not allow_region_store and _zarr_store_is_region(target):
                raise FileExistsError(
                    f"Refusing to replace zarr_region store '{target}' with an ordinary output. "
                    "Use init_zarr_output(..., reinitialize=True) or choose a fresh path."
                )
        elif target_fmt == "zarr":
            raise FileExistsError(f"Refusing to replace non-Zarr file '{target}' with a Zarr store.")
    return resolved


def _remove_published(path: Path) -> None:
    if path.is_dir() and not path.is_symlink():
        shutil.rmtree(path)
    elif path.exists() or path.is_symlink():
        path.unlink()


_HELD_EXCLUSIVE_LOCKS: set[Path] = set()


@contextmanager
def _output_lock(path: Path, *, shared: bool = False, transient: bool = False):
    lock = path.with_name(f".{path.name}.mx.lock")
    lock_key = lock.parent.resolve(strict=False) / lock.name
    try:
        handle = lock.open("x+b")
        created = True
    except FileExistsError:
        handle = lock.open("r+b")
        created = False
    with handle:
        try:
            if os.name == "nt":
                import msvcrt

                msvcrt.locking(handle.fileno(), msvcrt.LK_NBRLCK if shared else msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                mode = fcntl.LOCK_SH if shared else fcntl.LOCK_EX
                fcntl.flock(handle, mode | fcntl.LOCK_NB)
            # An earlier holder may have unlinked this inode after we opened it.
            identity = os.fstat(handle.fileno())
            if not os.path.samestat(identity, lock.lstat()):
                raise OSError("lock replaced")
        except OSError as exc:
            raise ValueError(f"Output is locked by another writer: '{path}'.") from exc
        if not shared:
            _HELD_EXCLUSIVE_LOCKS.add(lock_key)
        try:
            yield
        finally:
            if not shared:
                _HELD_EXCLUSIVE_LOCKS.discard(lock_key)
            if transient and created and lock.exists() and os.path.samestat(identity, lock.lstat()):
                if os.name == "nt":
                    handle.close()
                lock.unlink()


class _StageLock:
    """Exclusive lock held for a staging path's whole lifetime so stale-stage sweeps skip live writers."""

    def __init__(self, stage: Path) -> None:
        self._lock: Any = _output_lock(stage, transient=True)
        self._lock.__enter__()

    def release(self) -> None:
        if self._lock is not None:
            self._lock.__exit__(None, None, None)
            self._lock = None


def _stage_owner_alive_elsewhere(stage: Path) -> bool:
    """True when another live process on this host created ``stage`` (never checked on Windows)."""
    if os.name == "nt":  # os.kill(pid, 0) terminates the target on Windows.
        return False
    pid = int(stage.name.rsplit(".tmp.", 1)[1].split(".", 1)[0])
    if pid == os.getpid():
        # This process protects its own stages through _StageLock and the ``active`` set instead.
        return False
    try:
        os.kill(pid, 0)
    except (ProcessLookupError, OverflowError):
        return False
    except PermissionError:
        return True
    return True


def _sweep_stale_stages(target: Path, active: set[Path]) -> None:
    """Remove only abandoned siblings matching _staging_path's exact naming convention."""
    pattern = re.compile(rf"\.{re.escape(target.stem)}\.tmp\.\d+\.\d+\.[0-9a-f]{{8}}{re.escape(target.suffix)}")
    cutoff = time.time() - 86400
    for stage in target.parent.iterdir():
        if stage in active or not pattern.fullmatch(stage.name):
            continue
        try:
            if stage.is_symlink() or stage.lstat().st_mtime >= cutoff or _stage_owner_alive_elsewhere(stage):
                continue
            with _output_lock(stage, transient=True), ExitStack() as locks:
                if os.name != "nt" and stage.is_file():
                    # HDF5 writers can lock the staging file itself.
                    import fcntl

                    handle = locks.enter_context(stage.open("rb"))
                    fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
                if stage.lstat().st_mtime < cutoff:
                    _cleanup_path(stage)
        except (OSError, ValueError):
            continue


#: Thread-scoped check run inside every ``publish_staged_outputs`` until its ``publish_verification`` block exits.
_PENDING_PUBLISH_VERIFY: ContextVar[Callable[[], None] | None] = ContextVar("pending_publish_verify", default=None)


@contextmanager
def publish_verification(check: Callable[[], None]) -> Iterator[None]:
    """Run ``check`` inside each ``publish_staged_outputs`` call made on this thread until the block exits.

    The check runs after the destinations are replaced and rolls them back when it fails, exactly like the
    ``verify`` argument, for callers that cannot thread that argument through to the actual publisher.
    """
    token = _PENDING_PUBLISH_VERIFY.set(check)
    try:
        yield
    finally:
        _PENDING_PUBLISH_VERIFY.reset(token)


def publish_staged_outputs(
    items: Iterable[tuple[str | Path, str | Path]],
    *,
    verify: Callable[[], None] | None = None,
) -> None:
    """Publish sibling staging paths as one recoverable transaction.

    All originals are moved to unique backups before any new artifact is published.
    On failure, published artifacts are removed and every original is restored. A
    backup is deleted only after the whole transaction succeeds; failed restoration
    leaves it in place and reports its exact recovery path.
    """
    verify = verify or _PENDING_PUBLISH_VERIFY.get()
    pairs = [(Path(src), Path(dst)) for src, dst in items]
    if not pairs:
        return
    for src, dst in pairs:
        if src.parent.resolve(strict=False) != dst.parent.resolve(strict=False):
            raise ValueError(f"Staged output '{src}' and destination '{dst}' must be on the same filesystem.")
        if not src.exists():
            raise FileNotFoundError(f"Staged output is missing or was not completely written: '{src}'.")
    with ExitStack() as locks:
        targets = sorted({dst.parent.resolve() / dst.name for _, dst in pairs})
        if len(targets) != len(pairs):
            raise ValueError("Duplicate publication destination.")
        active = {src.parent.resolve() / src.name for src, _ in pairs}
        for target in targets:
            locks.enter_context(_output_lock(target, transient=True))
            _sweep_stale_stages(target, active)
        _publish_locked(pairs, verify)


def _publish_locked(pairs: list[tuple[Path, Path]], verify: Callable[[], None] | None) -> None:
    backups: list[tuple[Path, Path | None]] = []
    published: list[tuple[Path, os.stat_result]] = []
    try:
        for src, dst in pairs:
            backup: Path | None = None
            if dst.exists() or dst.is_symlink():
                original = dst.lstat()
                region = dst.with_suffix(".region")
                region_lock_key = region.parent.resolve() / f".{region.name}.mx.lock"
                is_region_locked = region_lock_key in _HELD_EXCLUSIVE_LOCKS
                # Surface an active worker lock before refusing ordinary region replacement.
                check_workers = dst.is_dir() and not is_region_locked and _zarr_store_is_region(dst)
                with _output_lock(region, transient=True) if check_workers else nullcontext():
                    validate_save_target(dst, fmt="zarr" if src.is_dir() else "file", allow_region_store=is_region_locked)
                backup = dst.parent / f".{dst.name}.old.{os.getpid()}.{uuid.uuid4().hex}"
                os.replace(dst, backup)
            backups.append((dst, backup))
            if backup is not None and not os.path.samestat(original, backup.lstat()):
                raise OSError(f"Output destination changed before backup: '{dst}'.")
        for src, dst in pairs:
            identity = src.lstat()
            os.replace(src, dst)
            published.append((dst, identity))
        for _, dst in pairs:
            if not dst.exists():
                raise OSError(f"Published output '{dst}' is missing after replacement.")
        if verify is not None:
            verify()
        for dst, identity in published:
            if not os.path.samestat(identity, dst.lstat()):
                raise OSError(f"Published destination changed during publication: '{dst}'.")
    except BaseException as publish_error:
        recovery_errors: list[str] = []
        for dst, identity in reversed(published):
            try:
                if (dst.exists() or dst.is_symlink()) and os.path.samestat(identity, dst.lstat()):
                    _remove_published(dst)
            except BaseException as exc:
                recovery_errors.append(f"remove new '{dst}': {exc}")
        for dst, backup in reversed(backups):
            if backup is None or not (backup.exists() or backup.is_symlink()):
                continue
            try:
                if dst.exists() or dst.is_symlink():
                    raise OSError("destination changed during publication")
                os.replace(backup, dst)
            except BaseException as exc:
                recovery_errors.append(f"restore '{dst}' from backup '{backup}': {exc}")
        if recovery_errors:
            raise OSError(
                f"Output publication failed: {publish_error}. Rollback also failed; "
                f"original backups were retained where possible. " + "; ".join(recovery_errors)
            ) from publish_error
        raise
    else:
        for _, backup in backups:
            if backup is not None and (backup.exists() or backup.is_symlink()):
                _cleanup_path(backup)


def _replace_directory(src_dir: Path, dst: Path) -> None:
    """Swap a staged directory into place with recoverable rollback."""
    publish_staged_outputs(((src_dir, dst),))

def _compute_bounded_chunks(
    shape: tuple[int, ...],
    itemsize: int,
    target_bytes: int = 4 * 1024 * 1024,
    max_last_axis: int = 4096,
    spatial_ndim: int = 0,
) -> tuple[int, ...]:
    """Compute HDF5/NetCDF/Zarr chunk shape bounded to ``<= target_bytes`` (strictly < 4 GiB HDF5 limit).

    When ``spatial_ndim > 0``, spatial chunk extents are chosen to match the streaming
    tile partition (prefix spatial axes written one slice at a time, split axis written
    in 16-row aligned strips, trailing spatial axes written in full).  This lets each
    tile write complete HDF5/Zarr chunks without read-modify-write cycles.
    """
    if not shape:
        return ()
    chunks = [max(1, min(int(s), 64)) for s in shape[:-1]]
    chunks.append(max(1, min(int(shape[-1]), max_last_axis)))
    sp = min(max(0, int(spatial_ndim)), len(shape))
    if sp == 1:
        chunks[0] = max(1, min(int(shape[0]), 16))
    elif sp >= 2:
        for i in range(sp - 2):
            chunks[i] = 1
        chunks[sp - 2] = max(1, min(int(shape[sp - 2]), 16))
        chunks[sp - 1] = max(1, min(int(shape[sp - 1]), 64))
    elem_size = max(1, int(itemsize))
    for i in range(len(chunks) - 1):
        while chunks[i] > 1 and math.prod(chunks) * elem_size > target_bytes:
            chunks[i] = max(1, chunks[i] // 2)
    while chunks[-1] > 1 and math.prod(chunks) * elem_size > target_bytes:
        chunks[-1] = max(1, chunks[-1] // 2)
    return tuple(chunks)

def _str_to_s1_2d(values: Any, max_bytes: int) -> np.ndarray:
    """Encode strings as a fixed-width ``(N, max_bytes)`` UTF-8 ``S1`` array (avoids HDF5 vlen NC_STRING)."""
    strs = to_str_list(values)
    arr = np.zeros((len(strs), max_bytes), dtype="S1")
    for i, s in enumerate(strs):
        b = s.encode("utf-8")
        if len(b) > max_bytes:
            raise ValueError(f"String {s!r} exceeds the {max_bytes}-byte limit of its fixed-width column.")
        if b:
            arr[i, : len(b)] = np.frombuffer(b, dtype="S1")
    return arr

def _flatten_dict_cols(tbl: pa.Table) -> pa.Table:
    """Cast Arrow dictionary columns to plain strings for Feather/CSV compatibility."""
    new_cols = []
    new_fields = []
    for i, fld in enumerate(tbl.schema):
        col = tbl.column(i)
        if pa.types.is_dictionary(fld.type):
            col = col.cast(pa.string())
            fld = pa.field(fld.name, pa.string())
        new_cols.append(col)
        new_fields.append(fld)
    return pa.Table.from_arrays(new_cols, schema=pa.schema(new_fields))

def _serialize_spatial_coords(spatial_coords: dict[str, np.ndarray]) -> dict[str, dict[str, Any]]:
    """Serialize spatial coordinate arrays into JSON-safe dtype/value dicts."""
    out: dict[str, dict[str, Any]] = {}
    for k, arr in spatial_coords.items():
        a = np.asarray(arr)
        if is_str_dtype(a.dtype):
            out[k] = {"dtype": "str", "values": to_str_list(a.tolist())}
        else:
            out[k] = {"dtype": str(a.dtype), "values": a.tolist()}
    return out

def _deserialize_spatial_coords(raw: dict[str, dict[str, Any]]) -> dict[str, np.ndarray]:
    """Restore spatial coordinate arrays from JSON-serialized metadata."""
    out: dict[str, np.ndarray] = {}
    for k, spec in raw.items():
        if spec["dtype"] == "str":
            out[k] = np.array(spec["values"], dtype=object)
        else:
            out[k] = np.array(spec["values"], dtype=np.dtype(spec["dtype"]))
    return out

def _encode_csr_counts(grid_offsets: np.ndarray, *, block_pixels: int = 1_048_576) -> str:
    """Delta-compress CSR grid_offsets in bounded blocks as base64(zlib(counts))."""
    arr = np.asarray(grid_offsets, dtype=np.int64)
    cobj = zlib.compressobj(level=6)
    chunks: list[bytes] = []
    n_pixels = max(0, arr.size - 1)
    for start in range(0, n_pixels, block_pixels):
        stop = min(n_pixels, start + block_pixels)
        diff = np.subtract(arr[start + 1 : stop + 1], arr[start:stop], dtype=np.int64)
        out = cobj.compress(memoryview(diff))
        if out:
            chunks.append(out)
    tail = cobj.flush()
    if tail:
        chunks.append(tail)
    return base64.b64encode(b"".join(chunks)).decode("ascii")

def _decode_csr_counts(encoded: str | bytes, max_bytes: int | None = None) -> np.ndarray:
    """Decode delta-compressed CSR counts back to cumulative int64 grid_offsets."""
    def blocks():
        dobj = zlib.decompressobj()
        for start in range(0, len(raw), 1 << 20):
            chunk = raw[start : start + (1 << 20)]
            while chunk:
                yield dobj.decompress(chunk, 8 << 20)
                if dobj.unused_data:
                    raise ValueError("Trailing compressed data")
                chunk = dobj.unconsumed_tail
        if not dobj.eof:
            raise ValueError("Incomplete or oversized compressed stream")

    try:
        raw = base64.b64decode(encoded, validate=True)
        capacity = max_bytes if max_bytes is not None else sum(map(len, blocks()))
        offsets = np.empty(capacity // 8 + 1, dtype=np.int64)
        offsets[0] = 0
        dest = memoryview(offsets[1:]).cast("B")
        written = 0
        for block in blocks():
            end = written + len(block)
            if end > len(dest):
                raise ValueError("Oversized compressed stream")
            dest[written:end] = block
            # Compressed input boundaries can split an int64. Sum only complete counts.
            start = written // 8 + 1
            counts = offsets[start : end // 8 + 1]
            if counts.size:
                counts[0] += offsets[start - 1]
                counts.cumsum(out=counts)
            written = end
        if written % 8:
            raise ValueError("Incomplete int64 count")
        return offsets[:written // 8 + 1]
    except (ValueError, zlib.error) as exc:
        raise ValueError(f"Invalid compressed CSR metadata: {exc}") from exc

def _offsets_from_pixel_idx(batches: Iterable[np.ndarray], n_pixels: int, start: int = 0) -> np.ndarray:
    """Rebuild CSR from sorted batches, including ordering across batch boundaries."""
    offsets = np.zeros(n_pixels + 1, dtype=np.int64)
    previous = start
    for pix in batches:
        if not pix.size:
            continue
        if pix.dtype.kind not in "iu" or pix[0] < previous or pix[-1] >= start + n_pixels or np.any(pix[1:] < pix[:-1]):
            raise ValueError("Invalid pixel_idx order or range")
        previous = int(pix[-1])
        np.add.at(offsets, pix.astype(np.int64, copy=False) - start + 1, 1)
    return offsets.cumsum(out=offsets)

def _encode_event_col_numpy(
    fld: pa.Field, col: pa.ChunkedArray | pa.Array, *, bool_dtype: Any = np.bool_, str_max_bytes: int | None = None
) -> np.ndarray:
    """Shared encoder converting one Arrow event column to its disk array representation."""
    name = fld.name
    if name == "event_type":
        return encode_event_type_codes(col)
    if name in DATE_EVENT_COLS:
        return dates_to_yyyymmdd(col)
    if pa.types.is_boolean(fld.type):
        return col.to_numpy(zero_copy_only=False).astype(bool_dtype)
    if str_max_bytes is not None:
        return _str_to_s1_2d(col.to_pylist(), str_max_bytes)
    if pa.types.is_string(fld.type) or pa.types.is_large_string(fld.type):
        return np.asarray(to_str_list(col.to_pylist()), dtype=str)
    vals = col.to_numpy(zero_copy_only=False)
    if is_str_dtype(vals.dtype):
        return np.asarray(to_str_list(vals.tolist()), dtype=str)
    return vals

def _common_meta_attrs(spec: OutputSpec, fmt: OutFormat, *, include_coords: bool = True) -> dict[str, Any]:
    out: dict[str, Any] = {
        "marine_extremes_format": fmt,
        "marine_extremes_metadata_json": json.dumps(spec.attrs, default=str),
        "marine_extremes_spatial_dims": json.dumps(list(spec.spatial_dims)),
        "marine_extremes_spatial_shape": json.dumps(list(spec.spatial_shape)),
        "marine_extremes_time_dim": spec.time_dim,
        "marine_extremes_year_len": int(spec.year_len),
        "marine_extremes_has_moving_years": bool(spec.moving_years is not None),
    }
    if include_coords:
        out["marine_extremes_spatial_coords_json"] = json.dumps(_serialize_spatial_coords(spec.spatial_coords))
    return out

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

# ============================================================================
# Shared writer protocol & buffered-grid base
# ============================================================================

class _FileWriter(Protocol):
    writes_grids: bool

    def write_grid_tile(self, name: str, tile: SpatialTile, data: np.ndarray, extra_ndims: int) -> None: ...
    def write_empty_tile(self, tile: SpatialTile) -> None: ...
    def write_events_table(self, tbl: pa.Table) -> None: ...
    def finalize(self, empty_schema: pa.Schema | None, grid_offsets: np.ndarray | None) -> None: ...
    def close(self) -> None: ...

def _fmt_bytes(n: int) -> str:
    val = float(n)
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if val < 1024.0 or unit == "TiB":
            return f"{val:.1f} {unit}" if unit != "B" else f"{n} B"
        val /= 1024.0
    return f"{n} B"
