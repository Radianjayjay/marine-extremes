"""Multi-file manifests: chronological layout of a time-concatenated lazy dataset."""

from __future__ import annotations

import warnings
from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
import xarray as xr
from xarray.core import indexing as xr_indexing

from marine_extremes.calendar import CF_TIME_UNITS
from marine_extremes.cf import resolve_time_dim
from marine_extremes.inputs.cf_packed import _COMPACT_DTYPES, _open_netcdf
from marine_extremes.inputs.cf_time import _CF_US_UNITS, _cf_days_to_time_precise
from marine_extremes.inputs.lazy_multifile import _LazyMultiFileArray
from marine_extremes.inputs.probe import (
    _METADATA_ONLY,
    _collect_template_nc_sigs,
    _FileProbe,
    _hash_variable,
    _is_optional_cf_time_aux,
    _iter_bounded_slices,
    _probe_paths,
    _required_grid_dims,
    _template_time_days,
    _var_meta_for_xarray,
    _VarMeta,
)

_COORD_FLOAT_ATOL = 1e-4


def _check_units(known, name, units):
    if units and known.setdefault(name, units) != units:
        raise ValueError(f"Incompatible units for variable '{name}' across files: {sorted([known[name], units])}")


def _grid_conflict(name, first, other):
    return xr.MergeError(
        f"Spatial grid for {name!r} differs across files '{first}' and '{other}'. "
        "Assemble spatial and depth tiles on one common grid before combining files along time."
    )


def _static_conflict(name, first, other):
    return xr.MergeError(
        f"Static non-time variable {name!r} differs across files '{first}' and '{other}'. "
        "Make its values and missing cells identical before combining files."
    )


def _time_overlap(axis, first, other, start):
    return xr.MergeError(
        f"Overlapping or duplicate timestamps between '{first}' and '{other}' "
        f"on {axis!r} starting at {start}. Remove the overlap or assemble spatial and depth tiles "
        "on one grid before combining files along time."
    )


def _record_coord(groups, digest, start, path):
    first, count = groups.get(digest, ((start, path), 0))
    groups[digest] = (min(first, (start, path)), count + 1)


def _compare_static_versions(name, groups, open_source, *, coord, tolerate_rounding):
    """Compare one representative per hash to the earliest source in bounded blocks."""
    conflict = _grid_conflict if coord else _static_conflict
    (_, ref_path), _ = min(groups.values())
    max_diff, atol, affected = 0., _COORD_FLOAT_ATOL, 0
    with open_source(ref_path) as source:
        ref = source.variables[name]
        for (_, path), count in groups.values():
            if path == ref_path:
                continue
            affected += count
            with open_source(path) as other:
                cand = other.variables[name]
                if ref.shape != cand.shape:
                    raise conflict(name, ref_path, path)
                previous = None
                for key in _iter_bounded_slices(ref.shape, 131072):
                    if not tolerate_rounding:
                        # Hashes distinguish signed zeros, NaN payloads and numeric kinds.
                        # Preserve integer precision when comparing different numeric kinds.
                        left, right = ref[key], cand[key]
                        if left.dtype.kind != right.dtype.kind and {left.dtype.kind, right.dtype.kind} & {"i", "u"}:
                            left, right = left.astype(object), right.astype(object)
                        if not left.equals(right):
                            raise conflict(name, ref_path, path)
                        continue
                    a = np.asarray(ref[key].values, dtype=np.float64)
                    b = np.asarray(cand[key].values, dtype=np.float64)
                    valid = ~np.isnan(a)
                    if not np.array_equal(valid, ~np.isnan(b)):
                        raise _grid_conflict(name, ref_path, path)
                    a, b = a[valid], b[valid]
                    if not a.size:
                        continue
                    if not (np.isfinite(a).all() and np.isfinite(b).all()):
                        raise _grid_conflict(name, ref_path, path)
                    max_diff = max(max_diff, float(np.max(np.abs(a - b))))
                    if ref.ndim == 1:
                        # Include the spacing across block boundaries and missing values.
                        diffs = np.abs(np.diff(a, prepend=a[0] if previous is None else previous))
                        previous = a[-1]
                        positive = diffs[diffs > 0]
                        if positive.size:
                            atol = min(atol, 0.1 * float(positive.min()))
                    if max_diff > atol:
                        raise _grid_conflict(name, ref_path, path)
    return max_diff, atol, affected, ref_path


@dataclass(frozen=True)
class MultiFileManifest:
    """Chronological multi-file layout attached privately to a lazy xarray Dataset."""

    paths: tuple[Path, ...]
    time_dim: str
    time_cum_offsets: np.ndarray
    calendar: str

    @property
    def ordered_paths(self) -> tuple[Path, ...]:
        return self.paths

class _LazyMultiFileDataset(xr.Dataset):
    __slots__ = ("_mx_multifile_manifest",)

def _ensure_strictly_increasing_time(values: np.ndarray, time_dim: str, paths: Sequence[Path]) -> None:
    arr = np.asarray(values).reshape(-1)
    if arr.size <= 1:
        return
    if arr.dtype.kind == "M":
        ok = bool(np.all(arr[1:] > arr[:-1]))
    elif arr.dtype == object:
        try:
            ok = all(bool(arr[i + 1] > arr[i]) for i in range(arr.size - 1))
        except TypeError:
            ok = False
    else:
        try:
            ok = bool(np.all(np.diff(arr.astype(np.float64)) > 0))
        except (TypeError, ValueError):
            ok = False
    if not ok:
        raise ValueError(
            f"Reconstructed time coordinate for '{time_dim}' is not strictly increasing across "
            f"{[str(p) for p in paths]}; refusing to return duplicate or out-of-order timestamps."
        )

def _check_time_overlap(ordered: Sequence[_FileProbe], time_dim: str) -> None:
    for prev, curr in zip(ordered, ordered[1:], strict=False):
        if prev.time_days[-1] >= curr.time_days[0]:
            start = curr.time_days[0]
            if curr.is_cf:
                start = _cf_days_to_time_precise(curr.time_days[:1], CF_TIME_UNITS, curr.calendar)[0]
            raise _time_overlap(time_dim, prev.path, curr.path, start)


def _open_time_concatenated(
    paths: list[Path], *, mask_and_scale: bool, time_dim: str | None = "auto"
) -> xr.Dataset | None:
    template_path = paths[0]
    template_ds = _open_netcdf(template_path, mask_and_scale)
    try:
        try:
            time_dim = str(resolve_time_dim(template_ds, time_dim))
        except ValueError:
            return None
        if time_dim not in template_ds.variables:
            return None
        tc = template_ds.variables[time_dim]
        if tc.ndim != 1 or tc.dims != (time_dim,):
            return None
        tinfo = _template_time_days(tc, template_path, mask_and_scale)
        if tinfo is None:
            return None
        days0, cal0, is_cf0 = tinfo
        if not np.all(np.isfinite(days0)):
            raise ValueError(f"Time coordinate in '{template_path}' contains non-finite values.")
        if np.any(days0[1:] <= days0[:-1]):
            raise ValueError(f"Time coordinate in '{template_path}' is not strictly increasing.")
        expected_schema = {
            str(name): tuple(str(d) for d in var.dims) for name, var in template_ds.variables.items()
        }
        hash_specs: dict[str, tuple[int, ...]] = {}
        template_hashes: dict[str, str] = {}
        coord_names = {str(k) for k in template_ds.coords}
        for name, var in template_ds.variables.items():
            sname = str(name)
            if sname == time_dim or time_dim in var.dims:
                continue
            if _METADATA_ONLY.get() and sname not in coord_names:
                continue
            hash_specs[sname] = tuple(int(s) for s in var.shape)
            template_hashes[sname] = _hash_variable(var)
        req_grid_dims = _required_grid_dims(expected_schema, time_dim)
        template_all_dims = tuple(
            sorted((str(d), int(size)) for d, size in template_ds.sizes.items() if str(d) != time_dim)
        )
        template_grid = tuple(
            (d, size)
            for d, size in template_all_dims
            if not req_grid_dims or d in req_grid_dims
        )
        time_vars = [str(n) for n, v in template_ds.data_vars.items() if time_dim in v.dims]
        if not time_vars:
            return None
        time_dtype = np.dtype(tc.dtype)
        template_var_meta = {
            str(name): _var_meta_for_xarray(var, mask_and_scale, str(name) if name in coord_names else None)
            for name, var in template_ds.variables.items()
        }
        template_probe = _FileProbe(
            path=str(template_path),
            time_days=days0,
            calendar=cal0,
            is_cf=is_cf0,
            time_dtype=time_dtype,
            grid_sig=template_grid,
            all_dim_sizes=template_all_dims,
            schema_ok=True,
            static_hashes=template_hashes,
            var_meta=template_var_meta,
        )
        # Snapshot schema/metadata and close the template file before scanning, so
        # worker processes never inherit an open libhdf5 handle and FD usage stays tiny.
        time_dims = tuple(tc.dims)
        time_enc = dict(tc.encoding)
        time_attrs = dict(tc.attrs)
        var_order: list[
            tuple[str, tuple[str, ...], tuple[int, ...], np.dtype[Any], dict[str, Any], dict[str, Any], bool, bool, np.ndarray | None]
        ] = []
        for name, var in template_ds.variables.items():
            sname = str(name)
            is_coord = sname in coord_names
            is_dim_coord = is_coord and (
                var.ndim == 0 or (var.ndim == 1 and var.dims == (sname,) and sname in template_ds.dims)
            )
            eager = np.asarray(var.values) if is_dim_coord and sname != time_dim else None
            var_order.append(
                (
                    sname,
                    tuple(str(d) for d in var.dims),
                    tuple(int(s) for s in var.shape),
                    var.dtype,
                    dict(var.attrs),
                    dict(var.encoding),
                    is_coord,
                    is_dim_coord,
                    eager,
                )
            )
        template_attrs = dict(template_ds.attrs)
        template_encoding = dict(template_ds.encoding)
        template_nc_sigs = _collect_template_nc_sigs(template_ds)
        template_ds.close()
        probes = _probe_paths(
            paths,
            template_probe,
            time_dim=time_dim,
            mask_and_scale=mask_and_scale,
            expected_schema=expected_schema,
            hash_specs=hash_specs,
            template_nc_sigs=template_nc_sigs,
            template_var_meta=template_var_meta,
            parallel=len(paths) >= 64,
        )
        for probe in probes:
            if probe.error_kind == "time":
                raise ValueError(f"Invalid time coordinate in '{probe.path}': {probe.error}")
            if probe.error is not None:
                raise OSError(f"Failed to read input file '{probe.path}': {probe.error}")
        calendars = sorted({str(p.calendar) for p in probes if p.time_days is not None})
        if len(calendars) > 1:
            raise ValueError(
                f"Incompatible CF calendars across files for time dimension '{time_dim}': {calendars}. "
                "Mixing calendars (e.g. standard vs proleptic_gregorian or non-Gregorian) can mis-order dates."
            )
        known_units = {}
        for name in expected_schema:
            if name == time_dim:
                continue
            for probe in probes:
                if name in probe.var_meta:
                    _check_units(known_units, name, probe.var_meta[name].units)
        if any(not p.schema_ok or p.grid_sig != template_grid for p in probes):
            return None
        # A Gregorian collection can span both datetime64 (fractional days) and cftime (µs).
        if is_cf0 and any(p.time_days.dtype.kind == "i" for p in probes):
            for i, probe in enumerate(probes):
                if probe.time_days.dtype.kind != "i":
                    ticks = np.rint(probe.time_days * 86_400_000_000).astype(np.int64)
                    probes[i] = replace(probe, time_days=ticks)
        ordered = sorted(probes, key=lambda p: (p.time_days[0], p.time_days[-1]))
        _check_time_overlap(ordered, time_dim)

        def open_source(path):
            return _open_netcdf(path, mask_and_scale)

        tolerated_coords: dict[str, tuple[float, float, int]] = {}
        for name, expected_hash in template_hashes.items():
            if all(p.static_hashes[name] == expected_hash for p in ordered):
                continue
            coord = name in coord_names
            key = template_var_meta[name].rounding_key
            tolerant = key is not None and all(p.var_meta[name].rounding_key == key for p in ordered)
            groups = {}
            for probe in ordered:
                _record_coord(groups, probe.static_hashes[name], probe.time_days[0], Path(probe.path))
            drift = _compare_static_versions(name, groups, open_source, coord=coord, tolerate_rounding=tolerant)
            if drift[0]:
                tolerated_coords[name] = drift[:3]
        lengths = [int(p.time_days.size) for p in ordered]
        cum = np.concatenate(([0], np.cumsum(lengths, dtype=np.int64))).astype(np.int64)
        all_days = np.concatenate([p.time_days for p in ordered])
        ordered_paths = tuple(Path(p.path) for p in ordered)
        dropped_optional = {v for p in probes for v in p.missing_optional_vars}
        if any(not _is_optional_cf_time_aux(name, expected_schema[name], time_dim, template_ds) for name in dropped_optional):
            return None
        # Validate every non-time dimension belonging to any retained variable (including
        # retained optional bounds variables so differing vertex counts like bnds=2 vs 4
        # never slip past shape checks).
        retained_dims = {
            str(d)
            for sname, dims in expected_schema.items()
            if sname not in dropped_optional
            for d in dims
            if str(d) != time_dim
        }
        template_dim_map = dict(template_all_dims)
        for p in probes:
            p_dim_map = dict(p.all_dim_sizes)
            for d in retained_dims:
                if p_dim_map.get(d) != template_dim_map.get(d):
                    return None
        if dropped_optional:
            if time_attrs.get("bounds") in dropped_optional:
                time_attrs.pop("bounds", None)
            if time_enc.get("bounds") in dropped_optional:
                time_enc.pop("bounds", None)
        promoted_dtypes: dict[str, np.dtype[Any]] = {}
        for sname in expected_schema:
            if sname in dropped_optional:
                continue
            dtypes = [
                p.var_meta[sname].dtype for p in probes if sname in p.var_meta
            ]
            if not dtypes:
                continue
            promoted = dtypes[0]
            for candidate in dtypes[1:]:
                try:
                    promoted = np.result_type(promoted, candidate)
                except (TypeError, ValueError, np.exceptions.DTypePromotionError):
                    if any(d.kind == "O" for d in dtypes):
                        promoted = np.dtype(object)
                    else:
                        promoted = np.dtype(np.float64)
            promoted_dtypes[sname] = np.dtype(promoted)
        if cal0 == "numeric":
            time_dtypes = [p.time_dtype for p in ordered if p.time_dtype is not None]
            if time_dtypes:
                combined_dtype = time_dtypes[0]
                for candidate in time_dtypes[1:]:
                    try:
                        combined_dtype = np.result_type(combined_dtype, candidate)
                    except (TypeError, ValueError, np.exceptions.DTypePromotionError):
                        combined_dtype = np.dtype(np.float64)
            else:
                combined_dtype = np.dtype(np.float64)
            if combined_dtype.kind in "iu":
                if bool(np.all(all_days == np.rint(all_days))):
                    combined_time = np.rint(all_days).astype(combined_dtype)
                else:
                    combined_time = all_days.astype(np.float64)
            else:
                combined_time = np.asarray(all_days, dtype=combined_dtype)
        else:
            combined_time = _cf_days_to_time_precise(all_days, CF_TIME_UNITS, cal0)
            time_enc["units"] = _CF_US_UNITS if all_days.dtype.kind == "i" else CF_TIME_UNITS
            time_enc["calendar"] = cal0
            time_enc.pop("scale_factor", None)
            time_enc.pop("add_offset", None)
        _ensure_strictly_increasing_time(combined_time, time_dim, ordered_paths)
        data_vars: dict[str, xr.Variable] = {}
        coords: dict[str, xr.Variable] = {}
        for sname, dims, shape, dtype, attrs, encoding, is_coord, is_dim_coord, eager in var_order:
            if sname in dropped_optional:
                continue
            dtype = promoted_dtypes.get(sname, dtype)
            if sname in time_vars and encoding.get("dtype") in _COMPACT_DTYPES:
                if not all(p.var_meta[sname].compact for p in ordered):
                    encoding.pop("dtype")
            if sname == time_dim:
                new_var = xr.Variable(time_dims, combined_time, attrs=time_attrs, encoding=time_enc)
            elif is_dim_coord and eager is not None:
                if sname in tolerated_coords and ordered_paths[0] != template_path:
                    with _open_netcdf(ordered_paths[0], mask_and_scale) as ref:
                        eager = ref.variables[sname].values
                new_var = xr.Variable(dims, eager, attrs=attrs, encoding=encoding)
            else:
                time_axis = dims.index(time_dim) if time_dim in dims else None
                if time_axis is not None:
                    out_shape = list(shape)
                    out_shape[time_axis] = int(all_days.size)
                    file_modes = tuple(
                        p.var_meta.get(sname, _VarMeta(np.dtype(dtype))).read_mode
                        for p in ordered
                    )
                else:
                    out_shape = list(shape)
                    file_modes = (
                        ordered[0].var_meta.get(sname, _VarMeta(np.dtype(dtype))).read_mode,
                    )
                backend = _LazyMultiFileArray(
                    ordered_paths,
                    cum,
                    sname,
                    tuple(out_shape),
                    dtype,
                    time_axis=time_axis,
                    time_dim=time_dim,
                    mask_and_scale=mask_and_scale,
                    file_modes=file_modes,
                )
                new_var = xr.Variable(
                    dims, xr_indexing.LazilyIndexedArray(backend), attrs=attrs, encoding=encoding
                )
            if is_coord:
                coords[sname] = new_var
            else:
                data_vars[sname] = new_var
        for cname, (max_diff, eff_atol, n_affected) in tolerated_coords.items():
            warnings.warn(
                f"Coordinate '{cname}' differs across {n_affected} of {len(probes)} files "
                f"(max abs diff {max_diff:.3e} <= {eff_atol:.1e}); using values from earliest file "
                f"'{ordered_paths[0].name}'.",
                UserWarning,
                stacklevel=3,
            )
        out = _LazyMultiFileDataset(data_vars=data_vars, coords=coords, attrs=template_attrs)
        out.encoding.update(template_encoding)
        out._mx_multifile_manifest = MultiFileManifest(
            paths=ordered_paths,
            time_dim=time_dim,
            time_cum_offsets=cum,
            calendar=cal0,
        )
        return out
    finally:
        try:
            template_ds.close()
        except Exception:
            pass
