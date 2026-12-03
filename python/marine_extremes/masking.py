"""Explicit user-controlled masking helpers (boolean masks, auxiliary variables, value/range exclusion)."""

from __future__ import annotations

import math
from typing import Any, Literal, Sequence

import numpy as np
import xarray as xr

from marine_extremes.cf import resolve_time_dim
from marine_extremes.streaming import OpenedInput, _squeeze_singleton_dims


def _as_numpy_or_da(obj: Any, name: str) -> xr.DataArray | np.ndarray:
    if isinstance(obj, (xr.DataArray, np.ndarray)):
        return obj
    raise TypeError(f"{name} must be an xarray.DataArray or numpy.ndarray, got {type(obj).__name__}.")


def _check_bool_array(obj: Any, name: str) -> xr.DataArray | np.ndarray:
    arr = _as_numpy_or_da(obj, name)
    if np.dtype(arr.dtype) != np.dtype(bool):
        raise TypeError(
            f"{name} must have boolean dtype (True=keep, False=exclude), got dtype={arr.dtype!r}. "
            "Use mx.build_mask(...) to convert numeric values or auxiliary variables into a boolean mask."
        )
    return arr


def _unwrap_0d_ndarray(val: Any) -> Any:
    if isinstance(val, np.ndarray) and val.ndim == 0:
        return val.item()
    return val


def _check_finite_float(val: Any, name: str) -> float:
    val = _unwrap_0d_ndarray(val)
    if isinstance(val, (bool, np.bool_)):
        raise TypeError(f"{name} must be a finite number, got bool {val!r}.")
    out = float(val)
    if not math.isfinite(out):
        raise ValueError(f"{name} must be finite, got {val!r}.")
    return out


def _check_finite_number(val: Any, name: str) -> int | float:
    val = _unwrap_0d_ndarray(val)
    if isinstance(val, (bool, np.bool_)):
        raise TypeError(f"{name} must be a finite number, got bool {val!r}.")
    if isinstance(val, (int, np.integer)):
        return int(val)
    out = float(val)
    if not math.isfinite(out):
        raise ValueError(f"{name} must be finite, got {val!r}.")
    return out


def _normalize_range(rng: Any, name: str) -> tuple[float | None, float | None]:
    if not isinstance(rng, Sequence) or isinstance(rng, (str, bytes, bytearray)) or len(rng) != 2:
        raise ValueError(f"{name} must be a (low, high) 2-tuple, got {rng!r}.")
    lo = None if rng[0] is None else _check_finite_float(rng[0], f"{name}[0]")
    hi = None if rng[1] is None else _check_finite_float(rng[1], f"{name}[1]")
    if lo is None and hi is None:
        raise ValueError(f"{name} must specify at least one finite bound (low or high).")
    if lo is not None and hi is not None and lo > hi:
        raise ValueError(f"{name} lower bound {lo} exceeds upper bound {hi}.")
    return lo, hi


def _parse_inclusive(val: bool | str, name: str) -> tuple[bool, bool]:
    if isinstance(val, (bool, np.bool_)):
        b = bool(val)
        return (b, b)
    if isinstance(val, str):
        v = val.strip().lower()
        if v == "both":
            return (True, True)
        if v == "neither":
            return (False, False)
        if v == "left":
            return (True, False)
        if v == "right":
            return (False, True)
    raise ValueError(f"{name} must be bool or one of 'both', 'neither', 'left', 'right', got {val!r}.")


def _in_bounds(
    arr: Any,
    lo: float | None,
    hi: float | None,
    *,
    inc_lo: bool = True,
    inc_hi: bool = True,
) -> Any:
    lo_c = ((arr >= lo) if inc_lo else (arr > lo)) if lo is not None else None
    hi_c = ((arr <= hi) if inc_hi else (arr < hi)) if hi is not None else None
    if lo_c is not None and hi_c is not None:
        return lo_c & hi_c
    return lo_c if lo_c is not None else hi_c


def _normalize_values(values: float | Sequence[float] | np.ndarray, name: str) -> list[int | float]:
    if isinstance(values, np.ndarray):
        if values.ndim == 0:
            vals: list[Any] = [values.item()]
        elif values.ndim == 1:
            vals = values.tolist()
        else:
            raise ValueError(f"{name} array must be 0D or 1D, got {values.ndim}D.")
    elif isinstance(values, Sequence) and not isinstance(values, (str, bytes, bytearray)):
        vals = list(values)
    else:
        vals = [values]
    if not vals:
        raise ValueError(f"{name} sequence must not be empty.")
    return [_check_finite_number(raw_v, name) for raw_v in vals]


def _values_overlap(a: int | float, b: int | float, tol: float) -> bool:
    if isinstance(a, int) and isinstance(b, int):
        diff_int = abs(a - b)
        if tol == 0.0:
            return diff_int == 0
        two_tol = 2.0 * tol
        if math.isfinite(two_tol):
            return diff_int <= two_tol
        return (diff_int * 0.5) <= tol
    af, bf = float(a), float(b)
    two_tol = 2.0 * tol
    if math.isfinite(two_tol) and math.isfinite(af - bf):
        return abs(af - bf) <= two_tol
    return abs(af * 0.5 - bf * 0.5) <= tol


def _all_false_like(arr: Any) -> Any:
    if isinstance(arr, xr.DataArray):
        return xr.zeros_like(arr, dtype=bool)
    return np.zeros_like(arr, dtype=bool)


def _match_normalized_values(arr: Any, vals: Sequence[int | float], tol: float) -> Any:
    dtype = np.dtype(arr.dtype)
    matched: Any = None
    if np.issubdtype(dtype, np.integer):
        info = np.iinfo(dtype)
        for v in vals:
            if isinstance(v, int):
                step = 0 if tol == 0.0 else math.floor(tol)
                lo_i = v - step
                hi_i = v + step
            else:
                lo_f = v - tol
                hi_f = v + tol
                lo_i = info.min if (not math.isfinite(lo_f) and lo_f < 0.0) else math.ceil(lo_f)
                hi_i = info.max if (not math.isfinite(hi_f) and hi_f > 0.0) else math.floor(hi_f)
            if lo_i > hi_i or hi_i < info.min or lo_i > info.max:
                hit = _all_false_like(arr)
            else:
                lo_c = max(lo_i, info.min)
                hi_c = min(hi_i, info.max)
                if lo_c == hi_c:
                    hit = arr == dtype.type(lo_c)
                else:
                    hit = (arr >= dtype.type(lo_c)) & (arr <= dtype.type(hi_c))
            matched = hit if matched is None else (matched | hit)
        return matched

    if np.issubdtype(dtype, np.floating):
        fmax = float(np.finfo(dtype).max)
        for v in vals:
            vf = float(v)
            lo = vf - tol
            hi = vf + tol
            if lo > fmax or hi < -fmax:
                hit = _all_false_like(arr)
            else:
                lo_c = dtype.type(max(lo, -fmax))
                hi_c = dtype.type(min(hi, fmax))
                if lo_c == hi_c:
                    hit = arr == lo_c
                else:
                    hit = (arr >= lo_c) & (arr <= hi_c)
            matched = hit if matched is None else (matched | hit)
        return matched

    for v in vals:
        hit = np.abs(arr - float(v)) <= tol
        matched = hit if matched is None else (matched | hit)
    return matched


def _match_values(arr: Any, exclude_value: float | Sequence[float] | np.ndarray, tol: float, name: str) -> Any:
    return _match_normalized_values(arr, _normalize_values(exclude_value, name), tol)


def _align_da(ref: xr.DataArray, da: xr.DataArray, name: str) -> xr.DataArray:
    """Validate dim sizes and lazily align ``da`` coordinates to ``ref`` without evaluating data."""
    for d in da.dims:
        if d in ref.dims and da.sizes[d] != ref.sizes[d]:
            raise ValueError(f"{name} dim '{d}' has length {da.sizes[d]}, expected {ref.sizes[d]}.")
    try:
        _, aligned = xr.align(ref, da, join="inner", copy=False)
    except Exception as exc:
        raise ValueError(f"{name} coordinate alignment failed: {exc}") from exc
    for d in aligned.dims:
        if d in ref.dims and aligned.sizes[d] != ref.sizes[d]:
            raise ValueError(
                f"{name} coordinate mismatch along dim '{d}' (aligned length {aligned.sizes[d]} != {ref.sizes[d]})."
            )
    return aligned


def _combine_conditions(conds: list[xr.DataArray | np.ndarray], ref_da: xr.DataArray | None) -> xr.DataArray | np.ndarray:
    if ref_da is None:
        acc = conds[0]
        for c in conds[1:]:
            try:
                np.broadcast_shapes(acc.shape, c.shape)
            except ValueError as exc:
                raise ValueError(f"Mask condition shape mismatch: {acc.shape} vs {c.shape}.") from exc
            acc = np.logical_and(acc, c)
        return acc

    acc_da: xr.DataArray | None = None
    for c in conds:
        if isinstance(c, xr.DataArray):
            unknown = [d for d in c.dims if d not in ref_da.dims]
            if unknown:
                raise ValueError(f"Mask condition has unexpected dims {unknown}; expected subset of {ref_da.dims}.")
            cur = _align_da(ref_da, c, "mask condition")
        else:
            if c.ndim == 0:
                cur = xr.DataArray(bool(c))
            elif c.shape == ref_da.shape:
                cur = xr.DataArray(c, dims=ref_da.dims)
            else:
                raise ValueError(
                    f"NumPy mask condition shape {c.shape} does not match reference DataArray shape {ref_da.shape}; "
                    "pass an xarray.DataArray with labeled dimensions for lower-dimensional masks."
                )
        acc_da = cur if acc_da is None else (acc_da & cur)
    assert acc_da is not None
    return acc_da


def normalize_mask(
    mask: xr.DataArray | np.ndarray | None,
    opened: OpenedInput,
    *,
    squeeze_singleton: bool | str | Sequence[str] = False,
) -> xr.DataArray | None:
    """Validate and align an explicit boolean mask onto ``opened`` without eager full-array evaluation."""
    if mask is None:
        return None
    checked = _check_bool_array(mask, "mask")

    n_time = int(opened.da.sizes[opened.time_dim])
    sp_dims = opened.spatial_dims
    sp_shape = opened.spatial_shape

    if isinstance(checked, xr.DataArray):
        da = _squeeze_singleton_dims(checked, opened.time_dim, squeeze_singleton)
        allowed = {opened.time_dim, *sp_dims}
        unknown = [d for d in da.dims if d not in allowed]
        if unknown:
            raise ValueError(
                f"mask has unexpected dims {unknown}; expected subset of ({opened.time_dim!r}, *{sp_dims})."
            )
        return _align_da(opened.da, da, "mask")

    arr = np.asarray(checked, dtype=bool)
    if arr.ndim == 0:
        return xr.DataArray(bool(arr))
    if not sp_dims:
        if arr.shape == (n_time,):
            return xr.DataArray(arr, dims=(opened.time_dim,))
        raise ValueError(f"1D mask shape {arr.shape} does not match length ({n_time},).")
    if arr.shape == sp_shape:
        return xr.DataArray(arr, dims=sp_dims)
    time_first = arr.shape == (n_time, *sp_shape)
    time_last = arr.shape == (*sp_shape, n_time)
    if time_first and time_last:
        use_first = opened.da.dims[0] == opened.time_dim
        dims = (opened.time_dim, *sp_dims) if use_first else (*sp_dims, opened.time_dim)
        return xr.DataArray(arr, dims=dims)
    if time_first:
        return xr.DataArray(arr, dims=(opened.time_dim, *sp_dims))
    if time_last:
        return xr.DataArray(arr, dims=(*sp_dims, opened.time_dim))
    raise ValueError(
        f"mask array shape {arr.shape} does not match spatial shape {sp_shape}, "
        f"{(n_time, *sp_shape)}, or {(*sp_shape, n_time)}; pass an xarray.DataArray with labeled dims for partial spatial masks."
    )


def build_mask(
    data: xr.DataArray | np.ndarray | None = None,
    *,
    mask: xr.DataArray | np.ndarray | None = None,
    invert_mask: bool = False,
    aux: xr.DataArray | np.ndarray | None = None,
    aux_max: float | None = None,
    aux_min: float | None = None,
    aux_inclusive: bool | Literal["both", "neither", "left", "right"] = True,
    aux_exclude_value: float | Sequence[float] | np.ndarray | None = None,
    aux_na_value: float | Sequence[float] | np.ndarray | None = None,
    aux_nan_as_valid: bool | None = None,
    exclude_value: float | Sequence[float] | np.ndarray | None = None,
    atol: float = 1e-6,
    exclude_range: tuple[float | None, float | None] | None = None,
    valid_range: tuple[float | None, float | None] | None = None,
    scope: Literal["step", "pixel"] = "step",
    max_excluded_fraction: float = 0.0,
    time_dim: str | int | None = "auto",
) -> xr.DataArray | np.ndarray:
    """Build a lazy boolean mask (``True``=keep, ``False``=exclude) from explicit rules.

    Supports any combination of:
    - Boolean ``mask`` (with ``invert_mask=True`` when the input marks excluded points as ``True``).
    - Auxiliary variable ``aux`` (such as sea-ice concentration or QC flags) with explicit
      ``aux_max`` / ``aux_min``, ``aux_inclusive`` (closed/open/half-open), ``aux_exclude_value``
      (bad-value codes always forced to ``False``), ``aux_na_value`` (no-data sentinel codes
      treated identically to ``NaN`` under ``aux_nan_as_valid``, e.g. ``255`` in raw ``uint8``
      sea-ice files), and required ``aux_nan_as_valid`` semantics.
    - Custom data value or range rules (``exclude_value``, ``exclude_range``, ``valid_range``),
      preserving existing ``NaN`` gaps in ``data`` as unexcluded so missingness is not
      conflated with masked phenomena under ``scope="pixel"``.
    """
    if scope not in ("step", "pixel"):
        raise ValueError(f"scope must be 'step' or 'pixel', got {scope!r}.")
    max_frac = _check_finite_float(max_excluded_fraction, "max_excluded_fraction")
    if not (0.0 <= max_frac <= 1.0):
        raise ValueError(f"max_excluded_fraction must be in [0.0, 1.0], got {max_excluded_fraction!r}.")
    tol = _check_finite_float(atol, "atol")
    if tol < 0.0:
        raise ValueError(f"atol must be >= 0, got {atol!r}.")
    inc_lo, inc_hi = _parse_inclusive(aux_inclusive, "aux_inclusive")
    if isinstance(time_dim, (bool, np.bool_)):
        raise TypeError("time_dim must be a dimension name, axis integer, 'auto', or None, not bool.")

    need_data = exclude_value is not None or exclude_range is not None or valid_range is not None
    if aux is None and (
        aux_max is not None
        or aux_min is not None
        or aux_exclude_value is not None
        or aux_na_value is not None
        or aux_nan_as_valid is not None
        or not (inc_lo and inc_hi)
    ):
        raise ValueError(
            "aux_max, aux_min, aux_inclusive, aux_exclude_value, aux_na_value, and aux_nan_as_valid require aux to be provided."
        )
    if not need_data and mask is None and aux is None:
        raise ValueError("build_mask requires at least one criterion (mask, aux, exclude_value, exclude_range, or valid_range).")
    if need_data and data is None:
        raise ValueError("data must be provided when using exclude_value, exclude_range, or valid_range.")
    if invert_mask and mask is None:
        raise ValueError("invert_mask=True requires mask to be provided.")

    if data is not None:
        data = _as_numpy_or_da(data, "data")

    conds: list[xr.DataArray | np.ndarray] = []
    ref_da: xr.DataArray | None = data if isinstance(data, xr.DataArray) else None
    if ref_da is None:
        # Reference must cover the union of condition dims (e.g. spatial mask + time-varying aux).
        for cand in (mask, aux):
            if isinstance(cand, xr.DataArray) and (ref_da is None or len(cand.dims) > len(ref_da.dims)):
                ref_da = cand

    if mask is not None:
        m_arr = _check_bool_array(mask, "mask")
        if ref_da is None and isinstance(m_arr, xr.DataArray):
            ref_da = m_arr
        conds.append(~m_arr if invert_mask else m_arr)

    if aux is not None:
        aux = _as_numpy_or_da(aux, "aux")
        if aux_max is None and aux_min is None and aux_exclude_value is None and aux_na_value is None:
            raise ValueError("aux requires at least one of aux_max, aux_min, aux_exclude_value, or aux_na_value.")
        if aux_nan_as_valid is None or not isinstance(aux_nan_as_valid, (bool, np.bool_)):
            raise ValueError(
                "aux requires explicit boolean aux_nan_as_valid (True if aux=NaN means valid/ice-free, False if invalid)."
            )
        lo_a = None if aux_min is None else _check_finite_float(aux_min, "aux_min")
        hi_a = None if aux_max is None else _check_finite_float(aux_max, "aux_max")
        if lo_a is not None and hi_a is not None:
            if lo_a > hi_a:
                raise ValueError(f"aux_min ({lo_a}) exceeds aux_max ({hi_a}).")
            if lo_a == hi_a and not (inc_lo and inc_hi):
                raise ValueError(f"aux_min == aux_max ({lo_a}) produces an empty interval with aux_inclusive={aux_inclusive!r}.")
        na_vals = None if aux_na_value is None else _normalize_values(aux_na_value, "aux_na_value")
        ex_vals = None if aux_exclude_value is None else _normalize_values(aux_exclude_value, "aux_exclude_value")
        if aux_max is None and aux_min is None and aux_exclude_value is None and bool(aux_nan_as_valid):
            raise ValueError(
                "aux_na_value with aux_nan_as_valid=True has no effect without aux_max, aux_min, or aux_exclude_value "
                "(use aux_nan_as_valid=False or aux_exclude_value to exclude those codes)."
            )
        if na_vals is not None and ex_vals is not None:
            for a in na_vals:
                for b in ex_vals:
                    if _values_overlap(a, b, tol):
                        raise ValueError(
                            f"aux_na_value ({a}) and aux_exclude_value ({b}) must not overlap within 2*atol={2.0 * tol}."
                        )
        if ref_da is None and isinstance(aux, xr.DataArray):
            ref_da = aux
        is_aux_na = np.isnan(aux)
        if na_vals is not None:
            is_aux_na = is_aux_na | _match_normalized_values(aux, na_vals, tol)
        valid_aux = np.isfinite(aux) & (~is_aux_na)
        if lo_a is not None or hi_a is not None:
            valid_aux = valid_aux & _in_bounds(aux, lo_a, hi_a, inc_lo=inc_lo, inc_hi=inc_hi)
        keep_aux = (is_aux_na | valid_aux) if bool(aux_nan_as_valid) else valid_aux
        if ex_vals is not None:
            keep_aux = keep_aux & (~_match_normalized_values(aux, ex_vals, tol))
        conds.append(keep_aux)

    if need_data:
        assert data is not None
        is_nan_d = np.isnan(data)
        if exclude_value is not None:
            conds.append(~((~is_nan_d) & _match_values(data, exclude_value, tol, "exclude_value")))
        if exclude_range is not None:
            lo_e, hi_e = _normalize_range(exclude_range, "exclude_range")
            conds.append(~((~is_nan_d) & _in_bounds(data, lo_e, hi_e)))
        if valid_range is not None:
            lo_v, hi_v = _normalize_range(valid_range, "valid_range")
            conds.append(is_nan_d | (np.isfinite(data) & _in_bounds(data, lo_v, hi_v)))

    keep = _combine_conditions(conds, ref_da)
    if scope == "step":
        return keep

    if isinstance(keep, xr.DataArray):
        if isinstance(time_dim, int):
            if not (-keep.ndim <= time_dim < keep.ndim):
                raise ValueError(f"time_dim axis {time_dim} out of range for {keep.ndim}D mask.")
            t_name = str(keep.dims[time_dim])
        else:
            t_req = "auto" if time_dim is None else str(time_dim)
            try:
                t_name = str(resolve_time_dim(keep, t_req))
            except ValueError as exc:
                raise ValueError("scope='pixel' requires an input with a resolvable time dimension.") from exc
            if t_name not in keep.dims:
                raise ValueError("scope='pixel' requires the time dimension to be present in the mask.")
        return ((~keep).mean(dim=t_name)) <= max_frac

    if keep.ndim == 0:
        raise ValueError("scope='pixel' cannot collapse a 0D mask.")
    if isinstance(time_dim, int):
        if not (-keep.ndim <= time_dim < keep.ndim):
            raise ValueError(f"time_dim axis {time_dim} out of range for {keep.ndim}D mask.")
        axis = time_dim
    elif time_dim in ("auto", None):
        axis = 0
    else:
        raise ValueError(
            f"time_dim={time_dim!r} requires an xarray.DataArray with named dims; pass an integer axis or 'auto' for numpy.ndarray."
        )
    return ((~keep).mean(axis=axis)) <= max_frac
