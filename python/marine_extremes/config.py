"""YAML/JSON config loader for users who run detection from one config file."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import xarray as xr
import yaml

from marine_extremes import geography
from marine_extremes.api import detect
from marine_extremes.baselines import (
    DetrendedBaseline,
    ExternalClimatology,
    FixedBaseline,
    FixedThreshold,
    MovingBaseline,
)
from marine_extremes.cf import resolve_time_dim, select_dataset_var
from marine_extremes.compat import CompatProfile
from marine_extremes.io import align_out_suffix, resolve_out_format
from marine_extremes.masking import LazyMask, _normalize_values, _values_overlap, build_mask, get_lazy_mask_spec
from marine_extremes.parameters import validate_int_param
from marine_extremes.result import DetectResult
from marine_extremes.streaming import (
    metadata_only,
    open_path_dataset,
    resolve_config_input_paths,
    resolve_region_dim,
    slice_region,
    split_region,
    validate_output_path,
)

_BASELINE_KEYS: dict[str, frozenset[str]] = {
    "fixed": frozenset({"kind", "start", "end", "clim_data", "clim_time", "clim_var"}),
    "detrended": frozenset({"kind", "method", "start", "end", "fit_period", "deseasonalize"}),
    "moving": frozenset({"kind", "window_years", "center", "boundary", "clim_data", "clim_time", "clim_var"}),
    "threshold": frozenset({"kind", "threshold_high", "threshold_low", "climatology"}),
    "external": frozenset({"kind", "seas", "thresh_high", "thresh_low"}),
}

_MASK_KEYS = frozenset(
    {
        "mask",
        "file",
        "var",
        "invert_mask",
        "aux",
        "aux_file",
        "aux_max",
        "aux_min",
        "aux_inclusive",
        "aux_exclude_value",
        "aux_na_value",
        "aux_nan_as_valid",
        "exclude_value",
        "atol",
        "exclude_range",
        "valid_range",
        "data_var",
        "scope",
        "max_excluded_fraction",
        "time_dim",
        "align_time",
    }
)


def _as_optional_pair(val: Any, name: str) -> tuple[Any, Any] | None:
    if val is None:
        return None
    if isinstance(val, Sequence) and not isinstance(val, (str, bytes, bytearray)) and len(val) == 2:
        return (val[0], val[1])
    raise ValueError(f"{name} must be a 2-element sequence, got {val!r}.")


# Top-level and nested config keys whose values must be actual booleans.
_BOOLEAN_CONFIG_KEYS = frozenset({
    "return_clim",
    "return_valid_count",
    "return_intensity_ts",
    "return_daily_category_ts",
    "return_event_category_ts",
    "return_diagnostics",
    "progress",
    "zarr_region",
    "invert_mask",
    "aux_nan_as_valid",
    "deseasonalize",
    "center",
    "strict_inequality",
})
_AUX_INCLUSIVE_VALUES = frozenset({"both", "neither", "left", "right"})


def _require_config_bool(value: Any, name: str) -> bool:
    if not isinstance(value, bool):
        raise ValueError(
            f"Config option {name!r} must be a boolean (true/false), got {value!r} "
            f"({type(value).__name__}); quoted strings such as 'false'/'true' are not accepted."
        )
    return value


def _validate_config_booleans(node: Any, path: str = "$") -> None:
    """Reject string booleans (and other non-boolean values) for boolean config keys."""
    if isinstance(node, dict):
        for key, value in node.items():
            child_path = f"{path}.{key}"
            if key in _BOOLEAN_CONFIG_KEYS:
                if key == "aux_nan_as_valid" and value is None:
                    pass
                else:
                    _require_config_bool(value, child_path)
            elif key == "aux_inclusive":
                if isinstance(value, bool):
                    pass
                elif isinstance(value, str) and value in _AUX_INCLUSIVE_VALUES:
                    pass
                else:
                    raise ValueError(
                        f"Config option {child_path!r} must be a boolean or one of "
                        f"{sorted(_AUX_INCLUSIVE_VALUES)}, got {value!r}."
                    )
            elif key == "squeeze_singleton" and isinstance(value, str) and value.strip().lower() in ("true", "false"):
                raise ValueError(
                    f"Config option {child_path!r} received the string boolean {value!r}; "
                    "use an unquoted YAML/JSON boolean or a dimension name."
                )
            _validate_config_booleans(value, child_path)
    elif isinstance(node, list):
        for i, item in enumerate(node):
            _validate_config_booleans(item, f"{path}[{i}]")


class _UniqueKeySafeLoader(yaml.SafeLoader):
    """PyYAML SafeLoader that rejects duplicate explicit mapping keys.

    YAML merge keys (``<<``) are handled per the YAML merge specification:
    explicit keys override merged keys, while duplicate explicit keys (including
    keys repeated across entries) raise ValueError with the key and line number.
    """

    def construct_mapping(self, node: Any, deep: bool = False) -> dict[Any, Any]:
        if not isinstance(node, yaml.MappingNode):
            raise yaml.constructor.ConstructorError(
                None, None, f"expected a mapping node, but found {node.id}", node.start_mark
            )
        explicit: dict[Any, Any] = {}
        explicit_lines: dict[Any, int] = {}
        merged: dict[Any, Any] = {}
        merge_line: int | None = None
        for key_node, value_node in node.value:
            if key_node.tag == "tag:yaml.org,2002:merge":
                line = key_node.start_mark.line + 1
                column = key_node.start_mark.column + 1
                if merge_line is not None:
                    raise ValueError(
                        f"duplicate merge key '<<' in YAML mapping at line {line}, column {column} "
                        f"(first defined at line {merge_line})."
                    )
                merge_line = line
                merged_value = self.construct_object(value_node, deep=True)
                sources = merged_value if isinstance(merged_value, list) else [merged_value]
                for src in sources:
                    if not isinstance(src, dict):
                        raise yaml.constructor.ConstructorError(
                            "while constructing a mapping", node.start_mark,
                            "merge key '<<' expects a mapping or list of mappings", value_node.start_mark,
                        )
                    for k, v in src.items():
                        if k not in merged:
                            merged[k] = v
                continue
            key = self.construct_object(key_node, deep=deep)
            try:
                hash(key)
            except TypeError as exc:
                raise yaml.constructor.ConstructorError(
                    "while constructing a mapping", node.start_mark,
                    "found unhashable key", key_node.start_mark,
                ) from exc
            if key in explicit:
                first_line = explicit_lines.get(key)
                line = key_node.start_mark.line + 1
                column = key_node.start_mark.column + 1
                detail = f" at line {line}, column {column}"
                if first_line is not None:
                    detail += f" (first defined at line {first_line})"
                raise ValueError(f"duplicate key {key!r} in YAML mapping{detail}.")
            explicit[key] = self.construct_object(value_node, deep=deep)
            explicit_lines[key] = key_node.start_mark.line + 1
        merged.update(explicit)
        return merged


class _JsonPairs(list):
    pass


def _json_pairs_hook(pairs: list[tuple[str, Any]]) -> _JsonPairs:
    return _JsonPairs(pairs)


def _reconstruct_unique_json(node: Any, path: str = "$") -> Any:
    if isinstance(node, _JsonPairs):
        result: dict[str, Any] = {}
        for key, value in node:
            if key in result:
                child = f"{path}.{key}" if str(key).isidentifier() else f"{path}[{key!r}]"
                raise ValueError(f"duplicate key {key!r} in JSON config at {child}.")
            child = f"{path}.{key}" if str(key).isidentifier() else f"{path}[{key!r}]"
            result[key] = _reconstruct_unique_json(value, child)
        return result
    if isinstance(node, list):
        return [_reconstruct_unique_json(item, f"{path}[{i}]") for i, item in enumerate(node)]
    return node


def _load_config(path: str | Path) -> dict[str, Any]:
    p = Path(path)
    text = p.read_text(encoding="utf-8")
    if p.suffix in (".yaml", ".yml"):
        loaded = yaml.load(text, Loader=_UniqueKeySafeLoader)
    elif p.suffix == ".json":
        loaded = _reconstruct_unique_json(json.loads(text, object_pairs_hook=_json_pairs_hook))
    else:
        raise ValueError(f"Config must be .yaml, .yml, or .json, got {p.suffix}")
    if not isinstance(loaded, dict):
        raise ValueError(f"Config root must be a mapping (key: value), got {type(loaded).__name__}.")
    _validate_config_booleans(loaded)
    return loaded


def _parse_baseline(raw: dict[str, Any] | Sequence[Any] | None) -> Any:
    if raw is None:
        return FixedBaseline()
    if isinstance(raw, Sequence) and not isinstance(raw, (str, bytes, bytearray)):
        start, end = _as_optional_pair(raw, "baseline")  # type: ignore[misc]
        return FixedBaseline(start=start, end=end)
    if not isinstance(raw, dict):
        raise ValueError(f"baseline must be a mapping or 2-element list, got {type(raw).__name__}.")

    kind = raw.get("kind", "fixed")
    allowed = _BASELINE_KEYS.get(kind)
    if allowed is None:
        raise ValueError(f"Unknown baseline kind: {kind!r}.")
    unknown = sorted(set(raw) - allowed)
    if unknown:
        raise ValueError(f"Unknown baseline keys for kind={kind!r}: {unknown}.")

    if kind == "fixed":
        return FixedBaseline(
            start=raw.get("start"),
            end=raw.get("end"),
            clim_data=raw.get("clim_data"),
            clim_time=raw.get("clim_time"),
            clim_var=raw.get("clim_var"),
        )
    if kind == "detrended":
        return DetrendedBaseline(
            method=raw.get("method", "linear"),
            start=raw.get("start"),
            end=raw.get("end"),
            fit_period=_as_optional_pair(raw.get("fit_period"), "baseline.fit_period"),
            deseasonalize=_require_config_bool(raw.get("deseasonalize", True), "baseline.deseasonalize"),
        )
    if kind == "moving":
        return MovingBaseline(
            window_years=validate_int_param(
                "baseline.window_years", raw.get("window_years", 31), minimum=1
            ),
            center=_require_config_bool(raw.get("center", True), "baseline.center"),
            boundary=raw.get("boundary", "clamp"),
            clim_data=raw.get("clim_data"),
            clim_time=raw.get("clim_time"),
            clim_var=raw.get("clim_var"),
        )
    if kind == "threshold":
        return FixedThreshold(
            threshold_high=raw.get("threshold_high"),
            threshold_low=raw.get("threshold_low"),
            climatology=0.0 if raw.get("climatology") is None else raw["climatology"],
        )
    if "seas" not in raw or raw["seas"] is None:
        raise ValueError("baseline.kind='external' requires 'seas'.")
    return ExternalClimatology(
        seas=raw["seas"],
        thresh_high=raw.get("thresh_high"),
        thresh_low=raw.get("thresh_low"),
    )


def _open_and_select(
    path: Any,
    var: str | None,
    closers: list[Any] | None,
) -> Any:
    ds, _ = open_path_dataset(path)
    if closers is not None:
        closers.append(ds)
    return select_dataset_var(ds, var)


def _scalar_finite_float(val: Any) -> float | None:
    import math

    import numpy as np

    arr = np.asarray(val)
    if arr.size != 1:
        return None
    item = arr.item()
    if isinstance(item, (bool, np.bool_)):
        return None
    f = float(item)
    return f if math.isfinite(f) else None


def _extract_unscaled_int_fill_values(da: xr.DataArray) -> list[int] | None:
    """Return integer fill codes if ``da`` is an unscaled disk integer widened by mask_and_scale."""
    import numpy as np

    enc = da.encoding
    enc_dtype = enc.get("dtype")
    if enc_dtype is None or not np.issubdtype(np.dtype(enc_dtype), np.integer):
        return None
    if not np.issubdtype(np.dtype(da.dtype), np.floating):
        return None  # already compact integer or non-float; only optimize mask_and_scale float widening
    if enc.get("_Unsigned") is not None or da.attrs.get("_Unsigned") is not None:
        return None
    scale = enc.get("scale_factor")
    if scale is not None:
        sf = _scalar_finite_float(scale)
        if sf is None or sf != 1.0:
            return None
    offset = enc.get("add_offset")
    if offset is not None:
        of = _scalar_finite_float(offset)
        if of is None or of != 0.0:
            return None
    fills: list[int] = []
    for key in ("_FillValue", "missing_value"):
        raw_v = enc.get(key)
        if raw_v is None:
            continue
        arr_v = np.asarray(raw_v)
        items = [arr_v.item()] if arr_v.ndim == 0 else arr_v.ravel().tolist()
        for item in items:
            if isinstance(item, (bool, np.bool_)):
                return None
            if isinstance(item, (int, np.integer)):
                iv = int(item)
                if iv not in fills:
                    fills.append(iv)
            else:
                return None
    return fills


def _open_aux_and_select(
    path: Any,
    var: str | None,
    closers: list[Any] | None,
    aux_na_value: Any,
    aux_exclude_value: Any,
    atol: float,
    *,
    has_explicit_aux_rule: bool,
) -> tuple[Any, Any]:
    """Open an auxiliary file, preserving compact disk integer dtype when single-file and unscaled."""
    import numpy as np

    ds, paths = open_path_dataset(path)
    try:
        da = select_dataset_var(ds, var)
    except Exception:
        ds.close()
        raise

    # Only optimize single-file/store inputs so multi-file globs with heterogeneous _FillValue/scale_factor stay safe.
    auto_fills = _extract_unscaled_int_fill_values(da) if (has_explicit_aux_rule and len(paths) == 1) else None
    if auto_fills is not None:
        can_raw = True
        merged_na = aux_na_value
        try:
            tol = float(atol)
            # NetCDF _FillValue is exact equality; only auto-inject into aux_na_value when floor(tol) == 0.
            if auto_fills and (isinstance(atol, (bool, np.bool_)) or not (0.0 <= tol < 1.0)):
                can_raw = False
            if can_raw and aux_exclude_value is not None and auto_fills:
                ex_vals = _normalize_values(aux_exclude_value, "aux_exclude_value")
                if any(_values_overlap(fv, ev, tol) for fv in auto_fills for ev in ex_vals):
                    can_raw = False
            if can_raw and auto_fills:
                if aux_na_value is None:
                    merged_na = auto_fills[0] if len(auto_fills) == 1 else list(auto_fills)
                else:
                    cur = _normalize_values(aux_na_value, "aux_na_value")
                    for fv in auto_fills:
                        if not any((not isinstance(c, bool)) and c == fv for c in cur):
                            cur.append(fv)
                    merged_na = cur[0] if len(cur) == 1 else cur
        except Exception:
            can_raw = False

        if can_raw:
            ds_raw = None
            try:
                ds_raw, _ = open_path_dataset(path, mask_and_scale=False)
                da_raw = select_dataset_var(ds_raw, var)
                if np.issubdtype(np.dtype(da_raw.dtype), np.integer) and da_raw.shape == da.shape and da_raw.dims == da.dims:
                    # Preserve decoded coordinates from ds so CF-packed lat/lon/time coords never lose scaling.
                    decoded_coords = {d: da.coords[d] for d in da.dims if d in da.coords}
                    if decoded_coords:
                        da_raw = da_raw.assign_coords(decoded_coords)
                    ds.close()
                    if closers is not None:
                        closers.append(ds_raw)
                    return da_raw, merged_na
                ds_raw.close()
            except Exception:
                if ds_raw is not None:
                    try:
                        ds_raw.close()
                    except Exception:
                        pass
    if closers is not None:
        closers.append(ds)
    return da, aux_na_value


def _slice_da_for_region(arr: Any, region: dict[str, list[float]] | None, time_dim: str | None) -> Any:
    """Pre-slice a lazy DataArray by `region` before eager mask evaluation."""
    if region is None or not isinstance(arr, xr.DataArray):
        return arr
    t_dim = time_dim if (time_dim and time_dim != "auto") else ("time" if "time" in arr.dims else None)
    sub_reg: dict[str, list[float]] = {}
    for raw_d, b in region.items():
        if raw_d == t_dim:
            continue
        try:
            d = str(resolve_region_dim(arr, raw_d, time_dim=t_dim))
        except ValueError:
            continue
        sub_reg[d] = b
    return slice_region(arr, sub_reg, time_dim=t_dim) if sub_reg else arr


def _parse_mask(
    raw: dict[str, Any] | None,
    ds: Any = None,
    data: Any = None,
    *,
    default_var: str | None = None,
    region: dict[str, list[float]] | None = None,
    time_dim: str | None = "auto",
    align_time: str = "exact",
    closers: list[Any] | None = None,
) -> Any:
    if raw is None:
        return None
    if not isinstance(raw, dict):
        raise ValueError(f"mask must be a mapping, got {type(raw).__name__}.")
    unknown = sorted(set(raw) - _MASK_KEYS)
    if unknown:
        raise ValueError(f"Unknown mask keys: {unknown}.")

    if raw.get("file") is not None:
        mask_arr = _open_and_select(raw["file"], raw.get("var"), closers)
    elif isinstance(raw.get("mask"), str):
        if ds is None:
            raise ValueError("mask variable name requires a dataset to resolve variables.")
        mask_arr = select_dataset_var(ds, raw["mask"], time_dim=time_dim)
    else:
        mask_arr = raw.get("mask")

    aux_na_value = raw.get("aux_na_value")
    aux_exclude_value = raw.get("aux_exclude_value")
    mask_atol = raw.get("atol", 1e-6)
    has_explicit_aux_rule = any(
        raw.get(k) is not None for k in ("aux_max", "aux_min", "aux_exclude_value", "aux_na_value")
    )
    if raw.get("aux_file") is not None:
        aux, aux_na_value = _open_aux_and_select(
            raw["aux_file"],
            raw.get("aux"),
            closers,
            aux_na_value,
            aux_exclude_value,
            mask_atol,
            has_explicit_aux_rule=has_explicit_aux_rule,
        )
    elif isinstance(raw.get("aux"), str):
        if ds is None:
            raise ValueError("mask.aux requires a dataset to resolve variable names.")
        aux = select_dataset_var(ds, raw["aux"], time_dim=time_dim)
    else:
        aux = raw.get("aux")

    need_data = any(raw.get(k) is not None for k in ("exclude_value", "exclude_range", "valid_range"))
    data_is_primary = False
    if need_data and data is None:
        if ds is None:
            raise ValueError("mask with exclude_value/exclude_range/valid_range requires data or dataset.")
        raw_data_var = raw.get("data_var")
        req_data_var = default_var if raw_data_var is None else raw_data_var
        data = select_dataset_var(ds, req_data_var, time_dim=time_dim)
        if raw_data_var is None or req_data_var == default_var:
            data_is_primary = True
        else:
            try:
                primary_da = select_dataset_var(ds, default_var, time_dim=time_dim)
                data_is_primary = data.name == primary_da.name
            except Exception:
                data_is_primary = False

    mask_tdim = raw.get("time_dim", time_dim if time_dim is not None else "auto")
    mask_arr = _slice_da_for_region(mask_arr, region, mask_tdim)
    aux = _slice_da_for_region(aux, region, mask_tdim)
    data = _slice_da_for_region(data, region, mask_tdim)

    invert_mask = _require_config_bool(raw.get("invert_mask", False), "mask.invert_mask")
    aux_nan_as_valid = raw.get("aux_nan_as_valid")
    if aux_nan_as_valid is not None:
        aux_nan_as_valid = _require_config_bool(aux_nan_as_valid, "mask.aux_nan_as_valid")
    aux_inclusive = raw.get("aux_inclusive", True)
    if not isinstance(aux_inclusive, bool) and not (
        isinstance(aux_inclusive, str) and aux_inclusive in _AUX_INCLUSIVE_VALUES
    ):
        raise ValueError(
            f"Config option 'mask.aux_inclusive' must be a boolean or one of "
            f"{sorted(_AUX_INCLUSIVE_VALUES)}, got {aux_inclusive!r}."
        )
    built = build_mask(
        data=data,
        mask=mask_arr,
        invert_mask=invert_mask,
        aux=aux,
        aux_max=raw.get("aux_max"),
        aux_min=raw.get("aux_min"),
        aux_inclusive=aux_inclusive,
        aux_exclude_value=aux_exclude_value,
        aux_na_value=aux_na_value,
        aux_nan_as_valid=aux_nan_as_valid,
        exclude_value=raw.get("exclude_value"),
        atol=mask_atol,
        exclude_range=raw.get("exclude_range"),
        valid_range=raw.get("valid_range"),
        scope=raw.get("scope", "step"),
        max_excluded_fraction=raw.get("max_excluded_fraction", 0.0),
        time_dim=mask_tdim,
        align_time=raw.get("align_time", align_time),
    )
    if data_is_primary:
        if isinstance(built, LazyMask):
            built._data_is_primary_input = True
        elif isinstance(built, xr.DataArray):
            spec = get_lazy_mask_spec(built)
            if spec is not None:
                spec._data_is_primary_input = True
    return built


def run_from_config(
    path: str | Path,
    *,
    shard: Any = None,
    zarr_region: bool | None = None,
    resume: bool = False,
) -> DetectResult:
    """Run detection from a YAML or JSON configuration file."""
    return _run_config(path, shard=shard, zarr_region=zarr_region, resume=resume)


@metadata_only()
def plan_from_config(config_path: str | Path, *, shard=None, zarr_region=False):
    """Validate and estimate the same config as run_from_config without writing anything."""
    return _run_config(config_path, shard=shard, zarr_region=True if zarr_region else None, dry_run=True)


def _run_config(path, *, shard=None, zarr_region=None, init_count=None, dry_run=False, resume=False):
    cfg = _load_config(path)
    if "data" not in cfg or cfg["data"] is None:
        raise ValueError("Config must specify 'data'.")

    data = cfg["data"]
    var = cfg.get("var")
    out = cfg.get("out")
    baseline = _parse_baseline(cfg.get("baseline"))
    mask_cfg = cfg.get("mask")

    detect_kwargs = {
        k: v
        for k, v in cfg.items()
        if k not in ("data", "var", "out", "baseline", "mask")
    }
    if shard is not None:
        detect_kwargs["shard"] = shard
    if zarr_region is not None:
        detect_kwargs["zarr_region"] = bool(zarr_region)
    if "detect_period" in detect_kwargs:
        detect_kwargs["detect_period"] = _as_optional_pair(
            detect_kwargs["detect_period"], "detect_period"
        )
    if isinstance(detect_kwargs.get("compat"), dict):
        compat_fields = dict(detect_kwargs["compat"])
        compat_fields.setdefault("name", "custom")
        detect_kwargs["compat"] = CompatProfile(**compat_fields)

    closers: list[Any] = []
    try:
        ds = None
        mask_region = detect_kwargs.get("region")
        if isinstance(mask_cfg, dict):
            # Guard against out/clim_out overwriting mask.file or mask.aux_file (even if region concat strips encoding.source).
            mask_in_paths: list[Path] = []
            for mk in ("file", "aux_file"):
                if mask_cfg.get(mk) is not None:
                    mask_in_paths.extend(resolve_config_input_paths(mask_cfg[mk]))
            if mask_in_paths:
                if out is not None:
                    out_fmt = detect_kwargs.get("out_format")
                    if out_fmt is not None:
                        eff_out = align_out_suffix(
                            Path(out),
                            resolve_out_format(Path(out), out_format=out_fmt, mat_layout=detect_kwargs.get("mat_layout", "v73")),
                            out_fmt,
                        )
                        validate_output_path(eff_out, mask_in_paths)
                    else:
                        validate_output_path(out, mask_in_paths)
                if detect_kwargs.get("clim_out") is not None:
                    validate_output_path(detect_kwargs["clim_out"], mask_in_paths)
            needs_input_ds = (
                (isinstance(mask_cfg.get("aux"), str) and mask_cfg.get("aux_file") is None)
                or (isinstance(mask_cfg.get("mask"), str) and mask_cfg.get("file") is None)
                or any(mask_cfg.get(k) is not None for k in ("exclude_value", "exclude_range", "valid_range"))
            )
            if needs_input_ds or mask_region:
                ds, _ = open_path_dataset(data)
                closers.append(ds)
            if mask_region:
                time_dim = detect_kwargs.get("time_dim", "auto")
                target = select_dataset_var(ds, var, time_dim=time_dim)
                time_axis = resolve_time_dim(target, time_dim)
                geo = geography.geographic_variables(target, tuple(d for d in target.dims if d != time_axis))
                mask_region, _ = split_region(mask_region, geo)
        mask = (
            _parse_mask(
                mask_cfg,
                ds,
                data=None,
                default_var=var,
                region=mask_region,
                time_dim=detect_kwargs.get("time_dim", "auto"),
                align_time=detect_kwargs.get("align_time", "exact"),
                closers=closers,
            )
            if mask_cfg is not None
            else None
        )
        if dry_run:
            from marine_extremes.planning import plan

            return plan(data, var=var, out=out, baseline=baseline, mask=mask, **detect_kwargs)
        if init_count is not None:
            from marine_extremes.sharding import init_zarr_output

            if out is None:
                raise ValueError("Config must specify 'out' (a .zarr path) for --init-zarr.")
            out_fmt = detect_kwargs.pop("out_format", None)
            if out_fmt is not None:
                fmt = resolve_out_format(Path(out), out_format=out_fmt, mat_layout=cfg.get("mat_layout", "v73"))
                if fmt != "zarr":
                    raise ValueError("--init-zarr requires a .zarr output.")
                out = align_out_suffix(Path(out), fmt, out_fmt)
            for key in ("shard", "zarr_region", "progress", "memory_limit", "mat_layout", "clim_out", "io_strategy", "spool_dir", "cache_dir", "provenance"):
                detect_kwargs.pop(key, None)
            cfg_resume = detect_kwargs.pop("resume", False)
            if not isinstance(cfg_resume, bool):
                raise TypeError("Config field 'resume' must be a boolean.")
            return init_zarr_output(
                data, out, shard_count=init_count, var=var, baseline=baseline, mask=mask, resume=bool(resume or cfg_resume), **detect_kwargs
            )
        detect_kwargs["resume"] = bool(resume)
        return detect(data, var=var, out=out, baseline=baseline, mask=mask, **detect_kwargs)
    finally:
        for obj in closers:
            try:
                obj.close()
            except Exception:
                pass


def init_zarr_from_config(path: str | Path, *, shard_count: int, resume: bool = False) -> Path:
    """Pre-initialize the target ``.zarr`` output defined in a config file for concurrent shard writes."""
    return _run_config(path, init_count=shard_count, resume=resume)


def main(argv: Sequence[str] | None = None) -> None:
    import argparse

    parser = argparse.ArgumentParser(
        prog="marine-extremes-run",
        description="Run marine-extremes detection from a YAML/JSON config file.",
    )
    parser.add_argument("config", help="Path to config.yaml or config.json.")
    parser.add_argument(
        "--shard",
        default=None,
        help="Spatial shard spec ('auto' for Slurm/PBS/MPI job arrays, or 'index/count' like '0/16').",
    )
    parser.add_argument(
        "--zarr-region",
        action="store_true",
        help="Write this shard directly into its exclusive region of a pre-initialized .zarr store.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Skip a shard only after its identity, bounds, and output artifacts are verified.",
    )
    parser.add_argument(
        "--init-zarr",
        action="store_true",
        help="Pre-initialize the target .zarr store aligned to --shards N and exit.",
    )
    parser.add_argument(
        "--shards",
        type=int,
        default=None,
        help="Total shard count N (required with --init-zarr).",
    )
    parser.add_argument("--dry-run", action="store_true", help="Estimate resources without reading fields or writing outputs.")
    parser.add_argument("--json", action="store_true", help="Print the dry-run plan as JSON.")
    args = parser.parse_args(argv)
    if args.json and not args.dry_run:
        parser.error("--json requires --dry-run.")
    if args.dry_run and args.init_zarr:
        parser.error("--dry-run cannot be combined with --init-zarr.")
    if args.init_zarr:
        if args.shards is None or args.shards < 1:
            parser.error("--init-zarr requires --shards N (with N >= 1).")
        if args.shard is not None or args.zarr_region:
            parser.error("--init-zarr cannot be combined with --shard or --zarr-region.")
        dest = init_zarr_from_config(args.config, shard_count=args.shards, resume=args.resume)
        print(f"Initialized Zarr store ({args.shards} shards) -> {dest}")
        return
    if args.shards is not None:
        parser.error("--shards is only valid with --init-zarr (use --shard INDEX/COUNT to run a shard).")
    if args.dry_run:
        estimate = plan_from_config(args.config, shard=args.shard, zarr_region=args.zarr_region)
        print(json.dumps(estimate.to_dict(), indent=2) if args.json else estimate.summary())
        return
    with run_from_config(
        args.config,
        shard=args.shard,
        zarr_region=True if args.zarr_region else None,
        resume=args.resume,
    ) as result:
        dest = result.out_path if result.out_path is not None else "in-memory"
        n_events = len(result.events) if result.events is not None else 0
        print(f"Done: {n_events} events -> {dest}")


if __name__ == "__main__":
    main()
