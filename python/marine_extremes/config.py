"""YAML/JSON config loader for users who run detection from one config file."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Sequence

import xarray as xr
import yaml

from marine_extremes.api import detect
from marine_extremes.baselines import (
    DetrendedBaseline,
    ExternalClimatology,
    FixedBaseline,
    FixedThreshold,
    MovingBaseline,
)
from marine_extremes.cf import select_dataset_var
from marine_extremes.compat import CompatProfile
from marine_extremes.masking import build_mask
from marine_extremes.result import DetectResult
from marine_extremes.streaming import open_path_dataset, resolve_region_dim, slice_region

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
    }
)


def _as_optional_pair(val: Any, name: str) -> tuple[Any, Any] | None:
    if val is None:
        return None
    if isinstance(val, Sequence) and not isinstance(val, (str, bytes, bytearray)) and len(val) == 2:
        return (val[0], val[1])
    raise ValueError(f"{name} must be a 2-element sequence, got {val!r}.")


def _load_config(path: str | Path) -> dict[str, Any]:
    p = Path(path)
    text = p.read_text(encoding="utf-8")
    if p.suffix in (".yaml", ".yml"):
        loaded = yaml.safe_load(text)
    elif p.suffix == ".json":
        loaded = json.loads(text)
    else:
        raise ValueError(f"Config must be .yaml, .yml, or .json, got {p.suffix}")
    if not isinstance(loaded, dict):
        raise ValueError(f"Config root must be a mapping (key: value), got {type(loaded).__name__}.")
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
            deseasonalize=raw.get("deseasonalize", True),
        )
    if kind == "moving":
        return MovingBaseline(
            window_years=raw.get("window_years", 31),
            center=raw.get("center", True),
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
        mask_arr = select_dataset_var(ds, raw["mask"])
    else:
        mask_arr = raw.get("mask")

    if raw.get("aux_file") is not None:
        aux = _open_and_select(raw["aux_file"], raw.get("aux"), closers)
    elif isinstance(raw.get("aux"), str):
        if ds is None:
            raise ValueError("mask.aux requires a dataset to resolve variable names.")
        aux = select_dataset_var(ds, raw["aux"])
    else:
        aux = raw.get("aux")

    need_data = any(raw.get(k) is not None for k in ("exclude_value", "exclude_range", "valid_range"))
    if need_data and data is None:
        if ds is None:
            raise ValueError("mask with exclude_value/exclude_range/valid_range requires data or dataset.")
        data = select_dataset_var(ds, raw.get("data_var", default_var))

    mask_tdim = raw.get("time_dim", "auto")
    mask_arr = _slice_da_for_region(mask_arr, region, mask_tdim)
    aux = _slice_da_for_region(aux, region, mask_tdim)
    data = _slice_da_for_region(data, region, mask_tdim)

    return build_mask(
        data=data,
        mask=mask_arr,
        invert_mask=raw.get("invert_mask", False),
        aux=aux,
        aux_max=raw.get("aux_max"),
        aux_min=raw.get("aux_min"),
        aux_inclusive=raw.get("aux_inclusive", True),
        aux_exclude_value=raw.get("aux_exclude_value"),
        aux_na_value=raw.get("aux_na_value"),
        aux_nan_as_valid=raw.get("aux_nan_as_valid"),
        exclude_value=raw.get("exclude_value"),
        atol=raw.get("atol", 1e-6),
        exclude_range=raw.get("exclude_range"),
        valid_range=raw.get("valid_range"),
        scope=raw.get("scope", "step"),
        max_excluded_fraction=raw.get("max_excluded_fraction", 0.0),
        time_dim=mask_tdim,
    )


def run_from_config(path: str | Path) -> DetectResult:
    """Run detection from a YAML or JSON configuration file."""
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
        if isinstance(mask_cfg, dict):
            needs_input_ds = (
                (isinstance(mask_cfg.get("aux"), str) and mask_cfg.get("aux_file") is None)
                or (isinstance(mask_cfg.get("mask"), str) and mask_cfg.get("file") is None)
                or any(mask_cfg.get(k) is not None for k in ("exclude_value", "exclude_range", "valid_range"))
            )
            if needs_input_ds:
                ds, _ = open_path_dataset(data)
                closers.append(ds)
        mask = (
            _parse_mask(
                mask_cfg,
                ds,
                data=None,
                default_var=var,
                region=detect_kwargs.get("region"),
                closers=closers,
            )
            if mask_cfg is not None
            else None
        )
        return detect(data, var=var, out=out, baseline=baseline, mask=mask, **detect_kwargs)
    finally:
        for obj in closers:
            try:
                obj.close()
            except Exception:
                pass


def main() -> None:
    import sys

    if len(sys.argv) < 2:
        print("Usage: marine-extremes-run <config.yaml>")
        sys.exit(1)
    with run_from_config(sys.argv[1]) as result:
        dest = result.out_path if result.out_path is not None else "in-memory"
        n_events = len(result.events) if result.events is not None else 0
        print(f"Done: {n_events} events -> {dest}")


if __name__ == "__main__":
    main()
