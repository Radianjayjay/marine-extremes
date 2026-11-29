"""YAML/JSON config loader for users who only edit a config file, not code."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import yaml

from marine_extremes.api import detect
from marine_extremes.baselines import (
    DetrendedBaseline,
    ExternalClimatology,
    FixedBaseline,
    FixedThreshold,
    MovingBaseline,
)
from marine_extremes.masking import build_mask
from marine_extremes.result import DetectResult


def _load_config(path: str | Path) -> dict[str, Any]:
    p = Path(path)
    text = p.read_text(encoding="utf-8")
    if p.suffix in (".yaml", ".yml"):
        return yaml.safe_load(text)
    if p.suffix == ".json":
        return json.loads(text)
    raise ValueError(f"Config must be .yaml, .yml, or .json, got {p.suffix}")


def _parse_baseline(raw: dict[str, Any] | None) -> Any:
    if raw is None:
        return FixedBaseline()
    kind = raw.get("kind", "fixed")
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
            fit_period=raw.get("fit_period"),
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
            climatology=raw.get("climatology"),
        )
    if kind == "external":
        return ExternalClimatology(
            seas=raw["seas"],
            thresh_high=raw["thresh_high"],
            thresh_low=raw["thresh_low"],
        )
    raise ValueError(f"Unknown baseline kind: {kind}")


def _parse_mask(raw: dict[str, Any] | None, ds: Any, data: Any = None) -> Any:
    if raw is None:
        return None
    aux = raw.get("aux")
    if aux is not None and isinstance(aux, str):
        if ds is None:
            raise ValueError("mask.aux requires a dataset to resolve variable names")
        aux = ds[aux]
    # If exclude_value/range/valid_range is used, data must be provided
    need_data = raw.get("exclude_value") is not None or raw.get("exclude_range") is not None or raw.get("valid_range") is not None
    if need_data and data is None:
        if ds is None:
            raise ValueError("mask with exclude_value/exclude_range/valid_range requires data or dataset")
        data = ds[raw.get("data_var", "sst")]  # default to sst, or specify data_var
    return build_mask(
        data=data,
        aux=aux,
        aux_max=raw.get("aux_max"),
        aux_min=raw.get("aux_min"),
        aux_nan_as_valid=raw.get("aux_nan_as_valid"),
        exclude_value=raw.get("exclude_value"),
        exclude_range=raw.get("exclude_range"),
        valid_range=raw.get("valid_range"),
        scope=raw.get("scope", "step"),
        max_excluded_fraction=raw.get("max_excluded_fraction", 0.0),
        time_dim=raw.get("time_dim", "auto"),
        atol=raw.get("atol", 1e-6),
        invert_mask=raw.get("invert_mask", False),
    )


def run_from_config(path: str | Path) -> DetectResult:
    """Run detection from a YAML/JSON config file.

    All detect() parameters are supported. See example config below.
    """
    cfg = _load_config(path)
    data = cfg["data"]
    var = cfg.get("var")
    out = cfg["out"]
    baseline = _parse_baseline(cfg.get("baseline"))
    mask_cfg = cfg.get("mask")

    ds = None
    if mask_cfg is not None and isinstance(mask_cfg.get("aux"), str):
        import xarray as xr
        ds = xr.open_dataset(data, chunks={})
    mask = _parse_mask(mask_cfg, ds, data=None) if mask_cfg else None

    # All detect() parameters except data, var, out, baseline, mask
    detect_kwargs = {
        k: v for k, v in cfg.items()
        if k not in ("data", "var", "out", "baseline", "mask")
    }
    return detect(data, var=var, out=out, baseline=baseline, mask=mask, **detect_kwargs)


def main() -> None:
    import sys
    if len(sys.argv) < 2:
        print("Usage: marine-extremes-run <config.yaml>")
        sys.exit(1)
    result = run_from_config(sys.argv[1])
    print(f"Done: {len(result.events.to_pandas())} events -> {result.out_path}")


if __name__ == "__main__":
    main()
