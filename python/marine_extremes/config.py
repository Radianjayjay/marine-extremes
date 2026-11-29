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
        return FixedBaseline(start=raw.get("start"), end=raw.get("end"))
    if kind == "detrended":
        return DetrendedBaseline(
            method=raw.get("method", "linear"),
            start=raw.get("start"),
            end=raw.get("end"),
        )
    if kind == "moving":
        return MovingBaseline(
            window_years=raw.get("window_years", 31),
            center=raw.get("center", True),
            boundary=raw.get("boundary", "clamp"),
        )
    if kind == "threshold":
        return FixedThreshold(
            threshold_high=raw.get("threshold_high"),
            threshold_low=raw.get("threshold_low"),
        )
    if kind == "external":
        return ExternalClimatology(
            seas=raw["seas"],
            thresh_high=raw["thresh_high"],
            thresh_low=raw["thresh_low"],
        )
    raise ValueError(f"Unknown baseline kind: {kind}")


def _parse_mask(raw: dict[str, Any] | None, ds: Any) -> Any:
    if raw is None:
        return None
    aux = raw.get("aux")
    if aux is not None and isinstance(aux, str):
        if ds is None:
            raise ValueError("mask.aux requires a dataset to resolve variable names")
        aux = ds[aux]
    return build_mask(
        aux=aux,
        aux_max=raw.get("aux_max"),
        aux_min=raw.get("aux_min"),
        aux_nan_as_valid=raw.get("aux_nan_as_valid"),
        exclude_value=raw.get("exclude_value"),
        exclude_range=raw.get("exclude_range"),
        valid_range=raw.get("valid_range"),
        scope=raw.get("scope", "step"),
        max_excluded_fraction=raw.get("max_excluded_fraction", 0.0),
    )


def run_from_config(path: str | Path) -> DetectResult:
    """Run detection from a YAML/JSON config file.

    Example config.yaml:
        data: /data/oisst/OISST_1982_2025.nc
        var: sst
        out: /data/results/mhw_mcs.nc
        event: both
        baseline:
          kind: fixed
          start: "1982-01-01"
          end: "2011-12-31"
        lower_bound: -1.8
        memory_limit: 8GB
        mask:
          aux: ice
          aux_max: 0.15
          aux_nan_as_valid: true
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
    mask = _parse_mask(mask_cfg, ds) if mask_cfg else None

    detect_kwargs = {
        k: v for k, v in cfg.items()
        if k not in ("data", "var", "out", "baseline", "mask")
    }
    return detect(data, var=var, out=out, baseline=baseline, mask=mask, **detect_kwargs)


def main() -> None:
    import sys
    if len(sys.argv) < 2:
        print("Usage: python -m marine_extremes.run <config.yaml>")
        sys.exit(1)
    result = run_from_config(sys.argv[1])
    print(f"Done: {result.events.n_events} events -> {result.out_path}")


if __name__ == "__main__":
    main()
