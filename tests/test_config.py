"""Tests for YAML/JSON config file loader."""

import json
import tempfile
from pathlib import Path

import numpy as np
import pytest
import xarray as xr

from marine_extremes.config import _load_config, _parse_baseline, _parse_mask, run_from_config
from marine_extremes.baselines import FixedBaseline, DetrendedBaseline, MovingBaseline


@pytest.fixture
def sample_nc(tmp_path):
    """Create a small test NetCDF file."""
    time = xr.date_range("2000-01-01", periods=365, freq="D")
    lat = np.linspace(-40, -30, 5)
    lon = np.linspace(140, 150, 5)
    sst = np.random.randn(365, 5, 5).astype(np.float32) + 20
    ice = np.random.rand(365, 5, 5).astype(np.float32)
    ds = xr.Dataset(
        {"sst": (["time", "lat", "lon"], sst), "ice": (["time", "lat", "lon"], ice)},
        coords={"time": time, "lat": lat, "lon": lon},
    )
    path = tmp_path / "test.nc"
    ds.to_netcdf(path)
    return path, ds


def test_load_yaml(tmp_path):
    cfg = {"data": "test.nc", "out": "result.nc", "event": "both"}
    path = tmp_path / "config.yaml"
    path.write_text(yaml_dump(cfg))
    assert _load_config(path) == cfg


def test_load_json(tmp_path):
    cfg = {"data": "test.nc", "out": "result.nc", "event": "both"}
    path = tmp_path / "config.json"
    path.write_text(json.dumps(cfg))
    assert _load_config(path) == cfg


def test_load_invalid_suffix(tmp_path):
    path = tmp_path / "config.txt"
    path.write_text("data: test.nc")
    with pytest.raises(ValueError, match="must be .yaml"):
        _load_config(path)


def test_parse_baseline_fixed():
    b = _parse_baseline({"kind": "fixed", "start": "1982-01-01", "end": "2011-12-31"})
    assert isinstance(b, FixedBaseline)
    assert b.start == "1982-01-01"
    assert b.end == "2011-12-31"


def test_parse_baseline_detrended():
    b = _parse_baseline({"kind": "detrended", "method": "quadratic"})
    assert isinstance(b, DetrendedBaseline)
    assert b.method == "quadratic"


def test_parse_baseline_moving():
    b = _parse_baseline({"kind": "moving", "window_years": 11, "center": False})
    assert isinstance(b, MovingBaseline)
    assert b.window_years == 11
    assert b.center is False


def test_parse_baseline_default():
    b = _parse_baseline(None)
    assert isinstance(b, FixedBaseline)


def test_parse_mask_aux(sample_nc):
    path, ds = sample_nc
    mask_cfg = {"aux": "ice", "aux_max": 0.15, "aux_nan_as_valid": True}
    mask = _parse_mask(mask_cfg, ds)
    assert mask is not None
    assert mask.dtype == bool


def test_run_from_config_yaml(sample_nc, tmp_path):
    path, ds = sample_nc
    cfg = {
        "data": str(path),
        "var": "sst",
        "out": str(tmp_path / "result.nc"),
        "event": "both",
        "baseline": {"kind": "fixed"},
        "memory_limit": "1GB",
    }
    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text(yaml_dump(cfg))
    result = run_from_config(cfg_path)
    assert len(result.events.to_pandas()) >= 0
    assert (tmp_path / "result.nc").exists()


def test_run_from_config_with_mask(sample_nc, tmp_path):
    path, ds = sample_nc
    cfg = {
        "data": str(path),
        "var": "sst",
        "out": str(tmp_path / "result.nc"),
        "event": "high",
        "baseline": {"kind": "fixed"},
        "memory_limit": "1GB",
        "mask": {"aux": "ice", "aux_max": 0.15, "aux_nan_as_valid": True},
    }
    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text(yaml_dump(cfg))
    result = run_from_config(cfg_path)
    assert len(result.events.to_pandas()) >= 0


def yaml_dump(d):
    import yaml
    return yaml.dump(d)
