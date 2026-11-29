"""Tests for YAML/JSON config file loader."""

import json
import tempfile
from pathlib import Path

import numpy as np
import pytest
import xarray as xr
import yaml

from marine_extremes.config import _load_config, _parse_baseline, _parse_mask, run_from_config
from marine_extremes.baselines import FixedBaseline, DetrendedBaseline, MovingBaseline, FixedThreshold, ExternalClimatology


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
    path.write_text(yaml.dump(cfg))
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


def test_parse_baseline_fixed_with_clim_data():
    b = _parse_baseline({
        "kind": "fixed",
        "start": "1982-01-01",
        "end": "2011-12-31",
        "clim_data": "clim.nc",
        "clim_var": "sst_clim",
    })
    assert isinstance(b, FixedBaseline)
    assert b.clim_data == "clim.nc"
    assert b.clim_var == "sst_clim"


def test_parse_baseline_detrended():
    b = _parse_baseline({"kind": "detrended", "method": "quadratic"})
    assert isinstance(b, DetrendedBaseline)
    assert b.method == "quadratic"


def test_parse_baseline_detrended_with_fit_period():
    b = _parse_baseline({
        "kind": "detrended",
        "method": "linear",
        "fit_period": ["1982-01-01", "2011-12-31"],
    })
    assert isinstance(b, DetrendedBaseline)
    assert b.fit_period == ("1982-01-01", "2011-12-31")


def test_parse_baseline_moving():
    b = _parse_baseline({"kind": "moving", "window_years": 11, "center": False})
    assert isinstance(b, MovingBaseline)
    assert b.window_years == 11
    assert b.center is False


def test_parse_baseline_moving_with_boundary():
    b = _parse_baseline({
        "kind": "moving",
        "window_years": 31,
        "center": True,
        "boundary": "shrink",
    })
    assert isinstance(b, MovingBaseline)
    assert b.boundary == "shrink"


def test_parse_baseline_threshold():
    b = _parse_baseline({
        "kind": "threshold",
        "threshold_high": 28.0,
        "threshold_low": 10.0,
    })
    assert isinstance(b, FixedThreshold)
    assert b.threshold_high == 28.0
    assert b.threshold_low == 10.0


def test_parse_baseline_default():
    b = _parse_baseline(None)
    assert isinstance(b, FixedBaseline)


def test_parse_mask_aux(sample_nc):
    path, ds = sample_nc
    mask_cfg = {"aux": "ice", "aux_max": 0.15, "aux_nan_as_valid": True}
    mask = _parse_mask(mask_cfg, ds)
    assert mask is not None
    assert mask.dtype == bool


def test_parse_mask_exclude_value(sample_nc):
    path, ds = sample_nc
    mask_cfg = {"exclude_value": -1.8, "scope": "step", "data_var": "sst"}
    mask = _parse_mask(mask_cfg, ds)
    assert mask is not None


def test_parse_mask_exclude_range(sample_nc):
    path, ds = sample_nc
    mask_cfg = {"exclude_range": [-999, -100], "scope": "step", "data_var": "sst"}
    mask = _parse_mask(mask_cfg, ds)
    assert mask is not None


def test_parse_mask_valid_range(sample_nc):
    path, ds = sample_nc
    mask_cfg = {"valid_range": [-2, 40], "scope": "step", "data_var": "sst"}
    mask = _parse_mask(mask_cfg, ds)
    assert mask is not None


def test_parse_mask_pixel_scope(sample_nc):
    path, ds = sample_nc
    mask_cfg = {"exclude_value": -1.8, "scope": "pixel", "max_excluded_fraction": 0.05, "data_var": "sst"}
    mask = _parse_mask(mask_cfg, ds)
    assert mask is not None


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
    cfg_path.write_text(yaml.dump(cfg))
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
    cfg_path.write_text(yaml.dump(cfg))
    result = run_from_config(cfg_path)
    assert len(result.events.to_pandas()) >= 0


def test_run_from_config_full_params(sample_nc, tmp_path):
    """Test with many optional parameters."""
    path, ds = sample_nc
    cfg = {
        "data": str(path),
        "var": "sst",
        "out": str(tmp_path / "result.nc"),
        "event": "both",
        "baseline": {"kind": "fixed"},
        "pctile_high": 0.90,
        "pctile_low": 0.10,
        "lower_bound": -1.8,
        "bound_policy": "flag",
        "min_valid_fraction": 0.0,
        "max_pad_length": 0,
        "return_clim": True,
        "return_intensity_ts": True,
        "return_daily_category_ts": True,
        "working_dtype": "auto",
        "clim_dtype": "float64",
        "intensity_dtype": "float64",
        "memory_limit": "1GB",
        "freq": "daily",
        "compat": "standard",
    }
    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text(yaml.dump(cfg))
    result = run_from_config(cfg_path)
    assert len(result.events.to_pandas()) >= 0


def test_run_from_config_detrended(sample_nc, tmp_path):
    path, ds = sample_nc
    cfg = {
        "data": str(path),
        "var": "sst",
        "out": str(tmp_path / "result.nc"),
        "event": "high",
        "baseline": {"kind": "detrended", "method": "linear"},
        "memory_limit": "1GB",
    }
    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text(yaml.dump(cfg))
    result = run_from_config(cfg_path)
    assert len(result.events.to_pandas()) >= 0


def test_run_from_config_moving(sample_nc, tmp_path):
    path, ds = sample_nc
    cfg = {
        "data": str(path),
        "var": "sst",
        "out": str(tmp_path / "result.nc"),
        "event": "high",
        "baseline": {"kind": "moving", "window_years": 11},
        "memory_limit": "1GB",
    }
    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text(yaml.dump(cfg))
    result = run_from_config(cfg_path)
    assert len(result.events.to_pandas()) >= 0


def test_root_config_covers_all_detect_params():
    """Every detect() parameter must be settable via the root config.yaml."""
    import inspect

    from marine_extremes.api import detect

    root = Path(__file__).resolve().parent.parent / "config.yaml"
    cfg = _load_config(root)
    commented = set()
    for line in root.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if stripped.startswith("#") and ":" in stripped:
            commented.add(stripped.lstrip("# ").split(":")[0].strip())
    missing = set(inspect.signature(detect).parameters) - set(cfg) - commented
    assert not missing, f"detect() params missing from config.yaml: {sorted(missing)}"


def test_run_from_config_rejects_overlapping_output(sample_nc, tmp_path):
    path, ds = sample_nc
    cfg_path = tmp_path / "bad.yaml"
    cfg_path.write_text(yaml.dump({"data": str(path), "out": str(path)}))
    with pytest.raises(ValueError, match="overlaps input"):
        run_from_config(cfg_path)


def test_run_from_config_custom_compat_named_custom(sample_nc, tmp_path):
    path, ds = sample_nc
    cfg = {
        "data": str(path),
        "var": "sst",
        "event": "high",
        "baseline": {"kind": "fixed"},
        "memory_limit": "1GB",
        "compat": {"quantile_method": "type5", "strict_inequality": False, "var_ddof": 0},
    }
    cfg_path = tmp_path / "c.yaml"
    cfg_path.write_text(yaml.dump(cfg))
    with run_from_config(cfg_path) as result:
        assert result.metadata["compat"] == "custom"


def test_run_from_config_mask_file_plus_aux_file(sample_nc, tmp_path):
    path, ds = sample_nc
    spatial = xr.DataArray(
        np.ones((5, 5), dtype=bool), dims=["lat", "lon"],
        coords={"lat": ds.lat, "lon": ds.lon},
    )
    spatial[0, 0] = False
    mask_path = tmp_path / "roi.nc"
    spatial.to_dataset(name="roi").to_netcdf(mask_path)
    aux_path = tmp_path / "ice.nc"
    ds[["ice"]].to_netcdf(aux_path)
    cfg = {
        "data": str(path),
        "var": "sst",
        "event": "high",
        "baseline": {"kind": "fixed"},
        "memory_limit": "1GB",
        "mask": {
            "file": str(mask_path), "var": "roi",
            "aux_file": str(aux_path), "aux": "ice",
            "aux_max": 0.15, "aux_nan_as_valid": True,
        },
    }
    cfg_path = tmp_path / "c.yaml"
    cfg_path.write_text(yaml.dump(cfg))
    with run_from_config(cfg_path) as result:
        assert len(result.events) >= 0
