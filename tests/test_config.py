"""Tests for YAML/JSON config file loader."""

import json
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import xarray as xr
import yaml

import marine_extremes as mx
from marine_extremes.config import _load_config, _parse_baseline, _parse_mask, run_from_config
from marine_extremes.baselines import FixedBaseline, DetrendedBaseline, MovingBaseline, FixedThreshold, ExternalClimatology


@pytest.fixture
def sample_nc(tmp_path):
    """Create a small test NetCDF file."""
    time = xr.date_range("2000-01-01", periods=365, freq="D")
    lat = np.linspace(-40, -30, 5)
    lon = np.linspace(140, 150, 5)
    sst = np.random.default_rng(42).normal(20, 1, (365, 5, 5)).astype(np.float32)
    ice = np.random.default_rng(43).random((365, 5, 5), dtype=np.float32)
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


def test_config_builder_fields_are_detect_params():
    """Every field id in docs/config-builder.html must map to a real detect() parameter."""
    import inspect
    import re

    from marine_extremes.api import detect

    html = (Path(__file__).resolve().parent.parent / "docs" / "config-builder.html").read_text(encoding="utf-8")
    ids = set(re.findall(r'id="([a-z_0-9-]+)"', html))
    params = set(inspect.signature(detect).parameters)
    ui_only = {
        "data", "yaml", "warns", "monthly-note", "dp-sub", "rg-sub", "lb-sub", "fld-mat_layout",
        "copy-btn", "dl-btn", "lang-zh", "lang-en", "dp-on", "dp-start", "dp-end", "rg-on",
        "rg-lat0", "rg-lat1", "rg-lon0", "rg-lon1", "lb-on", "lb-val", "bkind", "b-start", "b-end",
        "b-window", "b-center", "b-boundary", "b-method", "b-dstart", "b-dend", "b-thi", "b-tlo",
        "b-tclim", "b-seas", "b-xhi", "b-xlo", "b-fixed", "b-moving", "b-detrended", "b-threshold",
        "b-external", "mask-mode", "m-aux", "m-values", "m-file", "m-aux-var", "m-aux-file",
        "m-aux-max", "m-aux-nan", "m-scope", "m-maxex", "m-exval", "m-datavar", "m-exr0", "m-exr1",
        "m-vr0", "m-vr1", "m-file-path", "m-file-var", "m-invert",
    }
    unknown = ids - params - ui_only
    assert not unknown, f"config-builder.html ids not in detect(): {sorted(unknown)}"


def test_config_builder_language_toggle():
    """EN mode must leave no Chinese in dropdown options; bilingual options carry both texts."""
    import re

    html = (Path(__file__).resolve().parent.parent / "docs" / "config-builder.html").read_text(encoding="utf-8")
    cjk = re.compile(r"[\u4e00-\u9fff]")
    for option in re.findall(r"<option\b[^>]*>[^<]*</option>", html):
        text = re.sub(r"<[^>]+>", "", option.split(">", 1)[1].rsplit("<", 1)[0])
        attrs = option.split(">", 1)[0]
        if cjk.search(text):
            assert "data-en=" in attrs and "data-zh=" in attrs, f"option mixes languages without data-en/data-zh: {option}"
        if "data-en=" in attrs:
            en = re.search(r'data-en="([^"]*)"', attrs).group(1)
            zh = re.search(r'data-zh="([^"]*)"', attrs).group(1)
            assert not cjk.search(en), f"data-en contains Chinese: {en}"
            assert cjk.search(zh), f"data-zh has no Chinese: {zh}"
    assert 'setLang("en")' in html, "page must default to English"
    assert "querySelectorAll(\"option[data-en]\")" in html, "setLang must swap option texts"


def test_out_format_rewrites_conflicting_extension(sample_nc, tmp_path):
    path, _ = sample_nc
    cfg = {
        "data": str(path),
        "var": "sst",
        "out": str(tmp_path / "result.nc"),
        "out_format": "mat_detectc",
        "baseline": {"kind": "fixed"},
        "memory_limit": "1GB",
    }
    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text(yaml.dump(cfg))
    result = run_from_config(cfg_path)
    assert result.out_path == tmp_path / "result.mat"
    assert not (tmp_path / "result.nc").exists()
    assert (tmp_path / "result.mat").read_bytes()[:10] == b"MATLAB 7.3"
    result.close()

    da = xr.DataArray(
        np.random.default_rng(1).normal(20, 1, (400, 2, 2)),
        dims=("time", "lat", "lon"),
        coords={"time": pd.date_range("2010-01-01", periods=400)},
    )
    with mx.detect(da, baseline=("2010-01-01", "2010-12-31"), out=tmp_path / "direct.nc", out_format="mat") as res:
        assert res.out_path == tmp_path / "direct.mat"
    with mx.detect(da, baseline=("2010-01-01", "2010-12-31"), out=tmp_path / "auto.nc") as res:
        assert res.out_path == tmp_path / "auto.nc"
    with mx.detect(da, baseline=("2010-01-01", "2010-12-31"), out=tmp_path / "plain", out_format="netcdf") as res:
        assert res.out_path == tmp_path / "plain.nc"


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


def test_detect_rejects_out_overlapping_input(sample_nc, tmp_path):
    path, _ = sample_nc
    orig = path.read_bytes()
    with pytest.raises(ValueError, match="overlaps input"):
        mx.detect(str(path), var="sst", out=str(path), memory_limit="1GB")
    assert path.read_bytes() == orig
    with pytest.raises(ValueError, match="overlaps input"):
        mx.detect([str(path)], var="sst", out=str(path), memory_limit="1GB")
    assert path.read_bytes() == orig
    ds = xr.open_dataset(path)
    try:
        with pytest.raises(ValueError, match="overlaps input"):
            mx.detect(ds, var="sst", out=str(path), memory_limit="1GB")
        with pytest.raises(ValueError, match="overlaps input"):
            mx.detect(ds.sst, out=str(path), memory_limit="1GB")
    finally:
        ds.close()
    assert path.read_bytes() == orig


def test_detect_in_memory_input_still_guards_output_dirs(tmp_path):
    times = pd.date_range("2000-01-01", periods=400)
    arr = 20 + np.random.default_rng(0).normal(0, 1, (400, 2, 2))
    keep = tmp_path / "keep.zarr"
    keep.mkdir()
    (keep / "precious.txt").write_text("keep")
    with pytest.raises(ValueError, match="non-Zarr directory"):
        mx.detect(arr, time=times, out=str(keep), memory_limit="1GB")
    assert (keep / "precious.txt").read_text() == "keep"
    with pytest.raises(ValueError, match="existing directory"):
        mx.detect(arr, time=times, out="", out_format="zarr", memory_limit="1GB")


def test_detect_numeric_sequence_with_out_still_works(tmp_path):
    times = pd.date_range("2000-01-01", periods=400)
    values = (20 + np.random.default_rng(0).normal(0, 1, 400)).tolist()
    with mx.detect(values, time=times, out=str(tmp_path / "seq.nc"), memory_limit="1GB") as res:
        assert len(res.events) >= 0


def test_detect_region_matches_presliced_input(sample_nc, tmp_path):
    path, ds = sample_nc
    warm = ds.sst.values.copy()
    warm[100:130, 2, 2] += 8.0
    ds = ds.assign(sst=(ds.sst.dims, warm))
    ds.to_netcdf(path)
    region = {"lat": [-38.0, -32.0], "lon": [142.0, 148.0]}
    with mx.detect(
        str(path), var="sst", region=region, event="both",
        baseline=("2000-01-01", "2000-06-30"), memory_limit="1GB",
        out=str(tmp_path / "reg.nc"),
    ) as r_reg:
        n_reg = len(r_reg.events)
        assert n_reg > 0
        assert r_reg.events.spatial_shape == ds.sst.sel(lat=slice(-38.0, -32.0), lon=slice(142.0, 148.0)).shape[1:]
        df_reg = r_reg.events.to_pandas().sort_values(["date_start", "lat_idx", "lon_idx"]).reset_index(drop=True)
    sliced = ds.sst.sel(lat=slice(-38.0, -32.0), lon=slice(142.0, 148.0))
    with mx.detect(
        sliced, event="both", baseline=("2000-01-01", "2000-06-30"),
        memory_limit="1GB", out=str(tmp_path / "pre.nc"),
    ) as r_pre:
        assert len(r_pre.events) == n_reg
        df_pre = r_pre.events.to_pandas().sort_values(["date_start", "lat_idx", "lon_idx"]).reset_index(drop=True)
        pd.testing.assert_frame_equal(df_reg, df_pre)
    with pytest.raises(ValueError, match="time dimension"):
        mx.detect(str(path), var="sst", region={"time": [2000, 2001]}, memory_limit="1GB")


def test_detect_region_slices_full_grid_mask(sample_nc, tmp_path):
    path, ds = sample_nc
    warm = ds.sst.values.copy()
    warm[100:130, 2, :] += 8.0
    ds = ds.assign(sst=(ds.sst.dims, warm))
    ds.to_netcdf(path)
    mask = xr.DataArray(
        np.ones((365, 5, 5), dtype=bool), dims=["time", "lat", "lon"],
        coords={"time": ds.time, "lat": ds.lat, "lon": ds.lon},
    )
    mask[:, 2, :] = False
    with mx.detect(
        str(path), var="sst", region={"lat": [-38.0, -32.0]}, mask=mask,
        baseline=("2000-01-01", "2000-06-30"), memory_limit="1GB",
        out=str(tmp_path / "reg_mask.nc"),
    ) as res:
        assert res.events.spatial_shape == (3, 5)
        assert len(res.events) == 0
    with mx.detect(
        str(path), var="sst", region={"lat": [-38.0, -32.0]},
        baseline=("2000-01-01", "2000-06-30"), memory_limit="1GB",
        out=str(tmp_path / "reg_nomask.nc"),
    ) as res:
        assert len(res.events) > 0
