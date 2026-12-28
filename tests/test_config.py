"""Tests for YAML/JSON config file loader."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import xarray as xr
import yaml

import marine_extremes as mx
from marine_extremes.baselines import (
    DetrendedBaseline,
    FixedBaseline,
    FixedThreshold,
    MovingBaseline,
)
from marine_extremes.config import (
    _load_config,
    _parse_baseline,
    _parse_mask,
    init_zarr_from_config,
    run_from_config,
)
from marine_extremes.config import _load_config as _m2validationconfig_load_config
from marine_extremes.config import _parse_baseline as _m2validationconfig_parse_baseline
from marine_extremes.config import _parse_mask as _m2validationconfig_parse_mask
from marine_extremes.config import run_from_config as _r1coreruntimeconfigfixes_run_from_config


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


def test_root_config_covers_all_detect_params(repo_root):
    """Every detect() parameter must be settable via the root config.yaml."""
    import inspect

    from marine_extremes.api import detect

    root = repo_root / "config.yaml"
    cfg = _load_config(root)
    commented = set()
    for line in root.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if stripped.startswith("#") and ":" in stripped:
            commented.add(stripped.lstrip("# ").split(":")[0].strip())
    missing = set(inspect.signature(detect).parameters) - set(cfg) - commented
    assert not missing, f"detect() params missing from config.yaml: {sorted(missing)}"


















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


def test_monthly_std_threshold_fixed_detrended_moving_and_config(tmp_path):
    """Monthly input with mean +/- k*std detects exact months across baselines and YAML config."""
    times = pd.date_range("2000-01-01", periods=20 * 12, freq="MS")
    rng = np.random.default_rng(7)
    months = np.arange(len(times)) % 12
    base_curve = 18.0 + 4.0 * np.sin(2.0 * np.pi * months / 12.0)
    vals = base_curve + rng.normal(0.0, 0.5, size=len(times))
    # Inject a strong warm event in 2015-07 (idx = 15*12 + 6) and cold event in 2016-01 (idx = 16*12)
    vals[15 * 12 + 6] += 4.5
    vals[16 * 12 + 0] -= 4.5
    da = xr.DataArray(
        vals[:, None, None],
        dims=("time", "lat", "lon"),
        coords={"time": times, "lat": [5.0], "lon": [190.0]},
        name="sst",
    )

    # Exact climatology check (ddof=1 default and ddof=0 via oliver)
    clim_ds = mx.compute_climatology(
        da, baseline=("2000-01-01", "2014-12-31"), freq="monthly",
        threshold_method="std", std_high=1.0, std_low=1.5,
    )
    ref_mat = vals[: 15 * 12].reshape(15, 12)
    np.testing.assert_allclose(clim_ds["seas"].values[0, 0], ref_mat.mean(axis=0), rtol=1e-12)
    np.testing.assert_allclose(clim_ds["thresh_high"].values[0, 0], ref_mat.mean(axis=0) + 1.0 * ref_mat.std(axis=0, ddof=1), rtol=1e-12)
    np.testing.assert_allclose(clim_ds["thresh_low"].values[0, 0], ref_mat.mean(axis=0) - 1.5 * ref_mat.std(axis=0, ddof=1), rtol=1e-12)

    clim_ddof0 = mx.compute_climatology(
        da, baseline=("2000-01-01", "2014-12-31"), freq="monthly",
        threshold_method="std", std_high=1.0, std_low=1.0, compat="oliver",
    )
    np.testing.assert_allclose(clim_ddof0["thresh_high"].values[0, 0], ref_mat.mean(axis=0) + ref_mat.std(axis=0, ddof=0), rtol=1e-12)

    # Detection via FixedBaseline, DetrendedBaseline, MovingBaseline, and YAML config
    nc_path = tmp_path / "monthly.nc"
    da.to_dataset().to_netcdf(nc_path)
    cfg = {
        "data": str(nc_path),
        "var": "sst",
        "out": str(tmp_path / "monthly_entries.csv"),
        "out_format": "csv_entries",
        "freq": "monthly",
        "event": "both",
        "baseline": {"kind": "fixed", "start": "2000-01-01", "end": "2014-12-31"},
        "threshold_method": "std",
        "std_high": 1.0,
        "std_low": 1.0,
        "min_duration": 1,
        "max_gap": 0,
    }
    cfg_path = tmp_path / "monthly.yaml"
    cfg_path.write_text(yaml.dump(cfg))
    with run_from_config(cfg_path) as res:
        assert res.metadata["threshold_method"] == "std"
        df = res.events.to_pandas()
        assert ((df["event_type"] == "high") & (df["date_start"].astype(str).str.startswith("2015-07"))).any()
        assert ((df["event_type"] == "low") & (df["date_start"].astype(str).str.startswith("2016-01"))).any()

    with mx.detect(da, freq="monthly", event="both", baseline=mx.DetrendedBaseline("linear"), threshold_method="std", std_high=1.0, std_low=1.0) as r_det:
        assert len(r_det.events) > 0
    with mx.detect(da, freq="monthly", event="both", baseline=mx.MovingBaseline(window_years=11), threshold_method="std", std_high=1.0, std_low=1.0) as r_mov:
        assert len(r_mov.events) > 0

    with pytest.raises(ValueError, match="threshold_method"):
        mx.detect(da, freq="monthly", threshold_method="zscore")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="std_high"):
        mx.detect(da, freq="monthly", threshold_method="std", std_high=0.0)

    # Single-year monthly pool (valid == 1) with ddof=1 leaves std thresholds NaN while seas stays finite
    one_yr = da.isel(time=slice(0, 12))
    c_one = mx.compute_climatology(one_yr, freq="monthly", threshold_method="std", std_high=1.0, std_low=1.0)
    assert np.all(np.isfinite(c_one["seas"].values))
    assert np.all(np.isnan(c_one["thresh_high"].values))
    assert np.all(np.isnan(c_one["thresh_low"].values))


def test_region_aliases_and_longitude_wraparound(tmp_path):
    """region resolves lat/latitude & lon/longitude aliases, converts 0..360/-180..180, and wraps 180°/0°."""
    times = pd.date_range("2010-01-01", periods=120)
    rng = np.random.default_rng(11)

    # 1. 0..360 longitude with latitude/longitude dim names
    lats = np.array([-20.0, -10.0, 0.0, 10.0, 20.0])
    lons_360 = np.arange(0.0, 360.0, 10.0)
    da_360 = xr.DataArray(
        20.0 + rng.normal(0.0, 0.5, (len(times), len(lats), len(lons_360))),
        dims=("time", "latitude", "longitude"),
        coords={"time": times, "latitude": lats, "longitude": lons_360},
        name="sst",
    )
    # Alias lat/lon + negative bounds [-170, -120] on 0..360 grid -> [190..240]
    with mx.detect(da_360, region={"lat": [-10.0, 10.0], "lon": [-170.0, -120.0]}, memory_limit="1GB") as r1:
        assert r1.events.spatial_dims == ("latitude", "longitude")
        np.testing.assert_allclose(r1.events.spatial_coords["latitude"], [-10.0, 0.0, 10.0])
        np.testing.assert_allclose(r1.events.spatial_coords["longitude"], [190.0, 200.0, 210.0, 220.0, 230.0, 240.0])

    # Wrap across prime meridian [350, 20] on 0..360 grid -> [350, 0, 10, 20]
    with mx.detect(da_360, region={"lat": [0.0, 10.0], "lon": [350.0, 20.0]}, memory_limit="1GB") as r2:
        np.testing.assert_allclose(r2.events.spatial_coords["longitude"], [350.0, 0.0, 10.0, 20.0])

    # 2. -180..180 longitude wrapping across antimeridian [170, -170] with matching DataArray mask
    lons_180 = np.arange(-175.0, 180.0, 10.0)
    da_180 = xr.DataArray(
        20.0 + rng.normal(0.0, 0.5, (len(times), len(lats), len(lons_180))),
        dims=("time", "latitude", "longitude"),
        coords={"time": times, "latitude": lats, "longitude": lons_180},
        name="sst",
    )
    # Alias mask dims (lat/lon) against latitude/longitude data dims + descending lon wraparound
    mask_alias = xr.DataArray(
        np.ones((len(lats), len(lons_180)), dtype=bool),
        dims=("lat", "lon"),
        coords={"lat": lats, "lon": lons_180},
    )
    with mx.detect(da_180, region={"lat": [0.0, 10.0], "lon": [170.0, -170.0]}, mask=mask_alias, memory_limit="1GB") as r3:
        np.testing.assert_allclose(r3.events.spatial_coords["longitude"], [175.0, -175.0])

    da_desc = da_180.isel(longitude=slice(None, None, -1))
    with mx.detect(da_desc, region={"lat": [0.0, 10.0], "lon": [170.0, -170.0]}, memory_limit="1GB") as r4:
        np.testing.assert_allclose(r4.events.spatial_coords["longitude"], [175.0, -175.0])


def test_csv_entries_and_to_entries_chronological_format(tmp_path):
    """csv_entries and EventCatalog.to_entries() export chronological YYYYMMDD-YYYYMMDD + N/S/E/W rows."""
    times = pd.date_range("2001-01-01", periods=365)
    vals = np.full((365, 2, 2), 20.0)
    # Create an earlier event on pixel (1, 1) and a later event on pixel (0, 0) to verify chronological sort
    vals[10:16, 1, 1] = 28.0  # 20010111-20010116 at -33.5°S, 150.5°E
    vals[40:46, 0, 0] = 29.0  # 20010210-20010215 at 5°N, 170°W (lon=190.0)
    da = xr.DataArray(
        vals,
        dims=("time", "lat", "lon"),
        coords={"time": times, "lat": [5.0, -33.5], "lon": [190.0, 150.5]},
        name="sst",
    )
    out_csv = tmp_path / "events_entries.nc"
    with mx.detect(
        da, event="high", baseline=mx.FixedThreshold(threshold_high=25.0, climatology=20.0),
        out=out_csv, out_format="csv_entries",
    ) as res:
        assert res.out_path == tmp_path / "events_entries.csv"
        assert len(res.events) == 2
        df_disk = pd.read_csv(res.out_path)
        assert list(df_disk["period"]) == ["20010111-20010116", "20010210-20010215"]
        assert list(df_disk["location"]) == ["33.5°S, 150.5°E", "5°N, 170°W"]
        pd.testing.assert_frame_equal(df_disk, res.events.to_entries(), check_dtype=False)

    # 1D station (no lat/lon) omits location column cleanly
    with mx.detect(
        vals[:, 0, 0], time=times, event="high",
        baseline=mx.FixedThreshold(threshold_high=25.0, climatology=20.0),
        out=tmp_path / "station_entries.csv", out_format="entries",
    ) as res_1d:
        df_1d = pd.read_csv(res_1d.out_path)
        assert "location" not in df_1d.columns
        assert list(df_1d["period"]) == ["20010210-20010215"]

    # Reopening csv_entries via mx.open() parses YYYYMMDD integer dates cleanly (including pre-1000 years)
    with mx.open(tmp_path / "events_entries.csv") as reopened:
        assert len(reopened.events) == 2
        assert str(reopened.events.to_pandas()["date_start"].iloc[0]).startswith("2001-01-11")
    from marine_extremes.calendar import parse_csv_date_series
    early = parse_csv_date_series(pd.Series([5000101, 5000110]), calendar="noleap")
    assert early.to_pylist() == ["0500-01-01", "0500-01-10"]

    # Zero events, string coordinates, and projected x/y coordinates never crash or emit fake degrees
    with mx.detect(
        da, event="high", baseline=mx.FixedThreshold(threshold_high=99.0, climatology=20.0),
        out=tmp_path / "empty_entries.csv", out_format="csv_entries",
    ) as res_empty:
        assert len(res_empty.events) == 0
        assert len(pd.read_csv(res_empty.out_path)) == 0

    da_str = xr.DataArray(
        vals[:, :, 0], dims=("time", "lat"), coords={"time": times, "lat": ["A", "B"]}, name="sst"
    )
    with mx.detect(da_str, event="high", baseline=mx.FixedThreshold(threshold_high=25.0, climatology=20.0)) as r_str:
        e_str = r_str.events.to_entries()
        assert "location" not in e_str.columns and len(e_str) == 1

    da_xy = xr.DataArray(
        vals, dims=("time", "y", "x"),
        coords={"time": times, "y": [500000.0, 600000.0], "x": [100000.0, 200000.0]}, name="sst",
    )
    with mx.detect(da_xy, event="high", baseline=mx.FixedThreshold(threshold_high=25.0, climatology=20.0)) as r_xy:
        assert "location" not in r_xy.events.to_entries().columns


def test_run_from_config_region_preslices_aux_mask_including_wrap(tmp_path, monkeypatch):
    """run_from_config keeps mask.aux lazy through build_mask and region-slices it (including wrapped lon) before evaluation."""
    import marine_extremes.config as cfg_mod
    from marine_extremes.masking import LazyMask

    times = pd.date_range("2000-01-01", "2002-12-31", freq="D")
    nt = len(times)
    lats = np.arange(-20.0, 80.0, 10.0)   # 10 lats
    lons = np.arange(0.0, 360.0, 10.0)    # 36 lons in 0..360
    rng = np.random.default_rng(7)
    sst = 20.0 + rng.normal(0.0, 0.3, size=(nt, lats.size, lons.size))
    sst[40:50, 8:10, 0] = 28.0   # lat=60,70 lon=0
    sst[40:50, 8:10, 35] = 28.0  # lat=60,70 lon=350 (-10)
    ice = np.full((nt, lats.size, lons.size), np.nan, dtype=np.float32)
    ice[:, 9, 0] = 0.5  # mask out lat=70, lon=0

    nc_path = tmp_path / "global_ice.nc"
    xr.Dataset(
        {
            "sst": (("time", "lat", "lon"), sst),
            "ice": (("time", "lat", "lon"), ice),
        },
        coords={"time": times, "lat": lats, "lon": lons},
    ).to_netcdf(nc_path)

    built_masks: list[object] = []
    orig_build_mask = cfg_mod.build_mask

    def spy_build_mask(*args, **kwargs):
        out = orig_build_mask(*args, **kwargs)
        built_masks.append(out)
        return out

    seen_eval_aux_shapes: list[tuple[int, ...]] = []
    orig_eval = LazyMask.eval_tile_for_rust_inplace

    def spy_eval(self, *args, **kwargs):
        if self._aux_arr is not None:
            seen_eval_aux_shapes.append(tuple(self._aux_arr.shape))
        return orig_eval(self, *args, **kwargs)

    monkeypatch.setattr(cfg_mod, "build_mask", spy_build_mask)
    monkeypatch.setattr(LazyMask, "eval_tile_for_rust_inplace", spy_eval)

    cfg_path = tmp_path / "wrap_ice.yaml"
    out_path = tmp_path / "wrap_ice.parquet"
    cfg_path.write_text(
        f"data: {nc_path}\n"
        "var: sst\n"
        f"out: {out_path}\n"
        "event: high\n"
        "region: {lat: [60, 70], lon: [-10, 10]}\n"
        "baseline:\n  kind: threshold\n  threshold_high: 25.0\n  climatology: 20.0\n"
        "mask:\n  aux: ice\n  aux_max: 0.15\n  aux_nan_as_valid: true\n  scope: step\n",
        encoding="utf-8",
    )

    with mx.run_from_config(cfg_path) as res:
        # Must stay lazy in config.py (hash parity with Python API) and slice to (nt, 2 lats, 3 lons: 350, 0, 10) before evaluation
        assert len(built_masks) == 1 and isinstance(built_masks[0], LazyMask)
        assert seen_eval_aux_shapes and set(seen_eval_aux_shapes) == {(nt, 2, 3)}
        df = res.events.to_pandas()
        # lat=60,70 at lon=350 (2 events) + lat=60 at lon=0 (1 event); lat=70 at lon=0 is ice-masked
        assert len(df) == 3
        assert not ((df["lat"] == 70.0) & (df["lon"] == 0.0)).any()


def test_run_from_config_shard_and_init_zarr_validation(sample_nc, tmp_path):
    """Config YAML shard/zarr_region, CLI overrides, and init_zarr_from_config guardrails."""
    from marine_extremes.config import init_zarr_from_config
    from marine_extremes.config import main as run_cli_main

    path, _ = sample_nc
    out_pq = tmp_path / "cfg_sharded.parquet"
    cfg_path = tmp_path / "cfg_shard.yaml"
    cfg_path.write_text(
        yaml.dump(
            {
                "data": str(path),
                "var": "sst",
                "out": str(out_pq),
                "event": "high",
                "baseline": {"kind": "fixed"},
                "shard": "0/2",
            }
        ),
        encoding="utf-8",
    )

    # YAML shard=0/2 runs shard 0, while explicit shard="1/2" overrides YAML
    with run_from_config(cfg_path) as r0:
        assert r0.metadata["shard_index"] == 0 and r0.metadata["shard_count"] == 2
        assert r0.out_path == tmp_path / "cfg_sharded.shard_0000_of_0002.parquet"
    with run_from_config(cfg_path, shard="1/2") as r1:
        assert r1.metadata["shard_index"] == 1 and r1.metadata["shard_count"] == 2
        assert r1.out_path == tmp_path / "cfg_sharded.shard_0001_of_0002.parquet"

    # init_zarr_from_config rejects non-.zarr output and missing out
    with pytest.raises(ValueError, match="\\.zarr"):
        init_zarr_from_config(cfg_path, shard_count=2)

    cfg_no_out = tmp_path / "cfg_no_out.yaml"
    cfg_no_out.write_text(yaml.dump({"data": str(path), "var": "sst"}), encoding="utf-8")
    with pytest.raises(ValueError, match="must specify 'out'"):
        init_zarr_from_config(cfg_no_out, shard_count=2)

    # CLI --init-zarr without valid --shards fails cleanly
    with pytest.raises(SystemExit):
        run_cli_main([str(cfg_path), "--init-zarr"])
    with pytest.raises(SystemExit):
        run_cli_main([str(cfg_path), "--init-zarr", "--shards", "0"])


def test_external_harmonic_diagnostics_yaml(tmp_path, sample_nc):
    path, ds = sample_nc
    seasonal = mx.fit_seasonal(ds.sst)
    fit = tmp_path / "seasonal.nc"
    seasonal.to_netcdf(fit)
    cfg = {
        "data": str(path), "var": "sst", "out": str(tmp_path / "det.nc"),
        "event": "both", "return_diagnostics": True,
        "baseline": {"kind": "external", "seas": str(fit), "thresh_high": str(fit), "thresh_low": str(fit)},
    }
    config = tmp_path / "fit.yaml"
    config.write_text(yaml.safe_dump(cfg))
    reference = mx.detect(ds.sst, baseline=mx.ExternalClimatology.from_dataset(seasonal), event="both", return_diagnostics=True)
    with run_from_config(config) as result:
        np.testing.assert_allclose(result.anomaly_ts, reference.anomaly_ts)
        assert result.events.to_arrow().equals(reference.events.to_arrow())

# From test_v1_m2_validation_config.py
def test_i05_rejects_duplicate_yaml_keys_top_and_nested(tmp_path):
    top = tmp_path / 'top.yaml'
    top.write_text('data: a.nc\nthreshold_high: 1\nthreshold_high: 10\n', encoding='utf-8')
    with pytest.raises(ValueError, match="duplicate key 'threshold_high'"):
        _m2validationconfig_load_config(top)
    nested = tmp_path / 'nested.yaml'
    nested.write_text('data: a.nc\nbaseline:\n  kind: threshold\n  threshold_high: 1\n  threshold_high: 10\n', encoding='utf-8')
    with pytest.raises(ValueError, match="duplicate key 'threshold_high'.*line"):
        _m2validationconfig_load_config(nested)

# From test_v1_m2_validation_config.py
def test_i05_rejects_duplicate_json_keys_with_nested_path(tmp_path):
    path = tmp_path / 'dup.json'
    path.write_text(json.dumps({'data': 'a.nc', 'baseline': {'kind': 'threshold', 'threshold_high': 1}}).replace('"threshold_high": 1', '"threshold_high": 1, "threshold_high": 10'), encoding='utf-8')
    with pytest.raises(ValueError) as exc:
        _m2validationconfig_load_config(path)
    msg = str(exc.value)
    assert "duplicate key 'threshold_high'" in msg
    assert '$.baseline.threshold_high' in msg

# From test_v1_m2_validation_config.py
def test_i05_yaml_merge_keys_follow_merge_semantics(tmp_path):
    path = tmp_path / 'merge.yaml'
    path.write_text('data: a.nc\ndefaults: &defaults\n  threshold_high: 20\nbaseline:\n  <<: *defaults\n  threshold_high: 25\n', encoding='utf-8')
    loaded = _m2validationconfig_load_config(path)
    assert loaded['baseline']['threshold_high'] == 25
    dup = tmp_path / 'merge_dup.yaml'
    dup.write_text('defaults: &defaults\n  threshold_high: 20\nbaseline:\n  <<: *defaults\n  threshold_high: 25\n  threshold_high: 30\n', encoding='utf-8')
    with pytest.raises(ValueError, match="duplicate key 'threshold_high'"):
        _m2validationconfig_load_config(dup)

# From test_v1_m2_validation_config.py
def test_i05_rejects_string_booleans_in_config_schema(tmp_path):
    p = tmp_path / 'bool.yaml'
    p.write_text('data: a.nc\nreturn_clim: "false"\n', encoding='utf-8')
    with pytest.raises(ValueError, match='must be a boolean'):
        _m2validationconfig_load_config(p)
    pj = tmp_path / 'bool.json'
    pj.write_text(json.dumps({'data': 'a.nc', 'progress': 'true'}), encoding='utf-8')
    with pytest.raises(ValueError, match='must be a boolean'):
        _m2validationconfig_load_config(pj)
    with pytest.raises(ValueError, match='must be a boolean'):
        _m2validationconfig_parse_baseline({'kind': 'detrended', 'deseasonalize': 'false'})
    with pytest.raises(ValueError, match='must be a boolean'):
        _m2validationconfig_parse_mask({'invert_mask': 'false'})
    with pytest.raises(ValueError, match='must be a boolean'):
        _m2validationconfig_parse_mask({'invert_mask': True, 'aux_nan_as_valid': 'true'})

# From test_v1_m2_validation_config.py
def test_i05_valid_yaml_and_json_real_booleans_still_load(tmp_path):
    cfg = {'data': 'a.nc', 'return_clim': False, 'progress': True}
    y = tmp_path / 'ok.yaml'
    y.write_text(yaml.safe_dump(cfg), encoding='utf-8')
    assert _m2validationconfig_load_config(y) == cfg
    j = tmp_path / 'ok.json'
    j.write_text(json.dumps(cfg), encoding='utf-8')
    assert _m2validationconfig_load_config(j) == cfg

# From test_v1_m2_validation_config.py
def test_s10_moving_baseline_window_years_strict_in_config():
    b = _m2validationconfig_parse_baseline({'kind': 'moving', 'window_years': np.int64(11)})
    assert b.window_years == 11
    with pytest.raises(ValueError, match='window_years'):
        _m2validationconfig_parse_baseline({'kind': 'moving', 'window_years': 11.5})
    with pytest.raises(ValueError, match='window_years'):
        _m2validationconfig_parse_baseline({'kind': 'moving', 'window_years': True})
    with pytest.raises(ValueError, match='window_years'):
        _m2validationconfig_parse_baseline({'kind': 'moving', 'window_years': 0})

# From test_v1_m2_validation_config.py
def test_i05_duplicate_yaml_merge_keys_rejected(tmp_path):
    cfg = tmp_path / 'dup_merge.yaml'
    cfg.write_text('a: &a {x: 1}\nb:\n  <<: *a\n  <<: {x: 2}\n', encoding='utf-8')
    with pytest.raises(ValueError, match='duplicate merge key'):
        _m2validationconfig_load_config(cfg)

# From test_v1_m2_validation_config.py
def test_config_resume_all_entry_points(tmp_path, monkeypatch):
    from marine_extremes import config, planning, sharding

    def receive(*args, **kwargs):
        return kwargs['resume']
    monkeypatch.setattr(config, 'detect', receive)
    monkeypatch.setattr(planning, 'plan', receive)
    monkeypatch.setattr(sharding, 'init_zarr_output', receive)
    path = tmp_path / 'resume.yaml'
    for value in ('"true"', 'true', 'false'):
        path.write_text(f'data: input.nc\nout: result.zarr\nresume: {value}\n')
        if value == '"true"':
            with pytest.raises((TypeError, ValueError), match='resume'):
                config.run_from_config(path)
            continue
        for cli in (False, True):
            expected = cli or value == 'true'
            assert config.run_from_config(path, resume=cli) is expected
            assert config.plan_from_config(path, resume=cli) is expected
            assert config.init_zarr_from_config(path, shard_count=2, resume=cli) is expected

# From test_v1_r1_core_runtime_config_fixes.py
def test_r1_m17_and_s07_cli_mask_region_hash_parity_and_init_zarr_provenance_guard(tmp_path: Path) -> None:
    time = pd.date_range('2000-01-01', periods=40, freq='D')
    lat = np.array([0.0, 1.0, 2.0, 3.0])
    lon = np.array([10.0, 11.0])
    da = xr.DataArray(np.full((40, 4, 2), 20.0, dtype=np.float32), dims=('time', 'lat', 'lon'), coords={'time': time, 'lat': lat, 'lon': lon}, name='sst')
    mask_da = xr.DataArray(np.array([[0.1, 0.2], [0.3, 0.4], [0.4, 0.2], [0.9, 0.9]], dtype=np.float32), dims=('lat', 'lon'), coords={'lat': lat, 'lon': lon}, name='siconc')
    data_nc = tmp_path / 'sst.nc'
    mask_nc = tmp_path / 'mask.nc'
    da.to_netcdf(data_nc)
    mask_da.to_netcdf(mask_nc)
    store = tmp_path / 'region.zarr'
    reg = {'lat': [0.0, 2.0], 'lon': [10.0, 11.0]}
    with xr.open_dataarray(mask_nc) as m_open:
        py_mask = mx.build_mask(aux=m_open, aux_max=0.5, aux_nan_as_valid=True)
        mx.init_zarr_output(data_nc, store, shard_count=2, baseline=mx.FixedBaseline('2000', '2000'), mask=py_mask, region=reg)
    cfg = {'data': str(data_nc), 'out': str(store), 'baseline': {'kind': 'fixed', 'start': '2000', 'end': '2000'}, 'region': reg, 'mask': {'aux_file': str(mask_nc), 'aux': 'siconc', 'aux_max': 0.5, 'aux_nan_as_valid': True}}
    cfg_path = tmp_path / 'cfg.yaml'
    cfg_path.write_text(yaml.safe_dump(cfg), encoding='utf-8')
    r0 = _r1coreruntimeconfigfixes_run_from_config(cfg_path, shard='0/2', zarr_region=True)
    r0.close()
    cfg_off = dict(cfg, out=str(tmp_path / 'bad.zarr'), provenance='off')
    cfg_off_path = tmp_path / 'cfg_off.yaml'
    cfg_off_path.write_text(yaml.safe_dump(cfg_off), encoding='utf-8')
    with pytest.raises(ValueError, match='provenance'):
        init_zarr_from_config(cfg_off_path, shard_count=2)
