from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import xarray as xr
import yaml

import marine_extremes as mx
from marine_extremes.config import (
    _load_config,
    _parse_mask,
    init_zarr_from_config,
    run_from_config,
)
from tests.support.comparison import assert_catalog_equal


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


def _check_config_output(cfg_path, cfg, ds):
    """A generated file must reopen with the configured grid and event direction."""
    with run_from_config(cfg_path) as result, mx.open(cfg["out"]) as reopened:
        assert result.events.spatial_dims == ("lat", "lon")
        assert result.events.spatial_shape == (ds.sizes["lat"], ds.sizes["lon"])
        assert_catalog_equal(reopened.events, result.events, strict=True)
        frame = result.events.to_pandas()
        assert len(frame) == int(result.events.grid_offsets[-1])
        if cfg["event"] != "both":
            assert (frame["event_type"] == cfg["event"]).all()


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
    _check_config_output(cfg_path, cfg, ds)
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
    _check_config_output(cfg_path, cfg, ds)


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
    _check_config_output(cfg_path, cfg, ds)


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
    _check_config_output(cfg_path, cfg, ds)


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
    _check_config_output(cfg_path, cfg, ds)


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
        assert result.events.spatial_shape == spatial.shape
        assert result.events.count_map().isel(lat=0, lon=0).item() == 0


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
        with mx.open(tmp_path / "seq.nc") as reopened:
            assert_catalog_equal(reopened.events, res.events, strict=True)
            assert reopened.intensity_ts.sizes["time"] == len(values)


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
    r0 = run_from_config(cfg_path, shard='0/2', zarr_region=True)
    r0.close()
    cfg_off = dict(cfg, out=str(tmp_path / 'bad.zarr'), provenance='off')
    cfg_off_path = tmp_path / 'cfg_off.yaml'
    cfg_off_path.write_text(yaml.safe_dump(cfg_off), encoding='utf-8')
    with pytest.raises(ValueError, match='provenance'):
        init_zarr_from_config(cfg_off_path, shard_count=2)
