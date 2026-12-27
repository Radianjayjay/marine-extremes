"""Cross-path scientific invariants for v1 input preparation and baseline replay."""

import json

import numpy as np
import pytest
import xarray as xr

import marine_extremes as mx
from marine_extremes import streaming
from marine_extremes.spool import _spool_direct_worker


def _series(values, dates=None):
    if dates is None:
        dates = xr.date_range("2001-01-01", periods=len(values))
    return xr.DataArray(values, dims="time", coords={"time": dates}, name="sst")


@pytest.mark.parametrize("reverse", [False, True])
def test_packed_range_cache_order(tmp_path, reverse):
    x = _series(np.array([0, 1, 2, 3, 4, -2, -1, -3], dtype="i2"))
    x.attrs.update(_Unsigned="true", _FillValue=np.int16(-1), missing_value=np.int16(-2),
                   valid_range=np.array([1, -2], "i2"), scale_factor=np.float32(0.5), add_offset=np.float32(100))
    path = tmp_path / "full.nc"
    x.to_netcdf(path)
    parts = [tmp_path / f"part{i}.nc" for i in range(2)]
    for i, part in enumerate(parts):
        x[4*i:4*i+4].to_netcdf(part)
    expected = np.array([np.nan, 100.5, 101, 101.5, 102, np.nan, np.nan, 32866.5])
    for src in (path, [path], parts[::-1], tmp_path / "part*.nc"):
        with streaming.open_path_dataset(src)[0] as ds:
            np.testing.assert_array_equal(ds.sst, expected)
        with streaming.open_path_dataset(src, mask_and_scale=False)[0] as raw:
            np.testing.assert_array_equal(raw.sst, x)
    cache = tmp_path / "cache"
    results = []
    for hit, src in enumerate(([path], path) if reverse else (path, [path])):
        with mx.detect(src, return_diagnostics=True, cache_dir=cache, min_duration=1) as r:
            assert r.metadata["cache_hit"] == bool(hit)
            assert r.metadata["decode_policy"] == streaming.DECODE_POLICY
            np.testing.assert_array_equal(r.valid_ts, np.isfinite(expected))
            results.append((r.thresh_high.values.copy(), r.events.to_pandas()))
    np.testing.assert_array_equal(results[0][0], results[1][0])
    assert results[0][1].equals(results[1][1])
    key = json.loads(next(cache.glob("*/manifest.json")).read_text())["key"]
    assert key["format"] > 3 and key["decode_policy"] == streaming.DECODE_POLICY
    task = (str(path), "sst", True, "netcdf_range", ((0, 8),), 0, 0, 8, (0,), "f4", "f8", 1)
    np.testing.assert_array_equal(_spool_direct_worker(task).ravel(), expected)
    pytest.importorskip("dask")
    with streaming._open_mfdataset_fallback(parts, True) as ds:
        np.testing.assert_array_equal(ds.sst, expected)
    with xr.open_dataset(path, chunks={"time": 2}) as ds:
        opened = streaming.open_data_input(ds)
        assert opened.da.chunks is not None
        np.testing.assert_array_equal(opened.da, expected)


def test_valid_limits_before_negative_scale(tmp_path):
    x = _series(np.arange(6, dtype="i2")).assign_attrs(valid_min=1, valid_max=4, scale_factor=-2., add_offset=20.)
    path = tmp_path / "x.nc"
    x.to_netcdf(path)
    for source in (path, [path]):
        with streaming.open_path_dataset(source)[0] as ds:
            np.testing.assert_equal(ds.sst.values, [np.nan, 18, 16, 14, 12, np.nan])
    with xr.open_dataset(path) as ds:
        np.testing.assert_equal(streaming.open_data_input(ds).da.values, [np.nan, 18, 16, 14, 12, np.nan])


def _grid():
    return xr.DataArray(
        np.full((10, 2, 2), 2.), dims=("time", "j", "i"), name="sst",
        coords={"time": xr.date_range("2001", periods=10), "j": [0, 1], "i": [1, 2],
                "nav_lat": (("j", "i"), [[13., 13.], [14., 14.]]),
                "nav_lon": (("j", "i"), [[-170., 120.], [-170., 120.]])},
    )


@pytest.mark.parametrize("kind", ["mask", "aux", "lazy", "dask"])
def test_physical_grid_after_alignment(tmp_path, kind):
    data = _grid()
    mask = data.isel(time=0, drop=True) > 0
    mask[:, 1] = False
    mask = mask.rename(nav_lon="longitude").assign_coords(longitude=mask.nav_lon.variable % 360).isel(i=[1, 0])
    with mx.detect(data, mask=mask, baseline=mx.FixedThreshold(1)) as r:
        np.testing.assert_array_equal(r.events.count_map(), [[1, 0], [1, 0]])
    for lon in ([[190., 120.], [190., 120.]], [[120., np.nan], [120., 190.]]):
        wrong = mask.assign_coords(longitude=(("j", "i"), lon))
        if kind == "dask":
            pytest.importorskip("dask")
            wrong = wrong.chunk(i=1)
        path = tmp_path / "mask.nc"
        wrong.to_netcdf(path)
        with xr.open_dataarray(path) as file:
            if kind != "mask":
                wrong = mx.build_mask(aux=file if kind == "lazy" else wrong, aux_min=0.5, aux_nan_as_valid=False)
            with pytest.raises(ValueError, match="longitude"):
                mx.detect(data, mask=wrong, region={"j": [0, 0]}, cache_dir=tmp_path / "cache")
    with mx.detect(data, mask=mask.values, baseline=mx.FixedThreshold(1)) as positional:
        np.testing.assert_array_equal(positional.events.count_map(), [[0, 1], [0, 1]])


@pytest.mark.parametrize("squeeze", [True, "depth"])
def test_squeezed_alias_and_broadcast(tmp_path, squeeze):
    data = _grid().expand_dims(depth=[0.], axis=1)
    data.depth.attrs["units"] = "m"
    other = data.rename(depth="zlev")
    static = data.isel(time=0, depth=0, drop=True) > 0
    with mx.detect(data, mask=static, baseline=mx.FixedBaseline(clim_data=other), squeeze_singleton=squeeze):
        pass
    with (mx.detect(data, mask=static, baseline=mx.FixedThreshold(1)) as labeled,
          mx.detect(data, mask=static.values, baseline=mx.FixedThreshold(1)) as positional):
        assert labeled.events.to_pandas().equals(positional.events.to_pandas())
    wrong = other.assign_coords(zlev=[100.])
    unit_conflict = other.copy(deep=True)
    unit_conflict.zlev.attrs["units"] = "km"
    opts = dict(squeeze_singleton=squeeze, shard=(0, 2))
    with pytest.raises(ValueError, match="coordinate 'depth'"):
        mx.detect(data, mask=wrong > 0, **opts)
    with pytest.raises(ValueError, match="units"):
        mx.detect(data, baseline=mx.FixedBaseline(clim_data=unit_conflict), **opts)
    ds = mx.compute_climatology(wrong, squeeze_singleton=True)
    with pytest.raises(ValueError, match="coordinate 'depth'"):
        mx.compute_climatology(data, baseline=mx.FixedBaseline(clim_data=wrong), **opts)
    path = tmp_path / "side.nc"
    with mx.detect(wrong, squeeze_singleton=True, clim_out=path):
        pass
    with xr.open_dataset(path) as side, pytest.raises(ValueError, match="coordinate 'depth'"):
        mx.detect(data, baseline=mx.ExternalClimatology.from_dataset(side), **opts)
    with mx.open_spool(wrong, squeeze_singleton=True, spool_dir=tmp_path, shard=(0, 2)) as spool:
        for base in (mx.FixedBaseline(clim_data=spool), mx.FixedBaseline(clim_data=wrong),
                     mx.FixedThreshold(wrong.isel(time=0, drop=True)), mx.ExternalClimatology.from_dataset(ds)):
            with pytest.raises(ValueError, match="coordinate 'depth'"):
                mx.detect(data, baseline=base, **opts)


@pytest.mark.parametrize("reverse", [True, False])
def test_reference_february_29(reverse):
    leap = xr.date_range("2001-02-28", periods=3, calendar="all_leap", use_cftime=True)
    greg = xr.date_range("2004-02-28", periods=3)
    ref, target = (greg, leap) if reverse else (leap, greg)
    data = _series([0., 5., 0.], target)
    reference = _series([0., 10., 0.], ref)
    opts = dict(smooth_width=1, window_half_width=0)
    ds = mx.compute_climatology(reference, **opts)
    with (
        mx.detect(data, baseline=mx.FixedBaseline(clim_data=reference), min_duration=1,
                  calendar="all_leap" if reverse else "standard", **opts) as a,
        mx.detect(data, baseline=mx.ExternalClimatology.from_dataset(ds), min_duration=1, **opts) as b,
    ):
        np.testing.assert_array_equal(a.thresh_high, ds.thresh_high)
        assert a.thresh_high[59] == (0 if reverse else 10)
        assert a.events.to_pandas().equals(b.events.to_pandas())


@pytest.mark.parametrize("cal", ["standard", "noleap"])
def test_reject_calendar_grid_mismatch(cal):
    ref = _series([0., 1.], xr.date_range("2001", periods=2, calendar="360_day", use_cftime=True))
    target = _series([2., 2.], xr.date_range("2001", periods=2, calendar=cal, use_cftime=True))
    for base in (mx.FixedBaseline(clim_data=ref), mx.MovingBaseline(clim_data=ref),
                 mx.ExternalClimatology.from_dataset(mx.compute_climatology(ref))):
        with pytest.raises(ValueError, match="incompatible"):
            mx.detect(target, baseline=base)


@pytest.mark.parametrize("dtype", ["auto", "float32", "float64"])
def test_external_working_precision(dtype):
    target = _series(np.ones(5, "f4"))
    ref = _series(np.full(5, 1 - 1e-8))
    for base in (mx.FixedBaseline(clim_data=ref), mx.MovingBaseline(clim_data=ref),
                 mx.ExternalClimatology.from_dataset(mx.compute_climatology(ref)),
                 mx.FixedThreshold(xr.DataArray(1. - 1e-8))):
        with mx.detect(target, baseline=base, working_dtype=dtype) as r:
            assert r.metadata["working_dtype"] == ("float64" if dtype == "auto" else dtype)
            assert len(r.events) == (0 if dtype == "float32" else 1)
    with mx.detect(target, baseline=mx.FixedBaseline(clim_data=ref.astype("f4"))) as r:
        assert r.metadata["working_dtype"] == "float32"


def test_temperature_families_and_persistence(tmp_path):
    target = _series(np.full(8, 290.)).assign_attrs(units="K")
    ref = target.assign_attrs(units="degree_Celsius")
    ds = mx.compute_climatology(ref)
    assert all(ds[k].attrs["units"] == "degree_Celsius" for k in ("seas", "thresh_high", "thresh_low"))
    path = tmp_path / "ref.nc"
    ds.to_netcdf(path)
    for base in (mx.FixedBaseline(clim_data=ref), mx.MovingBaseline(clim_data=ref),
                 mx.ExternalClimatology.from_dataset(ds), mx.ExternalClimatology(path, path),
                 mx.FixedThreshold(xr.DataArray(80., attrs={"units": "°F"}))):
        with pytest.raises(ValueError, match="temperature units"):
            mx.detect(target, baseline=base)
    with pytest.raises(ValueError, match="temperature units"):
        mx.compute_climatology(target, baseline=mx.FixedBaseline(clim_data=ref))
    for units in (None, "kelvin", "PSU", "pH", "g/kg", "mg/m^3", "delta_degC"):
        with mx.detect(target, baseline=mx.FixedBaseline(clim_data=ref.assign_attrs(units=units))):
            pass


@pytest.mark.parametrize("method,deseasonalize", [("linear", True), ("quadratic", True), ("quadratic", False)])
@pytest.mark.parametrize("calendar,freq", [("standard", "daily"), ("360_day", "monthly"), ("noleap", "daily")])
def test_replay_exact_subperiod(tmp_path, method, deseasonalize, calendar, freq):
    monthly = freq == "monthly"
    n = 84 if monthly else 1460
    dates = xr.date_range("2001", periods=n, freq="MS" if monthly else "D",
                          calendar=calendar, use_cftime=calendar != "standard")
    t = np.arange(n)
    data = xr.DataArray(
        np.random.default_rng(25).normal(20, .5, (n, 4)) + (t[:, None] / n) ** 2,
        dims=("time", "x"), coords={"time": dates, "x": [1, 2, 3, 4]},
    )
    data[::9, 1] = np.nan
    data[:, 2] = np.nan
    mask = xr.ones_like(data, dtype=bool)
    mask[::3, 3] = False
    base = mx.DetrendedBaseline(method=method, deseasonalize=deseasonalize, fit_period=(dates[7], dates[-12]))
    ds = mx.compute_climatology(data, baseline=base, mask=mask, freq=freq)
    assert ds.attrs["detrend_schema_version"] == 1
    assert ds.trend_n_fit[2] == 0 and ds.trend_n_fit[1] < ds.trend_n_fit[0]
    assert ds.trend_quad_per_step2.dims == ("x",)
    common = dict(event="both", min_duration=1, freq=freq)
    side = tmp_path / ("side.zarr" if monthly else "side.nc")
    standalone = tmp_path / ("standalone.nc" if monthly else "standalone.zarr")
    if monthly:
        ds.to_netcdf(standalone)
    else:
        ds.to_zarr(standalone, consolidated=False)
    with (
        mx.detect(data, baseline=base, mask=mask, detect_period=(dates[5], dates[-7]), clim_out=side, **common) as direct,
        streaming.open_path_dataset(side)[0] as saved,
        streaming.open_path_dataset(standalone)[0] as back,
    ):
        assert len(direct.events)
        for k in ds.data_vars:
            np.testing.assert_array_equal(ds[k], saved[k])
        for source in (ds, saved, back):
            with mx.detect(data[5:-6], baseline=mx.ExternalClimatology.from_dataset(source),
                           mask=mask[5:-6], **common) as replay:
                assert direct.events.to_pandas().equals(replay.events.to_pandas())
                np.testing.assert_array_equal(direct.intensity_ts, replay.intensity_ts)


def test_incomplete_or_double_detrending():
    x = _series(np.arange(20.))
    ds = mx.compute_climatology(x, baseline=mx.DetrendedBaseline())
    for broken in (ds.drop_vars("trend_t_mean"), ds[["seas", "thresh_high", "trend_slope_per_step"]]):
        with pytest.raises(ValueError, match="centering"):
            mx.ExternalClimatology.from_dataset(broken)
    with pytest.raises(ValueError, match="twice"):
        mx.detect(x.assign_attrs(detrended=True), baseline=mx.ExternalClimatology.from_dataset(ds))
    with pytest.raises(ValueError, match="window_years"):
        mx.MovingBaseline(window_years=1.5)


def test_region_workers_use_common_precision(tmp_path):
    x = _grid().astype("f4")
    ref = xr.full_like(x, 2. - 1e-8, dtype="f8")
    base = mx.FixedBaseline(clim_data=ref)
    out = mx.init_zarr_output(x, tmp_path / "promoted.zarr", shard_count=2, baseline=base)
    with pytest.raises(ValueError, match="experiment mismatch"):
        mx.detect(x, out=out, shard=(0, 2), zarr_region=True, baseline=base, working_dtype="float32")
    for i in range(2):
        with mx.detect(x, out=out, shard=(i, 2), zarr_region=True, baseline=base) as result:
            assert result.metadata["working_dtype"] == "float64"
            assert len(result.events) == 2


def test_zarr_valid_range_matches_netcdf_and_precedence(tmp_path):
    time = xr.date_range("2001-01-01", periods=10, freq="D")
    # Physical values that pack with scale_factor=0.1 to [5, -5, 200, 50, 50, 50, 50, 50, 200, 5].
    physical = np.array([0.5, -0.5, 20.0, 5.0, 5.0, 5.0, 5.0, 5.0, 20.0, 0.5], dtype=np.float64)
    da = xr.DataArray(
        physical,
        dims=("time",),
        coords={"time": time},
        name="sst",
        attrs={"valid_range": [0, 100], "valid_min": -100},
    )
    encoding = {"sst": {"dtype": "int16", "scale_factor": 0.1, "add_offset": 0.0, "_FillValue": -32768}}
    nc_path = tmp_path / "packed.nc"
    zarr_path = tmp_path / "packed.zarr"
    da.to_dataset().to_netcdf(nc_path, encoding=encoding)
    da.to_dataset().to_zarr(zarr_path, encoding=encoding, consolidated=False)

    with mx.detect(nc_path, baseline=mx.FixedThreshold(10.0), min_duration=1, return_diagnostics=True) as nc_res:
        with mx.detect(zarr_path, baseline=mx.FixedThreshold(10.0), min_duration=1, return_diagnostics=True) as zarr_res:
            assert len(nc_res.events) == 0
            assert len(zarr_res.events) == 0
            np.testing.assert_array_equal(nc_res.valid_ts, zarr_res.valid_ts)
            assert int(zarr_res.valid_ts.sum()) == 7

    # External Zarr clim_data must also apply valid_range masking rather than letting 20.0 leak in.
    with mx.detect(nc_path, baseline=mx.FixedBaseline(clim_data=zarr_path),
                   min_duration=1, return_clim=True) as ext_res:
        assert float(np.nanmax(ext_res.thresh_high.values)) <= 5.0 + 1e-6


def test_reference_epoch_and_coordinate_identity():
    data = _series(np.ones(25))
    reference = _series(np.zeros(25), np.arange(25))

    def hashes(epoch, axis="T"):
        reference.time.attrs.update(units=f"days since {epoch}", axis=axis)
        with mx.detect(data, baseline=mx.FixedBaseline(clim_data=reference)) as result:
            return result.metadata["baseline_hash"], result.metadata["experiment_hash"]

    january = hashes("2000-01-01")
    for other in (hashes("2000-07-01"), hashes("2000-01-01", "t")):
        assert all(a != b for a, b in zip(january, other, strict=True))


def test_packed_auto_detrend_replay(tmp_path):
    data = _series(np.full(25, 1.00000001))
    data.encoding["dtype"] = "int16"
    base = mx.DetrendedBaseline()
    path = tmp_path / "side.nc"
    with mx.detect(data, baseline=base, clim_out=path) as direct, xr.open_dataset(path) as side:
        assert not len(direct.events)
        for ds in (mx.compute_climatology(data, baseline=base), side):
            assert ds.attrs["trend_input_dtype"] == "float32"
            with mx.detect(data, baseline=mx.ExternalClimatology.from_dataset(ds)) as replay:
                assert replay.metadata["working_dtype"] == "float32"
                assert not len(replay.events)
                np.testing.assert_array_equal(direct.intensity_ts, replay.intensity_ts)


def test_detrend_sources_share_one_snapshot_and_model(tmp_path, monkeypatch):
    from marine_extremes import baselines

    data = _series(np.arange(25.))
    base = mx.DetrendedBaseline(deseasonalize=False)
    ds = mx.compute_climatology(data, baseline=base)
    other = mx.compute_climatology(20 * data, baseline=base)
    a, b = tmp_path / "a.nc", tmp_path / "b.nc"
    ds.to_netcdf(a)
    other.to_netcdf(b)
    opened = []

    def record(path):
        opened.append(path)
        return streaming.open_path_dataset(path)

    monkeypatch.setattr(baselines, "open_path_dataset", record)
    with mx.detect(data, baseline=mx.ExternalClimatology(a, str(a), a), event="both"):
        assert opened == [a]
    with pytest.raises(ValueError, match="matching seasonal model"):
        mx.detect(data, baseline=mx.ExternalClimatology(a, b))
    with mx.detect(data, baseline=mx.ExternalClimatology(ds, ds.drop_vars("seas"))):
        pass
    other.attrs = ds.attrs.copy()
    with pytest.raises(ValueError, match="matching seasonal model parameters"):
        mx.detect(data, baseline=mx.ExternalClimatology(ds, other))


@pytest.mark.parametrize("key,value", [
    ("trend_n_fit", -1), ("trend_n_fit", 2.5), ("trend_raw_quadratic", 2),
    *((k, np.nan) for k in ("trend_t_mean", "trend_scale", "trend_a1", "trend_a2", "trend_u2_mean", "trend_fit_mean")),
])
def test_corrupt_replay(key, value):
    x = _series(np.arange(25.))
    ds = mx.compute_climatology(x, baseline=mx.DetrendedBaseline())
    ds[key] = value
    with pytest.raises(ValueError, match=key):
        mx.detect(x, baseline=mx.ExternalClimatology.from_dataset(ds))
    if np.isnan(value):
        ds["trend_n_fit"] = 1
        with mx.detect(x, baseline=mx.ExternalClimatology.from_dataset(ds)) as result:
            assert np.isnan(result.intensity_ts).all()


@pytest.mark.parametrize("attr", ["axis", "units"])
def test_shifted_cf_model_grid(attr):
    data = _grid().rename(nav_lat="TLAT", nav_lon="TLONG")
    data.TLAT.attrs[attr] = "Y" if attr == "axis" else "degrees_north"
    data.TLONG.attrs[attr] = "X" if attr == "axis" else "degrees_east"
    for key in ("TLAT", "TLONG"):
        mask = data.isel(time=0, drop=True) > 0
        mask[key] = data[key].copy(data=data[key].values + 10)
        with pytest.raises(ValueError, match=key):
            mx.detect(data, mask=mask, baseline=mx.FixedThreshold(1))


def test_external_moving_target_years():
    from marine_extremes.baselines import run_climatology_only
    from marine_extremes.calendar import encode_time_axis

    reference = _series(np.arange(25.), xr.date_range("1999", periods=25))
    data = _series(np.arange(25.), xr.date_range("2000", periods=25))
    base = mx.MovingBaseline(3, boundary="shrink", clim_data=reference)
    ds = run_climatology_only(
        base, streaming.open_data_input(reference), tile_dtype=reference.dtype, cal=encode_time_axis(reference.time),
        cal_target=encode_time_axis(data.time), prof=mx.resolve_compat("standard"), freq="daily",
        p_hi=0.9, p_lo=0.1, w_half=5, sm_w=31, min_valid_fraction=0, mem_bytes=2**20,
    )
    np.testing.assert_array_equal(ds.year, [2000])
    with mx.detect(data, baseline=base) as direct, mx.detect(data, baseline=mx.ExternalClimatology.from_dataset(ds)) as replay:
        np.testing.assert_array_equal(ds.seas, direct.clim)
        np.testing.assert_array_equal(direct.intensity_ts, replay.intensity_ts)


def test_optional_rust_replay(monkeypatch, tmp_path):
    from marine_extremes import baselines

    original = baselines._core.FixedPlan
    switches = []

    class RecordingPlan:
        def __init__(self, *args, **kwargs):
            self.plan = original(*args, **kwargs)

        def run_detrended_tile(self, *args, **kwargs):
            switches.append(kwargs.pop("return_replay"))
            default = self.plan.run_detrended_tile(*args, **kwargs)
            compact = self.plan.run_detrended_tile(*args, return_replay=False, **kwargs)
            assert default.keys() - compact.keys() == set(baselines._REPLAY_DTYPES)
            np.testing.assert_array_equal(default["trend"], compact["trend"])
            return compact

    monkeypatch.setattr(baselines._core, "FixedPlan", RecordingPlan)
    with mx.detect(_series(np.arange(25.)), baseline=mx.DetrendedBaseline(), out=tmp_path / "events.parquet"):
        assert switches == [False]
