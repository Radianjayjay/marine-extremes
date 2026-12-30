from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import xarray as xr

import marine_extremes as mx
from marine_extremes import streaming
from tests.baselines.samples import _synthetic_grid
from tests.support.synthetic import make_grid_da, make_series


def test_detrended_baseline_removes_warming_before_detection():
    # Strong +0.08 degC/yr linear trend across 40 years (+3.2 degC warming)
    da = _synthetic_grid(n_years=40, start_year=1982, shape=(2, 2), slope_per_year=0.08, seed=11)

    res_fixed = mx.detect(da, event="both", baseline=mx.FixedBaseline("1982-01-01", "2001-12-31"))
    res_det = mx.detect(da, event="both", baseline=mx.DetrendedBaseline(method="linear"))

    assert res_det.trend is not None
    recovered_slope_per_year = res_det.trend["slope_per_step"].values * 365.25
    np.testing.assert_allclose(recovered_slope_per_year, 0.08, atol=0.01)

    df_fix = res_fixed.events.to_pandas()
    df_det = res_det.events.to_pandas()
    # Under fixed early baseline + strong warming, late decade has almost zero MCS and huge MHW count.
    late_fix_mcs = df_fix[(df_fix["event_type"] == "low") & (df_fix["date_start"] >= "2012-01-01")]
    late_det_mcs = df_det[(df_det["event_type"] == "low") & (df_det["date_start"] >= "2012-01-01")]
    assert len(late_det_mcs) > len(late_fix_mcs) + 5

    # Quadratic detrending also works cleanly
    res_quad = mx.detect(da, event="high", baseline=mx.DetrendedBaseline(method="quadratic"))
    assert res_quad.trend is not None
    assert len(res_quad.events) > 0


def test_arch_fused_detrend_f32_multitile_and_eager_year_doy_and_disk_chunk_save(tmp_path: Path):
    # Fused 1-trip DetrendedBaseline on f32 + multi-tile matches f64 closely (no f64->f32->f64 round-trip)
    da = make_grid_da(shape=(3, 2))
    r64 = mx.detect(da, baseline=mx.DetrendedBaseline(method="quadratic"), working_dtype="float64")
    r32 = mx.detect(da, baseline=mx.DetrendedBaseline(method="quadratic"), working_dtype="float32", memory_limit="200KB")
    assert len(r32.events) == len(r64.events)
    np.testing.assert_allclose(r32.trend["slope_per_step"].values, r64.trend["slope_per_step"].values, rtol=1e-4, atol=1e-6)

    # ExternalClimatology year_doy missing years fails fast at prepare time even on all-NaN land grid
    da_land = da * np.nan
    seas_yd = xr.DataArray(
        np.full((3, 2, 1, 366), 20.0),
        dims=("lat", "lon", "year", "doy"),
        coords={"lat": da.lat, "lon": da.lon, "year": [2000], "doy": np.arange(1, 367, dtype=np.int32)},
    )
    with pytest.raises(ValueError, match="missing detection years"):
        mx.detect(da_land, baseline=mx.ExternalClimatology(seas=seas_yd, thresh_high=seas_yd + 2.0))

    # Disk-backed EventStore iter_chunks save round-trip (.nc -> .zarr -> .parquet)
    nc_p, zarr_p, pq_p = tmp_path / "s1.nc", tmp_path / "s2.zarr", tmp_path / "s3.parquet"
    with mx.detect(da, baseline=("2000-01-01", "2002-12-31"), out=nc_p) as r_nc:
        r_nc.save(zarr_p)
    with mx.open(zarr_p) as r_z:
        r_z.save(pq_p)
    cat_pq = mx.EventCatalog.open(pq_p)
    assert len(cat_pq) > 0
    pd.testing.assert_frame_equal(cat_pq.to_pandas(), mx.EventCatalog.open(nc_p).to_pandas())


@pytest.mark.parametrize("method", ["linear", "quadratic"])
@pytest.mark.parametrize("seasonal", [True, False])
@pytest.mark.parametrize("dtype,amp", [("float32", 1e35), ("float64", 1e35), ("float64", 1e308)])
def test_detrended_extreme_values_and_replay(method, seasonal, dtype, amp):
    t = np.arange(120)
    values = np.stack([np.ones(t.size), (-1.)**t, np.linspace(-.5, .5, t.size) + .3 * np.sin(.3 * t)], axis=1)
    data = xr.DataArray((amp * values).astype(dtype), dims=("time", "x"),
                        coords={"time": pd.date_range("2000", periods=t.size, freq="MS")})
    base = mx.DetrendedBaseline(method, deseasonalize=seasonal)
    opts = dict(freq="monthly", working_dtype=dtype)
    ds = mx.compute_climatology(data, baseline=base, **opts)
    assert all(np.isfinite(v).all() for v in ds.data_vars.values())
    np.testing.assert_allclose(ds.seas.isel(x=0), amp, rtol=1e-6)
    opts.update(event="both", min_duration=1, return_diagnostics=True)
    with (mx.detect(data, baseline=base, **opts) as direct,
          mx.detect(data, baseline=mx.ExternalClimatology.from_dataset(ds), **opts) as replay):
        assert np.isfinite(direct.intensity_ts).all()
        assert len(direct.events)
        np.testing.assert_array_equal(direct.intensity_ts, replay.intensity_ts)
        events = direct.events.to_pandas()
        assert events.equals(replay.events.to_pandas())
        np.testing.assert_allclose(direct.standardized_anomaly_ts.isel(x=2).std(), 1.)
        assert np.isfinite(events.loc[events.duration > 1, "int_std"]).all()


def test_extreme_detrended_std_and_smoothing():
    data = make_series(np.tile([1e308, -1e308], 60), pd.date_range("2000", periods=120, freq="MS"))
    base = mx.DetrendedBaseline()
    ds = mx.compute_climatology(data, baseline=base, working_dtype="float64", freq="monthly",
                                smooth_width=3, window_half_width=1, threshold_method="std")
    assert all(np.isfinite(v).all() for v in ds.data_vars.values())
    ds = mx.compute_climatology(data, baseline=base, working_dtype="float64", freq="monthly",
                                smooth_width=3, window_half_width=0)
    np.testing.assert_allclose(ds.seas, np.tile([-1e308 / 3, 1e308 / 3], 6))


def test_detrended_finite_event_mean_when_sum_overflows():
    data = make_series(np.r_[np.zeros(24), np.full(6, 8e307)], pd.date_range("2000", periods=30, freq="MS"))
    base = mx.DetrendedBaseline(start="2000", end="2001", fit_period=("2000", "2001"))
    with mx.detect(data, baseline=base, freq="monthly", working_dtype="float64") as result:
        event = result.events.to_pandas().iloc[0]
        assert event.int_mean == event.int_mean_rel_thresh == 8e307
        assert event.int_std == 0.


def test_extreme_detrended_unrepresentable_slope():
    short = make_series([-1e308, 1e308])
    ds = mx.compute_climatology(short, baseline=mx.DetrendedBaseline(), working_dtype="float64")
    assert np.isposinf(ds.trend_slope_per_step) and np.isfinite(ds.trend_a1)
    with mx.detect(short, baseline=mx.ExternalClimatology.from_dataset(ds), working_dtype="float64") as replay:
        np.testing.assert_array_equal(replay.intensity_ts, 0.)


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
    x = make_series(np.arange(20.))
    ds = mx.compute_climatology(x, baseline=mx.DetrendedBaseline())
    for broken in (ds.drop_vars("trend_t_mean"), ds[["seas", "thresh_high", "trend_slope_per_step"]]):
        with pytest.raises(ValueError, match="centering"):
            mx.ExternalClimatology.from_dataset(broken)
    with pytest.raises(ValueError, match="twice"):
        mx.detect(x.assign_attrs(detrended=True), baseline=mx.ExternalClimatology.from_dataset(ds))
    with pytest.raises(ValueError, match="window_years"):
        mx.MovingBaseline(window_years=1.5)


@pytest.mark.parametrize("opts, expected", [({}, "float32"), ({"working_dtype": "auto"}, "float32"), ({"working_dtype": "float64"}, "float64")])
def test_packed_auto_detrend_replay(tmp_path, opts, expected):
    data = make_series(np.full(25, 1.00000001))
    data.encoding["dtype"] = "int16"
    base = mx.DetrendedBaseline()
    path = tmp_path / "side.nc"
    with mx.detect(data, baseline=base, clim_out=path, **opts) as direct, xr.open_dataset(path) as side:
        assert not len(direct.events)
        for ds in (mx.compute_climatology(data, baseline=base, **opts), side):
            assert ds.attrs["trend_input_dtype"] == expected
            with mx.detect(data, baseline=mx.ExternalClimatology.from_dataset(ds), **opts) as replay:
                assert replay.metadata["working_dtype"] == expected
                assert not len(replay.events)
                np.testing.assert_array_equal(direct.intensity_ts, replay.intensity_ts)


def test_detrend_sources_share_one_snapshot_and_model(tmp_path, monkeypatch):
    from marine_extremes import baselines

    data = make_series(np.arange(25.))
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
    x = make_series(np.arange(25.))
    ds = mx.compute_climatology(x, baseline=mx.DetrendedBaseline())
    ds[key] = value
    with pytest.raises(ValueError, match=key):
        mx.detect(x, baseline=mx.ExternalClimatology.from_dataset(ds))
    if np.isnan(value):
        ds["trend_n_fit"] = 1
        with mx.detect(x, baseline=mx.ExternalClimatology.from_dataset(ds)) as result:
            assert np.isnan(result.intensity_ts).all()


def test_detrended_replay_negative_year():
    import cftime

    dates = xr.date_range(cftime.DatetimeNoLeap(-5, 1, 1), periods=730, calendar="noleap", use_cftime=True)
    data = make_series(np.sin(np.arange(len(dates)) / 5), dates)
    base = mx.DetrendedBaseline()
    model = mx.compute_climatology(data, baseline=base)
    with (mx.detect(data, baseline=base) as direct,
          mx.detect(data, baseline=mx.ExternalClimatology.from_dataset(model)) as replay):
        np.testing.assert_array_equal(direct.intensity_ts, replay.intensity_ts)


@pytest.mark.parametrize("method", ["linear", "quadratic"])
@pytest.mark.parametrize("seasonal", [True, False])
def test_zero_extreme_trend_preserves_tiny_observations(method, seasonal):
    data = make_series(np.repeat([1e308, 1e308, 1e-280], 12), pd.date_range("2000", periods=36, freq="MS"))
    base = mx.DetrendedBaseline(method, start="2002", end="2002", fit_period=("2000", "2001"),
                                deseasonalize=seasonal)
    opts = dict(freq="monthly", working_dtype="float64", window_half_width=0, smooth_width=1)
    ds = mx.compute_climatology(data, baseline=base, **opts)
    np.testing.assert_array_equal(ds.seas, 1e-280)
    for model in (base, mx.ExternalClimatology.from_dataset(ds)):
        with mx.detect(data, baseline=model, return_diagnostics=True, detect_period=("2002", "2002"), **opts) as r:
            np.testing.assert_array_equal(r.anomaly_ts, 0.)
            assert not len(r.events)
