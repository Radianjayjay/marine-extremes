"""Known signals and masks for the optional analysis helpers."""

import numpy as np
import pandas as pd
import pytest
import xarray as xr

import marine_extremes as mx


def test_harmonic_and_external_replay(tmp_path):
    t = np.arange(366) * 2 * np.pi / 366
    expected = 18 + 2 * np.cos(t) - 0.5 * np.sin(2 * t)
    data = xr.DataArray(
        expected + np.cos(3 * t), dims="time", coords={"time": pd.date_range("2000-01-01", periods=366)}
    )
    fit = mx.fit_seasonal(data, pctile_high=90)
    np.testing.assert_allclose(fit.seas, expected, atol=1e-12)
    np.testing.assert_allclose(fit.thresh_high, expected + np.quantile(np.cos(3 * t), 0.9))
    assert fit.n_samples == 366
    fit.to_netcdf(tmp_path / "fit.nc")
    result = mx.detect(data, baseline=mx.ExternalClimatology.from_dataset(fit), return_diagnostics=True)
    np.testing.assert_allclose(result.anomaly_ts, np.cos(3 * t), atol=1e-6)
    assert result.events is not None and len(result.events) > 0


def test_neighborhood_quantiles_clipped_with_missing_land():
    values = np.array([[1.0, 2.0, 10.0], [np.nan, 3.0, 20.0]])
    da = xr.DataArray(
        np.stack([-values, values, values * 50]),
        dims=("time", "y", "x"),
        coords={"time": pd.date_range("2000-01-01", periods=3)},
    )
    fit = mx.fit_seasonal(da, period=("2000-01-01", "2000-01-02"), harmonics=0, pool_radius=1)
    np.testing.assert_array_equal(fit.n_samples, [[6, 10, 8], [6, 10, 8]])
    assert fit.thresh_high[0, 0, 0] == pytest.approx(2.5)
    assert np.isnan(fit.thresh_high[1, 0]).all()
    pytest.importorskip("dask.array")
    lazy = mx.fit_seasonal(da.chunk({"x": 2}), harmonics=0, pool_radius=1)
    xr.testing.assert_allclose(lazy.compute(), mx.fit_seasonal(da, harmonics=0, pool_radius=1))


def test_monthly_fit_rank_and_options():
    da = xr.DataArray(np.arange(24.0), dims="date", coords={"date": pd.date_range("2000-01-01", periods=24, freq="MS")})
    fit = mx.fit_seasonal(da, time_dim="date", freq="monthly")
    assert fit.sizes["doy"] == 12 and np.isfinite(fit.seas).all()
    assert mx.fit_seasonal(da[:3], time_dim="date", freq="monthly").seas.isnull().all()
    for kwargs in ({"pool_radius": 1}, {"harmonics": 6}, {"harmonics": np.uint8(128)}, {"min_valid_count": 0}, {"pctile_low": 91}):
        with pytest.raises(ValueError):
            mx.fit_seasonal(da, time_dim="date", freq="monthly", **kwargs)


def _detect(values, diagnostic=True, start="2001-01-01"):
    da = xr.DataArray(
        np.array(values, dtype=float), dims="time", coords={"time": pd.date_range(start, periods=len(values))}
    )
    return mx.detect(
        da,
        baseline=mx.FixedThreshold(threshold_high=1, threshold_low=-1, climatology=0),
        event="both",
        min_duration=2,
        max_gap=1,
        return_diagnostics=diagnostic,
    )


def test_compound_overlap_lag_and_missing():
    a = _detect([2, 2, 0, 2, 2, 0, 0, 0])
    b = _detect([0, 0, -2, -2, -2, -2, -2, 0])
    assert mx.compound_events(a, b).n_overlap == 3
    shifted = mx.compound_events(a, b, lag=2)
    assert shifted.n_overlap == 5 and shifted.n_joint_valid == 6
    np.testing.assert_array_equal(shifted.left_id, [1] * 5 + [0] * 3)
    rev = mx.compound_events(b, a, lag=-2, left_event="low", right_event="high")
    assert rev.n_overlap == 5
    ex = mx.compound_events(a, b, lag=2, basis="exceedance")
    np.testing.assert_array_equal(ex.compound_id, [1, 1, 0, 2, 2, 0, 0, 0])
    broken = mx.compound_events(_detect([2, 2, np.nan, 2, 2, 0, 0, 0]), b, lag=2)
    assert broken.n_joint_valid == 5 and broken.n_overlap == 4
    with pytest.raises(ValueError, match="match"):
        mx.compound_events(a, _detect([0] * 8, start="2001-01-02"))
    with pytest.raises(ValueError, match="return_diagnostics"):
        mx.compound_events(a, _detect([0] * 8, False))
    for options in ({"lag": 8}, {"lag": 1.2}, {"basis": "other"}, {"right_event": "both"}):
        with pytest.raises(ValueError):
            mx.compound_events(a, b, **options)


def test_plot_diagnostics():
    plt = pytest.importorskip("matplotlib.pyplot")
    out = _detect([2, 2, 0, 2, 2, 0, -2, -2])
    ax = mx.plot_diagnostics(out)
    assert len(ax.patches) == 2
    assert len(ax.collections) == 2
    plt.close(ax.figure)
    with pytest.raises(ValueError, match="integer index"):
        mx.plot_diagnostics(out, y=1)


def test_cf_calendar_fit_and_lag():
    pytest.importorskip("cftime")
    time = xr.date_range("2000-01-01", periods=720, calendar="360_day", use_cftime=True)
    da = xr.DataArray(np.cos(np.arange(720) * np.pi / 180), dims="time", coords={"time": time})
    fit = mx.fit_seasonal(da, harmonics=1)
    assert fit.sizes["doy"] == 360 and fit.attrs["calendar"] == "360_day"
    np.testing.assert_allclose(fit.seas, da[:360], atol=1e-12)
    out = mx.detect(da, baseline=mx.ExternalClimatology.from_dataset(fit), event="both", return_diagnostics=True)
    assert mx.compound_events(out, out, lag=3).n_joint_valid == 717


def test_compound_netcdf_lazy_counts_and_unsigned_lag(tmp_path):
    pytest.importorskip("dask.array")
    result = _detect([2, 2, 0, 2, 2, 0, -2, -2])
    expected = mx.compound_events(result, result, lag=1, right_event="high")
    with mx.open(result.save(tmp_path / "diagnostics.nc")) as disk:
        for lag in (np.uint8(1), np.uint64(1)):
            actual = mx.compound_events(disk, disk, lag=lag, right_event="high")
            assert all(v.chunks is not None for v in actual.data_vars.values())
            assert not disk.event_high_ts.variable._in_memory
            assert actual.n_joint_valid.compute() == 7
            xr.testing.assert_equal(actual.compute(), expected)
        with pytest.raises(ValueError, match="lag"):
            mx.compound_events(disk, disk, lag=np.uint64(2**64 - 1))
