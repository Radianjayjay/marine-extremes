"""Core detection, parameter validation, bounds, Rust FFI kernels, and output metrics tests."""

from __future__ import annotations

import logging
import os
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import xarray as xr

import marine_extremes as mx
from marine_extremes import _core
from marine_extremes.calendar import date_to_ymd_key
from marine_extremes.io import OutputSpec, open_file_writer
from synthetic_data import make_grid_da as _make_grid_da
from synthetic_data import make_sst_sic_grid as _make_sst_sic_grid


def test_max_pad_length_only_applies_to_detection_not_climatology():
    dates = pd.date_range("2000-01-01", "2009-12-31", freq="D")
    sst = np.full(dates.size, 20.0, dtype=np.float64)
    # Inject a 10-day heatwave with a 2-day internal NaN gap in 2005
    s0 = int(np.where(dates == pd.Timestamp("2005-06-01"))[0][0])
    sst[s0 : s0 + 10] = 25.0
    sst[s0 + 3 : s0 + 5] = np.nan

    # Without padding: two short runs (len 3 and len 5) -> only len 5 detected (or len 3 dropped)
    r_nopad = mx.detect(
        sst,
        time=dates,
        baseline=mx.FixedThreshold(threshold_high=22.0, climatology=20.0),
        min_duration=5,
        max_gap=2,
        max_pad_length=0,
    )
    assert len(r_nopad.events) == 1
    assert r_nopad.events.to_pandas()["duration"].iloc[0] == 5

    # With max_pad_length=2: internal 2-day NaN linearly interpolated to 25.0 -> full 10-day event
    r_pad = mx.detect(
        sst,
        time=dates,
        baseline=mx.FixedThreshold(threshold_high=22.0, climatology=20.0),
        min_duration=5,
        max_gap=2,
        max_pad_length=2,
    )
    assert len(r_pad.events) == 1
    assert r_pad.events.to_pandas()["duration"].iloc[0] == 10

    # Verify climatology is identical regardless of max_pad_length
    r_c0 = mx.detect(sst, time=dates, max_pad_length=0)
    r_c2 = mx.detect(sst, time=dates, max_pad_length=2)
    np.testing.assert_allclose(r_c0.clim.values, r_c2.clim.values, equal_nan=True)


def test_min_valid_fraction_sea_ice_guard():
    dates = pd.date_range("2000-01-01", "2019-12-31", freq="D")
    sst = np.full(dates.size, 2.0, dtype=np.float64)
    # Simulate winter sea-ice: Jan-Feb missing in 16 out of 20 years (only 20% valid)
    winter_ice = (dates.month <= 2) & (dates.year >= 2004)
    sst[winter_ice] = np.nan

    clim_guarded = mx.compute_climatology(sst, time=dates, min_valid_fraction=0.5)
    # Deep winter (DOY 15) should be NaN under 50% requirement, summer (DOY 200) finite
    assert np.isnan(clim_guarded["seas"].values[14])
    assert np.isfinite(clim_guarded["seas"].values[199])


def test_lower_bound_policies_and_truncated_flags():
    dates = pd.date_range("2010-01-01", "2010-03-31", freq="D")
    sst = np.full(dates.size, -1.5, dtype=np.float64)
    # Event touching start of record (truncated_start=True)
    sst[0:8] = -1.82
    # Event touching end of record (truncated_end=True)
    sst[-7:] = -1.85

    base = mx.FixedThreshold(threshold_low=-1.79, climatology=-1.79)  # delta = 0.0 -> div-zero stress

    r_flag = mx.detect(sst, time=dates, event="mcs", baseline=base, lower_bound=-1.8, bound_policy="flag")
    df_flag = r_flag.events.to_pandas()
    assert len(df_flag) == 2
    assert bool(df_flag.iloc[0]["truncated_start"]) is True
    assert bool(df_flag.iloc[0]["truncated_end"]) is False
    assert bool(df_flag.iloc[1]["truncated_start"]) is False
    assert bool(df_flag.iloc[1]["truncated_end"]) is True
    assert df_flag["near_lower_bound"].all()
    assert (df_flag["category_max"] == 1).all()  # safely guarded against Inf/NaN

    r_mask = mx.detect(sst, time=dates, event="mcs", baseline=base, lower_bound=-1.8, bound_policy="mask")
    assert len(r_mask.events) == 2  # -1.79 > -1.8, still active

    base_frozen = mx.FixedThreshold(threshold_low=-1.80, climatology=-1.80)
    r_masked_out = mx.detect(
        sst, time=dates, event="mcs", baseline=base_frozen, lower_bound=-1.8, bound_policy="mask"
    )
    assert len(r_masked_out.events) == 0


def test_4d_depth_grid_matches_independent_surface_layers_and_csr_lookup():
    rng = np.random.default_rng(99)
    dates = pd.date_range("2000-01-01", "2009-12-31", freq="D")
    nt = dates.size
    depths = np.array([5.0, 50.0, 200.0])
    lats = np.array([-30.0, -29.0])
    lons = np.array([150.0, 151.0, 152.0])

    doy = dates.dayofyear.to_numpy()
    seas = 18.0 + 3.0 * np.sin(2.0 * np.pi * doy / 365.25)
    data = np.empty((nt, depths.size, lats.size, lons.size), dtype=np.float64)
    for k in range(depths.size):
        for i in range(lats.size):
            for j in range(lons.size):
                if (k == 2 and i == 0 and j == 0):
                    # Seafloor land mask at deep layer only!
                    data[:, k, i, j] = np.nan
                    continue
                eps = rng.normal(0.0, 0.5, size=nt)
                ar = np.zeros(nt)
                for t in range(1, nt):
                    ar[t] = 0.8 * ar[t - 1] + eps[t]
                data[:, k, i, j] = seas - 0.03 * depths[k] + ar

    da4 = xr.DataArray(
        data,
        dims=("time", "depth", "lat", "lon"),
        coords={"time": dates, "depth": depths, "lat": lats, "lon": lons},
        name="thetao",
    )

    res4 = mx.detect(da4, event="both", return_event_category_ts=True)

    # Verify seafloor pixel (k=2, i=0, j=0) has 0 events, NaN intensity_ts, CATEGORY_MISSING
    assert len(res4.events.isel(depth=2, lat=0, lon=0)) == 0
    assert np.all(np.isnan(res4.intensity_ts.isel(depth=2, lat=0, lon=0).values))
    assert np.all(res4.daily_category_ts.isel(depth=2, lat=0, lon=0).values == mx.CATEGORY_MISSING)

    # Verify non-event ocean days are 0.0 (not NaN)
    ocean_int = res4.intensity_ts.isel(depth=0, lat=0, lon=0).values
    assert np.all(np.isfinite(ocean_int))
    assert np.any(ocean_int == 0.0)

    # Verify depth layer k=1 matches running surface-only 3D detect on da4.isel(depth=1) identically
    res_layer1 = mx.detect(da4.isel(depth=1, drop=True), event="both")
    df_4d_pt = res4.events.sel(depth=50.0, lat=-29.0, lon=151.0).drop(columns=["pixel_idx", "depth_idx", "depth"])
    df_3d_pt = res_layer1.events.sel(lat=-29.0, lon=151.0).drop(columns=["pixel_idx"])
    pd.testing.assert_frame_equal(df_4d_pt.reset_index(drop=True), df_3d_pt.reset_index(drop=True))

    # Positional indexing mirroring detectc MHWc{k, i, j}
    pd.testing.assert_frame_equal(res4.events[1, 1, 1], res4.events.isel(depth=1, lat=1, lon=1))

    # Instant count_map matches actual per-grid counts
    cmap = res4.events.count_map()
    assert cmap.dims == ("depth", "lat", "lon")
    assert int(cmap.isel(depth=2, lat=0, lon=0)) == 0
    assert int(cmap.isel(depth=1, lat=1, lon=1)) == len(res4.events[1, 1, 1])


def test_matlab_time_last_ndarray_and_pandas_series_inputs():
    dates = pd.date_range("2000-01-01", "2005-12-31", freq="D")
    rng = np.random.default_rng(17)
    arr_3d = 20.0 + rng.normal(0.0, 1.0, size=(3, 4, dates.size))  # MATLAB (lat, lon, time) order!
    res = mx.detect(arr_3d, time=dates, event="high")
    assert res.clim.shape == (3, 4, 366)

    s = pd.Series(arr_3d[0, 0, :], index=dates, name="sst")
    res_s = mx.detect(s, event="high")
    np.testing.assert_allclose(res_s.clim.values, res.clim.values[0, 0, :])


def test_float32_fast_path_and_squeeze_singleton_oisst_layout(tmp_path: Path):
    """Verify OISST-like (time, zlev=1, lat, lon) float32/int16 data uses compact f32 path cleanly."""
    rng = np.random.default_rng(808)
    dates = pd.date_range("2000-01-01", "2009-12-31", freq="D")
    nt = dates.size
    doy = dates.dayofyear.to_numpy()
    seas = (19.0 + 3.5 * np.sin(2.0 * np.pi * doy / 365.25))[:, None, None, None]
    noise = rng.normal(0.0, 0.6, size=(nt, 1, 3, 4))
    for t in range(1, nt):
        noise[t] = 0.8 * noise[t - 1] + 0.5 * noise[t]
    arr_f32 = (seas + noise).astype(np.float32)

    da_f32 = xr.DataArray(
        arr_f32,
        dims=("time", "zlev", "lat", "lon"),
        coords={"time": dates, "zlev": [0.0], "lat": [-30.0, -29.0, -28.0], "lon": [150.0, 151.0, 152.0, 153.0]},
        name="sst",
    )

    r_f32 = mx.detect(
        da_f32,
        event="both",
        squeeze_singleton="zlev",
        working_dtype="auto",
        intensity_dtype="float32",
    )
    r_f64 = mx.detect(
        da_f32.astype(np.float64),
        event="both",
        squeeze_singleton=True,
        working_dtype="float64",
    )

    assert r_f32.metadata["working_dtype"] == "float32"
    assert r_f32.intensity_ts.dtype == np.float32
    assert r_f32.clim.dims == ("lat", "lon", "doy")
    assert r_f64.clim.dims == ("lat", "lon", "doy")
    assert len(r_f32.events) == len(r_f64.events)
    np.testing.assert_allclose(r_f32.clim.values, r_f64.clim.values, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(r_f32.intensity_ts.values, r_f64.intensity_ts.values, rtol=1e-5, atol=1e-5)

    # Also test DetrendedBaseline & MovingBaseline under float32 fast path + streaming
    r_det_f32 = mx.detect(
        da_f32,
        event="both",
        baseline=mx.DetrendedBaseline("linear"),
        squeeze_singleton="zlev",
        intensity_dtype="float32",
        out=tmp_path / "f32_det.nc",
    )
    assert r_det_f32.intensity_ts.dtype == np.float32
    assert len(r_det_f32.events) > 10


def test_b4_rust_ffi_rejects_bad_inputs_with_value_error():
    data = np.ones((2, 10), dtype=np.float64)
    years = np.full(10, 2000, dtype=np.int32)
    bad_doys = np.array([1, 2, 400, 4, 5, 6, 7, 8, 9, 10], dtype=np.uint16)
    zero_doys = np.array([0, 2, 3, 4, 5, 6, 7, 8, 9, 10], dtype=np.uint16)
    in_p = np.ones(10, dtype=np.uint8)

    with pytest.raises(ValueError, match="year_len"):
        _core.FixedPlan(years, np.ones(10, dtype=np.uint16), in_p, 0, 0.9, 0.1, 5, 31, 0.0, "type7", "interp_59_61", "omit")
    with pytest.raises(ValueError, match="out-of-range DOY"):
        _core.FixedPlan(years, bad_doys, in_p, 366, 0.9, 0.1, 5, 31, 0.0, "type7", "interp_59_61", "omit")
    with pytest.raises(ValueError, match="out-of-range DOY"):
        _core.FixedPlan(years, zero_doys, in_p, 366, 0.9, 0.1, 5, 31, 0.0, "type7", "interp_59_61", "omit")

    plan = _core.CurvesPlan("high", 5, 2, 0, None, "flag", True, 1)
    seas = np.zeros((2, 10), dtype=np.float64)
    th = np.ones((2, 10), dtype=np.float64)
    tl = -np.ones((2, 10), dtype=np.float64)
    # Unsorted active_pixel_indices
    with pytest.raises(ValueError, match="strictly increasing"):
        plan.run_curves(data, seas, th, tl, np.array([1, 0], dtype=np.int64), 2)
    # Mismatched shape
    with pytest.raises(ValueError, match="shape"):
        plan.run_curves(data, np.zeros((1, 10), dtype=np.float64), th, tl, np.array([0, 1], dtype=np.int64), 2)


def test_b5_bound_policy_floor_rates_and_mask_gap_and_nan_thresh_var():
    n = 30
    dates = pd.date_range("2000-01-01", periods=n, freq="D")
    seas_da = xr.DataArray(np.full(n, 0.0), dims=("time",), coords={"time": dates})
    th_h_da = xr.DataArray(np.full(n, 10.0), dims=("time",), coords={"time": dates})
    th_l_da = xr.DataArray(np.full(n, -1.0), dims=("time",), coords={"time": dates})

    # Floor policy: raw value -5.0 floored at -1.8 -> peak anomaly is -1.8, onset uses floored prev day
    vals = np.full(n, -0.5, dtype=np.float64)
    vals[5:12] = -5.0
    vals[4] = -0.8  # above th_l (-1.0)
    r_floor = mx.detect(
        vals,
        time=dates,
        event="low",
        baseline=mx.ExternalClimatology(seas=seas_da, thresh_high=th_h_da, thresh_low=th_l_da),
        lower_bound=-1.8,
        bound_policy="floor",
    )
    ev_f = r_floor.events.to_pandas()
    assert ev_f["int_max"].iloc[0] == pytest.approx(-1.8)
    assert ev_f["rate_onset"].iloc[0] == pytest.approx(1.0)

    # Mask policy: gap day where baseline/threshold hits lower_bound is masked out from event mean/cum
    vals_m = np.full(n, 0.0, dtype=np.float64)
    vals_m[5:10] = -1.5
    vals_m[10] = -2.5
    vals_m[11:16] = -1.5
    th_l_mask = th_l_da.copy(deep=True)
    th_l_mask.values[10] = -1.8  # threshold hits lower_bound (-1.8) -> masked gap of length 1
    r_mask = mx.detect(
        vals_m,
        time=dates,
        event="low",
        baseline=mx.ExternalClimatology(seas=seas_da, thresh_high=th_h_da, thresh_low=th_l_mask),
        lower_bound=-1.8,
        bound_policy="mask",
    )
    ev_m = r_mask.events.to_pandas()
    assert ev_m["duration"].iloc[0] == 11
    assert ev_m["int_mean"].iloc[0] == pytest.approx(-1.5)  # masked day 10 (-2.5) excluded!

    # NaN threshold on a gap day inside merged event must NOT poison int_var
    vals_v = np.full(n, 20.0, dtype=np.float64)
    vals_v[5:10] = 25.0
    vals_v[10] = 21.0
    vals_v[11:16] = 25.0
    seas_v = xr.DataArray(np.full(n, 20.0), dims=("time",), coords={"time": dates})
    th_hv = xr.DataArray(np.full(n, 22.0), dims=("time",), coords={"time": dates})
    th_hv.values[10] = np.nan
    r_v = mx.detect(
        vals_v,
        time=dates,
        event="high",
        baseline=mx.ExternalClimatology(seas=seas_v, thresh_high=th_hv),
    )
    ev_v = r_v.events.to_pandas()
    assert np.isfinite(ev_v["int_var"].iloc[0])
    assert ev_v["int_var"].iloc[0] == pytest.approx(0.0)


def test_i4_cf_packed_int16_auto_float32(tmp_path: Path):
    da = _make_grid_da()
    nc_in = tmp_path / "packed_int16.nc"
    da.to_dataset(name="sst").to_netcdf(
        nc_in,
        encoding={"sst": {"dtype": "int16", "scale_factor": 0.01, "add_offset": 20.0, "_FillValue": -32768}},
    )
    r = mx.detect(nc_in, var="sst", baseline=("2000-01-01", "2002-12-31"), working_dtype="auto")
    assert r.metadata["working_dtype"] == "float32"


def test_i5_i6_i7_param_validation_event_both_bool_attr_and_1d_trend_0d(tmp_path: Path):
    da = _make_grid_da()
    # I5: invalid min_valid_fraction
    with pytest.raises(ValueError, match="min_valid_fraction"):
        mx.detect(da, min_valid_fraction=50.0)

    # I5: event="both" colliding High/Low events must not let Low gap clobber High peak category
    n = 20
    t20 = pd.date_range("2000-01-01", periods=n, freq="D")
    vals = np.full(n, 20.0)
    vals[3:5] = 25.0   # High part 1 (days 3-4)
    vals[5:7] = 15.0   # Low part 1 / High 2-day gap (days 5-6)
    vals[7:9] = 25.0   # High part 2 / Low 2-day gap (days 7-8)
    vals[9:11] = 15.0  # Low part 2 (days 9-10)
    res_b = mx.detect(
        vals,
        time=t20,
        event="both",
        baseline=mx.FixedThreshold(threshold_high=22.0, threshold_low=18.0, climatology=20.0),
        min_duration=2,
        max_gap=2,
        return_event_category_ts=True,
    )
    assert len(res_b.events) == 2
    assert int(res_b.event_category_ts.values[7]) > 0  # High exceed day NOT clobbered by Low gap
    assert int(res_b.daily_category_ts.values[7]) > 0

    # I5: pixel valid in clim period, all-NaN in detect_period still gets valid clim
    da_c = _make_grid_da()
    det_mask = da_c.coords["time"] >= pd.Timestamp("2003-01-01")
    da_c.values[det_mask, 0, 0] = np.nan
    r_c = mx.detect(da_c, baseline=("2000-01-01", "2002-12-31"), detect_period=("2003-01-01", "2004-12-31"))
    assert np.all(np.isfinite(r_c.clim.isel(lat=0, lon=0).values))

    # I6: bool attr in NetCDF writer
    nc_b = tmp_path / "bool_attr.nc"
    w_b = open_file_writer(nc_b, "netcdf", OutputSpec((), (), {}, write_events=False, attrs={"flag_bool": True}))
    w_b.finalize(None, None)

    # I7: 1D DetrendedBaseline trend is 0D scalar across all grid formats
    da1 = da.isel(lat=0, lon=0)
    r_mem = mx.detect(da1, baseline=mx.DetrendedBaseline(method="quadratic"))
    assert r_mem.trend["slope_per_step"].dims == ()
    for ext, kw in [
        (".nc", {}),
        (".mat", {"mat_layout": "v73"}),
        (".mat", {"mat_layout": "detectc"}),
        (".zarr", {}),
        (".npz", {}),
    ]:
        p = tmp_path / f"trend1d_{kw.get('mat_layout', ext.lstrip('.'))}{ext}"
        with mx.detect(da1, baseline=mx.DetrendedBaseline(method="quadratic"), out=p, **kw) as rd:
            assert rd.trend["slope_per_step"].dims == ()
            np.testing.assert_allclose(rd.trend["slope_per_step"].values, r_mem.trend["slope_per_step"].values)


def test_r2_skewed_delta_floor_seas_and_mask_grids():
    n = 30
    dates = pd.date_range("2000-01-01", periods=n, freq="D")

    # Skewed low extreme: seas=32.67 < thresh_low=35.0 (delta > 0 for low event!)
    vals = np.full(n, 35.0)
    vals[5:12] = 5.0
    res_skew = mx.detect(
        vals,
        time=dates,
        event="low",
        baseline=mx.FixedThreshold(threshold_low=35.0, climatology=32.67),
        return_event_category_ts=True,
    )
    ev_sk = res_skew.events.to_pandas()
    assert int(ev_sk["category_max"].iloc[0]) == 1
    assert ev_sk["p_moderate"].iloc[0] == pytest.approx(1.0)
    assert int(res_skew.daily_category_ts.values[6]) == -1

    # BoundPolicy::Floor floors seas too: seas=-1.85, val=-1.90, lb=-1.80 -> floored anom=0.0 (never positive!)
    vals_f = np.full(n, -1.5)
    vals_f[5:12] = -1.90
    res_fl = mx.detect(
        vals_f,
        time=dates,
        event="low",
        baseline=mx.FixedThreshold(threshold_low=-1.75, climatology=-1.85),
        lower_bound=-1.80,
        bound_policy="floor",
    )
    assert res_fl.events.to_pandas()["int_max"].iloc[0] <= 0.0

    # BoundPolicy::Mask sets masked days to NaN / CATEGORY_MISSING (-128)
    th_l = xr.DataArray(np.full(n, -1.0), dims=("time",), coords={"time": dates})
    th_l.values[0:3] = -1.80  # masked
    res_m = mx.detect(
        np.full(n, -0.5),
        time=dates,
        event="low",
        baseline=mx.ExternalClimatology(
            seas=xr.DataArray(np.full(n, 0.0), dims=("time",), coords={"time": dates}),
            thresh_low=th_l,
        ),
        lower_bound=-1.80,
        bound_policy="mask",
        return_event_category_ts=True,
    )
    assert np.isnan(res_m.intensity_ts.values[0])
    assert int(res_m.daily_category_ts.values[0]) == mx.CATEGORY_MISSING
    assert int(res_m.daily_category_ts.values[10]) == 0


def test_r3_mask_high_both_zarr_pydate_fit_period_and_0d_input(tmp_path: Path):
    import datetime as dt

    # I1: BoundPolicy::Mask must NOT mask grid non-event days when event="high" or "both"
    n = 20
    t20 = pd.date_range("2000-01-01", periods=n, freq="D")
    vals = np.full(n, -1.60)
    vals[5:12] = -1.00
    for mode in ("high", "both"):
        res = mx.detect(
            vals,
            time=t20,
            event=mode,
            baseline=mx.FixedThreshold(threshold_high=-1.40, threshold_low=-1.80, climatology=-1.80),
            lower_bound=-1.80,
            bound_policy="mask",
            return_event_category_ts=True,
        )
        assert len(res.events) == 1
        assert float(res.intensity_ts.values[0]) == 0.0
        assert int(res.daily_category_ts.values[0]) == 0

    # I2: Python datetime.date time axis writes cleanly to .zarr
    py_dates = np.array([dt.date(2000, 1, 1) + dt.timedelta(days=i) for i in range(400)], dtype=object)
    v = np.full(400, 20.0)
    v[50:60] = 26.0
    zp = tmp_path / "pydate.zarr"
    with mx.detect(v, time=py_dates, baseline=mx.FixedThreshold(threshold_high=23.0, climatology=20.0), out=zp) as rz:
        assert len(rz.events) == 1

    # Nits: empty fit_period raises ValueError, 0D array raises ValueError, 5-digit np.datetime64 bound works
    da = _make_grid_da()
    with pytest.raises(ValueError, match="fit_period"):
        mx.detect(da, baseline=mx.DetrendedBaseline(fit_period=("1950-01-01", "1955-12-31")))
    with pytest.raises(ValueError, match="fit_period"):
        mx.compute_climatology(da, baseline=mx.DetrendedBaseline(fit_period=("1950-01-01", "1955-12-31")))
    with pytest.raises(ValueError, match="0D scalar"):
        mx.detect(np.array(20.0), time=pd.date_range("2000-01-01", periods=1))

    assert date_to_ymd_key(np.datetime64("10000-01-13"), is_end=False) == 100000113


def test_r4_post_refactor_review_regressions(tmp_path: Path):
    import cftime

    from marine_extremes.calendar import cf_days_to_time

    # B1: FixedPlan det_doys=None with invalid det_slice raises ValueError (never PanicException)
    years = np.full(10, 2000, dtype=np.int32)
    doys = np.arange(1, 11, dtype=np.uint16)
    in_p = np.ones(10, dtype=np.uint8)
    with pytest.raises(ValueError, match="det_slice"):
        _core.FixedPlan(
            years, doys, in_p, 366, 0.9, 0.1, 5, 31, 0.0, "type7", "interp_59_61", "omit",
            det_doys=None, detrend_order="linear", fit_mask=in_p,
            clim_slice_start=0, clim_slice_stop=10, det_slice_start=5, det_slice_stop=20,
        )
    with pytest.raises(ValueError, match="det_slice"):
        _core.FixedPlan(
            years, doys, in_p, 366, 0.9, 0.1, 5, 31, 0.0, "type7", "interp_59_61", "omit",
            det_doys=None, detrend_order="linear", fit_mask=in_p,
            clim_slice_start=0, clim_slice_stop=10, det_slice_start=0, det_slice_stop=5,
        )

    # B2: Fortran-contiguous 2D arrays rejected at PyO3 boundary (no silent row/col corruption)
    c_arr = np.vstack([np.full(10, 10.0), np.full(10, 50.0)])
    f_arr = np.asfortranarray(c_arr)
    fp = _core.FixedPlan(years, doys, in_p, 366, 0.9, 0.1, 5, 31, 0.0, "type7", "interp_59_61", "omit")
    with pytest.raises(ValueError, match="C-contiguous"):
        fp.compute_climatology(f_arr)
    cp = _core.CurvesPlan("high", 5, 2, 0, None, "flag", True, 1)
    with pytest.raises(ValueError, match="C-contiguous"):
        cp.run_curves(f_arr, np.zeros((2, 10)), np.ones((2, 10)), -np.ones((2, 10)), np.array([0, 1], dtype=np.int64), 2)
    with pytest.raises(ValueError, match="C-contiguous"):
        cp.run_curves(c_arr, np.asfortranarray(np.zeros((2, 10))), np.ones((2, 10)), -np.ones((2, 10)), np.array([0, 1], dtype=np.int64), 2)

    # B3: Failed _PreparedFixed with external clim_data file does not leak file descriptors
    da = _make_grid_da(shape=(2, 2))
    ext_nc = tmp_path / "ext_clim.nc"
    da.to_dataset(name="sst").to_netcdf(ext_nc)
    if os.path.isdir("/proc/self/fd"):
        before_fd = len(os.listdir("/proc/self/fd"))
        caught_excs = []
        for _ in range(10):
            try:
                mx.detect(da, baseline=mx.FixedBaseline("1900-01-01", "1905-12-31", clim_data=ext_nc, clim_var="sst"))
            except ValueError as exc:
                caught_excs.append(exc)
        after_fd = len(os.listdir("/proc/self/fd"))
        assert len(caught_excs) == 10
        assert after_fd - before_fd <= 2

    # B4: ExternalClimatology year_doy aligns each array by its own year coordinate labels & rejects empty year
    dates3 = pd.date_range("2000-01-01", "2002-12-31", freq="D")
    v3 = np.full((dates3.size, 1, 1), 20.0)
    v3[50:60, 0, 0] = 25.0  # year 2000 anomaly
    da3 = xr.DataArray(v3, dims=("time", "lat", "lon"), coords={"time": dates3, "lat": [0.0], "lon": [0.0]})
    doys_366 = np.arange(1, 367, dtype=np.int32)
    seas_fwd = xr.DataArray(np.full((1, 1, 3, 366), 20.0), dims=("lat", "lon", "year", "doy"), coords={"lat": [0.0], "lon": [0.0], "year": [2000, 2001, 2002], "doy": doys_366})
    hi_rev = xr.DataArray(np.full((1, 1, 3, 366), 30.0), dims=("lat", "lon", "year", "doy"), coords={"lat": [0.0], "lon": [0.0], "year": [2002, 2001, 2000], "doy": doys_366})
    hi_rev.loc[dict(year=2000)] = 23.0  # year 2000 threshold is 23.0 at index 2 (reversed!)
    r_rev = mx.detect(da3, baseline=mx.ExternalClimatology(seas=seas_fwd, thresh_high=hi_rev))
    assert len(r_rev.events) == 1
    empty_yd = xr.DataArray(np.empty((1, 1, 0, 366)), dims=("lat", "lon", "year", "doy"), coords={"lat": [0.0], "lon": [0.0], "year": np.array([], dtype=np.int32), "doy": doys_366})
    with pytest.raises(ValueError, match="cannot be empty"):
        mx.detect(da3, baseline=mx.ExternalClimatology(seas=empty_yd, thresh_high=empty_yd))

    # I1: cf_days_to_time respects non-1970 units and pre-1582 standard/gregorian Julian dates
    t_1900 = cf_days_to_time(np.array([0.0, 1.0]), "days since 1900-01-01 00:00:00", "proleptic_gregorian")
    assert (t_1900[0].year, t_1900[0].month, t_1900[0].day) == (1900, 1, 1)
    t_1500 = np.array([cftime.DatetimeGregorian(1500, 2, 27) + __import__("datetime").timedelta(days=i) for i in range(15)], dtype=object)
    v_1500 = np.full(15, 20.0)
    v_1500[1:8] = 26.0
    mat_1500 = tmp_path / "g1500.mat"
    with mx.detect(v_1500, time=t_1500, baseline=mx.FixedThreshold(threshold_high=23.0, climatology=20.0), out=mat_1500) as r_1500:
        t_out = r_1500.intensity_ts.coords["time"].values
        assert (t_out[2].year, t_out[2].month, t_out[2].day) == (1500, 2, 29)

    # I2: cftime array with np.float32("nan") raises clean ValueError; bool date bound rejected
    t_bad = np.array([cftime.DatetimeNoLeap(2000, 1, 1), np.float32("nan")], dtype=object)
    with pytest.raises(ValueError, match="missing/NaT"):
        mx.detect(np.ones(2), time=t_bad, baseline=mx.FixedThreshold(threshold_high=2.0))
    with pytest.raises(TypeError, match="bool"):
        date_to_ymd_key(True)

    # I3: huge window_years in MovingBaseline(boundary="shrink") must not wrap negative
    c_huge = mx.compute_climatology(
        da.isel(lat=0, lon=0),
        baseline=mx.MovingBaseline(window_years=(1 << 31) + 10, center=True, boundary="shrink"),
        smooth_width=1,
        window_half_width=0,
    )
    assert np.all(np.isfinite(c_huge["seas"].values))

    # I4: CSV reopen keeps uniform string date dtype across date_start/peak/end on julian 1900-02-29
    t_jul = np.array([cftime.DatetimeJulian(1900, 2, 25) + __import__("datetime").timedelta(days=i) for i in range(15)], dtype=object)
    v_jul = np.full(15, 20.0)
    v_jul[1:9] = 26.0
    v_jul[4] = 30.0  # peak on 1900-02-29
    csv_jul = tmp_path / "jul1900.csv"
    mx.detect(v_jul, time=t_jul, baseline=mx.FixedThreshold(threshold_high=23.0, climatology=20.0), out=csv_jul)
    df_jul = mx.EventCatalog.open(csv_jul).to_pandas()
    assert df_jul["date_start"].dtype == df_jul["date_peak"].dtype == df_jul["date_end"].dtype
    assert pd.api.types.is_string_dtype(df_jul["date_start"].dtype)

    # I5: DetectResult.save() handles user-transposed grid DataArrays cleanly
    r_tr = mx.detect(da, baseline=("2000-01-01", "2002-12-31"))
    r_tr.clim = r_tr.clim.transpose("doy", "lon", "lat")
    nc_tr = tmp_path / "transposed_save.nc"
    r_tr.save(nc_tr)
    with mx.open(nc_tr) as r_tr_open:
        np.testing.assert_allclose(r_tr_open.clim.values, r_tr.clim.transpose("lat", "lon", "doy").values, equal_nan=True)

    # I6 & Nit1 & Nit3: pure-land eager shape validation, finite lower_bound, 0-length spatial MAT save
    da_land = da * np.nan
    with pytest.raises(ValueError, match="does not match spatial_shape"):
        mx.detect(da_land, baseline=mx.FixedThreshold(threshold_high=np.ones((9, 9))))
    with pytest.raises(ValueError, match="does not match data spatial_shape"):
        mx.detect(da_land, baseline=mx.ExternalClimatology(seas=np.ones((9, 9, 366)), thresh_high=np.ones((9, 9, 366))))
    with pytest.raises(ValueError, match="lower_bound must be finite"):
        mx.detect(da, lower_bound=float("nan"))
    da_zero = xr.DataArray(np.empty((10, 0, 2)), dims=("time", "lat", "lon"), coords={"time": pd.date_range("2000-01-01", periods=10), "lat": [], "lon": [0.0, 1.0]})
    with mx.detect(da_zero, baseline=mx.FixedThreshold(threshold_high=23.0), out=tmp_path / "zero_sp.mat") as r_zsp:
        assert len(r_zsp.events) == 0


def test_p0_to_p2_optimizations_clim_dtype_preload_summary_and_netcdf_schema(tmp_path: Path) -> None:
    import h5py

    from marine_extremes import mcp_server

    # 1. MovingBaseline & FixedBaseline with clim_dtype="float32" across mem/.nc/.mat/.zarr + h5py grid_offset removal check
    dates = pd.date_range("2000-01-01", "2002-12-31", freq="D")
    rng = np.random.default_rng(7)
    sst = 20.0 + 2.5 * np.sin(2 * np.pi * np.arange(len(dates)) / 365.25)[:, None, None] + rng.normal(0, 0.7, (len(dates), 4, 4))
    sst[40:50, :2, :2] += 4.0
    sst[:, 3, 3] = np.nan  # land pixel
    da = xr.DataArray(
        sst.astype(np.float32),
        dims=("time", "lat", "lon"),
        coords={"time": dates, "lat": np.arange(4, dtype=np.float64), "lon": np.arange(4, dtype=np.float64)},
        name="sst",
    )

    r_mem = mx.detect(da, event="both", baseline=mx.MovingBaseline(window_years=2, center=True, boundary="clamp"), clim_dtype="float32", intensity_dtype="float32")
    assert r_mem.clim.dtype == np.dtype(np.float32)
    assert r_mem.thresh_high.dtype == np.dtype(np.float32)
    assert r_mem.thresh_low.dtype == np.dtype(np.float32)
    assert r_mem.metadata["clim_dtype"] == "float32"

    for ext in ("mov32.nc", "mov32.mat", "mov32.zarr"):
        p = tmp_path / ext
        with mx.detect(da, event="both", baseline=mx.MovingBaseline(window_years=2, center=True, boundary="clamp"), clim_dtype="float32", intensity_dtype="float32", out=p) as res:
            assert res.clim.dtype == np.dtype(np.float32)
            assert res.thresh_high.dtype == np.dtype(np.float32)
            assert res.thresh_low.dtype == np.dtype(np.float32)

    nc_p = tmp_path / "mov32.nc"
    with h5py.File(nc_p, "r") as hf:
        assert "grid_offset" not in hf["events"]
        assert "grid_offsets" in hf["events"]
        assert hf["events"]["grid_offsets"].dtype == np.dtype(np.int64)

    # 2. Preload fast path on NetCDF file matches out-of-core tile execution cleanly
    src_nc = tmp_path / "src_grid.nc"
    xr.Dataset({"sst": da}).to_netcdf(src_nc)
    nc_pre = tmp_path / "preloaded.nc"
    nc_tile = tmp_path / "tiled.nc"
    with mx.detect(src_nc, baseline=mx.MovingBaseline(window_years=2, center=True, boundary="clamp"), clim_dtype="float32", memory_limit="1MB", out=nc_pre) as r_pre:
        with mx.detect(da, baseline=mx.MovingBaseline(window_years=2, center=True, boundary="clamp"), clim_dtype="float32", memory_limit="200KB", out=nc_tile) as r_tile:
            assert len(r_pre.events) == len(r_tile.events)
            np.testing.assert_allclose(r_pre.clim.values, r_tile.clim.values, equal_nan=True)

    # 3. EventCatalog.summary() and DetectResult.summary() match mcp_server.summarize_result()
    s_cat = r_mem.events.summary()
    s_res = r_mem.summary()
    with mx.open(nc_p) as r_nc:
        s_nc = r_nc.summary()
        s_mcp = mcp_server.summarize_result(str(nc_p))
        assert s_nc["n_events"] == s_mcp["n_events"]
        assert s_nc["by_event_type"] == s_mcp["by_event_type"]
        assert s_nc["by_category_max"] == s_mcp["by_category_max"]
        assert s_nc["by_start_year"] == s_mcp["by_start_year"]
        assert s_nc["spatial_counts"] == s_mcp["spatial_counts"]
    assert s_res["n_events"] == s_cat["n_events"] == len(r_mem.events)


def test_split_intensity_high_low_ts_and_cf_metadata_across_formats(tmp_path: Path) -> None:
    import netCDF4 as nc4

    dates = pd.date_range("2000-01-01", periods=30, freq="D")
    vals = np.zeros((30, 1, 1), dtype=np.float64)
    vals[2:9, 0, 0] = 3.0    # MHW / high
    vals[14:21, 0, 0] = -2.5  # MCS / low
    da = xr.DataArray(
        vals,
        dims=("time", "lat", "lon"),
        coords={"time": dates, "lat": [0.0], "lon": [0.0]},
        name="sst",
        attrs={"units": "degC"},
    )
    th = mx.FixedThreshold(threshold_high=1.0, threshold_low=-1.0, climatology=0.0)

    # 1. event="both" populates intensity_ts, intensity_high_ts (>=0), and intensity_low_ts (<=0)
    r_both = mx.detect(da, event="both", baseline=th)
    assert r_both.intensity_high_ts is not None and r_both.intensity_low_ts is not None
    assert r_both.intensity_high_ts.attrs["units"] == "degC"
    assert "value - clim" in r_both.intensity_low_ts.attrs["long_name"]
    assert r_both.daily_category_ts.attrs["missing_value_code"] == mx.CATEGORY_MISSING
    np.testing.assert_allclose(r_both.intensity_high_ts.values[0, 0, 5], 3.0)
    assert r_both.intensity_high_ts.values[0, 0, 16] == 0.0
    np.testing.assert_allclose(r_both.intensity_low_ts.values[0, 0, 16], -2.5)
    assert r_both.intensity_low_ts.values[0, 0, 5] == 0.0

    # 2. Single-direction modes share without populating opposite direction
    r_hi = mx.detect(da, event="high", baseline=th)
    assert r_hi.intensity_high_ts is not None and r_hi.intensity_low_ts is None
    np.testing.assert_allclose(r_hi.intensity_high_ts.values, r_hi.intensity_ts.values, equal_nan=True)

    r_lo = mx.detect(da, event="low", baseline=th)
    assert r_lo.intensity_low_ts is not None and r_lo.intensity_high_ts is None
    np.testing.assert_allclose(r_lo.intensity_low_ts.values, r_lo.intensity_ts.values, equal_nan=True)

    # 3. Persistence round-trip + CF metadata across .nc, .zarr, .mat (v73), .mat (detectc), .npz
    for ext, kw in (
        ("split.nc", {}),
        ("split.zarr", {}),
        ("split_v73.mat", {"mat_layout": "v73"}),
        ("split_det.mat", {"mat_layout": "detectc"}),
        ("split.npz", {}),
    ):
        p = tmp_path / ext
        with mx.detect(da, event="both", baseline=th, out=p, **kw) as res:
            assert res.intensity_high_ts is not None and res.intensity_low_ts is not None
            assert res.daily_category_ts is not None and res.daily_category_ts.dtype == np.dtype(np.int8)
            np.testing.assert_allclose(res.intensity_high_ts.values, r_both.intensity_high_ts.values, equal_nan=True)
            np.testing.assert_allclose(res.intensity_low_ts.values, r_both.intensity_low_ts.values, equal_nan=True)
            assert res.intensity_high_ts.attrs["units"] == "degC"
            assert "long_name" in res.intensity_low_ts.attrs

    ds_mem = r_both.to_dataset()
    assert ds_mem["intensity_high_ts"].attrs["units"] == "degC"
    assert "long_name" in ds_mem["intensity_low_ts"].attrs
    saved_copy = tmp_path / "saved_copy.nc"
    r_both.save(saved_copy)
    with mx.open(saved_copy) as r_saved:
        assert r_saved.intensity_high_ts is not None and r_saved.intensity_low_ts is not None
        assert r_saved.intensity_high_ts.attrs["units"] == "degC"
        assert "long_name" in r_saved.intensity_low_ts.attrs

    from marine_extremes import mcp_server

    dates_2y = pd.date_range("2000-01-01", "2001-12-31", freq="D")
    vals_2y = np.zeros((len(dates_2y), 1, 1), dtype=np.float64)
    vals_2y[20:30, 0, 0] = 3.0
    vals_2y[80:90, 0, 0] = -2.5
    src_nc = tmp_path / "mcp_split_in.nc"
    xr.Dataset(
        {"sst": (("time", "lat", "lon"), vals_2y, {"units": "degC"})},
        coords={"time": dates_2y, "lat": [0.0], "lon": [0.0]},
    ).to_netcdf(src_nc)
    mcp_out = tmp_path / "mcp_split_out.nc"
    det_mcp = mcp_server.detect_extremes(
        str(src_nc), out=str(mcp_out), baseline_type="fixed",
        event="both", clim_dtype="float32", intensity_dtype="float32",
    )
    assert det_mcp["metadata"]["clim_dtype"] == "float32"
    with mx.open(mcp_out) as r_mcp:
        assert r_mcp.clim is not None and r_mcp.clim.dtype == np.dtype(np.float32)
        assert r_mcp.intensity_high_ts is not None and r_mcp.intensity_low_ts is not None

    # Verify NetCDF preserves int8 without _FillValue while setting CF attrs
    with nc4.Dataset(tmp_path / "split.nc", "r") as ncf:
        assert ncf.variables["daily_category_ts"].dtype == np.dtype("i1")
        assert "_FillValue" not in ncf.variables["daily_category_ts"].ncattrs()
        assert int(ncf.variables["daily_category_ts"].getncattr("missing_value_code")) == mx.CATEGORY_MISSING
        assert ncf.variables["intensity_high_ts"].getncattr("units") == "degC"
        assert "long_name" in ncf.variables["intensity_low_ts"].ncattrs()


def test_zero_probe_runtime_validation_contract(tmp_path: Path) -> None:
    """The no-probe agent workflow relies on these run-time errors/warnings; lock them in."""
    rng = np.random.default_rng(5)
    da = xr.DataArray(
        rng.normal(20, 1, (400, 2, 2)),
        dims=("time", "lat", "lon"),
        coords={"time": pd.date_range("2010-01-01", periods=400)},
        name="sst",
        attrs={"units": "degC"},
    )
    p = tmp_path / "contract.nc"
    da.to_netcdf(p)

    with pytest.raises(KeyError, match=r"Available: \['sst'\]"):
        mx.detect(p, var="banana")
    with pytest.raises(ValueError, match="Detection period selected zero time steps"):
        mx.detect(p, var="sst", baseline=("2010-01-01", "2010-12-31"), detect_period=("2020-01-01", "2020-12-31"))
    with pytest.raises(ValueError, match="Climatology period selected zero time steps"):
        mx.detect(p, var="sst", baseline=("1982-01-01", "2009-12-31"))
    with pytest.warns(UserWarning, match="Kelvin"):
        r = mx.detect(p, var="sst", baseline=("2010-01-01", "2010-12-31"), lower_bound=271.35)
        r.close()
    r_partial = mx.detect(p, var="sst", baseline=("1982-01-01", "2011-12-31"))
    r_partial.close()


def test_five_scientific_and_production_guardrails(tmp_path: Path):
    import cftime

    from marine_extremes.config import run_from_config

    # 1. event="both" + compat="m_mhw": flat -1.8 triggers neither, melt-year warm event still detected,
    #    crossed external thresholds suppress exceedance + warn, crossed scalar FixedThreshold raises.
    t = pd.date_range("2000-01-01", "2004-12-31", freq="D")
    vals = np.full(t.size, -1.8, dtype=np.float64)
    vals[-15:-5] = -1.0  # warm melt-year excursion
    res_eq = mx.detect(vals, time=t, event="both", baseline=("2000-01-01", "2003-12-31"), compat="m_mhw")
    df_eq = res_eq.events.to_pandas()
    assert len(df_eq) == 1 and df_eq["event_type"].iloc[0] == "high"
    assert res_eq.metadata.get("degenerate_threshold_steps", 0) > 0
    assert np.all(np.isfinite(res_eq.thresh_high.values))

    ext_cross = mx.ExternalClimatology(
        seas=np.zeros(366, dtype=np.float64),
        thresh_high=np.full(366, -1.0, dtype=np.float64),
        thresh_low=np.full(366, 1.0, dtype=np.float64),
    )
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always", UserWarning)
        res_cross = mx.detect(np.zeros(t.size), time=t, event="both", baseline=ext_cross)
    assert len(res_cross.events) == 0
    assert res_cross.metadata.get("crossed_threshold_steps") == t.size
    assert any("thresh_high < thresh_low" in str(w.message) for w in rec)

    with pytest.raises(ValueError, match="threshold_high >= threshold_low"):
        mx.detect(vals, time=t, event="both", baseline=mx.FixedThreshold(threshold_high=10.0, threshold_low=20.0))

    # 2. Missing calendar day / month rejected across Gregorian, 360_day, noleap; 1582 standard transition allowed.
    t_gap = np.delete(t.to_numpy(), 100)
    with pytest.raises(ValueError, match="missing calendar day"):
        mx.detect(np.zeros(t_gap.size), time=t_gap)

    t_mon_gap = pd.date_range("2000-01-01", periods=24, freq="MS").delete(5)
    with pytest.raises(ValueError, match="missing calendar month"):
        mx.detect(np.zeros(t_mon_gap.size), time=t_mon_gap, freq="monthly")

    t360_gap = xr.date_range("2000-01-01", periods=30, freq="D", calendar="360_day", use_cftime=True).delete(10)
    with pytest.raises(ValueError, match="missing calendar day"):
        mx.detect(np.zeros(len(t360_gap)), time=t360_gap, calendar="360_day")

    # Standard/Gregorian calendar skips 1582-10-05..14 by definition (1582-10-04 -> 1582-10-15 is 1 day).
    t1582 = np.array([
        cftime.DatetimeGregorian(1582, 10, 3),
        cftime.DatetimeGregorian(1582, 10, 4),
        cftime.DatetimeGregorian(1582, 10, 15),
        cftime.DatetimeGregorian(1582, 10, 16),
    ], dtype=object)
    res_1582 = mx.detect(np.zeros(4), time=t1582, baseline=mx.FixedThreshold(threshold_high=1.0), min_duration=1)
    assert len(res_1582.events) == 0

    # 3. DetrendedBaseline FWL deseasonalize removes seasonal/sea-ice sampling bias on partial years.
    t_part = pd.date_range("2000-01-01", "2005-06-30", freq="D")
    idx_f = np.arange(t_part.size, dtype=np.float64)
    true_slope = 0.002
    y_part = 10.0 + 8.0 * np.sin(2.0 * np.pi * idx_f / 365.25) + true_slope * idx_f
    y_ice = y_part.copy()
    y_ice[(t_part.year <= 2002) & (t_part.month.isin([1, 2, 3]))] = np.nan
    r_fwl = mx.detect(y_ice, time=t_part, baseline=mx.DetrendedBaseline("linear"))
    r_raw = mx.detect(y_ice, time=t_part, baseline=mx.DetrendedBaseline("linear", deseasonalize=False))
    slope_fwl = float(r_fwl.trend["slope_per_step"].values)
    slope_raw = float(r_raw.trend["slope_per_step"].values)
    assert abs(slope_fwl - true_slope) < 5e-5
    assert abs(slope_raw - true_slope) > 5e-4

    # 4a. min_valid_count + compute_climatology(return_valid_count=True)
    y_sparse = y_part.copy()
    y_sparse[t_part.month == 1] = np.nan
    y_sparse[(t_part.year == 2000) & (t_part.month == 1) & (t_part.day == 15)] = 10.0  # only 1 valid sample in Jan 15 pool
    clim_ds = mx.compute_climatology(
        y_sparse, time=t_part, min_valid_count=30, return_valid_count=True
    )
    assert "n_valid" in clim_ds
    assert int(clim_ds["n_valid"].sel(doy=15).values) == 1
    assert np.isnan(clim_ds["seas"].sel(doy=15).values)
    assert int(clim_ds["n_valid"].sel(doy=200).values) >= 50
    assert np.isfinite(clim_ds["seas"].sel(doy=200).values)

    clim_mov = mx.compute_climatology(
        y_sparse, time=t_part, baseline=mx.MovingBaseline(window_years=3), min_valid_count=20, return_valid_count=True
    )
    assert "n_valid" in clim_mov and clim_mov["n_valid"].dims == ("year", "doy")

    # 4b. build_mask aux_inclusive, aux_exclude_value, & aux_na_value
    sic = np.array([0.0, 0.14, 0.15, 0.20, np.nan])
    assert np.array_equal(
        mx.build_mask(aux=sic, aux_max=0.15, aux_inclusive=False, aux_nan_as_valid=True),
        np.array([True, True, False, False, True]),
    )
    assert np.array_equal(
        mx.build_mask(aux=sic, aux_min=0.0, aux_max=0.15, aux_inclusive="left", aux_nan_as_valid=False),
        np.array([True, True, False, False, False]),
    )
    qc = np.array([3.0, 4.0, 5.0, 255.0, np.nan])
    assert np.array_equal(
        mx.build_mask(aux=qc, aux_min=4.0, aux_exclude_value=255.0, aux_nan_as_valid=False),
        np.array([False, True, True, False, False]),
    )
    # Raw uint8 sea-ice concentration (0..100, 255=no-data/unobserved treated like NaN)
    sic_u8 = np.array([0, 14, 15, 80, 255], dtype=np.uint8)
    assert np.array_equal(
        mx.build_mask(aux=sic_u8, aux_max=15, aux_inclusive="left", aux_na_value=255, aux_nan_as_valid=True),
        np.array([True, True, False, False, True]),
    )
    assert np.array_equal(
        mx.build_mask(aux=sic_u8, aux_max=15, aux_inclusive="left", aux_na_value=255, aux_nan_as_valid=False),
        np.array([True, True, False, False, False]),
    )
    # Contrast: aux_exclude_value always forces False even when aux_nan_as_valid=True
    assert np.array_equal(
        mx.build_mask(aux=sic_u8, aux_max=15, aux_inclusive="left", aux_exclude_value=255, aux_nan_as_valid=True),
        np.array([True, True, False, False, False]),
    )
    # aux_na_value inside [aux_min, aux_max] still obeys aux_nan_as_valid rather than passing bounds
    aux_in = np.array([-999.0, 0.0, 10.0, np.nan])
    assert np.array_equal(
        mx.build_mask(aux=aux_in, aux_min=-1000.0, aux_max=100.0, aux_na_value=-999.0, aux_nan_as_valid=False),
        np.array([False, True, True, False]),
    )
    assert np.array_equal(
        mx.build_mask(aux=aux_in, aux_min=-1000.0, aux_max=100.0, aux_na_value=[-999.0, 255.0], aux_nan_as_valid=True),
        np.array([True, True, True, True]),
    )
    # aux_na_value alone with aux_nan_as_valid=False drops NaN + sentinel codes
    assert np.array_equal(
        mx.build_mask(aux=sic_u8, aux_na_value=255, aux_nan_as_valid=False),
        np.array([True, True, True, True, False]),
    )
    # 1D ndarray sentinel input (CF flag_values / missing_value attrs)
    assert np.array_equal(
        mx.build_mask(aux=sic_u8, aux_max=15, aux_inclusive="left", aux_na_value=np.array([254, 255], dtype=np.uint8), aux_nan_as_valid=True),
        np.array([True, True, False, False, True]),
    )
    # Exact int64 / uint64 matching without float64 precision loss or spurious overlap
    u64 = np.array([18446744073709551614, 18446744073709551615, 18446744073709550600, 10], dtype=np.uint64)
    assert np.array_equal(
        mx.build_mask(aux=u64, aux_na_value=18446744073709551614, atol=0.0, aux_nan_as_valid=False),
        np.array([False, True, True, True]),
    )
    i64 = np.array([2**63 - 1, 2**63 - 2, 10], dtype=np.int64)
    assert np.array_equal(
        mx.build_mask(aux=i64, aux_na_value=2**63 - 1, aux_exclude_value=2**63 - 2, atol=0.0, aux_nan_as_valid=True),
        np.array([True, False, True]),
    )
    # float32 defense-in-depth at 2*tol boundary: aux_exclude_value always wins over is_aux_na
    f32_b = np.array([1e-6], dtype=np.float32)
    assert np.array_equal(
        mx.build_mask(aux=f32_b, aux_na_value=0.0, aux_exclude_value=2e-6 + 1e-14, atol=1e-6, aux_nan_as_valid=True),
        np.array([False]),
    )
    # float16 / float32 out-of-range and extreme sentinels emit zero RuntimeWarning; float32(1e20) still matches 1e20
    import warnings as _warnings
    with _warnings.catch_warnings(record=True) as w_rec:
        _warnings.simplefilter("always")
        assert np.array_equal(
            mx.build_mask(aux=np.array([0.0, 1.0, np.nan], dtype=np.float16), aux_max=5.0, aux_na_value=99999.0, aux_nan_as_valid=True),
            np.array([True, True, True]),
        )
        assert np.array_equal(
            mx.build_mask(aux=np.array([-3e38, 0.0, 3e38], dtype=np.float32), aux_na_value=3e38, aux_nan_as_valid=False),
            np.array([True, True, False]),
        )
        assert np.array_equal(
            mx.build_mask(aux=np.array([1.0, 1e20], dtype=np.float32), aux_exclude_value=1e20, aux_nan_as_valid=True),
            np.array([True, False]),
        )
    assert not [w for w in w_rec if issubclass(w.category, RuntimeWarning)]
    # scope="pixel" + max_excluded_fraction with aux_na_value under True vs False
    px_sic = xr.DataArray(
        np.array([[0, 255], [0, 255], [10, 255], [10, 20]], dtype=np.uint8),
        dims=("time", "loc"),
    )
    assert np.array_equal(
        mx.build_mask(aux=px_sic, aux_max=15, aux_inclusive="left", aux_na_value=255, aux_nan_as_valid=True, scope="pixel", max_excluded_fraction=0.3),
        np.array([True, True]),  # loc 1 has only 1/4=0.25 excluded (the 20), 255 kept as valid
    )
    assert np.array_equal(
        mx.build_mask(aux=px_sic, aux_max=15, aux_inclusive="left", aux_na_value=255, aux_nan_as_valid=False, scope="pixel", max_excluded_fraction=0.3),
        np.array([True, False]),  # loc 1 has 4/4=1.0 excluded
    )
    with pytest.raises(ValueError, match="empty interval"):
        mx.build_mask(aux=sic, aux_min=0.15, aux_max=0.15, aux_inclusive=False, aux_nan_as_valid=True)

    # Config round-trip for new keys (min_valid_count, deseasonalize, aux_inclusive, aux_na_value, aux_exclude_value)
    nc_in = tmp_path / "in.nc"
    ice_u8 = np.full((t_part.size, 2, 2), 10, dtype=np.uint8)
    ice_u8[:, 0, 1] = 255  # no-data code: must stay valid under aux_na_value=255 + aux_nan_as_valid=True
    ice_u8[:, 1, 1] = 20   # ice-covered: must be masked out under aux_max=15
    da_in = xr.Dataset(
        {
            "sst": (("time", "lat", "lon"), np.broadcast_to(y_part[:, None, None], (t_part.size, 2, 2)).copy()),
            "ice": (("time", "lat", "lon"), ice_u8),
        },
        coords={"time": t_part, "lat": [0.0, 1.0], "lon": [10.0, 11.0]},
    )
    da_in.to_netcdf(nc_in)
    cfg_p = tmp_path / "cfg.yaml"
    cfg_p.write_text(
        f"data: {nc_in}\nvar: sst\nout: {tmp_path / 'out.nc'}\nmin_valid_count: 10\n"
        "baseline:\n  kind: detrended\n  method: linear\n  deseasonalize: true\n"
        "mask:\n  aux: ice\n  aux_max: 15\n  aux_inclusive: left\n  aux_na_value: 255\n  aux_exclude_value: 254\n  aux_nan_as_valid: true\n",
        encoding="utf-8",
    )
    with run_from_config(cfg_p) as r_cfg:
        assert r_cfg.metadata["min_valid_count"] == 10
        assert np.isfinite(r_cfg.clim.isel(lat=0, lon=1)).any()
        assert np.isnan(r_cfg.clim.isel(lat=1, lon=1)).all()

    # 5. _BufferedGridWriter OOM guardrail on mat_detectc and npz
    big_da = xr.DataArray(
        np.zeros((t.size, 4, 4), dtype=np.float32),
        dims=("time", "lat", "lon"),
        coords={"time": t, "lat": np.arange(4.0), "lon": np.arange(4.0)},
    )
    for out_name, kw in (("oom.mat", {"mat_layout": "detectc"}), ("oom.npz", {})):
        with pytest.raises(MemoryError, match="Buffered output format"):
            mx.detect(big_da, out=tmp_path / out_name, memory_limit="100KB", **kw)


def test_review_fixes_streaming_meta_mcp_monthly_fwl_quad_floor_feb29_cftime(tmp_path: Path):
    import cftime

    from marine_extremes.mcp_server import inspect_dataset

    # R1: crossed_threshold_steps / degenerate_threshold_steps persist on disk across streaming formats (.nc, .mat v7.3, .zarr, .parquet)
    t = pd.date_range("2000-01-01", "2000-12-31", freq="D")
    ext_cross = mx.ExternalClimatology(
        seas=np.zeros(366, dtype=np.float64),
        thresh_high=np.full(366, -1.0, dtype=np.float64),
        thresh_low=np.full(366, 1.0, dtype=np.float64),
    )
    for fname, kw in (
        ("diag.nc", {}),
        ("diag_v73.mat", {"mat_layout": "v73"}),
        ("diag.zarr", {}),
        ("diag.parquet", {}),
    ):
        p = tmp_path / fname
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            with mx.detect(np.zeros(t.size), time=t, event="both", baseline=ext_cross, out=p, **kw) as r_w:
                assert r_w.metadata.get("crossed_threshold_steps") == t.size
        with mx.open(p) as r_re:
            assert r_re.metadata.get("crossed_threshold_steps") == t.size

    # R2: mcp_server.inspect_dataset preserves start/end/calendar on monthly and gappy daily datasets
    t_mon = pd.date_range("2000-01-01", periods=24, freq="MS")
    nc_mon = tmp_path / "monthly.nc"
    xr.Dataset({"sst": (("time",), np.zeros(t_mon.size))}, coords={"time": t_mon}).to_netcdf(nc_mon)
    info_mon = inspect_dataset(str(nc_mon))
    assert info_mon["time_range"]["start"] is not None
    assert info_mon["time_range"]["n_steps"] == 24
    assert any("freq='monthly'" in note for note in info_mon["notes"])

    t_gap = pd.date_range("2000-01-01", periods=20, freq="D").delete(7)
    nc_gap = tmp_path / "gappy.nc"
    xr.Dataset({"sst": (("time",), np.zeros(t_gap.size))}, coords={"time": t_gap}).to_netcdf(nc_gap)
    info_gap = inspect_dataset(str(nc_gap))
    assert info_gap["time_range"]["start"] is not None
    assert info_gap["time_range"]["n_steps"] == 19
    assert any("missing calendar days" in note for note in info_gap["notes"])

    # R3: FWL quadratic rank-deficiency falls back cleanly to linear when only 1 DOY repeats
    t366 = pd.date_range("2001-01-01", "2002-01-01", freq="D")
    y366 = np.full(t366.size, np.nan, dtype=np.float64)
    y366[0] = 10.0
    y366[365] = 10.5
    y366[1:129] = 10.0 + 0.001 * np.arange(1, 129, dtype=np.float64)
    r_q = mx.detect(y366, time=t366, baseline=mx.DetrendedBaseline("quadratic", deseasonalize=True))
    assert abs(float(r_q.trend["quadratic_per_step2"].values)) < 1e-12
    assert abs(float(r_q.trend["slope_per_step"].values) - (0.5 / 365.0)) < 1e-12

    # R4: Symmetric BoundPolicy::Floor in event="both" never creates spurious crossed thresholds
    t_fl = pd.date_range("2000-01-01", periods=30, freq="D")
    v_fl = np.full(30, -1.8, dtype=np.float64)
    v_fl[10:18] = -1.7
    ext_fl = mx.ExternalClimatology(
        seas=np.full(366, -1.82),
        thresh_high=np.full(366, -1.85),
        thresh_low=np.full(366, -1.90),
    )
    r_fl = mx.detect(
        v_fl, time=t_fl, event="both", baseline=ext_fl, lower_bound=-1.8, bound_policy="floor", min_duration=5
    )
    assert "crossed_threshold_steps" not in r_fl.metadata
    df_fl = r_fl.events.to_pandas()
    assert len(df_fl) == 1 and df_fl["event_type"].iloc[0] == "high"
    assert not bool(df_fl["near_lower_bound"].iloc[0])

    # R5: min_valid_count rejects float values cleanly
    with pytest.raises(ValueError, match="min_valid_count"):
        mx.detect(v_fl, time=t_fl, min_valid_count=0.5)  # type: ignore[arg-type]

    # R6: Feb 29 n_valid matches contributing neighbor when only Mar 1 passes min_valid_count
    t_3y = pd.date_range("2000-01-01", "2002-12-31", freq="D")
    y_f29 = np.full(t_3y.size, 10.0, dtype=np.float64)
    # Mask Feb 28 in 2001 & 2002 so Feb 28 has 1 sample (< 2) while Mar 1 has 3 samples (>= 2)
    y_f29[(t_3y.month == 2) & (t_3y.day == 28) & (t_3y.year >= 2001)] = np.nan
    c_f29 = mx.compute_climatology(
        y_f29, time=t_3y, window_half_width=0, smooth_width=1, min_valid_count=2, return_valid_count=True
    )
    assert np.isnan(c_f29["seas"].sel(doy=59).values)
    assert np.isfinite(c_f29["seas"].sel(doy=60).values)
    assert int(c_f29["n_valid"].sel(doy=60).values) == 3

    # R7: cftime timestamp 50 us before midnight does not trigger false missing-day error
    t_us = np.array([
        cftime.DatetimeGregorian(2000, 1, 1, 23, 59, 59, 999950),
        cftime.DatetimeGregorian(2000, 1, 2, 0, 0, 0, 0),
    ], dtype=object)
    r_us = mx.detect(np.zeros(2), time=t_us, baseline=mx.FixedThreshold(threshold_high=1.0), min_duration=1)
    assert len(r_us.events) == 0


def test_progress_logging_and_timing_breakdown(tmp_path: Path, capsys, caplog, monkeypatch) -> None:
    """progress=True emits stderr + logger output and populates metadata['timing_breakdown']."""
    sst_da, _ = _make_sst_sic_grid(start="2001-01-01", end="2003-12-31", n_lat=6, n_lon=4)
    monkeypatch.setattr("marine_extremes.api.estimate_max_tile_pixels", lambda *a, **k: 8)
    out_nc = tmp_path / "timed.nc"

    with caplog.at_level(logging.INFO, logger="marine_extremes"):
        with mx.detect(sst_da, event="high", out=out_nc, progress=True) as res:
            tb = res.metadata["timing_breakdown"]
            expected_keys = {
                "io_strategy",
                "n_tiles",
                "preread_sec",
                "io_sec",
                "prep_sec",
                "compute_sec",
                "write_sec",
                "total_sec",
            }
            assert set(tb.keys()) == expected_keys
            assert tb["io_strategy"] == "tile"
            assert tb["n_tiles"] == 3
            for k in ("preread_sec", "io_sec", "prep_sec", "compute_sec", "write_sec", "total_sec"):
                assert isinstance(tb[k], (int, float)) and tb[k] >= 0.0

    err = capsys.readouterr().err
    assert "[marine_extremes] io_strategy=tile n_tiles=3" in err
    assert "[marine_extremes] tile 1/3" in err
    assert "[marine_extremes] tile 3/3" in err
    assert "[marine_extremes] done total=" in err
    assert any("io_strategy=tile n_tiles=3" in rec.message for rec in caplog.records)

    with mx.open(out_nc) as reopened:
        assert isinstance(reopened.metadata.get("timing_breakdown"), dict)
        assert reopened.metadata["timing_breakdown"]["n_tiles"] == 3


def test_find_active_rows_f32_f64_and_or() -> None:
    for dtype in (np.float32, np.float64):
        # Include >64 columns to exercise the 64-element SIMD chunk loop on all-NaN land rows
        a = np.full((7, 140), np.nan, dtype=dtype)
        a[1, 0] = 1.5
        a[3, 139] = -2.0
        a[4, 70] = np.inf  # non-finite must NOT count as active
        a[6, 65] = 0.0
        got = _core.find_active_rows(a)
        np.testing.assert_array_equal(got, np.array([1, 3, 6], dtype=np.int64))

        b = np.full((7, 5), np.nan, dtype=dtype)
        b[0, 2] = 3.0
        b[4, 1] = -0.5
        got_or = _core.find_active_rows(a, b)
        np.testing.assert_array_equal(got_or, np.array([0, 1, 3, 4, 6], dtype=np.int64))

        # 0-dim edge cases
        np.testing.assert_array_equal(_core.find_active_rows(np.empty((0, 5), dtype=dtype)), np.empty(0, dtype=np.int64))
        np.testing.assert_array_equal(_core.find_active_rows(np.empty((5, 0), dtype=dtype)), np.empty(0, dtype=np.int64))

        # Validation: mismatched nrows and non-contiguous input rejected
        with pytest.raises(ValueError, match="same number of rows"):
            _core.find_active_rows(a, np.zeros((3, 5), dtype=dtype))
        with pytest.raises(ValueError, match="C-contiguous"):
            _core.find_active_rows(np.asfortranarray(a))

    # Mixed f32 + f64 OR
    af = np.full((4, 10), np.nan, dtype=np.float32)
    af[1, 3] = 1.0
    bd = np.full((4, 8), np.nan, dtype=np.float64)
    bd[3, 7] = -1.0
    np.testing.assert_array_equal(_core.find_active_rows(af, bd), np.array([1, 3], dtype=np.int64))


def test_transpose_into_blocked_f32_f64_and_bounds() -> None:
    rng = np.random.default_rng(18)
    for dtype in (np.float32, np.float64):
        src = rng.standard_normal((137, 91)).astype(dtype)
        dst = np.full((100, 137), np.nan, dtype=dtype)
        _core.transpose_into(src, dst, 5, 10, 77)
        np.testing.assert_array_equal(dst[5:72, :], src[:, 10:77].T)
        assert np.all(np.isnan(dst[:5, :]))
        assert np.all(np.isnan(dst[72:, :]))

        # Full copy + zero-length/0-dim no-ops
        dst_full = np.empty((91, 137), dtype=dtype)
        _core.transpose_into(src, dst_full)
        np.testing.assert_array_equal(dst_full, src.T)
        _core.transpose_into(src, dst, 0, 5, 5)  # empty column slice
        _core.transpose_into(np.empty((0, 4), dtype=dtype), np.empty((4, 0), dtype=dtype))
        _core.transpose_into(np.empty((4, 0), dtype=dtype), np.empty((0, 4), dtype=dtype))

    # Error handling: dtype mismatch, out of bounds, overflow, Fortran-order, aliased, read-only dst
    with pytest.raises(ValueError, match="matching"):
        _core.transpose_into(np.zeros((4, 3), dtype=np.float32), np.zeros((3, 4), dtype=np.float64))
    with pytest.raises(ValueError, match="out of bounds"):
        _core.transpose_into(np.zeros((4, 5), dtype=np.float32), np.zeros((3, 4), dtype=np.float32), 1, 0, 5)
    with pytest.raises(ValueError, match="out of bounds"):
        _core.transpose_into(np.zeros((4, 2), dtype=np.float32), np.zeros((3, 4), dtype=np.float32), (1 << 64) - 1, 0, 2)
    with pytest.raises(ValueError, match="C-contiguous"):
        _core.transpose_into(np.asfortranarray(np.zeros((4, 3), dtype=np.float32)), np.zeros((3, 4), dtype=np.float32))
    sq = np.zeros((4, 4), dtype=np.float32)
    with pytest.raises(TypeError, match="already borrowed"):  # rust-numpy dynamic borrow rejects aliased mutable dst
        _core.transpose_into(sq, sq)
    ro = np.zeros((3, 4), dtype=np.float32)
    ro.setflags(write=False)
    with pytest.raises(TypeError, match="not writeable"):
        _core.transpose_into(np.zeros((4, 3), dtype=np.float32), ro)


def test_direct_core_indexed_rows_validation() -> None:
    years = np.repeat(np.arange(2000, 2003, dtype=np.int32), 10)
    doys = np.tile(np.arange(1, 11, dtype=np.uint16), 3)
    in_p = np.ones(30, dtype=np.uint8)
    fp = _core.FixedPlan(
        years, doys, in_p, 10, 0.9, 0.1, 1, 1, 0.0, "type7", "window_direct", "omit", det_doys=doys, event_mode="both"
    )
    arr = np.full((4, 30), np.nan, dtype=np.float32)
    arr[1] = np.linspace(10.0, 20.0, 30, dtype=np.float32)
    arr[3] = np.linspace(20.0, 10.0, 30, dtype=np.float32)
    idx = np.array([1, 3], dtype=np.int64)

    # FixedPlan shared + separate clim_data + empty active_idx
    r_packed = fp.run_tile(None, arr[idx].copy(), idx, 4, clim_slice_start=0, clim_slice_stop=30, indexed_rows=False)
    r_indexed = fp.run_tile(None, arr, idx, 4, clim_slice_start=0, clim_slice_stop=30, indexed_rows=True)
    r_sep = fp.run_tile(arr, arr, idx, 4, indexed_rows=True)
    np.testing.assert_array_equal(r_indexed["events"]["grid_offsets"], r_packed["events"]["grid_offsets"])
    np.testing.assert_array_equal(r_indexed["events"]["int_max"], r_packed["events"]["int_max"])
    np.testing.assert_array_equal(r_sep["events"]["int_max"], r_packed["events"]["int_max"])
    r_empty = fp.run_tile(None, arr, np.empty(0, dtype=np.int64), 4, clim_slice_start=0, clim_slice_stop=30, indexed_rows=True)
    assert r_empty["events"]["int_max"].size == 0

    with pytest.raises(ValueError, match="total_grid_pixels"):
        fp.run_tile(None, arr[:2].copy(), idx, 4, clim_slice_start=0, clim_slice_stop=30, indexed_rows=True)
    with pytest.raises(ValueError, match="matching row count"):
        fp.run_tile(arr[:2].copy(), arr, idx, 4, indexed_rows=True)

    # FixedPlan detrended with indexed_rows=True
    fp_det = _core.FixedPlan(
        years, doys, in_p, 10, 0.9, 0.1, 1, 1, 0.0, "type7", "window_direct", "omit",
        det_doys=doys, event_mode="both", detrend_order="linear", fit_mask=in_p,
        clim_slice_start=0, clim_slice_stop=30, det_slice_start=0, det_slice_stop=30,
    )
    rd_p = fp_det.run_detrended_tile(arr[idx].copy(), idx, 4, indexed_rows=False)
    rd_i = fp_det.run_detrended_tile(arr, idx, 4, indexed_rows=True)
    np.testing.assert_array_equal(rd_i["events"]["int_max"], rd_p["events"]["int_max"])

    # MovingPlan with det_data=None, separate det_data, and missing det_doys guard
    mp = _core.MovingPlan(
        years, doys, years, 10, 2, True, "clamp", 0.9, 0.1, 1, 1, 0.0, "type7", "window_direct", "omit",
        det_doys=doys, event_mode="both",
    )
    rm_p = mp.run_tile(arr[idx].copy(), arr[idx].copy(), idx, 4, indexed_rows=False)
    rm_none = mp.run_tile(arr, None, idx, 4, det_slice_start=0, det_slice_stop=30, indexed_rows=True)
    rm_sep = mp.run_tile(arr, arr, idx, 4, indexed_rows=True)
    np.testing.assert_array_equal(rm_none["events"]["int_max"], rm_p["events"]["int_max"])
    np.testing.assert_array_equal(rm_sep["events"]["int_max"], rm_p["events"]["int_max"])

    mp_no_det = _core.MovingPlan(
        years, doys, years, 10, 2, True, "clamp", 0.9, 0.1, 1, 1, 0.0, "type7", "window_direct", "omit",
    )
    with pytest.raises(ValueError, match="without det_doys"):
        mp_no_det.run_tile(arr, None, idx, 4, return_clim=True, det_slice_start=0, det_slice_stop=0, indexed_rows=True)


@pytest.mark.parametrize("name", ["smooth_width", "window_half_width"])
def test_rejects_unrepresentable_window_sizes(name):
    from marine_extremes.parameters import _validate_common_params

    widths = dict(smooth_width=1, window_half_width=0)
    widths[name] = 2**64 - 1
    with pytest.raises(ValueError, match=name):
        _validate_common_params(min_valid_fraction=0., **widths)

def _monthly(start, values):
    times = np.arange(f"{start}", f"{start + len(values)}", dtype="datetime64[M]")
    return xr.DataArray(np.repeat(values, 12), dims="time", coords={"time": times}, name="sst")

# From test_v1_m2_s01_rust.py
def test_external_shrink_preserves_2005_and_detects_full_year():
    ref = _monthly(2005, np.arange(10.0))
    base = mx.MovingBaseline(window_years=31, center=True, boundary="shrink", clim_data=ref)
    with mx.detect(_monthly(2015, [8.15]), baseline=base, freq="monthly", return_valid_count=True) as result:
        np.testing.assert_array_equal(result.n_valid, 10)
        np.testing.assert_allclose(result.clim, 4.5)
        np.testing.assert_allclose(result.thresh_high, 8.1)
        assert result.events.to_pandas().duration.tolist() == [12]

# From test_v1_m2_s01_rust.py
@pytest.mark.parametrize(
    "year,width,center,boundary,selected",
    [
        (2004, 6, True, "shrink", [0, 1, 2]),
        (2015, 6, True, "shrink", [8, 9]),
        (2035, 27, False, "shrink", [4, 5, 6, 7, 8, 9]),
        (2004, 100_000, False, "shrink", []),
        (2100, 31, True, "shrink", []),
        (2100, 2**31 - 1, True, "shrink", list(range(10))),
        (2100, 4, False, "clamp", [6, 7, 8, 9]),
        (1900, 4, True, "clamp", [0, 1, 2, 3]),
    ],
)
def test_external_year_membership_std(year, width, center, boundary, selected):
    base = mx.MovingBaseline(
        window_years=width, center=center, boundary=boundary, clim_data=_monthly(2005, np.arange(10.0))
    )
    with mx.detect(
        _monthly(year, [20.0]),
        baseline=base,
        freq="monthly",
        return_valid_count=True,
        threshold_method="std",
        std_high=1.5,
    ) as result:
        np.testing.assert_array_equal(result.n_valid, len(selected))
        if not selected:
            assert np.isnan(result.clim.values).all()
            assert np.isnan(result.thresh_high.values).all()
            assert len(result.events) == 0
        else:
            np.testing.assert_allclose(result.clim, np.mean(selected))
            np.testing.assert_allclose(result.thresh_high, np.mean(selected) + 1.5 * np.std(selected, ddof=1))

# From test_v1_m2_s01_rust.py
@pytest.mark.parametrize("order", ["linear", "quadratic"])
@pytest.mark.parametrize("deseasonalize", [False, True])
def test_replay_masked_subset_on_later_steps(order, deseasonalize):
    t = np.arange(84)
    doys = (t % 12 + 1).astype(np.uint16)
    fit = ((t >= 6) & (t < 64)).astype(np.uint8)
    values = np.tile(15.0 + 0.02 * t + 0.002 * t**2 + np.sin(doys.astype(float)), (4, 1))
    values[0, 10:20] = np.nan
    values[1] = np.nan
    values[2, 45:62] = np.nan
    values[3, 7:64] = np.nan  # Only one valid point in the fit period.
    active = np.array([0, 2, 3], dtype=np.int64)
    # One sample per month makes the climatology equal to the corrected last year.
    plan = _core.FixedPlan(
        np.full(12, 2006, dtype=np.int32),
        doys[-12:],
        np.ones(12, dtype=np.uint8),
        12,
        0.9,
        0.1,
        0,
        1,
        0.0,
        "type7",
        "window_direct",
        "omit",
        fit_mask=fit,
        full_doys=doys,
        detrend_order=order,
        deseasonalize=deseasonalize,
        clim_slice_start=72,
        det_doys=doys[-12:],
        det_slice_start=72,
    )
    tile = plan.run_detrended_tile(values, active, 4, indexed_rows=True, return_clim=True)
    replay = {}
    seas, _, _, coeffs, _ = plan.compute_detrended_climatology(values[active], replay_out=replay)
    assert coeffs.shape == (3, 3)
    np.testing.assert_array_equal(coeffs, tile["trend"])
    np.testing.assert_array_equal(seas, tile["clim"])
    for key, column in replay.items():
        assert column.shape == (3,)
        np.testing.assert_array_equal(column, tile[key])

    valid = np.isfinite(values[active]) & (fit != 0)
    np.testing.assert_array_equal(replay["trend_n_fit"], valid.sum(axis=1))
    for p in range(2):
        assert replay["trend_t_mean"][p] == t[valid[p]].mean()
        u = (t[-12:] - replay["trend_t_mean"][p]) / replay["trend_scale"][p]
        a1, a2 = replay["trend_a1"][p], replay["trend_a2"][p]
        if replay["trend_raw_quadratic"][p]:
            removed = (coeffs[p, 0] + a1 * u + a2 * u * u) - replay["trend_fit_mean"][p]
        else:
            removed = a1 * u + a2 * (u * u - replay["trend_u2_mean"][p])
        np.testing.assert_array_equal(values[active[p], -12:] - removed, seas[p])
    assert np.isnan(replay["trend_t_mean"][-1])
    assert np.isnan(seas[-1]).all()

def _series(values, dates=None):
    if dates is None:
        dates = xr.date_range("2001-01-01", periods=len(values))
    return xr.DataArray(values, dims="time", coords={"time": dates}, name="sst")

# From test_v1_m2_science.py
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

# From test_v1_m2_science.py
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
