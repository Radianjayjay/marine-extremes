from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import xarray as xr

import marine_extremes as mx
from marine_extremes.io import OutputSpec, open_file_writer
from tests.support.synthetic import make_grid_da


@pytest.mark.l1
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


def test_i5_i6_i7_param_validation_event_both_bool_attr_and_1d_trend_0d(tmp_path: Path):
    da = make_grid_da()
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
    da_c = make_grid_da()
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
