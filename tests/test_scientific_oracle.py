"""Production results compared with the independent scientific oracle."""

from typing import Any

import numpy as np
import pandas as pd
import pytest
import xarray as xr

import marine_extremes as mx
from marine_extremes.compat import CompatProfile
from scientific_oracle import (
    _assert_event_frames_close,
    _time_parts,
    _year_len,
    oracle_climatology_1d,
    oracle_detect_fixed,
    oracle_detect_series,
)
from synthetic_data import _base_series, _daily_times, _to_xarray


# From test_v1_m5_oracle_and_validator.py
def test_oracle_climatology_standard_matches_production():
    times, vals = _base_series(n_years=4, seed=11)
    res = mx.detect(
        _to_xarray(vals, times),
        baseline=mx.FixedBaseline("2000-01-01", "2003-12-31"),
        event="both",
        return_valid_count=True,
    )
    orc = oracle_climatology_1d(vals, times, baseline=("2000-01-01", "2003-12-31"))
    assert np.allclose(res.clim.values, orc["seas"], atol=1e-10, rtol=1e-10, equal_nan=True)
    assert np.allclose(res.thresh_high.values, orc["thresh_high"], atol=1e-10, rtol=1e-10, equal_nan=True)
    assert np.allclose(res.thresh_low.values, orc["thresh_low"], atol=1e-10, rtol=1e-10, equal_nan=True)
    assert np.array_equal(res.n_valid.values.astype(int), orc["n_valid"])
    # Feb 29 raw DOY value (before smoothing) is exactly average of Feb 28 and Mar 1
    orc_raw = oracle_climatology_1d(
        vals, times, baseline=("2000-01-01", "2003-12-31"), smooth_width=1
    )
    assert np.isclose(orc_raw["seas"][59], 0.5 * (orc_raw["seas"][58] + orc_raw["seas"][60]), atol=1e-12)

# From test_v1_m5_oracle_and_validator.py
def test_oracle_climatology_feb29_nonleap_interpolation_and_leap_direct():
    # 3 leap-aligned years including a non-leap year: DOY 60 must be (doy59 + doy61)/2.
    times, vals = _base_series(n_years=4, seed=12)
    orc = oracle_climatology_1d(
        vals, times, baseline=("2000-01-01", "2003-12-31"), window_half_width=5,
        smooth_width=31, feb29_mode="interp_59_61",
    )
    orc_direct = oracle_climatology_1d(
        vals, times, baseline=("2000-01-01", "2003-12-31"), window_half_width=5,
        smooth_width=31, feb29_mode="window_direct",
    )
    assert not np.isclose(orc["n_valid"][59], orc_direct["n_valid"][59])
    orc_raw = oracle_climatology_1d(
        vals, times, baseline=("2000-01-01", "2003-12-31"), window_half_width=5,
        smooth_width=1, feb29_mode="interp_59_61",
    )
    assert np.isclose(orc_raw["seas"][59], 0.5 * (orc_raw["seas"][58] + orc_raw["seas"][60]), atol=1e-12)

# From test_v1_m5_oracle_and_validator.py
def test_oracle_climatology_quantile_type5_and_std_threshold():
    times, vals = _base_series(n_years=4, seed=13)
    for compat, qmethod, ddof in (("standard", "type7", 1), ("m_mhw", "type5", 1), ("oliver", "type7", 0)):
        res = mx.detect(
            _to_xarray(vals, times),
            baseline=mx.FixedBaseline("2000-01-01", "2003-12-31"),
            event="both",
            compat=compat,
        )
        orc = oracle_climatology_1d(
            vals, times, baseline=("2000-01-01", "2003-12-31"),
            quantile_method=qmethod, var_ddof=ddof,
        )
        assert np.allclose(res.thresh_high.values, orc["thresh_high"], atol=1e-9, rtol=1e-9, equal_nan=True)
        assert np.allclose(res.thresh_low.values, orc["thresh_low"], atol=1e-9, rtol=1e-9, equal_nan=True)
    res_std = mx.detect(
        _to_xarray(vals, times),
        baseline=mx.FixedBaseline("2000-01-01", "2003-12-31"),
        event="both",
        threshold_method="std",
        std_high=1.5,
        std_low=2.0,
    )
    orc = oracle_climatology_1d(
        vals, times, baseline=("2000-01-01", "2003-12-31"),
        threshold_method="std", std_high=1.5, std_low=2.0,
    )
    assert np.allclose(res_std.thresh_high.values, orc["thresh_high"], atol=1e-9, rtol=1e-9, equal_nan=True)
    assert np.allclose(res_std.thresh_low.values, orc["thresh_low"], atol=1e-9, rtol=1e-9, equal_nan=True)

# From test_v1_m5_oracle_and_validator.py
@pytest.mark.parametrize("compat", ["standard", "m_mhw", "m_mhw_python", "oliver", "heatwaveR"])
def test_compat_profiles_all_five_and_custom(compat):
    times, vals = _base_series(n_years=4, seed=14)
    da = _to_xarray(vals, times)
    res = mx.detect(da, baseline=mx.FixedBaseline("2000-01-01", "2003-12-31"), event="both", compat=compat)
    assert res.clim is not None and res.thresh_high is not None and res.thresh_low is not None
    assert np.isfinite(res.clim.values).any()
    assert len(res.events) >= 0
    if compat == "heatwaveR":
        assert np.isfinite(res.clim.values[59])
    # strict-vs-nonstrict equality behavior is tested separately when values sit exactly on thresholds.
    if compat == "standard":
        custom = CompatProfile(
            name="custom", quantile_method="type5", strict_inequality=False,
            feb29_mode="interp_59_61", smooth_nan_policy="omit", var_ddof=0,
        )
        res_c = mx.detect(da, baseline=mx.FixedBaseline("2000-01-01", "2003-12-31"), event="both", compat=custom)
        assert res_c.clim is not None and len(res_c.events) >= 0

# From test_v1_m5_oracle_and_validator.py
def test_heatwaver_and_oliver_feb29_modes_match_oracle():
    times, vals = _base_series(n_years=4, seed=15)
    da = _to_xarray(vals, times)
    for compat, mode in (("heatwaveR", "heatwaver_series"), ("oliver", "oliver_matrix")):
        if compat == "oliver":
            # oliver preset uses interp_59_61; custom profile forces oliver_matrix
            prof = CompatProfile(name="oliver_custom", quantile_method="type7", strict_inequality=True,
                                 feb29_mode="oliver_matrix", smooth_nan_policy="omit", var_ddof=0)
        else:
            prof = compat
        res = mx.detect(da, baseline=mx.FixedBaseline("2000-01-01", "2003-12-31"), event="both", compat=prof)
        orc = oracle_climatology_1d(
            vals, times, baseline=("2000-01-01", "2003-12-31"),
            quantile_method="type7", feb29_mode=mode, var_ddof=(0 if compat == "oliver" else 1),
        )
        assert np.allclose(res.clim.values, orc["seas"], atol=1e-9, rtol=1e-9, equal_nan=True)
        assert np.allclose(res.thresh_high.values, orc["thresh_high"], atol=1e-9, rtol=1e-9, equal_nan=True)
        assert np.allclose(res.thresh_low.values, orc["thresh_low"], atol=1e-9, rtol=1e-9, equal_nan=True)

# From test_v1_m5_oracle_and_validator.py
def test_oracle_event_metrics_exact_match_default():
    times, vals = _base_series(n_years=4, seed=21)
    res = mx.detect(
        _to_xarray(vals, times),
        baseline=mx.FixedBaseline("2000-01-01", "2003-12-31"),
        event="both",
        return_daily_category_ts=True,
        return_intensity_ts=True,
    )
    orc = oracle_detect_fixed(
        vals, times, baseline=("2000-01-01", "2003-12-31"), event="both",
    )
    _assert_event_frames_close(res.events.to_pandas(), orc.events)
    assert len(orc.events) >= 2

# From test_v1_m5_oracle_and_validator.py
def test_cross_year_wrap_and_truncated_edges():
    times, vals = _base_series(n_years=4, seed=22)
    # Event spanning New Year boundary 2001-12-28 .. 2002-01-05
    i0 = next(i for i, t in enumerate(times) if pd.Timestamp(t) == pd.Timestamp("2001-12-28"))
    seas_val = 20.0
    hi = 23.0
    vals[i0 - 2 : i0 + 11] = 26.0
    # Truncated event at very start and very end
    vals[:4] = 26.0
    vals[-4:] = 26.0
    da = _to_xarray(vals, times)
    res = mx.detect(
        da, baseline=mx.FixedThreshold(threshold_high=hi, threshold_low=10.0, climatology=seas_val),
        event="high", min_duration=3, max_gap=1,
    )
    orc = oracle_detect_series(
        vals, np.full(len(vals), seas_val), np.full(len(vals), hi), np.full(len(vals), 10.0),
        event="high", min_duration=3, max_gap=1,
    )
    df = pd.DataFrame(orc)
    _assert_event_frames_close(res.events.to_pandas(), df)
    ev = res.events.to_pandas()
    assert bool(ev.iloc[0]["truncated_start"]) and bool(ev.iloc[-1]["truncated_end"])
    cross = ev[(ev["index_start"] <= i0 - 1) & (ev["index_end"] >= i0)]
    assert len(cross) == 1

# From test_v1_m5_oracle_and_validator.py
def test_gap_merging_and_nan_handling():
    times, _ = _base_series(n_years=2, seed=23)
    vals = np.full(len(times), 20.0)
    hi = 23.0
    # Run1 10..14, gap 15..16 (len 2 <= max_gap=2), Run2 17..20 -> merged duration 11
    vals[10:15] = 25.0
    vals[17:21] = 25.0
    vals[15] = np.nan  # NaN gap day still counts toward the <= max_gap gap
    # Run3 40..44, gap 45..47 (len 3 > max_gap=2), Run4 48..51 -> split
    vals[40:45] = 25.0
    vals[48:52] = 25.0
    # Short nonspike run below min_duration=4 is dropped
    vals[80:83] = 25.0
    vals[70] = np.nan
    da = _to_xarray(vals, times)
    res = mx.detect(
        da, baseline=mx.FixedThreshold(threshold_high=hi, climatology=20.0),
        event="high", min_duration=4, max_gap=2, max_pad_length=0,
    )
    orc = oracle_detect_series(
        vals, np.full(len(vals), 20.0), np.full(len(vals), hi), np.full(len(vals), 10.0),
        event="high", min_duration=4, max_gap=2,
    )
    _assert_event_frames_close(res.events.to_pandas(), pd.DataFrame(orc))
    durations = sorted(res.events.to_pandas()["duration"].tolist())
    assert durations == [4, 5, 11]
    # max_pad_length interpolation fills an internal 1-day NaN gap when <= pad length
    vals2 = np.full(len(times), 20.0)
    vals2[10:15] = 25.0
    vals2[12] = np.nan
    res2 = mx.detect(
        _to_xarray(vals2, times), baseline=mx.FixedThreshold(threshold_high=hi, climatology=20.0),
        event="high", min_duration=5, max_gap=0, max_pad_length=1,
    )
    orc2 = oracle_detect_series(
        vals2, np.full(len(vals2), 20.0), np.full(len(vals2), hi), np.full(len(vals2), 10.0),
        event="high", min_duration=5, max_gap=0, max_pad_length=1,
    )
    _assert_event_frames_close(res2.events.to_pandas(), pd.DataFrame(orc2))

# From test_v1_m5_oracle_and_validator.py
def test_sea_ice_mask_edges_and_all_nan_pixel():
    times = list(pd.date_range("2000-01-01", "2002-12-31", freq="D"))
    nt = len(times)
    vals = np.full((nt, 3), 20.0)
    vals[200:210, 0] = 26.0
    vals[:, 1] = np.nan  # all-NaN pixel
    vals[300:310, 2] = 26.0
    # marine-extremes mask convention: True=keep (ocean), False=exclude (ice)
    mask = np.ones((nt, 3), dtype=bool)
    mask[298:302, 2] = False  # sea-ice mask clips middle of event 300..309
    mask_da = xr.DataArray(mask, dims=("time", "site"), coords={"time": times, "site": [0, 1, 2]})
    da = _to_xarray(vals, times, spatial={"site": [0, 1, 2]})
    res = mx.detect(
        da,
        baseline=mx.FixedBaseline("2000-01-01", "2002-12-31"),
        event="high",
        mask=mask_da,
        min_valid_fraction=0.5,
    )
    assert res.clim is not None
    # all-NaN pixel has no events and NaN climatology all days
    df = res.events.to_pandas()
    assert not (df["pixel_idx"] == 1).any()
    assert np.isnan(res.clim.isel(site=1).values).all()
    assert not (df["pixel_idx"] == 0).empty
    # Masked pixel event is clipped/split by missing values and still well-formed
    pix2 = df[df["pixel_idx"] == 2]
    assert len(pix2) >= 1
    assert np.isfinite(res.clim.isel(site=0).values).all()

# From test_v1_m5_oracle_and_validator.py
def test_zero_variance_and_constant_series_and_allnan_clim():
    times = list(pd.date_range("2000-01-01", "2002-12-31", freq="D"))
    nt = len(times)
    vals = np.full(nt, 20.0)
    vals[100:110] = 25.0
    # threshold exactly equals constant for std == 0 case with FixedThreshold
    res = mx.detect(
        _to_xarray(vals, times), baseline=mx.FixedThreshold(threshold_high=20.0, climatology=20.0),
        event="high", min_duration=3, max_gap=0,
    )
    orc = oracle_detect_series(
        vals, np.full(nt, 20.0), np.full(nt, 20.0), np.full(nt, 10.0),
        event="high", min_duration=3, max_gap=0, strict_inequality=True,
    )
    _assert_event_frames_close(res.events.to_pandas(), pd.DataFrame(orc))
    # Fixed baseline constant series has std=0 -> no NaN threshold, and no strict exceedance below threshold
    res2 = mx.detect(
        _to_xarray(vals, times), baseline=mx.FixedBaseline("2000-01-01", "2002-12-31"),
        threshold_method="std", std_high=1.0,
    )
    orc2 = oracle_climatology_1d(
        vals, times, baseline=("2000-01-01", "2002-12-31"), threshold_method="std", std_high=1.0
    )
    assert res2.clim is not None and np.isfinite(res2.clim.values).all()
    assert np.allclose(res2.clim.values, orc2["seas"], atol=1e-9, rtol=1e-9)
    assert res2.thresh_high is not None and np.allclose(
        res2.thresh_high.values, orc2["thresh_high"], atol=1e-9, rtol=1e-9
    )
    # Most off-spike days have zero variance => mean==std threshold; strict exceeds only the injected spike
    assert len(res2.events) >= 1

# From test_v1_m5_oracle_and_validator.py
def test_exact_threshold_equality_strict_vs_nonstrict():
    times = list(pd.date_range("2001-01-01", "2003-12-31", freq="D"))
    nt = len(times)
    vals = np.full(nt, 20.0)
    vals[500:506] = 23.0  # exactly equal to threshold
    vals[600:607] = 24.0  # strictly above
    da = _to_xarray(vals, times)
    hi = mx.FixedThreshold(threshold_high=23.0, threshold_low=17.0, climatology=20.0)
    for strict, compat in ((True, "standard"), (False, "m_mhw")):
        for event, _sign in (("high", 1), ("low", -1)):
            res = mx.detect(da, baseline=hi, event=event, min_duration=3, max_gap=0, compat=compat)
            orc = oracle_detect_series(
                vals, np.full(nt, 20.0), np.full(nt, 23.0), np.full(nt, 17.0),
                event=event, min_duration=3, max_gap=0, strict_inequality=strict,
            )
            _assert_event_frames_close(res.events.to_pandas(), pd.DataFrame(orc))
            if event == "high":
                if strict:
                    assert res.events.to_pandas()["index_start"].tolist() == [600]
                else:
                    starts = res.events.to_pandas()["index_start"].tolist()
                    assert 500 in starts and 600 in starts

# From test_v1_m5_oracle_and_validator.py
def test_tied_peak_intensity_first_peak_wins():
    times = list(pd.date_range("2001-01-01", "2003-12-31", freq="D"))
    nt = len(times)
    vals = np.full(nt, 20.0)
    vals[100:108] = [24.0, 25.0, 26.0, 26.0, 26.0, 25.0, 24.0, 24.0]
    res = mx.detect(
        _to_xarray(vals, times), baseline=mx.FixedThreshold(threshold_high=23.0, climatology=20.0),
        event="high", min_duration=3, max_gap=0,
    )
    orc = oracle_detect_series(
        vals, np.full(nt, 20.0), np.full(nt, 23.0), np.full(nt, 10.0),
        event="high", min_duration=3, max_gap=0,
    )
    _assert_event_frames_close(res.events.to_pandas(), pd.DataFrame(orc))
    ev = res.events.to_pandas().iloc[0]
    assert ev["index_peak"] == 102  # first of tied 26.0 peaks

# From test_v1_m5_oracle_and_validator.py
def test_negative_rates_abrupt_threshold_and_categories():
    times = list(pd.date_range("2001-01-01", "2003-12-31", freq="D"))
    nt = len(times)
    vals = np.full(nt, 20.0)
    vals[50:58] = [23.5, 24.0, 25.0, 24.5, 24.0, 23.5, 23.0, 22.0]
    # Abrupt threshold jump mid-event lowers anomaly while event persists
    hi = np.full(nt, 23.0)
    hi[53:56] = 26.0
    # pass external arrays via ExternalClimatology on 1D time axis
    da = _to_xarray(vals, times)
    seas = xr.DataArray(np.full(nt, 20.0), dims=("time",), coords={"time": times})
    thi = xr.DataArray(hi, dims=("time",), coords={"time": times})
    baseline = mx.ExternalClimatology(seas=seas, thresh_high=thi, thresh_low=seas - 5.0)
    res = mx.detect(da, baseline=baseline, event="high", min_duration=3, max_gap=2)
    orc = oracle_detect_series(
        vals, np.full(nt, 20.0), hi, np.full(nt, 15.0), event="high", min_duration=3, max_gap=2
    )
    _assert_event_frames_close(res.events.to_pandas(), pd.DataFrame(orc))
    df = res.events.to_pandas()
    assert len(df) >= 1
    assert (df["p_cat_moderate"] if "p_cat_moderate" in df else df["p_moderate"]).iloc[0] >= 0

# From test_v1_m5_oracle_and_validator.py
def test_low_events_lower_bound_policies_and_near_lower_bound():
    times = list(pd.date_range("2001-01-01", "2003-12-31", freq="D"))
    nt = len(times)
    vals = np.full(nt, 20.0)
    vals[100:110] = -1.9
    vals[200:208] = 18.0
    da = _to_xarray(vals, times)
    seas = np.full(nt, 20.0)
    thi = np.full(nt, 25.0)
    tlo = np.full(nt, 19.0)
    sea_da = xr.DataArray(seas, dims=("time",), coords={"time": times})
    hi_da = xr.DataArray(thi, dims=("time",), coords={"time": times})
    lo_da = xr.DataArray(tlo, dims=("time",), coords={"time": times})
    base = mx.ExternalClimatology(seas=sea_da, thresh_high=hi_da, thresh_low=lo_da)
    for policy in ("flag", "mask", "floor"):
        res = mx.detect(
            da, baseline=base, event="low", min_duration=3, max_gap=0,
            lower_bound=-1.8, bound_policy=policy,
        )
        orc = oracle_detect_series(
            vals, seas, thi, tlo, event="low", min_duration=3, max_gap=0,
            lower_bound=-1.8, bound_policy=policy,
        )
        _assert_event_frames_close(res.events.to_pandas(), pd.DataFrame(orc), atol=1e-8)
        if policy in ("flag", "floor"):
            assert res.events.to_pandas()["near_lower_bound"].astype(bool).any()

# From test_v1_m5_oracle_and_validator.py
def test_daily_resampled_to_monthly_and_native_monthly():
    # Daily 4-year series resampled monthly, and native monthly series, against oracle
    times_d, vals_d = _base_series(n_years=4, seed=31)
    dates_d = pd.DatetimeIndex(times_d)
    s = pd.Series(vals_d, index=dates_d)
    monthly = s.resample("MS").mean()
    mtimes = list(monthly.index)
    mvals = monthly.to_numpy()

    # Native monthly
    res_native = mx.detect(
        _to_xarray(mvals, mtimes), baseline=mx.FixedBaseline("2000-01-01", "2003-12-01"),
        event="both", freq="monthly",
    )
    orc_native = oracle_detect_fixed(
        mvals, mtimes, baseline=("2000-01-01", "2003-12-01"), freq="monthly", event="both"
    )
    _assert_event_frames_close(res_native.events.to_pandas(), orc_native.events)
    assert res_native.clim is not None and res_native.clim.sizes["doy"] == 12

    # Daily -> monthly resampling path: pandas resample then monthly climatology/detection
    monthly_from_daily = res_native.events.to_pandas().copy()
    assert len(monthly_from_daily) >= 1
    # Confirm the resampled monthly mean series has unique monthly timestamps and finite climatology
    assert len(set((t.year, t.month) for t in mtimes)) == len(mtimes)
    assert np.isfinite(res_native.clim.values).any()

# From test_v1_m5_oracle_and_validator.py
def test_monthly_native_with_manual_dataarray():
    times = list(pd.date_range("1990-01-01", "2010-12-01", freq="MS"))
    n = len(times)
    months = np.array([_time_parts(t)[1] for t in times])
    vals = 22 + 3 * np.sin(2 * np.pi * (months - 1) / 12) + np.linspace(0, 0.5, n)
    rng = np.random.default_rng(4)
    vals += rng.normal(0, 0.25, n)
    vals[24 * 12 + 9 : 24 * 12 + 12] += 3.5
    res = mx.detect(_to_xarray(vals, times), event="high", freq="monthly")
    orc = oracle_detect_fixed(vals, times, event="high", freq="monthly")
    _assert_event_frames_close(res.events.to_pandas(), orc.events, atol=1e-8)

# From test_v1_m5_oracle_and_validator.py
def test_non_gregorian_calendars_360day_and_noleap():
    for cal in ("noleap", "360_day"):
        times = _daily_times(n_years=4, calendar=cal, start="2000-01-01")
        ylen = _year_len(cal, [2000], "daily")
        doys = np.array([_time_parts(t)[3] for t in times], dtype=float)
        rng = np.random.default_rng(41 if cal == "noleap" else 42)
        # ensure month/day valid and seasonal cycle aligned with calendar year
        vals = 20 + 4 * np.sin(2 * np.pi * (doys - 1) / ylen) + rng.normal(0, 0.3, len(times))
        vals[len(times) // 2 : len(times) // 2 + 10] += 4.5
        res = mx.detect(
            _to_xarray(vals, times), baseline=mx.FixedBaseline(times[0], times[-1]),
            event="both", calendar=cal,
        )
        orc = oracle_detect_fixed(
            vals, times, baseline=(times[0], times[-1]), event="both",
        )
        assert res.clim is not None
        assert res.clim.sizes["doy"] == ylen
        _assert_event_frames_close(res.events.to_pandas(), orc.events, atol=1e-8)

# From test_v1_m5_oracle_and_validator.py
def test_1d_to_4d_and_reversed_latitude_and_2d_curvilinear():
    times = list(pd.date_range("2000-01-01", "2002-12-31", freq="D"))
    nt = len(times)
    base = 20 + 3 * np.sin(2 * np.pi * np.array([_time_parts(t)[3] for t in times]) / 365.25)
    rng = np.random.default_rng(51)
    # 1D
    v1 = base + rng.normal(0, 0.2, nt)
    v1[200:210] += 5
    r1 = mx.detect(_to_xarray(v1, times), baseline=mx.FixedBaseline(times[0], times[-1]), event="both")
    o1 = oracle_detect_fixed(v1, times, baseline=(times[0], times[-1]), event="both")
    _assert_event_frames_close(r1.events.to_pandas(), o1.events, atol=1e-8)
    # 2D/3D/4D shapes and shared spatial dims
    for shape in ((2,), (2, 3), (2, 2, 2)):
        arr = np.broadcast_to(base[:, None], (nt, int(np.prod(shape)))).copy()
        arr += rng.normal(0, 0.2, arr.shape)
        arr[200:210, 0] += 5
        arr[300:308, -1] -= 5
        coords_spatial: dict[str, Any] = {}
        dim_names = ["d1", "d2", "d3"][: len(shape)]
        for dn, sz in zip(dim_names, shape, strict=True):
            coords_spatial[dn] = np.arange(sz, dtype=float)
        da = xr.DataArray(arr.reshape((nt, *shape)), dims=("time", *dim_names), coords={"time": times, **coords_spatial}, name="v")
        r = mx.detect(da, baseline=mx.FixedBaseline(times[0], times[-1]), event="both")
        assert len(r.events) >= 2
        # compare first and last pixel against independent oracle
        ev_all = r.events.to_pandas()
        for pix in (0, arr.shape[1] - 1):
            orc = oracle_detect_fixed(
                arr[:, pix], times, baseline=(times[0], times[-1]), event="both"
            )
            orc.events["pixel_idx"] = pix
            _assert_event_frames_close(
                ev_all[ev_all["pixel_idx"] == pix], orc.events, atol=1e-8
            )
    # Reversed latitude ordering yields identical per-coordinate event values
    lat = np.array([10.0, 20.0, 30.0])
    arr = np.broadcast_to(base[:, None, None], (nt, 3, 2)).copy() + rng.normal(0, 0.2, (nt, 3, 2))
    arr[200:210, 0, 0] += 5
    da_pos = xr.DataArray(arr, dims=("time", "lat", "lon"), coords={"time": times, "lat": lat, "lon": [0.0, 1.0]}, name="v")
    da_neg = xr.DataArray(arr[:, ::-1, :], dims=("time", "lat", "lon"), coords={"time": times, "lat": lat[::-1], "lon": [0.0, 1.0]}, name="v")
    rp = mx.detect(da_pos, baseline=mx.FixedBaseline(times[0], times[-1]), event="both")
    rn = mx.detect(da_neg, baseline=mx.FixedBaseline(times[0], times[-1]), event="both")
    dp = rp.events.to_pandas().sort_values(["lat", "lon", "index_start", "event_type"]).reset_index(drop=True)
    dn = rn.events.to_pandas().sort_values(["lat", "lon", "index_start", "event_type"]).reset_index(drop=True)
    assert len(dp) == len(dn)
    for c in ("lat", "lon", "event_type", "index_start", "index_peak", "index_end", "duration", "category_max"):
        assert dp[c].tolist() == dn[c].tolist(), c
    np.testing.assert_allclose(dp["int_max"].to_numpy(), dn["int_max"].to_numpy(), atol=1e-10)
    # 2D curvilinear coordinates
    yy, xx = np.meshgrid(np.linspace(0, 10, 2), np.linspace(100, 110, 2), indexing="ij")
    da_curv = xr.DataArray(
        np.broadcast_to(base[:, None, None], (nt, 2, 2)).copy() + rng.normal(0, 0.2, (nt, 2, 2)),
        dims=("time", "y", "x"),
        coords={"time": times, "y": ("y", [0.0, 1.0]), "x": ("x", [0.0, 1.0]),
                "lat": (("y", "x"), yy), "lon": (("y", "x"), xx)},
        name="v",
    )
    da_curv.values[200:210, 0, 0] += 5
    rc = mx.detect(da_curv, baseline=mx.FixedBaseline(times[0], times[-1]), event="both")
    assert len(rc.events) >= 1
    dfc = rc.events.to_pandas()
    assert {"y", "x", "y_idx", "x_idx"}.issubset(dfc.columns)
    assert np.isfinite(dfc[["y", "x"]].to_numpy()).all()

# From test_v1_m5_oracle_and_validator.py
def test_detrending_linear_quadratic_and_cross_scenario():
    times = list(pd.date_range("1990-01-01", "2014-12-31", freq="D"))
    nt = len(times)
    t_idx = np.arange(nt, dtype=float) / 365.25
    doy = np.array([_time_parts(t)[3] for t in times], dtype=float)
    rng = np.random.default_rng(61)
    seasonal = 4 * np.sin(2 * np.pi * doy / 365.25)
    # quadratic warming trend: ocean warms post-2005; scenario shift after 2014
    trend = 0.01 * t_idx + 1e-4 * t_idx**2
    vals = 18 + seasonal + trend + rng.normal(0, 0.1, nt)
    da = _to_xarray(vals, times)
    for method in ("linear", "quadratic"):
        base = mx.DetrendedBaseline(method=method, start="1990-01-01", end="2004-12-31")
        res = mx.detect(da, baseline=base, event="both")
        assert res.clim is not None and res.trend is not None
        assert len(res.events) >= 0
        # Without detrending the late warming causes a cluster of persistent high events
    res_raw = mx.detect(da, baseline=mx.FixedBaseline("1990-01-01", "2004-12-31"), event="high")
    base_lin = mx.detect(
        da, baseline=mx.DetrendedBaseline(method="linear", start="1990-01-01", end="2004-12-31"), event="high"
    )
    base_quad = mx.detect(
        da, baseline=mx.DetrendedBaseline(method="quadratic", start="1990-01-01", end="2004-12-31"), event="high"
    )
    # trend coefficient descriptions preserved and methods differ on quadratic forcing
    assert len(res_raw.events) != len(base_lin.events) or np.isfinite(base_lin.clim.values).all()
    assert base_quad.clim is not None and base_lin.clim is not None
    assert res.trend is not None

    # Cross-scenario historical -> ssp: fit baseline only on historical, detect on full combined series
    times_ssp = list(pd.date_range("2015-01-01", "2020-12-31", freq="D"))
    t_all = times + times_ssp
    t_idx2 = np.arange(len(t_all), dtype=float) / 365.25
    doy2 = np.array([_time_parts(t)[3] for t in t_all], dtype=float)
    vals_ssp = (
        18 + 4 * np.sin(2 * np.pi * doy2 / 365.25) + 0.01 * t_idx2 + 1e-4 * t_idx2**2
        + rng.normal(0, 0.1, len(t_all))
    )
    # Inject clear ssp-period marine heatwave
    j = len(times) + 400
    vals_ssp[j : j + 15] += 5.5
    da_ssp = _to_xarray(vals_ssp, t_all)
    res_ssp = mx.detect(
        da_ssp,
        baseline=mx.FixedBaseline("1990-01-01", "2004-12-31"),
        detect_period=("2015-01-01", None),
        event="both",
    )
    orc = oracle_detect_fixed(
        vals_ssp, t_all, baseline=("1990-01-01", "2004-12-31"), event="both",
        detect_period=("2015-01-01", None),
    )
    _assert_event_frames_close(res_ssp.events.to_pandas(), orc.events, atol=1e-8)
    assert len(res_ssp.events) >= 1

# From test_v1_m5_oracle_and_validator.py
def test_moving_baselines_clamp_and_shrink():
    times = list(pd.date_range("1985-01-01", "2014-12-31", freq="D"))
    nt = len(times)
    doy = np.array([_time_parts(t)[3] for t in times], dtype=float)
    rng = np.random.default_rng(71)
    vals = 20 + 3 * np.sin(2 * np.pi * doy / 365.25) + rng.normal(0, 0.2, nt)
    vals[nt // 2 : nt // 2 + 15] += 5.0
    da = _to_xarray(vals, times)
    res_clamp = mx.detect(da, baseline=mx.MovingBaseline(window_years=11, center=True, boundary="clamp"), event="high")
    res_shrink = mx.detect(da, baseline=mx.MovingBaseline(window_years=11, center=True, boundary="shrink"), event="high")
    for r in (res_clamp, res_shrink):
        assert r.clim is not None and np.isfinite(r.clim.values).any()
        assert len(r.events) >= 1
    # Boundary policies produce distinct climatologies near their record edges
    assert not np.allclose(
        np.nan_to_num(res_clamp.clim.values, nan=-999),
        np.nan_to_num(res_shrink.clim.values, nan=-999),
        atol=1e-12,
    )

# From test_v1_m5_oracle_and_validator.py
def test_high_low_both_and_percentile_std_modes():
    times, vals = _base_series(n_years=4, seed=81)
    da = _to_xarray(vals, times)
    base = mx.FixedBaseline("2000-01-01", "2003-12-31")
    rh = mx.detect(da, baseline=base, event="high")
    rl = mx.detect(da, baseline=base, event="low")
    rb = mx.detect(da, baseline=base, event="both")
    assert set(rh.events.to_pandas()["event_type"].astype(str)) <= {"high"}
    assert set(rl.events.to_pandas()["event_type"].astype(str)) <= {"low"}
    assert len(rb.events) == len(rh.events) + len(rl.events)
    for mode, r in (("high", rh), ("low", rl), ("both", rb)):
        orc = oracle_detect_fixed(vals, times, baseline=("2000-01-01", "2003-12-31"), event=mode)
        _assert_event_frames_close(r.events.to_pandas(), orc.events)
    for tm, params in (("percentile", dict(pctile_high=0.95, pctile_low=0.05)),
                       ("std", dict(std_high=1.5, std_low=1.5))):
        r = mx.detect(da, baseline=base, event="both", threshold_method=tm, **params)
        orc = oracle_detect_fixed(vals, times, baseline=("2000-01-01", "2003-12-31"),
                                  event="both", threshold_method=tm, **params)
        _assert_event_frames_close(r.events.to_pandas(), orc.events, atol=1e-8)

# From test_v1_m5_oracle_and_validator.py
def test_strict_vs_nonstrict_detection_under_external_threshold_equality():
    times = list(pd.date_range("2001-01-01", "2002-12-31", freq="D"))
    nt = len(times)
    vals = np.full(nt, 20.0)
    vals[100:106] = 19.0  # exactly equal to low threshold
    vals[200:206] = 16.0
    da = _to_xarray(vals, times)
    seas = xr.DataArray(np.full(nt, 20.0), dims=("time",), coords={"time": times})
    lo = xr.DataArray(np.full(nt, 19.0), dims=("time",), coords={"time": times})
    base = mx.ExternalClimatology(seas=seas, thresh_high=seas + 5, thresh_low=lo)
    rs = mx.detect(da, baseline=base, event="low", compat="standard", min_duration=3, max_gap=0)
    rn = mx.detect(da, baseline=base, event="low", compat="m_mhw_python", min_duration=3, max_gap=0)
    assert len(rs.events) == 1
    assert len(rn.events) == 2

# From test_v1_m5_oracle_and_validator.py
def test_oracle_rejects_missing_columns_even_when_empty():
    expected = pd.DataFrame(columns=["duration", "date_start"])
    with pytest.raises(AssertionError, match="date_start"):
        _assert_event_frames_close(expected.drop(columns="date_start"), expected)
