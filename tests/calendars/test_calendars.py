"""Tests for CMIP6 cftime calendars, post-2262 dates, 5-digit years, monthly frequency, and timestamp dedup."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import xarray as xr

import marine_extremes as mx
from marine_extremes import calendar
from marine_extremes.calendar import (
    SUPPORTED_CALENDARS,
    build_period_mask,
    date_to_ymd_key,
    dates_to_yyyymmdd,
    encode_time_axis,
    validate_calendar,
)
from tests.support.synthetic import make_grid_da, make_series


@pytest.mark.parametrize(
    "calendar_name,expected_year_len",
    [
        ("noleap", 365),
        ("360_day", 360),
        ("all_leap", 366),
        ("proleptic_gregorian", 366),
    ],
)
def test_cmip6_cftime_calendars(calendar_name, expected_year_len):
    n_years = 15
    t_idx = xr.date_range("2000-01-01", periods=n_years * expected_year_len, freq="D", calendar=calendar_name, use_cftime=True)
    rng = np.random.default_rng(77)
    vals = 20.0 + 3.0 * np.sin(2.0 * np.pi * np.arange(t_idx.size) / expected_year_len)
    noise = rng.normal(0.0, 0.5, size=t_idx.size)
    ar = np.zeros_like(noise)
    for t in range(1, t_idx.size):
        ar[t] = 0.8 * ar[t - 1] + noise[t]
    da = xr.DataArray(vals + ar, dims=("time",), coords={"time": t_idx}, name="tos")

    res = mx.detect(
        da,
        event="both",
        baseline=mx.FixedBaseline("2000-01-01", "2014-12-30"),
    )
    assert res.clim is not None
    assert res.clim.sizes["doy"] == expected_year_len
    assert res.metadata["calendar"] == calendar_name
    assert len(res.events) > 5


def test_monthly_frequency_jacox_mode():
    # 30 years of monthly SST with an explicit 3-month El Nino warm anomaly
    dates = pd.date_range("1991-01-01", "2020-12-01", freq="MS")
    rng = np.random.default_rng(55)
    months = dates.month.to_numpy()
    sst = 22.0 + 3.0 * np.sin(2.0 * np.pi * (months - 1) / 12.0) + rng.normal(0.0, 0.3, size=dates.size)
    # Inject a clear 3-month warm event in 2015-10..2015-12
    sst[24 * 12 + 9 : 24 * 12 + 12] += 3.5
    da = xr.DataArray(sst, dims=("time",), coords={"time": dates}, name="sst")

    res = mx.detect(da, event="high", freq="monthly")
    assert res.clim is not None
    assert res.clim.sizes["doy"] == 12
    df = res.events.to_pandas()
    assert len(df) >= 1
    hit = df[(df["date_start"] <= "2015-10-01") & (df["date_end"] >= "2015-12-01")]
    assert len(hit) == 1
    assert hit["duration"].iloc[0] >= 3


def test_i2_calendar_guards_post2262_and_360day_consistency(tmp_path: Path):
    # NaT rejected
    t_nat = np.array(["2000-01-01", "NaT", "2000-01-03"], dtype="datetime64[ns]")
    with pytest.raises(ValueError, match="NaT"):
        mx.detect(np.ones(3), time=t_nat, baseline=mx.FixedThreshold(threshold_high=2.0))

    # Non-monotonic rejected
    t_rev = pd.to_datetime(["2000-01-02", "2000-01-01", "2000-01-03"])
    with pytest.raises(ValueError, match="strictly increasing"):
        mx.detect(np.ones(3), time=t_rev, baseline=mx.FixedThreshold(threshold_high=2.0))

    # Feb 29 in noleap rejected
    t_leap = pd.date_range("2000-02-27", "2000-03-02", freq="D")
    with pytest.raises(ValueError, match="February 29"):
        mx.detect(np.ones(t_leap.size), time=t_leap, calendar="noleap", baseline=mx.FixedThreshold(threshold_high=2.0))

    # 8-digit YYYYMMDD date boundary accepted; junk prefix rejected
    da = make_grid_da()
    r8 = mx.detect(da, baseline=("20000101", "20021231"))
    assert len(r8.events) > 0
    with pytest.raises(ValueError, match="Could not parse date string"):
        mx.detect(da, baseline=("not-2000-01-01", "2002-12-31"))

    # Post-2262 datetime64[s] round-trips without overflow
    t_far = np.arange(np.datetime64("2295-01-01", "s"), np.datetime64("2297-01-01", "s"), np.timedelta64(1, "D"))
    vals_far = np.full(t_far.size, 20.0)
    vals_far[50:60] = 26.0
    nc_far = tmp_path / "far_2295.nc"
    with mx.detect(vals_far, time=t_far, baseline=mx.FixedThreshold(threshold_high=23.0, climatology=20.0), out=nc_far) as rf:
        assert len(rf.events) == 1
        assert str(rf.events.to_pandas()["date_start"].iloc[0]).startswith("2295-")

    # 360_day consistent string date dtype across cells with and without Feb 30
    import cftime

    t360 = np.array([cftime.Datetime360Day(y, m, d) for y in range(2000, 2003) for m in range(1, 13) for d in range(1, 31)], dtype=object)
    v360 = np.full((t360.size, 2), 20.0)
    v360[54:62, 0] = 26.0   # crosses Feb 25..Mar 2 including Feb 30
    v360[100:108, 1] = 26.0  # pure April (valid Gregorian dates too)
    da360 = xr.DataArray(v360, dims=("time", "site"), coords={"time": t360, "site": [0, 1]})
    nc360 = tmp_path / "c360.nc"
    with mx.detect(da360, baseline=mx.FixedThreshold(threshold_high=23.0, climatology=20.0), out=nc360) as r360:
        d0 = r360.events.isel(site=0)["date_start"].dtype
        d1 = r360.events.isel(site=1)["date_start"].dtype
        assert d0 == d1
        assert pd.api.types.is_string_dtype(d1)


def test_r2_cross_2262_multitile_schema_and_lazy_consistency(tmp_path: Path):
    dates = np.arange(np.datetime64("2260-01-01", "s"), np.datetime64("2264-12-31", "s"), np.timedelta64(1, "D"))
    vals = np.full((dates.size, 3, 2), 20.0)
    # Tile 0 cell: event in 2260; middle cell: event crossing 2261-12-31 -> 2262-01-06; last cell: event in 2263
    i_2260 = int(np.where(dates == np.datetime64("2260-06-01", "s"))[0][0])
    i_cross = int(np.where(dates == np.datetime64("2261-12-28", "s"))[0][0])
    i_2263 = int(np.where(dates == np.datetime64("2263-06-01", "s"))[0][0])
    vals[i_2260 : i_2260 + 8, 0, 0] = 26.0
    vals[i_cross : i_cross + 10, 1, 0] = 26.0
    vals[i_2263 : i_2263 + 8, 2, 1] = 26.0
    da = xr.DataArray(vals, dims=("time", "lat", "lon"), coords={"time": dates, "lat": [0.0, 1.0, 2.0], "lon": [0.0, 1.0]})

    # Force multiple tiles via small memory_limit in-memory AND Parquet/NetCDF streaming
    r_mem = mx.detect(da, baseline=mx.FixedThreshold(threshold_high=23.0, climatology=20.0), memory_limit="200KB")
    df_mem = r_mem.events.to_pandas()
    assert len(df_mem) == 3
    assert df_mem["date_start"].dtype == df_mem["date_end"].dtype

    pq_p = tmp_path / "cross2262.parquet"
    r_pq = mx.detect(da, baseline=mx.FixedThreshold(threshold_high=23.0, climatology=20.0), memory_limit="200KB", out=pq_p)
    assert len(r_pq.events) == 3

    nc_p = tmp_path / "cross2262.nc"
    with mx.detect(da, baseline=mx.FixedThreshold(threshold_high=23.0, climatology=20.0), memory_limit="200KB", out=nc_p) as r_nc:
        d0 = r_nc.events.isel(lat=0, lon=0)["date_start"].dtype
        d2 = r_nc.events.isel(lat=2, lon=1)["date_start"].dtype
        assert d0 == d2


def test_r2_validations_5digit_year_julian_monthly_clim_active_and_parquet_csr(tmp_path: Path):
    da = make_grid_da(shape=(2, 3))

    # Missing required thresholds rejected
    with pytest.raises(ValueError, match="pctile_high"):
        mx.detect(da, event="high", pctile_high=None)
    with pytest.raises(ValueError, match="threshold_high"):
        mx.detect(da, event="high", baseline=mx.FixedThreshold())
    with pytest.raises(ValueError, match="thresh_high"):
        mx.detect(da, event="high", baseline=mx.ExternalClimatology(seas=np.zeros((2, 3, 366))))

    # Oversized ExternalClimatology spatial dim rejected (no silent truncation)
    big_clim = xr.DataArray(np.full((5, 5, 366), 20.0), dims=("lat", "lon", "doy"))
    with pytest.raises(ValueError, match="length 5, expected 2"):
        mx.detect(da, baseline=mx.ExternalClimatology(seas=big_clim, thresh_high=big_clim + 2.0))

    # Mismatched FixedThreshold ndarray rejected even when shape happens to match a single tile
    with pytest.raises(ValueError, match="does not match spatial_shape"):
        mx.detect(da, baseline=mx.FixedThreshold(threshold_high=np.full((1, 1), 23.0)), memory_limit="20KB")

    # ISO string with fractional seconds & Z suffix accepted
    r_iso = mx.detect(da, baseline=("2000-01-01T00:00:00.000000000", "2002-12-31T23:59:59Z"))
    assert len(r_iso.events) > 0

    # freq="monthly" rejects daily timestamps in the same month
    with pytest.raises(ValueError, match="monthly"):
        mx.detect(da, freq="monthly")

    # 5-digit year dates_to_yyyymmdd must NOT truncate day
    assert int(dates_to_yyyymmdd(np.array(["10000-01-13"]))[0]) == 100000113

    # detrend_linear with < 2 valid points returns NaN (not raw un-detrended values)
    t3 = pd.date_range("2000-01-01", periods=3, freq="D")
    r_1pt = mx.detect(np.array([np.nan, 25.0, np.nan]), time=t3, baseline=mx.DetrendedBaseline(method="linear"))
    assert np.all(np.isnan(r_1pt.clim.values))
    assert np.isnan(float(r_1pt.trend["slope_per_step"].values))

    # Active mask when FixedBaseline is far from detect_period (non-union read) still computes clim
    d_long = pd.date_range("1990-01-01", "2019-12-31", freq="D")
    v_long = np.full((d_long.size, 2, 2), 20.0)
    v_long[d_long >= pd.Timestamp("2018-01-01"), 0, 0] = np.nan
    da_long = xr.DataArray(v_long, dims=("time", "lat", "lon"), coords={"time": d_long, "lat": [0.0, 1.0], "lon": [0.0, 1.0]})
    r_sep = mx.detect(da_long, baseline=("1990-01-01", "1992-12-31"), detect_period=("2018-01-01", "2019-12-31"))
    assert np.all(np.isfinite(r_sep.clim.isel(lat=0, lon=0).values))

    # compute_climatology honors base.clim_data
    da_alt = da + 10.0
    c_ext = mx.compute_climatology(da, baseline=mx.FixedBaseline("2000-01-01", "2002-12-31", clim_data=da_alt))
    assert float(c_ext["seas"].mean().values) > 25.0

    # Stale/corrupt marine_extremes_csr footer is rejected at the CSR trust boundary;
    # legacy Parquet files without a CSR footer still rebuild offsets safely from pixel_idx.
    import pyarrow.parquet as pq

    pq_orig = tmp_path / "orig.parquet"
    mx.detect(da, baseline=("2000-01-01", "2002-12-31"), out=pq_orig)
    pf = pq.ParquetFile(pq_orig)
    tbl = pq.read_table(pq_orig)
    assert tbl.num_rows > 1
    filtered = tbl.slice(0, 1)
    pq_stale = tmp_path / "stale_csr.parquet"
    with pq.ParquetWriter(pq_stale, filtered.schema) as pw:
        pw.write_table(filtered)
        pw.add_key_value_metadata(pf.metadata.metadata)  # stale CSR claiming > 1 rows!
    with pytest.raises(ValueError, match="does not match event count"):
        mx.EventCatalog.open(pq_stale)
    pq_legacy = tmp_path / "legacy_no_csr.parquet"
    legacy_meta = {k: v for k, v in (pf.metadata.metadata or {}).items() if k != b"marine_extremes_csr"}
    with pq.ParquetWriter(pq_legacy, filtered.schema) as pw:
        pw.write_table(filtered)
        pw.add_key_value_metadata(legacy_meta)
    cat_legacy = mx.EventCatalog.open(pq_legacy)
    assert len(cat_legacy) == 1
    assert int(cat_legacy.grid_offsets[-1]) == 1


def test_multi_agency_timestamps_and_daily_dedup(tmp_path: Path) -> None:
    import datetime as dt

    cftime = pytest.importorskip("cftime")

    # 1. Noon 12:00:00 input keeps 12:00:00 on intensity_ts.coords['time'], while event dates are uniform midnight across formats
    t_noon = pd.date_range("2000-01-01 12:00:00", periods=40, freq="D")
    vals = np.full(40, 20.0, dtype=np.float64)
    vals[10:18] = 25.0
    th = mx.FixedThreshold(threshold_high=23.0, climatology=20.0)

    r_mem = mx.detect(vals, time=t_noon, baseline=th)
    df_mem = r_mem.events.to_pandas()
    assert df_mem["date_start"].dtype == np.dtype("datetime64[ns]")
    assert df_mem["date_start"].iloc[0] == pd.Timestamp("2000-01-11")

    for ext in ("out.nc", "out.parquet", "out.zarr", "out.csv"):
        p = tmp_path / ext
        with mx.detect(vals, time=t_noon, baseline=th, out=p) as r_out:
            df_out = r_out.events.to_pandas()
            assert df_out["date_start"].dtype == df_mem["date_start"].dtype
            assert df_out["date_start"].iloc[0] == df_mem["date_start"].iloc[0]
            assert df_out["date_end"].iloc[0] == df_mem["date_end"].iloc[0]
            if r_out.intensity_ts is not None:
                assert pd.Timestamp(r_out.intensity_ts.coords["time"].values[0]).hour == 12
        with mx.open(p) as r_re:
            assert r_re.events.to_pandas()["date_start"].dtype == df_mem["date_start"].dtype

    # 2. Timezone-aware UTC DatetimeIndex & Python tz-aware datetime list
    t_utc = pd.date_range("2001-01-01", periods=40, freq="D", tz="UTC")
    assert len(mx.detect(vals, time=t_utc, baseline=th).events) == 1
    t_py_utc = [dt.datetime(2001, 1, 1, 12, tzinfo=dt.UTC) + dt.timedelta(days=i) for i in range(40)]
    r_py_utc = mx.detect(vals, time=t_py_utc, baseline=th)
    assert len(r_py_utc.events) == 1
    assert r_py_utc.events.to_pandas()["date_start"].iloc[0] == pd.Timestamp("2001-01-11")

    # 3. datetime64[s], [D], undecoded CF numeric coords, 8-digit YYYYMMDD ints, ISO strings (incl >2262)
    t_s = np.arange(np.datetime64("2002-01-01", "s"), np.datetime64("2002-02-10", "s"), np.timedelta64(1, "D"))
    assert len(mx.detect(vals, time=t_s, baseline=th).events) == 1

    da_cf_num = xr.DataArray(
        vals,
        dims=("time",),
        coords={"time": xr.DataArray(np.arange(40, dtype=np.float64), dims=("time",), attrs={"units": "days since 2000-01-01", "calendar": "noleap"})},
    )
    r_cf_num = mx.detect(da_cf_num, baseline=th)
    assert r_cf_num.metadata["calendar"] == "noleap"
    assert r_cf_num.events.to_pandas()["date_start"].iloc[0] == "2000-01-11"

    da_cf_greg = xr.DataArray(
        vals,
        dims=("time",),
        coords={"time": xr.DataArray(np.arange(40, dtype=np.float64), dims=("time",), attrs={"units": "days since 2000-01-01", "calendar": "standard"})},
    )
    assert mx.detect(da_cf_greg, baseline=th).events.to_pandas()["date_start"].iloc[0] == pd.Timestamp("2000-01-11")

    t_ymd = np.array([int((pd.Timestamp("2000-01-01") + pd.Timedelta(days=i)).strftime("%Y%m%d")) for i in range(40)], dtype=np.int32)
    assert mx.detect(vals, time=t_ymd, baseline=th).events.to_pandas()["date_start"].iloc[0] == pd.Timestamp("2000-01-11")

    t_str_far = [f"2295-01-{1 + i:02d}" for i in range(25)]
    assert str(mx.detect(vals[:25], time=t_str_far, baseline=th).events.to_pandas()["date_start"].iloc[0]).startswith("2295-01-11")

    t_str_5y = [f"10000-01-{1 + i:02d}" for i in range(25)]
    assert str(mx.detect(vals[:25], time=t_str_5y, baseline=th).events.to_pandas()["date_start"].iloc[0]).startswith("10000-01-11")

    t_mixed_tz = [f"2000-01-{1 + i:02d}T12:00:00{'+00:00' if i % 2 == 0 else '+02:00'}" for i in range(25)]
    assert len(mx.detect(vals[:25], time=t_mixed_tz, baseline=th).events) == 1

    t_pre70 = pd.date_range("1950-06-01 12:00:00", periods=40, freq="D")
    r_pre70 = mx.detect(vals, time=t_pre70, baseline=th)
    assert r_pre70.events.to_pandas()["date_start"].iloc[0] == pd.Timestamp("1950-06-11")
    assert pd.Timestamp(r_pre70.intensity_ts.coords["time"].values[0]).hour == 12

    # 4. Invalid numeric coords & sub-daily duplicate calendar day under freq="daily" raise clean ValueError
    with pytest.raises(ValueError, match="CF '<unit> since ...'"):
        mx.detect(vals, time=np.arange(40, dtype=np.float64), baseline=th)
    with pytest.raises(ValueError, match="CF '<unit> since ...'"):
        mx.detect(vals[:2], time=np.array([20000230, 20000231]), baseline=th)
    t_6h = pd.date_range("2000-01-01", periods=40, freq="6h")
    with pytest.raises(ValueError, match="unique calendar dates"):
        mx.detect(vals, time=t_6h, baseline=th, freq="daily")
    assert cftime is not None


@pytest.mark.parametrize("calendar, dates", [
    ("360_day", [20010229, 20010230, 20010301]),
    ("360_day", [20000130, 20000201]),
    ("noleap", [20000228, 20000301]),
    ("all_leap", [20010228, 20010229, 20010301]),
])
def test_numeric_model_dates_roundtrip(calendar, dates):
    from marine_extremes.calendar import cf_days_to_time, encode_time_axis, time_to_cf_days

    cal = encode_time_axis(dates, calendar=calendar)
    days, units, name = time_to_cf_days(cal.raw_time)
    assert name == calendar
    np.testing.assert_equal(np.diff(days), 1)
    np.testing.assert_equal(encode_time_axis(cf_days_to_time(days, units, name)).ymd_keys, dates)


@pytest.mark.parametrize("calendar", ["standard", "360_day"])
@pytest.mark.parametrize("offset", ["+01:99", "-0160", "+24"])
def test_invalid_iso_offset_rejected_before_normalization(calendar, offset):
    from marine_extremes.calendar import encode_time_axis

    times = np.array([f"2000-01-01T00:00:00{offset}"])
    with pytest.raises(ValueError, match="timezone offset"):
        encode_time_axis(times, freq="daily", calendar=calendar)


@pytest.mark.parametrize("offset", ["+08", "+0800", "+08:00"])
def test_extended_year_iso_offset_crosses_year(offset):
    from marine_extremes.calendar import encode_time_axis

    cal = encode_time_axis(np.array([f"12000-01-01T00:00:00{offset}"]), freq="daily")
    assert cal.raw_time[0] == np.datetime64("11999-12-31T16:00:00")

@pytest.mark.parametrize("cal", ["standard", "noleap"])
def test_reject_calendar_grid_mismatch(cal):
    ref = make_series([0., 1.], xr.date_range("2001", periods=2, calendar="360_day", use_cftime=True))
    target = make_series([2., 2.], xr.date_range("2001", periods=2, calendar=cal, use_cftime=True))
    for base in (mx.FixedBaseline(clim_data=ref), mx.MovingBaseline(clim_data=ref),
                 mx.ExternalClimatology.from_dataset(mx.compute_climatology(ref))):
        with pytest.raises(ValueError, match="incompatible"):
            mx.detect(target, baseline=base)

def test_reference_epoch_and_coordinate_identity():
    data = make_series(np.ones(25))
    reference = make_series(np.zeros(25), np.arange(25))

    def hashes(epoch, axis="T"):
        reference.time.attrs.update(units=f"days since {epoch}", axis=axis)
        with mx.detect(data, baseline=mx.FixedBaseline(clim_data=reference)) as result:
            return result.metadata["baseline_hash"], result.metadata["experiment_hash"]

    january = hashes("2000-01-01")
    for other in (hashes("2000-07-01"), hashes("2000-01-01", "t")):
        assert all(a != b for a, b in zip(january, other, strict=True))

@pytest.mark.l1
@pytest.mark.parametrize("calendar", sorted(SUPPORTED_CALENDARS))
def test_s07_supported_calendars_encode_dates(calendar):
    cal = encode_time_axis(["2001-01-01", "2001-01-02", "2001-01-03"], calendar=calendar)
    assert cal.calendar == calendar
    expected = 360 if calendar == "360_day" else (365 if calendar in ("noleap", "365_day") else 366)
    assert cal.year_len == expected

def test_s07_alias_families_validate():
    assert validate_calendar("gregorian") == "gregorian"
    assert validate_calendar(" Standard ") == "standard"
    assert validate_calendar("365_day") == "365_day"
    assert validate_calendar("366_day") == "366_day"
    assert validate_calendar(None) is None

@pytest.mark.parametrize("bad", ["bogus", "", "gregorianish", 360, True])
def test_s07_rejects_unknown_calendar_with_supported_list(bad):
    with pytest.raises(ValueError, match="Supported calendars") as exc:
        encode_time_axis(["2001-01-01", "2001-01-02"], calendar=bad)
    assert "360_day" in str(exc.value)
    assert "proleptic_gregorian" in str(exc.value)

def test_s07_rejects_conflicting_explicit_and_cf_calendar():
    da = xr.DataArray(
        np.array([0.0, 1.0]),
        dims="time",
        attrs={"units": "days since 2001-01-01", "calendar": "360_day"},
    )
    with pytest.raises(ValueError, match="conflicts with CF metadata calendar"):
        encode_time_axis(da, calendar="noleap")

def test_s07_rejects_unknown_cf_calendar():
    da = xr.DataArray(
        np.array([0.0, 1.0]),
        dims="time",
        attrs={"units": "days since 2001-01-01", "calendar": "bogus"},
    )
    with pytest.raises(ValueError, match="Unsupported CF metadata calendar"):
        encode_time_axis(da)

def test_calendar_declarations_agree():
    dates = xr.DataArray(np.array(["2000-02-28", "2000-03-01"], dtype="datetime64[D]"), attrs={"calendar": "noleap"})
    cal = encode_time_axis(dates)
    assert cal.calendar == "noleap" and cal.doys.tolist() == [59, 60]
    dates.encoding["calendar"] = "360_day"
    with pytest.raises(ValueError, match="conflicts"):
        encode_time_axis(dates)
    with pytest.raises(ValueError, match="February 29"):
        encode_time_axis(xr.DataArray([np.datetime64("2000-02-29")], attrs={"calendar": "noleap"}))
    dates = xr.DataArray(xr.date_range("2001", periods=2, calendar="noleap", use_cftime=True), attrs={"calendar": "360_day"})
    with pytest.raises(ValueError, match="conflicts"):
        encode_time_axis(dates)

@pytest.mark.parametrize("calendar_name", ["noleap", "numpy"])
@pytest.mark.parametrize("ext", ["nc", "mat", "npz", "csv"])
def test_negative_year_export_and_period(tmp_path, calendar_name, ext):
    import cftime

    time = (xr.date_range(cftime.DatetimeNoLeap(-50, 1, 1), periods=14, calendar="noleap", use_cftime=True)
            if calendar_name == "noleap" else np.arange("-0050-01-01", "-0050-01-15", dtype="datetime64[D]").astype("datetime64[s]"))
    data = xr.DataArray(np.full(14, 10.), dims="time", coords={"time": time}, name="sst")
    path = tmp_path / f"events.{ext}"
    with mx.detect(data, baseline=mx.FixedThreshold(5.), out=path) as result:
        assert result.events.to_entries().period.tolist() == ["-00500101/-00500114"]
    with mx.open(path) as reopened:
        entries = reopened.events.to_entries()
        assert entries.date_start.tolist() == [-500101]
        assert entries.date_end.tolist() == [-500114]
        assert reopened.events.aggregate("year").year.tolist() == [-50]
        assert reopened.events.aggregate("season").season.tolist() == ["DJF"]
        if ext != "csv":
            np.testing.assert_array_equal(encode_time_axis(reopened.intensity_ts.time).ymd_keys,
                                          encode_time_axis(time).ymd_keys)
    with mx.detect(data, baseline=mx.FixedThreshold(5.), detect_period=("-0050-01-02", "-0050-01-10")) as result:
        assert result.events.to_entries().period.tolist() == ["-00500102/-00500110"]


def test_negative_year_entries_sort_within_and_across_years(tmp_path):
    time = np.arange("-0051-12-23", "-0050-01-22", dtype="datetime64[D]").astype("datetime64[s]")
    data = xr.DataArray(np.tile([10.] * 6 + [0.] * 4, 3), dims="time", coords={"time": time})
    path = tmp_path / "entries.csv"
    with mx.detect(data, baseline=mx.FixedThreshold(5.), out=path, out_format="csv_entries"):
        pass
    assert pd.read_csv(path).period.tolist() == [
        "-00511223/-00511228", "-00500102/-00500107", "-00500112/-00500117",
    ]


def test_negative_year_keys_legacy_and_chronology():
    from marine_extremes.catalog import _filter_events_df

    iso = ["-0051-12-31", "-0050-01-01", "-0050-01-02"]
    for cal in (None, "noleap"):
        assert encode_time_axis(iso, calendar=cal).years.tolist() == [-51, -50, -50]
    keys = [-508769, -499899, -499898]
    assert [date_to_ymd_key(s) for s in iso] == keys
    assert calendar.yyyymmdd_to_dates(np.array(keys), calendar="noleap").to_pylist() == iso
    assert calendar.yyyymmdd_to_dates(dates_to_yyyymmdd(iso), calendar="noleap").to_pylist() == iso
    frame = pd.DataFrame({"date_start": iso})
    selected = _filter_events_df(frame, event_type_norm=None, min_duration=None, min_category=None,
                                 start_key=date_to_ymd_key("-00500101"), end_key=keys[-1])
    assert selected.date_start.tolist() == iso[1:]


def test_r1_s05_and_s06_non_gregorian_iso_and_bce_datetime64() -> None:
    cal = encode_time_axis(['2001-02-28', '2001-02-29', '2001-02-30'], calendar='360_day')
    assert cal.calendar == '360_day'
    assert cal.days.tolist() == [28, 29, 30]
    cal_all = encode_time_axis(['2001-02-28', '2001-02-29', '2001-03-01'], calendar='all_leap')
    assert cal_all.days.tolist() == [28, 29, 1]
    cal_jul = encode_time_axis(['1900-02-28', '1900-02-29', '1900-03-01'], calendar='julian')
    assert cal_jul.days.tolist() == [28, 29, 1]
    key = date_to_ymd_key(np.datetime64('-0001-01-01', 'D'))
    assert key == -10000 + 101
    cal_bce = encode_time_axis(np.array([np.datetime64('-0001-01-01', 'D'), np.datetime64('-0001-01-02', 'D')]))
    mask = build_period_mask(cal_bce, start=np.datetime64('-0001-01-01', 'D'), end=np.datetime64('-0001-01-01', 'D'))
    assert mask.tolist() == [1, 0]

def test_r2_10_360_day_iso_offset_preserves_microseconds_and_normalizes_utc() -> None:
    info = calendar.encode_time_axis(
        np.array(["2001-02-30T00:30:00.123456+01:00"]), calendar="360_day"
    )
    value = info.raw_time[0]
    assert (value.year, value.month, value.day) == (2001, 2, 29)
    assert (value.hour, value.minute, value.second, value.microsecond) == (23, 30, 0, 123456)

@pytest.mark.parametrize("offset", ["+00:00", "+00", "Z", "-00:00"])
def test_r2_10_noleap_iso_zero_offsets_are_accepted(offset: str) -> None:
    info = calendar.encode_time_axis(np.array([f"2001-01-01T00:00:00{offset}"]), calendar="noleap")
    value = info.raw_time[0]
    assert (value.year, value.month, value.day, value.hour, value.microsecond) == (2001, 1, 1, 0, 0)


def test_period_clipping_warns_only_outside_requested_precision():
    import warnings

    time = xr.DataArray(pd.date_range("2001-01-15", periods=3, freq="D"), dims="time")
    cal = encode_time_axis(time, freq="daily", calendar=None)
    for start, end in (("1998-01-01", None), (None, "2001-01-18")):
        with pytest.warns(UserWarning, match="clipped to available data"):
            assert cal.extract_period_slice(start, end) == slice(0, 3)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert cal.extract_period_slice(2001, "2001-01") == slice(0, 3)
        with pytest.raises(ValueError, match="zero time steps"):
            cal.extract_period_slice(1990, 1991)
