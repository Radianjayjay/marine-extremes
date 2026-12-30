from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import marine_extremes as mx
from marine_extremes.calendar import date_to_ymd_key


def test_python_date_axis_in_zarr(tmp_path):
    import datetime as dt
    # Python datetime.date time axis writes cleanly to .zarr
    py_dates = np.array([dt.date(2000, 1, 1) + dt.timedelta(days=i) for i in range(400)], dtype=object)
    v = np.full(400, 20.0)
    v[50:60] = 26.0
    zp = tmp_path / "pydate.zarr"
    with mx.detect(v, time=py_dates, baseline=mx.FixedThreshold(threshold_high=23.0, climatology=20.0), out=zp) as rz:
        assert len(rz.events) == 1


def test_cf_epoch_and_gregorian_reform_in_mat(tmp_path):
    import cftime

    from marine_extremes.calendar import cf_days_to_time
    # cf_days_to_time respects non-1970 units and pre-1582 standard/gregorian Julian dates
    t_1900 = cf_days_to_time(np.array([0.0, 1.0]), "days since 1900-01-01 00:00:00", "proleptic_gregorian")
    assert (t_1900[0].year, t_1900[0].month, t_1900[0].day) == (1900, 1, 1)
    t_1500 = np.array([cftime.DatetimeGregorian(1500, 2, 27) + __import__("datetime").timedelta(days=i) for i in range(15)], dtype=object)
    v_1500 = np.full(15, 20.0)
    v_1500[1:8] = 26.0
    mat_1500 = tmp_path / "g1500.mat"
    with mx.detect(v_1500, time=t_1500, baseline=mx.FixedThreshold(threshold_high=23.0, climatology=20.0), out=mat_1500) as r_1500:
        t_out = r_1500.intensity_ts.coords["time"].values
        assert (t_out[2].year, t_out[2].month, t_out[2].day) == (1500, 2, 29)


def test_invalid_cftime_values_and_date_bounds():
    import cftime
    # cftime array with np.float32("nan") raises clean ValueError; bool date bound rejected
    t_bad = np.array([cftime.DatetimeNoLeap(2000, 1, 1), np.float32("nan")], dtype=object)
    with pytest.raises(ValueError, match="missing/NaT"):
        mx.detect(np.ones(2), time=t_bad, baseline=mx.FixedThreshold(threshold_high=2.0))
    with pytest.raises(TypeError, match="bool"):
        date_to_ymd_key(True)


def test_julian_leap_day_string_columns_in_csv(tmp_path):
    import cftime
    # CSV reopen keeps uniform string date dtype across date_start/peak/end on julian 1900-02-29
    t_jul = np.array([cftime.DatetimeJulian(1900, 2, 25) + __import__("datetime").timedelta(days=i) for i in range(15)], dtype=object)
    v_jul = np.full(15, 20.0)
    v_jul[1:9] = 26.0
    v_jul[4] = 30.0  # peak on 1900-02-29
    csv_jul = tmp_path / "jul1900.csv"
    mx.detect(v_jul, time=t_jul, baseline=mx.FixedThreshold(threshold_high=23.0, climatology=20.0), out=csv_jul)
    df_jul = mx.EventCatalog.open(csv_jul).to_pandas()
    assert df_jul["date_start"].dtype == df_jul["date_peak"].dtype == df_jul["date_end"].dtype
    assert pd.api.types.is_string_dtype(df_jul["date_start"].dtype)


@pytest.mark.parametrize("offset", [pd.Timedelta("250ms"), pd.Timedelta("125us"), pd.Timedelta("17ns")])
def test_subsecond_time_coordinates_roundtrip_and_compound_across_formats(
    tmp_path: Path, offset: pd.Timedelta
) -> None:
    import xarray as xr

    t = pd.date_range("2001-01-01", periods=8) + offset
    da = xr.DataArray(
        np.full((8, 2, 2), 2.0, dtype=np.float64),
        dims=("time", "lat", "lon"),
        coords={"time": t, "lat": [0.0, 1.0], "lon": [5.0, 6.0]},
        name="sst",
    )
    expected = da.time.values.astype("datetime64[ns]")
    paths: dict[str, Path] = {}
    for ext in ("npz", "nc", "mat", "zarr"):
        p = tmp_path / f"sub.{ext}"
        with mx.detect(da, baseline=mx.FixedThreshold(1.0), return_diagnostics=True, out=p) as res:
            np.testing.assert_array_equal(res.intensity_ts.time.values.astype("datetime64[ns]"), expected)
        paths[ext] = p
        with mx.open(p) as reopened:
            np.testing.assert_array_equal(reopened.intensity_ts.time.values.astype("datetime64[ns]"), expected)

    # Cross-format compound_events must accept NetCDF + Zarr, NPZ + Zarr, and MAT + Zarr.
    with mx.open(paths["zarr"]) as right:
        for ext in ("nc", "npz", "mat"):
            with mx.open(paths[ext]) as left:
                comp = mx.compound_events(left, right, left_event="high", right_event="high")
                assert int(comp["overlap"].sum()) == 4 * 8


def test_signed_iso_preserves_fraction_and_offset():
    from marine_extremes.calendar import _parse_iso_strings_to_dt64

    parsed = _parse_iso_strings_to_dt64(["-0050-01-01T12:34:56.123456", "-0050-01-01T14:34:56.123457+02:00"])
    expected = np.array(["-0050-01-01T12:34:56.123456", "-0050-01-01T12:34:56.123457"], dtype="datetime64[us]")
    np.testing.assert_array_equal(parsed, expected)


def test_subsecond_cftime_roundtrip_across_formats(tmp_path: Path) -> None:
    import cftime
    import xarray as xr

    times = np.array([cftime.DatetimeNoLeap(2001, 1, d, 0, 0, 0, 250000) for d in range(1, 9)], dtype=object)
    da = xr.DataArray(
        np.full((8, 2), 2.0, dtype=np.float64),
        dims=("time", "x"),
        coords={"time": times, "x": [0, 1]},
        name="sst",
    )
    for ext in ("npz", "nc", "mat", "zarr"):
        p = tmp_path / f"cftime_sub.{ext}"
        with mx.detect(da, baseline=mx.FixedThreshold(1.0), return_diagnostics=True, out=p) as res:
            assert res.intensity_ts.time.values[0].microsecond == 250000
        with mx.open(p) as reopened:
            assert reopened.intensity_ts.time.values[0].microsecond == 250000

    # Preserve both whole and fractional seconds in a negative year.
    neg_times = np.array([cftime.DatetimeNoLeap(-50, 1, d, 10, 1, 0, 0 if d == 1 else 123456) for d in range(1, 9)])
    da_neg = xr.DataArray(
        np.full((8, 2), 2.0, dtype=np.float64),
        dims=("time", "x"),
        coords={"time": neg_times, "x": [0, 1]},
        name="sst",
    )
    for ext in ("npz", "nc", "mat", "zarr"):
        p = tmp_path / f"cftime_neg.{ext}"
        with mx.detect(da_neg, baseline=mx.FixedThreshold(1.0), return_diagnostics=True, out=p):
            pass
        with mx.open(p) as reopened:
            np.testing.assert_array_equal(reopened.intensity_ts.time.values, neg_times)

    # Numeric CF time with subsecond offset and Zarr region subsecond equality check.
    from marine_extremes.calendar import coerce_time_for_zarr
    from marine_extremes.sharding.region import _time_coords_equal

    cf_t = xr.DataArray(
        np.arange(8, dtype=np.float64) + 0.25 / 86_400.0,
        dims=("time",),
        attrs={"units": "days since 2001-01-01 00:00:00", "calendar": "proleptic_gregorian"},
    )
    da_cf = xr.DataArray(np.full((8, 2), 2.0), dims=("time", "x"), coords={"time": cf_t, "x": [0, 1]}, name="sst")
    with mx.detect(da_cf, baseline=mx.FixedThreshold(1.0), return_diagnostics=True) as r_cf:
        assert r_cf.intensity_ts.time.values[0] == np.datetime64("2001-01-01T00:00:00.250000000", "ns")

    neg_sub = np.array([np.datetime64("-0050-01-01T10:01:00.250", "ms")])
    coerced = coerce_time_for_zarr(neg_sub)
    assert coerced[0].microsecond == 250000
    assert not _time_coords_equal(
        np.array([np.datetime64("2001-01-01T00:00:00.123", "ms")]),
        np.array([np.datetime64("2001-01-01T00:00:00.124000", "us")]),
    )
    assert not _time_coords_equal(
        np.array([cftime.DatetimeNoLeap(2001, 1, 1, 0, 0, 0, 0)], dtype=object),
        np.array([cftime.DatetimeNoLeap(2001, 1, 1, 0, 0, 0, 100)], dtype=object),
    )
