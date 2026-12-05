"""Tests for MovingBaseline windows, boundary policies, compact runs, and incremental parity."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import xarray as xr

import marine_extremes as mx


def _synthetic_grid(
    n_years: int = 35,
    start_year: int = 1982,
    shape: tuple[int, ...] = (2, 3),
    slope_per_year: float = 0.0,
    seed: int = 7,
) -> xr.DataArray:
    rng = np.random.default_rng(seed)
    dates = pd.date_range(f"{start_year}-01-01", f"{start_year + n_years - 1}-12-31", freq="D")
    nt = dates.size
    doy = dates.dayofyear.to_numpy()
    t_years = np.arange(nt, dtype=np.float64) / 365.25
    seasonal = 16.0 + 4.0 * np.sin(2.0 * np.pi * (doy - 40) / 365.25)

    n_pix = int(np.prod(shape))
    data = np.empty((nt, n_pix), dtype=np.float64)
    for p in range(n_pix):
        eps = rng.normal(0.0, 0.5, size=nt)
        ar = np.zeros(nt)
        for t in range(1, nt):
            ar[t] = 0.8 * ar[t - 1] + eps[t]
        data[:, p] = seasonal + slope_per_year * t_years + ar + 0.5 * p

    dims = ("time", *[f"d{i}" for i in range(len(shape))])
    if len(shape) == 2:
        dims = ("time", "lat", "lon")
        coords = {
            "time": dates,
            "lat": np.linspace(-40.0, -39.0, shape[0]),
            "lon": np.linspace(145.0, 147.0, shape[1]),
        }
    else:
        coords = {"time": dates, **{d: np.arange(n) for d, n in zip(dims[1:], shape, strict=False)}}
    return xr.DataArray(data.reshape((nt, *shape)), dims=dims, coords=coords, name="sst")


def _make_grid_da(
    start: str = "2000-01-01",
    end: str = "2004-12-31",
    shape: tuple[int, int] = (2, 3),
    seed: int = 11,
) -> xr.DataArray:
    rng = np.random.default_rng(seed)
    dates = pd.date_range(start, end, freq="D")
    nt = dates.size
    doy = dates.dayofyear.to_numpy()
    data = 18.0 + 3.0 * np.sin(2.0 * np.pi * doy / 365.25)[:, None, None] + rng.normal(0.0, 0.4, (nt, *shape))
    # Inject strong heatwave in June 2003
    s0 = int(np.where(dates == pd.Timestamp("2003-06-05"))[0][0])
    data[s0 : s0 + 12, :, :] += 5.0
    return xr.DataArray(
        data,
        dims=("time", "lat", "lon"),
        coords={"time": dates, "lat": [10.0 + i for i in range(shape[0])], "lon": [120.0 + j for j in range(shape[1])]},
        name="sst",
    )


def _make_grid(n_years: int = 5, n_lat: int = 6, n_lon: int = 8, seed: int = 42) -> xr.DataArray:
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2001-01-01", f"{2000 + n_years}-12-31", freq="D")
    n_t = len(dates)
    doy = dates.dayofyear.to_numpy(dtype=np.float64)
    seasonal = 15.0 + 4.0 * np.sin(2.0 * np.pi * doy / 365.25)
    vals = (
        seasonal[:, None, None]
        + rng.normal(0.0, 1.2, size=(n_t, n_lat, n_lon))
        + np.linspace(0.0, 0.8, n_t)[:, None, None]
    ).astype(np.float32)
    # Inject clear MHW and MCS spells and one all-NaN land pixel.
    vals[180:195, 1, 2] += 6.0
    vals[520:535, 1, 2] -= 6.0
    vals[:, 0, 0] = np.nan
    return xr.DataArray(
        vals,
        dims=("time", "lat", "lon"),
        coords={
            "time": dates,
            "lat": np.linspace(-10.0, 10.0, n_lat, dtype=np.float32),
            "lon": np.linspace(120.0, 140.0, n_lon, dtype=np.float32),
        },
        name="sst",
        attrs={"units": "Celsius"},
    )


@pytest.mark.parametrize("window_years", [11, 31])
def test_moving_baseline_custom_windows_match_exact_fixed_slices(window_years):
    da = _synthetic_grid(n_years=40, start_year=1982, shape=(1, 2), slope_per_year=0.05, seed=21)
    res_mov = mx.detect(
        da,
        event="both",
        baseline=mx.MovingBaseline(window_years=window_years, center=True, boundary="clamp"),
    )
    assert res_mov.clim is not None
    assert res_mov.clim.dims == ("lat", "lon", "year", "doy")
    assert res_mov.clim.sizes["year"] == 40

    # Verify interior year 2005 uses exact centered window [2005 - half, 2005 + half]
    half = (window_years - 1) // 2
    y_check = 2005
    ref_clim_2005 = mx.compute_climatology(
        da,
        baseline=mx.FixedBaseline(f"{y_check - half}-01-01", f"{y_check + half}-12-31"),
    )
    np.testing.assert_allclose(
        res_mov.clim.sel(year=y_check).values,
        ref_clim_2005["seas"].values,
        rtol=1e-12,
        atol=1e-12,
    )
    np.testing.assert_allclose(
        res_mov.thresh_high.sel(year=y_check).values,
        ref_clim_2005["thresh_high"].values,
        rtol=1e-12,
        atol=1e-12,
    )

    # Verify clamped boundary year 1982 uses [1982, 1982 + window_years - 1]
    ref_clim_1982 = mx.compute_climatology(
        da,
        baseline=mx.FixedBaseline("1982-01-01", f"{1982 + window_years - 1}-12-31"),
    )
    np.testing.assert_allclose(
        res_mov.clim.sel(year=1982).values,
        ref_clim_1982["seas"].values,
        rtol=1e-12,
        atol=1e-12,
    )

    # Verify shrink boundary differs at edge year 1982 (uses [1982, 1982 + half])
    res_shrink = mx.compute_climatology(
        da,
        baseline=mx.MovingBaseline(window_years=window_years, center=True, boundary="shrink"),
    )
    ref_shrink_1982 = mx.compute_climatology(
        da,
        baseline=mx.FixedBaseline("1982-01-01", f"{1982 + half}-12-31"),
    )
    np.testing.assert_allclose(
        res_shrink["seas"].sel(year=1982).values,
        ref_shrink_1982["seas"].values,
        rtol=1e-12,
        atol=1e-12,
    )


def test_r2_heatwaver_no_future_leak_and_shrink_window():
    # HeatwaveRSeries must NOT wrap 1980-01-01 to 2009-12-31 in MovingBaseline OR 1982-01-01 to 2012-01-01 in FixedBaseline
    dates = pd.date_range("1980-01-01", "2009-12-31", freq="D")
    vals = np.full(dates.size, 15.0)
    vals[dates >= pd.Timestamp("2009-01-01")] = 100.0
    da = xr.DataArray(vals, dims=("time",), coords={"time": dates})

    r_mov = mx.detect(
        da,
        baseline=mx.MovingBaseline(window_years=11, center=True, boundary="clamp"),
        compat="heatwaveR",
        detect_period=("1980-01-01", "1985-12-31"),
    )
    assert float(r_mov.clim.sel(year=1980, doy=1).values) == pytest.approx(15.0)

    r_fix = mx.detect(
        da,
        baseline=mx.FixedBaseline("1980-01-01", "2008-12-31"),
        compat="heatwaveR",
        smooth_width=1,
        detect_period=("1980-01-01", "1985-12-31"),
    )
    # 2009-01-01..05 buffer must NOT wrap into DOY 1 (1980-01-01 left tail)
    assert float(r_fix.clim.sel(doy=1).values) == pytest.approx(15.0)

    # MovingBaseline(window_years=31, boundary="shrink") on 20-year data (1990-2009):
    # year 1990 window must be [1990, 2005] (16 years), NOT [1990, 2000] (11 years)
    d20 = pd.date_range("1990-01-01", "2009-12-31", freq="D")
    v20 = np.where(d20.year <= 2000, 10.0, 20.0)
    c20 = mx.compute_climatology(
        xr.DataArray(v20, dims=("time",), coords={"time": d20}),
        baseline=mx.MovingBaseline(window_years=31, center=True, boundary="shrink"),
        smooth_width=1,
        window_half_width=0,
    )
    # For 1990: 11 years at 10.0 + 5 years (2001..2005) at 20.0 -> mean = (110 + 100) / 16 = 13.125
    assert float(c20["seas"].sel(year=1990, doy=15).values) == pytest.approx(13.125)


@pytest.mark.parametrize("compat", ["m_mhw", "standard", "heatwaveR"])
def test_moving_baseline_compact_runs_and_zero_alloc_parity(compat: str) -> None:
    da = _make_grid(n_years=6, n_lat=4, n_lon=5)
    base = mx.MovingBaseline(window_years=3, center=True, boundary="clamp")
    clim_ds = mx.compute_climatology(da, baseline=base, compat=compat, return_valid_count=True)

    with mx.detect(
        da, event="both", baseline=base, compat=compat, return_clim=True, return_valid_count=True
    ) as r_with_clim:
        with mx.detect(da, event="both", baseline=base, compat=compat, return_clim=False) as r_no_clim:
            pd.testing.assert_frame_equal(r_with_clim.events.to_pandas(), r_no_clim.events.to_pandas())
            np.testing.assert_allclose(
                r_with_clim.clim.values, clim_ds["seas"].values, rtol=0.0, atol=0.0, equal_nan=True
            )
            np.testing.assert_allclose(
                r_with_clim.thresh_high.values, clim_ds["thresh_high"].values, rtol=0.0, atol=0.0, equal_nan=True
            )
            np.testing.assert_allclose(
                r_with_clim.thresh_low.values, clim_ds["thresh_low"].values, rtol=0.0, atol=0.0, equal_nan=True
            )
            np.testing.assert_array_equal(r_with_clim.n_valid.values, clim_ds["n_valid"].values)


def test_indexed_rows_and_moving_incremental_parity(tmp_path: Path) -> None:
    rng = np.random.default_rng(42)
    dates = pd.date_range("2000-01-01", "2014-12-31", freq="D")
    nt = len(dates)
    doy = dates.dayofyear.to_numpy()
    seasonal = 16.0 + 4.5 * np.sin(2.0 * np.pi * doy / 365.25)
    arr = np.empty((nt, 4, 5), dtype=np.float32)
    for j in range(4):
        for i in range(5):
            if (j + i) % 3 == 0:
                arr[:, j, i] = np.nan  # land pixels interspersed
            else:
                trend = 0.0002 * np.arange(nt)
                arr[:, j, i] = (seasonal + trend + rng.normal(0, 1.3, nt)).astype(np.float32)
    # Inject seasonal sea-ice NaNs & exact ties on a subset of pixels
    arr[:1500, 0, 1] = np.nan
    arr[500:700, 1, 2] = -1.8

    sic = np.zeros((nt, 4, 5), dtype=np.uint8)
    sic[2000:2600, 2, 3] = 80  # masked out by aux_max=15

    sst_path = tmp_path / "sst.nc"
    sic_path = tmp_path / "sic.nc"
    coords = {"time": dates, "lat": np.arange(4, dtype=np.float32), "lon": np.arange(5, dtype=np.float32)}
    xr.Dataset({"sst": (("time", "lat", "lon"), arr)}, coords=coords).to_netcdf(sst_path)
    xr.Dataset({"sic": (("time", "lat", "lon"), sic)}, coords=coords).to_netcdf(sic_path)

    ds_sst = xr.open_dataset(sst_path)
    ds_sic = xr.open_dataset(sic_path)
    try:
        sst_da = ds_sst["sst"]
        sic_da = ds_sic["sic"]
        mask = mx.build_mask(
            sst_da,
            aux=sic_da,
            aux_max=15,
            aux_nan_as_valid=True,
            valid_range=(-5.0, 45.0),
        )
        assert isinstance(mask, mx.LazyMask)

        # Compare direct tile read vs open_spool (time_first + posix_fallocate + transpose_into)
        # across FixedBaseline (sub-period + full), DetrendedBaseline, and MovingBaseline (clamp + shrink, type5 + type7).
        baselines = [
            ("fixed_full", mx.FixedBaseline("2000-01-01", "2010-12-31"), None, "standard", "percentile"),
            ("fixed_sub", mx.FixedBaseline("2000-01-01", "2008-12-31"), ("2006-01-01", "2014-12-31"), "m_mhw", "percentile"),
            ("detrend", mx.DetrendedBaseline("linear", "2000-01-01", "2010-12-31"), None, "standard", "percentile"),
            ("mov_clamp", mx.MovingBaseline(window_years=5, center=True, boundary="clamp"), None, "standard", "percentile"),
            ("mov_shrink_mhw", mx.MovingBaseline(window_years=5, center=True, boundary="shrink"), ("2003-01-01", "2012-12-31"), "m_mhw", "percentile"),
            ("mov_oliver", mx.MovingBaseline(window_years=5, center=True, boundary="clamp"), None, "oliver", "percentile"),
            ("mov_std", mx.MovingBaseline(window_years=5, center=True, boundary="clamp"), None, "standard", "std"),
        ]

        with mx.open_spool(sst_da, mask=mask, working_dtype="float32", spool_dir=tmp_path) as sp:
            for label, base, det_per, compat, tm in baselines:
                kw = dict(
                    event="both",
                    baseline=base,
                    detect_period=det_per,
                    compat=compat,
                    threshold_method=tm,
                    working_dtype="float32",
                    return_clim=True,
                    return_valid_count=True,
                )
                r_tile = mx.detect(sst_da, mask=mask, io_strategy="tile", **kw)
                r_sp = mx.detect(sp, **kw)
                pd.testing.assert_frame_equal(
                    r_sp.events.to_pandas(), r_tile.events.to_pandas(), check_exact=True
                )
                for attr in ("clim", "thresh_high", "thresh_low", "n_valid"):
                    a_tile = getattr(r_tile, attr)
                    a_sp = getattr(r_sp, attr)
                    assert a_tile is not None and a_sp is not None
                    np.testing.assert_array_equal(a_sp.values, a_tile.values, err_msg=f"{label}:{attr}")
    finally:
        ds_sst.close()
        ds_sic.close()
