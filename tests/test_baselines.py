"""Tests for FixedBaseline, DetrendedBaseline, FixedThreshold, and ExternalClimatology."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import xarray as xr

import marine_extremes as mx
from conftest import make_grid as _make_grid
from conftest import make_grid_da as _make_grid_da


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


def test_external_clim_data_cross_scenario_and_external_climatology_reuse():
    # Historical (1985-2004) -> detect on SSP future (2050-2069), fixing detectc.m:141-142 bug!
    hist = _synthetic_grid(n_years=20, start_year=1985, shape=(2, 2), slope_per_year=0.0, seed=31)
    future = _synthetic_grid(n_years=20, start_year=2050, shape=(2, 2), slope_per_year=0.0, seed=32) + 1.5

    res_cross = mx.detect(
        future,
        event="both",
        baseline=mx.FixedBaseline(start="1985-01-01", end="2004-12-31", clim_data=hist),
    )
    # Reuse standalone compute_climatology via ExternalClimatology -> identical events
    clim_ds = mx.compute_climatology(hist, baseline=mx.FixedBaseline("1985-01-01", "2004-12-31"))
    res_reuse = mx.detect(
        future,
        event="both",
        baseline=mx.ExternalClimatology.from_dataset(clim_ds),
    )
    pd.testing.assert_frame_equal(res_cross.events.to_pandas(), res_reuse.events.to_pandas())

    # Moving ExternalClimatology (year, doy) reuse
    mov_ds = mx.compute_climatology(
        hist,
        baseline=mx.MovingBaseline(window_years=11, center=True, boundary="clamp"),
    )
    res_mov_direct = mx.detect(
        hist,
        event="high",
        baseline=mx.MovingBaseline(window_years=11, center=True, boundary="clamp"),
    )
    res_mov_reuse = mx.detect(
        hist,
        event="high",
        baseline=mx.ExternalClimatology.from_dataset(mov_ds),
    )
    pd.testing.assert_frame_equal(res_mov_direct.events.to_pandas(), res_mov_reuse.events.to_pandas())


def test_fixed_threshold_salinity_extremes():
    # Salinity (PSU) high/low threshold test (e.g., freshening < 32.5, hypersaline > 36.5)
    dates = pd.date_range("2000-01-01", "2000-12-31", freq="D")
    sal = np.full((dates.size, 2), 34.5, dtype=np.float64)
    sal[20:30, 0] = 37.0  # 10-day high salinity extreme at pixel 0
    sal[100:108, 1] = 31.8  # 8-day low salinity extreme at pixel 1
    da = xr.DataArray(sal, dims=("time", "station"), coords={"time": dates, "station": ["S1", "S2"]}, name="sos")

    res = mx.detect(
        da,
        event="both",
        baseline=mx.FixedThreshold(threshold_high=36.0, threshold_low=32.5, climatology=34.5),
        lower_bound=0.0,
    )
    df = res.events.to_pandas()
    assert len(df) == 2
    assert set(df["event_type"]) == {"high", "low"}
    assert df.loc[df["station"] == "S1", "duration"].iloc[0] == 10
    assert df.loc[df["station"] == "S2", "duration"].iloc[0] == 8


def test_b6_fixed_threshold_transposed_and_zonal_and_external_clim(tmp_path: Path):
    dates = pd.date_range("2000-01-01", "2002-12-31", freq="D")
    nt = dates.size
    data = np.full((nt, 2, 3), 20.0, dtype=np.float64)
    data[50:60, 0, 2] = 25.0  # only cell (lat=0, lon=2) exceeds threshold 23
    data[50:60, 1, 0] = 25.0  # cell (lat=1, lon=0)
    da = xr.DataArray(data, dims=("time", "lat", "lon"), coords={"time": dates, "lat": [10.0, 20.0], "lon": [100.0, 110.0, 120.0]})

    # 1. Transposed (lon, lat) FixedThreshold
    th_grid = np.array([[23.0, 23.0, 23.0], [28.0, 28.0, 28.0]])  # (lat, lon): lat=0 thresh=23, lat=1 thresh=28
    th_transposed = xr.DataArray(th_grid.T, dims=("lon", "lat"), coords={"lon": da.lon, "lat": da.lat})
    r_tr = mx.detect(da, baseline=mx.FixedThreshold(threshold_high=th_transposed, climatology=20.0))
    assert len(r_tr.events.isel(lat=0, lon=2)) == 1
    assert len(r_tr.events.isel(lat=1, lon=0)) == 0

    # 2. 1D zonal (lat,) FixedThreshold broadcast across lon
    th_zonal = xr.DataArray([23.0, 28.0], dims=("lat",), coords={"lat": da.lat})
    r_zonal = mx.detect(da, baseline=mx.FixedThreshold(threshold_high=th_zonal, climatology=20.0))
    assert len(r_zonal.events.isel(lat=0, lon=2)) == 1
    assert len(r_zonal.events.isel(lat=1, lon=0)) == 0

    # 3. ExternalClimatology with (lat, lon, doy, year) dim order
    years = np.array([2000, 2001, 2002], dtype=np.int32)
    doys = np.arange(1, 367, dtype=np.int32)
    seas_yd = xr.DataArray(np.full((2, 3, 3, 366), 20.0), dims=("lat", "lon", "year", "doy"), coords={"lat": da.lat, "lon": da.lon, "year": years, "doy": doys})
    hi_yd = xr.DataArray(np.full((2, 3, 3, 366), 23.0), dims=("lat", "lon", "year", "doy"), coords={"lat": da.lat, "lon": da.lon, "year": years, "doy": doys})
    hi_yd.loc[dict(year=2000)] = 23.0
    hi_yd.loc[dict(year=2001)] = 30.0
    r_yd1 = mx.detect(da, baseline=mx.ExternalClimatology(seas=seas_yd, thresh_high=hi_yd))
    r_yd2 = mx.detect(
        da,
        baseline=mx.ExternalClimatology(
            seas=seas_yd.transpose("lat", "lon", "doy", "year"),
            thresh_high=hi_yd.transpose("lat", "lon", "doy", "year"),
        ),
    )
    pd.testing.assert_frame_equal(r_yd1.events.to_pandas(), r_yd2.events.to_pandas())

    # 4. ExternalClimatology with time dim + detect_period subset
    seas_t = xr.DataArray(np.full((2, 3, nt), 20.0), dims=("lat", "lon", "time"), coords={"lat": da.lat, "lon": da.lon, "time": dates})
    hi_t = xr.DataArray(np.full((2, 3, nt), 23.0), dims=("lat", "lon", "time"), coords={"lat": da.lat, "lon": da.lon, "time": dates})
    r_time = mx.detect(
        da,
        baseline=mx.ExternalClimatology(seas=seas_t, thresh_high=hi_t),
        detect_period=("2000-01-01", "2000-12-31"),
    )
    assert len(r_time.events) == 2

    # 5. Loading "clim" directly from a detect() .nc file
    det_nc = tmp_path / "det_clim.nc"
    gda = _make_grid_da()
    with mx.detect(gda, baseline=("2000-01-01", "2002-12-31"), out=det_nc):
        pass
    r_reuse = mx.detect(
        gda,
        baseline=mx.ExternalClimatology(seas=det_nc, thresh_high=det_nc),
    )
    assert len(r_reuse.events) > 0


def test_i1_external_clim_data_validation():
    da = _make_grid_da(shape=(2, 3))
    da_wrong_shape = _make_grid_da(shape=(3, 2))
    with pytest.raises(ValueError, match="does not match"):
        mx.detect(da, baseline=mx.FixedBaseline(clim_data=da_wrong_shape))

    import cftime

    t360 = np.array([cftime.Datetime360Day(y, m, d) for y in range(2000, 2003) for m in range(1, 13) for d in range(1, 31)], dtype=object)
    da_360 = xr.DataArray(np.full((t360.size, 2, 3), 20.0), dims=("time", "lat", "lon"), coords={"time": t360, "lat": da.lat, "lon": da.lon})
    with pytest.raises(ValueError, match="incompatible"):
        mx.detect(da, baseline=mx.FixedBaseline(clim_data=da_360))


def test_arch_fused_detrend_f32_multitile_and_eager_year_doy_and_disk_chunk_save(tmp_path: Path):
    # Fused 1-trip DetrendedBaseline on f32 + multi-tile matches f64 closely (no f64->f32->f64 round-trip)
    da = _make_grid_da(shape=(3, 2))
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


def test_fixed_baseline_shared_slice_zero_copy_matches_external_clim() -> None:
    da = _make_grid(n_years=5, n_lat=5, n_lon=6)
    # Shared-slice path (_clim_in_det=True): clim 2002-2004 inside det 2001-2005
    b_shared = mx.FixedBaseline(start="2002-01-01", end="2004-12-31")
    # External clim path (_clim_in_det=False): forces separate clim_data copy
    b_ext = mx.FixedBaseline(start="2002-01-01", end="2004-12-31", clim_data=da)

    with mx.detect(da, event="both", baseline=b_shared, compat="m_mhw", return_valid_count=True) as r1:
        with mx.detect(da, event="both", baseline=b_ext, compat="m_mhw", return_valid_count=True) as r2:
            pd.testing.assert_frame_equal(r1.events.to_pandas(), r2.events.to_pandas())
            np.testing.assert_array_equal(
                np.isnan(r1.clim.values), np.isnan(r2.clim.values)
            )
            np.testing.assert_allclose(r1.clim.values, r2.clim.values, rtol=0.0, atol=0.0, equal_nan=True)
            np.testing.assert_allclose(r1.thresh_high.values, r2.thresh_high.values, rtol=0.0, atol=0.0, equal_nan=True)
            np.testing.assert_allclose(r1.thresh_low.values, r2.thresh_low.values, rtol=0.0, atol=0.0, equal_nan=True)
            np.testing.assert_array_equal(r1.n_valid.values, r2.n_valid.values)


def test_fixed_baseline_non_subset_clim_and_rust_bounds_validation() -> None:
    from marine_extremes import _core

    da = _make_grid(n_years=5, n_lat=3, n_lon=4)
    # detect_period (2003-2005) is narrower than clim baseline (2001-2004) -> _clim_in_det=False.
    b_full = mx.FixedBaseline(start="2001-01-01", end="2004-12-31")
    b_ext = mx.FixedBaseline(start="2001-01-01", end="2004-12-31", clim_data=da)
    with mx.detect(da, event="both", baseline=b_full, detect_period=("2003-01-01", "2005-12-31"), return_valid_count=True) as r1:
        with mx.detect(da, event="both", baseline=b_ext, detect_period=("2003-01-01", "2005-12-31"), return_valid_count=True) as r2:
            pd.testing.assert_frame_equal(r1.events.to_pandas(), r2.events.to_pandas())
            np.testing.assert_allclose(r1.clim.values, r2.clim.values, rtol=0.0, atol=0.0, equal_nan=True)
            np.testing.assert_array_equal(r1.n_valid.values, r2.n_valid.values)

    # Rust FixedPlan.run_tile rejects ambiguous clim_data + clim_slice bounds and invalid bounds.
    yrs = np.full(10, 2001, dtype=np.int32)
    doys = np.arange(1, 11, dtype=np.uint16)
    in_p = np.ones(10, dtype=np.uint8)
    plan = _core.FixedPlan(yrs, doys, in_p, 366, 0.9, 0.1, 1, 1, 0.0, "type7", "interp_59_61", "omit", det_doys=doys)
    arr = np.ones((1, 10), dtype=np.float64)
    idx = np.array([0], dtype=np.int64)
    with pytest.raises(ValueError, match="Cannot pass clim_slice_start/clim_slice_stop"):
        plan.run_tile(arr, arr, idx, 1, clim_slice_start=0, clim_slice_stop=10)
    with pytest.raises(ValueError, match="clim_slice bounds invalid"):
        plan.run_tile(None, arr, idx, 1, clim_slice_start=2, clim_slice_stop=10)
    with pytest.raises(ValueError, match="required when clim_data is None"):
        plan.run_tile(None, arr, idx, 1)


def test_external_time_labels_must_follow_detection_order():
    time = pd.date_range("2000-01-01", periods=366)
    data = xr.DataArray(np.full(366, 2.), dims="time", coords={"time": time})
    for dim, labels in (("time", time), ("doy", np.arange(1, 367))):
        sea = xr.DataArray(np.zeros(366), dims=dim, coords={dim: labels})
        threshold = sea.copy(data=np.repeat([0., 4.], 183))
        with pytest.raises(ValueError, match="coordinate"):
            mx.detect(data, baseline=mx.ExternalClimatology(sea, threshold[::-1]))
    short = data[5:25] - 1
    with mx.detect(data, detect_period=(time[5], time[24]), baseline=mx.ExternalClimatology(short, short)) as r:
        assert len(r.events) == 1
    with pytest.raises(ValueError, match="coordinate"):
        mx.detect(data, detect_period=(time[6], time[25]), baseline=mx.ExternalClimatology(short, short))
    for labels in ([2000, 2000], [2000.5], [2000 + 2**32]):
        years = sea.expand_dims(year=labels)
        with pytest.raises(ValueError, match="year"):
            mx.detect(data, baseline=mx.ExternalClimatology(years, years))
    for labels in ([2000.0], ["2000"]):
        years = sea.expand_dims(year=labels)
        with mx.detect(data, baseline=mx.ExternalClimatology(years, years)) as result:
            assert len(result.events) == 1


@pytest.mark.parametrize("encoding", ["integer", "iso", "cf"])
def test_external_time_labels_use_the_same_decoder_as_input(encoding):
    dates = pd.date_range("2001-01-01", periods=8)
    time = {
        "integer": dates.strftime("%Y%m%d").astype(int),
        "iso": dates.strftime("%Y-%m-%d"),
        "cf": xr.Variable("time", np.arange(8), attrs={"units": "days since 2001-01-01"}),
    }[encoding]
    data = xr.DataArray(np.full(8, 3.), dims="time", coords={"time": time})
    with mx.detect(data, baseline=mx.ExternalClimatology(data * 0, data - 1)) as result:
        assert len(result.events) == 1
    shifted = data.assign_coords(time=dates + pd.Timedelta(days=1))
    with pytest.raises(ValueError, match="coordinate"):
        mx.detect(data, baseline=mx.ExternalClimatology(data, shifted))


def test_external_float32_converts_only_the_tile(monkeypatch):
    from marine_extremes.baselines import _extract_external_clim_tile, _validate_and_broadcast_spatial
    from marine_extremes.streaming import iter_spatial_tiles

    dims, shape = ("cell",), (10,)
    tile = next(iter_spatial_tiles(dims, shape, 2))
    curves = np.ones((10, 12), dtype=np.float32)
    threshold = curves[:, 0]
    asarray = np.asarray

    def guard(obj, dtype=None, **kw):
        if obj is curves or obj is threshold:
            assert dtype is None
        return asarray(obj, dtype=dtype, **kw)

    monkeypatch.setattr(np, "asarray", guard)
    for arr in (
        _extract_external_clim_tile(curves, tile, dims, shape, ("doy",), (12,)),
        _validate_and_broadcast_spatial(threshold, tile, dims, shape, 12),
    ):
        assert arr.dtype == np.float64 and arr.shape == (2, 12)
        np.testing.assert_equal(arr, 1)


@pytest.mark.parametrize("base", [mx.FixedBaseline(), mx.DetrendedBaseline(), mx.MovingBaseline(window_years=3)])
def test_flat_climatology_shard_checks_full_output_budget(base):
    data = _synthetic_grid(n_years=2, shape=(2, 3))
    with pytest.raises(MemoryError, match="GiB.*memory_limit.*clim_out="):
        mx.compute_climatology(data, baseline=base, shard=(0, 3), memory_limit=40_000)
