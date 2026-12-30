from __future__ import annotations

from pathlib import Path

import dask.array as da_dask
import numpy as np
import pandas as pd
import pytest
import xarray as xr

import marine_extremes as mx


def _make_synthetic_grid(n_years: int = 8, n_lat: int = 2, n_lon: int = 3) -> xr.DataArray:
    time = pd.date_range("2000-01-01", periods=n_years * 365, freq="D")
    rng = np.random.default_rng(42)
    doy = time.dayofyear.to_numpy()
    base = 18.0 + 4.0 * np.sin(2.0 * np.pi * doy / 365.0)
    data = np.broadcast_to(base[:, None, None], (len(time), n_lat, n_lon)).copy()
    data += rng.normal(0.0, 0.25, size=data.shape)
    idx_ev = np.where((time >= "2003-07-01") & (time <= "2003-07-12"))[0]
    data[idx_ev, 0, 0] += 4.0
    data[idx_ev, 1, 2] += 4.0
    return xr.DataArray(
        data,
        dims=("time", "lat", "lon"),
        coords={"time": time, "lat": [-30.0, -31.0][:n_lat] if n_lat <= 2 else np.arange(n_lat, dtype=float), "lon": [140.0, 141.0, 142.0][:n_lon] if n_lon <= 3 else np.arange(n_lon, dtype=float)},
        name="sst",
        attrs={"units": "degC"},
    )


def test_detect_and_clim_static_mask_variants_and_coord_alignment(tmp_path: Path) -> None:
    arr = _make_synthetic_grid()

    # 1. Reversed DataArray mask coordinates must align by label (matching arr.where)
    lat_mask_rev = xr.DataArray([False, True], dims=("lat",), coords={"lat": [-31.0, -30.0]})
    ref = mx.detect(arr.where(lat_mask_rev), event="both", baseline=("2000-01-01", "2004-12-31"))
    got = mx.detect(arr, event="both", baseline=("2000-01-01", "2004-12-31"), mask=lat_mask_rev)
    pd.testing.assert_frame_equal(got.events.to_pandas(), ref.events.to_pandas())
    np.testing.assert_allclose(got.intensity_ts.values, ref.intensity_ts.values, equal_nan=True)
    assert np.all(got.daily_category_ts.sel(lat=-31.0).values == mx.CATEGORY_MISSING)

    # 2. Static numpy array & compute_climatology
    np_mask = np.array([[True, False, True], [False, True, False]], dtype=bool)
    clim_got = mx.compute_climatology(arr, baseline=("2000-01-01", "2004-12-31"), mask=np_mask)
    clim_ref = mx.compute_climatology(arr.where(xr.DataArray(np_mask, dims=("lat", "lon"))), baseline=("2000-01-01", "2004-12-31"))
    np.testing.assert_allclose(clim_got["seas"].values, clim_ref["seas"].values, equal_nan=True)

    # 3. MATLAB time-last ndarray & 0D scalar bool masks (True keeps all, False masks all)
    ml_vals = np.transpose(arr.values, (1, 2, 0))
    ml_got = mx.detect(ml_vals, time=arr.coords["time"].values, mask=np_mask, baseline=("2000-01-01", "2004-12-31"))
    da_ref = mx.detect(arr, mask=xr.DataArray(np_mask, dims=("lat", "lon")), baseline=("2000-01-01", "2004-12-31"))
    assert len(ml_got.events) == len(da_ref.events)
    assert len(mx.detect(arr, mask=np.array(False)).events) == 0
    assert len(mx.detect(arr, mask=np.array(True)).events) == len(mx.detect(arr).events)

    # 4. External clim_data (Fixed & Moving) inherits static spatial mask
    clim_src = _make_synthetic_grid()
    ext_got = mx.detect(arr, baseline=mx.FixedBaseline("2000-01-01", "2004-12-31", clim_data=clim_src), mask=lat_mask_rev)
    ext_ref = mx.detect(arr.where(lat_mask_rev), baseline=mx.FixedBaseline("2000-01-01", "2004-12-31", clim_data=clim_src.where(lat_mask_rev)))
    pd.testing.assert_frame_equal(ext_got.events.to_pandas(), ext_ref.events.to_pandas())

    mov_ext = mx.detect(arr, baseline=mx.MovingBaseline(3, center=True, clim_data=clim_src), mask=lat_mask_rev)
    mov_ref = mx.detect(arr.where(lat_mask_rev), baseline=mx.MovingBaseline(3, center=True, clim_data=clim_src.where(lat_mask_rev)))
    pd.testing.assert_frame_equal(mov_ext.events.to_pandas(), mov_ref.events.to_pandas())

    # 5. Fast-skip output invariants on NetCDF and Zarr (full all-False and partial all-False tiles)
    nc_in = tmp_path / "grid.nc"
    arr.to_dataset().to_netcdf(nc_in)
    all_false = xr.DataArray(np.zeros((2, 3), dtype=bool), dims=("lat", "lon"))
    for ext_sfx in ("nc", "zarr"):
        out_empty = tmp_path / f"empty.{ext_sfx}"
        with mx.detect(nc_in, var="sst", mask=all_false, memory_limit="50KB", out=out_empty) as res_empty:
            assert len(res_empty.events) == 0
            assert np.all(res_empty.events.count_map().values == 0)
            assert np.all(res_empty.daily_category_ts.values == mx.CATEGORY_MISSING)
            assert np.all(np.isnan(res_empty.intensity_ts.values))
            assert np.all(np.isnan(res_empty.clim.values))
        with mx.open(out_empty) as reopened:
            assert len(reopened.events) == 0
            assert np.all(reopened.daily_category_ts.values == mx.CATEGORY_MISSING)
    # Partial all-False tile check (mask only lat=-30 row on NetCDF tiled streaming)
    part_out = tmp_path / "partial.nc"
    with mx.detect(nc_in, var="sst", mask=lat_mask_rev, memory_limit="50KB", out=part_out) as res_part:
        assert np.all(res_part.daily_category_ts.sel(lat=-31.0).values == mx.CATEGORY_MISSING)
        assert int(res_part.events.count_map().sel(lat=-31.0).values.sum()) == 0


def test_4d_depth_and_time_varying_mask_across_all_baselines(tmp_path: Path) -> None:
    arr = _make_synthetic_grid(n_years=6)
    rng = np.random.default_rng(7)
    tmask = xr.DataArray(rng.random(arr.shape) > 0.15, dims=arr.dims, coords=arr.coords)
    tmask.loc["2003-07-04":"2003-07-09", -30.0, 140.0] = False

    masked_arr = arr.where(tmask)
    specs = [
        mx.FixedBaseline("2000-01-01", "2004-12-31"),
        mx.DetrendedBaseline("linear", start="2000-01-01", end="2004-12-31"),
        mx.MovingBaseline(window_years=3, center=True, boundary="clamp"),
        mx.FixedThreshold(threshold_high=20.0, threshold_low=15.0, climatology=18.0),
        mx.ExternalClimatology.from_dataset(mx.compute_climatology(arr, baseline=("2000-01-01", "2004-12-31"))),
    ]
    for spec in specs:
        got = mx.detect(arr, event="both", baseline=spec, mask=tmask)
        ref = mx.detect(masked_arr, event="both", baseline=spec)
        pd.testing.assert_frame_equal(got.events.to_pandas(), ref.events.to_pandas())
        np.testing.assert_allclose(got.intensity_ts.values, ref.intensity_ts.values, equal_nan=True)

    # 1D station time-varying mask & 4D depth grid with 2D spatial mask
    s1 = arr.isel(lat=0, lon=0, drop=True)
    m1 = tmask.isel(lat=0, lon=0, drop=True).values
    pd.testing.assert_frame_equal(
        mx.detect(s1, mask=m1).events.to_pandas(),
        mx.detect(s1.where(xr.DataArray(m1, dims=("time",)))).events.to_pandas(),
    )

    arr_4d = xr.concat([arr, arr - 1.0], dim=pd.Index([5.0, 50.0], name="depth")).transpose("time", "depth", "lat", "lon")
    m_2d = xr.DataArray([[True, False, True], [False, True, False]], dims=("lat", "lon"), coords={"lat": arr.coords["lat"], "lon": arr.coords["lon"]})
    r4 = mx.detect(arr_4d, mask=m_2d, baseline=("2000-01-01", "2004-12-31"))
    r4_ref = mx.detect(arr_4d.where(m_2d), baseline=("2000-01-01", "2004-12-31"))
    pd.testing.assert_frame_equal(r4.events.to_pandas(), r4_ref.events.to_pandas())

    # CI-safe Dask-chunked NetCDF + lazy build_mask streaming across multiple tiles
    nc_in = tmp_path / "dask_ice.nc"
    ice_np = np.full(arr.shape, np.nan, dtype=np.float32)
    ice_np[np.where((arr.coords["time"].values >= np.datetime64("2003-07-01")) & (arr.coords["time"].values <= np.datetime64("2003-07-12")))[0], 0, 0] = 0.50
    xr.Dataset({"sst": arr.astype(np.float32), "ice": (arr.dims, ice_np)}).to_netcdf(nc_in)

    nc_out = tmp_path / "out_stream.nc"
    with xr.open_dataset(nc_in, chunks={"time": 500, "lat": 1, "lon": 2}) as ds_c:
        dask_mask = mx.build_mask(aux=ds_c["ice"], aux_max=0.15, aux_nan_as_valid=True)
        assert isinstance(dask_mask.data, da_dask.Array)
        with mx.detect(ds_c["sst"], mask=dask_mask, out=nc_out, memory_limit="200KB") as r_st:
            r_mem = mx.detect(arr.astype(np.float32).where(dask_mask.compute()))
            pd.testing.assert_frame_equal(r_st.events.to_pandas(), r_mem.events.to_pandas())


@pytest.mark.l1
def test_build_mask_modes_inf_nan_and_coord_alignment() -> None:
    time = pd.date_range("2001-01-01", periods=10, freq="D")
    sst_np = np.full((10, 2, 2), 2.0, dtype=np.float32)
    sst_np[2:4, 0, 0] = np.nan
    sst_np[0:5, 0, 1] = -1.7
    sst_np[:, 1, 0] = np.float32(-1.8)
    sst_np[:, 1, 1] = np.nan
    sst_da = xr.DataArray(sst_np, dims=("time", "lat", "lon"), coords={"time": time, "lat": [70.0, 72.0], "lon": [0.0, 1.0]})

    ice_np = np.full((10, 2, 2), np.nan, dtype=np.float32)
    ice_np[0:5, 0, 1] = 0.40
    ice_np[5, 0, 0] = np.inf
    ice_np[6, 0, 0] = -np.inf
    ice_da = xr.DataArray(ice_np, dims=sst_da.dims, coords=sst_da.coords)

    # One-sided aux bounds MUST reject +/-inf even when aux_nan_as_valid=True or False
    m_aux_hi = mx.build_mask(aux=ice_da, aux_max=0.15, aux_nan_as_valid=True)
    assert bool(m_aux_hi.values[2, 0, 0]) is True
    assert bool(m_aux_hi.values[5, 0, 0]) is False
    assert bool(m_aux_hi.values[6, 0, 0]) is False  # -inf must NOT pass aux_max=0.15!
    assert not np.any(m_aux_hi.values[0:5, 0, 1])

    m_aux_lo = mx.build_mask(aux=ice_da, aux_min=0.0, aux_nan_as_valid=False)
    assert not np.any(m_aux_lo.values[:, 0, 0])  # +inf and NaN rejected

    # One-sided valid_range MUST reject +/-inf while keeping data NaNs unexcluded under scope="pixel"
    inf_arr = np.array([[1.0, 1.0, np.inf], [1.0, np.nan, -np.inf]])  # (time=2, loc=3)
    m_vr = mx.build_mask(inf_arr, valid_range=(-1.75, None))
    assert np.array_equal(m_vr[:, 0], [True, True])
    assert np.array_equal(m_vr[:, 1], [True, True])  # NaN kept unexcluded
    assert np.array_equal(m_vr[:, 2], [False, False])  # +inf & -inf excluded!

    # Reversed coords in DataArray aligned even when len(conds) == 1 or len(conds) > 1
    ice_rev = ice_da.sel(lat=[72.0, 70.0])
    m_single_rev = mx.build_mask(sst_da, aux=ice_rev, aux_max=0.15, aux_nan_as_valid=True)
    assert list(m_single_rev.coords["lat"].values) == [70.0, 72.0]
    m_multi_rev = mx.build_mask(sst_da, aux=ice_rev, aux_max=0.15, aux_nan_as_valid=True, valid_range=(-1.75, 35.0))
    assert list(m_multi_rev.coords["lat"].values) == [70.0, 72.0]

    # Mode 2 & 3: exclude_value, max_excluded_fraction, and MATLAB time_dim=-1 on NumPy
    m_val_px = mx.build_mask(sst_da, exclude_value=-1.8, scope="pixel", max_excluded_fraction=0.0)
    assert bool(m_val_px.values[0, 0]) is True
    assert bool(m_val_px.values[1, 1]) is True
    assert bool(m_val_px.values[1, 0]) is False

    ml_sst = np.transpose(sst_np, (1, 2, 0))  # (lat, lon, time)
    m_ml_px = mx.build_mask(ml_sst, exclude_value=-1.8, scope="pixel", time_dim=-1)
    assert m_ml_px.shape == (2, 2) and bool(m_ml_px[0, 0]) is True and bool(m_ml_px[1, 0]) is False

    # Lazy Dask preservation
    d_sst = sst_da.chunk({"time": 5, "lat": 1, "lon": 1})
    d_ice = ice_da.chunk({"time": 5, "lat": 1, "lon": 1})
    m_lazy = mx.build_mask(d_sst, aux=d_ice, aux_max=0.15, aux_nan_as_valid=np.bool_(True), valid_range=(-1.75, None))
    assert isinstance(m_lazy.data, da_dask.Array)
    m_lazy_px = mx.build_mask(d_sst, aux=d_ice, aux_max=0.15, aux_nan_as_valid=True, scope="pixel", max_excluded_fraction=0.1)
    assert isinstance(m_lazy_px.data, da_dask.Array)
    d_ice_u8 = xr.DataArray(da_dask.full(sst_da.shape, 255, chunks=(5, 1, 1), dtype=np.uint8), dims=sst_da.dims, coords=sst_da.coords)
    m_lazy_na = mx.build_mask(d_sst, aux=d_ice_u8, aux_max=15, aux_inclusive="left", aux_na_value=255, aux_nan_as_valid=True)
    assert isinstance(m_lazy_na.data, da_dask.Array)
    assert bool(m_lazy_na.compute().all())


@pytest.mark.parametrize("depth", [False, True])
@pytest.mark.parametrize("kind", ["memory", "dask", "config"])
def test_mask_union_without_data(tmp_path, depth, kind):
    from marine_extremes.config import _parse_mask

    mask = xr.DataArray([[True, False], [False, True]], dims=("lat", "lon"), coords={"lon": [12, 13]})
    aux = xr.DataArray([0.1, 0.3], dims="time", coords={"time": pd.date_range("2001", periods=2)})
    if depth:
        mask = mask.expand_dims(depth=[5, 10])
        aux = aux.expand_dims(lat=2, lon=[13, 12])
    expected = mask & (aux <= 0.15)
    opts = dict(aux_max=0.15, aux_nan_as_valid=False)
    if kind == "config":
        path = tmp_path / "inputs.nc"
        xr.Dataset({"mask": mask, "ice": aux}).to_netcdf(path)
        with xr.open_dataset(path) as ds:
            got = _parse_mask(dict(mask="mask", aux="ice", **opts), ds=ds)
            assert isinstance(got, mx.LazyMask)
            assert not ds["mask"]._in_memory and not ds.ice._in_memory
            got = got.compute()
    else:
        if kind == "dask":
            aux = aux.chunk(time=1)
        got = mx.build_mask(mask=mask, aux=aux, **opts)
        if kind == "dask":
            assert got.chunks is not None
        px = mx.build_mask(mask=mask, aux=aux, scope="pixel", max_excluded_fraction=0.5, **opts)
        xr.testing.assert_equal(px.compute(), (~expected).mean("time") <= 0.5)
    xr.testing.assert_equal(got.transpose(*expected.dims).compute(), expected)


def test_mask_union_aligns_shared_dates_and_rejects_conflicts():
    time = pd.date_range("2001", periods=2)
    mask = xr.DataArray([True, False], coords={"time": time}, dims="time").expand_dims(depth=2)
    aux = xr.DataArray([1., 0.], coords={"date": time + pd.Timedelta(hours=6)}, dims="date").expand_dims(x=2)
    opts = dict(mask=mask, aux_max=0.5, aux_nan_as_valid=False, align_time="date")
    actual = mx.build_mask(aux=aux, **opts)
    xr.testing.assert_equal(actual, mask & (aux.rename(date="time").assign_coords(time=time) <= 0.5))
    with pytest.raises(ValueError, match="date mismatch"):
        mx.build_mask(aux=aux.assign_coords(date=time[::-1]), **opts)


@pytest.mark.l1
def test_mask_validation_and_alignment_errors() -> None:
    arr = _make_synthetic_grid(n_years=1)
    with pytest.raises(TypeError, match="boolean dtype"):
        mx.detect(arr, mask=arr.astype(np.float32))
    with pytest.raises(ValueError, match="coordinate mismatch"):
        mx.detect(arr, mask=xr.DataArray([True, False], dims=("lat",), coords={"lat": [10.0, 20.0]}))
    with pytest.raises(ValueError, match="unexpected dims"):
        mx.build_mask(arr, aux=arr.expand_dims(zlev=[0.0]), aux_max=0.15, aux_nan_as_valid=True)
    with pytest.raises(ValueError, match="aux_nan_as_valid"):
        mx.build_mask(aux=arr, aux_max=0.15)
    with pytest.raises(ValueError, match="aux_max, aux_min, aux_exclude_value, or aux_na_value"):
        mx.build_mask(aux=arr, aux_nan_as_valid=True)
    with pytest.raises(ValueError, match="require aux"):
        mx.build_mask(arr, aux_na_value=255)
    with pytest.raises(ValueError, match="must not overlap"):
        mx.build_mask(aux=arr, aux_max=15, aux_na_value=255, aux_exclude_value=255, aux_nan_as_valid=True)
    with pytest.raises(ValueError, match="must not overlap"):
        mx.build_mask(aux=arr, aux_na_value=0.0, aux_exclude_value=1.5e-6, aux_nan_as_valid=True)
    with pytest.raises(ValueError, match="must not overlap"):
        mx.build_mask(aux=arr, aux_na_value=255, aux_exclude_value=254, atol=0.5, aux_nan_as_valid=True)
    with pytest.raises(ValueError, match="has no effect"):
        mx.build_mask(aux=arr, aux_na_value=255, aux_nan_as_valid=True)
    with pytest.raises(ValueError, match="must not be empty"):
        mx.build_mask(aux=arr, aux_na_value=[], aux_nan_as_valid=True)
    with pytest.raises(ValueError, match="0D or 1D"):
        mx.build_mask(aux=arr, aux_na_value=np.array([[254, 255]]), aux_nan_as_valid=False)
    with pytest.raises(TypeError, match="got bool"):
        mx.build_mask(aux=arr, aux_na_value=np.array(True), aux_nan_as_valid=False)
    with pytest.raises(ValueError, match="data must be provided"):
        mx.build_mask(exclude_value=-1.8)
    with pytest.raises(ValueError, match="requires at least one criterion"):
        mx.build_mask(arr)
    with pytest.raises(ValueError, match="invert_mask=True"):
        mx.build_mask(arr, valid_range=(-1.8, 35.0), invert_mask=True)
    with pytest.raises(TypeError, match="not bool"):
        mx.build_mask(arr, valid_range=(-1.8, 35.0), scope="pixel", time_dim=True)
    with pytest.raises(TypeError, match="got bool"):
        mx.build_mask(arr, valid_range=(-1.8, 35.0), atol=True)
    with pytest.raises(ValueError, match="requires an xarray.DataArray"):
        mx.build_mask(arr.values, exclude_value=-1.8, scope="pixel", time_dim="lat")
    with pytest.raises(ValueError, match="lower bound"):
        mx.build_mask(arr, valid_range=(5.0, 1.0))


@pytest.mark.parametrize("nan_valid", [False, True])
def test_masked_numeric_rules_count_missing_steps(nan_valid):
    aux = np.ma.array([[0, 2], [2, 0]], mask=[[0, 0], [1, 1]])
    opts = dict(aux=aux, aux_max=1, aux_nan_as_valid=nan_valid)
    keep = mx.build_mask(**opts)
    assert not np.ma.isMaskedArray(keep)
    np.testing.assert_array_equal(keep, [[True, False], [nan_valid, nan_valid]])
    np.testing.assert_array_equal(mx.build_mask(**opts, scope="pixel", max_excluded_fraction=.5), [True, nan_valid])

    data = np.ma.array([2., 2.], mask=[0, 1])
    np.testing.assert_array_equal(mx.build_mask(data, exclude_value=2), [False, True])
    assert mx.build_mask(data, exclude_value=2, scope="pixel", max_excluded_fraction=.5)


def test_masked_boolean_inversion_and_lazy_operands(tmp_path):
    mask = np.ma.array([True, False, False, False], mask=[0, 0, 1, 0])
    np.testing.assert_array_equal(mx.build_mask(mask=mask, invert_mask=True), [False, True, False, True])
    aux = np.ma.array([0, 0, 0, 0], mask=[0, 0, 0, 1])
    data = xr.DataArray(np.zeros(4), dims="time")
    data.to_netcdf(tmp_path / "data.nc")
    with xr.open_dataarray(tmp_path / "data.nc") as lazy:
        for source in (data, data.chunk(time=2), lazy):
            keep = mx.build_mask(source, valid_range=(0, 1), mask=mask, invert_mask=True,
                                 aux=aux, aux_max=1, aux_nan_as_valid=False)
            np.testing.assert_array_equal(keep.compute().values, [False, True, False, False])
            code = 2**64 - 1
            flags = np.ma.array([code - 1, code, code, 0], dtype=np.uint64, mask=[0, 0, 1, 0])
            keep = mx.build_mask(source, valid_range=(0, 1), aux=flags, aux_exclude_value=code,
                                 aux_nan_as_valid=True, atol=0)
            np.testing.assert_array_equal(keep.compute().values, [True, False, True, True])


def test_date_alignment_custom_time_names():
    dates = pd.date_range("2001", periods=2)
    mask = xr.DataArray([True, True], coords={"obs_a": dates})
    aux = xr.DataArray([0, 1], coords={"obs_b": dates + pd.Timedelta(hours=12)})
    keep = mx.build_mask(mask=mask, aux=aux, aux_max=0, aux_nan_as_valid=False, align_time="date")
    xr.testing.assert_equal(keep, xr.DataArray([True, False], coords={"obs_a": dates}))


def test_build_mask_rejects_mismatched_time_dim_names_without_data_in_exact_mode() -> None:
    t = pd.date_range("2001-01-01", periods=8)
    mask = xr.DataArray(np.ones(8, dtype=bool), dims=("time",), coords={"time": t})
    aux_renamed = xr.DataArray(np.arange(8.0), dims=("valid_time",), coords={"valid_time": t})

    # Strict mode must never silently form an 8x8 Cartesian product of two time axes.
    with pytest.raises(ValueError, match="time|valid_time|align_time"):
        mx.build_mask(mask=mask, aux=aux_renamed, aux_max=3.0, aux_nan_as_valid=False, align_time="exact")

    # Explicit date alignment and same-name time axes both produce a 1D (time=8) mask.
    aligned = mx.build_mask(mask=mask, aux=aux_renamed, aux_max=3.0, aux_nan_as_valid=False, align_time="date")
    assert aligned.dims == ("time",) and aligned.shape == (8,)
    np.testing.assert_array_equal(aligned.values, np.arange(8) <= 3)

    same_dim = xr.DataArray(np.arange(8.0), dims=("time",), coords={"time": t})
    exact_ok = mx.build_mask(mask=mask, aux=same_dim, aux_max=3.0, aux_nan_as_valid=False, align_time="exact")
    assert exact_ok.dims == ("time",) and exact_ok.shape == (8,)
    np.testing.assert_array_equal(exact_ok.values, np.arange(8) <= 3)

    # Normal control: spatial x time broadcasting remains supported without data=.
    spatial_mask = xr.DataArray([True, False], dims=("lat",), coords={"lat": [0.0, 1.0]})
    combined = mx.build_mask(mask=spatial_mask, aux=aux_renamed, aux_max=3.0, aux_nan_as_valid=False, align_time="exact")
    assert set(combined.dims) == {"lat", "valid_time"} and combined.shape == (2, 8)

    # Custom CF time dimension (axis='T' or datetime64 coord) must also be rejected, never Cartesian-multiplied.
    custom_aux = xr.DataArray(
        np.arange(8.0),
        dims=("timestamp_custom",),
        coords={"timestamp_custom": ("timestamp_custom", t, {"axis": "T"})},
    )
    with pytest.raises(ValueError, match="time|timestamp_custom|align_time"):
        mx.build_mask(mask=mask, aux=custom_aux, aux_max=3.0, aux_nan_as_valid=False, align_time="exact")
