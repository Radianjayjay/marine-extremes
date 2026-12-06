"""Tests for generic mask=None support in detect/compute_climatology and mx.build_mask."""

from __future__ import annotations

from pathlib import Path

import dask.array as da_dask
import numpy as np
import pandas as pd
import pytest
import xarray as xr

import marine_extremes as mx
from conftest import make_sst_sic_grid as _make_sst_sic_grid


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


def test_real_oisst_arctic_ice_edge_box() -> None:
    oisst = Path(__file__).resolve().parent.parent / "OISST_1982_2025_r360x180.nc"
    if not oisst.exists():
        pytest.skip("Real OISST dataset not present")
    with xr.open_dataset(oisst) as ds:
        # Compact Arctic ice-edge box (4x12 = 48 cells) loads quickly (~1-2s) to verify real int16 packed ice
        sst = ds["sst"].isel(zlev=0, lat=slice(168, 172), lon=slice(0, 12)).load()
        ice = ds["ice"].isel(zlev=0, lat=slice(168, 172), lon=slice(0, 12)).load()

        ice_step_mask = mx.build_mask(aux=ice, aux_max=0.15, aux_nan_as_valid=True, scope="step")
        r_raw = mx.detect(sst, event="both", baseline=("1982-01-01", "2011-12-31"), compat="m_mhw", return_clim=False, return_intensity_ts=False, return_daily_category_ts=False)
        r_ice = mx.detect(sst, event="both", baseline=("1982-01-01", "2011-12-31"), compat="m_mhw", mask=ice_step_mask, return_clim=False, return_intensity_ts=False, return_daily_category_ts=False)
        assert len(r_ice.events) < len(r_raw.events)
        assert r_ice.events.summary()["by_event_type"]["low"] < r_raw.events.summary()["by_event_type"]["low"]


def test_file_backed_lazy_mask_no_eager_read_single_sst_read_and_pixel_scope(tmp_path: Path, monkeypatch) -> None:
    """Bug 1 (P0) & Issue 2 (P1): file-backed non-Dask & Dask masks stay lazy and read SST only once per tile."""
    import marine_extremes.streaming as st_mod

    times = pd.date_range("2001-01-01", "2003-12-31", freq="D")
    nt = len(times)
    lats = np.array([10.0, 20.0, 30.0, 40.0])
    lons = np.array([140.0, 150.0, 160.0])
    rng = np.random.default_rng(123)
    sst_np = (20.0 + rng.normal(0.0, 0.4, size=(nt, 4, 3))).astype(np.float32)
    # Inject out-of-range spike (valid_range=(-9, 60)) and a real MHW event
    sst_np[100:110, 1, 1] = 28.0
    sst_np[200:210, 2, 2] = 95.0  # invalid spike, must be excluded by valid_range=(-9, 60)
    # Land mask: lat index 0 is all land (ocean=False)
    ocean_np = np.ones((4, 3), dtype=bool)
    ocean_np[0, :] = False
    # Raw uint8 sea-ice (255 = open ocean no-data, 20 = sea ice on lat index 3)
    sic_np = np.full((nt, 4, 3), 255, dtype=np.uint8)
    sic_np[:, 3, :] = 20

    sst_path = tmp_path / "sst.nc"
    sic_path = tmp_path / "sic.nc"
    xr.Dataset(
        {"sst": (("time", "lat", "lon"), sst_np), "ocean": (("lat", "lon"), ocean_np)},
        coords={"time": times, "lat": lats, "lon": lons},
    ).to_netcdf(sst_path)
    ds_sic0 = xr.Dataset(
        {"sic": (("time", "lat", "lon"), sic_np)},
        coords={"time": times, "lat": lats, "lon": lons},
    )
    ds_sic0["sic"].encoding = {"dtype": "uint8", "_FillValue": 255}
    ds_sic0.to_netcdf(sic_path)

    # Eager reference using in-memory arrays
    eager_mask = mx.build_mask(
        data=xr.DataArray(sst_np, dims=("time", "lat", "lon"), coords={"time": times, "lat": lats, "lon": lons}),
        mask=xr.DataArray(ocean_np, dims=("lat", "lon"), coords={"lat": lats, "lon": lons}),
        valid_range=(-9.0, 60.0),
        aux=xr.DataArray(sic_np, dims=("time", "lat", "lon"), coords={"time": times, "lat": lats, "lon": lons}),
        aux_max=15,
        aux_inclusive="left",
        aux_na_value=255,
        aux_nan_as_valid=True,
    )
    with mx.detect(
        xr.DataArray(sst_np, dims=("time", "lat", "lon"), coords={"time": times, "lat": lats, "lon": lons}),
        event="high",
        baseline=mx.FixedThreshold(threshold_high=25.0, climatology=20.0),
        mask=eager_mask,
    ) as r_eager:
        eager_df = r_eager.events.to_pandas()

    # 1. File-backed NON-Dask build_mask must return LazyMask without materializing sst or sic
    with xr.open_dataset(sst_path) as ds_sst, xr.open_dataset(sic_path, mask_and_scale=False) as ds_sic:
        sst_lazy = ds_sst["sst"]
        sic_lazy = ds_sic["sic"]
        ocean_lazy = ds_sst["ocean"].load()
        assert not sst_lazy._in_memory and sst_lazy.chunks is None
        assert not sic_lazy._in_memory and sic_lazy.chunks is None

        lazy_mask = mx.build_mask(
            data=sst_lazy,
            mask=ocean_lazy,
            valid_range=(-9.0, 60.0),
            aux=sic_lazy,
            aux_max=15,
            aux_inclusive="left",
            aux_na_value=255,
            aux_nan_as_valid=True,
        )
        assert isinstance(lazy_mask, mx.LazyMask)
        # Neither file-backed variable was eagerly loaded!
        assert not sst_lazy._in_memory
        assert not sic_lazy._in_memory

        # Track how many times sst_lazy.isel(...) actually loads .values during tiled detect()
        import marine_extremes.baselines as bl_mod
        from marine_extremes.masking import unwrap_lazy_mask_spec

        sst_reads = 0
        sic_reads = 0
        spy_calls = 0
        orig_load_tile = bl_mod.load_tile_as_pixels_x_time

        def spy_load_tile(da, tile, time_dim, time_slice=None, dtype=np.float64, mask=None, spool=None):
            nonlocal spy_calls
            spy_calls += 1
            # Verify reuse_primary_data is active so SST is never read twice
            assert isinstance(mask, mx.LazyMask) and mask.reuse_primary_data
            return orig_load_tile(da, tile, time_dim, time_slice=time_slice, dtype=dtype, mask=mask, spool=spool)

        # Count raw NetCDF reads via wrapping _slice_component_to_tile & sub.values
        orig_slice_comp = mx.LazyMask._slice_component_to_tile

        def spy_slice_comp(self, arr, tile, spatial_dims, time_dim, time_slice):
            nonlocal sic_reads
            if arr is self._aux_arr:
                sic_reads += 1
            return orig_slice_comp(self, arr, tile, spatial_dims, time_dim, time_slice)

        orig_vals_prop = xr.DataArray.values.fget

        def spy_vals(self):
            nonlocal sst_reads
            if self.name == "sst" and not self._in_memory:
                sst_reads += 1
            return orig_vals_prop(self)

        monkeypatch.setattr(bl_mod, "load_tile_as_pixels_x_time", spy_load_tile)
        monkeypatch.setattr(st_mod, "load_tile_as_pixels_x_time", spy_load_tile)
        monkeypatch.setattr(mx.LazyMask, "_slice_component_to_tile", spy_slice_comp)
        monkeypatch.setattr(xr.DataArray, "values", property(spy_vals))

        # Force 4 tiles (1 lat row per tile via small budget: tile 0=all land, tile 1-2=ocean, tile 3=all ice)
        monkeypatch.setattr("marine_extremes.api.estimate_max_tile_pixels", lambda *a, **k: 3)
        with mx.detect(
            sst_lazy,
            event="high",
            baseline=mx.FixedThreshold(threshold_high=25.0, climatology=20.0),
            mask=lazy_mask,
            io_strategy="tile",
        ) as r_lazy:
            pd.testing.assert_frame_equal(r_lazy.events.to_pandas(), eager_df)
        # 4 tiles: tile 0 (land) skipped BEFORE reading sic or sst; tile 3 (all ice) skipped BEFORE reading sst!
        # So sic is read for tiles 1, 2, 3 (3 reads) and sst is read ONLY ONCE each for tiles 1, 2 (2 reads, not 4!).
        assert spy_calls == 4
        assert sic_reads == 3
        assert sst_reads == 2

    # 2. Dask-backed build_mask preserves Dask DataArray, preserves ref_da dim order, AND avoids double SST read!
    sst_reads = 0
    spy_calls = 0
    with xr.open_dataset(sst_path, chunks={"lat": 1}) as ds_sst_d, xr.open_dataset(sic_path, chunks={"lat": 1}, mask_and_scale=False) as ds_sic_d:
        dask_mask = mx.build_mask(
            data=ds_sst_d["sst"],
            mask=ds_sst_d["ocean"].load(),
            valid_range=(-9.0, 60.0),
            aux=ds_sic_d["sic"],
            aux_max=15,
            aux_inclusive="left",
            aux_na_value=255,
            aux_nan_as_valid=True,
        )
        assert isinstance(dask_mask, xr.DataArray) and dask_mask.chunks is not None
        assert dask_mask.dims == ("time", "lat", "lon")
        assert isinstance(unwrap_lazy_mask_spec(dask_mask), mx.LazyMask)
        with mx.detect(
            ds_sst_d["sst"],
            event="high",
            baseline=mx.FixedThreshold(threshold_high=25.0, climatology=20.0),
            mask=dask_mask,
            io_strategy="tile",
        ) as r_dask:
            pd.testing.assert_frame_equal(r_dask.events.to_pandas(), eager_df)
        assert spy_calls == 4
        assert sst_reads == 2  # single SST read per active ocean tile, zero double-read!

    monkeypatch.undo()

    # 3. scope="pixel" on file-backed non-Dask NetCDF stays lazy in build_mask and matches eager result
    with xr.open_dataset(sst_path) as ds_sst, xr.open_dataset(sic_path, mask_and_scale=False) as ds_sic:
        px_lazy = mx.build_mask(
            data=ds_sst["sst"],
            valid_range=(-9.0, 60.0),
            aux=ds_sic["sic"],
            aux_max=15,
            aux_inclusive="left",
            aux_na_value=255,
            aux_nan_as_valid=True,
            scope="pixel",
            max_excluded_fraction=0.0,
        )
        assert isinstance(px_lazy, mx.LazyMask)
        assert not ds_sst["sst"]._in_memory
        assert px_lazy.dims == ("lat", "lon") and px_lazy.shape == (4, 3)
        px_mat = px_lazy.materialize_pixel_mask(mem_bytes=512 * 1024)
        # lat=2, lon=2 had a 95.0 spike (excluded); lat=3 all ice (excluded); rest kept
        assert bool(px_mat.values[1, 1]) is True
        assert bool(px_mat.values[2, 2]) is False
        assert not np.any(px_mat.values[3, :])

    # 4. LazyMask + region subsetting (with alias lat->latitude) works seamlessly
    with xr.open_dataset(sst_path) as ds_sst, xr.open_dataset(sic_path, mask_and_scale=False) as ds_sic:
        m_reg = mx.build_mask(
            data=ds_sst["sst"],
            valid_range=(-9.0, 60.0),
            aux=ds_sic["sic"],
            aux_max=15,
            aux_inclusive="left",
            aux_na_value=255,
            aux_nan_as_valid=True,
        )
        with mx.detect(
            ds_sst["sst"],
            event="high",
            region={"lat": [15.0, 35.0]},
            baseline=mx.FixedThreshold(threshold_high=25.0, climatology=20.0),
            mask=m_reg,
        ) as r_reg:
            assert len(r_reg.events) == 1
            assert float(r_reg.events.to_pandas()["lat"].iloc[0]) == 20.0


def test_config_aux_file_keeps_unscaled_uint8_and_friendly_time_alignment_errors(tmp_path: Path, monkeypatch) -> None:
    """Issue 3 (P2): unscaled uint8 aux_file stays uint8 in config.py; time-offset & dim-name errors hint fixes."""
    import marine_extremes.config as cfg_mod

    times = pd.date_range("2001-01-01", "2002-12-31", freq="D")
    nt = len(times)
    sst = np.full((nt, 2, 2), 20.0, dtype=np.float32)
    sst[30:40, 0, 0] = 28.0
    sst[30:40, 0, 1] = 28.0
    sst[30:40, 1, 1] = 28.0
    sic_u8 = np.full((nt, 2, 2), 255, dtype=np.uint8)
    sic_u8[:, 1, 1] = 20  # ice-covered pixel

    sst_p = tmp_path / "sst.nc"
    sic_p = tmp_path / "sic_u8.nc"
    packed_p = tmp_path / "ice_packed.nc"
    xr.Dataset(
        {"sst": (("time", "lat", "lon"), sst)},
        coords={"time": times, "lat": [10.0, 20.0], "lon": [100.0, 110.0]},
    ).to_netcdf(sst_p)
    ds_u8 = xr.Dataset(
        {"sic": (("time", "lat", "lon"), sic_u8)},
        coords={"time": times, "lat": [10.0, 20.0], "lon": [100.0, 110.0]},
    )
    ds_u8["sic"].encoding = {"dtype": "uint8", "_FillValue": 255}
    ds_u8.to_netcdf(sic_p)

    # Packed int16 with scale_factor=0.01 (like OISST) must STILL decode via mask_and_scale=True
    ds_pk = xr.Dataset(
        {"ice": (("time", "lat", "lon"), np.full((nt, 2, 2), 0.10, dtype=np.float32))},
        coords={"time": times, "lat": [10.0, 20.0], "lon": [100.0, 110.0]},
    )
    ds_pk["ice"].encoding = {"dtype": "int16", "scale_factor": 0.01, "add_offset": 0.0, "_FillValue": -999}
    ds_pk.to_netcdf(packed_p)

    seen_aux_dtypes: list[np.dtype] = []
    orig_bm = cfg_mod.build_mask

    def spy_bm(*args, **kwargs):
        if kwargs.get("aux") is not None:
            seen_aux_dtypes.append(np.dtype(kwargs["aux"].dtype))
        return orig_bm(*args, **kwargs)

    monkeypatch.setattr(cfg_mod, "build_mask", spy_bm)

    # Unscaled uint8 aux_file stays uint8 and auto-treats _FillValue=255 as aux_na_value
    cfg_u8 = tmp_path / "cfg_u8.yaml"
    cfg_u8.write_text(
        f"data: {sst_p}\nvar: sst\nout: {tmp_path / 'out_u8.nc'}\nevent: high\n"
        "baseline:\n  kind: threshold\n  threshold_high: 25.0\n  climatology: 20.0\n"
        f"mask:\n  aux_file: {sic_p}\n  aux: sic\n  aux_max: 15\n  aux_inclusive: left\n  aux_nan_as_valid: true\n  valid_range: [-9.0, 60.0]\n",
        encoding="utf-8",
    )
    with mx.run_from_config(cfg_u8) as r_u8:
        assert seen_aux_dtypes[-1] == np.dtype(np.uint8)
        assert len(r_u8.events) == 2  # (0,0) and (0,1) with sic=255 kept; (1,1) with sic=20 masked

    # Packed int16 with scale_factor=0.01 stays decoded float32/float64
    cfg_pk = tmp_path / "cfg_pk.yaml"
    cfg_pk.write_text(
        f"data: {sst_p}\nvar: sst\nout: {tmp_path / 'out_pk.nc'}\nevent: high\n"
        "baseline:\n  kind: threshold\n  threshold_high: 25.0\n  climatology: 20.0\n"
        f"mask:\n  aux_file: {packed_p}\n  aux: ice\n  aux_max: 0.15\n  aux_nan_as_valid: true\n",
        encoding="utf-8",
    )
    with mx.run_from_config(cfg_pk) as r_pk:
        assert np.issubdtype(seen_aux_dtypes[-1], np.floating)
        assert len(r_pk.events) == 3

    monkeypatch.undo()

    # Friendly error on 12:00 vs 00:00 timestamp offset
    t_noon = pd.date_range("2001-01-01 12:00:00", periods=10, freq="D")
    t_mid = pd.date_range("2001-01-01 00:00:00", periods=10, freq="D")
    da_noon = xr.DataArray(np.ones((10, 2)), dims=("time", "lat"), coords={"time": t_noon, "lat": [0.0, 1.0]})
    da_mid = xr.DataArray(np.zeros((10, 2)), dims=("time", "lat"), coords={"time": t_mid, "lat": [0.0, 1.0]})
    with pytest.raises(ValueError, match=r"time-of-day offset.*12:00.*00:00"):
        mx.build_mask(da_noon, aux=da_mid, aux_max=0.15, aux_nan_as_valid=True)

    # Friendly error on valid_time vs time dim-name mismatch
    da_vt = xr.DataArray(np.ones((10, 2)), dims=("valid_time", "lat"), coords={"valid_time": t_mid, "lat": [0.0, 1.0]})
    with pytest.raises(ValueError, match=r"Time dimension names differ.*valid_time.*rename"):
        mx.build_mask(da_vt, aux=da_mid, aux_max=0.15, aux_nan_as_valid=True)


def test_lazy_mask_adversarial_review_regressions(tmp_path: Path) -> None:
    """Regressions for reviewer-found edge cases: depth slices, pixel cross-time, packed coords, multi-file aux, Dask mutation."""
    times5 = pd.date_range("2000-01-01", "2004-12-31", freq="D")
    times3 = pd.date_range("2001-01-01", "2003-12-31", freq="D")
    lats = np.array([10.0, 20.0])
    lons = np.array([140.0, 150.0])

    # 1. Different depth slices of the same 4D file MUST NOT falsely share primary data
    temp4 = np.full((len(times3), 2, 2, 2), 20.0, dtype=np.float32)
    temp4[:, 0, :, :] = -2.0          # surface depth=0: all excluded by valid_range=(-1.7, 40)
    temp4[50:60, 1, 0, 0] = 28.0      # deep depth=1: warm event
    p4d = tmp_path / "temp4d.nc"
    xr.Dataset(
        {"temp": (("time", "depth", "lat", "lon"), temp4)},
        coords={"time": times3, "depth": [0.0, 50.0], "lat": lats, "lon": lons},
    ).to_netcdf(p4d)
    for open_kw in ({}, {"chunks": {"lat": 1}}):
        with xr.open_dataset(p4d, **open_kw) as ds4:
            surf = ds4["temp"].isel(depth=0)
            deep = ds4["temp"].isel(depth=1)
            m_surf = mx.build_mask(data=surf, valid_range=(-1.7, 40.0))
            with mx.detect(deep, event="high", baseline=mx.FixedThreshold(threshold_high=25.0, climatology=20.0), mask=m_surf) as r:
                assert len(r.events) == 0

    # 2. scope="pixel" LazyMask AND Dask mask work across different time spans and time dim names
    ice5 = np.zeros((len(times5), 2, 2), dtype=np.uint8)
    ice5[:, 1, 1] = 20
    sst3 = np.full((len(times3), 2, 2), 20.0, dtype=np.float32)
    sst3[50:60, 0, 0] = 28.0
    sst3[50:60, 1, 1] = 28.0
    p_ice5 = tmp_path / "ice5.nc"
    p_sst3 = tmp_path / "sst3.nc"
    xr.Dataset({"ice": (("valid_time", "lat", "lon"), ice5)}, coords={"valid_time": times5, "lat": lats, "lon": lons}).to_netcdf(p_ice5)
    xr.Dataset({"sst": (("time", "lat", "lon"), sst3)}, coords={"time": times3, "lat": lats, "lon": lons}).to_netcdf(p_sst3)
    for open_kw in ({}, {"chunks": {"lat": 1}}):
        with xr.open_dataset(p_ice5, **open_kw) as di, xr.open_dataset(p_sst3, **open_kw) as ds3:
            m_px = mx.build_mask(aux=di["ice"], aux_max=15, aux_inclusive="left", aux_nan_as_valid=True, scope="pixel")
            with mx.detect(ds3["sst"], event="high", baseline=mx.FixedThreshold(threshold_high=25.0, climatology=20.0), mask=m_px) as r:
                assert len(r.events) == 1
                assert float(r.events.to_pandas()["lat"].iloc[0]) == 10.0

    # 3. Packed coordinates in unscaled uint8 aux_file keep decoded coords in run_from_config
    p_packed_coord = tmp_path / "sic_packed_coord.nc"
    ds_pc = xr.Dataset(
        {"sic": (("time", "lat", "lon"), np.full((len(times3), 2, 2), 255, dtype=np.uint8))},
        coords={"time": times3, "lat": lats, "lon": lons},
    )
    ds_pc["sic"].encoding = {"dtype": "uint8", "_FillValue": 255}
    ds_pc["lat"].encoding = {"dtype": "int16", "scale_factor": 0.01, "add_offset": 0.0}
    ds_pc.to_netcdf(p_packed_coord)
    cfg_pc = tmp_path / "cfg_pc.yaml"
    cfg_pc.write_text(
        f"data: {p_sst3}\nvar: sst\nout: {tmp_path / 'out_pc.nc'}\nevent: high\n"
        "baseline:\n  kind: threshold\n  threshold_high: 25.0\n  climatology: 20.0\n"
        f"mask:\n  aux_file: {p_packed_coord}\n  aux: sic\n  aux_max: 15\n  aux_inclusive: left\n  aux_nan_as_valid: true\n",
        encoding="utf-8",
    )
    with mx.run_from_config(cfg_pc) as r_pc:
        assert len(r_pc.events) == 2

    # 4. Multi-file glob aux_file with heterogeneous _FillValue stays on mask_and_scale=True (zero corruption)
    t_a = times3[:500]
    t_b = times3[500:]
    ds_a = xr.Dataset({"sic": (("time", "lat", "lon"), np.full((len(t_a), 2, 2), 255, dtype=np.uint8))}, coords={"time": t_a, "lat": lats, "lon": lons})
    ds_a["sic"].encoding = {"dtype": "uint8", "_FillValue": 255}
    ds_a.to_netcdf(tmp_path / "glob_sic_1.nc")
    ds_b = xr.Dataset({"sic": (("time", "lat", "lon"), np.full((len(t_b), 2, 2), 254, dtype=np.uint8))}, coords={"time": t_b, "lat": lats, "lon": lons})
    ds_b["sic"].encoding = {"dtype": "uint8", "_FillValue": 254}
    ds_b.to_netcdf(tmp_path / "glob_sic_2.nc")
    sst_late = sst3.copy()
    sst_late[600:610, 0, 0] = 28.0  # in second file where _FillValue=254
    p_sst_late = tmp_path / "sst_late.nc"
    xr.Dataset({"sst": (("time", "lat", "lon"), sst_late)}, coords={"time": times3, "lat": lats, "lon": lons}).to_netcdf(p_sst_late)
    cfg_glob = tmp_path / "cfg_glob.yaml"
    cfg_glob.write_text(
        f"data: {p_sst_late}\nvar: sst\nout: {tmp_path / 'out_glob.nc'}\nevent: high\n"
        "baseline:\n  kind: threshold\n  threshold_high: 25.0\n  climatology: 20.0\n"
        f"mask:\n  aux_file: '{tmp_path / 'glob_sic_*.nc'}'\n  aux: sic\n  aux_max: 15\n  aux_inclusive: left\n  aux_nan_as_valid: true\n",
        encoding="utf-8",
    )
    with mx.run_from_config(cfg_glob) as r_glob:
        assert len(r_glob.events) == 3  # both early events + late event in file 2 with _FillValue=254

    # 5. Missing explicit aux criterion in config.yaml still raises even on unscaled uint8 aux_file with _FillValue
    cfg_no_rule = tmp_path / "cfg_norule.yaml"
    cfg_no_rule.write_text(
        f"data: {p_sst3}\nvar: sst\nevent: high\n"
        f"mask:\n  aux_file: {p_packed_coord}\n  aux: sic\n  aux_nan_as_valid: false\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="aux requires at least one of"):
        mx.run_from_config(cfg_no_rule)

    # 6. In-place .data reassignment AND in-place __setitem__ on Dask DataArray invalidate attached LazyMask spec
    with xr.open_dataset(p_sst3, chunks={"lat": 1}) as ds3:
        m_d = mx.build_mask(data=ds3["sst"], valid_range=(-5.0, 40.0))
        m_d.data = da_dask.zeros_like(m_d.data, dtype=bool)
        with mx.detect(ds3["sst"], event="high", baseline=mx.FixedThreshold(threshold_high=25.0, climatology=20.0), mask=m_d) as r_mut:
            assert len(r_mut.events) == 0

        m_d2 = mx.build_mask(data=ds3["sst"], valid_range=(-5.0, 40.0))
        m_d2[:, 0, 0] = False  # mutates underlying dask.Array in place, updating .name
        with mx.detect(ds3["sst"], event="high", baseline=mx.FixedThreshold(threshold_high=25.0, climatology=20.0), mask=m_d2) as r_set:
            assert len(r_set.events) == 1
            assert float(r_set.events.to_pandas()["lat"].iloc[0]) == 20.0

    # 7. _extract_unscaled_int_fill_values rejects 1-element array scale_factor AND CF _Unsigned="true"; _ymd_and_tod handles pd.NaT
    from marine_extremes.config import _extract_unscaled_int_fill_values
    from marine_extremes.masking import _ymd_and_tod

    da_1el = xr.DataArray(np.ones(3, dtype=np.float32), dims=("x",))
    da_1el.encoding = {"dtype": np.dtype("int16"), "scale_factor": np.array([0.01]), "_FillValue": -999}
    assert _extract_unscaled_int_fill_values(da_1el) is None
    assert _ymd_and_tod(pd.NaT) is None

    # CF _Unsigned="true" int8 aux_file must stay decoded (not sign-wrapped to negative int8)
    p_uns = tmp_path / "sic_unsigned.nc"
    import netCDF4 as _nc4
    with _nc4.Dataset(p_uns, "w") as nc:
        nc.createDimension("time", len(times3))
        nc.createDimension("lat", 2)
        nc.createDimension("lon", 2)
        vt = nc.createVariable("time", "i4", ("time",))
        vt.units = "days since 2001-01-01"
        vt[:] = np.arange(len(times3), dtype=np.int32)
        vla = nc.createVariable("lat", "f8", ("lat",))
        vla[:] = lats
        vlo = nc.createVariable("lon", "f8", ("lon",))
        vlo[:] = lons
        vs = nc.createVariable("sic", "i1", ("time", "lat", "lon"), fill_value=np.int8(-1))
        vs._Unsigned = "true"
        raw_i8 = np.full((len(times3), 2, 2), -1, dtype=np.int8)  # -1 == 255 fill -> NaN
        raw_i8[:, 1, 1] = np.int8(-100)  # unsigned 156 (> 15, must be masked!)
        vs[:] = raw_i8
    cfg_uns = tmp_path / "cfg_uns.yaml"
    cfg_uns.write_text(
        f"data: {p_sst3}\nvar: sst\nout: {tmp_path / 'out_uns.nc'}\nevent: high\n"
        "baseline:\n  kind: threshold\n  threshold_high: 25.0\n  climatology: 20.0\n"
        f"mask:\n  aux_file: {p_uns}\n  aux: sic\n  aux_max: 15\n  aux_inclusive: left\n  aux_nan_as_valid: true\n",
        encoding="utf-8",
    )
    with mx.run_from_config(cfg_uns) as r_uns:
        assert len(r_uns.events) == 1
        assert float(r_uns.events.to_pandas()["lat"].iloc[0]) == 10.0

    # 8. 2D mask + 3D data with scope="pixel", time_dim=0 preserves ref_da dim order and collapses time (not lat)
    ocean_2d = xr.DataArray(np.ones((2, 2), dtype=bool), dims=("lat", "lon"), coords={"lat": lats, "lon": lons})
    sst_mem = xr.DataArray(sst3, dims=("time", "lat", "lon"), coords={"time": times3, "lat": lats, "lon": lons})
    px_0 = mx.build_mask(data=sst_mem, mask=ocean_2d, valid_range=(-5.0, 40.0), scope="pixel", time_dim=0)
    assert px_0.dims == ("lat", "lon") and px_0.shape == (2, 2)

    # 9. Explicit mask.data_var: null in config.yaml falls back to default var (not None)
    p_multi = tmp_path / "multi_var.nc"
    xr.Dataset(
        {"sst": (("time", "lat", "lon"), np.full((len(times3), 2, 2), 10.0, dtype=np.float32)), "temp2": (("time", "lat", "lon"), sst3)},
        coords={"time": times3, "lat": lats, "lon": lons},
    ).to_netcdf(p_multi)
    cfg_null = tmp_path / "cfg_null_datavar.yaml"
    cfg_null.write_text(
        f"data: {p_multi}\nvar: temp2\nout: {tmp_path / 'out_null.nc'}\nevent: high\n"
        "baseline:\n  kind: threshold\n  threshold_high: 25.0\n  climatology: 20.0\n"
        "mask:\n  data_var: null\n  valid_range: [-5.0, 40.0]\n",
        encoding="utf-8",
    )
    with mx.run_from_config(cfg_null) as r_null:
        assert len(r_null.events) == 2

    # 10. LazyMask scope="pixel" short-circuit must return True when max_excluded_fraction == 1.0
    p_all_ice = tmp_path / "all_ice.nc"
    xr.Dataset(
        {"sic": (("time", "lat", "lon"), np.full((30, 2, 2), 100, dtype=np.uint8))},
        coords={"time": times3[:30], "lat": lats, "lon": lons},
    ).to_netcdf(p_all_ice)
    with xr.open_dataset(p_all_ice) as ds_ai:
        m_lazy_1 = mx.build_mask(aux=ds_ai["sic"], aux_max=15, aux_nan_as_valid=True, scope="pixel", max_excluded_fraction=1.0)
        assert isinstance(m_lazy_1, mx.LazyMask)
        assert bool(m_lazy_1.compute().all())

    # 11. Unscaled uint8 aux_file with _FillValue=255 and mask.atol >= 1.0 must NOT treat 254 as fill 255
    p_atol_sic = tmp_path / "sic_atol.nc"
    sic_atol = np.full((len(times3), 2, 2), 255, dtype=np.uint8)
    sic_atol[:, 0, 0] = 254  # non-fill code > aux_max=15; must be excluded even at atol=1.0
    ds_at = xr.Dataset({"sic": (("time", "lat", "lon"), sic_atol)}, coords={"time": times3, "lat": lats, "lon": lons})
    ds_at["sic"].encoding = {"dtype": "uint8", "_FillValue": 255}
    ds_at.to_netcdf(p_atol_sic)
    cfg_atol = tmp_path / "cfg_atol.yaml"
    cfg_atol.write_text(
        f"data: {p_sst3}\nvar: sst\nout: {tmp_path / 'out_atol.nc'}\nevent: high\n"
        "baseline:\n  kind: threshold\n  threshold_high: 25.0\n  climatology: 20.0\n"
        f"mask:\n  aux_file: {p_atol_sic}\n  aux: sic\n  aux_max: 15\n  aux_nan_as_valid: true\n  atol: 1.0\n",
        encoding="utf-8",
    )
    with mx.run_from_config(cfg_atol) as r_at:
        assert len(r_at.events) == 1
        assert float(r_at.events.to_pandas()["lat"].iloc[0]) == 20.0




def test_align_time_date_dim_rename_tod_and_float32_coords(tmp_path: Path) -> None:
    """align_time='date' handles valid_time vs time, 12:00 vs 00:00, and float32/float64 coords safely."""
    sst_base, _ = _make_sst_sic_grid(start="2001-01-01", end="2004-12-31", n_lat=4, n_lon=4, seed=51)
    times_12 = sst_base.coords["time"].values + np.timedelta64(12, "h")
    sst = xr.DataArray(
        sst_base.values,
        dims=("valid_time", "lat", "lon"),
        coords={
            "valid_time": times_12,
            "lat": sst_base.coords["lat"].values.astype(np.float64),
            "lon": sst_base.coords["lon"].values.astype(np.float64),
        },
        name="sst",
    )
    sic_vals = np.zeros(sst.shape, dtype=np.uint8)
    sic_vals[:, 2, 1] = 50  # mask active ocean pixel (2, 1) -> flat index 9
    sic = xr.DataArray(
        sic_vals,
        dims=("time", "lat", "lon"),
        coords={
            "time": sst_base.coords["time"].values,  # 00:00 vs 12:00
            "lat": (sst_base.coords["lat"].values + 1e-7).astype(np.float32),
            "lon": (sst_base.coords["lon"].values - 1e-7).astype(np.float32),
        },
        name="sic",
    )
    ocean = xr.DataArray(
        np.ones((4, 4), dtype=bool),
        dims=("lat", "lon"),
        coords={"lat": sic.coords["lat"], "lon": sic.coords["lon"]},
    )

    sst_nc = tmp_path / "era5_like.nc"
    sic_nc = tmp_path / "sic_like.nc"
    xr.Dataset({"sst": sst}).to_netcdf(sst_nc)
    xr.Dataset({"sic": sic}).to_netcdf(sic_nc, encoding={"sic": {"dtype": "uint8", "_FillValue": 255}})

    with xr.open_dataset(sst_nc) as ds_s, xr.open_dataset(sic_nc, mask_and_scale=False) as ds_i:
        # Default exact mode rejects float32/float64 coord mismatch and dim/time mismatch
        m_exact = mx.build_mask(mask=ocean, aux=ds_i["sic"], aux_max=15, aux_nan_as_valid=True)
        with pytest.raises(ValueError, match="coordinate mismatch"):
            mx.detect(ds_s["sst"], mask=m_exact)
        m_exact_time = mx.build_mask(aux=ds_i["sic"], aux_max=15, aux_nan_as_valid=True)
        with pytest.raises(ValueError, match="unexpected dims"):
            mx.detect(ds_s["sst"], mask=m_exact_time)

        # align_time='date' resolves dim name, 12:00 vs 00:00, and float32 lat/lon
        m_date = mx.build_mask(
            data=ds_s["sst"],
            mask=ocean,
            aux=ds_i["sic"],
            aux_max=15,
            aux_inclusive="left",
            aux_na_value=255,
            aux_nan_as_valid=True,
            valid_range=(-9.0, 60.0),
            align_time="date",
        )
        with mx.detect(ds_s["sst"], event="both", mask=m_date, align_time="date") as r_date:
            assert r_date.events is not None
            df_d = r_date.events.to_pandas()
            assert len(df_d) > 0
            assert 9 not in set(df_d["pixel_idx"].tolist())

        # Real calendar date shift still fails explicitly
        sic_shifted = ds_i["sic"].assign_coords(time=ds_i["sic"].coords["time"].values + np.timedelta64(1, "D"))
        m_bad = mx.build_mask(aux=sic_shifted, aux_max=15, aux_nan_as_valid=True, align_time="date")
        with pytest.raises(ValueError, match="calendar date mismatch"):
            mx.detect(ds_s["sst"], mask=m_bad, align_time="date")


@pytest.mark.parametrize("data_dtype", [np.float32, np.float64])
@pytest.mark.parametrize("aux_dtype", [np.uint8, np.int16, np.int32, np.float32, np.float64, np.bool_])
def test_rust_apply_mask_inplace_bit_exact_vs_numpy(data_dtype: type, aux_dtype: type) -> None:
    """Verify _core.apply_mask_inplace and _core.aux_any_valid match NumPy _eval_data_keep/_eval_aux_keep bit-for-bit."""
    from marine_extremes import _core
    from marine_extremes.masking import _eval_aux_keep, _eval_data_keep, _parse_inclusive

    rng = np.random.default_rng(2026)
    nrows, ncols = 12, 12  # square shape also exercises unambiguous 1D aux_axis broadcast
    base_data = rng.uniform(-12.0, 65.0, size=(nrows, ncols)).astype(data_dtype)
    base_data[0, 0] = np.nan
    base_data[0, 1] = np.inf
    base_data[0, 2] = -np.inf
    base_data[1, 0] = data_dtype(-1.8)
    base_data[1, 1] = data_dtype(10.0)
    base_data[1, 2] = data_dtype(-9.0)
    base_data[1, 3] = data_dtype(60.0)

    if aux_dtype is np.bool_:
        aux_2d = rng.random((nrows, ncols)) > 0.35
        aux_row = rng.random(nrows) > 0.35
        aux_col = rng.random(ncols) > 0.35
        # Plain bool mask (no numeric rules)
        got = base_data.copy()
        _core.apply_mask_inplace(
            got,
            aux_2d,
            valid_min=-9.0,
            valid_max=60.0,
            excl_ranges=[(10.0, 12.0)],
            excl_vals=[-1.8],
            excl_tol=1e-6,
        )
        keep_d = _eval_data_keep(
            base_data, ex_vals=[-1.8], ex_range=(10.0, 12.0), val_range=(-9.0, 60.0), tol=1e-6
        )
        ref = base_data.copy()
        ref[~(keep_d & aux_2d)] = np.nan
        np.testing.assert_array_equal(got, ref)
        assert _core.aux_any_valid(aux_2d) is bool(np.any(aux_2d))
        assert _core.aux_any_valid(np.zeros((nrows, ncols), dtype=np.bool_)) is False

        # 1D row and col broadcasts on square matrix
        got_r = base_data.copy()
        _core.apply_mask_inplace(got_r, aux_row, aux_axis=0)
        ref_r = base_data.copy()
        ref_r[~aux_row, :] = np.nan
        np.testing.assert_array_equal(got_r, ref_r)

        got_c = base_data.copy()
        _core.apply_mask_inplace(got_c, aux_col, aux_axis=1)
        ref_c = base_data.copy()
        ref_c[:, ~aux_col] = np.nan
        np.testing.assert_array_equal(got_c, ref_c)
        return

    if np.issubdtype(aux_dtype, np.integer):
        aux_2d = rng.integers(0, 30, size=(nrows, ncols)).astype(aux_dtype)
        aux_2d[0, 3] = aux_dtype(15)
        aux_2d[0, 4] = aux_dtype(5)
        aux_2d[0, 5] = aux_dtype(10)  # aux_excl_vals priority
        na_code = 255 if aux_dtype is np.uint8 else -99
        aux_2d[2, :] = aux_dtype(na_code)
        aux_row = aux_2d[:, 0].copy()
        aux_col = aux_2d[0, :].copy()
        lo_a, hi_a = 5.0, 15.0
        na_vals = [na_code]
        ex_vals = [10]
        tol = 1e-6
    else:
        aux_2d = rng.uniform(-0.2, 0.4, size=(nrows, ncols)).astype(aux_dtype)
        aux_2d[0, 3] = aux_dtype(0.15)  # NEP 50 float32 boundary!
        aux_2d[0, 4] = aux_dtype(0.0)
        aux_2d[0, 5] = aux_dtype(0.05)  # aux_excl_vals priority
        aux_2d[2, 0] = np.nan
        aux_2d[2, 1] = np.inf
        aux_2d[2, 2] = -np.inf
        aux_2d[2, 3] = aux_dtype(-999.0)
        aux_row = aux_2d[:, 0].copy()
        aux_col = aux_2d[0, :].copy()
        lo_a, hi_a = 0.0, 0.15
        na_vals = [-999.0]
        ex_vals = [0.05]
        tol = 1e-6

    for inc_mode in ("both", "left", "right", "neither"):
        inc_lo, inc_hi = _parse_inclusive(inc_mode, "aux_inclusive")
        for nan_valid in (True, False):
            # 2D full + fused primary data rules
            got = base_data.copy()
            _core.apply_mask_inplace(
                got,
                aux_2d,
                valid_min=-9.0,
                valid_max=60.0,
                excl_ranges=[(10.0, 12.0)],
                excl_vals=[-1.8],
                excl_tol=tol,
                aux_min=lo_a,
                aux_max=hi_a,
                aux_inc_min=inc_lo,
                aux_inc_max=inc_hi,
                aux_na_vals=[float(v) for v in na_vals],
                aux_excl_vals=[float(v) for v in ex_vals],
                aux_nan_as_valid=nan_valid,
                aux_tol=tol,
            )
            keep_d = _eval_data_keep(
                base_data, ex_vals=[-1.8], ex_range=(10.0, 12.0), val_range=(-9.0, 60.0), tol=tol
            )
            keep_a = _eval_aux_keep(
                aux_2d,
                lo_a=lo_a,
                hi_a=hi_a,
                inc_lo=inc_lo,
                inc_hi=inc_hi,
                na_vals=na_vals,
                ex_vals=ex_vals,
                aux_nan_as_valid=nan_valid,
                tol=tol,
            )
            ref = base_data.copy()
            ref[~(keep_d & keep_a)] = np.nan
            np.testing.assert_array_equal(got, ref)
            assert _core.aux_any_valid(
                aux_2d,
                aux_min=lo_a,
                aux_max=hi_a,
                aux_inc_min=inc_lo,
                aux_inc_max=inc_hi,
                aux_na_vals=[float(v) for v in na_vals],
                aux_excl_vals=[float(v) for v in ex_vals],
                aux_nan_as_valid=nan_valid,
                aux_tol=tol,
            ) is bool(np.any(keep_a))

            # 1D row broadcast (aux_axis=0) and col broadcast (aux_axis=1)
            for aux_1d, axis in ((aux_row, 0), (aux_col, 1)):
                got_1d = base_data.copy()
                _core.apply_mask_inplace(
                    got_1d,
                    aux_1d,
                    aux_min=lo_a,
                    aux_max=hi_a,
                    aux_inc_min=inc_lo,
                    aux_inc_max=inc_hi,
                    aux_na_vals=[float(v) for v in na_vals],
                    aux_excl_vals=[float(v) for v in ex_vals],
                    aux_nan_as_valid=nan_valid,
                    aux_tol=tol,
                    aux_axis=axis,
                )
                keep_1d = _eval_aux_keep(
                    aux_1d,
                    lo_a=lo_a,
                    hi_a=hi_a,
                    inc_lo=inc_lo,
                    inc_hi=inc_hi,
                    na_vals=na_vals,
                    ex_vals=ex_vals,
                    aux_nan_as_valid=nan_valid,
                    tol=tol,
                )
                ref_1d = base_data.copy()
                if axis == 0:
                    ref_1d[~keep_1d, :] = np.nan
                else:
                    ref_1d[:, ~keep_1d] = np.nan
                np.testing.assert_array_equal(got_1d, ref_1d)


def test_rust_bool_aux_numeric_rules_and_mixed_dtype_reuse_primary_data() -> None:
    """Verify BoolAuxRules numeric mode and float32->float64 reuse_primary_data masking parity."""
    from marine_extremes import _core
    from marine_extremes.streaming import SpatialTile, _load_tile_2d

    data = np.array([[10.0, 20.0, 30.0], [40.0, 50.0, 60.0]], dtype=np.float64)
    aux_b = np.array([[True, False, True], [False, True, False]], dtype=np.bool_)
    got = data.copy()
    _core.apply_mask_inplace(got, aux_b, aux_min=0.5, aux_inc_min=True)
    ref = data.copy()
    ref[~aux_b] = np.nan
    np.testing.assert_array_equal(got, ref)
    assert _core.aux_any_valid(aux_b, aux_min=0.5, aux_excl_vals=[1.0]) is False

    # Mixed dtype: float32 DataArray loaded into float64 with reuse_primary_data=True
    vals = np.array([[[15.0, 99.0], [-1.8, 22.0]], [[18.0, 25.0], [10.5, 20.0]]], dtype=np.float32)
    da = xr.DataArray(vals, dims=("time", "lat", "lon"))
    mask = mx.build_mask(data=da, valid_range=(-9.0, 60.0), exclude_value=[-1.8], exclude_range=(10.0, 11.0))
    tile = SpatialTile(
        isel_dict={"lat": slice(0, 2), "lon": slice(0, 2)},
        tile_shape=(2, 2),
        flat_start=0,
        flat_end=4,
    )
    loaded = _load_tile_2d(da, tile, "time", None, np.dtype(np.float64), mask, time_first=False)
    # Primary data rules must evaluate on native float32 before widening to float64 (float32(-1.8) != float64(-1.8)).
    assert np.isnan(loaded[2, 0])
    expected_f32 = vals.copy()
    expected_f32[expected_f32 > 60.0] = np.nan
    expected_f32[expected_f32 == np.float32(-1.8)] = np.nan
    expected_f32[(expected_f32 >= 10.0) & (expected_f32 <= 11.0)] = np.nan
    expected = expected_f32.astype(np.float64).transpose(1, 2, 0).reshape(4, 2)
    np.testing.assert_array_equal(loaded, expected)

    # Out-of-range i32 integer sentinels with tol=1-1e-10 must keep i32::MAX / i32::MIN identically to NumPy
    from marine_extremes.masking import _eval_aux_keep

    a_i32 = np.array([[2_147_483_647, -2_147_483_648]], dtype=np.int32)
    d_i32 = np.array([[10.0, 20.0]], dtype=np.float64)
    _core.apply_mask_inplace(d_i32, a_i32, aux_excl_vals=[2_147_483_648.0, -2_147_483_649.0], aux_tol=1.0 - 1e-10)
    keep_np = _eval_aux_keep(
        a_i32,
        lo_a=None,
        hi_a=None,
        inc_lo=True,
        inc_hi=True,
        na_vals=None,
        ex_vals=[2_147_483_648, -2_147_483_649],
        aux_nan_as_valid=False,
        tol=1.0 - 1e-10,
    )
    assert keep_np.tolist() == [[True, True]]
    np.testing.assert_array_equal(d_i32, np.array([[10.0, 20.0]]))
