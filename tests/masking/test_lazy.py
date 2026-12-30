from __future__ import annotations

from pathlib import Path

import dask.array as da_dask
import numpy as np
import pandas as pd
import pytest
import xarray as xr

import marine_extremes as mx
from tests.support.synthetic import make_sst_sic_grid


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

        def spy_load_tile(opened, tile, time_slice=None, dtype=np.float64):
            nonlocal spy_calls
            spy_calls += 1
            # Verify reuse_primary_data is active so SST is never read twice
            assert isinstance(opened.mask, mx.LazyMask) and opened.mask.reuse_primary_data
            return orig_load_tile(opened, tile, time_slice=time_slice, dtype=dtype)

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
    sst_base, _ = make_sst_sic_grid(start="2001-01-01", end="2004-12-31", n_lat=4, n_lon=4, seed=51)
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


def test_date_mask_dimension_aligns_to_time():
    dates = pd.date_range("2001", periods=10)
    data = xr.DataArray(np.ones(10), dims="time", coords={"time": dates})
    mask = xr.DataArray(np.arange(10) > 1, dims="date", coords={"date": dates})
    with mx.detect(data, mask=mask, align_time="date", baseline=mx.FixedThreshold(threshold_high=.5)) as result:
        assert result.events.to_pandas()["duration"].tolist() == [8]
