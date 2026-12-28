"""Tests for built-in lightweight CF resolution, optional cf-xarray enhancement, and units warnings."""

from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import xarray as xr

import marine_extremes as mx
import marine_extremes.cf as cf_mod
from marine_extremes import streaming
from marine_extremes import streaming as _rc2iogeo_streaming
from marine_extremes.config import _extract_unscaled_int_fill_values
from marine_extremes.spool import _spool_direct_worker
from marine_extremes.streaming import OpenedInput, open_data_input


def _configure_cf_mode(monkeypatch: pytest.MonkeyPatch, with_cf_xarray: bool) -> None:
    """Force built-in-only (False) or optional cf-xarray (True) resolution for isolated testing."""
    if not with_cf_xarray:
        monkeypatch.setattr(cf_mod, "_get_cf_accessor", lambda _obj: None)
    elif not cf_mod.has_cf_xarray():
        pytest.skip("cf-xarray not installed")


def _make_sst_cube(
    time_dim: str = "time",
    time_vals: np.ndarray | pd.DatetimeIndex | None = None,
    n_lat: int = 2,
    n_lon: int = 2,
    seed: int = 42,
) -> xr.DataArray:
    if time_vals is None:
        time_vals = pd.date_range("2000-01-01", "2004-12-31", freq="D")
    nt = len(time_vals)
    rng = np.random.default_rng(seed)
    t_idx = np.arange(nt, dtype=np.float64)
    seas = (20.0 + 3.0 * np.sin(2.0 * np.pi * t_idx / 365.25))[:, None, None]
    noise = rng.normal(0.0, 0.6, size=(nt, n_lat, n_lon))
    for i in range(1, nt):
        noise[i] = 0.8 * noise[i - 1] + 0.5 * noise[i]
    # Inject a clear warm spike so events are detected
    noise[500:512, :, :] += 3.5
    lats = np.linspace(-30.0, -30.0 + (n_lat - 1), n_lat)
    lons = np.linspace(150.0, 150.0 + (n_lon - 1), n_lon)
    return xr.DataArray(
        seas + noise,
        dims=(time_dim, "lat", "lon"),
        coords={time_dim: time_vals, "lat": lats, "lon": lons},
        name="sst",
    )


def test_resolve_time_dim_tiers_and_strict_explicit():
    dates = pd.date_range("2020-01-01", periods=10, freq="D")

    # Fast path: "time"
    da_time = xr.DataArray(np.zeros((10, 2)), dims=("time", "lat"), coords={"time": dates, "lat": [0, 1]})
    assert cf_mod.resolve_time_dim(da_time, "auto") == "time"
    assert cf_mod.resolve_time_dim(da_time, None) == "time"

    # ERA5-like "valid_time" via datetime64 dtype
    da_era5 = xr.DataArray(np.zeros((10, 2)), dims=("valid_time", "lat"), coords={"valid_time": dates, "lat": [0, 1]})
    assert cf_mod.resolve_time_dim(da_era5, "auto") == "valid_time"
    assert cf_mod.resolve_time_dim(da_era5, None) == "valid_time"

    # NEMO/ORAS5-like "time_counter" via CF axis="T" (even on numeric coord)
    da_nemo = xr.DataArray(
        np.zeros((10, 2)),
        dims=("time_counter", "lat"),
        coords={"time_counter": ("time_counter", np.arange(10), {"axis": "T"}), "lat": [0, 1]},
    )
    assert cf_mod.resolve_time_dim(da_nemo, "auto") == "time_counter"

    # ROMS-like "ocean_time" with cftime 360_day & CF units
    cftime = pytest.importorskip("cftime")
    cf_dates = np.array([cftime.Datetime360Day(2000, 1, d + 1) for d in range(10)], dtype=object)
    da_roms = xr.DataArray(
        np.zeros((10, 2)),
        dims=("ocean_time", "lat"),
        coords={"ocean_time": ("ocean_time", cf_dates, {"units": "days since 1980-01-01"}), "lat": [0, 1]},
    )
    assert cf_mod.resolve_time_dim(da_roms, "auto") == "ocean_time"

    # Tier 4 case-insensitive common name fallback (numeric coord, no CF attrs)
    da_upper = xr.DataArray(
        np.zeros((10, 2)),
        dims=("VALID_TIME", "lat"),
        coords={"VALID_TIME": np.arange(10), "lat": [0, 1]},
    )
    assert cf_mod.resolve_time_dim(da_upper, "auto") == "VALID_TIME"

    # Ambiguous time dimensions raise ValueError
    da_ambig = xr.DataArray(
        np.zeros((5, 5)),
        dims=("valid_time", "time_counter"),
        coords={"valid_time": dates[:5], "time_counter": dates[:5]},
    )
    with pytest.raises(ValueError, match="Ambiguous time dimensions"):
        cf_mod.resolve_time_dim(da_ambig, "auto")

    # Missing time dimension raises ValueError
    da_notime = xr.DataArray(np.zeros((2, 3)), dims=("lat", "lon"), coords={"lat": [0, 1], "lon": [10, 11, 12]})
    with pytest.raises(ValueError, match="Could not infer time dimension"):
        cf_mod.resolve_time_dim(da_notime, "auto")

    # Explicit time_dim stays strict
    assert cf_mod.resolve_time_dim(da_time, "time") == "time"
    with pytest.raises(ValueError, match="Time dimension 'missing' not found"):
        cf_mod.resolve_time_dim(da_time, "missing")

    # Raw numpy arrays & pandas Series resolve to synthetic "time" under default time_dim="auto"
    opened_np = open_data_input(np.ones(10), time=dates)
    assert opened_np.time_dim == "time"
    opened_ser = open_data_input(pd.Series(np.ones(10), index=dates, name="sst"))
    assert opened_ser.time_dim == "time"


def test_resolve_time_dim_tiering_nat_nan_and_encoding_units():
    dates = pd.date_range("2020-01-01", periods=5, freq="D")

    # Tier 1 explicit axis="T" beats Tier 2 encoding["units"] on another dim
    da_t1_wins = xr.DataArray(
        np.zeros((5, 5)),
        dims=("init_time", "valid_time"),
        coords={
            "init_time": ("init_time", np.arange(5)),
            "valid_time": ("valid_time", np.arange(5), {"axis": "T"}),
        },
    )
    da_t1_wins.coords["init_time"].encoding["units"] = "days since 2020-01-01"
    assert cf_mod.resolve_time_dim(da_t1_wins, "auto") == "valid_time"

    # Both encoding["units"] and datetime64 are Tier 2 -> raises Ambiguous time dimensions
    da_t2_ambig = xr.DataArray(
        np.zeros((5, 5)),
        dims=("init_time", "valid_time"),
        coords={
            "init_time": ("init_time", np.arange(5)),
            "valid_time": dates,
        },
    )
    da_t2_ambig.coords["init_time"].encoding["units"] = "days since 2020-01-01"
    with pytest.raises(ValueError, match="Ambiguous time dimensions"):
        cf_mod.resolve_time_dim(da_t2_ambig, "auto")

    # Object coord containing pd.NaT or np.float32('nan') before strings is NOT mistaken for datetime
    da_nat_str = xr.DataArray(
        np.zeros((3, 5)),
        dims=("station", "valid_time"),
        coords={
            "station": np.array([pd.NaT, "foo", "bar"], dtype=object),
            "valid_time": dates,
        },
    )
    assert cf_mod.resolve_time_dim(da_nat_str, "auto") == "valid_time"

    da_f32nan_str = xr.DataArray(
        np.zeros((3, 5)),
        dims=("station", "valid_time"),
        coords={
            "station": np.array([np.float32("nan"), "foo", "bar"], dtype=object),
            "valid_time": dates,
        },
    )
    assert cf_mod.resolve_time_dim(da_f32nan_str, "auto") == "valid_time"


@pytest.mark.parametrize("ext", [".nc", ".zarr", ".mat", ".parquet"])
def test_end_to_end_non_time_dim_roundtrip(tmp_path: Path, ext: str):
    da = _make_sst_cube(time_dim="valid_time")
    ds = xr.Dataset({"analysed_sst": da})
    ds["analysed_sst"].attrs["standard_name"] = "sea_surface_foundation_temperature"

    clim = mx.compute_climatology(ds, var="sst")
    assert clim["seas"].dims == ("lat", "lon", "doy")

    out_path = tmp_path / f"valid_time_out{ext}"
    res = mx.detect(ds, var="sst", event="both", out=out_path)
    if ext != ".parquet":
        assert res.intensity_ts.dims == ("lat", "lon", "valid_time")
    assert len(res.events) > 0

    reopened = mx.open(out_path)
    pd.testing.assert_frame_equal(
        reopened.events.sel(lat=-30.0, lon=150.0).reset_index(drop=True),
        res.events.sel(lat=-30.0, lon=150.0).reset_index(drop=True),
    )
    if ext != ".parquet":
        assert reopened.intensity_ts.dims == ("lat", "lon", "valid_time")
        np.testing.assert_allclose(reopened.clim.values, res.clim.values, equal_nan=True)
        np.testing.assert_allclose(reopened.intensity_ts.values, res.intensity_ts.values, equal_nan=True)
    reopened.close()
    res.close()


def test_mismatched_clim_data_and_external_climatology_time_dims():
    da = _make_sst_cube(time_dim="valid_time")
    da_clim = da.rename({"valid_time": "time"})

    # FixedBaseline(clim_data=...) with mismatched time dim ("time" vs "valid_time")
    res_fixed_clim = mx.detect(
        da,
        baseline=mx.FixedBaseline("2000-01-01", "2003-12-31", clim_data=da_clim),
    )
    assert res_fixed_clim.intensity_ts.dims == ("lat", "lon", "valid_time")

    # Time-series ExternalClimatology with mismatched time dim ("time" vs "valid_time")
    res_base = mx.detect(da, event="high")
    doy_idx = xr.DataArray(da["valid_time"].dt.dayofyear.values, dims=("time",))
    # Map simple DOY climatology to daily time-series layout under dim "time"
    seas_t = res_base.clim.sel(doy=doy_idx).drop_vars("doy").assign_coords(time=da_clim["time"])
    hi_t = res_base.thresh_high.sel(doy=doy_idx).drop_vars("doy").assign_coords(time=da_clim["time"])
    res_ext = mx.detect(
        da,
        event="high",
        baseline=mx.ExternalClimatology(seas=seas_t, thresh_high=hi_t),
    )
    assert res_ext.intensity_ts.dims == ("lat", "lon", "valid_time")
    assert len(res_ext.events) > 0


@pytest.mark.parametrize("with_cf_xarray", [False, True])
def test_var_none_filters_cf_auxiliary_and_refuses_multi_science_vars(
    monkeypatch: pytest.MonkeyPatch, with_cf_xarray: bool
):
    _configure_cf_mode(monkeypatch, with_cf_xarray)
    dates = pd.date_range("2000-01-01", periods=10, freq="D")
    nt = len(dates)

    # Empty dataset raises ValueError
    with pytest.raises(ValueError, match="no data variables"):
        cf_mod.select_dataset_var(xr.Dataset(), None)

    # 1. CMIP6-like Dataset: tos + time_bnds + lat_bnds + lon_bnds + 0D crs
    ds_cmip = xr.Dataset(
        {
            "tos": (
                ("time", "lat", "lon"),
                np.ones((nt, 2, 2)),
                {"standard_name": "sea_surface_temperature", "grid_mapping": "crs"},
            ),
            "time_bnds": (("time", "bnds"), np.zeros((nt, 2))),
            "lat_bnds": (("lat", "bnds"), np.zeros((2, 2))),
            "lon_bnds": (("lon", "bnds"), np.zeros((2, 2))),
            "crs": ((), 0, {"grid_mapping_name": "latitude_longitude"}),
        },
        coords={
            "time": ("time", dates, {"bounds": "time_bnds"}),
            "lat": ("lat", [-10.0, -9.0], {"bounds": "lat_bnds"}),
            "lon": ("lon", [120.0, 121.0], {"bounds": "lon_bnds"}),
        },
    )
    assert cf_mod.select_dataset_var(ds_cmip, None).name == "tos"

    # 2. GHRSST/OSTIA-like Dataset: ancillary_variables + extended grid_mapping + cell_measures
    ds_ostia = xr.Dataset(
        {
            "analysed_sst": (
                ("time", "lat", "lon"),
                np.full((nt, 2, 2), 295.0),
                {
                    "standard_name": "sea_surface_foundation_temperature",
                    "ancillary_variables": "analysis_error sea_ice_fraction mask",
                    "grid_mapping": "crs: lat lon",
                    "cell_measures": "area: areacello",
                },
            ),
            "analysis_error": (("time", "lat", "lon"), np.full((nt, 2, 2), 0.1)),
            "sea_ice_fraction": (("time", "lat", "lon"), np.zeros((nt, 2, 2))),
            "mask": (("time", "lat", "lon"), np.ones((nt, 2, 2))),
            "areacello": (("lat", "lon"), np.ones((2, 2))),
            "crs": ((), 0),
        },
        coords={"time": dates, "lat": [-10.0, -9.0], "lon": [120.0, 121.0]},
    )
    assert cf_mod.select_dataset_var(ds_ostia, None).name == "analysed_sst"

    # 3. Static 2D mask without CF attrs is filtered by presence of time dim
    ds_static_mask = xr.Dataset(
        {
            "sst": (("time", "lat", "lon"), np.ones((nt, 2, 2))),
            "mask": (("lat", "lon"), np.ones((2, 2))),
        },
        coords={"time": dates, "lat": [-10.0, -9.0], "lon": [120.0, 121.0]},
    )
    assert cf_mod.select_dataset_var(ds_static_mask, None).name == "sst"

    # 4. OISST multi-science Dataset refuses to guess
    ds_oisst_multi = xr.Dataset(
        {
            "sst": (("time", "lat", "lon"), np.ones((nt, 2, 2))),
            "anom": (("time", "lat", "lon"), np.zeros((nt, 2, 2))),
            "err": (("time", "lat", "lon"), np.zeros((nt, 2, 2))),
            "ice": (("time", "lat", "lon"), np.zeros((nt, 2, 2))),
        },
        coords={"time": dates, "lat": [-10.0, -9.0], "lon": [120.0, 121.0]},
    )
    with pytest.raises(ValueError, match="multiple variables"):
        cf_mod.select_dataset_var(ds_oisst_multi, None)

    # 5. Multi-variable thetao + so refuses to guess
    ds_ocean_multi = xr.Dataset(
        {
            "thetao": (("time", "lat", "lon"), np.ones((nt, 2, 2))),
            "so": (("time", "lat", "lon"), np.full((nt, 2, 2), 35.0)),
        },
        coords={"time": dates, "lat": [-10.0, -9.0], "lon": [120.0, 121.0]},
    )
    with pytest.raises(ValueError, match="multiple variables"):
        cf_mod.select_dataset_var(ds_ocean_multi, None)


@pytest.mark.parametrize("with_cf_xarray", [False, True])
def test_cf_auxiliary_vars_edge_cases_and_explicit_invalid_time_dim(
    monkeypatch: pytest.MonkeyPatch, with_cf_xarray: bool
):
    _configure_cf_mode(monkeypatch, with_cf_xarray)
    dates = pd.date_range("2000-01-01", periods=5, freq="D")

    # 1. cell_measures with space before colon does NOT mistake measure keyword "area" for auxiliary var
    ds_cell = xr.Dataset(
        {
            "tos": (("time", "lat"), np.ones((5, 2)), {"cell_measures": "area : areacello"}),
            "area": (("time", "lat"), np.ones((5, 2))),
            "areacello": (("lat",), np.ones(2)),
        },
        coords={"time": dates, "lat": [0.0, 1.0]},
    )
    aux_cell = cf_mod.cf_auxiliary_vars(ds_cell)
    assert "areacello" in aux_cell
    assert "area" not in aux_cell
    with pytest.raises(ValueError, match="multiple variables"):
        cf_mod.select_dataset_var(ds_cell, None)

    # 1b. Regex edge cases for cell_measures & grid_mapping (no-space, multi-pair, malformed)
    all_keys = {"sst", "volume", "volcello", "areacello", "crs", "lat"}
    assert cf_mod._extract_cell_measure_vars("area: areacello volume: volcello", all_keys) == {"areacello", "volcello"}
    assert cf_mod._extract_cell_measure_vars("area:areacello", all_keys) == {"areacello"}
    assert cf_mod._extract_cell_measure_vars("area: volume: volcello", all_keys) == {"volcello"}
    assert cf_mod._extract_cell_measure_vars(": sst", all_keys) == set()
    assert cf_mod._extract_cell_measure_vars("area::sst", all_keys) == set()
    assert cf_mod._extract_grid_mapping_vars("crs:lat:lon", all_keys) == {"crs"}

    # 2. grid_mapping with space before colon ("my_crs : lat") + bytes/ndarray attrs + coordinates attr
    ds_edge = xr.Dataset(
        {
            "tos": (
                ("valid_time", "j", "i"),
                np.ones((5, 2, 2)),
                {
                    "grid_mapping": b"my_crs : lat",
                    "ancillary_variables": np.array(["err1", "err2"]),
                    "coordinates": "nav_lat nav_lon",
                },
            ),
            "my_crs": ((), 0),
            "err1": (("valid_time", "j", "i"), np.zeros((5, 2, 2))),
            "err2": (("valid_time", "j", "i"), np.zeros((5, 2, 2))),
            "nav_lat": (("j", "i"), np.zeros((2, 2))),
            "nav_lon": (("j", "i"), np.zeros((2, 2))),
        },
        coords={"valid_time": dates, "j": [0, 1], "i": [0, 1]},
    )
    aux_edge = cf_mod.cf_auxiliary_vars(ds_edge)
    assert {"my_crs", "err1", "err2", "nav_lat", "nav_lon"} <= aux_edge
    assert cf_mod.select_dataset_var(ds_edge, None).name == "tos"

    # 2b. decode_cf() moves coordinates into encoding; reset_coords() still filters them
    ds_decoded = xr.decode_cf(ds_edge).reset_coords(["nav_lat", "nav_lon"])
    assert "coordinates" not in ds_decoded["tos"].attrs
    assert cf_mod.select_dataset_var(ds_decoded, None).name == "tos"

    # 3. Explicit invalid time_dim is never swallowed by select_dataset_var(ds, None)
    ds_static = xr.Dataset(
        {
            "sst": (("valid_time", "lat"), np.ones((5, 2))),
            "mask": (("lat",), np.ones(2)),
        },
        coords={"valid_time": dates, "lat": [0.0, 1.0]},
    )
    with pytest.raises(ValueError, match="Time dimension 'wrong_dim' not found"):
        cf_mod.select_dataset_var(ds_static, None, time_dim="wrong_dim")


def test_multifile_glob_1d_promoted_crs_filtered_without_cf_xarray(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(cf_mod, "_get_cf_accessor", lambda _obj: None)
    for yr in (2000, 2001):
        dates = pd.date_range(f"{yr}-01-01", f"{yr}-12-31", freq="D")
        vals = 20.0 + np.zeros((dates.size, 2, 2))
        if yr == 2001:
            vals[100:110, :, :] = 25.0
        ds = xr.Dataset(
            {
                "tos": (("valid_time", "lat", "lon"), vals),
                # Standalone 0D grid_mapping_name var NOT referenced by tos.attrs["grid_mapping"];
                # open_mfdataset(..., data_vars="all") concatenates it along valid_time into 1D!
                "crs": ((), 0, {"grid_mapping_name": "latitude_longitude"}),
            },
            coords={"valid_time": dates, "lat": [-10.0, -9.0], "lon": [140.0, 141.0]},
        )
        ds.to_netcdf(tmp_path / f"tos_{yr}.nc")

    res = mx.detect(str(tmp_path / "tos_*.nc"), event="high")
    assert res.intensity_ts.dims == ("lat", "lon", "valid_time")
    assert len(res.events) > 0


@pytest.mark.parametrize("with_cf_xarray", [False, True])
def test_var_resolution_exact_standard_name_aliases_and_errors(
    monkeypatch: pytest.MonkeyPatch, with_cf_xarray: bool
):
    _configure_cf_mode(monkeypatch, with_cf_xarray)
    dates = pd.date_range("2000-01-01", periods=5, freq="D")

    # Exact name takes priority over standard_name/alias
    ds_prio = xr.Dataset(
        {
            "sst": (("time", "lat"), np.ones((5, 2))),
            "other": (("time", "lat"), np.zeros((5, 2)), {"standard_name": "sea_surface_temperature"}),
        },
        coords={"time": dates, "lat": [0, 1]},
    )
    assert cf_mod.select_dataset_var(ds_prio, "sst").name == "sst"

    # standard_name exact match
    ds_std = xr.Dataset(
        {"tos": (("time", "lat"), np.ones((5, 2)), {"standard_name": "sea_surface_temperature"})},
        coords={"time": dates, "lat": [0, 1]},
    )
    assert cf_mod.select_dataset_var(ds_std, "sea_surface_temperature").name == "tos"

    # Alias "sst" -> OSTIA analysed_sst via sea_surface_foundation_temperature (with ancillary var)
    ds_ostia = xr.Dataset(
        {
            "analysed_sst": (
                ("time", "lat"),
                np.ones((5, 2)),
                {"standard_name": "sea_surface_foundation_temperature", "ancillary_variables": "err"},
            ),
            "err": (("time", "lat"), np.zeros((5, 2))),
        },
        coords={"time": dates, "lat": [0, 1]},
    )
    assert cf_mod.select_dataset_var(ds_ostia, "sst").name == "analysed_sst"

    # Alias "sst" -> CMIP6 tos without standard_name
    ds_tos_plain = xr.Dataset({"tos": (("time", "lat"), np.ones((5, 2)))}, coords={"time": dates, "lat": [0, 1]})
    assert cf_mod.select_dataset_var(ds_tos_plain, "sst").name == "tos"

    # Alias "salinity" -> so (with and without standard_name)
    ds_sal_std = xr.Dataset(
        {"so": (("time", "lat"), np.full((5, 2), 35.0), {"standard_name": "sea_water_salinity"})},
        coords={"time": dates, "lat": [0, 1]},
    )
    assert cf_mod.select_dataset_var(ds_sal_std, "salinity").name == "so"
    ds_sal_plain = xr.Dataset({"so": (("time", "lat"), np.full((5, 2), 35.0))}, coords={"time": dates, "lat": [0, 1]})
    assert cf_mod.select_dataset_var(ds_sal_plain, "salinity").name == "so"

    # Alias "temp" -> thetao (with and without standard_name)
    ds_temp_std = xr.Dataset(
        {"thetao": (("time", "lat"), np.ones((5, 2)), {"standard_name": "sea_water_potential_temperature"})},
        coords={"time": dates, "lat": [0, 1]},
    )
    assert cf_mod.select_dataset_var(ds_temp_std, "temp").name == "thetao"
    ds_temp_plain = xr.Dataset({"thetao": (("time", "lat"), np.ones((5, 2)))}, coords={"time": dates, "lat": [0, 1]})
    assert cf_mod.select_dataset_var(ds_temp_plain, "temp").name == "thetao"

    # Alias "ph" -> phos (via standard_name) and ph_total (without standard_name)
    ds_ph_std = xr.Dataset(
        {"phos": (("time", "lat"), np.full((5, 2), 8.1), {"standard_name": "sea_water_ph_reported_on_total_scale"})},
        coords={"time": dates, "lat": [0, 1]},
    )
    assert cf_mod.select_dataset_var(ds_ph_std, "ph").name == "phos"
    ds_ph_plain = xr.Dataset({"ph_total": (("time", "lat"), np.full((5, 2), 8.1))}, coords={"time": dates, "lat": [0, 1]})
    assert cf_mod.select_dataset_var(ds_ph_plain, "ph").name == "ph_total"

    # Aliases "pco2" and "co2" -> spco2 (with and without standard_name)
    ds_pco2_std = xr.Dataset(
        {
            "spco2": (
                ("time", "lat"),
                np.full((5, 2), 400.0),
                {"standard_name": "surface_partial_pressure_of_carbon_dioxide_in_sea_water"},
            )
        },
        coords={"time": dates, "lat": [0, 1]},
    )
    assert cf_mod.select_dataset_var(ds_pco2_std, "pco2").name == "spco2"
    assert cf_mod.select_dataset_var(ds_pco2_std, "co2").name == "spco2"
    ds_pco2_plain = xr.Dataset({"spco2": (("time", "lat"), np.full((5, 2), 400.0))}, coords={"time": dates, "lat": [0, 1]})
    assert cf_mod.select_dataset_var(ds_pco2_plain, "pco2").name == "spco2"
    assert cf_mod.select_dataset_var(ds_pco2_plain, "co2").name == "spco2"

    # Case-colliding alias variables (SST vs Sst) raise ValueError instead of silent dict overwrite
    ds_case_ambig = xr.Dataset(
        {
            "SST": (("time", "lat"), np.ones((5, 2))),
            "Sst": (("time", "lat"), np.zeros((5, 2))),
        },
        coords={"time": dates, "lat": [0, 1]},
    )
    with pytest.raises(ValueError, match="Multiple variables"):
        cf_mod.select_dataset_var(ds_case_ambig, "sst")

    # Ambiguous standard_name / alias match raises ValueError
    ds_ambig = xr.Dataset(
        {
            "sst_day": (("time", "lat"), np.ones((5, 2)), {"standard_name": "sea_surface_temperature"}),
            "sst_night": (("time", "lat"), np.ones((5, 2)), {"standard_name": "sea_surface_temperature"}),
        },
        coords={"time": dates, "lat": [0, 1]},
    )
    with pytest.raises(ValueError, match="Multiple variables"):
        cf_mod.select_dataset_var(ds_ambig, "sea_surface_temperature")
    with pytest.raises(ValueError, match="Multiple variables"):
        cf_mod.select_dataset_var(ds_ambig, "sst")

    # Missing variable raises KeyError
    with pytest.raises(KeyError, match="not found in dataset"):
        cf_mod.select_dataset_var(ds_tos_plain, "nonexistent")


@pytest.mark.parametrize("with_cf_xarray", [False, True])
def test_external_climatology_file_with_auxiliary_bounds_and_coords(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, with_cf_xarray: bool
):
    _configure_cf_mode(monkeypatch, with_cf_xarray)
    da = _make_sst_cube(time_dim="time")
    clim_ds = mx.compute_climatology(da)
    clim_nc = tmp_path / "ext_clim.nc"
    hi_nc = tmp_path / "ext_hi.nc"

    # Rename primary var and attach CF bounds + 2D coordinates stored in data_vars
    ds_s = xr.Dataset(
        {
            "climatology": (
                ("lat", "lon", "doy"),
                clim_ds["seas"].transpose("lat", "lon", "doy").values,
                {"coordinates": "nav_lat nav_lon"},
            ),
            "lat_bnds": (("lat", "bnds"), np.zeros((2, 2))),
            "lon_bnds": (("lon", "bnds"), np.zeros((2, 2))),
            "nav_lat": (("lat", "lon"), np.zeros((2, 2))),
            "nav_lon": (("lat", "lon"), np.zeros((2, 2))),
        },
        coords={
            "lat": ("lat", clim_ds["lat"].values, {"bounds": "lat_bnds"}),
            "lon": ("lon", clim_ds["lon"].values, {"bounds": "lon_bnds"}),
            "doy": clim_ds["doy"].values,
        },
    )
    ds_h = xr.Dataset(
        {
            "hi_val": (("lat", "lon", "doy"), clim_ds["thresh_high"].transpose("lat", "lon", "doy").values),
            "lat_bnds": (("lat", "bnds"), np.zeros((2, 2))),
        },
        coords={
            "lat": ("lat", clim_ds["lat"].values, {"bounds": "lat_bnds"}),
            "lon": clim_ds["lon"].values,
            "doy": clim_ds["doy"].values,
        },
    )
    ds_s.to_netcdf(clim_nc)
    ds_h.to_netcdf(hi_nc)

    res_ext = mx.detect(da, baseline=mx.ExternalClimatology(seas=clim_nc, thresh_high=hi_nc))
    res_dir = mx.detect(da)
    pd.testing.assert_frame_equal(res_ext.events.to_pandas(), res_dir.events.to_pandas())


def test_units_mismatch_warning_stacklevel_handle_close_and_udunits(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    da_c = _make_sst_cube(time_dim="time")
    da_c.attrs["units"] = "degrees_C"
    da_k = da_c + 273.15
    da_k.attrs["units"] = "K"

    # Kelvin data + Celsius-like lower_bound -> UserWarning pointing to caller line (__file__)
    with warnings.catch_warnings(record=True) as rec_warn:
        warnings.simplefilter("always")
        res_k = mx.detect(da_k, event="mcs", lower_bound=-1.8)
    user_warns = [w for w in rec_warn if issubclass(w.category, UserWarning)]
    assert len(user_warns) == 1
    assert "Kelvin" in str(user_warns[0].message)
    assert user_warns[0].filename == __file__

    with warnings.catch_warnings(record=True) as rec_k:
        warnings.simplefilter("always")
        res_k_ref = mx.detect(da_k, event="mcs", lower_bound=271.35)
    assert not [w for w in rec_k if issubclass(w.category, UserWarning)]
    np.testing.assert_allclose(res_k.clim.values, res_k_ref.clim.values)

    # Space-separated UDUNITS & bytes units
    for c_unit in ("°C", "degrees Celsius", "deg C", "° C"):
        da_u = da_c.copy()
        da_u.attrs["units"] = c_unit
        with pytest.warns(UserWarning, match="Celsius"):
            cf_mod.warn_if_units_mismatch(da_u, 271.35, stacklevel=2)

    for k_unit in ("deg K", "degree Kelvin", b"K"):
        da_u = da_k.copy()
        da_u.attrs["units"] = k_unit
        with pytest.warns(UserWarning, match="Kelvin"):
            cf_mod.warn_if_units_mismatch(da_u, -1.8, stacklevel=2)

    # Non-finite lower_bound & matching units produce no warning
    with warnings.catch_warnings(record=True) as rec_ok:
        warnings.simplefilter("always")
        mx.detect(da_c, event="mcs", lower_bound=-1.8)
        mx.detect(da_k, event="mcs", lower_bound=None)
        cf_mod.warn_if_units_mismatch(da_k, float("-inf"))
        cf_mod.warn_if_units_mismatch(da_k, float("nan"))
    assert not [w for w in rec_ok if issubclass(w.category, UserWarning)]

    # Under warnings.simplefilter("error"), NetCDF file handles opened by detect() are still closed
    nc_k = tmp_path / "sst_k.nc"
    xr.Dataset({"sst": da_k}).to_netcdf(nc_k)
    close_calls = 0
    orig_close = OpenedInput.close

    def _spy_close(self: OpenedInput) -> None:
        nonlocal close_calls
        close_calls += 1
        orig_close(self)

    monkeypatch.setattr(OpenedInput, "close", _spy_close)
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        with pytest.raises(UserWarning, match="Kelvin"):
            mx.detect(nc_k, event="mcs", lower_bound=-1.8)
    assert close_calls == 1


def test_fast_path_and_optional_cf_xarray_hooks_including_tier3_ambiguity(
    monkeypatch: pytest.MonkeyPatch,
):
    dates = pd.date_range("2000-01-01", periods=5, freq="D")
    ds_fast = xr.Dataset(
        {"sst": (("time", "lat"), np.ones((5, 2)))},
        coords={"time": dates, "lat": [0.0, 1.0]},
    )

    # sys.modules["cf_xarray"] = None sentinel disables accessor even if ds has a "cf" variable
    ds_cf_var = xr.Dataset({"cf": (("time", "lat"), np.ones((5, 2)))}, coords={"time": dates, "lat": [0.0, 1.0]})
    with monkeypatch.context() as mp:
        mp.setitem(sys.modules, "cf_xarray", None)
        assert cf_mod._get_cf_accessor(ds_cf_var) is None

    def _forbid_cf(_obj):
        raise AssertionError("_get_cf_accessor should not be called on fast path")

    monkeypatch.setattr(cf_mod, "_get_cf_accessor", _forbid_cf)
    assert cf_mod.select_dataset_var(ds_fast, "sst").name == "sst"
    assert cf_mod.resolve_time_dim(ds_fast, "auto") == "time"

    # Stubbed cf-xarray accessor tests (no global xarray accessor mutation)
    ds_stub = xr.Dataset(
        {
            "my_custom_sst": (("custom_t", "lat"), np.ones((5, 2))),
            "extra_bnds": (("lat", "bnds"), np.zeros((2, 2))),
        },
        coords={"custom_t": np.arange(5), "lat": [0.0, 1.0]},
    )

    class _StubAccessor:
        def __init__(self, obj, axes=None):
            self._obj = obj
            self.axes = axes or {}
            self.standard_names = {}
            self.bounds = {"lat": ["extra_bnds"]}
            self.grid_mapping_names = {}

        @property
        def cell_measures(self):
            raise TypeError("malformed cell_measures")

        def __getitem__(self, key):
            if key == ["my_criterion"] or key == "my_criterion":
                return self._obj[["my_custom_sst"]]
            raise KeyError(key)

        def guess_coord_axis(self, verbose: bool = False):
            return SimpleNamespace(dims=self._obj.dims, _guessed_axes={"T": ["custom_t"]})

    def _fake_get_cf_accessor(obj):
        if hasattr(obj, "_guessed_axes"):
            return _StubAccessor(ds_stub, axes=obj._guessed_axes)
        if hasattr(obj, "dims") and "t" in obj.dims and "step_idx" in obj.dims:
            return _StubAccessor(obj, axes={"T": ["step_idx", "t"]})
        return _StubAccessor(obj)

    monkeypatch.setattr(cf_mod, "_get_cf_accessor", _fake_get_cf_accessor)
    # Faulty cell_measures property must not drop bounds ("extra_bnds")
    assert "extra_bnds" in cf_mod.cf_auxiliary_vars(ds_stub)
    assert cf_mod.select_dataset_var(ds_stub, "my_criterion").name == "my_custom_sst"
    assert cf_mod.select_dataset_var(ds_stub, None).name == "my_custom_sst"
    assert cf_mod.resolve_time_dim(ds_stub, "auto") == "custom_t"

    # Tier 3 multi-time-dim ambiguity must raise ValueError instead of falling through to Tier 4 ("t")
    da_t3_ambig = xr.DataArray(
        np.zeros((5, 5)),
        dims=("step_idx", "t"),
        coords={"step_idx": np.arange(5), "t": np.arange(5)},
    )
    with pytest.raises(ValueError, match="Ambiguous time dimensions"):
        cf_mod.resolve_time_dim(da_t3_ambig, "auto")


@pytest.mark.skipif(not cf_mod.has_cf_xarray(), reason="cf-xarray not installed")
def test_real_cf_xarray_custom_criteria_integration():
    import cf_xarray

    dates = pd.date_range("2000-01-01", "2002-12-31", freq="D")
    rng = np.random.default_rng(7)
    vals = 20.0 + rng.normal(0.0, 0.5, size=(dates.size, 2, 2))
    vals[200:212, :, :] += 4.0
    ds = xr.Dataset(
        {
            "temp_custom_42": (
                ("time", "lat", "lon"),
                vals,
                {"standard_name": "custom_ocean_temp", "units": "degC"},
            )
        },
        coords={"time": dates, "lat": [-10.0, -9.0], "lon": [140.0, 141.0]},
    )
    with cf_xarray.set_options(custom_criteria={"my_sst": {"standard_name": "custom_ocean_temp"}}):
        assert cf_mod.select_dataset_var(ds, "my_sst").name == "temp_custom_42"
        res = mx.detect(ds, var="my_sst", event="high")
        assert len(res.events) > 0


@pytest.mark.skipif(not cf_mod.has_cf_xarray(), reason="cf-xarray not installed")
def test_real_cf_xarray_curvilinear_cmip6_aux_and_time_axis():
    dates = pd.date_range("2000-01-01", "2001-12-31", freq="D")
    nt = dates.size
    rng = np.random.default_rng(19)
    tos_vals = 22.0 + rng.normal(0.0, 0.5, size=(nt, 2, 3))
    tos_vals[150:162, :, :] += 3.5
    lat2d = np.array([[-10.0, -10.0, -10.0], [-9.0, -9.0, -9.0]])
    lon2d = np.array([[120.0, 121.0, 122.0], [120.2, 121.2, 122.2]])

    ds_cmip = xr.Dataset(
        {
            "tos": (
                ("time", "j", "i"),
                tos_vals,
                {
                    "standard_name": "sea_surface_temperature",
                    "units": "degC",
                    "cell_measures": "area: areacello",
                    "grid_mapping": "crs",
                },
            ),
            "time_bnds": (("time", "bnds"), np.zeros((nt, 2))),
            "vertices_latitude": (("j", "i", "vertices"), np.zeros((2, 3, 4))),
            "vertices_longitude": (("j", "i", "vertices"), np.zeros((2, 3, 4))),
            "areacello": (("j", "i"), np.ones((2, 3))),
            "crs": ((), 0, {"grid_mapping_name": "latitude_longitude"}),
        },
        coords={
            "time": ("time", dates, {"bounds": "time_bnds"}),
            "j": np.arange(2),
            "i": np.arange(3),
            "latitude": (("j", "i"), lat2d, {"bounds": "vertices_latitude"}),
            "longitude": (("j", "i"), lon2d, {"bounds": "vertices_longitude"}),
        },
    )
    aux = cf_mod.cf_auxiliary_vars(ds_cmip)
    assert {"time_bnds", "vertices_latitude", "vertices_longitude", "areacello", "crs"} <= aux
    assert cf_mod.select_dataset_var(ds_cmip, None).name == "tos"
    res = mx.detect(ds_cmip, event="high")
    assert res.clim.dims == ("j", "i", "doy")
    assert len(res.events) > 0

    # Non-standard dim resolved via real cf-xarray axes["T"] and guess_coord_axis()
    da_coord_attr = xr.DataArray(
        np.zeros((5, 2)),
        dims=("step_idx", "lat"),
        coords={"step_idx": ("step_idx", np.arange(5), {"_CoordinateAxisType": "Time"}), "lat": [0.0, 1.0]},
    )
    assert cf_mod.resolve_time_dim(da_coord_attr, "auto") == "step_idx"

    da_guess = xr.DataArray(
        np.zeros((5, 2)),
        dims=("time_step", "lat"),
        coords={"time_step": np.arange(5), "lat": [0.0, 1.0]},
    )
    assert cf_mod.resolve_time_dim(da_guess, "auto") == "time_step"

    # Real cf-xarray Tier 3 multi-time-dim ambiguity raises ValueError (does not fall through to "t")
    da_real_t3_ambig = xr.DataArray(
        np.zeros((5, 5)),
        dims=("step_idx", "t"),
        coords={
            "step_idx": ("step_idx", np.arange(5), {"_CoordinateAxisType": "Time"}),
            "t": ("t", np.arange(5), {"_CoordinateAxisType": "Time"}),
        },
    )
    with pytest.raises(ValueError, match="Ambiguous time dimensions"):
        cf_mod.resolve_time_dim(da_real_t3_ambig, "auto")


def test_me10_time_metadata_aux_recognized_and_genuine_ambiguity_preserved(tmp_path: Path) -> None:
    from marine_extremes.mcp_server import inspect_dataset

    dates = pd.date_range("2000-01-01", periods=4, freq="D")
    ds_bran = xr.Dataset(
        {
            "temp": (("time", "lat", "lon"), np.ones((4, 2, 2))),
            "average_T1": (("time",), dates.values),
            "average_T2": (("time",), dates.values + np.timedelta64(1, "D")),
            "average_DT": (("time",), np.ones(4) * np.timedelta64(1, "D")),
        },
        coords={"time": dates, "lat": [0.0, 1.0], "lon": [10.0, 11.0]},
    )
    aux = cf_mod.cf_auxiliary_vars(ds_bran)
    assert {"average_T1", "average_T2", "average_DT"} <= aux
    assert "temp" not in aux
    assert cf_mod.select_dataset_var(ds_bran, None).name == "temp"

    # Also cover bounds variables with a tiny bounds dim and reject spatial dims.
    ds_bnds = xr.Dataset(
        {
            "temp": (("time", "lat", "lon"), np.ones((4, 2, 2))),
            "time_bnds": (("time", "nv"), np.zeros((4, 2))),
        },
        coords={"time": dates, "lat": [0.0, 1.0], "lon": [10.0, 11.0], "nv": [0, 1]},
    )
    assert "time_bnds" in cf_mod.cf_auxiliary_vars(ds_bnds)
    ds_bad_aux = xr.Dataset(
        {
            "temp": (("time", "lat", "lon"), np.ones((4, 2, 2))),
            "average_T1": (("time", "lat"), np.ones((4, 2))),
        },
        coords={"time": dates, "lat": [0.0, 1.0], "lon": [10.0, 11.0]},
    )
    assert "average_T1" not in cf_mod.cf_auxiliary_vars(ds_bad_aux)

    # End-to-end multi-file inspect_dataset: ME-10 must agree with select_dataset_var.
    for i in range(2):
        ds_bran.isel(time=slice(2 * i, 2 * i + 2)).to_netcdf(tmp_path / f"bran_{i}.nc")
    info = inspect_dataset(str(tmp_path / "bran_*.nc"))
    by_name = {item["name"]: item for item in info["data_vars"]}
    assert info["recommended_var"] == "temp"
    assert by_name["temp"]["is_auxiliary"] is False
    for aux_name in ("average_T1", "average_T2", "average_DT"):
        assert by_name[aux_name]["is_auxiliary"] is True

    # Mixed-dimensional genuine scientific variables stay ambiguous.
    ds_mixed = xr.Dataset(
        {
            "temp": (("time",), np.ones(4)),
            "salt": (("time", "depth"), np.ones((4, 2))),
        },
        coords={"time": dates, "depth": [0.0, 100.0]},
    )
    assert not ({"temp", "salt"} & cf_mod.cf_auxiliary_vars(ds_mixed))
    with pytest.raises(ValueError, match="multiple variables"):
        cf_mod.select_dataset_var(ds_mixed, None)

    # Same-dimensional 1D station series also stay ambiguous.
    ds_station = xr.Dataset(
        {"temp": (("time",), np.ones(4)), "salt": (("time",), np.ones(4))},
        coords={"time": dates},
    )
    assert not ({"temp", "salt"} & cf_mod.cf_auxiliary_vars(ds_station))
    with pytest.raises(ValueError, match="multiple variables"):
        cf_mod.select_dataset_var(ds_station, None)

def _series(values, dates=None):
    if dates is None:
        dates = xr.date_range("2001-01-01", periods=len(values))
    return xr.DataArray(values, dims="time", coords={"time": dates}, name="sst")

# From test_v1_m2_science.py
@pytest.mark.parametrize("reverse", [False, True])
def test_packed_range_cache_order(tmp_path, reverse):
    x = _series(np.array([0, 1, 2, 3, 4, -2, -1, -3], dtype="i2"))
    x.attrs.update(_Unsigned="true", _FillValue=np.int16(-1), missing_value=np.int16(-2),
                   valid_range=np.array([1, -2], "i2"), scale_factor=np.float32(0.5), add_offset=np.float32(100))
    path = tmp_path / "full.nc"
    x.to_netcdf(path)
    parts = [tmp_path / f"part{i}.nc" for i in range(2)]
    for i, part in enumerate(parts):
        x[4*i:4*i+4].to_netcdf(part)
    expected = np.array([np.nan, 100.5, 101, 101.5, 102, np.nan, np.nan, 32866.5])
    for src in (path, [path], parts[::-1], tmp_path / "part*.nc"):
        with streaming.open_path_dataset(src)[0] as ds:
            np.testing.assert_array_equal(ds.sst, expected)
        with streaming.open_path_dataset(src, mask_and_scale=False)[0] as raw:
            np.testing.assert_array_equal(raw.sst, x)
    cache = tmp_path / "cache"
    results = []
    for hit, src in enumerate(([path], path) if reverse else (path, [path])):
        with mx.detect(src, return_diagnostics=True, cache_dir=cache, min_duration=1) as r:
            assert r.metadata["cache_hit"] == bool(hit)
            assert r.metadata["decode_policy"] == streaming.DECODE_POLICY
            np.testing.assert_array_equal(r.valid_ts, np.isfinite(expected))
            results.append((r.thresh_high.values.copy(), r.events.to_pandas()))
    np.testing.assert_array_equal(results[0][0], results[1][0])
    assert results[0][1].equals(results[1][1])
    key = json.loads(next(cache.glob("*/manifest.json")).read_text())["key"]
    assert key["format"] > 3 and key["decode_policy"] == streaming.DECODE_POLICY
    task = (str(path), "sst", True, "netcdf_range", ((0, 8),), 0, 0, 8, (0,), "f4", "f8", 1)
    np.testing.assert_array_equal(_spool_direct_worker(task).ravel(), expected)
    pytest.importorskip("dask")
    with streaming._open_mfdataset_fallback(parts, True) as ds:
        np.testing.assert_array_equal(ds.sst, expected)
    with xr.open_dataset(path, chunks={"time": 2}) as ds:
        opened = streaming.open_data_input(ds)
        assert opened.da.chunks is not None
        np.testing.assert_array_equal(opened.da, expected)

# From test_v1_m2_science.py
def test_valid_limits_before_negative_scale(tmp_path):
    x = _series(np.arange(6, dtype="i2")).assign_attrs(valid_min=1, valid_max=4, scale_factor=-2., add_offset=20.)
    path = tmp_path / "x.nc"
    x.to_netcdf(path)
    for source in (path, [path]):
        with streaming.open_path_dataset(source)[0] as ds:
            np.testing.assert_equal(ds.sst.values, [np.nan, 18, 16, 14, 12, np.nan])
    with xr.open_dataset(path) as ds:
        np.testing.assert_equal(streaming.open_data_input(ds).da.values, [np.nan, 18, 16, 14, 12, np.nan])

def _grid():
    return xr.DataArray(
        np.full((10, 2, 2), 2.), dims=("time", "j", "i"), name="sst",
        coords={"time": xr.date_range("2001", periods=10), "j": [0, 1], "i": [1, 2],
                "nav_lat": (("j", "i"), [[13., 13.], [14., 14.]]),
                "nav_lon": (("j", "i"), [[-170., 120.], [-170., 120.]])},
    )

# From test_v1_m2_science.py
@pytest.mark.parametrize("kind", ["mask", "aux", "lazy", "dask"])
def test_physical_grid_after_alignment(tmp_path, kind):
    data = _grid()
    mask = data.isel(time=0, drop=True) > 0
    mask[:, 1] = False
    mask = mask.rename(nav_lon="longitude").assign_coords(longitude=mask.nav_lon.variable % 360).isel(i=[1, 0])
    with mx.detect(data, mask=mask, baseline=mx.FixedThreshold(1)) as r:
        np.testing.assert_array_equal(r.events.count_map(), [[1, 0], [1, 0]])
    for lon in ([[190., 120.], [190., 120.]], [[120., np.nan], [120., 190.]]):
        wrong = mask.assign_coords(longitude=(("j", "i"), lon))
        if kind == "dask":
            pytest.importorskip("dask")
            wrong = wrong.chunk(i=1)
        path = tmp_path / "mask.nc"
        wrong.to_netcdf(path)
        with xr.open_dataarray(path) as file:
            if kind != "mask":
                wrong = mx.build_mask(aux=file if kind == "lazy" else wrong, aux_min=0.5, aux_nan_as_valid=False)
            with pytest.raises(ValueError, match="longitude"):
                mx.detect(data, mask=wrong, region={"j": [0, 0]}, cache_dir=tmp_path / "cache")
    with mx.detect(data, mask=mask.values, baseline=mx.FixedThreshold(1)) as positional:
        np.testing.assert_array_equal(positional.events.count_map(), [[0, 1], [0, 1]])

# From test_v1_m2_science.py
def test_zarr_valid_range_matches_netcdf_and_precedence(tmp_path):
    time = xr.date_range("2001-01-01", periods=10, freq="D")
    # Physical values that pack with scale_factor=0.1 to [5, -5, 200, 50, 50, 50, 50, 50, 200, 5].
    physical = np.array([0.5, -0.5, 20.0, 5.0, 5.0, 5.0, 5.0, 5.0, 20.0, 0.5], dtype=np.float64)
    da = xr.DataArray(
        physical,
        dims=("time",),
        coords={"time": time},
        name="sst",
        attrs={"valid_range": [0, 100], "valid_min": -100},
    )
    encoding = {"sst": {"dtype": "int16", "scale_factor": 0.1, "add_offset": 0.0, "_FillValue": -32768}}
    nc_path = tmp_path / "packed.nc"
    zarr_path = tmp_path / "packed.zarr"
    da.to_dataset().to_netcdf(nc_path, encoding=encoding)
    da.to_dataset().to_zarr(zarr_path, encoding=encoding, consolidated=False)

    with mx.detect(nc_path, baseline=mx.FixedThreshold(10.0), min_duration=1, return_diagnostics=True) as nc_res:
        with mx.detect(zarr_path, baseline=mx.FixedThreshold(10.0), min_duration=1, return_diagnostics=True) as zarr_res:
            assert len(nc_res.events) == 0
            assert len(zarr_res.events) == 0
            np.testing.assert_array_equal(nc_res.valid_ts, zarr_res.valid_ts)
            assert int(zarr_res.valid_ts.sum()) == 7

    # External Zarr clim_data must also apply valid_range masking rather than letting 20.0 leak in.
    with mx.detect(nc_path, baseline=mx.FixedBaseline(clim_data=zarr_path),
                   min_duration=1, return_clim=True) as ext_res:
        assert float(np.nanmax(ext_res.thresh_high.values)) <= 5.0 + 1e-6

# From test_v1_m2_science.py
@pytest.mark.parametrize("attr", ["axis", "units"])
def test_shifted_cf_model_grid(attr):
    data = _grid().rename(nav_lat="TLAT", nav_lon="TLONG")
    data.TLAT.attrs[attr] = "Y" if attr == "axis" else "degrees_north"
    data.TLONG.attrs[attr] = "X" if attr == "axis" else "degrees_east"
    for key in ("TLAT", "TLONG"):
        mask = data.isel(time=0, drop=True) > 0
        mask[key] = data[key].copy(data=data[key].values + 10)
        with pytest.raises(ValueError, match=key):
            mx.detect(data, mask=mask, baseline=mx.FixedThreshold(1))

# From test_v1_r1_core_runtime_config_fixes.py
def test_r1_s03_aux_raw_int_opt_disabled_when_valid_range_present() -> None:
    da = xr.DataArray(
        np.array([100.0, 200.0], dtype=np.float32),
        dims=("x",),
        attrs={"valid_max": 10000},
    )
    da.encoding = {"dtype": np.dtype("int16"), "_FillValue": np.int16(-32767)}
    assert _extract_unscaled_int_fill_values(da) is None

# From test_v1_rc2_io_geo.py
def test_zarr_validity_before_scaling(tmp_path):
    ds = xr.Dataset({'sst': ('time', np.arange(4, dtype=np.int16))})
    ds.sst.attrs.update(valid_range=[0, 1], scale_factor=1e-16, add_offset=25.0)
    nc, zarr = (tmp_path / 'packed.nc', tmp_path / 'packed.zarr')
    ds.to_netcdf(nc)
    ds.to_zarr(zarr, consolidated=False)
    for path in (nc, zarr):
        with _rc2iogeo_streaming.open_path_dataset(path)[0] as decoded:
            np.testing.assert_array_equal(decoded.sst.values, [25, 25, np.nan, np.nan])
        with _rc2iogeo_streaming.open_path_dataset(path, mask_and_scale=False)[0] as raw:
            np.testing.assert_array_equal(raw.sst.values, [0, 1, 2, 3])
