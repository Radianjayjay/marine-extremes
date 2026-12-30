from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import xarray as xr

import marine_extremes as mx
import marine_extremes.cf as cf_mod
from tests.inputs.cf_samples import _make_sst_cube


def _configure_cf_mode(monkeypatch: pytest.MonkeyPatch, with_cf_xarray: bool) -> None:
    """Force built-in-only (False) or optional cf-xarray (True) resolution for isolated testing."""
    if not with_cf_xarray:
        monkeypatch.setattr(cf_mod, "_get_cf_accessor", lambda _obj: None)
    elif not cf_mod.has_cf_xarray():
        pytest.skip("cf-xarray not installed")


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
