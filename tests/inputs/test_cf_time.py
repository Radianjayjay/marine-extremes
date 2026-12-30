from __future__ import annotations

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
from marine_extremes.streaming import OpenedInput, open_data_input
from tests.inputs.cf_samples import _make_sst_cube


@pytest.mark.l1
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
