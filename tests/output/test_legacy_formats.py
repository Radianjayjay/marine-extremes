from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pytest
import xarray as xr

import marine_extremes as mx
from tests.output.legacy import _assert_same_events
from tests.support.synthetic import make_catalog_sst


def _tabular_detect_kwargs() -> dict[str, Any]:
    return {
        "max_gap": 2,
        "return_clim": False,
        "return_intensity_ts": False,
        "return_daily_category_ts": False,
        "return_event_category_ts": False,
    }


def _assert_legacy_monthly_external(
    ds: xr.Dataset, computed: xr.Dataset, ext: mx.ExternalClimatology, da: xr.DataArray
) -> None:
    assert "seas" in ds and "thresh_high" in ds
    np.testing.assert_array_equal(ds["seas"].coords["doy"].values, np.arange(1, 13))
    np.testing.assert_allclose(ext.seas.values, computed["seas"].values, rtol=0, atol=0)
    np.testing.assert_allclose(
        ext.thresh_high.values, computed["thresh_high"].values, rtol=0, atol=0
    )
    assert ext.thresh_low is None
    result = mx.detect(da, freq="monthly", event="high", max_gap=0, baseline=ext)
    assert len(result.events) > 0
    reference = mx.detect(
        da, freq="monthly", event="high", max_gap=0,
        baseline=mx.ExternalClimatology.from_dataset(computed),
    )
    pd.testing.assert_frame_equal(result.events.to_pandas(), reference.events.to_pandas())


def _monthly_sst() -> xr.DataArray:
    dates = pd.date_range("2000-01-01", periods=60, freq="MS")
    rng = np.random.default_rng(20260202)
    arr = (
        20.0
        + 3.0 * np.sin(2.0 * np.pi * (np.arange(dates.size) % 12) / 12.0)[:, None, None]
        + rng.normal(0.0, 0.3, size=(dates.size, 2, 2))
    )
    arr[20:24] += 8.0
    arr[40:43] -= 8.0
    return xr.DataArray(
        arr,
        coords={"time": dates, "lat": [-30.0, -29.0], "lon": [150.0, 151.0]},
        dims=("time", "lat", "lon"),
        name="sst",
    )


def test_synthetic_legacy_detrended_climatology_and_future_schema_rejected(tmp_path: Path) -> None:
    da = make_catalog_sst(seed=20260201)
    current = mx.compute_climatology(da, baseline=mx.DetrendedBaseline())
    assert "trend_t_mean" in current and "trend_intercept" in current
    assert int(current.attrs["detrend_schema_version"]) == 1
    assert current.attrs["trend_time_origin"]

    valid_path = tmp_path / "detrended_current.nc"
    current.to_netcdf(valid_path)
    with xr.open_dataset(valid_path) as ds:
        external = mx.ExternalClimatology.from_dataset(ds)
        assert external._trend is not None
        np.testing.assert_array_equal(
            external.seas.coords["doy"].values, current.seas.coords["doy"].values
        )

    def _reject(dataset: xr.Dataset, filename: str, label: str) -> None:
        path = tmp_path / filename
        dataset.to_netcdf(path)
        with xr.open_dataset(path) as ds:
            with pytest.raises(ValueError) as exc_info:
                mx.ExternalClimatology.from_dataset(ds)
        message = str(exc_info.value)
        assert "legacy or incomplete detrended climatology" in message, label
        assert "Recompute with compute_climatology" in message, label
        assert "ExternalClimatology" in message, label
        assert "detrend" in message.lower(), label

    missing_schema = current.copy(deep=True)
    missing_schema.attrs = {
        key: value for key, value in current.attrs.items() if key != "detrend_schema_version"
    }
    _reject(missing_schema, "legacy_missing_schema.nc", "missing detrend_schema_version")

    missing_t_mean = current.drop_vars("trend_t_mean").copy(deep=True)
    _reject(missing_t_mean, "legacy_missing_t_mean.nc", "missing trend_t_mean")

    future_schema = current.copy(deep=True)
    future_schema.attrs = dict(current.attrs)
    future_schema.attrs["detrend_schema_version"] = 99
    _reject(future_schema, "future_schema.nc", "future detrend_schema_version")

    missing_origin = current.copy(deep=True)
    missing_origin.attrs = {
        key: value for key, value in current.attrs.items() if key != "trend_time_origin"
    }
    _reject(missing_origin, "legacy_missing_origin.nc", "missing trend_time_origin")


def test_synthetic_legacy_parquet_without_csr_footer_rebuilt_on_open(tmp_path: Path) -> None:
    da = make_catalog_sst(seed=20260201)
    source = tmp_path / "source.parquet"
    mx.detect(da, event="both", out=source, **_tabular_detect_kwargs())
    legacy = tmp_path / "legacy_no_csr.parquet"
    table = pq.ParquetFile(source).read()
    schema_metadata = dict(table.schema.metadata or {})
    schema_metadata.pop(b"marine_extremes_csr", None)
    pq.write_table(table.replace_schema_metadata(schema_metadata), legacy, compression="zstd")
    assert b"marine_extremes_csr" not in (pq.ParquetFile(legacy).metadata.metadata or {})

    reopened = mx.open(legacy)
    reference = mx.open(source)
    try:
        _assert_same_events(reopened, reference, "legacy no-CSR parquet")
        np.testing.assert_array_equal(reopened.events.grid_offsets, reference.events.grid_offsets)
        lat = float(reference.events.spatial_coords["lat"][0])
        lon = float(reference.events.spatial_coords["lon"][0])
        selected_legacy = reopened.events.sel(lat=lat, lon=lon)
        selected_ref = reference.events.sel(lat=lat, lon=lon)
        pd.testing.assert_frame_equal(selected_legacy, selected_ref)
    finally:
        reopened.close()
        reference.close()


@pytest.mark.parametrize("format_name", ["netcdf", "zarr"])
def test_synthetic_legacy_monthly_seas_thresh_high_reopened(
    tmp_path: Path, format_name: str
) -> None:
    da = _monthly_sst()
    computed = mx.compute_climatology(da, freq="monthly")
    np.testing.assert_array_equal(computed.coords["doy"].values, np.arange(1, 13))
    legacy_ds = xr.Dataset(
        {"seas": computed["seas"], "thresh_high": computed["thresh_high"]},
        attrs={"freq": "monthly"},
    )
    if format_name == "netcdf":
        store = tmp_path / "legacy_monthly_clim.nc"
        legacy_ds.to_netcdf(store)
        with xr.open_dataset(store) as ds:
            ext = mx.ExternalClimatology.from_dataset(ds)
            _assert_legacy_monthly_external(ds, computed, ext, da)
    else:
        store = tmp_path / "legacy_monthly_clim.zarr"
        legacy_ds.to_zarr(store, mode="w", zarr_format=3, consolidated=False)
        with xr.open_zarr(store, consolidated=False) as ds:
            ext = mx.ExternalClimatology.from_dataset(ds)
            _assert_legacy_monthly_external(ds, computed, ext, da)


def test_synthetic_legacy_empty_events_parquet(tmp_path: Path) -> None:
    da = make_catalog_sst(seed=20260201)
    out = tmp_path / "empty_legacy.parquet"
    mx.detect(
        da, event="high", baseline=mx.FixedThreshold(threshold_high=1e6, climatology=20.0),
        out=out, **_tabular_detect_kwargs(),
    )
    reopened = mx.open(out)
    try:
        assert len(reopened.events) == 0
        assert reopened.events.spatial_dims == ("lat", "lon")
        assert reopened.events.spatial_shape == (2, 2)
        count_map = reopened.events.count_map()
        assert count_map.dims == ("lat", "lon") and tuple(count_map.shape) == (2, 2)
        assert int(count_map.sum()) == 0
        assert reopened.metadata["calendar"] == "standard"
        expected_columns = {
            "pixel_idx", "event_type", "lat_idx", "lat", "lon_idx", "lon", "date_start",
            "date_peak", "date_end", "duration", "int_max", "category_max",
        }
        assert expected_columns <= set(reopened.events.to_pandas().columns)
    finally:
        reopened.close()


def test_synthetic_legacy_360_day_calendar_parquet(tmp_path: Path) -> None:
    dates = xr.date_range("2000-01-01", periods=360 * 4, freq="D", calendar="360_day", use_cftime=True)
    nt = dates.size
    doy = np.arange(nt) % 360
    rng = np.random.default_rng(20260203)
    arr = (
        20.0 + 3.0 * np.sin(2.0 * np.pi * doy / 360.0)[:, None, None]
        + rng.normal(0.0, 0.3, size=(nt, 2, 2))
    )
    arr[100:115] += 8.0
    da = xr.DataArray(
        arr,
        coords={"time": dates, "lat": [-30.0, -29.0], "lon": [150.0, 151.0]},
        dims=("time", "lat", "lon"),
        name="sst",
    )
    out = tmp_path / "legacy_360day.parquet"
    mx.detect(da, event="high", out=out, **_tabular_detect_kwargs())
    reopened = mx.open(out)
    try:
        assert len(reopened.events) > 0
        assert reopened.metadata["calendar"] == "360_day"
        assert reopened.metadata["date_resolution"] == "cftime"
        frame = reopened.events.to_pandas()
        assert frame["date_start"].map(lambda value: isinstance(value, str) and value[:4] == "2000").all()
        assert int(reopened.events.count_map().sum()) == len(reopened.events)
    finally:
        reopened.close()


def test_synthetic_legacy_curvilinear_and_string_station_parquets(tmp_path: Path) -> None:
    dates = pd.date_range("2000-01-01", periods=365 * 4 + 1, freq="D")
    nt = dates.size
    rng = np.random.default_rng(20260204)
    seasonal = 20.0 + 3.0 * np.sin(2.0 * np.pi * np.arange(nt) / 365.25)[:, None, None]

    nav_lat = np.array([[10.0, 10.0], [12.0, 12.0]])
    nav_lon = np.array([[110.0, 112.0], [110.0, 112.0]])
    curv_arr = seasonal + rng.normal(0.0, 0.3, size=(nt, 2, 2))
    curv_arr[10:25] += 8.0
    curvilinear = xr.DataArray(
        curv_arr,
        coords={"time": dates, "j": [0, 1], "i": [0, 1]},
        dims=("time", "j", "i"),
        name="sst",
    ).assign_coords(nav_lat=(("j", "i"), nav_lat), nav_lon=(("j", "i"), nav_lon))
    curv_out = tmp_path / "legacy_curvilinear.parquet"
    mx.detect(curvilinear, event="high", out=curv_out, **_tabular_detect_kwargs())
    curv_open = mx.open(curv_out)
    try:
        assert curv_open.events.spatial_dims == ("j", "i")
        assert curv_open.events.spatial_shape == (2, 2)
        np.testing.assert_array_equal(np.asarray(curv_open.events.spatial_coords["j"]), [0, 1])
        np.testing.assert_array_equal(np.asarray(curv_open.events.spatial_coords["i"]), [0, 1])
        geo = curv_open.events.geographic_coords
        assert {"lat", "lon"} <= set(geo)
        np.testing.assert_array_equal(geo["lat"].values, nav_lat)
        np.testing.assert_array_equal(geo["lon"].values, nav_lon)
        assert geo["lat"].dims == ("j", "i") and geo["lon"].dims == ("j", "i")
        assert len(curv_open.events.sel(lat=10.1, lon=110.1)) > 0
        assert int(curv_open.events.count_map().sum()) == len(curv_open.events)
    finally:
        curv_open.close()

    station_noise = rng.normal(0.0, 0.3, size=(nt, 2))
    station_noise[100:115] += 8.0
    station_da = xr.DataArray(
        (20.0 + 3.0 * np.sin(2.0 * np.pi * np.arange(nt) / 365.25))[:, None] + station_noise,
        coords={"time": dates, "station": [b"001", b"NA"]},
        dims=("time", "station"),
        name="sst",
    )
    station_out = tmp_path / "legacy_station.parquet"
    mx.detect(station_da, event="high", out=station_out, **_tabular_detect_kwargs())
    station_open = mx.open(station_out)
    try:
        assert len(station_open.events) > 0
        assert station_open.events.spatial_dims == ("station",)
        assert station_open.events.spatial_shape == (2,)
        coords = [str(value) for value in np.asarray(station_open.events.spatial_coords["station"])]
        assert coords == ["001", "NA"]
        station_df = station_open.events.to_pandas()
        assert "station" in station_df.columns
        assert set(str(value) for value in station_df["station"].unique()) == {"001", "NA"}
        assert int(station_df["station"].isna().sum()) == 0
        assert int(station_open.events.count_map().sum()) == len(station_open.events)
    finally:
        station_open.close()
