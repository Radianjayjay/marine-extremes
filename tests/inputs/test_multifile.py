from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from marine_extremes import streaming as streaming_mod
from tests.support.multifile import _write_custom_mf_file, _write_mf_grid


@pytest.mark.parametrize("year", [-50, 1, 2000, 2500])
def test_multifile_cftime_microseconds(tmp_path, year):
    import cftime

    expected = [cftime.DatetimeNoLeap(year, 1, 1, 12, 34, 56, us) for us in (123456, 123457)]
    paths = [tmp_path / "later.nc", tmp_path / "earlier.nc"]
    for i, (path, date) in enumerate(zip(paths, reversed(expected), strict=True)):
        units = "microseconds since 1970-01-01" if i == 0 else f"seconds since {year:05d}-01-01"
        values = cftime.date2num([date], units=units, calendar="noleap")
        xr.Dataset({"sst": ("time", [i])}, coords={
            "time": ("time", values, {"units": units, "calendar": "noleap"})
        }).to_netcdf(path)
    for order in (paths, paths[::-1]):
        with streaming_mod._open_time_concatenated(order, mask_and_scale=True) as ds:
            np.testing.assert_array_equal(ds.time.values, expected)
            np.testing.assert_array_equal(ds.sst.values, [1, 0])


def test_multifile_out_of_order_names_mixed_epochs_packed_time_and_calendars(tmp_path: Path) -> None:
    import cftime

    # Lexicographic order puts NRT before REP, but REP covers the earlier year.
    rep = tmp_path / "a_nrt_2001.nc"
    nrt = tmp_path / "z_rep_2000.nc"
    rep_raw = cftime.date2num(
        [cftime.DatetimeGregorian(2000, 1, 1), cftime.DatetimeGregorian(2000, 1, 2)],
        "days since 1900-01-01",
        "standard",
    )
    _write_mf_grid(rep, rep_raw, units="days since 1900-01-01", calendar="standard", values=np.full((2, 2, 2), 2.0))
    nrt_days = cftime.date2num(
        [cftime.DatetimeGregorian(2001, 1, 1), cftime.DatetimeGregorian(2001, 1, 2)],
        "days since 2000-01-01",
        "standard",
    )
    nrt_raw = (np.asarray(nrt_days) - 10.0) / 0.5
    _write_mf_grid(
        nrt,
        nrt_raw,
        units="days since 2000-01-01",
        calendar="standard",
        time_dtype="i4",
        scale_factor=0.5,
        add_offset=10.0,
        values=np.ones((2, 2, 2)),
    )
    ds, _ = streaming_mod.open_path_dataset(str(tmp_path / "*.nc"))
    try:
        assert list(ds._mx_multifile_manifest.ordered_paths) == [rep, nrt]
        assert [str(t)[:10] for t in ds["time"].values] == ["2000-01-01", "2000-01-02", "2001-01-01", "2001-01-02"]
        np.testing.assert_array_equal(ds["sst"].isel(time=slice(0, 4)).values[:, 0, 0], [2.0, 2.0, 1.0, 1.0])
    finally:
        ds.close()

    for cal, year_days in (("360_day", 360), ("noleap", 365)):
        cal_dir = tmp_path / cal
        cal_dir.mkdir()
        _write_mf_grid(
            cal_dir / "f0.nc", [0, 1], units="days since 2000-01-01", calendar=cal, values=np.ones((2, 2, 2))
        )
        _write_mf_grid(
            cal_dir / "f1.nc",
            [year_days, year_days + 1],
            units="days since 2000-01-01",
            calendar=cal,
            values=np.full((2, 2, 2), 2.0),
        )
        ds_cal, _ = streaming_mod.open_path_dataset(str(cal_dir / "*.nc"))
        try:
            tvals = ds_cal["time"].values
            assert all(getattr(t, "calendar", None) == cal for t in tvals)
            assert [(t.year, t.month, t.day) for t in tvals] == [
                (2000, 1, 1),
                (2000, 1, 2),
                (2001, 1, 1),
                (2001, 1, 2),
            ]
            np.testing.assert_array_equal(
                ds_cal["sst"].isel(time=slice(0, 4)).values[:, 0, 0], [1.0, 1.0, 2.0, 2.0]
            )
        finally:
            ds_cal.close()

    std_dir = tmp_path / "std"
    pro_dir = tmp_path / "pro"
    std_dir.mkdir()
    pro_dir.mkdir()
    _write_mf_grid(std_dir / "f.nc", [0, 1], units="days since 1500-01-01", calendar="standard")
    _write_mf_grid(pro_dir / "f.nc", [0, 1], units="days since 1500-01-01", calendar="proleptic_gregorian")
    ds_std, _ = streaming_mod.open_path_dataset(str(std_dir / "*.nc"))
    try:
        ds_pro, _ = streaming_mod.open_path_dataset(str(pro_dir / "*.nc"))
        try:
            assert str(ds_std["time"].values[0]).startswith("1500-01-01")
            assert str(ds_pro["time"].values[0]).startswith("1500-01-01")
            assert isinstance(ds_std["time"].values[0], cftime.datetime)
            assert not isinstance(ds_pro["time"].values[0], cftime.datetime)
            assert np.asarray(ds_pro["time"].values).dtype.kind == "M"
            assert ds_std["time"].encoding["calendar"] == "standard"
            assert ds_pro["time"].encoding["calendar"] == "proleptic_gregorian"
        finally:
            ds_pro.close()
    finally:
        ds_std.close()

    mixed_dir = tmp_path / "mixed"
    mixed_dir.mkdir()
    _write_mf_grid(mixed_dir / "a.nc", [0, 1], units="days since 1500-01-01", calendar="standard")
    _write_mf_grid(mixed_dir / "b.nc", [2, 3], units="days since 1500-01-01", calendar="proleptic_gregorian")
    with pytest.raises(ValueError, match="Incompatible CF calendars"):
        streaming_mod.open_path_dataset(str(mixed_dir / "*.nc"))


@pytest.mark.parametrize(("label", "bad_times"), [("nonmonotonic", [0, 2, 1]), ("descending", [2, 1, 0])])
def test_intra_file_nonmonotonic_time_rejected(tmp_path: Path, label: str, bad_times: list[int]) -> None:
    single_dir = tmp_path / f"{label}_single"
    single_dir.mkdir()
    _write_mf_grid(
        single_dir / "only.nc", bad_times, values=np.ones((len(bad_times), 2, 2))
    )
    with pytest.raises(ValueError, match="not strictly increasing"):
        streaming_mod.open_path_dataset(str(single_dir / "*.nc"))

    worker_dir = tmp_path / f"{label}_worker"
    worker_dir.mkdir()
    _write_mf_grid(worker_dir / "a.nc", [0, 1], values=np.ones((2, 2, 2)))
    _write_mf_grid(worker_dir / "b.nc", bad_times, values=np.ones((len(bad_times), 2, 2)))
    with pytest.raises(ValueError, match="Invalid time coordinate|strictly increasing"):
        streaming_mod.open_path_dataset(str(worker_dir / "*.nc"))


def test_duplicate_and_overlapping_same_grid_timestamps_raise(tmp_path: Path) -> None:
    dup_dir = tmp_path / "dup"
    dup_dir.mkdir()
    _write_mf_grid(dup_dir / "a.nc", [0], values=np.ones((1, 2, 2)))
    _write_mf_grid(dup_dir / "b.nc", [0], values=np.full((1, 2, 2), 2.0))
    _write_mf_grid(dup_dir / "c.nc", [1], values=np.full((1, 2, 2), 3.0))
    with pytest.raises(ValueError, match="Overlapping or duplicate timestamps"):
        streaming_mod.open_path_dataset(str(dup_dir / "*.nc"))

    overlap_dir = tmp_path / "overlap"
    overlap_dir.mkdir()
    _write_mf_grid(overlap_dir / "a.nc", [0, 1], values=np.ones((2, 2, 2)))
    _write_mf_grid(overlap_dir / "b.nc", [1, 2], values=np.full((2, 2, 2), 2.0))
    with pytest.raises(ValueError, match="Overlapping or duplicate timestamps"):
        streaming_mod.open_path_dataset(str(overlap_dir / "*.nc"))


def test_per_file_static_mask_mismatch_is_not_silently_overridden(tmp_path: Path) -> None:
    data_dir = tmp_path / "data_var_mask"
    data_dir.mkdir()
    _write_mf_grid(
        data_dir / "a.nc",
        [0, 1],
        static_vars={"mask": (("lon",), np.array([1.0, 1.0]))},
    )
    _write_mf_grid(
        data_dir / "b.nc",
        [2, 3],
        static_vars={"mask": (("lon",), np.array([1.0, 0.0]))},
    )
    with pytest.raises(ValueError, match="differs across files|refusing"):
        streaming_mod.open_path_dataset(str(data_dir / "*.nc"))

    coord_dir = tmp_path / "coord_mask"
    coord_dir.mkdir()
    for i, mask in enumerate(([1.0, 1.0], [1.0, 0.0])):
        dates = pd.date_range("2000-01-01", periods=2) + pd.Timedelta(days=2 * i)
        ds_bad = xr.Dataset(
            {"sst": (("time", "lat", "lon"), np.ones((2, 2, 2)))},
            coords={
                "time": dates,
                "lat": [0.0, 1.0],
                "lon": [10.0, 11.0],
                "mask": (("lon",), np.asarray(mask)),
            },
        )
        ds_bad.to_netcdf(coord_dir / f"f{i}.nc")
    with pytest.raises(ValueError, match="conflicting values|differs across files|refusing"):
        streaming_mod.open_path_dataset(str(coord_dir / "*.nc"))


def test_schema_mismatch_does_not_bypass_duplicate_timestamp_validation(tmp_path: Path) -> None:
    p0 = _write_mf_grid(tmp_path / "a.nc", [0])
    p1 = _write_mf_grid(tmp_path / "b.nc", [0])
    p2 = _write_mf_grid(tmp_path / "c.nc", [1])
    p3 = _write_mf_grid(
        tmp_path / "d.nc",
        [2],
        static_vars={"extra": (("lat", "lon"), np.ones((2, 2)))},
    )
    streaming_mod._PROBE_CACHE.clear()
    with pytest.raises(ValueError, match="Overlapping or duplicate timestamps"):
        streaming_mod.open_path_dataset([p0, p1, p2, p3])


def test_numeric_and_cf_fractional_time_are_preserved_and_strictly_increasing(
    tmp_path: Path,
) -> None:
    p0 = _write_custom_mf_file(tmp_path / "n0.nc", [0], [[[1, 1], [1, 1]]], time_dtype="i4", time_units=None)
    p1 = _write_custom_mf_file(
        tmp_path / "n1.nc",
        [1.5, 1.75],
        [[[2, 2], [2, 2]], [[2, 2], [2, 2]]],
        time_dtype="f8",
        time_units=None,
    )
    streaming_mod._PROBE_CACHE.clear()
    ds, _ = streaming_mod.open_path_dataset([p0, p1])
    try:
        assert ds["time"].dtype.kind == "f"
        np.testing.assert_allclose(ds["time"].values, [0.0, 1.5, 1.75])
    finally:
        ds.close()
    c0 = _write_mf_grid(tmp_path / "c0.nc", [0], units="seconds since 2000-01-01")
    c1 = _write_mf_grid(tmp_path / "c1.nc", [1.5, 1.75], units="seconds since 2000-01-01")
    streaming_mod._PROBE_CACHE.clear()
    ds_cf, _ = streaming_mod.open_path_dataset([c0, c1])
    try:
        expected = np.array(["2000-01-01T00:00:00", "2000-01-01T00:00:01.5", "2000-01-01T00:00:01.75"], dtype="datetime64[ns]")
        np.testing.assert_array_equal(ds_cf["time"].values.astype("datetime64[ns]"), expected)
    finally:
        ds_cf.close()


def test_duplicate_timestamps_rejected_even_when_template_has_extra_bounds_dim(tmp_path: Path) -> None:
    p0 = tmp_path / "f0.nc"
    p1 = tmp_path / "f1.nc"
    p2 = tmp_path / "f2.nc"
    p3 = tmp_path / "f3.nc"
    lat = np.array([0.0, 1.0])
    lon = np.array([10.0, 11.0])
    xr.Dataset(
        {
            "sst": (("time", "lat", "lon"), np.full((1, 2, 2), 10.0)),
            "time_bnds": (("time", "nv"), np.array([[-1.5, -0.5]])),
        },
        coords={"time": [-1], "lat": lat, "lon": lon},
    ).to_netcdf(p0)
    for path, tval, val in ((p1, 0, 11.0), (p2, 0, 12.0), (p3, 1, 13.0)):
        xr.Dataset(
            {"sst": (("time", "lat", "lon"), np.full((1, 2, 2), val))},
            coords={"time": [tval], "lat": lat, "lon": lon},
        ).to_netcdf(path)
    streaming_mod._PROBE_CACHE.clear()
    with pytest.raises(ValueError, match="Overlapping or duplicate timestamps"):
        streaming_mod.open_path_dataset([p0, p1, p2, p3])


def test_temperature_unit_aliases_and_mismatch(tmp_path):
    a, b, c = [
        _write_custom_mf_file(tmp_path / f"{i}.nc", [i], np.ones(4), var_attrs={"units": units})
        for i, units in enumerate(["°C", "degrees_Celsius", "K"])
    ]
    with streaming_mod.open_path_dataset([a, b])[0] as ds:
        assert ds.sizes["time"] == 2
    with pytest.raises(ValueError, match="units.*sst"):
        streaming_mod.open_path_dataset([a, c])


def test_spatial_cf_axis_cannot_be_dropped_as_optional_bounds(tmp_path):
    paths = [tmp_path / "a.nc", tmp_path / "b.nc"]
    ds = xr.Dataset({"sst": (("time", "row"), np.ones((1, 2)))}, coords={"time": [0], "row": [1, 2]})
    ds.row.attrs["axis"] = "Y"
    ds.to_netcdf(paths[0])
    ds["time_bounds"] = ds.sst
    ds.assign_coords(time=[1]).to_netcdf(paths[1])
    for order in (paths, paths[::-1]):
        assert streaming_mod._open_time_concatenated(order, mask_and_scale=True) is None


@pytest.mark.parametrize("roles", [(None, None), ("longitude", "latitude")])
def test_dimension_drift_requires_consistent_geographic_role(tmp_path, roles):
    paths = [tmp_path / "a.nc", tmp_path / "b.nc"]
    for i, path in enumerate(paths):
        ds = xr.Dataset({"sst": (("time", "station"), [[1., 2.]])},
                        coords={"time": [i], "station": [0., 1. + i * 1e-5]})
        if roles[i]:
            ds.station.attrs["standard_name"] = roles[i]
        ds.to_netcdf(path)
    with pytest.raises(xr.MergeError, match="station"):
        streaming_mod._open_time_concatenated(paths, mask_and_scale=True)
    with pytest.raises(xr.MergeError, match="station"):
        streaming_mod._verify_fallback_coord_tolerance(paths, mask_and_scale=True, zarr=False)


def test_equal_sized_longitude_mosaic_rejected(tmp_path):
    paths = [_write_mf_grid(tmp_path / f"{i}.nc", [0], lon=np.arange(i, i + 4),
                            static_vars={"bathy": (("lon",), np.arange(i, i + 4))}) for i in (0, 4)]
    for order in (paths, paths[::-1], tmp_path / "*.nc"):
        with pytest.raises(ValueError, match="Overlapping or duplicate timestamps"):
            streaming_mod.open_path_dataset(order)


def test_string_station_coordinates_preserve_element_boundaries_across_chunks(tmp_path: Path) -> None:
    import netCDF4

    import marine_extremes as mx
    from marine_extremes.inputs.probe import _hash_nc_variable, _hash_variable

    t = pd.date_range("2001-01-01", periods=8)
    for tag, first, second in [
        ("pipe", ["A|B", "C"], ["A", "B|C"]),
        ("empty", ["", "A"], ["A", ""]),
        ("utf8", ["海|站", "北"], ["海", "站|北"]),
    ]:
        paths = [tmp_path / f"{tag}_a.nc", tmp_path / f"{tag}_b.nc"]
        for i, coords in enumerate([first, second]):
            xr.DataArray(
                np.full((4, 2), 2.0),
                name="sst",
                dims=("time", "station"),
                coords={"time": t[4 * i : 4 * i + 4], "station": coords},
            ).to_netcdf(paths[i])
        streaming_mod._PROBE_CACHE.clear()
        with pytest.raises(xr.MergeError, match="station"):
            mx.detect(paths, baseline=mx.FixedThreshold(1.0))

    # Normal control: identical pipe-containing station labels succeed.
    ok_paths = [tmp_path / "ok_a.nc", tmp_path / "ok_b.nc"]
    for i in range(2):
        xr.DataArray(
            np.full((4, 2), 2.0),
            name="sst",
            dims=("time", "station"),
            coords={"time": t[4 * i : 4 * i + 4], "station": ["A|B", "C"]},
        ).to_netcdf(ok_paths[i])
    streaming_mod._PROBE_CACHE.clear()
    with mx.detect(ok_paths, baseline=mx.FixedThreshold(1.0)) as res:
        df = res.events.to_pandas()
        assert df["station"].tolist() == ["A|B", "C"]
        assert df["duration"].tolist() == [8, 8]

    # Chunk-boundary invariance and NetCDF vs xarray hash parity.
    sample = tmp_path / "chunk_test.nc"
    xr.DataArray(
        np.full((2, 3), 1.0),
        name="sst",
        dims=("time", "station"),
        coords={"time": t[:2], "station": ["A|B", "", "海洋"]},
    ).to_netcdf(sample)
    with xr.open_dataset(sample) as ds, netCDF4.Dataset(sample, "r") as nc:
        var = ds.variables["station"]
        ncvar = nc.variables["station"]
        h_xr_full = _hash_variable(var, max_chunk_bytes=1024 * 1024)
        h_xr_tiny = _hash_variable(var, max_chunk_bytes=1)
        h_nc_full = _hash_nc_variable(ncvar, var.dtype, max_chunk_bytes=1024 * 1024)
        h_nc_tiny = _hash_nc_variable(ncvar, var.dtype, max_chunk_bytes=1)
        assert h_xr_full == h_xr_tiny == h_nc_full == h_nc_tiny

    # Distinct raw bytes and missing string entries vs literal 'nan' must never collide.
    import hashlib

    from marine_extremes.inputs.probe import _hash_values_chunk

    def _digest_vals(v):
        h = hashlib.blake2b(digest_size=16)
        _hash_values_chunk(h, v)
        return h.hexdigest()

    assert _digest_vals(np.array([b"\xff", b"b"], dtype=object)) != _digest_vals(np.array([b"\xfe", b"b"], dtype=object))
    assert _digest_vals(np.array([np.nan, "b"], dtype=object)) != _digest_vals(np.array(["nan", "b"], dtype=object))
    assert _digest_vals(np.array([np.nan, "b"], dtype=object)) == _digest_vals(
        np.ma.array(["x", "b"], mask=[True, False], dtype=object)
    )
