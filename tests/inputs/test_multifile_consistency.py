"""A storage format or optional static variable must not change detected events."""

import numpy as np
import pandas as pd
import pytest
import xarray as xr

import marine_extremes as mx
from marine_extremes.streaming import open_path_dataset


def _write(ds, path, zarr):
    if zarr:
        ds.to_zarr(path, consolidated=False)
    else:
        ds.to_netcdf(path)
    return path


@pytest.mark.l1
@pytest.mark.parametrize("zarr", [False, True])
def test_repeated_time_tile_cannot_overwrite_observations(tmp_path, zarr):
    paths = []
    for i, value in enumerate([0., 10., 10.]):
        time = pd.date_range("2001-01-06" if i == 2 else "2001-01-01", periods=5)
        ds = xr.Dataset({"sst": ("time", [value] * 5)}, coords={"time": time})
        paths.append(_write(ds, tmp_path / (f"{i}.zarr" if zarr else f"{i}.nc"), zarr))
    for order in (paths, paths[::-1]):
        with pytest.raises(ValueError, match="Overlapping or duplicate timestamps"):
            mx.detect(order, var="sst", baseline=mx.FixedThreshold(5.))


@pytest.mark.parametrize("zarr", [False, True])
@pytest.mark.parametrize("layout", ["same", "drift", "units", "edge"])
def test_overlap_names_both_sources_and_date(tmp_path, zarr, layout):
    paths = []
    lon = {"same": [10., 11.], "drift": [10., 11.00012],
           "units": [10., 11.00001], "edge": [11., 12.]}
    for i, grid in enumerate(([10., 11.], lon[layout])):
        start = "2001-01-01" if not i or layout in ("drift", "units") else "2001-01-08"
        time = pd.date_range(start, periods=8)
        ds = xr.Dataset({"sst": (("time", "lon"), np.full((8, 2), 10. * i))},
                        coords={"time": time, "lon": grid})
        if i and layout == "units":
            ds.lon.attrs["units"] = "degrees_east"
        paths.append(_write(ds, tmp_path / (f"{i}.zarr" if zarr else f"{i}.nc"), zarr))
    for op in (mx.plan, mx.detect):
        for order in (paths, paths[::-1]):
            with pytest.raises(ValueError, match="Overlapping or duplicate timestamps") as error:
                op(order, var="sst", baseline=mx.FixedThreshold(5.))
            assert all(s in str(error.value) for s in (paths[0].name, paths[1].name, start))


@pytest.mark.parametrize("zarr", [False, True])
@pytest.mark.parametrize("axis, labels", [
    ("lat", [1.]), ("lon", [12., 13.]), ("depth", [100., 200.]),
    ("lon", [10., 11.00012]), ("depth", [100.]),
])
@pytest.mark.parametrize("overlap", [False, True])
def test_spatial_tiles_require_preassembly(tmp_path, zarr, axis, labels, overlap):
    paths = []
    for i in range(2):
        start = "2001-01-01" if not i or overlap else "2001-01-09"
        coords = {"time": pd.date_range(start, periods=8), "depth": [0., 10.], "lat": [0.], "lon": [10., 11.]}
        if i:
            coords[axis] = labels
        shape = tuple(map(len, coords.values()))
        ds = xr.Dataset({"sst": (tuple(coords), np.full(shape, 10. * i))}, coords=coords)
        paths.append(_write(ds, tmp_path / (f"{i}.zarr" if zarr else f"{i}.nc"), zarr))
    for op in (mx.plan, mx.detect):
        for order in (paths, paths[::-1]):
            with pytest.raises(ValueError, match="Overlapping or duplicate timestamps" if overlap else axis) as error:
                op(order, var="sst", baseline=mx.FixedThreshold(5.))
            assert all(s in str(error.value) for s in (paths[0].name, paths[1].name, "grid"))
            if overlap:
                assert start in str(error.value)


@pytest.mark.parametrize("zarr", [False, True])
@pytest.mark.parametrize("heterogeneous", [False, True])
@pytest.mark.parametrize("second", [[np.nan, 2.], [1., 2.], [2., np.nan], [1., np.nan]])
def test_static_fields_must_match_including_missing_cells(tmp_path, zarr, heterogeneous, second):
    paths = []
    for i, bathy in enumerate(([1., np.nan], second)):
        ds = xr.Dataset(
            {"sst": (("time", "lat", "lon"), np.full((3, 1, 2), 10.)),
             "bathy": (("lat", "lon"), [bathy])},
            coords={"time": pd.date_range("2001-01-04" if i else "2001-01-01", periods=3),
                    "lat": [0.], "lon": [10., 11.]},
        )
        if i and heterogeneous:
            ds["extra"] = ("lon", [2., 3.])
        paths.append(_write(ds, tmp_path / (f"{i}.zarr" if zarr else f"{i}.nc"), zarr))
    for order in (paths, paths[::-1]):
        plan = mx.plan(order, var="sst", baseline=mx.FixedThreshold(5.))
        assert plan.time_len == 6 and plan.spatial_shape == (1, 2)
        if second[0] == 1. and np.isnan(second[1]):
            with open_path_dataset(order)[0] as joined:
                np.testing.assert_array_equal(joined.bathy, [[1., np.nan]])
            with mx.detect(order, var="sst", baseline=mx.FixedThreshold(5.)) as result:
                assert result.events.to_pandas().duration.tolist() == [6, 6]
        else:
            with pytest.raises(ValueError, match="bathy") as error:
                mx.detect(order, var="sst", baseline=mx.FixedThreshold(5.))
            assert all(s in str(error.value) for s in (paths[0].name, paths[1].name, "missing"))


@pytest.mark.parametrize("zarr", [False, True])
@pytest.mark.parametrize("heterogeneous", [False, True])
def test_rounded_longitude_keeps_both_six_day_events(tmp_path, zarr, heterogeneous):
    paths = []
    for i in range(2):
        time = pd.date_range("2001-01-04" if i else "2001-01-01", periods=3)
        ds = xr.Dataset({"sst": (("time", "lon"), np.full((3, 2), 10.))},
                        coords={"time": time, "lon": [10., 11. + i * 1e-5]})
        if i and heterogeneous:
            ds["bathy"] = ("lon", [1., 2.])
        paths.append(_write(ds, tmp_path / (f"{i}.zarr" if zarr else f"{i}.nc"), zarr))
    for order in (paths, paths[::-1]):
        with pytest.warns(UserWarning, match="Coordinate 'lon'"):
            plan = mx.plan(order, var="sst", baseline=mx.FixedThreshold(5.))
            assert plan.time_len == 6 and plan.spatial_shape == (2,)
        with pytest.warns(UserWarning, match="Coordinate 'lon'"), mx.detect(
            order, var="sst", baseline=mx.FixedThreshold(5.)
        ) as result:
            np.testing.assert_array_equal(result.intensity_ts.lon, [10., 11.])
            events = result.events.to_pandas()
            assert events.lon.tolist() == [10., 11.]
            assert events.duration.tolist() == [6, 6]


@pytest.mark.parametrize("zarr", [False, True])
@pytest.mark.parametrize("mismatch", [False, True])
def test_compare_decoded_grid_and_static_values_across_numeric_types(tmp_path, zarr, mismatch):
    paths = []
    for i in range(2):
        ds = xr.Dataset(
            {"sst": (("time", "lon"), [[i, i]]),
             "bathy": ("lon", [0., -np.nan] if i else [-0., np.nan]),
             "id": ("lon", [0., float(2**53)] if i else [0, 2**53 + int(mismatch)])},
            coords={"time": [i], "lon": [10., 11.] if i else [10, 11]},
        )
        paths.append(_write(ds, tmp_path / (f"{i}.zarr" if zarr else f"{i}.nc"), zarr))
    for order in (paths, paths[::-1]):
        if mismatch:
            with pytest.raises(ValueError, match="Static non-time variable 'id'"):
                open_path_dataset(order)
        else:
            with open_path_dataset(order)[0] as joined:
                np.testing.assert_array_equal(joined.lon, [10., 11.])
                np.testing.assert_array_equal(joined.bathy, [0., np.nan])
                np.testing.assert_array_equal(joined.sst, [[0, 0], [1, 1]])


@pytest.mark.parametrize("zarr", [False, True])
def test_time_axis_order_and_missing_optional_variables(tmp_path, zarr):
    paths = []
    for i in range(2):
        ds = xr.Dataset(
            {"sst": (("record", "lon"), [[i, i + 1]])},
            coords={"record": [i], "lon": [10., 11.]},
        )
        if i:
            ds = ds.transpose("lon", "record")
            ds["time_bounds"] = (("record", "nv"), [[0.5, 1.5]])
            ds.record.attrs["bounds"] = "time_bounds"
            ds["unused"] = ("record", [1.])
        paths.append(_write(ds, tmp_path / (f"{i}.zarr" if zarr else f"{i}.nc"), zarr))
    for order in (paths, paths[::-1]):
        with open_path_dataset(order, time_dim="record")[0] as joined:
            np.testing.assert_array_equal(joined.sst, [[0, 1], [1, 2]])
            np.testing.assert_array_equal(joined.record, [0, 1])


def test_shared_time_bounds_cannot_enable_spatial_tiling(tmp_path):
    for i in range(2):
        ds = xr.Dataset(
            {"sst": (("time", "lon"), [[i, i]]), "time_bounds": (("time", "nv"), [[0, 1]])},
            coords={"time": ("time", [0.5], {"bounds": "time_bounds"}), "lon": [2.*i, 2.*i+1]},
        )
        _write(ds, tmp_path / f"{i}.zarr", True)
    with pytest.raises(ValueError, match="Overlapping or duplicate timestamps"):
        open_path_dataset(tmp_path / "*.zarr")


@pytest.mark.parametrize("zarr", [False, True])
@pytest.mark.parametrize("other_tile", [False, True])
def test_rounded_tile_rejects_overlap_even_in_mosaic(tmp_path, zarr, other_tile):
    paths = []
    for i, start in enumerate([1, 4, 1] if other_tile else [1, 4]):
        ds = xr.Dataset({"sst": (("time", "lon"), np.full((4, 2), 10.))},
                        coords={"time": pd.date_range(f"2001-01-0{start}", periods=4),
                                "lon": [20., 21.] if i == 2 else [10., 11. + i * 1e-5]})
        if i:
            ds["bathy"] = ("lon", [1., 2.])
        paths.append(_write(ds, tmp_path / (f"{i}.zarr" if zarr else f"{i}.nc"), zarr))
    for order in (paths, paths[::-1]):
        with pytest.raises(ValueError, match="Overlapping or duplicate timestamps"):
            mx.detect(order, var="sst", baseline=mx.FixedThreshold(5.))


@pytest.mark.parametrize("zarr", [False, True])
@pytest.mark.parametrize("layout", ["drift", "duplicate", "mosaic", "heterogeneous"])
def test_plan_checks_only_indexes(tmp_path, zarr, layout, monkeypatch):
    from xarray.backends.netCDF4_ import NetCDF4ArrayWrapper
    from xarray.backends.zarr import ZarrArrayWrapper

    paths = []
    starts = {"drift": [1, 4], "duplicate": [1, 1, 4], "mosaic": [1, 1], "heterogeneous": [1, 4]}
    for i, start in enumerate(starts[layout]):
        lon = [10., 11. + (i * 1e-5 if layout == "drift" else 0.)]
        if i and layout == "mosaic":
            lon = [20., 21.]
        ds = xr.Dataset({"sst": (("time", "lon"), np.full((3, 2), 10.)), "depth": ("lon", [1., 2.])},
                        coords={"time": pd.date_range(f"2001-01-0{start}", periods=3), "lon": lon})
        if i and layout == "heterogeneous":
            ds["extra"] = ("lon", [1., 2.])
        paths.append(_write(ds, tmp_path / (f"{i}.zarr" if zarr else f"{i}.nc"), zarr))
    wrapper = ZarrArrayWrapper if zarr else NetCDF4ArrayWrapper
    getitem = wrapper.__getitem__

    def read_index(self, key):
        name = self._array.path if zarr else self.variable_name
        assert name in ("time", "lon")
        return getitem(self, key)

    monkeypatch.setattr(wrapper, "__getitem__", read_index)
    for order in (paths, paths[::-1]):
        if layout in ("duplicate", "mosaic"):
            with pytest.raises(ValueError, match="Overlapping or duplicate timestamps"):
                mx.plan(order, var="sst", baseline=mx.FixedThreshold(5.))
        else:
            plan = mx.plan(order, var="sst", baseline=mx.FixedThreshold(5.))
            assert plan.spatial_shape == (2,)
            assert plan.time_len == 6
