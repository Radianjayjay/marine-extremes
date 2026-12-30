from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import xarray as xr

import marine_extremes as mx
from marine_extremes import streaming as streaming_mod


def _write_fallback_input(ds, stem, zarr):
    path = stem.with_suffix(".zarr" if zarr else ".nc")
    if zarr:
        ds.to_zarr(path, consolidated=False)
    else:
        ds.to_netcdf(path)
    return path


def _fallback_inputs(tmp_path, *, zarr=False, problem=None):
    paths = []
    for i in range(3):
        start = 3 if problem == "overlap" and i == 2 else i * 2
        values = np.arange(4.).reshape(2, 1, 2) + 4 * i
        values.flat[i] = np.nan
        ds = xr.Dataset(
            {"sst": (("time", "y", "x"), values)},
            coords={"time": pd.date_range("2001", periods=6)[start:start + 2],
                    "x": [0., 1. + (i * 1e-5 if problem == "axis" else 0)],
                    "nav_lat": (("y", "x"), [[10. + i * 3e-5, 11.]])},
        )
        if i:
            ds["bathy"] = ("x", [i if problem == "static" else 1, 2])
            ds.coords["nav_lon"] = ("x", [20. + i * (1. if problem == "coord" else 1e-5), 21.])
        paths.append(_write_fallback_input(ds, tmp_path / str(i), zarr))
    return paths


def test_oras5_curvilinear_coord_drift_tolerance_and_order_independence(tmp_path: Path) -> None:
    from marine_extremes.inputs.manifest import _LazyMultiFileDataset

    t1 = pd.date_range("1973-01-01", periods=10, freq="D")
    t2 = pd.date_range("1973-01-11", periods=10, freq="D")
    nav_lat1 = np.array([[10.0, 10.5], [11.0, np.nan]], dtype=np.float32)
    nav_lat2 = nav_lat1.copy()
    nav_lat2[0, 0] = np.float32(10.0 + 3.1e-5)
    nav_lon1 = np.array([[120.0, 121.0], [120.0, np.nan]], dtype=np.float32)
    nav_lon2 = nav_lon1.copy()
    nav_lon2[0, 1] = np.float32(121.0 - 2.5e-5)

    def _write(path: Path, times: pd.DatetimeIndex, nlat: np.ndarray, nlon: np.ndarray, val: float) -> None:
        ds = xr.Dataset(
            {"sst": (("time", "y", "x"), np.full((len(times), 2, 2), val, dtype=np.float32))},
            coords={
                "time": times,
                "nav_lat": (("y", "x"), nlat, {"units": "degrees_north"}),
                "nav_lon": (("y", "x"), nlon, {"units": "degrees_east"}),
            },
        )
        ds.to_netcdf(path)

    f1, f2 = tmp_path / "oras5_1973.nc", tmp_path / "oras5_1975.nc"
    _write(f1, t1, nav_lat1, nav_lon1, 20.0)
    _write(f2, t2, nav_lat2, nav_lon2, 25.0)

    with pytest.warns(UserWarning, match="nav_lat"):
        ds_fwd, _ = streaming_mod.open_path_dataset([f1, f2])
    with pytest.warns(UserWarning, match="nav_lat"):
        ds_rev, _ = streaming_mod.open_path_dataset([f2, f1])
    try:
        assert isinstance(ds_fwd, _LazyMultiFileDataset)
        assert isinstance(ds_rev, _LazyMultiFileDataset)
        np.testing.assert_array_equal(ds_fwd["nav_lat"].values, nav_lat1)
        np.testing.assert_array_equal(ds_rev["nav_lat"].values, nav_lat1)
        np.testing.assert_array_equal(ds_fwd["nav_lon"].values, nav_lon1)
        np.testing.assert_array_equal(ds_rev["nav_lon"].values, nav_lon1)
    finally:
        ds_fwd.close()
        ds_rev.close()

    with pytest.warns(UserWarning, match="nav_lat"):
        p = mx.plan([f2, f1], var="sst", baseline=mx.FixedThreshold(threshold_high=22.0))
    assert p.feasible and p.source_file_count == 2

    # 1D dim coordinate order-independence
    d1, d2 = tmp_path / "d1.nc", tmp_path / "d2.nc"
    lat1 = np.array([0.0, 1.0], dtype=np.float32)
    lat2 = np.array([0.0, np.float32(1.0 + 3e-5)], dtype=np.float32)
    xr.Dataset(
        {"sst": (("time", "lat"), np.ones((10, 2), dtype=np.float32))},
        coords={"time": t1, "lat": ("lat", lat1, {"units": "degrees_north"})},
    ).to_netcdf(d1)
    xr.Dataset(
        {"sst": (("time", "lat"), np.ones((10, 2), dtype=np.float32))},
        coords={"time": t2, "lat": ("lat", lat2, {"units": "degrees_north"})},
    ).to_netcdf(d2)
    with pytest.warns(UserWarning, match="lat"):
        ds_1d, _ = streaming_mod.open_path_dataset([d2, d1])
    try:
        assert isinstance(ds_1d, _LazyMultiFileDataset)
        np.testing.assert_array_equal(ds_1d["lat"].values, lat1)
    finally:
        ds_1d.close()


def test_oras5_coord_drift_rejects_excess_mask_static_var_and_overlap(tmp_path: Path) -> None:
    t1 = pd.date_range("1973-01-01", periods=5, freq="D")
    t2 = pd.date_range("1975-01-01", periods=5, freq="D")
    base_lat = np.array([[10.0, 10.5], [11.0, np.nan]], dtype=np.float32)

    def _make_pair(subdir: str, lat2: np.ndarray, *, times2=t2, static_dv2: np.ndarray | None = None) -> list[Path]:
        d = tmp_path / subdir
        d.mkdir()
        f1, f2 = d / "a.nc", d / "b.nc"
        dv1 = {"sst": (("time", "y", "x"), np.ones((len(t1), 2, 2), dtype=np.float32))}
        dv2 = {"sst": (("time", "y", "x"), np.ones((len(times2), 2, 2), dtype=np.float32))}
        if static_dv2 is not None:
            dv1["bathy"] = (("y", "x"), np.ones((2, 2), dtype=np.float32))
            dv2["bathy"] = (("y", "x"), static_dv2)
        xr.Dataset(dv1, coords={"time": t1, "nav_lat": (("y", "x"), base_lat, {"units": "degrees_north"})}).to_netcdf(f1)
        xr.Dataset(dv2, coords={"time": times2, "nav_lat": (("y", "x"), lat2, {"units": "degrees_north"})}).to_netcdf(f2)
        return [f1, f2]

    # 1. Excess drift > 1e-4 rejected
    big = base_lat.copy()
    big[0, 0] = np.float32(10.0 + 2e-4)
    with pytest.raises(xr.MergeError):
        streaming_mod.open_path_dataset(_make_pair("excess", big))

    # 2. Differing NaN mask rejected on fast manifest path (never tolerance-merged)
    from marine_extremes.inputs.manifest import _open_time_concatenated

    mask_diff = base_lat.copy()
    mask_diff[1, 1] = np.float32(11.5)
    with pytest.raises(xr.MergeError, match="nav_lat"):
        _open_time_concatenated(_make_pair("mask", mask_diff), mask_and_scale=True)

    # 3. Static data_var drift rejected strictly
    small = base_lat.copy()
    small[0, 0] = np.float32(10.0 + 3e-5)
    bathy2 = np.ones((2, 2), dtype=np.float32)
    bathy2[0, 0] = np.float32(1.0 + 1e-5)
    with pytest.raises(ValueError, match="Static non-time variable 'bathy' differs"):
        streaming_mod.open_path_dataset(_make_pair("static_dv", small, static_dv2=bathy2))

    # 4. Overlapping timestamps across shifted coord batches rejected
    t_overlap = pd.date_range("1973-01-05", periods=5, freq="D")
    with pytest.raises(ValueError, match="Overlapping or duplicate timestamps"):
        streaming_mod.open_path_dataset(_make_pair("overlap", small, times2=t_overlap))


@pytest.mark.parametrize("zarr", [False, True])
@pytest.mark.parametrize("order", [(0, 1, 2), (2, 1, 0), (1, 0, 2)])
def test_fallback_drift_uses_earliest_shared_coordinate(tmp_path, zarr, order):
    paths = _fallback_inputs(tmp_path, zarr=zarr)
    ordered = [paths[i] for i in order]
    with pytest.warns(UserWarning, match="nav_lat.*from '0"), streaming_mod.open_path_dataset(ordered)[0] as ds:
        np.testing.assert_array_equal(ds.time, pd.date_range("2001", periods=6))
        expected = np.arange(12.).reshape(6, 1, 2)
        expected.flat[[0, 5, 10]] = np.nan
        actual = ds.sst.values
        np.testing.assert_array_equal(np.isnan(actual), np.isnan(expected))
        np.testing.assert_array_equal(actual, expected)
        np.testing.assert_array_equal(ds.nav_lat, [[10., 11.]])
        np.testing.assert_array_equal(ds.nav_lon, [20.00001, 21.])
        np.testing.assert_array_equal(ds.bathy, [1, 2])


@pytest.mark.parametrize("problem", ["overlap", "axis", "static", "coord"])
def test_fallback_refuses_unsafe_override(tmp_path, problem):
    paths = _fallback_inputs(tmp_path, problem=problem)
    with pytest.raises(xr.MergeError):
        streaming_mod.open_path_dataset(paths)


def test_fallback_verification_opens_only_reference_and_candidate(tmp_path, monkeypatch):
    from contextlib import contextmanager

    paths = _fallback_inputs(tmp_path)
    opened = set()
    original = streaming_mod._open_netcdf

    @contextmanager
    def tracked(path, decode):
        assert len(opened) < 2 and path not in opened
        with original(path, decode) as ds:
            opened.add(path)
            yield ds
        opened.remove(path)

    monkeypatch.setattr(streaming_mod, "_open_netcdf", tracked)
    result = streaming_mod._verify_fallback_coord_tolerance(paths[::-1], mask_and_scale=True, zarr=False)
    assert not opened and result["nav_lat"][2:] == (2, "0.nc")


@pytest.mark.parametrize("fallback", [False, True])
def test_many_coordinate_versions_compare_in_blocks(tmp_path, monkeypatch, fallback):
    from marine_extremes.inputs import manifest, probe

    paths = []
    for i in range(9):
        lat = np.full((4, 5), 20. + i * 1.e-5)
        if i == 8:
            lat[-1, -1] += .01
        ds = xr.Dataset({"sst": (("time", "y", "x"), np.ones((1, 4, 5)))},
                        coords={"time": [pd.Timestamp("2001") + pd.Timedelta(days=i)],
                                "nav_lat": (("y", "x"), lat)})
        path = tmp_path / f"{i}.nc"
        ds.to_netcdf(path)
        paths.append(path)

    bounded = manifest._iter_bounded_slices
    monkeypatch.setattr(manifest, "_iter_bounded_slices", lambda shape, limit: bounded(shape, 5))
    monkeypatch.setattr(probe, "_iter_bounded_slices", manifest._iter_bounded_slices)
    values = xr.Variable.values.fget

    def checked(var):
        assert var.dims != ("y", "x") or var.size <= 5
        return values(var)

    monkeypatch.setattr(xr.Variable, "values", property(checked, xr.Variable.values.fset))
    if fallback:
        verify = streaming_mod._verify_fallback_coord_tolerance
        valid = verify(paths[-2::-1], mask_and_scale=True, zarr=False)
        assert valid["nav_lat"][2:] == (7, "0.nc")
        with pytest.raises(xr.MergeError, match="nav_lat.*0.nc.*8.nc"):
            verify(paths, mask_and_scale=True, zarr=False)
    else:
        with pytest.warns(UserWarning, match="7 of 8"), manifest._open_time_concatenated(
            paths[-2::-1], mask_and_scale=True
        ) as ds:
            assert ds.nav_lat[0, 0].item() == 20.
        with pytest.raises(xr.MergeError, match="nav_lat.*0.nc.*8.nc"):
            manifest._open_time_concatenated(paths, mask_and_scale=True)


@pytest.mark.parametrize("drift", [0., 3e-5])
def test_zarr_coord_drift_cannot_hide_unit_conflict(tmp_path, drift):
    paths = []
    for i, (value, units) in enumerate([(20., "degC"), (293.15, "K")]):
        ds = xr.Dataset({"sst": (("time", "y", "x"), [[[value]]], {"units": units})},
                        coords={"time": [pd.Timestamp("2001") + pd.Timedelta(days=i)],
                                "nav_lat": (("y", "x"), [[10. + i * drift]])})
        path = tmp_path / f"{i}.zarr"
        ds.to_zarr(path, consolidated=False)
        paths.append(path)
    with pytest.raises(ValueError, match="Incompatible units.*sst"):
        streaming_mod.open_path_dataset(paths)


@pytest.mark.parametrize("drift", [0., 3e-5])
def test_zarr_fallback_never_computes_full_coordinate(tmp_path, monkeypatch, drift):
    import dask.array as da

    paths = []
    for i in range(2):
        lat = da.full((600, 600), 10. + i * drift, chunks=(100, 100))
        ds = xr.Dataset({"sst": (("time", "y", "x"), lat[None])},
                        coords={"time": [pd.Timestamp("2001") + pd.Timedelta(days=i)],
                                "nav_lat": (("y", "x"), lat)})
        paths.append(tmp_path / f"{i}.zarr")
        ds.to_zarr(paths[-1], consolidated=False)
    compute = da.Array.compute

    def bounded(arr, *args, **kwargs):
        assert arr.ndim != 2 or arr.size <= 131072
        return compute(arr, *args, **kwargs)

    monkeypatch.setattr(da.Array, "compute", bounded)
    with streaming_mod.open_path_dataset(paths[::-1])[0] as ds:
        assert ds.nav_lat.chunks and ds.sizes["time"] == 2
        assert ds.nav_lat[0, 0].values == 10.


@pytest.mark.parametrize("zarr", [False, True])
def test_explicit_numeric_time_dim_rejects_mixed_units(tmp_path, zarr):
    paths = []
    for i, units in enumerate(["degC", "K"]):
        ds = xr.Dataset({"sst": (("record", "x"), [[20. + 273.15 * i]], {"units": units})},
                        coords={"record": [i], "x": [0]})
        paths.append(_write_fallback_input(ds, tmp_path / str(i), zarr))
    with pytest.raises(ValueError, match="Incompatible units.*sst"):
        streaming_mod.open_data_input(paths, var="sst", time_dim="record").close()


@pytest.mark.parametrize("zarr", [False, True])
def test_static_depth_coordinate_unit_mismatch_rejected_preserving_rounding_tolerance(
    tmp_path: Path, zarr: bool
) -> None:
    t = pd.date_range("2001-01-01", periods=8)
    mismatch_paths = []
    for i, unit in enumerate(["m", "cm"]):
        ds = xr.DataArray(
            np.full((4, 2), 2.0),
            name="sst",
            dims=("time", "depth"),
            coords={
                "time": t[4 * i : 4 * i + 4],
                "depth": ("depth", [1.0, 2.0], {"units": unit, "standard_name": "depth"}),
            },
        ).to_dataset()
        mismatch_paths.append(_write_fallback_input(ds, tmp_path / f"mismatch_{i}", zarr))

    with pytest.raises(ValueError, match="Incompatible units.*depth"):
        mx.detect(mismatch_paths, baseline=mx.FixedThreshold(1.0))

    # Normal control: matching units succeed (and geographic/NetCDF float32 rounding drift remains allowed).
    ok_paths = []
    drift_vals = [1.0, float(np.float32(2.0 + 3e-5))] if not zarr else [1.0, 2.0]
    for i, depth_vals in enumerate([[1.0, 2.0], drift_vals]):
        ds = xr.DataArray(
            np.full((4, 2), 2.0, dtype=np.float32),
            name="sst",
            dims=("time", "depth"),
            coords={
                "time": t[4 * i : 4 * i + 4],
                "depth": ("depth", np.asarray(depth_vals, dtype=np.float32), {"units": "m", "standard_name": "depth"}),
            },
        ).to_dataset()
        ok_paths.append(_write_fallback_input(ds, tmp_path / f"ok_{i}", zarr))

    if not zarr:
        with pytest.warns(UserWarning, match="depth"), mx.detect(ok_paths, baseline=mx.FixedThreshold(1.0)) as res:
            assert len(res.events) == 2
            assert res.events.to_pandas()["duration"].tolist() == [8, 8]
    else:
        with mx.detect(ok_paths, baseline=mx.FixedThreshold(1.0)) as res:
            assert len(res.events) == 2
            assert res.events.to_pandas()["duration"].tolist() == [8, 8]


@pytest.mark.parametrize("zarr", [False, True])
def test_multitime_mosaic_bounds_coordinate_compute(tmp_path, monkeypatch, zarr):
    n = 384
    lat = np.arange(n * 2 * n, dtype=float).reshape(n, 2 * n) / 10000
    dates = pd.date_range("2001", periods=2)
    paths = []
    for t in range(2):
        for x in (0, n):
            tile = lat[:, x:x + n]
            ds = xr.Dataset({"sst": (("time", "y", "x"), tile[None] + 100 * t)},
                            coords={"time": dates[t:t + 1], "x": np.arange(x, x + n),
                                    "nav_lat": (("y", "x"), tile)})
            paths.append(_write_fallback_input(ds, tmp_path / f"{t}-{x}", zarr))
    compute = xr.Variable.compute
    full_reads = []

    def tracked(var, *args, **kwargs):
        if var.dims == ("y", "x") and var.size > 131072:
            full_reads.append(var.shape)
        return compute(var, *args, **kwargs)

    monkeypatch.setattr(xr.Variable, "compute", tracked)
    for order in (paths, paths[::-1]):
        with pytest.raises(ValueError, match="Overlapping or duplicate timestamps"):
            streaming_mod.open_path_dataset(order)
    assert not full_reads
