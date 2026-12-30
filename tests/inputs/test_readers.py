from __future__ import annotations

import warnings
from pathlib import Path

import netCDF4
import numpy as np
import pandas as pd
import pytest
import xarray as xr

import marine_extremes as mx
from marine_extremes import streaming as streaming_mod
from tests.support.multifile import _write_custom_mf_file, _write_mf_grid


def test_open_path_dataset_single_pass_and_slice_reads_only_intersecting_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    paths = []
    for i in range(3):
        p = tmp_path / f"chunk_{i}.nc"
        _write_mf_grid(
            p,
            np.arange(2 * i, 2 * i + 2),
            values=np.full((2, 2, 2), float(i + 1)),
        )
        paths.append(p)
    streaming_mod._PROBE_CACHE.clear()

    opens: dict[str, int] = {}
    base_open = netCDF4.Dataset
    base_xr_open = xr.open_dataset

    def _record(filename) -> None:
        key = str(Path(filename).resolve())
        opens[key] = opens.get(key, 0) + 1

    def counting_nc_open(filename, *args, **kwargs):
        _record(filename)
        return base_open(filename, *args, **kwargs)

    def counting_xr_open(filename, *args, **kwargs):
        if isinstance(filename, (str, Path)):
            _record(filename)
        return base_xr_open(filename, *args, **kwargs)

    class _NetCDF4Proxy:
        def __getattr__(self, name):
            return getattr(netCDF4, name)

        @staticmethod
        def Dataset(filename, *args, **kwargs):
            return counting_nc_open(filename, *args, **kwargs)

    monkeypatch.setattr(streaming_mod, "_netCDF4", _NetCDF4Proxy())
    monkeypatch.setattr(xr, "open_dataset", counting_xr_open)
    ds, resolved = streaming_mod.open_path_dataset(str(tmp_path / "chunk_*.nc"))
    try:
        assert len(resolved) == 3
        assert {p.resolve() for p in resolved} == {p.resolve() for p in paths}
        assert all(opens.get(str(p.resolve()), 0) == 1 for p in paths)
        assert sum(opens.values()) == 3
        assert list(ds._mx_multifile_manifest.ordered_paths) == paths
        np.testing.assert_array_equal(ds._mx_multifile_manifest.time_cum_offsets, [0, 2, 4, 6])

        opens.clear()
        got = ds["sst"].isel(time=slice(1, 3)).values
        assert opens.get(str(paths[0].resolve()), 0) == 1
        assert opens.get(str(paths[1].resolve()), 0) == 1
        assert opens.get(str(paths[2].resolve()), 0) == 0
        np.testing.assert_array_equal(got[:, 0, 0], [1.0, 2.0])

        opens.clear()
        got_last = ds["sst"].isel(time=slice(4, 6)).values
        assert set(opens) == {str(paths[2].resolve())}
        assert opens[str(paths[2].resolve())] == 1
        np.testing.assert_array_equal(got_last[:, 0, 0], [3.0, 3.0])
    finally:
        ds.close()


def test_multifile_xarray_probe_fallback_without_netcdf4(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for i in range(2):
        _write_mf_grid(tmp_path / f"f{i}.nc", [2 * i, 2 * i + 1], values=np.full((2, 2, 2), float(i)))
    monkeypatch.setattr(streaming_mod, "_netCDF4", None)
    streaming_mod._PROBE_CACHE.clear()
    ds, paths = streaming_mod.open_path_dataset(str(tmp_path / "*.nc"))
    try:
        assert len(paths) == 2
        assert ds["sst"].isel(time=slice(1, 3)).values[:, 0, 0].tolist() == [0.0, 1.0]
    finally:
        ds.close()


def test_4d_static_nav_lat_lon_opens_without_futurewarning_or_materialization(tmp_path: Path) -> None:
    d4 = tmp_path / "4d"
    d4.mkdir()
    ny = nx = 130
    y = np.arange(ny, dtype=np.float64)
    x = np.arange(nx, dtype=np.float64)
    nav_lat = np.broadcast_to(y[:, None], (ny, nx)).copy()
    nav_lon = np.broadcast_to(x[None, :], (ny, nx)).copy()
    for i in range(2):
        dates = pd.date_range("2000-01-01", periods=3) + pd.Timedelta(days=3 * i)
        arr = np.full((3, 2, ny, nx), float(i), dtype=np.float32)
        ds4 = xr.Dataset(
            {"temp": (("time", "depth", "y", "x"), arr)},
            coords={
                "time": dates,
                "depth": [0.0, 100.0],
                "y": y,
                "x": x,
                "nav_lat": (("y", "x"), nav_lat),
                "nav_lon": (("y", "x"), nav_lon),
            },
        )
        ds4.to_netcdf(d4 / f"f{i}.nc")

    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        ds_open, _ = streaming_mod.open_path_dataset(str(d4 / "*.nc"))
        try:
            assert dict(ds_open.sizes) == {"time": 6, "depth": 2, "y": ny, "x": nx}
            sub = ds_open["temp"].isel(time=slice(2, 4), y=slice(0, 2), x=slice(0, 2)).values
            assert sub.shape == (2, 2, 2, 2)
            np.testing.assert_array_equal(sub[0], 0.0)
            np.testing.assert_array_equal(sub[1], 1.0)
            np.testing.assert_array_equal(ds_open["nav_lat"].isel(y=slice(0, 2), x=slice(0, 3)).values, [[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]])
            streaming_mod._PROBE_CACHE.clear()
        finally:
            ds_open.close()


def test_large_static_variable_differences_are_hashed_in_chunks(tmp_path: Path) -> None:
    n = 16385
    base = np.arange(n, dtype=np.float64)
    changed = base.copy()
    changed[-1] += 1.0
    p0 = _write_mf_grid(tmp_path / "a.nc", [0], static_vars={"big": (("x",), base)})
    p1 = _write_mf_grid(tmp_path / "b.nc", [1], static_vars={"big": (("x",), changed)})
    streaming_mod._PROBE_CACHE.clear()
    with pytest.raises(ValueError, match="Static non-time variable 'big' differs"):
        streaming_mod.open_path_dataset([p0, p1])
    # Identical large static data still opens normally.
    p2 = _write_mf_grid(tmp_path / "c.nc", [2], static_vars={"big": (("x",), base)})
    streaming_mod._PROBE_CACHE.clear()
    ds, _ = streaming_mod.open_path_dataset([p0, p2])
    try:
        np.testing.assert_array_equal(ds["big"].isel(x=[0, n - 1]).values, [base[0], base[-1]])
    finally:
        ds.close()


def test_cf_dtype_promotion_and_valid_range_are_not_truncated(tmp_path: Path) -> None:
    p0 = _write_custom_mf_file(
        tmp_path / "a.nc",
        [0, 1],
        [[[1, 1], [1, 1]], [[2, 2], [2, 2]]],
        var_dtype="i2",
    )
    p1 = _write_custom_mf_file(
        tmp_path / "b.nc",
        [2, 3],
        [[[3, 3], [3, 3]], [[5, 5], [5, 5]]],
        var_dtype="i2",
        var_attrs={"scale_factor": 0.5},
    )
    p_valid = _write_custom_mf_file(
        tmp_path / "valid.nc",
        [0, 1],
        [[[1, 1], [1, 1]], [[999, 999], [999, 999]]],
        var_dtype="i2",
        var_attrs={"valid_max": 10},
    )
    streaming_mod._PROBE_CACHE.clear()
    ds, _ = streaming_mod.open_path_dataset([p0, p1])
    try:
        assert ds["sst"].dtype == np.dtype(np.float64)
        np.testing.assert_array_equal(ds["sst"].values[:, 0, 0], [1.0, 2.0, 1.5, 2.5])
    finally:
        ds.close()
    streaming_mod._PROBE_CACHE.clear()
    ds_valid, _ = streaming_mod.open_path_dataset([p_valid])
    try:
        vals = ds_valid["sst"].values[:, 0, 0]
        assert np.issubdtype(ds_valid["sst"].dtype, np.floating)
        assert vals[0] == 1.0 and np.isnan(vals[1])
    finally:
        ds_valid.close()


def test_empty_sparse_selection_corrupt_error_and_parallel_probe(tmp_path, monkeypatch) -> None:
    pool_calls = []
    monkeypatch.setenv("SLURM_CPUS_PER_TASK", "2")

    class Pool(streaming_mod.concurrent.futures.ProcessPoolExecutor):
        def map(self, *args, **kwargs):
            results = list(super().map(*args, **kwargs))
            pool_calls.append((self._max_workers, len(results)))
            return results

    monkeypatch.setattr(streaming_mod.concurrent.futures, "ProcessPoolExecutor", Pool)
    paths = []
    for i in range(65):
        paths.append(_write_mf_grid(tmp_path / f"p{i:02d}.nc", [i], values=np.full((1, 2, 2), float(i))))
    streaming_mod._PROBE_CACHE.clear()
    ds, _ = streaming_mod.open_path_dataset(paths)
    try:
        assert pool_calls == [(2, 64)]
        assert ds.sizes["time"] == 65
        np.testing.assert_array_equal(ds["sst"].isel(time=[0, 35, 10]).values[:, 0, 0], [0.0, 35.0, 10.0])
        empty = ds["sst"].isel(time=np.array([], dtype=int)).values
        assert empty.shape == (0, 2, 2)
        all_false = ds["sst"].isel(time=np.zeros(65, dtype=bool)).values
        assert all_false.shape == (0, 2, 2)
    finally:
        ds.close()
    corrupt_dir = tmp_path / "corrupt"
    corrupt_dir.mkdir()
    good = _write_mf_grid(corrupt_dir / "good.nc", [0])
    bad = corrupt_dir / "bad.nc"
    bad.write_bytes(b"not a netcdf file")
    monkeypatch_open = streaming_mod._open_mfdataset_fallback
    called = {"n": 0}

    def _forbid_fallback(*args, **kwargs):
        called["n"] += 1
        return monkeypatch_open(*args, **kwargs)

    old = streaming_mod._open_mfdataset_fallback
    streaming_mod._open_mfdataset_fallback = _forbid_fallback
    try:
        with pytest.raises(OSError, match="Failed to read input file"):
            streaming_mod.open_path_dataset([good, bad])
    finally:
        streaming_mod._open_mfdataset_fallback = old
    assert called["n"] == 0


def test_hash_variable_bounds_inner_axes_and_preserves_int64_above_2p53() -> None:
    v_a = xr.Variable(("z", "y", "x"), np.zeros((1, 16, 16), dtype=np.int64))
    arr_b = np.zeros((1, 16, 16), dtype=np.int64)
    arr_b[0, 0, 0] = (1 << 53) + 1
    arr_c = np.zeros((1, 16, 16), dtype=np.int64)
    arr_c[0, 0, 0] = 1 << 53
    h_b = streaming_mod._hash_variable(xr.Variable(("z", "y", "x"), arr_b), max_chunk_bytes=256)
    h_c = streaming_mod._hash_variable(xr.Variable(("z", "y", "x"), arr_c), max_chunk_bytes=256)
    assert h_b != h_c
    slices = list(streaming_mod._iter_bounded_slices((1, 4096, 4096), max_elems=131072))
    assert len(slices) == 128
    assert all((s[0].stop - s[0].start) * (s[1].stop - s[1].start) * (s[2].stop - s[2].start) <= 131072 for s in slices)
    assert streaming_mod._hash_variable(v_a, max_chunk_bytes=256) != h_b


def test_optional_cf_time_bounds_mixed_across_files_stays_on_fast_lazy_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """ORAS5 CONS/OPER regression: newer files add `time_counter_bnds(time_counter, bnds)`."""
    lat = np.array([[12.0, 12.0], [18.0, 18.0]], dtype=np.float32)
    lon = np.array([[112.0, 118.0], [112.0, 118.0]], dtype=np.float32)
    deptht = np.array([0.5, 50.0], dtype=np.float32)
    p_cons = tmp_path / "oras_199301_CONS.nc"
    p_oper = tmp_path / "oras_202312_OPER.nc"
    xr.Dataset(
        {"votemper": (("time_counter", "deptht", "y", "x"), np.full((1, 2, 2, 2), 20.0, dtype=np.float32))},
        coords={
            "time_counter": pd.to_datetime(["1993-01-16"]),
            "deptht": deptht,
            "nav_lat": (("y", "x"), lat),
            "nav_lon": (("y", "x"), lon),
        },
    ).to_netcdf(p_cons)
    xr.Dataset(
        {
            "votemper": (("time_counter", "deptht", "y", "x"), np.full((1, 2, 2, 2), 25.0, dtype=np.float32)),
            "time_counter_bnds": (
                ("time_counter", "bnds"),
                np.array([[pd.Timestamp("2023-12-01"), pd.Timestamp("2024-01-01")]]),
            ),
        },
        coords={
            "time_counter": pd.to_datetime(["2023-12-16"]),
            "deptht": deptht,
            "nav_lat": (("y", "x"), lat),
            "nav_lon": (("y", "x"), lon),
        },
    ).to_netcdf(p_oper)

    def _forbid_fallback(*args, **kwargs):
        raise AssertionError("ORAS5 mixed time_counter_bnds must stay on fast lazy path, never open_mfdataset")

    monkeypatch.setattr(streaming_mod, "_open_mfdataset_fallback", _forbid_fallback)
    for order in ([p_cons, p_oper], [p_oper, p_cons]):
        streaming_mod._PROBE_CACHE.clear()
        ds, resolved = streaming_mod.open_path_dataset(order)
        try:
            assert isinstance(ds, streaming_mod._LazyMultiFileDataset)
            assert [p.name for p in ds._mx_multifile_manifest.ordered_paths] == [
                "oras_199301_CONS.nc",
                "oras_202312_OPER.nc",
            ]
            assert "votemper" in ds.data_vars
            assert "time_counter_bnds" not in ds.variables
            np.testing.assert_allclose(ds["votemper"].isel(deptht=0, y=0, x=0).values, [20.0, 25.0])
        finally:
            ds.close()


def test_fast_netcdf4_probe_avoids_xarray_on_homogeneous_packed_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """ME-06 C3S regression: homogeneous packed NetCDF4 files probe via direct netCDF4 without xarray."""
    paths = []
    for i in range(4):
        p = _write_custom_mf_file(
            tmp_path / f"c3s_{i:02d}.nc",
            [i * 86400 + 43200],
            [[[100 + i, 100 + i], [100 + i, 100 + i]]],
            var_dtype="i2",
            var_attrs={"scale_factor": np.float32(0.01), "add_offset": np.float32(273.15)},
            time_dtype="i4",
            time_units="seconds since 1981-01-01 00:00:00",
        )
        paths.append(p)
    streaming_mod._PROBE_CACHE.clear()
    xr_probe_calls = {"n": 0}
    orig_xr_probe = streaming_mod._probe_file_xarray

    def _count_xr_probe(*args, **kwargs):
        xr_probe_calls["n"] += 1
        return orig_xr_probe(*args, **kwargs)

    monkeypatch.setattr(streaming_mod, "_probe_file_xarray", _count_xr_probe)
    ds, _ = streaming_mod.open_path_dataset(paths)
    try:
        assert xr_probe_calls["n"] == 0
        assert ds.sizes["time"] == 4
        expected_t = np.array(
            [f"1981-01-0{d}T12:00:00" for d in range(1, 5)],
            dtype="datetime64[ns]",
        )
        np.testing.assert_array_equal(ds["time"].values.astype("datetime64[ns]"), expected_t)
        np.testing.assert_allclose(
            ds["sst"].isel(lat=0, lon=0).values,
            [274.15, 274.16, 274.17, 274.18],
            rtol=1e-5,
            atol=1e-5,
        )
    finally:
        ds.close()


def test_fast_netcdf4_probe_edge_cases_match_xarray_and_reject_unsafe_aux(tmp_path: Path) -> None:
    """Codex 6.3 hotfix review regressions: ms-since units, int16+_FillValue static hash, strict aux shape, bounds attr."""
    # 1. Sub-second CF time (`milliseconds since ...`) must delegate to xarray, never misclassify as numeric.
    ms0 = _write_custom_mf_file(
        tmp_path / "ms0.nc",
        [0, 1000],
        [[[1, 1], [1, 1]], [[2, 2], [2, 2]]],
        time_dtype="i8",
        time_units="milliseconds since 2000-01-01 00:00:00",
    )
    ms1 = _write_custom_mf_file(
        tmp_path / "ms1.nc",
        [2000, 3000],
        [[[3, 3], [3, 3]], [[4, 4], [4, 4]]],
        time_dtype="i8",
        time_units="milliseconds since 2000-01-01 00:00:00",
    )
    streaming_mod._PROBE_CACHE.clear()
    ds_ms, _ = streaming_mod.open_path_dataset([ms0, ms1])
    try:
        assert ds_ms.sizes["time"] == 4
        assert np.issubdtype(ds_ms["time"].dtype, np.datetime64)
    finally:
        ds_ms.close()

    # 2. Static int16 variable with _FillValue (no missing samples) must hash identically in netCDF4 and xarray.
    p_f0 = tmp_path / "fill0.nc"
    p_f1 = tmp_path / "fill1.nc"
    for p, tval in ((p_f0, 0), (p_f1, 1)):
        with netCDF4.Dataset(p, "w") as nc:
            nc.createDimension("time", 1)
            nc.createDimension("lat", 2)
            nc.createDimension("lon", 2)
            tv = nc.createVariable("time", "f8", ("time",))
            tv.units = "days since 2000-01-01"
            tv[:] = [tval]
            lv = nc.createVariable("lat", "f8", ("lat",))
            lv[:] = [0.0, 1.0]
            lonv = nc.createVariable("lon", "f8", ("lon",))
            lonv[:] = [0.0, 1.0]
            sv = nc.createVariable("static_i16", "i2", ("lat", "lon"), fill_value=-9999)
            sv[:] = [[1, 2], [3, 4]]
            dv = nc.createVariable("sst", "f4", ("time", "lat", "lon"))
            dv[:] = np.full((1, 2, 2), float(tval), dtype=np.float32)
    streaming_mod._PROBE_CACHE.clear()
    ds_fill, _ = streaming_mod.open_path_dataset([p_f0, p_f1])
    try:
        assert isinstance(ds_fill, streaming_mod._LazyMultiFileDataset)
        np.testing.assert_array_equal(ds_fill["static_i16"].values, [[1.0, 2.0], [3.0, 4.0]])
    finally:
        ds_fill.close()

    # 3. 3-D scientific var named average_T1 or time_temperature_bounds is NOT optional; retained bnds vertex mismatch rejects fast path.
    assert not streaming_mod._is_optional_cf_time_aux("average_T1", ("time", "lat", "lon"), "time")
    assert not streaming_mod._is_optional_cf_time_aux("time_temperature_bounds", ("time", "lat", "lon", "nv"), "time")
    assert streaming_mod._is_optional_cf_time_aux("time_counter_bnds", ("time_counter", "bnds"), "time_counter")
    assert not streaming_mod._is_optional_cf_time_aux("time_bounds", ("time", "lat"), "time")
    assert streaming_mod._is_optional_cf_time_aux("average_DT", ("Time",), "Time")

    # 4. Dropped template time_bnds also strips dangling time.attrs['bounds'].
    b0 = tmp_path / "b0.nc"
    b1 = tmp_path / "b1.nc"
    lat = np.array([0.0, 1.0])
    lon = np.array([10.0, 11.0])
    ds0 = xr.Dataset(
        {
            "sst": (("time", "lat", "lon"), np.full((1, 2, 2), 10.0)),
            "time_bnds": (("time", "bnds"), np.array([[0.0, 1.0]])),
        },
        coords={"time": [0.0], "lat": lat, "lon": lon},
    )
    ds0["time"].attrs["bounds"] = "time_bnds"
    ds0.to_netcdf(b0)
    xr.Dataset(
        {"sst": (("time", "lat", "lon"), np.full((1, 2, 2), 11.0))},
        coords={"time": [1.0], "lat": lat, "lon": lon},
    ).to_netcdf(b1)
    streaming_mod._PROBE_CACHE.clear()
    ds_b, _ = streaming_mod.open_path_dataset([b0, b1])
    try:
        assert "time_bnds" not in ds_b.variables
        assert "bounds" not in ds_b["time"].attrs
        assert "bounds" not in ds_b["time"].encoding
    finally:
        ds_b.close()


@pytest.mark.parametrize("time_first", [False, True])
def test_sparse_lazy_mask_skips_empty_tile_and_crops_auxiliary(monkeypatch, tmp_path, request, time_first):
    data = xr.DataArray(np.ones((4, 6, 8)), dims=("time", "y", "x"), name="primary")
    aux = data.copy().rename("quality")
    aux[:, 4, 3] = 2
    aux.to_netcdf(tmp_path / "quality.nc")
    source = xr.open_dataarray(tmp_path / "quality.nc")
    request.addfinalizer(source.close)
    mask = mx.build_mask(aux=source, aux_max=1, aux_nan_as_valid=False)
    keep = np.zeros((6, 8), bool)
    keep[4:6, 2:5] = True
    reads = []
    original = xr.DataArray.isel

    def spy(self, indexers=None, **kwargs):
        if self.name in ("primary", "quality"):
            reads.append((self.name, indexers["y"], indexers["x"]))
        return original(self, indexers, **kwargs)

    monkeypatch.setattr(xr.DataArray, "isel", spy)
    tiles = streaming_mod.iter_spatial_tiles(("y", "x"), (6, 8), 24)
    for tile in tiles:
        out = streaming_mod._load_tile_2d(
            data, tile, "time", slice(1, 3), np.float64, mask, time_first=time_first, region_mask=keep,
        )
        expected = np.where(keep & (aux.values[0] <= 1), 1.0, np.nan)[tile.isel_dict["y"]]
        np.testing.assert_array_equal((out.T if time_first else out).reshape(3, 8, 2),
                                      np.repeat(expected[..., None], 2, axis=-1))
    assert sorted(reads) == [(name, slice(4, 6), slice(2, 5)) for name in ("primary", "quality")]


def test_wrapped_selection_reads_only_requested_runs(tmp_path, monkeypatch):
    paths = [_write_mf_grid(tmp_path / f"{i}.nc", [i], lon=np.arange(360),
                            values=np.tile(np.arange(360), (1, 2, 1))) for i in range(2)]
    reads = []
    read = streaming_mod._LazyMultiFileArray._read_file_raw

    def record(self, path, key, file_i):
        reads.append((file_i, list(range(360)[key[-1]])))
        return read(self, path, key, file_i)

    monkeypatch.setattr(streaming_mod._LazyMultiFileArray, "_read_file_raw", record)
    with streaming_mod.open_path_dataset(paths)[0] as ds:
        cropped = streaming_mod.slice_region(ds.sst, {"lon": [350, 10]}, time_dim="time")
        assert not reads
        np.testing.assert_array_equal(cropped.isel(time=1, lat=0, lon=slice(8, 12)), [358, 359, 0, 1])
        assert sorted(reads) == [(1, [0, 1]), (1, [358, 359])]


@pytest.mark.parametrize("packed", [False, True])
def test_integer_fill_and_packed_range_in_both_readers(tmp_path, monkeypatch, packed):
    from marine_extremes.spool import _spool_direct_worker

    attrs = {"valid_range": np.array([0, 10], "i2"), "scale_factor": 0.5, "add_offset": 20.0} if packed else {}
    path = _write_custom_mf_file(tmp_path / "data.nc", [0], [-32767, 0, 10, 11], var_dtype="i2", var_attrs=attrs)
    expected = [np.nan, 20, 25, np.nan] if packed else [-32767, 0, 10, 11]
    with streaming_mod.open_path_dataset([path])[0] as ds:
        if packed:
            monkeypatch.setattr(streaming_mod, "_netCDF4", None)
        np.testing.assert_array_equal(ds.sst.values.ravel(), expected)
        task = (str(path), "sst", True, "netcdf_range" if packed else "netcdf",
                ((0, 1), (0, 2), (0, 2)), 0, 0, 1, (0, 1, 2), ds.sst.dtype, "f8", 4)
        np.testing.assert_array_equal(_spool_direct_worker(task).ravel(), expected)
