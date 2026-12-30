from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import xarray as xr

import marine_extremes as mx
from marine_extremes import streaming as streaming_mod
from tests.support.synthetic import make_grid, make_spool_grid


def _assert_same_result(actual, expected) -> None:
    pd.testing.assert_frame_equal(actual.events.to_pandas(), expected.events.to_pandas(), check_exact=True)
    for name in ("clim", "thresh_high", "n_valid"):
        left, right = getattr(actual, name), getattr(expected, name)
        if left is not None or right is not None:
            np.testing.assert_array_equal(left.values, right.values)


@pytest.mark.parametrize("case", ["3d_netcdf_direct", "4d_xarray_squeeze", "3d_transposed_packed_desc_lat_mask"])
def test_multiprocess_direct_spool_fastpath_bit_exact_parity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, case: str
) -> None:
    """ME-12: multiprocess direct NetCDF4 spool fast path matches _load_tile_2d bit-for-bit."""
    from marine_extremes import spool as spool_mod

    streaming_mod._PROBE_CACHE.clear()
    rng = np.random.default_rng(7 if case == "3d_netcdf_direct" else 8 if case == "4d_xarray_squeeze" else 9)
    n_files = 8
    t_per_file = 5
    n_time = n_files * t_per_file
    times = pd.date_range("2001-01-01", periods=n_time, freq="D")
    paths: list[Path] = []
    if case == "3d_netcdf_direct":
        values = rng.normal(20.0, 1.5, size=(n_time, 5, 6)).astype(np.float32)
        values[3:5, 1, 1] = np.nan
        da = xr.DataArray(
            values,
            dims=("time", "lat", "lon"),
            coords={"time": times, "lat": np.arange(5.0), "lon": np.arange(6.0)},
            name="sst",
            attrs={"units": "degC"},
        )
        encoding: dict[str, dict] = {"sst": {"_FillValue": None}}
    elif case == "3d_transposed_packed_desc_lat_mask":
        # Actual non-leading time axis (lat, time, lon), descending lat coords, packed int16, and static mask.
        values = rng.normal(18.0, 2.0, size=(5, n_time, 6)).astype(np.float64)
        values[2, 4:7, 3] = np.nan
        da = xr.DataArray(
            values,
            dims=("lat", "time", "lon"),
            coords={"lat": np.arange(5.0, 0.0, -1.0), "time": times, "lon": np.arange(6.0)},
            name="sst",
            attrs={"units": "degC"},
        )
        encoding = {"sst": {"dtype": "int16", "scale_factor": 0.01, "add_offset": 18.0, "_FillValue": -32768}}
    else:
        values = rng.normal(20.0, 1.5, size=(n_time, 5, 6, 1)).astype(np.float32)
        values[4:6, 2, 3, 0] = np.nan
        da = xr.DataArray(
            values,
            dims=("time", "lat", "lon", "depth"),
            coords={
                "time": times,
                "lat": np.arange(5.0),
                "lon": np.arange(6.0),
                "depth": [0.0],
            },
            name="sst",
            attrs={"units": "degC"},
        )
        encoding = {}

    for i in range(n_files):
        p = tmp_path / f"part_{i}.nc"
        da.isel(time=slice(i * t_per_file, (i + 1) * t_per_file)).to_dataset(name="sst").to_netcdf(
            p, encoding=encoding
        )
        paths.append(p)

    ds, _ = streaming_mod.open_path_dataset(paths)
    try:
        data = ds["sst"].isel(lat=slice(1, 4), lon=slice(1, 5))
        if case == "4d_xarray_squeeze":
            data = data.transpose("time", "lat", "lon", "depth")

        static_mask = None
        if case == "3d_transposed_packed_desc_lat_mask":
            static_mask = xr.DataArray(
                np.array([[True, True, False, True], [True, False, True, True], [False, True, True, True]]),
                dims=("lat", "lon"),
                coords={"lat": data["lat"].values, "lon": data["lon"].values},
            )

        calls = {"n": 0}
        orig_load = spool_mod._load_tile_2d

        def counting_load(*args, **kwargs):
            calls["n"] += 1
            return orig_load(*args, **kwargs)

        monkeypatch.setattr(spool_mod, "_load_tile_2d", counting_load)

        monkeypatch.setenv("MX_SPOOL_WORKERS", "2")
        kwargs: dict = {"squeeze_singleton": True} if case == "4d_xarray_squeeze" else {}
        if static_mask is not None:
            kwargs["mask"] = static_mask
        with mx.open_spool(data, working_dtype="float32", **kwargs) as fast_spool:
            assert calls["n"] == 0, "fast path silently fell back to _load_tile_2d"
            tile0 = next(streaming_mod.iter_spatial_tiles(fast_spool.spatial_dims, fast_spool.spatial_shape, 1000))
            fast_arr = fast_spool.spool.read_tile(tile0, slice(None), dtype=np.float32)
            fast_clim = mx.compute_climatology(fast_spool)

        calls["n"] = 0
        monkeypatch.setenv("MX_SPOOL_WORKERS", "0")
        with mx.open_spool(data, working_dtype="float32", **kwargs) as slow_spool:
            assert calls["n"] > 0
            tile0 = next(streaming_mod.iter_spatial_tiles(slow_spool.spatial_dims, slow_spool.spatial_shape, 1000))
            slow_arr = slow_spool.spool.read_tile(tile0, slice(None), dtype=np.float32)
            slow_clim = mx.compute_climatology(slow_spool)

        np.testing.assert_array_equal(fast_arr, slow_arr)
        xr.testing.assert_identical(fast_clim, slow_clim)
    finally:
        ds.close()


def test_me11_dask_time_chunk_alignment_and_fine_chunks_parity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """ME-11: time chunk alignment avoids tiny Dask batches and never exceeds memory budget."""
    from marine_extremes.spool import _align_dask_time_batch_steps

    assert _align_dask_time_batch_steps(32, 100, (1,) * 100) == 32
    assert _align_dask_time_batch_steps(32, 100, (10,) * 10) == 30
    assert _align_dask_time_batch_steps(5, 100, (10,) * 10) == 5
    assert _align_dask_time_batch_steps(2, 365, (365,)) == 2
    assert _align_dask_time_batch_steps(32, 100, (25, 25, 25, 25)) == 25
    assert _align_dask_time_batch_steps(32, 100, None) == 32

    da = make_grid(n_years=2, n_lat=3, n_lon=3)
    chunked = da.chunk({"time": 1})
    with mx.open_spool(chunked, working_dtype="float32") as sp:
        clim_chunked = mx.compute_climatology(sp)
    with mx.open_spool(da, working_dtype="float32") as sp2:
        clim_eager = mx.compute_climatology(sp2)
    assert set(clim_chunked.data_vars) == set(clim_eager.data_vars)
    for name in clim_chunked.data_vars:
        xr.testing.assert_identical(clim_chunked[name], clim_eager[name])


@pytest.mark.parametrize("fail_pool", [False, True])
def test_direct_spool_sparse_hyperslabs_and_pool_fallback(tmp_path, monkeypatch, fail_pool):
    from marine_extremes import spool as spool_mod

    y, x = np.indices((5, 7))
    values = np.arange(12 * 3 * 5 * 7, dtype=np.float32).reshape(12, 3, 5, 7)
    data = xr.DataArray(
        values, dims=("time", "depth", "y", "x"), name="sst",
        coords={"time": pd.date_range("2001", periods=12), "depth": [0.5, 5, 10],
                "nav_lat": (("y", "x"), y), "nav_lon": (("y", "x"), x)},
    )
    paths = [tmp_path / f"{i}.nc" for i in range(2)]
    for i, path in enumerate(paths):
        data.isel(time=slice(i * 6, (i + 1) * 6)).to_netcdf(path)
    tasks = []
    starts = []

    class Pool(spool_mod.ProcessPoolExecutor):
        def __init__(self, **kwargs):
            starts.append(kwargs["mp_context"].get_start_method())
            if fail_pool:
                raise OSError("pool unavailable")
            super().__init__(**kwargs)

        def submit(self, fn, task):
            tasks.append(task[4])
            return super().submit(fn, task)

    monkeypatch.setenv("MX_SPOOL_WORKERS", "2")
    monkeypatch.setattr(spool_mod, "ProcessPoolExecutor", Pool)
    mask = np.zeros((3, 5, 7), bool)
    mask[1:, 1:4, 2:6] = True
    mask[1, 2, 3] = False
    with mx.open_spool(
        paths, var="sst", region={"lat": [1, 3], "lon": [2, 4]}, mask=mask, spool_dir=tmp_path,
    ) as handle:
        actual = np.concatenate([
            np.fromfile(path, dtype=handle.tile_dtype).reshape(12, hi - lo)
            for lo, hi, path in handle.spool._strips
        ], axis=1)
        expected = np.where(mask & (x <= 4), values, np.nan)
        np.testing.assert_array_equal(actual.reshape(values.shape), expected)
    assert starts == ["spawn"]
    assert [task[1:] for task in tasks] == ([] if fail_pool else [((1, 3), (1, 4), (2, 5))] * 2)


def test_r2_01_flat_shard_preread_uses_baked_absolute_mask_rows(tmp_path: Path) -> None:
    data = make_spool_grid(n_lat=2, n_lon=6)
    mask = np.ones((2, 6), dtype=bool)
    mask[1, 2] = False
    mask[0, 5] = False
    for shard in range(4):
        options = dict(baseline=mx.FixedThreshold(20.0), mask=mask, region={'lon': [100, 103]}, shard=(shard, 4), return_clim=True, min_duration=1)
        with mx.detect(data, io_strategy='tile', **options) as expected:
            with mx.detect(data, io_strategy='preread', **options) as actual:
                assert actual.metadata['timing_breakdown']['io_strategy'] == 'preread'
                _assert_same_result(actual, expected)
    assert not list(tmp_path.iterdir())


def test_r2_02_packed_auto_spool_matches_zarr_region_identity(tmp_path: Path) -> None:
    path = tmp_path / 'packed.nc'
    make_spool_grid().to_netcdf(path, encoding={'sst': {'dtype': 'int16', 'scale_factor': 0.01, 'add_offset': 20.0}})
    baseline = mx.FixedThreshold(20.0)
    store = mx.init_zarr_output(path, tmp_path / 'packed.zarr', shard_count=2, baseline=baseline)
    for rank in range(2):
        with mx.open_spool(path, shard=(rank, 2), spool_dir=tmp_path / f'spool-{rank}') as spool:
            assert not spool.forced_float32
            with mx.detect(spool, baseline=baseline, shard=(rank, 2), out=store, zarr_region=True, return_clim=True):
                pass


def test_r2_02_f32_spool_with_f64_external_climatology_matches_zarr(tmp_path: Path) -> None:
    data = make_spool_grid()
    clim = mx.compute_climatology(data, baseline=mx.FixedBaseline('2000', '2000'))
    external = mx.ExternalClimatology.from_dataset(clim)
    with mx.open_spool(data, working_dtype='float32', spool_dir=tmp_path / 'init-spool') as full_spool:
        store = mx.init_zarr_output(full_spool, tmp_path / 'external.zarr', shard_count=2, baseline=external, working_dtype='auto')
    for rank in range(2):
        with mx.open_spool(data, working_dtype='float32', shard=(rank, 2), spool_dir=tmp_path / f'worker-{rank}') as spool:
            with mx.detect(spool, baseline=external, working_dtype='auto', shard=(rank, 2), out=store, zarr_region=True, return_clim=True):
                pass


def test_r2_08_full_grid_threshold_slices_region_before_shard() -> None:
    data = make_spool_grid()
    threshold = xr.DataArray(np.full(data.shape[1:], 20.0), dims=('lat', 'lon'), coords={'lat': data.lat, 'lon': data.lon})
    baseline = mx.FixedThreshold(threshold_high=threshold, climatology=10.0)
    region = {'lat': [1, 2]}
    with mx.detect(data, baseline=baseline, region=region, return_clim=True) as expected:
        parts = []
        for rank in range(2):
            part = mx.detect(data, baseline=baseline, region=region, shard=(rank, 2), return_clim=True)
            parts.append(part)
        actual_events = pd.concat([part.events.to_pandas() for part in parts], ignore_index=True)
        expected_events = expected.events.to_pandas()
        by = ['date_start', 'lat', 'lon']
        pd.testing.assert_frame_equal(actual_events.sort_values(by).reset_index(drop=True), expected_events.sort_values(by).reset_index(drop=True), check_exact=True)
        for part in parts:
            part.close()
