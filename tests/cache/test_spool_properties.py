"""ME-11/ME-12 spool/direct parity, cache identity, and the F4 dtype boundary."""

from __future__ import annotations

import os
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import xarray as xr
from hypothesis import given, settings
from hypothesis import strategies as st
from hypothesis.extra import numpy as hynp

import marine_extremes as mx
from marine_extremes import spool as spool_module
from marine_extremes.spool import _align_dask_time_batch_steps
from tests.support.comparison import assert_result_equal
from tests.support.synthetic import make_data_array

pytestmark = pytest.mark.property


def _split_lengths(n_time: int, cuts: list[int]) -> list[tuple[int, int]]:
    points = [0, *sorted(set(cuts)), n_time]
    return list(zip(points[:-1], points[1:], strict=True))


def _write_members(da: xr.DataArray, paths, cuts: list[int], chunk: int | None = None) -> None:
    for path, (start, stop) in zip(paths, _split_lengths(da.sizes["time"], cuts), strict=True):
        member = da.isel(time=slice(start, stop))
        encoding = None
        if chunk is not None:
            encoding = {"sst": {"chunksizes": (min(chunk, member.sizes["time"]), *member.shape[1:])}}
        member.to_dataset(name="sst").to_netcdf(path, encoding=encoding, engine="h5netcdf")


def _assert_climatology_equal(actual, expected) -> None:
    assert set(actual.data_vars) == set(expected.data_vars)
    for name in expected.data_vars:
        np.testing.assert_array_equal(actual[name].values, expected[name].values)


def _raw_spool_arrays(spool) -> list[np.ndarray]:
    """Read the actual time-major strips, bypassing detection and climatology code."""
    return [
        np.fromfile(path, dtype=spool.tile_dtype).reshape(spool.da.sizes["time"], hi - lo).copy()
        for lo, hi, path in spool.spool._strips
    ]


@settings(max_examples=2)
@given(
    lengths=st.lists(st.integers(2, 5), min_size=8, max_size=10),
    n_lat=st.integers(1, 3),
    n_lon=st.integers(1, 4),
    working_dtype=st.sampled_from(["float32", "float64"]),
    data=st.data(),
)
def test_multiprocess_direct_spool_matches_fallback_raw_bits(lengths, n_lat, n_lon, working_dtype, data):
    n_time = sum(lengths)
    values = data.draw(
        hynp.arrays(
            np.float64,
            (n_time, n_lat, n_lon),
            elements=st.floats(-100, 100, allow_nan=False, allow_infinity=False, width=64),
        )
    )
    values[:, 0, 0] = np.nan
    da = make_data_array(values)
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        paths = []
        start = 0
        for i, length in enumerate(lengths):
            path = root / f"member-{i:02d}.nc"
            da.isel(time=slice(start, start + length)).to_dataset(name="sst").to_netcdf(path, engine="h5netcdf")
            paths.append(path)
            start += length
        with (
            patch("marine_extremes.spool.ProcessPoolExecutor", wraps=ProcessPoolExecutor) as pool,
            # Exercise real spawn regardless of RSS retained by earlier tests.
            patch.object(spool_module, "_reader_allowance", return_value=768 * 1024**2),
            patch.dict(os.environ, {"MX_SPOOL_WORKERS": "2"}),
        ):
            with patch("marine_extremes.spool._load_tile_2d", wraps=mx.streaming._load_tile_2d) as fallback:
                with mx.open_spool(
                    paths, var="sst", working_dtype=working_dtype, spool_dir=root / "fast", memory_limit="1GB"
                ) as fast:
                    fast_raw = _raw_spool_arrays(fast)
                assert fallback.call_count == 0
                assert pool.call_args.kwargs["mp_context"].get_start_method() == "spawn"
        with patch.dict(os.environ, {"MX_SPOOL_WORKERS": "0"}):
            with patch("marine_extremes.spool._load_tile_2d", wraps=mx.streaming._load_tile_2d) as fallback:
                with mx.open_spool(
                    paths, var="sst", working_dtype=working_dtype, spool_dir=root / "fallback", memory_limit="1GB"
                ) as slow:
                    slow_raw = _raw_spool_arrays(slow)
                assert fallback.call_count > 0
        assert len(fast_raw) == len(slow_raw)
        for actual, expected in zip(fast_raw, slow_raw, strict=True):
            assert actual.dtype == expected.dtype == np.dtype(working_dtype)
            np.testing.assert_array_equal(actual.view(np.uint8), expected.view(np.uint8))
        expected = values.astype(working_dtype).reshape(n_time, -1)
        np.testing.assert_array_equal(np.concatenate(fast_raw, axis=1), expected)


@settings(max_examples=4)
@given(
    n_time=st.integers(8, 32),
    chunk=st.integers(1, 12),
    budget=st.integers(1, 24),
    values=hynp.arrays(
        np.float64,
        (32, 2, 3),
        elements=st.one_of(st.just(np.nan), st.floats(-3, 3, allow_nan=False, allow_infinity=False)),
    ),
)
def test_dask_time_batches_respect_budget_and_match_eager(n_time, chunk, budget, values):
    chunk = min(chunk, n_time)
    da = make_data_array(values[:n_time])
    time_chunks = da.chunk({"time": chunk}).chunks[0]
    aligned = _align_dask_time_batch_steps(budget, n_time, time_chunks)
    assert 1 <= aligned <= min(budget, n_time)
    options = {
        "event": "both",
        "baseline": mx.FixedThreshold(threshold_high=1.0, threshold_low=-1.0, climatology=0.0),
        "min_duration": 2,
        "max_gap": 1,
        "working_dtype": "float64",
        "io_strategy": "transpose_spool",
    }
    observed_batches: list[int] = []
    real_load = spool_module._load_tile_2d

    def record_load(*args, **kwargs):
        slab = real_load(*args, **kwargs)
        observed_batches.append(int(slab.shape[0]))
        return slab

    with tempfile.TemporaryDirectory() as td:
        with mx.detect(da, spool_dir=Path(td) / "eager", **options) as expected:
            with patch("marine_extremes.spool._compute_time_batch_steps", return_value=budget):
                with patch("marine_extremes.spool._load_tile_2d", side_effect=record_load):
                    with mx.detect(da.chunk({"time": chunk}), spool_dir=Path(td) / "dask", **options) as actual:
                        assert_result_equal(actual, expected)
    assert observed_batches and sum(observed_batches) == n_time
    assert all(1 <= step <= min(budget, n_time) for step in observed_batches)
    assert all(step == aligned for step in observed_batches[:-1])


@settings(max_examples=3)
@given(
    n_time=st.integers(24, 48),
    n_lat=st.integers(1, 3),
    n_lon=st.integers(1, 4),
    working_dtype=st.sampled_from(["float32", "float64"]),
    chunk=st.integers(1, 12),
    data=st.data(),
)
def test_spool_files_chunks_regions_and_masks_match_direct_bit_exactly(n_time, n_lat, n_lon, working_dtype, chunk, data):
    shape = (n_time, n_lat, n_lon)
    values = data.draw(hynp.arrays(np.float64, shape, elements=st.floats(-3, 3, allow_nan=False, allow_infinity=False)))
    nan_mask = data.draw(hynp.arrays(np.bool_, shape, elements=st.integers(0, 7).map(lambda x: x == 0)))
    values[nan_mask] = np.nan
    values[:, 0, 0] = np.nan
    da = make_data_array(values)
    n_cuts = data.draw(st.integers(1, min(5, n_time - 1)))
    cuts = data.draw(st.lists(st.integers(1, n_time - 1), min_size=n_cuts, max_size=n_cuts, unique=True))
    mask_values = data.draw(hynp.arrays(np.bool_, (n_lat, n_lon), elements=st.booleans()))
    mask_values.flat[0] = True
    mask = xr.DataArray(mask_values, dims=("lat", "lon"), coords={"lat": da.lat, "lon": da.lon})
    lat_start = data.draw(st.integers(0, n_lat - 1))
    lon_start = data.draw(st.integers(0, n_lon - 1))
    lat_stop = data.draw(st.integers(lat_start + 1, n_lat))
    lon_stop = data.draw(st.integers(lon_start + 1, n_lon))
    region = {
        "lat": [float(da.lat.values[lat_start]), float(da.lat.values[lat_stop - 1])],
        "lon": [float(da.lon.values[lon_start]), float(da.lon.values[lon_stop - 1])],
    }
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        paths = [root / f"member-{i:02d}.nc" for i in range(len(cuts) + 1)]
        _write_members(da, paths, cuts, chunk)
        baseline = mx.FixedBaseline()
        options = dict(event="both", baseline=baseline, min_duration=1, max_gap=0, mask=mask, region=region)
        direct_values = da.astype(working_dtype)
        with mx.detect(direct_values, **options) as expected:
            expected_clim = mx.compute_climatology(direct_values, mask=mask).isel(
                lat=slice(lat_start, lat_stop), lon=slice(lon_start, lon_stop)
            )
            with mx.open_spool(
                paths, var="sst", working_dtype=working_dtype, mask=mask, region=region, spool_dir=root / "spool"
            ) as spool:
                actual_clim = mx.compute_climatology(spool)
                with mx.detect(spool, event="both", baseline=baseline, min_duration=1, max_gap=0) as actual:
                    _assert_climatology_equal(actual_clim, expected_clim)
                    assert_result_equal(actual, expected)


@settings(max_examples=2)
@given(
    n_time=st.integers(12, 24),
    split=st.integers(2, 11),
    dtype=st.sampled_from(["float32", "float64"]),
    values=hynp.arrays(np.float64, (24, 2, 2), elements=st.floats(-2, 2, allow_nan=False, allow_infinity=False)),
)
def test_cache_hits_and_member_change_invalidates(n_time, split, dtype, values):
    split = min(split, n_time - 1)
    da = make_data_array(values[:n_time])
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        paths = [root / "first.nc", root / "second.nc"]
        da.isel(time=slice(0, split)).to_dataset(name="sst").to_netcdf(paths[0], engine="h5netcdf")
        da.isel(time=slice(split, None)).to_dataset(name="sst").to_netcdf(paths[1], engine="h5netcdf")
        cache = root / "cache"
        with mx.open_spool(paths, var="sst", cache_dir=cache, working_dtype=dtype) as spool:
            assert not spool.cache_hit
            first_cache = spool.cache_path
        with mx.open_spool(paths, var="sst", cache_dir=cache, working_dtype=dtype) as spool:
            assert spool.cache_hit and spool.cache_path == first_cache
        changed = da.isel(time=slice(split, None)).copy()
        changed.values[0, 0, 0] += 1.25
        changed.to_dataset(name="sst").to_netcdf(paths[1], engine="h5netcdf")
        with mx.open_spool(paths, var="sst", cache_dir=cache, working_dtype=dtype) as spool:
            assert not spool.cache_hit
            assert spool.cache_path != first_cache


def test_f4_cross_dtype_rounding_boundary_is_explicit_not_assumed_equal():
    boundary = np.nextafter(np.float32(1.0), np.float32(2.0), dtype=np.float64)
    values = np.full(8, boundary, dtype=np.float64)
    da = make_data_array(values)
    baseline = mx.FixedThreshold(threshold_high=1.0, threshold_low=-1.0, climatology=0.0)
    with mx.detect(da, event="high", baseline=baseline, min_duration=1, working_dtype="float64") as f64:
        with mx.detect(da.astype("float32"), event="high", baseline=baseline, min_duration=1, working_dtype="float32") as f32:
            assert len(f64.events) == 1
            assert len(f32.events) == 0
