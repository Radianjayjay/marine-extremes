"""ME-11/ME-12 spool/direct parity, cache identity, and the F4 dtype boundary."""

from __future__ import annotations

import numpy as np
import xarray as xr
from hypothesis import given, settings
from hypothesis import strategies as st
from hypothesis.extra import numpy as hynp

import marine_extremes as mx

from .conftest import assert_result_equal, make_data_array


def _split_lengths(n_time: int, cuts: list[int]) -> list[tuple[int, int]]:
    points = [0, *sorted(set(cuts)), n_time]
    return list(zip(points[:-1], points[1:], strict=True))


def _write_members(da: xr.DataArray, paths, cuts: list[int], chunk: int | None = None) -> None:
    for path, (start, stop) in zip(paths, _split_lengths(da.sizes["time"], cuts), strict=True):
        member = da.isel(time=slice(start, stop))
        encoding = None
        if chunk is not None:
            encoding = {"sst": {"chunksizes": (min(chunk, member.sizes["time"]), *member.shape[1:])}}
        member.to_dataset(name="sst").to_netcdf(path, encoding=encoding)


def _assert_climatology_equal(actual, expected) -> None:
    assert set(actual.data_vars) == set(expected.data_vars)
    for name in expected.data_vars:
        np.testing.assert_array_equal(actual[name].values, expected[name].values)


@settings(max_examples=6)
@given(
    n_time=st.integers(24, 48),
    n_lat=st.integers(1, 3),
    n_lon=st.integers(1, 4),
    working_dtype=st.sampled_from(["float32", "float64"]),
    chunk=st.integers(1, 12),
    data=st.data(),
)
def test_spool_files_chunks_regions_and_masks_match_direct_bit_exactly(
    tmp_path, n_time, n_lat, n_lon, working_dtype, chunk, data
):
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
    paths = [tmp_path / f"member-{i:02d}.nc" for i in range(len(cuts) + 1)]
    _write_members(da, paths, cuts, chunk)
    chunked_paths = paths  # File boundaries and Dask chunks deliberately need not align.
    source = [str(p) for p in chunked_paths]
    baseline = mx.FixedBaseline()
    options = dict(event="both", baseline=baseline, min_duration=1, max_gap=0, mask=mask, region=region)
    direct_values = da.astype(working_dtype)
    expected = mx.detect(direct_values, **options)
    expected_clim = mx.compute_climatology(direct_values, mask=mask).isel(
        lat=slice(lat_start, lat_stop), lon=slice(lon_start, lon_stop)
    )
    with mx.open_spool(source, var="sst", working_dtype=working_dtype, mask=mask, region=region, spool_dir=tmp_path / "spool") as spool:
        actual_clim = mx.compute_climatology(spool)
        actual = mx.detect(spool, event="both", baseline=baseline, min_duration=1, max_gap=0)
    _assert_climatology_equal(actual_clim, expected_clim)
    assert_result_equal(actual, expected)


@settings(max_examples=4)
@given(
    n_time=st.integers(12, 24),
    split=st.integers(2, 11),
    dtype=st.sampled_from(["float32", "float64"]),
    values=hynp.arrays(np.float64, (24, 2, 2), elements=st.floats(-2, 2, allow_nan=False, allow_infinity=False)),
)
def test_cache_hits_and_member_change_invalidates(tmp_path, n_time, split, dtype, values):
    split = min(split, n_time - 1)
    da = make_data_array(values[:n_time])
    paths = [tmp_path / "first.nc", tmp_path / "second.nc"]
    da.isel(time=slice(0, split)).to_dataset(name="sst").to_netcdf(paths[0])
    da.isel(time=slice(split, None)).to_dataset(name="sst").to_netcdf(paths[1])
    cache = tmp_path / "cache"
    with mx.open_spool(paths, var="sst", cache_dir=cache, working_dtype=dtype) as spool:
        assert not spool.cache_hit
        first_cache = spool.cache_path
    with mx.open_spool(paths, var="sst", cache_dir=cache, working_dtype=dtype) as spool:
        assert spool.cache_hit and spool.cache_path == first_cache
    changed = da.isel(time=slice(split, None)).copy()
    changed.values[0, 0, 0] += 1.25
    changed.to_dataset(name="sst").to_netcdf(paths[1])
    with mx.open_spool(paths, var="sst", cache_dir=cache, working_dtype=dtype) as spool:
        assert not spool.cache_hit
        assert spool.cache_path != first_cache


def test_f4_cross_dtype_rounding_boundary_is_explicit_not_assumed_equal():
    # This f64 value is above 1 but rounds exactly to 1 in f32. Strict exceedance
    # therefore differs across working dtypes; each path must match its own cast.
    boundary = np.nextafter(np.float32(1.0), np.float32(2.0), dtype=np.float64)
    values = np.full(8, boundary, dtype=np.float64)
    da = make_data_array(values)
    baseline = mx.FixedThreshold(threshold_high=1.0, threshold_low=-1.0, climatology=0.0)
    f64 = mx.detect(da, event="high", baseline=baseline, min_duration=1)
    f32 = mx.detect(da.astype("float32"), event="high", baseline=baseline, min_duration=1)
    assert len(f64.events) == 1
    assert len(f32.events) == 0
