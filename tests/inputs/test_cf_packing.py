from __future__ import annotations

import json

import numpy as np
import pytest
import xarray as xr

import marine_extremes as mx
from marine_extremes import streaming
from marine_extremes.config import _extract_unscaled_int_fill_values
from marine_extremes.spool import _spool_direct_worker
from tests.support.synthetic import make_series


def _grid():
    return xr.DataArray(
        np.full((10, 2, 2), 2.), dims=("time", "j", "i"), name="sst",
        coords={"time": xr.date_range("2001", periods=10), "j": [0, 1], "i": [1, 2],
                "nav_lat": (("j", "i"), [[13., 13.], [14., 14.]]),
                "nav_lon": (("j", "i"), [[-170., 120.], [-170., 120.]])},
    )


@pytest.mark.parametrize("reverse", [False, True])
def test_packed_range_cache_order(tmp_path, reverse):
    x = make_series(np.array([0, 1, 2, 3, 4, -2, -1, -3], dtype="i2"))
    x.attrs.update(_Unsigned="true", _FillValue=np.int16(-1), missing_value=np.int16(-2),
                   valid_range=np.array([1, -2], "i2"), scale_factor=np.float32(0.5), add_offset=np.float32(100))
    path = tmp_path / "full.nc"
    x.to_netcdf(path)
    parts = [tmp_path / f"part{i}.nc" for i in range(2)]
    for i, part in enumerate(parts):
        x[4*i:4*i+4].to_netcdf(part)
    expected = np.array([np.nan, 100.5, 101, 101.5, 102, np.nan, np.nan, 32866.5])
    for src in (path, [path], parts[::-1], tmp_path / "part*.nc"):
        with streaming.open_path_dataset(src)[0] as ds:
            np.testing.assert_array_equal(ds.sst, expected)
        with streaming.open_path_dataset(src, mask_and_scale=False)[0] as raw:
            np.testing.assert_array_equal(raw.sst, x)
    cache = tmp_path / "cache"
    results = []
    for hit, src in enumerate(([path], path) if reverse else (path, [path])):
        with mx.detect(src, return_diagnostics=True, cache_dir=cache, min_duration=1) as r:
            assert r.metadata["cache_hit"] == bool(hit)
            assert r.metadata["decode_policy"] == streaming.DECODE_POLICY
            np.testing.assert_array_equal(r.valid_ts, np.isfinite(expected))
            results.append((r.thresh_high.values.copy(), r.events.to_pandas()))
    np.testing.assert_array_equal(results[0][0], results[1][0])
    assert results[0][1].equals(results[1][1])
    key = json.loads(next(cache.glob("*/manifest.json")).read_text())["key"]
    assert key["format"] > 3 and key["decode_policy"] == streaming.DECODE_POLICY
    task = (str(path), "sst", True, "netcdf_range", ((0, 8),), 0, 0, 8, (0,), "f4", "f8", 1)
    np.testing.assert_array_equal(_spool_direct_worker(task).ravel(), expected)
    pytest.importorskip("dask")
    with streaming._open_mfdataset_fallback(parts, True) as ds:
        np.testing.assert_array_equal(ds.sst, expected)
    with xr.open_dataset(path, chunks={"time": 2}) as ds:
        opened = streaming.open_data_input(ds)
        assert opened.da.chunks is not None
        np.testing.assert_array_equal(opened.da, expected)


def test_valid_limits_before_negative_scale(tmp_path):
    x = make_series(np.arange(6, dtype="i2")).assign_attrs(valid_min=1, valid_max=4, scale_factor=-2., add_offset=20.)
    path = tmp_path / "x.nc"
    x.to_netcdf(path)
    for source in (path, [path]):
        with streaming.open_path_dataset(source)[0] as ds:
            np.testing.assert_equal(ds.sst.values, [np.nan, 18, 16, 14, 12, np.nan])
    with xr.open_dataset(path) as ds:
        np.testing.assert_equal(streaming.open_data_input(ds).da.values, [np.nan, 18, 16, 14, 12, np.nan])


@pytest.mark.parametrize("kind", ["mask", "aux", "lazy", "dask"])
def test_physical_grid_after_alignment(tmp_path, kind):
    data = _grid()
    mask = data.isel(time=0, drop=True) > 0
    mask[:, 1] = False
    mask = mask.rename(nav_lon="longitude").assign_coords(longitude=mask.nav_lon.variable % 360).isel(i=[1, 0])
    with mx.detect(data, mask=mask, baseline=mx.FixedThreshold(1)) as r:
        np.testing.assert_array_equal(r.events.count_map(), [[1, 0], [1, 0]])
    for lon in ([[190., 120.], [190., 120.]], [[120., np.nan], [120., 190.]]):
        wrong = mask.assign_coords(longitude=(("j", "i"), lon))
        if kind == "dask":
            pytest.importorskip("dask")
            wrong = wrong.chunk(i=1)
        path = tmp_path / "mask.nc"
        wrong.to_netcdf(path)
        with xr.open_dataarray(path) as file:
            if kind != "mask":
                wrong = mx.build_mask(aux=file if kind == "lazy" else wrong, aux_min=0.5, aux_nan_as_valid=False)
            with pytest.raises(ValueError, match="longitude"):
                mx.detect(data, mask=wrong, region={"j": [0, 0]}, cache_dir=tmp_path / "cache")
    with mx.detect(data, mask=mask.values, baseline=mx.FixedThreshold(1)) as positional:
        np.testing.assert_array_equal(positional.events.count_map(), [[0, 1], [0, 1]])


def test_zarr_valid_range_matches_netcdf_and_precedence(tmp_path):
    time = xr.date_range("2001-01-01", periods=10, freq="D")
    # Physical values that pack with scale_factor=0.1 to [5, -5, 200, 50, 50, 50, 50, 50, 200, 5].
    physical = np.array([0.5, -0.5, 20.0, 5.0, 5.0, 5.0, 5.0, 5.0, 20.0, 0.5], dtype=np.float64)
    da = xr.DataArray(
        physical,
        dims=("time",),
        coords={"time": time},
        name="sst",
        attrs={"valid_range": [0, 100], "valid_min": -100},
    )
    encoding = {"sst": {"dtype": "int16", "scale_factor": 0.1, "add_offset": 0.0, "_FillValue": -32768}}
    nc_path = tmp_path / "packed.nc"
    zarr_path = tmp_path / "packed.zarr"
    da.to_dataset().to_netcdf(nc_path, encoding=encoding)
    da.to_dataset().to_zarr(zarr_path, encoding=encoding, consolidated=False)

    with mx.detect(nc_path, baseline=mx.FixedThreshold(10.0), min_duration=1, return_diagnostics=True) as nc_res:
        with mx.detect(zarr_path, baseline=mx.FixedThreshold(10.0), min_duration=1, return_diagnostics=True) as zarr_res:
            assert len(nc_res.events) == 0
            assert len(zarr_res.events) == 0
            np.testing.assert_array_equal(nc_res.valid_ts, zarr_res.valid_ts)
            assert int(zarr_res.valid_ts.sum()) == 7

    # External Zarr clim_data must also apply valid_range masking rather than letting 20.0 leak in.
    with mx.detect(nc_path, baseline=mx.FixedBaseline(clim_data=zarr_path),
                   min_duration=1, return_clim=True) as ext_res:
        assert float(np.nanmax(ext_res.thresh_high.values)) <= 5.0 + 1e-6


@pytest.mark.parametrize("attr", ["axis", "units"])
def test_shifted_cf_model_grid(attr):
    data = _grid().rename(nav_lat="TLAT", nav_lon="TLONG")
    data.TLAT.attrs[attr] = "Y" if attr == "axis" else "degrees_north"
    data.TLONG.attrs[attr] = "X" if attr == "axis" else "degrees_east"
    for key in ("TLAT", "TLONG"):
        mask = data.isel(time=0, drop=True) > 0
        mask[key] = data[key].copy(data=data[key].values + 10)
        with pytest.raises(ValueError, match=key):
            mx.detect(data, mask=mask, baseline=mx.FixedThreshold(1))


def test_r1_s03_aux_raw_int_opt_disabled_when_valid_range_present() -> None:
    da = xr.DataArray(
        np.array([100.0, 200.0], dtype=np.float32),
        dims=("x",),
        attrs={"valid_max": 10000},
    )
    da.encoding = {"dtype": np.dtype("int16"), "_FillValue": np.int16(-32767)}
    assert _extract_unscaled_int_fill_values(da) is None


def test_zarr_validity_before_scaling(tmp_path):
    ds = xr.Dataset({'sst': ('time', np.arange(4, dtype=np.int16))})
    ds.sst.attrs.update(valid_range=[0, 1], scale_factor=1e-16, add_offset=25.0)
    nc, zarr = (tmp_path / 'packed.nc', tmp_path / 'packed.zarr')
    ds.to_netcdf(nc)
    ds.to_zarr(zarr, consolidated=False)
    for path in (nc, zarr):
        with streaming.open_path_dataset(path)[0] as decoded:
            np.testing.assert_array_equal(decoded.sst.values, [25, 25, np.nan, np.nan])
        with streaming.open_path_dataset(path, mask_and_scale=False)[0] as raw:
            np.testing.assert_array_equal(raw.sst.values, [0, 1, 2, 3])
