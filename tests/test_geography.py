"""Coordinate retention and spherical selection independent of storage layout."""

import numpy as np
import pandas as pd
import pytest
import xarray as xr

import marine_extremes as mx


def _grid(curved=False):
    dims, shape = (("j", "i"), (2, 2)) if curved else (("ncells",), (4,))
    values = np.zeros((12, 4))
    values[:6, :] = [3, 4, 5, 6]
    return xr.DataArray(
        values.reshape((12, *shape)),
        dims=("time", *dims),
        coords={
            "time": pd.date_range("2001-01-01", periods=12),
            "nav_lat": (dims, np.array([0, 1, 70, np.nan]).reshape(shape)),
            "longitude_aux": (dims, np.array([-179, 173, 15, 180]).reshape(shape), {"standard_name": "longitude"}),
        },
    )


def _detect(data, **kw):
    return mx.detect(data, event="high", baseline=mx.FixedThreshold(threshold_high=1, climatology=0), **kw)


def _check(cat):
    assert cat.sel(lat=0, lon=179).pixel_idx.tolist() == [0]
    assert cat.sel(lat=70, lon=375, method="exact").pixel_idx.tolist() == [2]
    assert cat.count_map().lon.values.ravel()[1] == 173
    with pytest.raises(KeyError):
        cat.sel(lat=1, lon=174, method="exact")
    with pytest.raises(ValueError):
        cat.sel(lat=99, lon=1)


@pytest.mark.parametrize("curved", [False, True])
def test_coordinate_roundtrip(tmp_path, curved):
    data = _grid(curved)
    result = _detect(data, return_diagnostics=True, out=tmp_path / "original.nc")
    _check(result.events)
    assert "_geography" not in result.summary()["metadata"]
    for ext in ("nc", "npz", "zarr", "parquet"):
        path = result.save(tmp_path / f"result.{ext}")
        with mx.open(path) as back:
            _check(back.events)
            if ext != "parquet":
                np.testing.assert_equal(back.valid_ts.lat.values, data.nav_lat.values)
    _check(mx.EventCatalog.open(result.events.save(tmp_path / "copy.parquet")))
    with mx.open_spool(data, spool_dir=tmp_path) as spool:
        _check(_detect(spool).events)
    moved = _detect(data.assign_coords(nav_lat=data.nav_lat + 1), return_diagnostics=True, out=tmp_path / "moved.nc")
    assert moved.metadata["experiment_hash"] != result.metadata["experiment_hash"]
    with pytest.raises(ValueError, match="match"):
        mx.compound_events(result, moved, right_event="high")


@pytest.mark.parametrize("count,ext", [(2, "parquet"), (3, "parquet"), (2, "nc")])
def test_coordinate_shards(tmp_path, count, ext):
    data = _grid(True)
    paths = []
    for rank in range(count):
        with _detect(data, shard=(rank, count), out=tmp_path / f"s.{ext}", return_diagnostics=ext == "nc") as result:
            paths.append(result.out_path)
    if ext == "parquet":
        _check(mx.open_shards(paths[::-1]))
    with mx.open(mx.merge_shards(paths, tmp_path / f"merged.{ext}")) as back:
        _check(back.events)
        if ext == "nc":
            np.testing.assert_equal(back.valid_ts.lat.values, data.nav_lat.values)


def test_curved_zarr_regions_and_shard_catalog(tmp_path):
    da = _grid(True)
    opts = dict(event="high", baseline=mx.FixedThreshold(threshold_high=1, climatology=0), return_diagnostics=True)
    out = mx.init_zarr_output(da, tmp_path / "grid.zarr", shard_count=2, **opts)
    for rank in range(2):
        with mx.detect(da, shard=(rank, 2), zarr_region=True, out=out, **opts) as part:
            assert "_geography" not in part.metadata
            assert part.events.geographic_coords["lat"].shape == (1, 2)
    with mx.open(out) as result:
        np.testing.assert_equal(result.anomaly_ts.lat.values, da.nav_lat.values)
        np.testing.assert_equal(result.event_high_ts.values, _detect(da, return_diagnostics=True).event_high_ts.values)
    _check(mx.open_shards(tmp_path))


def _seasonal_grid():
    time = pd.date_range("2000-01-01", periods=366)
    lat = np.array([[10.0, 11.0], [20.0, 21.0]])
    lon = np.array([[120.0, 121.0], [130.0, 131.0]])
    values = 20 + np.sin(2 * np.pi * np.arange(366) / 366)[:, None, None]
    return xr.DataArray(
        np.broadcast_to(values, (366, 2, 2)).copy(),
        dims=("time", "y", "x"),
        coords={
            "time": time,
            "nav_lat": (("y", "x"), lat, {"standard_name": "latitude"}),
            "aux_lon": (("y", "x"), lon, {"standard_name": "longitude"}),
        },
    )


def test_seasonal_external_climatology_matches_geography(tmp_path):
    data = _seasonal_grid().assign_coords(y=[1, 2], x=[3, 4])
    fit = mx.fit_seasonal(data, harmonics=1)
    base = mx.ExternalClimatology.from_dataset(fit)
    mx.detect(data, baseline=base)

    reversed_grid = data.isel(y=slice(None, None, -1))
    with pytest.raises(ValueError, match="coordinate"):
        mx.detect(reversed_grid, baseline=base)

    changed_geo = data.assign_coords(aux_lon=data.aux_lon + 5)
    changed_geo.aux_lon.attrs["standard_name"] = "longitude"
    with pytest.raises(ValueError, match="coordinate"):
        mx.detect(changed_geo, baseline=base)
    path = tmp_path / "seasonal.nc"
    fit.to_netcdf(path)
    with pytest.raises(ValueError, match="coordinate"):
        mx.detect(data.assign_coords(y=[2, 1]), baseline=mx.ExternalClimatology(seas=path, thresh_high=path))


@pytest.mark.parametrize("clim_ext", ["nc", "zarr"])
def test_sharded_clim_out_merge_retains_geography_and_overwrites(tmp_path, clim_ext):
    data = _seasonal_grid()
    shards = []
    for rank in range(2):
        with mx.detect(
            data,
            shard=(rank, 2),
            out=tmp_path / "events.parquet",
            clim_out=tmp_path / f"clim.{clim_ext}",
        ) as result:
            shards.append(result.out_path)

    out = tmp_path / "merged.parquet"
    clim = tmp_path / f"merged_clim.{clim_ext}"
    for _ in range(2):
        mx.merge_shards(shards, out, clim_out=clim)
        opener = xr.open_dataset if clim_ext == "nc" else xr.open_zarr
        kwargs = {} if clim_ext == "nc" else {"consolidated": False}
        with opener(clim, **kwargs) as ds:
            base = mx.ExternalClimatology.from_dataset(ds)
            np.testing.assert_equal(base.seas.lat.values, data.nav_lat.values)
            np.testing.assert_equal(base.seas.lon.values, data.aux_lon.values)


@pytest.mark.parametrize("curved", [False, True])
def test_geographic_region_filters_by_location_not_index(tmp_path, curved):
    data = _grid(curved)
    if curved:
        data = data.rename(j="y", i="x").assign_coords(y=[0, 1], x=[0, 1])
    region = {"latitude": [0, 10], "lon": [170, -170]}
    with _detect(data, out=tmp_path / "events.parquet") as full:
        counts = full.events.count_map(region=region)
        np.testing.assert_array_equal(counts.values.ravel(), [1, 1, 0, 0])
        assert full.events.count_map(region={"lat": [0, 1], "lon": [0, 1]}).sum() == 0
        assert full.events.aggregate("all", region={"lon": [181, 181]}).n_events.sum() == 1
    keep = np.ones(data.shape, dtype=bool)
    keep.reshape(12, 4)[:, 0] = False
    for strategy in ("tile", "preread", "transpose_spool"):
        with _detect(data, region=region, mask=keep, io_strategy=strategy, spool_dir=tmp_path) as part:
            np.testing.assert_array_equal(part.events.count_map().values.ravel(), [0, 1, 0, 0])
    with mx.open_spool(data, region=region, cache_dir=tmp_path / "cache") as spool:
        with _detect(spool) as cached:
            xr.testing.assert_equal(cached.events.count_map(), counts)


def test_curved_region_config_with_lazy_mask(tmp_path):
    data = _grid(True).rename(j="y", i="x").assign_coords(y=[0, 1], x=[0, 1])
    ds = data.to_dataset(name="sst")
    ds["ice"] = xr.zeros_like(data)
    ds["ice"][:, 0, 0] = 1
    ds.to_netcdf(tmp_path / "data.nc")
    cfg = tmp_path / "region.yaml"
    cfg.write_text(
        f"data: {tmp_path / 'data.nc'}\nvar: sst\n"
        "region: {lat: [0, 5], lon: [170, -170]}\n"
        "baseline: {kind: threshold, threshold_high: 1}\n"
        "mask: {aux: ice, aux_max: 0.15, aux_nan_as_valid: false}\n"
    )
    with mx.run_from_config(cfg) as result:
        np.testing.assert_array_equal(result.events.count_map(), [[0, 1], [0, 0]])


def test_curved_region_combines_axis_slice_and_shards(tmp_path):
    data = _grid(True).rename(j="y", i="x").assign_coords(y=[0, 1], x=[0, 1])
    region = {"x": [0, 0], "lat": [60, 80]}
    with _detect(data) as full:
        np.testing.assert_array_equal(full.events.count_map(region=region), [[0, 0], [1, 0]])
    for rank in range(2):
        _detect(data, shard=(rank, 2), region=region, out=tmp_path / "shard.parquet").close()
    np.testing.assert_array_equal(mx.open_shards(tmp_path).count_map(), [[0], [1]])


def test_clim_output_only_overwrites_package_zarr(tmp_path):
    data = _seasonal_grid()
    side = tmp_path / "side.zarr"
    for _ in range(2):
        mx.detect(data, out=tmp_path / "events.parquet", clim_out=side).close()
    foreign = tmp_path / "foreign.zarr"
    xr.Dataset({"other": ("cell", [1])}).to_zarr(foreign, consolidated=False)
    with pytest.raises(ValueError, match="unrelated Zarr"):
        mx.detect(data, out=tmp_path / "events.parquet", clim_out=foreign)
    with xr.open_zarr(foreign, consolidated=False) as ds:
        assert ds.other.values.item() == 1


@pytest.mark.parametrize("outer", ["depth", "y"])
def test_horizontal_geography_across_depth_and_shards(tmp_path, outer):
    data = _grid(True).rename(j="y", i="x").assign_coords(y=[0, 1], x=[0, 1])
    data = data.expand_dims(depth=[5., 10.]).transpose("time", outer, ...)
    region = {"lat": [0, 2], "lon": [170, -170]}
    with _detect(data) as full:
        counts = full.events.count_map(region=region)
        assert counts.lat.dims == ("y", "x")
        np.testing.assert_equal(counts.transpose("depth", "y", "x").values, [[[1, 1], [0, 0]]] * 2)
        assert len(full.events.sel(depth=10, lat=1, lon=173)) == 1
        with pytest.raises(KeyError):
            full.events.sel(lat=1, lon=173)
    with mx.open_spool(data, region=region, cache_dir=tmp_path / "cache") as spool:
        for rank in range(2):
            _detect(spool, shard=(rank, 2), out=tmp_path / "e.parquet").close()
    xr.testing.assert_equal(mx.open_shards(tmp_path).count_map(), counts)


@pytest.mark.parametrize("kind", ["fixed", "moving"])
@pytest.mark.parametrize("selection", ["region", "mask"])
def test_external_spool_respects_spatial_selection(tmp_path, kind, selection):
    data = _grid(True)
    keep = np.array([[True, True], [False, False]])
    options = {"region": {"lat": [-2, 2]}} if selection == "region" else {"mask": keep}

    def baseline(source):
        if kind == "moving":
            return mx.MovingBaseline(window_years=1, clim_data=source)
        return mx.FixedBaseline(clim_data=source)

    with mx.open_spool(data, cache_dir=tmp_path) as full, mx.open_spool(data, **options, cache_dir=tmp_path) as subset:
        for det, clim, kwargs in ((data, full, options), (subset, data, {}), (subset, full, {})):
            with mx.detect(det, baseline=baseline(clim), return_valid_count=True, **kwargs) as result:
                np.testing.assert_array_equal(result.n_valid.values.reshape(2, 2, -1).any(-1), keep)
                assert np.isnan(result.clim.values[~keep]).all()
        with mx.detect(full, baseline=baseline(full), return_valid_count=True) as result:
            assert result.n_valid.values.reshape(2, 2, -1).any(-1).all()


def test_auxiliary_coordinates_take_priority_over_index_names(tmp_path):
    data = _grid(True).rename(j="lat", i="lon").assign_coords(lat=[0, 1], lon=[0, 1])
    region = {"lon": [170, -170]}
    with mx.open_spool(data, region=region, cache_dir=tmp_path) as spool:
        with _detect(spool, out=tmp_path / "result.nc", return_diagnostics=True) as r:
            counts = r.events.count_map()
            np.testing.assert_array_equal(counts, [[1, 1], [0, 0]])
            np.testing.assert_array_equal(counts.lat, [0, 1])
            np.testing.assert_array_equal(counts.aux_lat, data.nav_lat)
            np.testing.assert_array_equal(r.valid_ts.aux_lon, data.longitude_aux)
            assert r.events.sel(lat=1, lon=173, method="exact").pixel_idx.tolist() == [1]
            assert r.events.count_map(region={"lon": [0, 1]}).sum() == 0
