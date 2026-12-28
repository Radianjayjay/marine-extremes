"""Coordinate retention and spherical selection independent of storage layout."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import xarray as xr

import marine_extremes as mx
from marine_extremes import geography
from synthetic_data import make_grid_da

try:  # The MCP server is an optional extra.
    from marine_extremes import mcp_server
except Exception:  # pragma: no cover - optional dependency
    mcp_server = None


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


@pytest.mark.parametrize("squeeze", [True, "depth", ["depth"]])
@pytest.mark.parametrize("kind", ["numpy", "labeled", "lazy"])
def test_region_then_squeeze_depth(tmp_path, request, squeeze, kind):
    data = _grid(True).expand_dims(depth=[0.5, 5, 10], axis=1).copy()
    data[:, 1:] = 0
    keep = xr.ones_like(data.isel(time=0, drop=True), dtype=bool)
    keep[0, 0, 1] = False
    if kind == "lazy":
        keep.rename("keep").to_netcdf(tmp_path / "mask.nc")
        source = xr.open_dataarray(tmp_path / "mask.nc")
        request.addfinalizer(source.close)
        mask = mx.build_mask(mask=source)
    else:
        mask = keep.values if kind == "numpy" else keep
    opts = dict(region={"depth": [0, 1], "lat": [-2, 2]}, squeeze_singleton=squeeze, mask=mask)
    with _detect(data, **opts) as result:
        np.testing.assert_array_equal(result.events.count_map(), [[1, 0], [0, 0]])
    with mx.open_spool(data, spool_dir=tmp_path, **opts) as spool:
        assert spool.spatial_dims == ("j", "i")
        with _detect(spool) as result:
            np.testing.assert_array_equal(result.events.count_map(), [[1, 0], [0, 0]])
        with mx.detect(spool, baseline=mx.FixedBaseline(clim_data=data), return_valid_count=True) as result:
            np.testing.assert_array_equal(result.n_valid.values.any(-1), [[True, False], [False, False]])
    baseline = mx.FixedBaseline(clim_data=data)
    expected = mx.compute_climatology(data, baseline=baseline, return_valid_count=True, **opts)
    assert expected.seas.dims == ("j", "i", "doy")
    with mx.detect(data, baseline=baseline, return_valid_count=True, **opts) as result:
        np.testing.assert_array_equal(result.n_valid, expected.n_valid)
        np.testing.assert_array_equal(result.clim, expected.seas)
        np.testing.assert_array_equal(result.n_valid.values.any(-1), [[True, False], [False, False]])


def test_region_squeeze_config_and_strict_validation(tmp_path):
    data = _grid(True).expand_dims(depth=[0.5, 5, 10], axis=1)
    with pytest.raises(ValueError, match="Cannot squeeze dim 'depth' of size 2 != 1"):
        _detect(data, region={"depth": [0, 6]}, squeeze_singleton="depth")
    ds = data.to_dataset(name="sst")
    ds["ice"] = xr.zeros_like(data)
    ds["ice"][:, 0, 0, 0] = 1
    ds.to_netcdf(tmp_path / "depth.nc")
    cfg = tmp_path / "depth.yaml"
    cfg.write_text(
        f"data: {tmp_path / 'depth.nc'}\nvar: sst\nsqueeze_singleton: depth\n"
        "region: {depth: [0, 1], lat: [-2, 2]}\n"
        "baseline: {kind: threshold, threshold_high: 1}\n"
        "mask: {aux: ice, aux_max: 0.15, aux_nan_as_valid: false}\n"
    )
    with mx.run_from_config(cfg) as result:
        np.testing.assert_array_equal(result.events.count_map(), [[0, 1], [0, 0]])


@pytest.mark.parametrize("strategy", ["tile", "preread", "transpose_spool"])
def test_sparse_curved_backend_reads_and_parity(tmp_path, monkeypatch, strategy):
    from marine_extremes import api, streaming

    y, x = np.indices((6, 8))
    data = xr.DataArray(
        np.random.default_rng(15).normal(size=(48, 6, 8)), dims=("time", "y", "x"),
        coords={"time": pd.date_range("2000", periods=48, freq="MS"),
                "nav_lat": (("y", "x"), y + 0.01 * x), "nav_lon": (("y", "x"), x + 0.01 * y)},
        name="sst",
    )
    paths = [tmp_path / f"{i}.nc" for i in range(2)]
    for i, path in enumerate(paths):
        data.isel(time=slice(i * 24, (i + 1) * 24)).to_netcdf(path)
    keep = np.zeros((6, 8), bool)
    keep[2:4, 2:6] = True
    keep[2, 3] = False
    keep[0, 0] = True
    opts = dict(freq="monthly", return_valid_count=True, return_diagnostics=True)
    expected = mx.detect(data.where(keep & (y > 0)), **opts)
    reads = []
    original = streaming._LazyMultiFileArray._read_file_indexed

    def spy(self, path, key, file_i):
        if self.variable_name == "sst":
            reads.append(key[1:])
        return original(self, path, key, file_i)

    monkeypatch.setattr(streaming._LazyMultiFileArray, "_read_file_indexed", spy)
    monkeypatch.setattr(api, "estimate_max_tile_pixels", lambda *a, **kw: 16)
    monkeypatch.setenv("MX_SPOOL_WORKERS", "0")
    with expected, mx.detect(
        paths, var="sst", mask=keep, region={"lat": [1, 5], "lon": [1, 7]},
        io_strategy=strategy, spool_dir=tmp_path, **opts,
    ) as actual:
        assert reads == [(slice(2, 4, 1), slice(2, 6, 1))] * 2
        pd.testing.assert_frame_equal(actual.events.to_pandas(), expected.events.to_pandas(), check_exact=True)
        np.testing.assert_array_equal(actual.events.grid_offsets, expected.events.grid_offsets)
        np.testing.assert_array_equal(actual.events.count_map(), expected.events.count_map())
        for name in ("clim", "n_valid", "valid_ts"):
            np.testing.assert_array_equal(getattr(actual, name), getattr(expected, name))


@pytest.mark.parametrize("lat", [[-1, 2], [30, 40]])
def test_pixel_mask_region_limits_time_collapse(monkeypatch, tmp_path, request, lat):
    data = _grid(True).expand_dims(depth=[1, 2], axis=1)
    aux = xr.zeros_like(data.isel(depth=0, drop=True)).rename("ice")
    aux[:, 0, 0] = 1
    aux.to_netcdf(tmp_path / "ice.nc")
    source = xr.open_dataarray(tmp_path / "ice.nc")
    request.addfinalizer(source.close)
    mask = mx.build_mask(aux=source, aux_max=0.15, aux_nan_as_valid=False, scope="pixel")
    original = xr.DataArray.isel
    reads = []

    def spy(self, indexers=None, **kwargs):
        if self.name == "ice" and indexers and "j" in indexers:
            reads.append(indexers["j"])
        return original(self, indexers, **kwargs)

    monkeypatch.setattr(xr.DataArray, "isel", spy)
    with _detect(data, region={"lat": lat}, mask=mask) as result:
        expected = [[0, 1], [0, 0]] if lat[0] < 0 else [[0, 0], [0, 0]]
        np.testing.assert_array_equal(result.events.count_map(), [expected, expected])
    if lat[0] < 0:
        assert reads and all(sl == slice(0, 1) for sl in reads)
    else:
        assert not reads


def test_horizontal_region_keeps_one_row_unless_named():
    data = xr.DataArray(
        np.ones((24, 3, 4, 5)), dims=("time", "depth", "lat", "lon"),
        coords={"time": pd.date_range("2001", periods=24, freq="MS"),
                "depth": [0.5, 5, 10], "lat": np.arange(4), "lon": np.arange(5)},
    )
    region = {"depth": [0, 1], "lat": [2, 2], "lon": [1, 3]}
    selected = data.isel(depth=0, lat=slice(2, 3), lon=slice(1, 4))
    for source in (data, selected):
        with mx.detect(
            data, region=region, squeeze_singleton=True,
            baseline=mx.FixedBaseline(clim_data=source), freq="monthly",
        ) as result:
            assert result.clim.dims == ("lat", "lon", "doy")
            assert result.clim.shape == (1, 3, 12)
    clim = mx.compute_climatology(data, region=region, squeeze_singleton=["depth", "lat"], freq="monthly")
    assert clim.seas.dims == ("lon", "doy")


def test_detection_only_lazy_mask_preserves_external_climatology(tmp_path, monkeypatch):
    from marine_extremes import api

    data = _grid(True)
    aux_path = tmp_path / "ice.nc"
    xr.zeros_like(data).rename("ice").to_netcdf(aux_path)
    static = xr.DataArray([[False, False], [True, True]], dims=("j", "i"))
    opts = dict(baseline=mx.FixedBaseline(clim_data=data), return_valid_count=True)
    with xr.open_dataarray(aux_path) as aux, mx.detect(data, **opts) as expected:
        mask = mx.build_mask(mask=static, aux=aux, aux_max=0.15, aux_nan_as_valid=False)
        assert isinstance(mask, mx.LazyMask)
        assert expected.n_valid.values[0].any()
        for size in (2, 4):
            monkeypatch.setattr(api, "estimate_max_tile_pixels", lambda *a, size=size, **kw: size)
            for strategy in ("tile", "preread", "transpose_spool"):
                with mx.detect(data, mask=mask, io_strategy=strategy, spool_dir=tmp_path, **opts) as actual:
                    for name in ("clim", "n_valid"):
                        assert getattr(actual, name).values.tobytes() == getattr(expected, name).values.tobytes()


@pytest.mark.parametrize("spooled", [False, True])
def test_external_baseline_checks_selected_depth_before_squeeze(tmp_path, spooled):
    from contextlib import nullcontext

    data = _grid(True).expand_dims(depth=[0.5, 5], axis=1)
    other = data.assign_coords(depth=[1.0, 5])
    opts = dict(region={"depth": [0, 1]}, squeeze_singleton="depth")

    def source(da):
        return mx.open_spool(da, spool_dir=tmp_path, **opts) if spooled else nullcontext(da)

    with source(data) as primary, source(other) as mismatch:
        kwargs = {} if spooled else opts
        with mx.detect(primary, baseline=mx.FixedBaseline(clim_data=primary), **kwargs) as matched:
            assert matched.clim.dims == ("j", "i", "doy")
        with pytest.raises(ValueError, match="Baseline coordinate 'depth' does not match"):
            mx.detect(primary, baseline=mx.FixedBaseline(clim_data=mismatch), **kwargs)
        with pytest.raises(ValueError, match="Baseline coordinate 'depth' does not match"):
            mx.detect(primary, baseline=mx.FixedBaseline(clim_data=other.isel(depth=0)), **kwargs)


@pytest.mark.parametrize("spooled", [False, True])
def test_external_baseline_compares_aliased_squeezed_depth(tmp_path, spooled):
    from contextlib import nullcontext

    data = _grid(True).expand_dims(depth=[0.5, 5], axis=1)
    baseline = data.rename(depth="lev")
    opts = dict(region={"depth": [0, 1]}, squeeze_singleton=True)

    def source(da):
        return mx.open_spool(da, spool_dir=tmp_path, **opts) if spooled else nullcontext(da)

    with source(data) as primary, source(baseline) as same, source(baseline.assign_coords(lev=[1, 5])) as other:
        kwargs = {} if spooled else opts
        with mx.detect(primary, baseline=mx.FixedBaseline(clim_data=same), **kwargs) as matched:
            assert matched.clim.dims == ("j", "i", "doy")
        with pytest.raises(ValueError, match="Baseline coordinate 'depth' does not match"):
            mx.detect(primary, baseline=mx.FixedBaseline(clim_data=other), **kwargs)


def test_preselected_wrapped_longitude_external_baseline():
    data = xr.DataArray(
        np.arange(12 * 36, dtype=float).reshape(12, 36), dims=("time", "lon"),
        coords={"time": pd.date_range("2001", periods=12), "lon": np.arange(0, 360, 10)},
    )
    cropped = data.sel(lon=[350, 0, 10])
    with mx.detect(cropped) as expected, mx.detect(
        data, region={"lon": [350, 10]}, baseline=mx.FixedBaseline(clim_data=cropped),
    ) as actual:
        xr.testing.assert_equal(actual.clim, expected.clim)


@pytest.mark.parametrize("attrs", [{"axis": "Y"}, {"standard_name": "latitude"}, {"units": "degrees_north"}])
def test_cf_horizontal_singleton_survives_auto_squeeze(attrs):
    data = xr.DataArray(
        np.ones((12, 3)), dims=("time", "j"),
        coords={"time": pd.date_range("2001", periods=12), "j": ("j", [1, 2, 3], attrs)},
    )
    with _detect(data, region={"lat": [2, 2]}, squeeze_singleton=True) as result:
        assert result.events.spatial_dims == ("j",)
        assert result.events.spatial_shape == (1,)


@pytest.mark.parametrize("kind", ["eager", "step", "pixel"])
def test_mask_rejects_wrong_selected_depth(tmp_path, kind):
    data = _grid(True).expand_dims(depth=[0.5, 5], axis=1)
    keep = xr.ones_like(data, dtype=bool).assign_coords(depth=[1., 5])
    keep.to_netcdf(tmp_path / "keep.nc")
    with xr.open_dataarray(tmp_path / "keep.nc") as source:
        mask = keep if kind == "eager" else mx.build_mask(mask=source, scope=kind)
        opts = dict(region={"depth": [0, 1]}, squeeze_singleton=True, mask=mask)
        with pytest.raises(ValueError, match="coordinate 'depth'"):
            _detect(data, **opts)
        with pytest.raises(ValueError, match="coordinate 'depth'"):
            mx.open_spool(data, spool_dir=tmp_path, **opts)


def test_config_rejects_wrong_selected_depth(tmp_path):
    data = _grid(True).expand_dims(depth=[0.5, 5], axis=1)
    data.rename("sst").to_netcdf(tmp_path / "data.nc")
    data.assign_coords(depth=[1., 5]).rename("ice").to_netcdf(tmp_path / "aux.nc")
    cfg = tmp_path / "mask.yaml"
    cfg.write_text(
        f"data: {tmp_path / 'data.nc'}\nvar: sst\nsqueeze_singleton: depth\n"
        "region: {depth: [0, 1]}\n"
        f"mask: {{aux_file: {tmp_path / 'aux.nc'}, aux: ice, aux_max: 1, aux_nan_as_valid: false}}\n"
    )
    with pytest.raises(ValueError, match="coordinate 'depth'"):
        mx.run_from_config(cfg)


def test_named_squeeze_external_depth_alias(tmp_path):
    data = _grid(True).expand_dims(depth=[0.5, 5], axis=1)
    other = data.rename(depth="lev")
    opts = dict(region={"depth": [0, 1]}, squeeze_singleton="depth")
    with mx.detect(data, baseline=mx.FixedBaseline(clim_data=other), **opts) as result:
        assert result.clim.dims == ("j", "i", "doy")
    wrong = other.assign_coords(lev=[1., 5])
    with mx.open_spool(other, spool_dir=tmp_path, **opts) as same:
        with mx.detect(data, baseline=mx.FixedBaseline(clim_data=same), **opts) as result:
            assert result.clim.dims == ("j", "i", "doy")
    with (
        mx.open_spool(wrong, region={"lev": [0, 1]}, squeeze_singleton="lev", spool_dir=tmp_path) as spool,
        mx.open_spool(wrong.isel(lev=0), spool_dir=tmp_path) as scalar,
    ):
        for source in (wrong, wrong.isel(lev=0), spool, scalar):
            with pytest.raises(ValueError, match="Baseline coordinate 'depth'"):
                mx.detect(data, baseline=mx.FixedBaseline(clim_data=source), **opts)


@pytest.mark.parametrize("external", [False, True])
def test_labeled_baseline_selected_depth_before_sharding(external):
    data = _grid(True).expand_dims(depth=[0.5, 5], axis=1)
    high = xr.ones_like(data.isel(time=0, drop=True))
    if external:
        high = high.expand_dims(doy=np.arange(1, 367))

    def detect(threshold):
        base = mx.ExternalClimatology(threshold * 0, threshold) if external else mx.FixedThreshold(threshold)
        return mx.detect(data, baseline=base, region={"depth": [0, 1]}, squeeze_singleton="depth", shard=(0, 2))

    with pytest.raises(ValueError, match="Baseline coordinate 'depth'"):
        detect(high.isel(depth=1))
    with pytest.raises(ValueError, match="Baseline coordinate 'depth'"):
        detect(high.assign_coords(depth=[1., 5]))
    with detect(high) as actual, detect(high.isel(depth=0, drop=True)) as broadcast:
        assert actual.events.to_arrow().equals(broadcast.events.to_arrow())


def test_parquet_iter_chunks_uses_sequential_scan(tmp_path, monkeypatch):
    path = tmp_path / "events.parquet"
    with _detect(_grid(), out=path) as result:
        expected = result.events.to_arrow()
        store = result.events._store
        original = store._slice_fn

        def schema_only(start, stop):
            assert start == stop == 0
            return original(start, stop)

        monkeypatch.setattr(store, "_slice_fn", schema_only)
        chunks = list(result.events.iter_chunks(chunk_rows=1))
        assert len(chunks) == len(expected)
        for i, chunk in enumerate(chunks):
            assert chunk.equals(expected.slice(i, 1))

# From test_v1_m3_geo_catalog.py
@pytest.mark.parametrize(
    "values,lo,hi,expected",
    [
        ((-179.0, -170.0, 0.0, 170.0, 179.0), 170, -170, [0, 1, 3, 4]),  # antimeridian wrap
        ((350.0, 0.0, 10.0), 350, 10, [0, 1, 2]),  # prime-meridian wrap
        ((0.0, 90.0, 180.0, 270.0), 0, 360, [0, 1, 2, 3]),  # full circle (0-360)
        ((-180.0, -90.0, 0.0, 90.0), -180, 180, [0, 1, 2, 3]),  # full circle (+-180)
        ((-180.0, -90.0, 0.0, 90.0), 170, 180, [0]),  # inclusive periodic endpoint
        ((0.0, 90.0, 180.0, 270.0), 350, 360, [0]),  # inclusive periodic endpoint
        ((10.0, 20.0), 10, 10, [0]),  # zero-width point bounds
        ((170.0, 179.0, -179.0, -170.0), 170, -170, [0, 1, 2, 3]),  # non-monotonic wrapped
    ],
)
def test_g01_cyclic_lon_selection(values, lo, hi, expected):
    idx, _wrap = geography.cyclic_lon_selection(values, lo, hi)
    assert sorted(idx.tolist()) == expected

# From test_v1_m3_geo_catalog.py
def test_g01_cyclic_angle_distance():
    dist = geography.cyclic_angle_distance([0.0, 90.0, 180.0, 270.0], -90.0)
    np.testing.assert_allclose(dist, [90.0, 180.0, 90.0, 0.0])

# From test_v1_m3_geo_catalog.py
def test_g01_role_detection():
    assert geography.coord_role("x", {"standard_name": "longitude"})["role"] == "longitude"
    assert geography.coord_role("x", {"axis": "X", "units": "degrees_east"})["role"] == "longitude"
    assert geography.coord_role("xt_ocean")["role"] == "longitude"
    assert geography.coord_role("nav_lon")["role"] == "longitude"
    assert "role" not in geography.coord_role("x", {"units": "m"})
    assert not geography.role_is_longitude(geography.coord_role("x", {"units": "m"}))
    assert geography.role_is_longitude(geography.coord_role("lon"))

CF_LON_ATTRS = {"standard_name": "longitude", "units": "degrees_east", "axis": "X"}

WRAP = {"lon": [170, -170]}

T = np.arange("2001-01-01", "2001-01-11", dtype="datetime64[D]")

def field(axis: str = "x", labels=(0, 1), values: float = 2.0) -> xr.DataArray:
    """Ten-day field that yields exactly one event per cell."""
    data = np.full((T.size, len(labels)), values, dtype=np.float64)
    return xr.DataArray(
        data, dims=("time", axis), coords={"time": T, axis: list(labels)}, name="sst"
    )

TH = mx.FixedThreshold(1)

def with_catalog(da: xr.DataArray, fmt: str, tmp_path, check, **kw) -> None:
    """Run ``check(events)`` against a memory catalog or a reopened on-disk catalog."""
    if fmt == "memory":
        with mx.detect(da, baseline=TH, **kw) as res:
            check(res.events)
        return
    out = tmp_path / f"events.{fmt}"
    with mx.detect(da, baseline=TH, out=out, **kw):
        pass
    check(mx.EventCatalog.open(out))

# From test_v1_m3_geo_catalog.py
@pytest.mark.parametrize("fmt", ["memory", "parquet", "nc", "zarr"])
def test_g01_cf_longitude_survives_reopen(tmp_path, fmt):
    """A dim named ``x`` is longitude only because of its CF metadata, in detect and in the catalog."""
    x = field("x", (-179.0, -170.0, 0.0, 170.0, 179.0))
    x.x.attrs.update(CF_LON_ATTRS)

    def check(events):
        assert events.is_longitude_dim("x")
        assert "x" in events.longitude_dims
        np.testing.assert_array_equal(events.count_map(region=WRAP), [1, 1, 0, 1, 1])
        np.testing.assert_array_equal(events.count_map(region={"x": [170, -170]}), [1, 1, 0, 1, 1])
        got = events.filter(region=WRAP)
        assert sorted(got.pixel_idx.tolist()) == [0, 1, 3, 4]
        assert int(events.aggregate("all", region=WRAP).n_events.iloc[0]) == 4

    with_catalog(x, fmt, tmp_path, check)

# From test_v1_m3_geo_catalog.py
def test_g01_projected_x_is_never_wrapped():
    """Without CF longitude metadata a projected ``x`` axis keeps plain interval semantics."""
    x = field("x", (-179.0, -170.0, 0.0, 170.0, 179.0))
    x.x.attrs.update(units="m", standard_name="projection_x_coordinate")
    with mx.detect(x, baseline=TH) as res:
        events = res.events
        assert not events.is_longitude_dim("x")
        np.testing.assert_array_equal(events.count_map(region={"x": [0.0, 179.0]}), [0, 0, 1, 1, 1])

# From test_v1_m3_geo_catalog.py
@pytest.mark.parametrize(
    "lons,bounds",
    [([-180.0, -90.0, 0.0, 90.0], [170, 180]), ([0.0, 90.0, 180.0, 270.0], [350, 360])],
)
@pytest.mark.parametrize("fmt", ["memory", "parquet"])
def test_g01_inclusive_endpoint(tmp_path, lons, bounds, fmt):
    def check(events):
        np.testing.assert_array_equal(events.count_map(region={"lon": bounds}), [1, 0, 0, 0])
        got = events.filter(region={"lon": bounds})
        assert got.lon.tolist() == [lons[0]]

    with_catalog(field("lon", lons), fmt, tmp_path, check)

# From test_v1_m3_geo_catalog.py
def test_g01_cropped_wrap_region_refilters():
    """A wrap crop leaves non-monotonic coordinates that must still be filterable."""
    with mx.detect(field("lon", (-179.0, -170.0, 0.0, 170.0, 179.0)), region=WRAP, baseline=TH) as res:
        events = res.events
        coords = np.asarray(events.spatial_coords["lon"], dtype=float)
        assert coords.size == 4
        assert not np.all(np.diff(coords) > 0)  # non-monotonic after the wrap crop
        np.testing.assert_array_equal(events.count_map(region={"lon": [178, -178]}), [0, 1, 1, 0])
        assert len(events.filter(region={"lon": [178, -178]})) == 2
        assert int(events.aggregate("all", region={"lon": [178, -178]}).n_events.iloc[0]) == 2

# From test_v1_m3_geo_catalog.py
@pytest.mark.parametrize("fmt", ["memory", "parquet"])
def test_g01_regular_longitude_nearest(tmp_path, fmt):
    def check(events):
        assert events.sel(lon=-90.0).lon.tolist() == [270.0]
        assert events.sel(lon=90.0).lon.tolist() == [90.0]
        # Equidistant target: the choice must be deterministic across repeated lookups.
        first = events.sel(lon=45.0).lon.tolist()
        assert first == events.sel(lon=45.0).lon.tolist()
        assert first[0] in (0.0, 90.0)

    with_catalog(field("lon", (0.0, 90.0, 180.0, 270.0)), fmt, tmp_path, check)

# From test_v1_m3_geo_catalog.py
def test_g01_longitude_conventions_and_descending_axes():
    with mx.detect(field("lon", (270.0, 180.0, 90.0, 0.0)), baseline=TH) as res:
        events = res.events
        np.testing.assert_array_equal(events.count_map(region={"lon": [80, 100]}), [0, 0, 1, 0])
        # 350 -> 10 going east covers 0 but not 270 (which is 80 degrees west of 350).
        np.testing.assert_array_equal(events.count_map(region={"lon": [350, 10]}), [0, 0, 0, 1])
    with mx.detect(field("xt_ocean", (350.0, 10.0)), baseline=TH) as res:
        events = res.events
        assert events.is_longitude_dim("xt_ocean")
        np.testing.assert_array_equal(events.count_map(region={"xt_ocean": [345, 15]}), [1, 1])

# From test_v1_m3_geo_catalog.py
@pytest.mark.skipif(mcp_server is None, reason="MCP server unavailable")
def test_g01_mcp_honors_cyclic_longitude(tmp_path):
    path = tmp_path / "mcp.parquet"
    with mx.detect(field("lon", (0.0, 90.0, 180.0, 270.0)), baseline=TH, out=path):
        pass
    got = mcp_server.query_events(str(path), coords={"lon": -90.0})
    assert got["total_matched"] == 1
    assert [row["lon"] for row in got["events"]] == [270.0]
    summary = mcp_server.summarize_result(str(path), region={"lon": [350, 360]})
    assert summary["groups"][0]["n_events"] == 1

# From test_v1_m3_geo_catalog.py
@pytest.mark.parametrize("unit", ["degrees_east", "degree_east", "degrees_E", "degree_E", "degreesE", "degreeE"])
def test_units_only_crop_and_no_role_leak(unit):
    da = field("x", [0, 90, 180, 270])
    da.x.attrs["units"] = unit
    assert geography.coord_attrs_are_latitude({"units": unit.replace("east", "north").replace("E", "N")})
    with mx.detect(da, baseline=TH, region={"lon": [270, 0]}) as result:
        assert result.events.spatial_coords["x"].tolist() == [270, 0]
        assert result.events.is_longitude_dim("x")
    for labels in ([270, 0], [0, 90, 180, 270]):
        with mx.detect(field("x", labels), baseline=TH) as result:
            assert not result.events.is_longitude_dim("x")

# From test_v1_m3_geo_catalog.py
@pytest.mark.parametrize("fmt", ["nc", "parquet", "zarr"])
@pytest.mark.parametrize("dim", ["duration", "grid_offsets"])
def test_backend_names_and_mapped_selector(tmp_path, fmt, dim):
    def check(events):
        assert events.sel(**{f"coord_{dim}": 7}).pixel_idx.tolist() == [0]
        with pytest.raises(KeyError, match="Duplicate"):
            events.sel(**{dim: 7, f"coord_{dim}": 8})

    with_catalog(field(dim, [7, 8]), fmt, tmp_path, check)

# From test_v1_m3_geo_catalog.py
def test_mapped_selector_ambiguity():
    da = field("duration", [1, 2]).expand_dims(coord_duration=[3, 4], axis=2)
    with mx.detect(da, baseline=TH) as result, pytest.raises(ValueError, match="Ambiguous"):
        result.events.sel(coord_duration=1)

OPTIONS = dict(
    baseline=mx.FixedThreshold(0), return_clim=False, return_intensity_ts=True, return_daily_category_ts=False
)

@pytest.fixture
def grid():
    return make_grid_da(shape=(4, 3)).isel(time=slice(12)).assign_coords(lat=np.arange(4))

# From test_v1_r1_io_sharding_fixes.py
@pytest.mark.parametrize("ext", ["npz", "mat"])
def test_persisted_cyclic_longitude(tmp_path, grid, ext):
    da = grid.isel(lat=0, drop=True).rename(lon="x").assign_coords(x=[-175, 0, 175])
    da.x.attrs["standard_name"] = "longitude"
    path = tmp_path / f"cyclic.{ext}"
    mx.detect(da, out=path, **OPTIONS).close()
    with mx.open(path) as result:
        np.testing.assert_array_equal(result.events.count_map(region={"x": [170, -170]}), [1, 0, 1])

# From test_v1_r2_core_runtime_geo_fixes.py
def test_r2_09_curvilinear_cf_units_support_region_selection_and_roundtrip(tmp_path: Path) -> None:
    values = np.full((20, 2, 3), 25.0)
    data = xr.DataArray(
        values,
        dims=("time", "nlat", "nlon"),
        coords={
            "time": pd.date_range("2001-01-01", periods=20),
            "TLAT": (("nlat", "nlon"), [[10.0, 10.0, 10.0], [20.0, 20.0, 20.0]], {"units": "degrees_north"}),
            "TLONG": (("nlat", "nlon"), [[100.0, 110.0, 120.0], [100.0, 110.0, 120.0]], {"units": "degrees_east"}),
        },
        name="sst",
    )
    with mx.detect(
        data,
        baseline=mx.FixedThreshold(20.0),
        region={"lat": [15, 25], "lon": [105, 115]},
        min_duration=1,
    ) as result:
        assert len(result.events) > 0
        assert len(result.events.sel(lat=20.1, lon=110.1)) > 0
        assert result.events.geographic_coords["lat"].dims == ("nlat", "nlon")
        for suffix in ("nc", "zarr"):
            path = result.save(tmp_path / f"curvilinear.{suffix}")
            with mx.open(path) as reopened:
                assert reopened.events.geographic_coords["lat"].shape == (2, 3)
                assert len(reopened.events.sel(lat=20.1, lon=110.1)) > 0
