import numpy as np
import pandas as pd
import pytest
import xarray as xr

import marine_extremes as mx
from tests.support.geography import _detect, _grid, _seasonal_grid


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
