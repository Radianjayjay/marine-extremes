import numpy as np
import pytest
import xarray as xr

import marine_extremes as mx
from tests.support.geography import _detect, _grid, _seasonal_grid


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


@pytest.mark.parametrize(
    "dims",
    [
        ("duration", "coord_duration"),
        ("coord_duration", "duration"),
        ("duration", "coord_duration", "coord_duration_1"),
    ],
)
def test_reserved_column_alias_avoids_other_spatial_dim_names(tmp_path, dims) -> None:
    import pandas as pd

    t = pd.date_range("2001-01-01", periods=8)
    coords = {"time": t, **{d: [i * 10, i * 10 + 1] for i, d in enumerate(dims)}}
    shape = (8, *(2 for _ in dims))
    da = xr.DataArray(np.full(shape, 2.0, dtype=np.float64), dims=("time", *dims), coords=coords, name="sst")

    with mx.detect(da, baseline=mx.FixedThreshold(1.0), out=tmp_path / "out.parquet") as res:
        cols = res.events.spatial_columns
        # Every exposed coordinate column name must be unique and not shadow another spatial dim's real name.
        coord_cols = [cols[d][0] for d in dims]
        assert len(set(coord_cols)) == len(dims)
        for d in dims:
            other_dims = set(dims) - {d}
            assert cols[d][0] not in other_dims
            assert cols[d][1] not in set(dims)
        selector = {cols[d][0]: coords[d][0] for d in dims}
        selected = res.events.sel(**selector)
        assert len(selected) == 1

    with mx.open(tmp_path / "out.parquet") as reopened:
        selector = {reopened.events.spatial_columns[d][0]: coords[d][1] for d in dims}
        assert len(reopened.events.sel(**selector)) == 1
