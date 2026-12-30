from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import xarray as xr

import marine_extremes as mx
from marine_extremes import geography
from marine_extremes.io import tabular
from tests.output.tabular_samples import TH, field


def _multi_row_group_catalog(tmp_path):
    """20 events over a 2x5 lat/lon grid, stored as 10 Parquet row groups of 2 rows."""
    time = np.arange("2001-01-01", "2001-02-10", dtype="datetime64[D]")
    values = np.zeros((time.size, 2, 5))
    values[0:5] = 2.0
    values[20:25] = 2.0
    da = xr.DataArray(
        values,
        dims=("time", "lat", "lon"),
        coords={"time": time, "lat": [0.0, 1.0], "lon": [0.0, 10.0, 20.0, 30.0, 40.0]},
        name="sst",
    )
    dense = tmp_path / "dense.parquet"
    with mx.detect(da, baseline=TH, out=dense) as res:
        assert len(res.events) == 20
    table = pq.ParquetFile(dense).read()
    small = tmp_path / "small.parquet"
    pq.write_table(table, small, row_group_size=2)
    return mx.EventCatalog.open(small), pq.ParquetFile(small).num_row_groups


def _smoke_field() -> xr.DataArray:
    time = np.arange("2001-01-01", "2001-02-10", dtype="datetime64[D]")
    values = np.where(np.arange(time.size) % 5 == 0, 2.0, 0.0)
    data = np.broadcast_to(values[:, None, None], (time.size, 2, 2)).copy()
    return xr.DataArray(
        data,
        dims=("time", "lat", "lon"),
        coords={"time": time, "lat": [0.0, 1.0], "lon": [10.0, 11.0]},
        name="sst",
    )


def test_legacy_parquet_ordered_batches_and_one_open_per_scan(tmp_path, monkeypatch):
    path = tmp_path / "legacy.parquet"
    meta = {b"marine_extremes_meta": b'{"spatial_dims":["x"],"spatial_shape":[2]}'}
    table = pa.table({"pixel_idx": [0, 0, 1], "value": [4, 5, 6]}, metadata=meta)
    pq.write_table(table, path, row_group_size=2)
    with mx.open(path) as result:
        np.testing.assert_array_equal(result.events.grid_offsets, [0, 2, 3])
        opens = []
        original = pq.ParquetFile

        def record(*args, **kwargs):
            opens.append(args)
            return original(*args, **kwargs)

        monkeypatch.setattr(pq, "ParquetFile", record)
        assert pa.concat_tables(list(result.events.iter_chunks(1))).equals(table)
        assert len(opens) == 1


def test_m42_pushdown_reads_fewer_rows_and_columns(tmp_path):
    catalog, num_row_groups = _multi_row_group_catalog(tmp_path)
    assert num_row_groups >= 5
    n_columns = len(catalog.to_pandas().columns)

    np.testing.assert_array_equal(np.asarray(catalog.count_map()).ravel(), [2] * 10)
    stats = catalog.query_stats
    assert stats["columns_read"] == 0 and stats["rows_read"] == 0
    assert stats["full_scan"] is False

    np.testing.assert_array_equal(np.asarray(catalog.count_map(event_type="high")).ravel(), [2] * 10)
    assert catalog.query_stats["columns_read"] <= 2

    sel = catalog.sel(lat=0.0, lon=10.0)
    assert len(sel) == 2
    stats = catalog.query_stats
    assert stats["rows_read"] == 2
    assert stats["row_groups_read"] < num_row_groups
    assert stats["full_scan"] is False

    frames = list(catalog.iter_filtered(region={"lat": [0.0, 0.0], "lon": [10.0, 10.0]}))
    assert sum(len(frame) for frame in frames) == 2
    stats = catalog.query_stats
    assert stats["rows_read"] == 2
    assert stats["row_groups_read"] < num_row_groups
    assert stats["full_scan"] is False

    projected = list(catalog.iter_filtered(columns=["pixel_idx", "duration"]))
    assert all(list(frame.columns) == ["pixel_idx", "duration"] for frame in projected)
    assert catalog.query_stats["columns_read"] <= 2
    assert catalog.query_stats["columns_read"] < n_columns


def test_m42_results_match_full_table_reference(tmp_path):
    catalog, _ = _multi_row_group_catalog(tmp_path)
    ref = catalog.to_pandas()
    region = {"lon": [5.0, 35.0]}

    lon = np.asarray(catalog.spatial_coords["lon"], dtype=float)
    idx, _wrap = geography.cyclic_lon_selection(lon, *region["lon"])
    lon_mask = np.zeros(lon.size, dtype=bool)
    lon_mask[idx] = True
    keep_pixel = np.broadcast_to(lon_mask, catalog.spatial_shape).reshape(-1).copy()
    expected = ref[keep_pixel[ref.pixel_idx.to_numpy()]]

    got = catalog.filter(region=region)
    pd.testing.assert_frame_equal(got, expected)

    counts = np.zeros(catalog.n_pixels, dtype=np.int64)
    np.add.at(counts, expected.pixel_idx.to_numpy(), 1)
    np.testing.assert_array_equal(np.asarray(catalog.count_map(region=region)).ravel(), counts)

    agg = catalog.aggregate("all", region=region)
    assert int(agg.n_events.iloc[0]) == len(expected)
    assert int(agg.duration_total.iloc[0]) == int(expected.duration.sum())

    chunked = pd.concat(list(catalog.iter_filtered(region=region, chunk_rows=3)))
    pd.testing.assert_frame_equal(chunked, expected)

    point = catalog.sel(lat=1.0, lon=30.0)
    expected_point = ref[(ref.pixel_idx == 8)]
    pd.testing.assert_frame_equal(point.reset_index(drop=True), expected_point.reset_index(drop=True))


def test_m42_single_row_group_read_once_across_disjoint_runs_and_empty_projection(tmp_path):
    # 10 pixels in ONE single Parquet row group; selecting disjoint pixels must decode that row group ONCE.
    time = pd.date_range("2020-01-01", periods=10, freq="D")
    da = xr.DataArray(
        np.full((10, 2, 5), 2.0),
        dims=("time", "lat", "lon"),
        coords={"time": time, "lat": [0.0, 1.0], "lon": [0.0, 10.0, 20.0, 30.0, 40.0]},
        name="sst",
    )
    pq_path = tmp_path / "single_rg.parquet"
    with mx.detect(da, out=pq_path, baseline=TH):
        pass
    with mx.open(pq_path) as res:
        cat = res.events
        # Two disjoint runs (lat=0 lon=10..20 and lat=1 lon=10..20) inside the same row group.
        df = cat.filter(region={"lon": [10.0, 20.0]})
        assert len(df) == 4
        assert cat.query_stats["row_groups_read"] == 1

        # Empty iter_filtered must honor requested columns without leaking filter columns.
        empty_chunks = list(cat.iter_filtered(event_type="low", columns=["duration"], min_duration=999))
        assert len(empty_chunks) == 1
        assert list(empty_chunks[0].columns) == ["duration"]

        # iter_chunks resets and records query_stats for both projected and unprojected calls.
        _ = list(cat.iter_chunks(columns=["duration"]))
        assert cat.query_stats["columns_read"] == 1
        assert cat.query_stats["rows_read"] == len(cat)
        _ = list(cat.iter_chunks())
        assert cat.query_stats["rows_read"] == len(cat)
        assert cat.query_stats["full_scan"] is True


@pytest.mark.parametrize("sharded", [False, True])
def test_arrow_projection_and_bounded_region_batches(tmp_path, monkeypatch, sharded):
    da = field("x", range(0, 360, 30))
    da.x.attrs["units"] = "degreeE"
    path = tmp_path / "bounded.parquet"
    for shard in ([(0, 2), (1, 2)] if sharded else [None]):
        with mx.detect(da, out=path, shard=shard, baseline=TH):
            pass
    cat = mx.open_shards(tmp_path) if sharded else mx.EventCatalog.open(path)
    assert cat.sel(x=-90).pixel_idx.tolist() == [9]
    calls = []
    original = pq.ParquetFile.iter_batches

    def observed(self, *args, **kwargs):
        calls.append((kwargs["batch_size"], kwargs["columns"]))
        yield from original(self, *args, **kwargs)

    monkeypatch.setattr(pq.ParquetFile, "iter_batches", observed)
    assert sum(len(t) for t in cat.iter_chunks(2, columns=["duration"])) == 12
    assert calls and all(size <= 2 and cols == ["duration"] for size, cols in calls)
    calls.clear()
    frames = list(cat.iter_filtered(region={"lon": [0, 360]}, chunk_rows=2, columns=["duration"]))
    assert max(map(len, frames)) <= 2
    assert pd.concat(frames).index.tolist() == list(range(12))
    assert calls and all(size <= 2 and cols == ["pixel_idx", "duration"] for size, cols in calls)


@pytest.mark.parametrize("folder", ["model=CanESM", "event_type=both", "ordinary"])
def test_g03_single_parquet_file_has_no_hive_partition_columns(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, folder: str
) -> None:
    path = tmp_path / folder / "events.parquet"
    with mx.detect(_smoke_field(), baseline=mx.FixedThreshold(1.0), out=path):
        pass

    def fail_read_table(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("single-file Parquet reads must not call pq.read_table")

    monkeypatch.setattr(tabular.pq, "read_table", fail_read_table)
    with mx.open(path) as lazy, mx.open(path, events_in_memory=True) as eager:
        expected = eager.events.to_pandas()
        actual = lazy.events.to_pandas()
        assert actual.columns.tolist() == expected.columns.tolist()
        assert "model" not in actual.columns
        assert actual.equals(expected)
