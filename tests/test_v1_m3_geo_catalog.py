"""Stage M3.1 (G01 cyclic longitude, G02 reserved columns) and M4.2 (query pushdown) tests."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pytest
import xarray as xr

import marine_extremes as mx
from marine_extremes import geography
from marine_extremes.sharding import ShardSpec, merge_shards, shard_output_path

try:  # The MCP server is an optional extra.
    from marine_extremes import mcp_server
except Exception:  # pragma: no cover - optional dependency
    mcp_server = None

T = np.arange("2001-01-01", "2001-01-11", dtype="datetime64[D]")
TH = mx.FixedThreshold(1)
WRAP = {"lon": [170, -170]}
CF_LON_ATTRS = {"standard_name": "longitude", "units": "degrees_east", "axis": "X"}


def field(axis: str = "x", labels=(0, 1), values: float = 2.0) -> xr.DataArray:
    """Ten-day field that yields exactly one event per cell."""
    data = np.full((T.size, len(labels)), values, dtype=np.float64)
    return xr.DataArray(
        data, dims=("time", axis), coords={"time": T, axis: list(labels)}, name="sst"
    )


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


# ---------------------------------------------------------------------------
# G01: cyclic longitude semantics
# ---------------------------------------------------------------------------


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


def test_g01_cyclic_angle_distance():
    dist = geography.cyclic_angle_distance([0.0, 90.0, 180.0, 270.0], -90.0)
    np.testing.assert_allclose(dist, [90.0, 180.0, 90.0, 0.0])


def test_g01_role_detection():
    assert geography.coord_role("x", {"standard_name": "longitude"})["role"] == "longitude"
    assert geography.coord_role("x", {"axis": "X", "units": "degrees_east"})["role"] == "longitude"
    assert geography.coord_role("xt_ocean")["role"] == "longitude"
    assert geography.coord_role("nav_lon")["role"] == "longitude"
    assert "role" not in geography.coord_role("x", {"units": "m"})
    assert not geography.role_is_longitude(geography.coord_role("x", {"units": "m"}))
    assert geography.role_is_longitude(geography.coord_role("lon"))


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


def test_g01_projected_x_is_never_wrapped():
    """Without CF longitude metadata a projected ``x`` axis keeps plain interval semantics."""
    x = field("x", (-179.0, -170.0, 0.0, 170.0, 179.0))
    x.x.attrs.update(units="m", standard_name="projection_x_coordinate")
    with mx.detect(x, baseline=TH) as res:
        events = res.events
        assert not events.is_longitude_dim("x")
        np.testing.assert_array_equal(events.count_map(region={"x": [0.0, 179.0]}), [0, 0, 1, 1, 1])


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


# ---------------------------------------------------------------------------
# G02: reserved event column protection
# ---------------------------------------------------------------------------

EXPECTED_MAPPING = {
    "pixel": ("pixel", "coord_pixel_idx"),
    "event_type": ("coord_event_type", "event_type_idx"),
    "lon": ("lon", "lon_idx"),
}


@pytest.mark.parametrize("axis", ["pixel", "event_type", "lon"])
@pytest.mark.parametrize("fmt", ["memory", "parquet", "nc", "zarr"])
def test_g02_reserved_columns(tmp_path, axis, fmt):
    x = field(axis, [7, 8]).expand_dims(depth=[0, 10], axis=1)
    coord_col, idx_col = EXPECTED_MAPPING[axis]

    def check(events):
        df = events.to_pandas()
        assert df.pixel_idx.tolist() == [0, 1, 2, 3]  # canonical global flat pixel index
        assert df.event_type.tolist() == ["high"] * 4  # canonical event direction
        assert events.spatial_columns[axis] == (coord_col, idx_col)
        assert events.spatial_columns["depth"] == ("depth", "depth_idx")
        assert coord_col in df.columns and idx_col in df.columns
        np.testing.assert_array_equal(np.asarray(events.count_map()).ravel(), [1, 1, 1, 1])
        got = events.sel(depth=0, **{axis: 7})
        assert len(got) == 1
        assert got[coord_col].tolist() == [7]
        assert got.event_type.tolist() == ["high"]
        other = events.sel(depth=10, **{axis: 8})
        assert other[coord_col].tolist() == [8]
        assert len(events.to_entries()) == 4

    with_catalog(x, fmt, tmp_path, check)


def test_g02_sharded_and_merged_catalogs(tmp_path):
    x = field("pixel", [7, 8]).expand_dims(depth=[0, 10], axis=1)
    base = tmp_path / "sharded.parquet"
    shards = []
    for i in range(2):
        with mx.detect(x, baseline=TH, out=base, shard=f"{i}/2"):
            pass
        shards.append(shard_output_path(base, ShardSpec(i, 2)))
    merged_path = tmp_path / "merged.parquet"
    merge_shards(shards, merged_path)

    for events in (mx.EventCatalog.open(merged_path), mx.open_shards(shards)):
        df = events.to_pandas()
        assert df.pixel_idx.tolist() == [0, 1, 2, 3]
        assert df.event_type.tolist() == ["high"] * 4
        assert events.spatial_columns["pixel"] == ("pixel", "coord_pixel_idx")
        np.testing.assert_array_equal(np.asarray(events.count_map()).ravel(), [1, 1, 1, 1])


def test_g02_empty_catalog_keeps_canonical_columns():
    x = field("pixel", [7, 8], values=np.nan).expand_dims(depth=[0, 10], axis=1)
    with mx.detect(x, baseline=TH) as res:
        events = res.events
        df = events.to_pandas()
        assert len(df) == 0
        assert "pixel_idx" in df.columns and "event_type" in df.columns
        assert df.pixel_idx.dtype == np.int64
        assert "category" in str(df.event_type.dtype)
        assert events.spatial_columns["pixel"] == ("pixel", "coord_pixel_idx")
        np.testing.assert_array_equal(np.asarray(events.count_map()).ravel(), [0, 0, 0, 0])
        assert sum(len(frame) for frame in events.iter_filtered()) == 0


# ---------------------------------------------------------------------------
# M4.2: large-catalog query pushdown
# ---------------------------------------------------------------------------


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


@pytest.mark.parametrize("dim", ["pixel", "event_type", "duration"])
def test_g02_csv_reopen_and_entries_preserve_reserved_columns(tmp_path, dim):
    da = field(dim, [10.0, 20.0])
    csv_path = tmp_path / f"{dim}.csv"
    with mx.detect(da, out=csv_path, baseline=TH) as res:
        entries = res.events.to_entries()
        assert entries["event_type"].tolist() == ["high", "high"]
        assert entries["duration"].tolist() == [10, 10]
        if dim in ("event_type", "duration"):
            assert f"coord_{dim}" in entries.columns
            assert entries[f"coord_{dim}"].tolist() == [10.0, 20.0]

    with mx.open(csv_path) as reopened:
        assert reopened.events.spatial_dims == (dim,)
        np.testing.assert_array_equal(reopened.events.spatial_coords[dim], [10.0, 20.0])
        df = reopened.events.to_pandas()
        assert df["event_type"].astype(str).tolist() == ["high", "high"]
        assert df["duration"].tolist() == [10, 10]

    # Zero-row CSV still preserves spatial_dims from its header.
    empty_csv = tmp_path / f"{dim}_empty.csv"
    with mx.detect(da, out=empty_csv, baseline=mx.FixedThreshold(100.0)):
        pass
    with mx.open(empty_csv) as empty_reopened:
        assert empty_reopened.events.spatial_dims == (dim,)
        assert len(empty_reopened.events) == 0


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


def test_m42_shard_store_iter_chunks_protocol_and_spawn_env_refcount(tmp_path):
    import os
    from concurrent.futures import ThreadPoolExecutor

    from marine_extremes.streaming import _single_thread_spawn_env

    da = field("lat", [0.0, 1.0, 2.0, 3.0])
    out = tmp_path / "sharded.parquet"
    for i in range(2):
        with mx.detect(da, out=out, shard=(i, 2), baseline=TH):
            pass
    cat = mx.open_shards(sorted(tmp_path.glob("sharded.shard_*.parquet")))
    chunks = list(cat._store.iter_chunks(2, chunk_rows=1, columns=["duration"]))
    assert sum(c.num_rows for c in chunks) == 2
    assert all(c.column_names == ["duration"] for c in chunks)

    # Concurrent _single_thread_spawn_env must restore original env without clobbering.
    orig = os.environ.get("OPENBLAS_NUM_THREADS")
    os.environ["OPENBLAS_NUM_THREADS"] = "7"
    try:
        def enter_and_check(_: int) -> str:
            with _single_thread_spawn_env():
                return os.environ["OPENBLAS_NUM_THREADS"]

        with ThreadPoolExecutor(max_workers=4) as ex:
            seen = list(ex.map(enter_and_check, range(8)))
        assert seen == ["1"] * 8
        assert os.environ["OPENBLAS_NUM_THREADS"] == "7"
    finally:
        if orig is None:
            os.environ.pop("OPENBLAS_NUM_THREADS", None)
        else:
            os.environ["OPENBLAS_NUM_THREADS"] = orig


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


@pytest.mark.parametrize("fmt", ["nc", "parquet", "zarr"])
@pytest.mark.parametrize("dim", ["duration", "grid_offsets"])
def test_backend_names_and_mapped_selector(tmp_path, fmt, dim):
    def check(events):
        assert events.sel(**{f"coord_{dim}": 7}).pixel_idx.tolist() == [0]
        with pytest.raises(KeyError, match="Duplicate"):
            events.sel(**{dim: 7, f"coord_{dim}": 8})

    with_catalog(field(dim, [7, 8]), fmt, tmp_path, check)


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


@pytest.mark.parametrize("fmt", ["nc", "parquet"])
def test_events_group_name_collision(tmp_path, fmt):
    path = tmp_path / f"collision.{fmt}"
    with mx.detect(field("events", [1, 2]), out=path, baseline=TH):
        pass
    with mx.open(path) as result:
        assert result.events.sel(coord_events=2).pixel_idx.tolist() == [1]


def test_mapped_selector_ambiguity():
    da = field("duration", [1, 2]).expand_dims(coord_duration=[3, 4], axis=2)
    with mx.detect(da, baseline=TH) as result, pytest.raises(ValueError, match="Ambiguous"):
        result.events.sel(coord_duration=1)
