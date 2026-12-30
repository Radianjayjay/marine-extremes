from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import xarray as xr

import marine_extremes as mx
from marine_extremes import runtime
from marine_extremes.io import common, tabular
from marine_extremes.io.sinks import FileResultSink
from marine_extremes.io.tabular import _CsvAdapter, _CsvEntriesWriter
from tests.output.tabular_samples import TH, field
from tests.support.synthetic import make_grid_da


def _options(**overrides: object) -> dict[str, object]:
    options: dict[str, object] = {
        "baseline": mx.FixedThreshold(threshold_high=19.0),
        "event": "high",
        "min_duration": 1,
        "max_gap": 0,
        "return_clim": False,
        "return_intensity_ts": True,
        "return_daily_category_ts": False,
    }
    options.update(overrides)
    return options


OPTIONS = dict(
    baseline=mx.FixedThreshold(0), return_clim=False, return_intensity_ts=True, return_daily_category_ts=False
)


def test_b7_csv_nan_coords_string_coords_and_shuffled(tmp_path: Path):
    da = make_grid_da(shape=(3, 2))
    # Make lat=0 completely land (NaN) -> CSV inferred lat coord has [NaN, 11.0, 12.0]
    da.values[:, 0, :] = np.nan
    csv_p = tmp_path / "events.csv"
    mx.detect(da, baseline=("2000-01-01", "2002-12-31"), out=csv_p)

    cat = mx.EventCatalog.open(csv_p)
    # Nearest to 11.0 must pick lat index 1 (NOT index 0 where coord is NaN)
    df_hit = cat.sel(lat=11.0, lon=120.0)
    assert len(df_hit) > 0
    assert (df_hit["lat_idx"] == 1).all()

    # Externally re-sort CSV by duration descending -> CSR offsets must still stay valid
    df_all = pd.read_csv(csv_p).sort_values("duration", ascending=False)
    shuffled_p = tmp_path / "shuffled.csv"
    df_all.to_csv(shuffled_p, index=False)
    cat_shuf = mx.EventCatalog.open(shuffled_p)
    df_cell = cat_shuf.isel(lat=2, lon=1)
    assert (df_cell["lat_idx"] == 2).all() and (df_cell["lon_idx"] == 1).all()

    # String spatial coordinate sel()
    dates = pd.date_range("2000-01-01", "2002-12-31", freq="D")
    s_data = np.full((dates.size, 2), 20.0)
    s_data[100:110, 1] = 26.0
    da_str = xr.DataArray(s_data, dims=("time", "station"), coords={"time": dates, "station": ["S1", "S2"]})
    r_str = mx.detect(da_str, baseline=mx.FixedThreshold(threshold_high=23.0, climatology=20.0))
    assert len(r_str.events.sel(station="S2")) == 1
    assert len(r_str.events.sel(station="S1")) == 0


def test_csv_string_coords_roundtrip_and_nullable_cells(tmp_path: Path) -> None:
    rng = np.random.default_rng(7)
    values = rng.normal(25.0, 1.0, size=(30, 2)).astype(np.float32)
    da = xr.DataArray(
        values,
        dims=("time", "station"),
        coords={
            "time": np.arange("2001-01-01", "2001-01-31", dtype="datetime64[D]"),
            "station": np.array(["001", "NA"]),
        },
        name="sst",
    )
    out = tmp_path / "stations.csv"
    with mx.detect(da, out=out, **_options(return_intensity_ts=False)) as direct:
        assert direct.events.to_pandas()["station"].tolist() == ["001", "NA"]
    with mx.open(out) as reopened:
        assert reopened.events.to_pandas()["station"].tolist() == ["001", "NA"]

    # Inject an empty numeric cell to ensure keep_default_na=False does not crash float parsing.
    import csv

    with out.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.reader(handle))
    col_idx = rows[0].index("int_mean")
    rows[1][col_idx] = ""
    with out.open("w", encoding="utf-8", newline="") as handle:
        csv.writer(handle).writerows(rows)

    with mx.open(out) as reopened_null:
        df = reopened_null.events.to_pandas()
        assert df["station"].tolist() == ["001", "NA"]
        assert np.isnan(df.loc[0, "int_mean"])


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


def test_g04_csv_adapter_optional_dtype_and_keep_default_na(tmp_path: Path) -> None:
    csv_path = tmp_path / "stations.csv"
    csv_path.write_text("station,event_type\nNA,high\nOC,low\n001,high\n", encoding="utf-8")

    table = tabular._CsvAdapter.read_events(
        csv_path,
        dtype={"station": str},
        keep_default_na=False,
    )
    assert table.column("station").to_pylist() == ["NA", "OC", "001"]

    _, catalog, _, _ = tabular._CsvAdapter().open(
        csv_path,
        events_in_memory=True,
        dtype={"station": str},
        keep_default_na=False,
    )
    assert catalog is not None


def test_parquet_releases_writer_offsets_before_reopen(tmp_path, grid, monkeypatch):
    close = FileResultSink.close
    sizes = []

    def record(sink):
        sizes.append(sink._offsets.size)
        close(sink)

    monkeypatch.setattr(FileResultSink, "close", record)
    with mx.detect(grid, out=tmp_path / "result.parquet", **OPTIONS) as result:
        assert sizes[0] == 0
        np.testing.assert_array_equal(result.events.grid_offsets, np.arange(13))


def test_csv_mixed_calendar_chunks(tmp_path):
    path = tmp_path / "events.csv"
    path.write_text("date_start,date_end\n2001-02-01,2001-02-02\n2001-02-29,2001-02-30\n")
    table = _CsvAdapter.read_events(path, mem_bytes=4096)
    assert table["date_start"].to_pylist() == ["2001-02-01", "2001-02-29"]
    assert table["date_end"].to_pylist() == ["2001-02-02", "2001-02-30"]


def test_entries_sort_hard_memory_limit(tmp_path, grid):
    with mx.detect(grid, **OPTIONS) as result:
        writer = _CsvEntriesWriter(
            tmp_path / "entries.csv", common.OutputSpec.from_result(result, "csv_entries")[0], mem_bytes=1
        )
        with pytest.raises(MemoryError, match="memory_limit"):
            writer.write_events_table(result.events.to_arrow())


def test_csv_round_trips_coord_escaped_dims(tmp_path, grid):
    da = grid.rename(lat="x", lon="coord_x")
    out = tmp_path / "e.csv"
    with mx.detect(da, out=out, out_format="csv", **OPTIONS):
        pass
    reopened = mx.open(out)
    assert reopened.events.spatial_dims == ("x", "coord_x")
    coords = reopened.events.spatial_coords
    assert coords["x"].tolist() == np.asarray(da.x.values).tolist()
    assert coords["coord_x"].tolist() == np.asarray(da.coord_x.values).tolist()


@pytest.mark.parametrize("bad_token", ["", "yes", "1.0"])
def test_csv_string_stations_and_invalid_boolean_token(tmp_path, grid, bad_token):
    stations = ["001", "NA", "10", "5"]
    out = tmp_path / "e.csv"
    with mx.detect(grid.assign_coords(lat=stations), out=out, out_format="csv", **OPTIONS):
        pass
    assert mx.open(out).events.spatial_coords["lat"].tolist() == stations

    with out.open(newline="") as fh:
        rows = list(csv.reader(fh))
    col = rows[0].index("truncated_start")
    assert rows[1][col] in ("True", "False", "true", "false", "1", "0")
    rows[1][col] = bad_token
    with out.open("w", newline="") as fh:
        csv.writer(fh).writerows(rows)
    with pytest.raises(ValueError, match="invalid boolean token"):
        mx.open(out)


def test_row_runs_and_iter_filtered_match_full_scan(tmp_path, grid):
    with mx.detect(grid, out=tmp_path / "e.parquet", **OPTIONS):
        pass
    cat = mx.open(tmp_path / "e.parquet").events
    n = cat.n_pixels
    masks = {
        "sparse": np.arange(n) % 3 == 0,
        "dense": np.arange(n) % 3 != 0,
        "single": np.arange(n) == n // 2,
        "empty": np.zeros(n, dtype=bool),
        "all": np.ones(n, dtype=bool),
        "random": np.random.default_rng(0).random(n) < 0.5,
    }
    for name, mask in masks.items():
        expected = np.zeros(int(cat.grid_offsets[-1]), dtype=bool)
        for pix in np.flatnonzero(mask):
            expected[cat.grid_offsets[pix] : cat.grid_offsets[pix + 1]] = True
        covered = np.zeros(expected.size, dtype=bool)
        for start, stop in cat._row_runs(mask):
            covered[start:stop] = True
        assert np.array_equal(covered, expected), name

    table = cat.to_arrow()
    pixels = table["pixel_idx"].to_numpy()
    for lat_limit in ([1, 2], [0, 0], [3, 3], [0, 3]):
        mask = (pixels // 3 >= lat_limit[0]) & (pixels // 3 <= lat_limit[1])
        frames = list(cat.iter_filtered(columns=["pixel_idx"], region={"lat": lat_limit}))
        got = pd.concat(frames)["pixel_idx"].to_numpy() if frames else np.array([], dtype=np.int64)
        assert np.array_equal(np.sort(got), np.sort(pixels[mask])), lat_limit


@pytest.mark.parametrize("dims", [("coord_pixel", "lon"), ("pixel", "coord_pixel"), ("x_idx", "x")])
def test_csv_collision_roundtrip(tmp_path, grid, dims):
    data = grid.rename(lat=dims[0], lon=dims[1])
    path = tmp_path / "events.csv"
    with mx.detect(data, out=path, **OPTIONS):
        pass
    with mx.open(path) as result:
        assert result.events.spatial_dims == dims
        for d in dims:
            np.testing.assert_array_equal(result.events.spatial_coords[d], data[d])


@pytest.mark.parametrize("dim", ["station", "station_idx", "pixel_idx", "duration"])
@pytest.mark.parametrize("labels", [["001", "002"], ["1e3", "2e3"], [" 1", "2 "], ["NA", "OC"]])
def test_csv_string_coordinates(tmp_path, dim, labels):
    da = xr.DataArray(
        np.ones((10, 2)), dims=("time", dim),
        coords={"time": pd.date_range("2001-01-01", periods=10), dim: labels},
    )
    path = tmp_path / "events.csv"
    with mx.detect(da, out=path, baseline=mx.FixedThreshold(0)) as direct, mx.open(path) as reopened:
        for result in (direct, reopened):
            cat = result.events
            assert cat.spatial_dims == (dim,)
            assert cat.spatial_coords[dim].tolist() == labels
            table = cat.to_arrow()
            assert table.column(cat.spatial_columns[dim][0]).to_pylist() == labels
            assert table.column("duration").to_pylist() == [10, 10]
            assert table.column("pixel_idx").to_pylist() == [0, 1]


def test_csv_chunks_and_memory_guard(tmp_path, monkeypatch):
    path = tmp_path / 'numeric.csv'
    path.write_text('station_idx,station,x_idx,x\n0,101,0,1\n1,102,1,002\n')
    original = pd.read_csv

    def bounded(*args, **kwargs):
        if kwargs.get('nrows') != 0:
            assert kwargs['chunksize'] > 0
            kwargs['chunksize'] = 1
        return original(*args, **kwargs)
    monkeypatch.setattr(pd, 'read_csv', bounded)
    table = _CsvAdapter.read_events(path)
    assert table.column('station').to_pylist() == ['101', '102']
    assert table.column('x').to_pylist() == ['1', '002']
    cat = mx.EventCatalog.open(path, dtype={'station': int}, keep_default_na=False)
    assert cat.spatial_coords['station'].tolist() == [101, 102]
    with pytest.raises(MemoryError, match='memory_limit'):
        _CsvAdapter.read_events(path, mem_bytes=1)
    monkeypatch.setattr(runtime, 'parse_memory_limit', lambda _: 100)
    with pytest.raises(MemoryError, match='memory_limit'):
        mx.open(path)


def test_csv_sparse_grid_budget(tmp_path):
    path = tmp_path / 'sparse.csv'
    path.write_text('x_idx,x\n100000000,1\n')
    with pytest.raises(MemoryError, match='spatial grid'):
        _CsvAdapter().open(path, events_in_memory=True, mem_bytes=65536)


def test_b15_public_mx_open_csv_dtype_override(tmp_path):
    t = xr.date_range('2001-01-01', periods=10, freq='D')
    da = xr.DataArray(np.full((10, 2), 2.0), dims=('time', 'station'), coords={'time': t, 'station': ['100', '200']}, name='sst')
    csv_path = tmp_path / 'stations.csv'
    pq_path = tmp_path / 'stations.parquet'
    with mx.detect(da, out=csv_path, baseline=mx.FixedThreshold(1.0)):
        pass
    with mx.detect(da, out=pq_path, baseline=mx.FixedThreshold(1.0)):
        pass
    with mx.open(csv_path, dtype={'station': str}, keep_default_na=False) as reopened:
        assert reopened.events.to_pandas()['station'].tolist() == ['100', '200']
    with pytest.raises(ValueError, match='CSV'):
        mx.open(pq_path, dtype={'station': str})
