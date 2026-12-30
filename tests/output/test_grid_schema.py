from __future__ import annotations

import dataclasses
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import xarray as xr

import marine_extremes as mx
from tests.support.grid_outputs import _make_io_grid
from tests.support.synthetic import make_grid_da


def _grid():
    return xr.DataArray(
        np.full((10, 2, 2), 2.), dims=("time", "j", "i"), name="sst",
        coords={"time": xr.date_range("2001", periods=10), "j": [0, 1], "i": [1, 2],
                "nav_lat": (("j", "i"), [[13., 13.], [14., 14.]]),
                "nav_lon": (("j", "i"), [[-170., 120.], [-170., 120.]])},
    )


TH = mx.FixedThreshold(1)


T = np.arange("2001-01-01", "2001-01-11", dtype="datetime64[D]")


def field(axis: str = "x", labels=(0, 1), values: float = 2.0) -> xr.DataArray:
    """Ten-day field that yields exactly one event per cell."""
    data = np.full((T.size, len(labels)), values, dtype=np.float64)
    return xr.DataArray(
        data, dims=("time", axis), coords={"time": T, axis: list(labels)}, name="sst"
    )


OPTIONS = dict(
    baseline=mx.FixedThreshold(0), return_clim=False, return_intensity_ts=True, return_daily_category_ts=False
)


CLIM_OPTIONS = {**OPTIONS, "baseline": mx.FixedBaseline(), "return_clim": True}


def test_b9_npz_forbids_pickle_and_roundtrips_strings(tmp_path: Path):
    # Craft an NPZ containing a pickled object array
    evil_p = tmp_path / "evil.npz"
    np.savez(evil_p, marine_extremes_meta_json=np.array([{"evil": 1}], dtype=object))
    with pytest.raises(ValueError, match="Object arrays cannot be loaded when allow_pickle=False"):
        mx.open(evil_p)

    dates = pd.date_range("2000-01-01", "2001-12-31", freq="D")
    vals = np.full((dates.size, 2), 20.0)
    vals[60:70, 0] = 26.0
    da = xr.DataArray(vals, dims=("time", "station"), coords={"time": dates, "station": np.array(["ST_A", "ST_B"], dtype=object)})
    ok_p = tmp_path / "safe.npz"
    mx.detect(da, baseline=mx.FixedThreshold(threshold_high=23.0, climatology=20.0), out=ok_p)
    r = mx.open(ok_p)
    assert len(r.events.sel(station="ST_A")) == 1


def test_r2_string_coords_with_events_no_sigsegv_zarr_csv_and_none_slot(tmp_path: Path):
    dates = pd.date_range("2000-01-01", "2001-12-31", freq="D")
    vals = np.full((dates.size, 2), 20.0)
    vals[60:72, 0] = 26.0  # only S1 has an event; S2 has 0 events
    da = xr.DataArray(vals, dims=("time", "station"), coords={"time": dates, "station": ["S1", "S2"]})

    # All formats with events > 0 + string coords: NetCDF (no SIGSEGV!), Zarr (no StringDType crash!), CSV (keeps S2!)
    for ext in (".nc", ".zarr", ".npz", ".parquet", ".feather", ".csv"):
        p = tmp_path / f"str_events{ext}"
        with mx.detect(da, baseline=mx.FixedThreshold(threshold_high=23.0, climatology=20.0), out=p) as r:
            assert len(r.events) == 1
            for _ in range(5):
                df1 = r.events.sel(station="S1")
                df2 = r.events.sel(station="S2")
                df_all = r.events.to_pandas()
                assert len(df1) == 1 and str(df1["station"].iloc[0]) == "S1"
                assert len(df2) == 0
                assert len(df_all) == 1

    # Zero-event Zarr & CSV: isel/to_pandas & CSV->MAT export must not crash
    da0 = xr.DataArray(np.full((dates.size, 2), 20.0), dims=("time", "station"), coords={"time": dates, "station": ["S1", "S2"]})
    z0 = tmp_path / "zero_str_read.zarr"
    with mx.detect(da0, baseline=mx.FixedThreshold(threshold_high=25.0, climatology=20.0), out=z0) as rz0:
        assert len(rz0.events.isel(station=0)) == 0
        assert len(rz0.events.to_pandas()) == 0

    c0 = tmp_path / "zero_ev.csv"
    mx.detect(make_grid_da() * 0.0 + 20.0, baseline=mx.FixedThreshold(threshold_high=25.0, climatology=20.0), out=c0)
    r_c0 = mx.open(c0)
    r_c0.events.to_mat(tmp_path / "zero_from_csv.mat")

    # CSV unpopulated string slot must NOT match sel(station="None")
    vals2 = np.full((dates.size, 2), 20.0)
    vals2[60:70, 1] = 26.0  # slot 0 has no events -> None in reopened CSV
    da2 = xr.DataArray(vals2, dims=("time", "station"), coords={"time": dates, "station": ["S0", "S1"]})
    c2 = tmp_path / "gap_str.csv"
    mx.detect(da2, baseline=mx.FixedThreshold(threshold_high=23.0, climatology=20.0), out=c2)
    cat_c2 = mx.EventCatalog.open(c2)
    with pytest.raises(KeyError):
        cat_c2.sel(station="None")


def test_code_review_012_fixes_zarr_5digit_iso_chunks_and_cf_time_da(tmp_path: Path) -> None:
    from marine_extremes.calendar import _parse_iso_strings_to_dt64, parse_csv_date_series
    from marine_extremes.catalog import DiskEventStore, MemoryEventStore

    # 1. FixedBaseline and DetrendedBaseline support clim_dtype="float32"
    dates = pd.date_range("2000-01-01", "2001-12-31", freq="D")
    rng = np.random.default_rng(19)
    arr = (20.0 + rng.normal(0.0, 0.5, (dates.size, 2, 2))).astype(np.float32)
    arr[20:30] += 5.0
    da = xr.DataArray(arr, dims=("time", "lat", "lon"), coords={"time": dates, "lat": [0.0, 1.0], "lon": [0.0, 1.0]}, name="sst")
    r_fix32 = mx.detect(da, baseline=mx.FixedBaseline(), clim_dtype="float32")
    r_det32 = mx.detect(da, baseline=mx.DetrendedBaseline("linear"), clim_dtype="float32")
    assert r_fix32.clim is not None and r_fix32.clim.dtype == np.dtype(np.float32)
    assert r_det32.clim is not None and r_det32.clim.dtype == np.dtype(np.float32)

    # 2. 5-digit ISO strings preserve time-of-day and timezone offsets (roll over to next UTC day)
    parsed_utc = _parse_iso_strings_to_dt64(["10000-01-01T23:00:00-05:00", "10000-01-02T23:00:00-05:00"])
    assert str(parsed_utc[0]) == "10000-01-02T04:00:00"
    assert str(parsed_utc[1]) == "10000-01-03T04:00:00"
    vals_y10k = np.full(40, 20.0)
    vals_y10k[5:12] = 28.0
    with pytest.raises(ValueError, match="unique calendar dates"):
        mx.detect(vals_y10k[:2], time=["10000-01-01T00:00:00", "10000-01-01T12:00:00"], baseline=mx.FixedThreshold(threshold_high=25.0))

    # 3. Year >= 10000 Zarr round-trip and CSV reopen preserve expected dtypes
    t_10k = pd.Series(parse_csv_date_series(pd.Series(["10000-01-01", "10000-01-02"]))).to_numpy()
    assert t_10k.dtype == np.dtype("datetime64[s]")
    dates_10k = np.array([np.datetime64("10000-01-01", "s") + np.timedelta64(i, "D") for i in range(40)])
    zarr_p = tmp_path / "year10000.zarr"
    csv_p = tmp_path / "year10000.csv"
    with mx.detect(vals_y10k, time=dates_10k, baseline=mx.FixedThreshold(threshold_high=25.0, climatology=20.0), out=zarr_p) as rz:
        assert len(rz.events) == 1
        assert str(rz.events.to_pandas()["date_start"].iloc[0]).startswith("10000-01-06")
    with mx.open(zarr_p) as rz2:
        assert len(rz2.events) == 1
        assert rz2.intensity_ts is not None
    with mx.detect(vals_y10k, time=dates_10k, baseline=mx.FixedThreshold(threshold_high=25.0, climatology=20.0), out=csv_p) as rc:
        assert rc.events.to_pandas()["date_start"].dtype == np.dtype("datetime64[s]")
    with mx.open(csv_p) as rc2:
        assert rc2.events.to_pandas()["date_start"].dtype == np.dtype("datetime64[s]")

    # 4. MemoryEventStore.iter_chunks respects chunk_rows and both stores validate chunk_rows >= 1
    assert len(list(r_fix32.events.iter_chunks(chunk_rows=2))) >= 2
    with pytest.raises(ValueError, match="chunk_rows"):
        list(r_fix32.events.iter_chunks(chunk_rows=0))
    mem_store = MemoryEventStore(r_fix32.events._store.to_arrow())
    assert len(list(mem_store.iter_chunks(len(r_fix32.events), chunk_rows=1))) == max(1, len(r_fix32.events))
    disk_store = DiskEventStore(zarr_p, slice_fn=lambda s, e: mem_store.slice_rows(s, e), read_all_fn=lambda: mem_store.to_arrow())
    with pytest.raises(ValueError, match="chunk_rows"):
        list(disk_store.iter_chunks(len(r_fix32.events), chunk_rows=0))

    # 5. Raw ndarray + CF numeric DataArray time= preserves units/calendar attrs
    cf_time_da = xr.DataArray(
        np.arange(40, dtype=np.float64),
        dims=("time",),
        attrs={"units": "days since 2000-01-01 00:00:00", "calendar": "noleap"},
    )
    r_cf_np = mx.detect(vals_y10k, time=cf_time_da, baseline=mx.FixedThreshold(threshold_high=25.0, climatology=20.0))
    assert r_cf_np.metadata["calendar"] == "noleap"
    assert len(r_cf_np.events) == 1


def test_event_catalog_filter_and_iter_filtered_stream_in_source_order(monkeypatch: pytest.MonkeyPatch):
    from marine_extremes.catalog import EventCatalog

    catalog = mx.detect(_make_io_grid(n_years=3, lat=2, lon=2), event="both").events
    source = catalog.to_pandas()
    expected_filter = source[(source["event_type"] == "high") & (source["duration"] >= 5)].reset_index(drop=True)
    expected_iter = source[source["duration"] >= 5].reset_index(drop=True)

    def _unexpected(*args: object, **kwargs: object) -> object:
        raise AssertionError("streaming catalog filtering must not load or traverse the full catalog")

    monkeypatch.setattr(EventCatalog, "to_pandas", _unexpected)
    filtered = catalog.filter(event_type="mhw", min_duration=5)
    pd.testing.assert_frame_equal(filtered.reset_index(drop=True), expected_filter)

    chunks = list(catalog.iter_filtered(min_duration=5, chunk_rows=2))
    assert chunks and all(isinstance(chunk, pd.DataFrame) for chunk in chunks)
    pd.testing.assert_frame_equal(pd.concat(chunks, ignore_index=True), expected_iter)


@pytest.mark.parametrize("squeeze", [True, "depth"])
def test_squeezed_alias_and_broadcast(tmp_path, squeeze):
    data = _grid().expand_dims(depth=[0.], axis=1)
    data.depth.attrs["units"] = "m"
    other = data.rename(depth="zlev")
    static = data.isel(time=0, depth=0, drop=True) > 0
    with mx.detect(data, mask=static, baseline=mx.FixedBaseline(clim_data=other), squeeze_singleton=squeeze):
        pass
    with (mx.detect(data, mask=static, baseline=mx.FixedThreshold(1)) as labeled,
          mx.detect(data, mask=static.values, baseline=mx.FixedThreshold(1)) as positional):
        assert labeled.events.to_pandas().equals(positional.events.to_pandas())
    wrong = other.assign_coords(zlev=[100.])
    unit_conflict = other.copy(deep=True)
    unit_conflict.zlev.attrs["units"] = "km"
    opts = dict(squeeze_singleton=squeeze, shard=(0, 2))
    with pytest.raises(ValueError, match="coordinate 'depth'"):
        mx.detect(data, mask=wrong > 0, **opts)
    with pytest.raises(ValueError, match="units"):
        mx.detect(data, baseline=mx.FixedBaseline(clim_data=unit_conflict), **opts)
    ds = mx.compute_climatology(wrong, squeeze_singleton=True)
    with pytest.raises(ValueError, match="coordinate 'depth'"):
        mx.compute_climatology(data, baseline=mx.FixedBaseline(clim_data=wrong), **opts)
    path = tmp_path / "side.nc"
    with mx.detect(wrong, squeeze_singleton=True, clim_out=path):
        pass
    with xr.open_dataset(path) as side, pytest.raises(ValueError, match="coordinate 'depth'"):
        mx.detect(data, baseline=mx.ExternalClimatology.from_dataset(side), **opts)
    with mx.open_spool(wrong, squeeze_singleton=True, spool_dir=tmp_path, shard=(0, 2)) as spool:
        for base in (mx.FixedBaseline(clim_data=spool), mx.FixedBaseline(clim_data=wrong),
                     mx.FixedThreshold(wrong.isel(time=0, drop=True)), mx.ExternalClimatology.from_dataset(ds)):
            with pytest.raises(ValueError, match="coordinate 'depth'"):
                mx.detect(data, baseline=base, **opts)


@pytest.mark.parametrize("fmt", ["nc", "parquet"])
def test_events_group_name_collision(tmp_path, fmt):
    path = tmp_path / f"collision.{fmt}"
    with mx.detect(field("events", [1, 2]), out=path, baseline=TH):
        pass
    with mx.open(path) as result:
        assert result.events.sel(coord_events=2).pixel_idx.tolist() == [1]


@pytest.mark.parametrize(
    ("rename", "options"),
    [
        ({"lat": "doy"}, CLIM_OPTIONS),
        ({"lat": "year"}, {**CLIM_OPTIONS, "baseline": mx.MovingBaseline(window_years=2, center=True, boundary="clamp")}),
        ({"lat": "clim"}, CLIM_OPTIONS),
        ({"lat": "intensity_ts"}, OPTIONS),
    ],
)
def test_colliding_spatial_dim_rejected_upfront(grid, rename, options):
    with pytest.raises(ValueError, match="collide with output variable or dimension names"):
        mx.detect(grid.rename(**rename), **options)


def test_to_dataset_rejects_colliding_spatial_dim(grid):
    with mx.detect(grid, **CLIM_OPTIONS) as result:
        colliding = dataclasses.replace(result, intensity_ts=result.intensity_ts.rename(lat="clim"))
        with pytest.raises(ValueError, match="collide with output variable names"):
            colliding.to_dataset()


@pytest.mark.parametrize("fmt", ["mat_detectc", "feather"])
def test_reserved_spatial_dim_reopens(tmp_path, grid, fmt):
    renamed = grid.rename(lon="pixel")
    out = tmp_path / ("events.mat" if fmt == "mat_detectc" else "events.feather")
    with mx.detect(renamed, out=out, out_format=fmt, **OPTIONS):
        pass
    reopened = mx.open(out)
    assert reopened.events.spatial_dims == ("lat", "pixel")
    assert set(reopened.events.spatial_coords["pixel"].tolist()) <= set(np.asarray(renamed["pixel"].values).tolist())


def test_netcdf_event_table_keeps_reserved_long_string_coords(tmp_path, grid):
    lat_vals = [f"station-{i}-" + "é" * 130 for i in range(4)]  # > 256 UTF-8 bytes each
    da = grid.assign_coords(lat=np.array(lat_vals)).rename(lat="event_type", lon="coord_event_type")
    out = tmp_path / "e.nc"
    with mx.detect(da, out=out, **OPTIONS):
        pass
    reopened = mx.open(out)
    assert reopened.events.spatial_dims == ("event_type", "coord_event_type")
    assert reopened.events.spatial_coords["event_type"].tolist() == lat_vals
    ev_col = reopened.events.spatial_columns["event_type"][0]
    ce_col = reopened.events.spatial_columns["coord_event_type"][0]
    assert ev_col != ce_col and ce_col == "coord_event_type"
    table = reopened.events.to_arrow()  # the /events string columns are sized per event-table column name
    assert set(table[ev_col].to_pylist()) == set(lat_vals)
    assert set(table[ce_col].to_pylist()) == set(np.asarray(da.coord_event_type.values).tolist())
