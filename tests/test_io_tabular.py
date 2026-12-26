"""Tests for tabular outputs (.parquet, .feather, .csv), Parquet metadata, and O(1) summary footer."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import xarray as xr

import marine_extremes as mx
from conftest import make_grid as _make_grid
from conftest import make_grid_da as _make_grid_da
from conftest import make_sst_sic_grid as _make_sst_sic_grid


@pytest.mark.parametrize(
    ("offsets", "spatial_shape", "n_rows", "match"),
    [
        (np.array([1, 0]), (1,), 0, "start at 0"),
        (np.array([0, 2]), (1,), 1, "event count"),
        (np.array([0, -1]), (1,), 0, "non-negative"),
        (np.array([0, 1, 0]), (2,), 1, "non-decreasing"),
        (np.array([0, 0, 1]), (1,), 1, "length"),
        (np.array([0.0, 1.0]), (1,), 1, "integers"),
        (np.array([[0, 1]]), (1,), 1, "1D"),
    ],
)
def test_event_catalog_rejects_invalid_csr_offsets(offsets, spatial_shape, n_rows, match):
    table = pa.table({"value": np.arange(n_rows)})
    with pytest.raises(ValueError, match=match):
        mx.EventCatalog(
            table,
            offsets,
            spatial_dims=("x",),
            spatial_shape=spatial_shape,
            spatial_coords={"x": np.arange(spatial_shape[0])},
        )


def test_event_catalog_disk_csr_count_uses_bounded_probe():
    from marine_extremes.catalog import DiskEventStore

    table = pa.table({"value": [1]})
    store = DiskEventStore(
        Path("unused.parquet"),
        slice_fn=lambda start, stop: table.slice(start, stop - start),
        read_all_fn=lambda: pytest.fail("CSR validation must not load the full disk table"),
    )
    kwargs = dict(
        spatial_dims=("x",),
        spatial_shape=(1,),
        spatial_coords={"x": np.array([0])},
        store=store,
    )
    catalog = mx.EventCatalog(None, np.array([0, 1]), **kwargs)
    assert len(catalog) == 1
    with pytest.raises(ValueError, match="event row count"):
        mx.EventCatalog(None, np.array([0, 2]), **kwargs)


def test_b7_csv_nan_coords_string_coords_and_shuffled(tmp_path: Path):
    da = _make_grid_da(shape=(3, 2))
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


def test_zarr_json_attrs_parquet_optimization_and_events_dtype(tmp_path: Path, monkeypatch) -> None:
    """Verify Zarr JSON dict attrs, Parquet BYTE_STREAM_SPLIT/row-group coalescing, and events_dtype='float32'."""
    import json

    import pyarrow as pa
    import pyarrow.parquet as pq
    import zarr

    sst_da, _ = _make_sst_sic_grid(start="2001-01-01", end="2004-12-31", n_lat=6, n_lon=4, seed=41)

    # 1. Zarr writer serializes dict attrs (timing_breakdown) as valid JSON
    z_out = tmp_path / "json_attrs.zarr"
    with mx.detect(sst_da, event="both", out=z_out):
        pass
    grp = zarr.open_group(str(z_out), mode="r")
    tb = json.loads(grp.attrs["timing_breakdown"])
    assert isinstance(tb, dict) and "n_tiles" in tb

    # 2. Parquet coalesces multiple small tiles into a single row group + uses BYTE_STREAM_SPLIT on floats
    monkeypatch.setattr("marine_extremes.api.estimate_max_tile_pixels", lambda *a, **k: 4)
    pq_f64 = tmp_path / "ev_f64.parquet"
    pq_f32 = tmp_path / "ev_f32.parquet"
    with mx.detect(sst_da, event="both", out=pq_f64, events_dtype="float64") as r64:
        df64 = r64.events.to_pandas()
        assert r64.metadata["events_dtype"] == "float64"
    with mx.detect(sst_da, event="both", out=pq_f32, events_dtype="float32") as r32:
        df32 = r32.events.to_pandas()
        assert r32.metadata["events_dtype"] == "float32"
    monkeypatch.undo()

    pf64 = pq.ParquetFile(pq_f64)
    pf32 = pq.ParquetFile(pq_f32)
    assert pf64.num_row_groups == 1
    assert pf32.num_row_groups == 1
    assert pf32.schema_arrow.field("int_max").type == pa.float32()
    assert pf64.schema_arrow.field("int_max").type == pa.float64()
    int_col_idx = pf32.schema_arrow.get_field_index("int_max")
    assert "BYTE_STREAM_SPLIT" in pf32.metadata.row_group(0).column(int_col_idx).encodings
    assert len(df32) == len(df64) and len(df32) > 0
    np.testing.assert_allclose(df32["int_max"].to_numpy(), df64["int_max"].to_numpy(), rtol=1e-6, atol=1e-6)

    # 3. Zero-event Parquet still respects events_dtype='float32'
    all_nan = xr.full_like(sst_da, np.nan)
    pq_empty = tmp_path / "empty_f32.parquet"
    with mx.detect(all_nan, event="high", out=pq_empty, events_dtype="float32"):
        pass
    assert pq.ParquetFile(pq_empty).schema_arrow.field("int_max").type == pa.float32()


@pytest.mark.parametrize("events_dtype", ["float32", "float64"])
def test_online_and_parquet_cached_summary_matches_column_scan(tmp_path: Path, events_dtype: str) -> None:
    da = _make_grid(n_years=5)
    pq_path = tmp_path / f"events_{events_dtype}.parquet"
    with mx.detect(
        da,
        event="both",
        baseline=mx.FixedBaseline(start="2001-01-01", end="2003-12-31"),
        compat="m_mhw",
        events_dtype=events_dtype,
        out=pq_path,
    ) as res:
        assert res.events is not None
        assert res.events._cached_summary is not None
        sum_online = res.events.summary()
        assert sum_online["n_events"] > 0
        assert res.summary()["n_events"] == sum_online["n_events"]

    pf = pq.ParquetFile(pq_path)
    assert b"marine_extremes_summary" in (pf.metadata.metadata or {})

    with mx.DetectResult.open(pq_path) as reopened:
        assert reopened.events is not None
        assert reopened.events._cached_summary is not None
        sum_cached = reopened.events.summary()
        assert sum_cached == sum_online

        # Force legacy column-projected PyArrow fallback scan and verify exact parity.
        reopened.events._cached_summary = None
        sum_scanned = reopened.events.summary(chunk_rows=17)
        assert sum_scanned == sum_online

    # Empty catalog case (all-NaN input) also caches and matches identically.
    da_empty = xr.full_like(da, np.nan)
    pq_empty = tmp_path / f"empty_{events_dtype}.parquet"
    with mx.detect(da_empty, event="both", events_dtype=events_dtype, out=pq_empty) as res_e:
        assert res_e.events is not None
        s_e = res_e.events.summary()
        assert s_e["n_events"] == 0
        assert s_e["duration"] == {"min": None, "mean": None, "max": None}
        assert s_e["max_abs_intensity"] is None
    with mx.DetectResult.open(pq_empty) as re_e:
        assert re_e.events is not None
        re_e.events._cached_summary = None
        assert re_e.events.summary() == s_e


def test_cftime_summary_corrupted_footer_and_save_persists_summary(tmp_path: Path) -> None:
    import cftime

    rng = np.random.default_rng(11)
    dates = [cftime.Datetime360Day(y, m, d) for y in range(2001, 2005) for m in range(1, 13) for d in range(1, 31)]
    n_t = len(dates)
    vals = (15.0 + rng.normal(0.0, 1.0, (n_t, 2, 2))).astype(np.float32)
    vals[100:115, 0, 1] += 5.5
    vals[420:435, 1, 0] -= 5.5
    da = xr.DataArray(
        vals,
        dims=("time", "lat", "lon"),
        coords={"time": dates, "lat": [0.0, 1.0], "lon": [10.0, 11.0]},
        name="sst",
    )

    # 1. Detect in memory, save to Parquet -> marine_extremes_summary is persisted.
    pq_saved = tmp_path / "cftime_saved.parquet"
    with mx.detect(da, event="both", calendar="360_day") as res:
        sum_mem = res.events.summary()
        assert sum_mem["n_events"] > 0
        # Also test saving when _cached_summary was cleared (accumulates during streaming save).
        res.events._cached_summary = None
        res.save(pq_saved)

    pf = pq.ParquetFile(pq_saved)
    assert b"marine_extremes_summary" in (pf.metadata.metadata or {})
    with mx.DetectResult.open(pq_saved) as re_ok:
        assert re_ok.events is not None
        assert re_ok.events._cached_summary is not None
        assert re_ok.events.summary() == sum_mem
        # Fallback cftime Arrow column scan matches identically.
        re_ok.events._cached_summary = None
        assert re_ok.events.summary(chunk_rows=3) == sum_mem
        with pytest.raises(ValueError, match="chunk_rows must be >= 1"):
            re_ok.events.summary(chunk_rows=0)
        with pytest.raises(ValueError, match="chunk_rows must be >= 1"):
            re_ok.events._cached_summary = None
            re_ok.events.summary(chunk_rows=0)
        # Same-target save preserves marine_extremes_summary cleanly.
        re_ok.save(pq_saved)

    with mx.DetectResult.open(pq_saved) as re_same:
        assert re_same.events is not None
        assert re_same.events._cached_summary is not None
        assert re_same.events.summary() == sum_mem

    # Empty catalog saved via EventCatalog.save() also persists valid marine_extremes_summary.
    pq_empty_saved = tmp_path / "empty_saved.parquet"
    with mx.detect(xr.full_like(da, np.nan), event="both", calendar="360_day") as res_empty:
        res_empty.save(pq_empty_saved)
    with mx.DetectResult.open(pq_empty_saved) as re_empty:
        assert re_empty.events is not None
        assert re_empty.events._cached_summary is not None
        assert re_empty.events.summary()["n_events"] == 0

    # 2. Corrupted footers (bool n_events OR non-dict by_event_type) are rejected and fall back cleanly.
    tbl = pq.read_table(pq_saved)
    for idx, bad_payload in enumerate(
        (
            b'{"n_events": true}',
            (
                f'{{"n_events": {tbl.num_rows}, "spatial_dims": ["lat", "lon"], "spatial_shape": [2, 2], '
                f'"spatial_counts": {{"n_pixels": 4, "pixels_with_events": 1, "max_events_per_pixel": 1, "mean_events_per_pixel": 0.25}}, '
                f'"by_event_type": ["not", "a", "dict"], "by_category_max": {{}}, "by_start_year": {{}}, '
                f'"duration": {{"min": 5, "mean": 5.0, "max": 5}}, "max_abs_intensity": 1.0}}'
            ).encode(),
        )
    ):
        pq_bad = tmp_path / f"bad_summary_{idx}.parquet"
        meta = dict(pf.metadata.metadata or {})
        meta[b"marine_extremes_summary"] = bad_payload
        with pq.ParquetWriter(pq_bad, tbl.schema) as w:
            w.write_table(tbl)
            w.add_key_value_metadata(meta)
        with mx.DetectResult.open(pq_bad) as re_bad:
            assert re_bad.events is not None
            assert re_bad.events._cached_summary is None
            assert re_bad.events.summary() == sum_mem


@pytest.mark.parametrize("event_mode", ["both", "high", "low"])
@pytest.mark.parametrize("events_dtype", ["float64", "float32"])
def test_rust_inline_tile_summary_exact_parity_across_plans_and_empty(
    event_mode: str, events_dtype: str
) -> None:
    """Verify Rust inline tile_summary matches full Arrow EventSummaryAccumulator scan across all plans."""
    from marine_extremes.catalog import EventSummaryAccumulator

    da = _make_grid(n_years=5, n_lat=4, n_lon=4, seed=99)
    ext_doy = mx.compute_climatology(da, baseline=mx.FixedBaseline(start="2001-01-01", end="2003-12-31"))
    ext_mov = mx.compute_climatology(da, baseline=mx.MovingBaseline(window_years=3, center=True, boundary="clamp"))
    t_idx = da["time"].dt.dayofyear - 1
    ext_time = xr.Dataset(
        {
            "seas": ext_doy["seas"].isel(doy=t_idx).drop_vars("doy"),
            "thresh_high": ext_doy["thresh_high"].isel(doy=t_idx).drop_vars("doy"),
            "thresh_low": ext_doy["thresh_low"].isel(doy=t_idx).drop_vars("doy"),
        }
    )
    baselines = [
        mx.FixedBaseline(start="2001-01-01", end="2003-12-31"),
        mx.DetrendedBaseline("linear", start="2001-01-01", end="2003-12-31"),
        mx.MovingBaseline(window_years=3, center=True, boundary="clamp"),
        mx.FixedThreshold(threshold_high=20.0, threshold_low=10.0, climatology=15.0),
        mx.ExternalClimatology.from_dataset(ext_doy),
        mx.ExternalClimatology.from_dataset(ext_mov),
        mx.ExternalClimatology.from_dataset(ext_time),
    ]
    for bl in baselines:
        with mx.detect(da, event=event_mode, baseline=bl, events_dtype=events_dtype) as res:
            assert res.events is not None
            assert res.events._cached_summary is not None
            rust_summary = res.events.summary()

            acc = EventSummaryAccumulator()
            acc.update_arrow(res.events.to_arrow())
            arrow_summary = acc.finalize(
                res.events.grid_offsets, res.events.spatial_dims, res.events.spatial_shape
            )
            assert rust_summary == arrow_summary

    # Empty (all-NaN) input parity
    da_empty = xr.full_like(da, np.nan)
    with mx.detect(da_empty, event=event_mode, events_dtype=events_dtype) as res_e:
        assert res_e.events is not None
        s_e = res_e.events.summary()
        acc_e = EventSummaryAccumulator()
        acc_e.update_arrow(res_e.events.to_arrow())
        assert s_e == acc_e.finalize(
            res_e.events.grid_offsets, res_e.events.spatial_dims, res_e.events.spatial_shape
        )
        assert s_e["n_events"] == 0
        assert s_e["by_event_type"] == {}
        assert s_e["by_category_max"] == {}
        assert s_e["by_start_year"] == {}
        assert s_e["duration"] == {"min": None, "mean": None, "max": None}
        assert s_e["max_abs_intensity"] is None


def test_detect_result_save_preserves_sharded_metadata_feather_and_parquet(tmp_path: Path) -> None:
    """DetectResult.save() to tabular formats preserves shard metadata so reopening keeps all events."""
    da = _make_grid(n_years=4, n_lat=6, n_lon=4, seed=105).copy()
    da.values[180:195, 4, 1] += 6.0
    da.values[520:535, 5, 2] -= 6.0
    with mx.detect(da, event="both", shard=(1, 2)) as res:
        assert res.events is not None and len(res.events) > 0
        expected_n = len(res.events)
        assert res.metadata["shard_flat_start"] > 0

        for ext in ("feather", "parquet"):
            p = res.save(tmp_path / f"shard1.{ext}")
            with mx.open(p) as reopened:
                assert reopened.events is not None
                assert len(reopened.events) == expected_n
                assert reopened.metadata["shard_flat_start"] == res.metadata["shard_flat_start"]
                assert reopened.metadata["shard_outer_start"] == res.metadata["shard_outer_start"]
                assert reopened.metadata["shard_config_hash"] == res.metadata["shard_config_hash"]


def test_feather_open_preserves_null_and_noncanonical_event_type(tmp_path: Path) -> None:
    """Opening Feather with null or non-canonical event_type strings never coerces them into 'low'."""
    import pyarrow as pa
    import pyarrow.feather as pa_feather

    p_null = tmp_path / "null_ev.feather"
    tbl_null = pa.table({"pixel_idx": pa.array([0, 0, 0], type=pa.int64()), "event_type": pa.array(["high", "low", None])})
    pa_feather.write_feather(tbl_null, p_null)
    with mx.open(p_null) as r_null:
        assert r_null.events is not None
        vals = r_null.events.to_arrow().column("event_type").to_pylist()
        assert vals == ["high", "low", None]

    p_custom = tmp_path / "custom_ev.feather"
    tbl_custom = pa.table({"pixel_idx": pa.array([0, 0], type=pa.int64()), "event_type": pa.array(["mhw", "high"])})
    pa_feather.write_feather(tbl_custom, p_custom)
    with mx.open(p_custom) as r_custom:
        assert r_custom.events is not None
        vals = r_custom.events.to_arrow().column("event_type").to_pylist()
        assert vals == ["mhw", "high"]


@pytest.mark.parametrize(
    ("sources", "mask_ids", "should_reject"),
    [
        ((0, 0), (None, None), False),
        ((0, 0), (0, 0), False),
        ((0, 1), (None, None), True),
        ((0, 0), (0, 1), True),
    ],
)
def test_shards_require_matching_input_and_mask(
    tmp_path: Path, sources: tuple[int, int], mask_ids: tuple[int | None, int | None], should_reject: bool
) -> None:
    """Shard sets with matching shapes and dates still must share data and mask provenance."""
    from marine_extremes import FixedThreshold

    time = pd.date_range("2001-01-01", periods=8)
    data = xr.DataArray(
        np.full((8, 2, 2), 3.0),
        dims=("time", "lat", "lon"),
        coords={"time": time, "lat": [0.0, 1.0], "lon": [10.0, 11.0]},
        name="sst",
    )
    inputs = [tmp_path / f"input_{i}.nc" for i in range(2)]
    xr.Dataset({"sst": data}).to_netcdf(inputs[0])
    xr.Dataset({"sst": data * 0.0}).to_netcdf(inputs[1])
    masks = [
        xr.DataArray(np.ones(data.shape, dtype=bool), dims=data.dims, coords=data.coords),
        xr.DataArray(np.zeros(data.shape, dtype=bool), dims=data.dims, coords=data.coords),
    ]

    shard_paths = []
    for shard_idx, (source_idx, mask_idx) in enumerate(zip(sources, mask_ids, strict=True)):
        out_base = tmp_path / "set.parquet"
        kwargs = {"mask": masks[mask_idx]} if mask_idx is not None else {}
        with mx.detect(
            inputs[source_idx],
            baseline=FixedThreshold(threshold_high=2.0, climatology=0.0),
            shard=(shard_idx, 2),
            out=out_base,
            **kwargs,
        ) as result:
            shard_paths.append(result.out_path)

    if should_reject:
        with pytest.raises(ValueError):
            mx.open_shards(shard_paths)
        with pytest.raises(ValueError):
            mx.merge_shards(shard_paths, tmp_path / "merged.parquet")
    else:
        catalog = mx.open_shards(shard_paths)
        assert catalog is not None
        mx.merge_shards(shard_paths, tmp_path / "merged.parquet")


def test_parquet_metadata_roundtrips_high_percentile(tmp_path: Path) -> None:
    data = _make_grid(n_years=2, n_lat=4, n_lon=4, seed=32)
    path = tmp_path / "pctile.parquet"
    with mx.detect(data, event="high", pctile_high=0.95, out=path):
        pass
    with mx.open(path) as reopened:
        assert reopened.metadata["pctile_high"] == pytest.approx(0.95)


def test_grouped_statistics_across_shards_and_year_boundary(tmp_path, monkeypatch):
    from marine_extremes.mcp_server import summarize_result

    time = pd.date_range("2000-01-01", "2002-12-31")
    da = xr.DataArray(
        np.zeros((len(time), 3)), dims=("time", "lon"),
        coords={"time": time, "lon": [-175.0, 0.0, 175.0]}, name="sst",
    )
    da.loc["2000-12-30":"2001-01-05", -175] = 3
    da.loc["2001-03-01":"2001-03-06", 0] = -4
    da.loc["2002-07-01":"2002-07-05", 175] = 4
    da.loc["2002-09-01":"2002-09-06", 175] = 5
    base = mx.FixedThreshold(threshold_high=2, threshold_low=-2)
    for i in range(2):
        with mx.detect(da, baseline=base, event="both", shard=(i, 2), out=tmp_path / "parts.parquet") as part:
            np.testing.assert_array_equal(part.events.count_map(min_duration=1), part.events.count_map())
            if i == 1:
                assert len(part.events.filter(region={"lon": [170, 180]})) == 2
    events = mx.open_shards(tmp_path)
    monkeypatch.setattr(mx.EventCatalog, "to_pandas", lambda *args: pytest.fail("loaded all rows"))
    annual = events.aggregate("year", chunk_rows=1)
    pd.testing.assert_frame_equal(annual, events.aggregate("year"))
    assert annual["year"].tolist() == [2000, 2001, 2002]
    assert annual.n_events.tolist() == [1, 1, 2]
    assert annual.duration_total.tolist() == [7, 6, 11]
    assert annual.duration_mean.tolist() == [7, 6, 5.5]
    assert annual.max_abs_intensity.tolist() == [3, 4, 5]
    region = {"lon": [170, -170]}
    assert set(events.aggregate("season", region=region).season) == {"DJF", "JJA", "SON"}
    assert set(events.aggregate("season").season) == {"DJF", "MAM", "JJA", "SON"}
    assert events.count_map(min_duration=6).values.tolist() == [1, 1, 1]
    assert events.count_map(region=region).values.tolist() == [1, 0, 2]
    assert events.annual_count_trend([2000, 2001, 2002], event_type="high") == pytest.approx(0.5)
    assert events.annual_count_trend([2000, 2001], event_type="high") == pytest.approx(-1)
    assert events.annual_count_trend([2000, 2001], event_type="low", region=region) == 0
    assert events.aggregate("year", min_duration=50).empty
    with pytest.raises(ValueError):
        events.annual_count_trend([2001, 2001], event_type="low")
    assert summarize_result(str(tmp_path), by="all", region=region)["groups"][0]["n_events"] == 3


def test_science_metadata_shared_across_cache_shards_and_climatology(tmp_path):
    da = _make_grid(n_years=3, n_lat=4, n_lon=3, seed=128)
    opts = dict(pctile_high=95, pctile_low=0.05, window_half_width=3)
    clim = mx.compute_climatology(da, **opts)
    assert clim.attrs["pctile_high"] == 0.95
    assert clim.attrs["pctile_low"] == 0.05
    assert clim.attrs["marine_extremes_version"] == mx.__version__
    with mx.detect(da, out=tmp_path / "events.parquet", **opts) as result:
        metadata = result.metadata
    with mx.open_spool(da, cache_dir=tmp_path / "cache") as handle:
        with mx.detect(handle, shard="1/2", **opts) as part:
            assert part.metadata["experiment_hash"] == metadata["experiment_hash"]
    with mx.open(tmp_path / "events.parquet") as reopened:
        assert reopened.metadata["input_hash"] == clim.attrs["input_hash"]
        assert reopened.metadata["experiment_hash"] == metadata["experiment_hash"]
        assert reopened.metadata["pctile_high"] == 0.95
        assert "pctile_low" not in reopened.metadata


def test_csr_rejects_timedelta_and_uint64_overflow_and_avoids_parquet_rowgroup_read(tmp_path, monkeypatch):
    import pyarrow as pa
    import pyarrow.parquet as pq

    tbl = pa.table({"x": [1]})
    with pytest.raises(ValueError, match="integers"):
        mx.EventCatalog(tbl, np.array([0, 1], dtype="timedelta64[ns]"), ("x",), (1,), {})
    with pytest.raises(ValueError, match="int64 max"):
        mx.EventCatalog(tbl, np.array([0, np.iinfo(np.uint64).max], dtype=np.uint64), ("x",), (1,), {})

    da = _make_grid(n_years=3, n_lat=3, n_lon=4, seed=7)
    out = tmp_path / "o1_open.parquet"
    with mx.detect(da, out=out):
        pass

    def _forbid_row_group(*args, **kwargs):
        raise AssertionError("mx.open(parquet) must validate CSR via metadata without reading row groups")

    monkeypatch.setattr(pq.ParquetFile, "read_row_group", _forbid_row_group)
    with mx.open(out) as reopened:
        assert len(reopened.events) >= 0


@pytest.mark.parametrize("csr", [b"invalid!", b"eJwDAAAAAAE=", None])
@pytest.mark.parametrize("in_memory", [False, True])
def test_parquet_invalid_index_never_reads_whole_column(tmp_path, monkeypatch, csr, in_memory):
    path = tmp_path / "bad.parquet"
    meta = {b"marine_extremes_meta": b'{"spatial_dims":["x"],"spatial_shape":[2]}'}
    if csr is not None:
        meta[b"marine_extremes_csr"] = csr
        monkeypatch.setattr(pq.ParquetFile, "iter_batches", lambda *a, **kw: pytest.fail("unexpected scan"))
    pq.write_table(pa.table({"pixel_idx": [1, 0]}, metadata=meta), path)
    monkeypatch.setattr(pq, "read_table", lambda *a, **kw: pytest.fail("unbounded read"))
    monkeypatch.setattr(pq.ParquetFile, "read", lambda *a, **kw: pytest.fail("unbounded read"))
    with pytest.raises(ValueError, match="CSR|grid_offsets|pixel"):
        mx.open(path, events_in_memory=in_memory)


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
