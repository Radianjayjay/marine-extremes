"""Tests for tabular outputs (.parquet, .feather, .csv), Parquet metadata, and O(1) summary footer."""

from __future__ import annotations

import base64
import csv
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import xarray as xr

import marine_extremes as mx
from marine_extremes import catalog as catalog_mod
from marine_extremes import geography, runtime
from marine_extremes.catalog import EventSummaryAccumulator
from marine_extremes.io import common, tabular
from marine_extremes.io.common import (
    _decode_csr_counts,
    _encode_csr_counts,
)
from marine_extremes.io.sinks import FileResultSink
from marine_extremes.io.tabular import _CsvAdapter, _CsvEntriesWriter
from marine_extremes.io.tabular import _CsvAdapter as _rc2iogeo_CsvAdapter
from marine_extremes.sharding import ShardSpec, merge_shards, shard_output_path
from synthetic_data import make_grid as _make_grid
from synthetic_data import make_grid_da
from synthetic_data import make_grid_da as _make_grid_da
from synthetic_data import make_sst_sic_grid as _make_sst_sic_grid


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

# From test_v1_m1_safety_provenance_resume.py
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

EXPECTED_MAPPING = {
    "pixel": ("pixel", "coord_pixel_idx"),
    "event_type": ("coord_event_type", "event_type_idx"),
    "lon": ("lon", "lon_idx"),
}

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

# From test_v1_m3_geo_catalog.py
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

# From test_v1_m3_geo_catalog.py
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

# From test_v1_m3_geo_catalog.py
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

# From test_v1_m3_geo_catalog.py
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

# From test_v1_m3_geo_catalog.py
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

# From test_v1_m3_geo_catalog.py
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

# From test_v1_m3_geo_catalog.py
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

# From test_v1_m3_geo_catalog.py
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

# From test_v1_r01_g03_release.py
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

# From test_v1_r01_g03_release.py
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

OPTIONS = dict(
    baseline=mx.FixedThreshold(0), return_clim=False, return_intensity_ts=True, return_daily_category_ts=False
)

@pytest.fixture
def grid():
    return make_grid_da(shape=(4, 3)).isel(time=slice(12)).assign_coords(lat=np.arange(4))

# From test_v1_r1_io_sharding_fixes.py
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

# From test_v1_r1_io_sharding_fixes.py
def test_csr_decode_bounded_across_unaligned_input_and_output_blocks(monkeypatch):
    offsets = np.random.default_rng(7).integers(0, 1 << 24, size=1_100_000, dtype=np.int64).cumsum()
    offsets[0] = 0
    encoded = common._encode_csr_counts(offsets)
    decoder = common.zlib.decompressobj()

    class BoundedDecoder:
        def decompress(self, data, max_length):
            assert 0 < max_length <= 8 << 20
            return decoder.decompress(data, max_length)

        def __getattr__(self, name):
            return getattr(decoder, name)

    monkeypatch.setattr(common.zlib, "decompressobj", BoundedDecoder)
    np.testing.assert_array_equal(common._decode_csr_counts(encoded, offsets.nbytes), offsets)

# From test_v1_r1_io_sharding_fixes.py
def test_csr_rejects_trailing_bytes_after_full_output_block():
    offsets = np.zeros((1 << 20) + 2, dtype=np.int64)
    raw = base64.b64decode(common._encode_csr_counts(offsets))
    with pytest.raises(ValueError, match="Trailing"):
        common._decode_csr_counts(base64.b64encode(raw + b"x"), offsets.nbytes)

# From test_v1_r1_io_sharding_fixes.py
def test_csv_mixed_calendar_chunks(tmp_path):
    path = tmp_path / "events.csv"
    path.write_text("date_start,date_end\n2001-02-01,2001-02-02\n2001-02-29,2001-02-30\n")
    table = _CsvAdapter.read_events(path, mem_bytes=4096)
    assert table["date_start"].to_pylist() == ["2001-02-01", "2001-02-29"]
    assert table["date_end"].to_pylist() == ["2001-02-02", "2001-02-30"]

# From test_v1_r1_io_sharding_fixes.py
def test_entries_sort_hard_memory_limit(tmp_path, grid):
    with mx.detect(grid, **OPTIONS) as result:
        writer = _CsvEntriesWriter(
            tmp_path / "entries.csv", common.OutputSpec.from_result(result, "csv_entries")[0], mem_bytes=1
        )
        with pytest.raises(MemoryError, match="memory_limit"):
            writer.write_events_table(result.events.to_arrow())

# From test_v1_r2_io_sharding_parity_fixes.py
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

# From test_v1_r2_io_sharding_parity_fixes.py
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

# From test_v1_r2_io_sharding_parity_fixes.py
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

# From test_v1_r2_io_sharding_parity_fixes.py
def test_offset_validation_catches_errors_beyond_block_boundary():
    block = catalog_mod._CSR_BLOCK_PIXELS
    n_pixels = 2 * block + 2
    offsets = np.zeros(n_pixels + 1, dtype=np.int64)
    offsets[block + 5 :] = -1
    with pytest.raises(ValueError, match=re.escape(f"got -1 at index {block + 5}")):
        catalog_mod._validate_csr_offsets_structure(offsets, n_pixels)
    offsets = np.arange(n_pixels + 1, dtype=np.int64)
    offsets[block + 7] = 0
    with pytest.raises(ValueError, match="monotonically non-decreasing"):
        catalog_mod._validate_csr_offsets_structure(offsets, n_pixels)
    offsets = np.arange(n_pixels + 1, dtype=np.uint64)
    offsets[block + 9] = np.uint64(2**63)
    with pytest.raises(ValueError, match="exceeding int64 max"):
        catalog_mod._validate_csr_offsets_structure(offsets, n_pixels)

# From test_v1_r2_io_sharding_parity_fixes.py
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

# From test_v1_rc2_io_geo.py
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

# From test_v1_rc2_io_geo.py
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
    table = _rc2iogeo_CsvAdapter.read_events(path)
    assert table.column('station').to_pylist() == ['101', '102']
    assert table.column('x').to_pylist() == ['1', '002']
    cat = mx.EventCatalog.open(path, dtype={'station': int}, keep_default_na=False)
    assert cat.spatial_coords['station'].tolist() == [101, 102]
    with pytest.raises(MemoryError, match='memory_limit'):
        _rc2iogeo_CsvAdapter.read_events(path, mem_bytes=1)
    monkeypatch.setattr(runtime, 'parse_memory_limit', lambda _: 100)
    with pytest.raises(MemoryError, match='memory_limit'):
        mx.open(path)

# From test_v1_rc2_io_geo.py
def test_csv_sparse_grid_budget(tmp_path):
    path = tmp_path / 'sparse.csv'
    path.write_text('x_idx,x\n100000000,1\n')
    with pytest.raises(MemoryError, match='spatial grid'):
        _rc2iogeo_CsvAdapter().open(path, events_in_memory=True, mem_bytes=65536)

# From test_v1_rc2_io_geo.py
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

# From test_v1_rc3_audit_fixes.py
def test_f04_streaming_csr_encode_and_summary_finalize_exact() -> None:
    counts = np.array([0, 3, 0, 1, 7, 2, 0, 5, 4, 0, 9, 1, 2, 0, 6], dtype=np.int64)
    offsets = np.concatenate(([0], np.cumsum(counts)))
    enc_small = _encode_csr_counts(offsets, block_pixels=4)
    enc_full = _encode_csr_counts(offsets, block_pixels=100)
    assert np.array_equal(_decode_csr_counts(enc_small), offsets)
    assert np.array_equal(_decode_csr_counts(enc_full), offsets)

    acc = EventSummaryAccumulator()
    summary = acc.finalize(offsets, ("lat", "lon"), (3, 5))
    assert summary["n_events"] == int(counts.sum())
    assert summary["spatial_counts"] == {
        "n_pixels": counts.size,
        "pixels_with_events": int(np.count_nonzero(counts)),
        "max_events_per_pixel": int(counts.max()),
        "mean_events_per_pixel": float(counts.mean()),
    }
