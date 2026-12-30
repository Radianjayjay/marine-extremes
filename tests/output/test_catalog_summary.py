from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pytest
import xarray as xr

import marine_extremes as mx
from marine_extremes.catalog import EventSummaryAccumulator
from tests.support.synthetic import make_grid


@pytest.mark.parametrize("events_dtype", ["float32", "float64"])
def test_online_and_parquet_cached_summary_matches_column_scan(tmp_path: Path, events_dtype: str) -> None:
    da = make_grid(n_years=5)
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

    da = make_grid(n_years=5, n_lat=4, n_lon=4, seed=99)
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
    da = make_grid(n_years=3, n_lat=4, n_lon=3, seed=128)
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
