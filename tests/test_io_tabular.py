"""Tests for tabular outputs (.parquet, .feather, .csv), Parquet metadata, and O(1) summary footer."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pytest
import xarray as xr

import marine_extremes as mx


def _make_grid_da(
    start: str = "2000-01-01",
    end: str = "2004-12-31",
    shape: tuple[int, int] = (2, 3),
    seed: int = 11,
) -> xr.DataArray:
    rng = np.random.default_rng(seed)
    dates = pd.date_range(start, end, freq="D")
    nt = dates.size
    doy = dates.dayofyear.to_numpy()
    data = 18.0 + 3.0 * np.sin(2.0 * np.pi * doy / 365.25)[:, None, None] + rng.normal(0.0, 0.4, (nt, *shape))
    # Inject strong heatwave in June 2003
    s0 = int(np.where(dates == pd.Timestamp("2003-06-05"))[0][0])
    data[s0 : s0 + 12, :, :] += 5.0
    return xr.DataArray(
        data,
        dims=("time", "lat", "lon"),
        coords={"time": dates, "lat": [10.0 + i for i in range(shape[0])], "lon": [120.0 + j for j in range(shape[1])]},
        name="sst",
    )


def _make_sst_sic_grid(
    *,
    start: str = "2001-01-01",
    end: str = "2006-12-31",
    n_lat: int = 8,
    n_lon: int = 6,
    seed: int = 2026,
) -> tuple[xr.DataArray, xr.DataArray]:
    times = pd.date_range(start, end, freq="D")
    nt = len(times)
    doy = times.dayofyear.to_numpy(dtype=np.float64)
    seasonal = 18.0 + 4.0 * np.sin(2.0 * np.pi * doy / 365.25)
    rng = np.random.default_rng(seed)
    sst = (
        seasonal[:, None, None]
        + rng.normal(0.0, 0.6, size=(nt, n_lat, n_lon))
        + np.linspace(0.0, 0.8, nt)[:, None, None]
    ).astype(np.float32)
    # Inject MHW and MCS bursts + one invalid spike
    sst[120:132, min(2, n_lat - 1), min(2, n_lon - 1)] += 5.5
    sst[300:312, min(3, n_lat - 1), min(4, n_lon - 1)] -= 5.0
    sst[400:410, min(4, n_lat - 1), min(1, n_lon - 1)] = 95.0
    # Make rows 0..1 pure land (NaN) so empty tiles are exercised
    sst[:, 0 : min(2, n_lat - 1), :] = np.nan

    # Raw uint8 sea-ice (255 = open ocean no-data, 25 = sea ice on last row and seasonal on penultimate row)
    sic = np.full((nt, n_lat, n_lon), 255, dtype=np.uint8)
    if n_lat >= 4:
        sic[:, n_lat - 1, :] = 25
        winter = (doy < 60) | (doy > 320)
        sic[winter, n_lat - 2, :] = 20

    coords = {
        "time": times,
        "lat": np.linspace(10.0, 45.0, n_lat),
        "lon": np.linspace(140.0, 165.0, n_lon),
    }
    sst_da = xr.DataArray(sst, dims=("time", "lat", "lon"), coords=coords, name="sst", attrs={"units": "degC"})
    sic_da = xr.DataArray(sic, dims=("time", "lat", "lon"), coords=coords, name="sic")
    return sst_da, sic_da


def _make_grid(n_years: int = 5, n_lat: int = 6, n_lon: int = 8, seed: int = 42) -> xr.DataArray:
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2001-01-01", f"{2000 + n_years}-12-31", freq="D")
    n_t = len(dates)
    doy = dates.dayofyear.to_numpy(dtype=np.float64)
    seasonal = 15.0 + 4.0 * np.sin(2.0 * np.pi * doy / 365.25)
    vals = (
        seasonal[:, None, None]
        + rng.normal(0.0, 1.2, size=(n_t, n_lat, n_lon))
        + np.linspace(0.0, 0.8, n_t)[:, None, None]
    ).astype(np.float32)
    # Inject clear MHW and MCS spells and one all-NaN land pixel.
    vals[180:195, 1, 2] += 6.0
    vals[520:535, 1, 2] -= 6.0
    vals[:, 0, 0] = np.nan
    return xr.DataArray(
        vals,
        dims=("time", "lat", "lon"),
        coords={
            "time": dates,
            "lat": np.linspace(-10.0, 10.0, n_lat, dtype=np.float32),
            "lon": np.linspace(120.0, 140.0, n_lon, dtype=np.float32),
        },
        name="sst",
        attrs={"units": "Celsius"},
    )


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
    baselines = [
        mx.FixedBaseline(start="2001-01-01", end="2003-12-31"),
        mx.DetrendedBaseline("linear", start="2001-01-01", end="2003-12-31"),
        mx.MovingBaseline(window_years=3, center=True, boundary="clamp"),
        mx.FixedThreshold(threshold_high=20.0, threshold_low=10.0, climatology=15.0),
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
