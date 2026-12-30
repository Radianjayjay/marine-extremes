from __future__ import annotations

from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import xarray as xr

import marine_extremes as mx
from tests.output.tabular_samples import TH, field
from tests.support.synthetic import make_grid, make_sst_sic_grid

EXPECTED_MAPPING = {
    "pixel": ("pixel", "coord_pixel_idx"),
    "event_type": ("coord_event_type", "event_type_idx"),
    "lon": ("lon", "lon_idx"),
}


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


def test_zarr_json_attrs_parquet_optimization_and_events_dtype(tmp_path: Path, monkeypatch) -> None:
    """Verify Zarr JSON dict attrs, Parquet BYTE_STREAM_SPLIT/row-group coalescing, and events_dtype='float32'."""
    import json

    import zarr

    sst_da, _ = make_sst_sic_grid(start="2001-01-01", end="2004-12-31", n_lat=6, n_lon=4, seed=41)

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


def test_feather_open_preserves_null_and_noncanonical_event_type(tmp_path: Path) -> None:
    """Opening Feather with null or non-canonical event_type strings never coerces them into 'low'."""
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


def test_parquet_metadata_roundtrips_high_percentile(tmp_path: Path) -> None:
    data = make_grid(n_years=2, n_lat=4, n_lon=4, seed=32)
    path = tmp_path / "pctile.parquet"
    with mx.detect(data, event="high", pctile_high=0.95, out=path):
        pass
    with mx.open(path) as reopened:
        assert reopened.metadata["pctile_high"] == pytest.approx(0.95)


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
