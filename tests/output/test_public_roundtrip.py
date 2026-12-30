from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pytest
import xarray as xr

import marine_extremes as mx
from tests.support.synthetic import make_catalog_sst

GRID_FIELDS = (
    "clim", "thresh_high", "thresh_low", "n_valid", "intensity_ts", "intensity_high_ts",
    "intensity_low_ts", "daily_category_ts", "event_category_ts", "anomaly_ts",
    "standardized_anomaly_ts", "valid_ts", "exceedance_high_ts", "exceedance_low_ts",
    "event_high_ts", "event_low_ts",
)


STABLE_METADATA_KEYS = (
    "event", "freq", "calendar", "date_resolution", "compat", "compat_profile",
    "threshold_method", "pctile_high", "pctile_low", "max_gap", "max_pad_length",
    "min_duration", "min_valid_fraction", "min_valid_count", "lower_bound", "bound_policy",
    "variable", "det_time_len", "provenance_schema", "diagnostics",
)


@pytest.mark.parametrize("extension", [".nc", ".zarr", ".mat", ".npz"])
def test_round_trip_grid_formats_lossless(tmp_path: Path, extension: str) -> None:
    da = make_catalog_sst()
    out = tmp_path / f"result{extension}"
    result = mx.detect(
        da, event="both", max_gap=2, return_clim=True, return_valid_count=True,
        return_diagnostics=True, return_event_category_ts=True, out=out, mat_layout="v73",
    )
    reopened = mx.open(out)
    try:
        assert reopened.events.to_arrow().equals(result.events.to_arrow())
        pd.testing.assert_frame_equal(reopened.events.to_pandas(), result.events.to_pandas())
        np.testing.assert_array_equal(
            reopened.events.grid_offsets, result.events.grid_offsets
        )
        xr.testing.assert_identical(reopened.events.count_map(), result.events.count_map())
        for dim, coord in result.events.spatial_coords.items():
            np.testing.assert_equal(
                np.asarray(reopened.events.spatial_coords[dim]), np.asarray(coord)
            )
        assert reopened.events.spatial_dims == result.events.spatial_dims
        assert reopened.events.spatial_shape == result.events.spatial_shape
        for field in GRID_FIELDS:
            original = getattr(result, field)
            restored = getattr(reopened, field)
            if original is None:
                assert restored is None, f"{extension} unexpectedly populated {field}"
            else:
                assert restored is not None, f"{extension} lost grid field {field}"
                xr.testing.assert_identical(restored, original)
        for key in STABLE_METADATA_KEYS:
            if key in reopened.metadata or key in result.metadata:
                assert key in reopened.metadata and key in result.metadata, (
                    f"{extension} metadata {key} presence changed"
                )
                assert reopened.metadata[key] == result.metadata[key], (
                    f"{extension} metadata {key} changed"
                )
        # A second reopen is stable (idempotent metadata and grids).
        again = mx.open(out)
        try:
            assert again.metadata == reopened.metadata
            xr.testing.assert_identical(again.clim, result.clim)
        finally:
            again.close()
    finally:
        reopened.close()
        result.close()


@pytest.mark.parametrize("extension", [".parquet", ".feather", ".csv"])
def test_round_trip_tabular_formats_and_documented_limits(tmp_path: Path, extension: str) -> None:
    da = make_catalog_sst()
    out = tmp_path / f"result{extension}"
    result = mx.detect(
        da, event="both", max_gap=2, return_clim=False, return_intensity_ts=False,
        return_daily_category_ts=False, return_event_category_ts=False, out=out,
    )
    reopened = mx.open(out)
    try:
        ref_df = result.events.to_pandas()
        got_df = reopened.events.to_pandas()
        assert len(got_df) == len(ref_df) > 0
        assert list(got_df.columns) == list(ref_df.columns)
        assert reopened.events.spatial_dims == result.events.spatial_dims
        assert reopened.events.spatial_shape == result.events.spatial_shape
        xr.testing.assert_identical(reopened.events.count_map(), result.events.count_map())
        if extension == ".csv":
            # CSV is documented as a lossy event-table export: floats/values survive within
            # textual precision, but metadata, CSR footer, and grids are not persisted.
            pd.testing.assert_frame_equal(
                got_df, ref_df, check_exact=False, check_dtype=False, rtol=1e-12, atol=1e-12
            )
            assert reopened.metadata == {}
            for field in GRID_FIELDS:
                assert getattr(reopened, field) is None
        else:
            assert got_df.equals(ref_df)
            assert reopened.events.to_arrow().equals(result.events.to_arrow())
            np.testing.assert_array_equal(
                reopened.events.grid_offsets, result.events.grid_offsets
            )
            for key in STABLE_METADATA_KEYS:
                if key in reopened.metadata or key in result.metadata:
                    assert key in reopened.metadata and key in result.metadata, (
                        f"{extension} metadata {key} presence changed"
                    )
                    assert reopened.metadata[key] == result.metadata[key], (
                        f"{extension} metadata {key} changed"
                    )
            # Parquet/Feather carry events + spatial coordinates + metadata only.
            for field in GRID_FIELDS:
                assert getattr(reopened, field) is None
        reopened.close()
    finally:
        result.close()
        reopened.close()


def test_tabular_grid_request_rejected_cleanly(tmp_path: Path) -> None:
    da = make_catalog_sst()
    with pytest.raises(ValueError, match="return_diagnostics requires"):
        mx.detect(da, event="both", return_diagnostics=True, out=tmp_path / "bad.parquet")
    assert not (tmp_path / "bad.parquet").exists()


def test_parquet_csr_footer_absent_triggers_rebuild_contract(tmp_path: Path) -> None:
    da = make_catalog_sst()
    source = tmp_path / "source.parquet"
    mx.detect(
        da, event="both", max_gap=2, return_clim=False, return_intensity_ts=False,
        return_daily_category_ts=False, return_event_category_ts=False, out=source,
    )
    legacy = tmp_path / "legacy.parquet"
    table = pq.ParquetFile(source).read()
    metadata = dict(table.schema.metadata or {})
    metadata.pop(b"marine_extremes_csr", None)
    pq.write_table(table.replace_schema_metadata(metadata), legacy, compression="zstd")
    assert b"marine_extremes_csr" not in (pq.ParquetFile(legacy).metadata.metadata or {})
    opened = mx.open(legacy)
    reference = mx.open(source)
    try:
        assert opened.events.to_pandas().equals(reference.events.to_pandas())
        np.testing.assert_array_equal(opened.events.grid_offsets, reference.events.grid_offsets)
        xr.testing.assert_identical(opened.events.count_map(), reference.events.count_map())
    finally:
        opened.close()
        reference.close()
