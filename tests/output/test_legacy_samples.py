from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
import xarray as xr

import marine_extremes as mx
from tests.output.legacy import _assert_same_events

GRID_FIELDS = (
    "clim", "thresh_high", "thresh_low", "n_valid", "intensity_ts", "intensity_high_ts",
    "intensity_low_ts", "daily_category_ts", "event_category_ts", "anomaly_ts",
    "standardized_anomaly_ts", "valid_ts", "exceedance_high_ts", "exceedance_low_ts",
    "event_high_ts", "event_low_ts",
)


def _assert_same_grid_fields(left: Any, right: Any, label: str) -> None:
    for field in GRID_FIELDS:
        a = getattr(left, field)
        b = getattr(right, field)
        if a is None or b is None:
            assert a is None and b is None, f"{label}: grid field {field} presence differs"
            continue
        assert a.dims == b.dims and a.shape == b.shape, f"{label}: {field} shape/dims differ"
        assert set(a.coords) == set(b.coords), f"{label}: {field} coordinates differ"
        for coord in a.coords:
            np.testing.assert_array_equal(
                a.coords[coord].values, b.coords[coord].values,
            )
        np.testing.assert_array_equal(a.values, b.values, err_msg=f"{label}: {field} values differ")


def _snapshot_tree(root: Path) -> dict[str, tuple[Any, ...]]:
    snapshot: dict[str, tuple[Any, ...]] = {}
    for path in sorted(root.rglob("*")):
        rel = path.relative_to(root).as_posix()
        if path.is_dir():
            snapshot[rel] = ("dir",)
        elif path.is_file():
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            stat = path.stat()
            snapshot[rel] = ("file", stat.st_size, digest, stat.st_mtime_ns)
    return snapshot


def _verify_manifest_and_snapshot(sample_dir: Path) -> dict[str, tuple[Any, ...]]:
    manifest = json.loads((sample_dir / "manifest.json").read_text(encoding="utf-8"))
    assert isinstance(manifest.get("version"), str) and manifest["version"]
    files = manifest.get("files")
    assert isinstance(files, dict) and files
    before = _snapshot_tree(sample_dir)
    actual_files = {rel for rel, info in before.items() if info[0] == "file"}
    assert actual_files - {"manifest.json"} == set(files), (
        f"{sample_dir.name}: manifest file list mismatch"
    )
    for rel, expected in files.items():
        info = before[rel]
        assert info[1] == expected["bytes"], f"{sample_dir.name}/{rel}: byte size differs from manifest"
        assert info[2] == expected["sha256"], f"{sample_dir.name}/{rel}: sha256 differs from manifest"
    return before


def _verify_external_samples(sample_dir: Path, tmp_path: Path) -> None:
    before = _verify_manifest_and_snapshot(sample_dir)
    name = sample_dir.name

    full_nc = mx.open(sample_dir / "full_grid.nc")
    full_zarr = mx.open(sample_dir / "full_grid.zarr")
    events_parquet = mx.open(sample_dir / "events_only.parquet")
    try:
        for obj in (full_nc, full_zarr):
            assert len(obj.events) == 44, f"{name}: expected 44 legacy events"
            assert obj.events.spatial_dims == ("lat", "lon")
            assert obj.events.spatial_shape == (4, 4)
            np.testing.assert_array_equal(
                np.asarray(obj.events.spatial_coords["lat"]).astype(float),
                [10.0, 12.0, 14.0, 16.0],
            )
            np.testing.assert_array_equal(
                np.asarray(obj.events.spatial_coords["lon"]).astype(float),
                [110.0, 112.0, 114.0, 116.0],
            )
            assert obj.metadata["provenance_schema"] == 2
            assert obj.metadata["calendar"] == "standard"
            assert obj.clim is not None and obj.clim.dims == ("lat", "lon", "doy")
            np.testing.assert_array_equal(obj.clim.coords["doy"].values, np.arange(1, 367))
            assert obj.clim.shape == (4, 4, 366)
            assert int(obj.events.count_map().sum()) == 44

        _assert_same_events(full_nc, full_zarr, f"{name}: full_grid.nc vs full_grid.zarr")
        _assert_same_grid_fields(full_nc, full_zarr, f"{name}: full_grid.nc vs full_grid.zarr")
        _assert_same_events(full_nc, events_parquet, f"{name}: full_grid.nc vs events_only.parquet")
        assert events_parquet.clim is None and events_parquet.thresh_high is None
        assert events_parquet.intensity_ts is None
        assert int(events_parquet.events.count_map().sum()) == 44
    finally:
        full_nc.close()
        full_zarr.close()
        events_parquet.close()

    with xr.open_dataset(sample_dir / "clim_fixed.nc") as clim_fixed_ds:
        assert {"seas", "thresh_high"} <= set(clim_fixed_ds.data_vars)
        assert "trend_intercept" not in clim_fixed_ds.data_vars
        ext = mx.ExternalClimatology.from_dataset(clim_fixed_ds)
        assert ext.thresh_low is None
        np.testing.assert_array_equal(ext.seas.coords["doy"].values, np.arange(1, 367))
        full_check = mx.open(sample_dir / "full_grid.nc")
        try:
            np.testing.assert_array_equal(ext.seas.values, full_check.clim.values)
            np.testing.assert_array_equal(ext.thresh_high.values, full_check.thresh_high.values)
        finally:
            full_check.close()

    with xr.open_dataset(sample_dir / "clim_detrended_legacy.nc") as legacy_clim_ds:
        assert any(key.startswith("trend_") for key in legacy_clim_ds.data_vars)
        with pytest.raises(ValueError) as exc_info:
            mx.ExternalClimatology.from_dataset(legacy_clim_ds)
    message = str(exc_info.value)
    assert "legacy or incomplete detrended climatology" in message
    assert "Recompute with compute_climatology" in message
    assert "detrend" in message.lower()

    curvilinear = mx.open(sample_dir / "curvilinear.parquet")
    try:
        assert len(curvilinear.events) == 44
        assert curvilinear.events.spatial_dims == ("j", "i")
        assert curvilinear.events.spatial_shape == (4, 4)
        for dim, expected in (("j", [0, 1, 2, 3]), ("i", [0, 1, 2, 3])):
            np.testing.assert_array_equal(
                np.asarray(curvilinear.events.spatial_coords[dim]), expected
            )
        assert set(curvilinear.events.geographic_coords) >= {"lat", "lon"}
        geo_lat = curvilinear.events.geographic_coords["lat"]
        geo_lon = curvilinear.events.geographic_coords["lon"]
        assert geo_lat.dims == ("j", "i") and tuple(geo_lat.shape) == (4, 4)
        assert geo_lon.dims == ("j", "i") and tuple(geo_lon.shape) == (4, 4)
        np.testing.assert_array_equal(
            geo_lat.values,
            np.broadcast_to(np.array([10.0, 12.0, 14.0, 16.0])[:, None], (4, 4)),
        )
        np.testing.assert_array_equal(
            geo_lon.values,
            np.broadcast_to(np.array([110.0, 112.0, 114.0, 116.0])[None, :], (4, 4)),
        )
        selected = curvilinear.events.sel(lat=10.1, lon=110.1)
        assert len(selected) == 3
        assert int(curvilinear.events.count_map().sum()) == 44
    finally:
        curvilinear.close()

    cal_360 = mx.open(sample_dir / "cal_360day.parquet")
    try:
        assert len(cal_360.events) == 0
        assert cal_360.metadata["calendar"] == "360_day"
        assert cal_360.metadata["date_resolution"] == "cftime"
        assert cal_360.events.spatial_dims == ("x",) and cal_360.events.spatial_shape == (2,)
        assert int(cal_360.events.count_map().sum()) == 0
    finally:
        cal_360.close()

    empty = mx.open(sample_dir / "empty_events.parquet")
    try:
        assert len(empty.events) == 0
        assert empty.metadata["calendar"] == "standard"
        assert empty.events.spatial_dims == ("x",) and empty.events.spatial_shape == (2,)
        assert int(empty.events.count_map().sum()) == 0
        expected_columns = {
            "pixel_idx", "event_type", "x_idx", "x", "date_start", "date_peak", "date_end",
            "duration", "int_max", "category_max",
        }
        assert expected_columns <= set(empty.events.to_pandas().columns)
    finally:
        empty.close()

    station = mx.open(sample_dir / "station_str.parquet")
    try:
        assert len(station.events) == 7
        assert station.events.spatial_dims == ("station",)
        assert station.events.spatial_shape == (2,)
        coords = [str(value) for value in np.asarray(station.events.spatial_coords["station"])]
        assert coords == ["001", "NA"]
        station_df = station.events.to_pandas()
        assert "station" in station_df.columns
        assert set(str(value) for value in station_df["station"].unique()) == {"001", "NA"}
        assert int(station_df["station"].isna().sum()) == 0
    finally:
        station.close()

    # Incomplete legacy Zarr region store: events are absent, grids are partially populated.
    incomplete_zarr = mx.open(sample_dir / "incomplete_legacy.zarr")
    full_zarr = mx.open(sample_dir / "full_grid.zarr")
    try:
        assert incomplete_zarr.events is None
        assert incomplete_zarr.metadata["zarr_region_init"] is True
        assert incomplete_zarr.metadata["zarr_shard_count"] == 2
        assert incomplete_zarr.clim.shape == (4, 4, 366)
        assert incomplete_zarr.thresh_low is None
        inc_vals = np.asarray(incomplete_zarr.clim.values)
        full_vals = np.asarray(full_zarr.clim.values)
        inc_finite = np.isfinite(inc_vals)
        full_finite = np.isfinite(full_vals)
        assert int(inc_finite.sum()) == 2928
        assert int(inc_finite.sum()) < int(full_finite.sum())
        assert not np.any(inc_finite & ~full_finite)
        np.testing.assert_array_equal(inc_vals[inc_finite], full_vals[inc_finite])
        inc_thresh = np.asarray(incomplete_zarr.thresh_high.values)
        full_thresh = np.asarray(full_zarr.thresh_high.values)
        tmask = np.isfinite(inc_thresh)
        assert not np.any(tmask & ~np.isfinite(full_thresh))
        np.testing.assert_array_equal(inc_thresh[tmask], full_thresh[tmask])
    finally:
        incomplete_zarr.close()
        full_zarr.close()

    shards = sorted(sample_dir.glob("sharded.shard_*_of_*.parquet"))
    assert [p.name for p in shards] == [
        "sharded.shard_0000_of_0002.parquet",
        "sharded.shard_0001_of_0002.parquet",
    ]
    sharded_catalog = mx.open_shards(shards)
    merged_path = tmp_path / f"{name}_merged.parquet"
    returned_path = mx.merge_shards(shards, merged_path)
    assert Path(returned_path) == merged_path and merged_path.is_file()
    merged = mx.open(merged_path)
    try:
        assert len(sharded_catalog) == 44 and len(merged.events) == 44
        assert sharded_catalog.spatial_dims == ("lat", "lon")
        assert sharded_catalog.spatial_shape == (4, 4)
        shard_df = sharded_catalog.to_pandas()
        merged_df = merged.events.to_pandas()
        columns = list(shard_df.columns)
        assert list(merged_df.columns) == columns
        shard_sorted = shard_df.sort_values(columns, kind="mergesort").reset_index(drop=True)
        merged_sorted = merged_df.sort_values(columns, kind="mergesort").reset_index(drop=True)
        pd.testing.assert_frame_equal(merged_sorted, shard_sorted)
    finally:
        merged.close()

    incomplete_shards = sorted(sample_dir.glob("incomplete_legacy.shard_*_of_*.parquet"))
    with pytest.raises(ValueError, match=r"Missing shard\(s\) \[1\] out of 2"):
        mx.open_shards(incomplete_shards)
    with pytest.raises(ValueError, match=r"Duplicate shard index|Missing shard"):
        mx.open_shards(sample_dir)

    after = _snapshot_tree(sample_dir)
    assert after == before, f"{name}: legacy sample directory was modified during read-only checks"


def _discover_legacy_sample_dirs(raw: str | None) -> list[Path] | None:
    if not raw:
        return None
    root = Path(raw)
    if not root.is_dir():
        return []
    if (root / "manifest.json").is_file():
        return [root]
    return sorted(
        p for p in root.iterdir() if p.is_dir() and (p / "manifest.json").is_file()
    )


@pytest.fixture
def legacy_sample_dirs() -> list[Path]:
    raw = os.environ.get("MX_LEGACY_SAMPLES_DIR")
    if not raw:
        pytest.skip(
            "MX_LEGACY_SAMPLES_DIR is not set; skipping external v0.2.4/v0.2.5 sample checks"
        )
    dirs = _discover_legacy_sample_dirs(raw)
    assert dirs is not None and dirs, f"No legacy sample manifest.json found under {raw!r}"
    return dirs


def test_external_legacy_samples_complete_read_only_verification(
    legacy_sample_dirs: list[Path], tmp_path: Path
) -> None:
    for sample_dir in legacy_sample_dirs:
        _verify_external_samples(sample_dir, tmp_path)


def test_external_legacy_samples_snapshot_remains_unchanged_after_all_checks(
    legacy_sample_dirs: list[Path], tmp_path: Path
) -> None:
    for sample_dir in legacy_sample_dirs:
        before = _snapshot_tree(sample_dir)
        _verify_external_samples(sample_dir, tmp_path)
        after = _snapshot_tree(sample_dir)
        assert after == before, f"{sample_dir.name}: files changed or new files appeared"
