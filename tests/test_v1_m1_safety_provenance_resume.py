from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import xarray as xr

import marine_extremes as mx
import marine_extremes.api as api
from marine_extremes.io.zarr import shard_marker_path


def _grid() -> xr.DataArray:
    rng = np.random.default_rng(42)
    values = rng.normal(20.0, 2.0, size=(40, 2, 4)).astype(np.float32)
    return xr.DataArray(
        values,
        dims=("time", "lat", "lon"),
        coords={
            "time": np.arange("2001-01-01", "2001-02-10", dtype="datetime64[D]"),
            "lat": np.array([-10.0, 10.0]),
            "lon": np.array([100.0, 110.0, 120.0, 130.0]),
        },
        name="sst",
    )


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


def test_provenance_modes_are_attached_at_detect_time(tmp_path: Path) -> None:
    da = _grid()
    minimal = mx.detect(da, **_options(provenance="minimal"))
    assert "experiment_hash" in minimal.metadata
    assert minimal.metadata["input_hash"] is None
    assert "minimal" in minimal.metadata["hash_skipped_reason"]
    minimal.close()

    off = mx.detect(da, **_options(provenance="off"))
    assert off.metadata["experiment_hash"] is None
    assert off.metadata["baseline_hash"] is None
    assert "off" in off.metadata["hash_skipped_reason"]
    off.close()

    out = tmp_path / "events.parquet"
    direct = mx.detect(da, out=out, **_options())
    saved = mx.detect(da, **_options())
    try:
        for key in ("input_hash", "baseline_hash", "experiment_hash", "hash_algorithm"):
            assert direct.metadata[key] == saved.metadata[key]
            assert direct.metadata[key]
    finally:
        direct.close()
        saved.close()


@pytest.mark.parametrize("filename", ["events.parquet", "events.nc"])
def test_resume_file_shard_skips_only_verified_matching_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, filename: str
) -> None:
    da = _grid()
    out = tmp_path / filename
    with mx.detect(da, out=out, shard=(0, 2), **_options()) as first:
        shard_path = Path(first.out_path)
        assert shard_path.exists()
        assert first.metadata["experiment_hash"]
        assert not first.metadata.get("resumed", False)

    def unexpected(*args: object, **kwargs: object) -> None:
        raise AssertionError("verified shard was recomputed")

    monkeypatch.setattr(api, "run_tiles", unexpected)
    with mx.detect(da, out=out, shard=(0, 2), resume=True, **_options()) as resumed:
        assert resumed.metadata["resumed"] is True
        assert resumed.metadata["experiment_hash"] == first.metadata["experiment_hash"]
    monkeypatch.undo()

    # Corruption is never mistaken for a successful resume.
    shard_path.write_bytes(b"corrupt parquet")
    with mx.detect(da, out=out, shard=(0, 2), resume=True, **_options()) as recomputed:
        assert not recomputed.metadata.get("resumed", False)
        assert recomputed.metadata["experiment_hash"] == first.metadata["experiment_hash"]
    assert shard_path.stat().st_size > len(b"corrupt parquet")


def test_resume_zarr_marker_verification_and_partial_open(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    da = _grid()
    store = tmp_path / "grid.zarr"
    options = _options()
    mx.init_zarr_output(da, store, shard_count=2, **options)
    with mx.detect(da, out=store, shard=(0, 2), zarr_region=True, **options) as first:
        run_id = first.metadata["run_id"]
        assert not first.metadata.get("resumed", False)
    marker = shard_marker_path(store, 0, 2)
    payload = json.loads(marker.read_text())
    assert payload["status"] == "complete"
    assert payload["run_id"] == run_id
    assert payload["companion_size"] > 0
    assert len(payload["companion_sha256"]) == 64

    with pytest.raises(ValueError, match="missing shards"):
        mx.open(store)
    with mx.open(store, allow_incomplete=True) as partial:
        assert partial.metadata["missing_shards"] == [1]
        assert partial.metadata["shard_completion"]["coverage_mask"] == [True, False]

    def unexpected(*args: object, **kwargs: object) -> None:
        raise AssertionError("verified zarr shard was recomputed")

    monkeypatch.setattr(api, "run_tiles", unexpected)
    with mx.detect(da, out=store, shard=(0, 2), zarr_region=True, resume=True, **options) as resumed:
        assert resumed.metadata["resumed"] is True
    monkeypatch.undo()

    marker.unlink()
    with mx.detect(da, out=store, shard=(0, 2), zarr_region=True, resume=True, **options) as recomputed:
        assert not recomputed.metadata.get("resumed", False)
    assert marker.exists()

    # Changed science rotates the run and recomputes instead of reusing stale markers.
    changed = _options(min_duration=2)
    with mx.detect(da, out=store, shard=(0, 2), zarr_region=True, resume=True, **changed) as result:
        assert result.metadata["run_id"] != run_id
        assert not result.metadata.get("resumed", False)


def test_empty_zarr_shard_writes_verifiable_completion_marker(tmp_path: Path) -> None:
    da = _grid()
    mask = xr.DataArray(
        np.zeros((2, 4), dtype=bool), dims=("lat", "lon"), coords={"lat": da.lat, "lon": da.lon}
    )
    store = tmp_path / "empty.zarr"
    options = _options(mask=mask)
    mx.init_zarr_output(da, store, shard_count=2, **options)
    with mx.detect(da, out=store, shard=(0, 2), zarr_region=True, **options) as result:
        assert len(result.events) == 0
    marker = json.loads(shard_marker_path(store, 0, 2).read_text())
    assert marker["status"] == "complete"
    assert marker["n_events"] == 0
    with mx.open(store, allow_incomplete=True) as partial:
        assert partial.metadata["shard_completion"]["coverage_mask"] == [True, False]


def test_post_publish_pair_verification_restores_both_originals(tmp_path: Path) -> None:
    from marine_extremes.io.common import publish_staged_outputs

    destinations = [tmp_path / "events.nc", tmp_path / "clim.nc"]
    staged = [tmp_path / ".events.tmp.nc", tmp_path / ".clim.tmp.nc"]
    for destination, temporary in zip(destinations, staged, strict=True):
        destination.write_bytes(b"original " + destination.name.encode())
        temporary.write_bytes(b"replacement " + destination.name.encode())

    def reject_published_pair() -> None:
        raise OSError("simulated post-publish verification failure")

    with pytest.raises(OSError, match="post-publish verification"):
        publish_staged_outputs(zip(staged, destinations, strict=True), verify=reject_published_pair)
    for destination in destinations:
        assert destination.read_bytes() == b"original " + destination.name.encode()
    assert not list(tmp_path.glob("*.old.*"))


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


def test_init_zarr_resume_validates_shard_count_and_companion_integrity(tmp_path: Path) -> None:
    da = _grid()
    store = tmp_path / "grid.zarr"
    options = _options()
    mx.init_zarr_output(da, store, shard_count=2, **options)
    with pytest.raises(ValueError, match="shard_count"):
        mx.init_zarr_output(da, store, shard_count=3, resume=True, **options)
    with pytest.raises(ValueError, match="event"):
        mx.init_zarr_output(da, store, shard_count=2, resume=True, **_options(event="low"))

    with mx.detect(da, out=store, shard=(0, 2), zarr_region=True, **options):
        pass
    marker = json.loads(shard_marker_path(store, 0, 2).read_text())
    companion = Path(marker["companion_parquet"])
    assert companion.is_file()
    # Corrupt companion size: inspect_zarr_shards must flag shard 0 as mismatched.
    companion.write_bytes(b"short")
    with pytest.raises(ValueError, match="mismatched shards=\\[0\\]"):
        mx.open(store)


def test_sharded_minimal_provenance_reason_is_accurate(tmp_path: Path) -> None:
    da = _grid()
    out = tmp_path / "events.parquet"
    with mx.detect(da, out=out, shard=(0, 2), **_options(provenance="minimal")) as res:
        reason = res.metadata.get("hash_skipped_reason") or ""
        assert "minimal" in reason


def test_publish_staged_outputs_cleans_dangling_symlink(tmp_path: Path) -> None:
    from marine_extremes.io.common import publish_staged_outputs

    dangling = tmp_path / "dangling.parquet"
    dangling.symlink_to(tmp_path / "nonexistent_target.parquet")
    staged = tmp_path / ".staged.parquet"
    staged.write_bytes(b"payload")
    publish_staged_outputs([(staged, dangling)])
    assert dangling.is_file() and not dangling.is_symlink()
    assert dangling.read_bytes() == b"payload"
