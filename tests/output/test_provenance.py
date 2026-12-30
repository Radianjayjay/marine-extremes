
from pathlib import Path

import numpy as np
import xarray as xr

import marine_extremes as mx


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


def test_sharded_minimal_zarr_skips_chunk_walk_and_in_place_updates(tmp_path, monkeypatch):
    import os

    from marine_extremes import spool_cache

    src = tmp_path / "sst.zarr"
    _grid().to_zarr(src, consolidated=False)
    chunk = next(p for p in (src / "sst").rglob("*") if p.is_file() and not p.name.startswith((".", "zarr.")))
    walk = spool_cache.os.walk

    def guarded(path, *args, **kwargs):
        assert path != src
        return walk(path, *args, **kwargs)

    def hashes():
        with mx.detect(src, shard=(0, 2), **_options()) as full:
            full_hash = full.metadata["experiment_hash"]
        with monkeypatch.context() as patch:
            patch.setattr(spool_cache.os, "walk", guarded)
            with mx.detect(src, shard=(0, 2), **_options(provenance="minimal")) as small:
                return full_hash, small.metadata["experiment_hash"]

    full, small = hashes()
    os.utime(chunk, (1, 1))
    updated, unchanged = hashes()
    assert full != updated
    assert small and small == unchanged


def test_minimal_zarr_region_init_matches_worker(tmp_path):
    src, out = tmp_path / "sst.zarr", tmp_path / "region.zarr"
    _grid().to_zarr(src, consolidated=False)
    opts = _options(provenance="minimal")
    mx.init_zarr_output(src, out, shard_count=2, **opts)
    with mx.detect(src, out=out, shard=(0, 2), zarr_region=True, **opts) as result:
        assert result.metadata["experiment_hash"] and result.metadata["input_hash"] is None
