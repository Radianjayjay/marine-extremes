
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

# From test_v1_m1_safety_provenance_resume.py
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
