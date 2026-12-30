from __future__ import annotations

import logging
from pathlib import Path

import marine_extremes as mx
from tests.support.synthetic import make_sst_sic_grid


def test_progress_logging_and_timing_breakdown(tmp_path: Path, capsys, caplog, monkeypatch) -> None:
    """progress=True emits stderr + logger output and populates metadata['timing_breakdown']."""
    sst_da, _ = make_sst_sic_grid(start="2001-01-01", end="2003-12-31", n_lat=6, n_lon=4)
    monkeypatch.setattr("marine_extremes.api.estimate_max_tile_pixels", lambda *a, **k: 8)
    out_nc = tmp_path / "timed.nc"

    with caplog.at_level(logging.INFO, logger="marine_extremes"):
        with mx.detect(sst_da, event="high", out=out_nc, progress=True) as res:
            tb = res.metadata["timing_breakdown"]
            expected_keys = {
                "io_strategy",
                "n_tiles",
                "preread_sec",
                "io_sec",
                "prep_sec",
                "compute_sec",
                "write_sec",
                "total_sec",
            }
            assert set(tb.keys()) == expected_keys
            assert tb["io_strategy"] == "tile"
            assert tb["n_tiles"] == 3
            for k in ("preread_sec", "io_sec", "prep_sec", "compute_sec", "write_sec", "total_sec"):
                assert isinstance(tb[k], (int, float)) and tb[k] >= 0.0

    err = capsys.readouterr().err
    assert "[marine_extremes] io_strategy=tile n_tiles=3" in err
    assert "[marine_extremes] tile 1/3" in err
    assert "[marine_extremes] tile 3/3" in err
    assert "[marine_extremes] done total=" in err
    assert any("io_strategy=tile n_tiles=3" in rec.message for rec in caplog.records)

    with mx.open(out_nc) as reopened:
        assert isinstance(reopened.metadata.get("timing_breakdown"), dict)
        assert reopened.metadata["timing_breakdown"]["n_tiles"] == 3
