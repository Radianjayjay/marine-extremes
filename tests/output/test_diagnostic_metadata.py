from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pandas as pd

import marine_extremes as mx


def test_crossed_threshold_counts_survive_reopen(tmp_path: Path):
    # R1: crossed_threshold_steps / degenerate_threshold_steps persist on disk across streaming formats (.nc, .mat v7.3, .zarr, .parquet)
    t = pd.date_range("2000-01-01", "2000-12-31", freq="D")
    ext_cross = mx.ExternalClimatology(
        seas=np.zeros(366, dtype=np.float64),
        thresh_high=np.full(366, -1.0, dtype=np.float64),
        thresh_low=np.full(366, 1.0, dtype=np.float64),
    )
    for fname, kw in (
        ("diag.nc", {}),
        ("diag_v73.mat", {"mat_layout": "v73"}),
        ("diag.zarr", {}),
        ("diag.parquet", {}),
    ):
        p = tmp_path / fname
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            with mx.detect(np.zeros(t.size), time=t, event="both", baseline=ext_cross, out=p, **kw) as r_w:
                assert r_w.metadata.get("crossed_threshold_steps") == t.size
        with mx.open(p) as r_re:
            assert r_re.metadata.get("crossed_threshold_steps") == t.size
