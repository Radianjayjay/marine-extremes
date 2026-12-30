from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import xarray as xr

import marine_extremes as mx


@pytest.mark.l1
def test_buffered_outputs_refuse_oversized_grids(tmp_path: Path):
    t = pd.date_range("2000-01-01", "2004-12-31", freq="D")
    # 5. _BufferedGridWriter OOM guardrail on mat_detectc and npz
    big_da = xr.DataArray(
        np.zeros((t.size, 4, 4), dtype=np.float32),
        dims=("time", "lat", "lon"),
        coords={"time": t, "lat": np.arange(4.0), "lon": np.arange(4.0)},
    )
    for out_name, kw in (("oom.mat", {"mat_layout": "detectc"}), ("oom.npz", {})):
        with pytest.raises(MemoryError, match="Buffered output format"):
            mx.detect(big_da, out=tmp_path / out_name, memory_limit="100KB", **kw)
