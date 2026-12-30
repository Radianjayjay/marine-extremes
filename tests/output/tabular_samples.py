from __future__ import annotations

import numpy as np
import xarray as xr

import marine_extremes as mx

T = np.arange("2001-01-01", "2001-01-11", dtype="datetime64[D]")


def field(axis: str = "x", labels=(0, 1), values: float = 2.0) -> xr.DataArray:
    """Ten-day field that yields exactly one event per cell."""
    data = np.full((T.size, len(labels)), values, dtype=np.float64)
    return xr.DataArray(
        data, dims=("time", axis), coords={"time": T, axis: list(labels)}, name="sst"
    )


TH = mx.FixedThreshold(1)
