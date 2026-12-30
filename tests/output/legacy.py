from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import xarray as xr


def _assert_same_events(left: Any, right: Any, label: str) -> None:
    left_arrow = left.events.to_arrow()
    right_arrow = right.events.to_arrow()
    assert left_arrow.schema.equals(right_arrow.schema), f"{label}: event schema differs"
    assert left_arrow.equals(right_arrow), f"{label}: event rows differ"
    pd.testing.assert_frame_equal(left.events.to_pandas(), right.events.to_pandas())
    xr.testing.assert_identical(left.events.count_map(), right.events.count_map())
    assert left.events.spatial_dims == right.events.spatial_dims
    assert left.events.spatial_shape == right.events.spatial_shape
    for dim, coord in right.events.spatial_coords.items():
        np.testing.assert_equal(
            np.asarray(left.events.spatial_coords[dim]), np.asarray(coord)
        )
