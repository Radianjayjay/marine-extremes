"""Exact event, CSR and grid comparisons across storage and execution paths."""

import numpy as np
import pandas as pd
import xarray as xr


def assert_catalog_equal(actual, expected, *, strict=False) -> None:
    """Compare the complete public event-table and CSR identity of two catalogs."""
    if strict:
        pd.testing.assert_frame_equal(actual.to_pandas(), expected.to_pandas(), check_exact=True)
    else:
        # On-disk adapters may represent calendar dates as strings instead of cftime.
        actual_frame = actual.to_pandas().reset_index(drop=True)
        expected_frame = expected.to_pandas().reset_index(drop=True)
        for column in ("date_start", "date_end", "date_peak"):
            if column in actual_frame:
                actual_frame[column] = actual_frame[column].astype(str)
                expected_frame[column] = expected_frame[column].astype(str)
        pd.testing.assert_frame_equal(
            actual_frame,
            expected_frame,
            check_exact=True,
            check_dtype=False,
            check_categorical=False,
        )
    np.testing.assert_array_equal(actual.grid_offsets, expected.grid_offsets)
    assert actual.spatial_dims == expected.spatial_dims
    assert actual.spatial_shape == expected.spatial_shape
    for dim in actual.spatial_dims:
        np.testing.assert_array_equal(actual.spatial_coords[dim], expected.spatial_coords[dim])


def assert_result_equal(actual, expected, *, grids: bool = True, strict: bool = False) -> None:
    """Compare events and all grids on either an opened or in-memory result."""
    assert_catalog_equal(actual.events, expected.events, strict=strict)
    if not grids:
        return
    actual_grids = actual.grids if hasattr(actual, "grids") else vars(actual)
    expected_grids = expected.grids if hasattr(expected, "grids") else vars(expected)
    actual_grids = {k: v for k, v in actual_grids.items() if isinstance(v, (xr.DataArray, xr.Dataset))}
    expected_grids = {k: v for k, v in expected_grids.items() if isinstance(v, (xr.DataArray, xr.Dataset))}
    assert set(actual_grids) == set(expected_grids)
    for name in expected_grids:
        left = actual_grids[name]
        right = expected_grids[name]
        assert type(left) is type(right), name
        if isinstance(right, xr.DataArray):
            assert left.dims == right.dims, name
            np.testing.assert_array_equal(left.values, right.values, err_msg=name)
        if strict or isinstance(right, xr.Dataset):
            xr.testing.assert_equal(left, right)
