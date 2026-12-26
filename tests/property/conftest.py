"""Shared Hypothesis configuration and small, deterministic test helpers."""

from __future__ import annotations

import importlib.util
import json
import sys
import sysconfig
from importlib import metadata
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
from hypothesis import HealthCheck, Verbosity, settings


def _load_release_core() -> None:
    """Load the installed abi3 extension while testing the worktree's pure Python."""
    roots = [Path(sysconfig.get_paths()["platlib"]) / "marine_extremes"]
    try:
        dist = metadata.distribution("marine-extremes")
        direct_urls = [dist.locate_file(f) for f in dist.files or [] if str(f).endswith("direct_url.json")]
        for direct_url in direct_urls:
            source = json.loads(direct_url.read_text())["url"]
            if source.startswith("file://"):
                roots.append(Path(source[7:]) / "python" / "marine_extremes")
    except (KeyError, FileNotFoundError, metadata.PackageNotFoundError):
        pass
    for root in roots:
        for library in root.glob("_core*.so"):
            spec = importlib.util.spec_from_file_location("marine_extremes._core", library)
            if spec is not None and spec.loader is not None:
                module = importlib.util.module_from_spec(spec)
                sys.modules[spec.name] = module
                spec.loader.exec_module(module)
                return


_load_release_core()

settings.register_profile(
    "default",
    max_examples=25,
    deadline=None,
    verbosity=Verbosity.normal,
    suppress_health_check=[HealthCheck.too_slow],
    print_blob=True,
)
settings.register_profile("pure", parent=settings.get_profile("default"), max_examples=50)
settings.load_profile("default")


def pytest_collection_modifyitems(items: list) -> None:
    """Mark every property test so ``-m property`` works with strict markers."""
    for item in items:
        if Path(str(item.fspath)).is_relative_to(Path(__file__).parent):
            item.add_marker("property")


def make_data_array(values: np.ndarray, *, start: str = "2000-01-01") -> xr.DataArray:
    """Attach CF-like dimensions to a time-first array of rank one through four."""
    values = np.asarray(values)
    spatial_dims = ((), ("cell",), ("lat", "lon"), ("depth", "lat", "lon"))[values.ndim - 1]
    dims = ("time", *spatial_dims)
    coords = {"time": xr.date_range(start, periods=values.shape[0], freq="D", use_cftime=True)}
    for axis, dim in enumerate(spatial_dims):
        coords[dim] = np.arange(values.shape[axis + 1], dtype=np.int32)
    return xr.DataArray(values, dims=dims, coords=coords, name="sst")


def assert_catalog_equal(actual, expected) -> None:
    """Compare the complete public event-table and CSR identity of two catalogs."""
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


def assert_result_equal(actual, expected, *, grids: bool = True) -> None:
    """Compare events and all grids on either an opened or in-memory result."""
    assert_catalog_equal(actual.events, expected.events)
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
        assert left.dims == right.dims
        np.testing.assert_array_equal(left.values, right.values)
