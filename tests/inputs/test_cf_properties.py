"""ME-10: CF time metadata are auxiliary variables, never scientific candidates."""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import pytest
import xarray as xr
from hypothesis import given, settings
from hypothesis import strategies as st

from marine_extremes.cf import cf_auxiliary_vars, select_dataset_var
from marine_extremes.mcp_server import inspect_dataset

pytestmark = pytest.mark.property


_NAMES = ("average_T1", "average_T2", "average_DT", "time_bnds")


def _dataset(shape: tuple[int, ...], selected: tuple[str, ...]) -> xr.Dataset:
    nt = shape[0]
    time = xr.date_range("2001-01-01", periods=nt, freq="D", use_cftime=True)
    spatial_dims = (("lat", "lon") if len(shape) == 3 else ("depth", "lat", "lon"))
    coords = {"time": time}
    for axis, dim in enumerate(spatial_dims, start=1):
        coords[dim] = np.arange(shape[axis])
    data = {"temp": (("time", *spatial_dims), np.arange(np.prod(shape), dtype=float).reshape(shape))}
    auxiliary_time = np.datetime64("2001-01-01") + np.arange(nt).astype("timedelta64[D]")
    if "average_T1" in selected:
        data["average_T1"] = ("time", auxiliary_time)
    if "average_T2" in selected:
        data["average_T2"] = ("time", auxiliary_time + np.timedelta64(1, "D"))
    if "average_DT" in selected:
        data["average_DT"] = ("time", np.full(nt, np.timedelta64(1, "D")))
    if "time_bnds" in selected:
        data["time_bnds"] = (("time", "nv"), np.arange(2 * nt).reshape(nt, 2))
    return xr.Dataset(data, coords=coords)


@settings(max_examples=50)
@given(
    shape=st.one_of(
        st.tuples(st.integers(2, 8), st.integers(1, 3), st.integers(1, 4)),
        st.tuples(st.integers(2, 8), st.integers(1, 2), st.integers(1, 3), st.integers(1, 4)),
    ),
    selected=st.lists(st.sampled_from(_NAMES), min_size=1, max_size=4, unique=True),
)
def test_random_cf_time_aux_never_becomes_primary(shape, selected):
    ds = _dataset(shape, tuple(selected))
    assert select_dataset_var(ds, var=None).name == "temp"
    assert set(selected) <= cf_auxiliary_vars(ds)


@settings(max_examples=10)
@given(
    shape=st.tuples(st.integers(2, 5), st.integers(1, 2), st.integers(1, 3)),
    selected=st.lists(st.sampled_from(_NAMES), min_size=1, max_size=4, unique=True),
)
def test_inspection_and_selection_agree_with_cf_auxiliary_metadata(shape, selected):
    ds = _dataset(shape, tuple(selected))
    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / "auxiliary.nc"
        ds.to_netcdf(path)
        info = inspect_dataset(str(path))
    assert info["recommended_var"] == "temp"
    assert select_dataset_var(ds, var=None).name == info["recommended_var"]
    assert "temp" in {item["name"] for item in info["data_vars"]}


@settings(max_examples=50)
@given(
    nt=st.integers(2, 12),
    second_rank=st.sampled_from([1, 2]),
    include_aux=st.booleans(),
)
def test_multiple_scientific_time_variables_are_ambiguous(nt, second_rank, include_aux):
    second_dims = ("time",) if second_rank == 1 else ("time", "depth")
    second_values = np.arange(nt if second_rank == 1 else nt * 2, dtype=float)
    if second_rank == 2:
        second_values = second_values.reshape(nt, -1)
    ds = xr.Dataset(
        {
            "temp": ("time", np.arange(nt, dtype=float)),
            "salt": (second_dims, second_values),
        },
        coords={"time": xr.date_range("2000-01-01", periods=nt, freq="D", use_cftime=True)},
    )
    if include_aux:
        ds["average_DT"] = ("time", np.full(nt, np.timedelta64(1, "D")))
    try:
        select_dataset_var(ds, var=None)
    except ValueError as exc:
        assert "multiple variables" in str(exc).lower()
    else:
        raise AssertionError("multiple scientific time-dependent variables must be rejected")
