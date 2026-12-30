"""ME-06/ME-09: multi-file chronology, packed data, 2-D coordinates, and FD hygiene."""

from __future__ import annotations

import gc
import tempfile
from pathlib import Path

import numpy as np
import pytest
import xarray as xr
from hypothesis import given, settings
from hypothesis import strategies as st

import marine_extremes as mx
from marine_extremes.streaming import open_path_dataset
from tests.support.comparison import assert_result_equal
from tests.support.synthetic import make_data_array

pytestmark = pytest.mark.property


_EPOCHS = ("days", "hours", "seconds")


def _member(
    raw: np.ndarray,
    first_day: int,
    epoch_kind: str,
    scale: float,
    offset: float,
) -> xr.Dataset:
    nt, ny, nx = raw.shape
    days = first_day + np.arange(nt, dtype=np.int64)
    if epoch_kind == "days":
        time = days.astype(float)
        units = "days since 2000-01-01 00:00:00"
    elif epoch_kind == "hours":
        time = (days + 1).astype(float) * 24.0
        units = "hours since 1999-12-31 00:00:00"
    else:
        time = (days + 2).astype(float) * 86400.0
        units = "seconds since 1999-12-30 00:00:00"
    lat = np.linspace(-20, 20, ny)
    lon = np.linspace(100, 140, nx)
    decoded = raw.astype(np.float64) * scale + offset
    da = xr.DataArray(
        decoded,
        dims=("time", "lat", "lon"),
        coords={
            "time": time,
            "lat": lat,
            "lon": lon,
            "nav_lat": (("lat", "lon"), np.broadcast_to(lat[:, None], (ny, nx))),
            "nav_lon": (("lat", "lon"), np.broadcast_to(lon[None, :], (ny, nx))),
        },
        name="sst",
    )
    ds = da.to_dataset()
    ds.time.attrs = {"units": units, "calendar": "standard"}
    ds.time.encoding = {"dtype": "float64"}
    ds.sst.encoding = {
        "dtype": "int16",
        "scale_factor": scale,
        "add_offset": offset,
        "_FillValue": np.int16(-9999),
    }
    return ds


def _write_case(
    root: Path,
    lengths: list[int],
    epoch_kinds: list[str],
    scales: list[float],
    offsets: list[float],
) -> tuple[list[Path], xr.DataArray]:
    rng = np.random.default_rng(9182 + sum(lengths))
    raw = rng.integers(-300, 301, size=(sum(lengths), 2, 3), dtype=np.int16)
    paths = []
    members = []
    first = 0
    for i, (length, epoch, scale, offset) in enumerate(
        zip(lengths, epoch_kinds, scales, offsets, strict=True)
    ):
        member_scale = scale * (1.0 + 0.125 * i)
        member = _member(raw[first : first + length], first, epoch, member_scale, offset)
        path = root / f"{chr(122 - i)}-chronologically-{i:02d}.nc"
        member.to_netcdf(path, engine="netcdf4")
        paths.append(path)
        members.append(member)
        first += length
    oracle = xr.concat(members, dim="time")["sst"]
    time = xr.date_range("2000-01-01", periods=sum(lengths), freq="D", use_cftime=False)
    direct = make_data_array(oracle.values)
    direct = direct.assign_coords(time=time, lat=oracle.lat, lon=oracle.lon)
    return paths, direct


def _detect_options() -> dict:
    return {
        "event": "both",
        "baseline": mx.FixedThreshold(threshold_high=11.0, threshold_low=9.0, climatology=10.0),
        "min_duration": 1,
        "max_gap": 0,
        "working_dtype": "float64",
    }


@settings(max_examples=5)
@given(
    lengths=st.lists(st.integers(3, 6), min_size=2, max_size=6),
    data=st.data(),
)
def test_mixed_epoch_packed_files_match_sorted_concat_oracle(lengths, data):
    epoch_kinds = data.draw(st.lists(st.sampled_from(_EPOCHS), min_size=len(lengths), max_size=len(lengths)))
    scales = data.draw(st.lists(st.sampled_from([0.01, 0.02, 0.1]), min_size=len(lengths), max_size=len(lengths)))
    offsets = data.draw(st.lists(st.sampled_from([-5.0, 0.0, 10.0]), min_size=len(lengths), max_size=len(lengths)))
    with tempfile.TemporaryDirectory() as td:
        paths, direct = _write_case(Path(td), lengths, epoch_kinds, scales, offsets)
        permutation = data.draw(st.permutations(paths))
        members = [xr.open_dataset(path) for path in permutation]
        try:
            expected = xr.concat(members, dim="time").sortby("time").load()
            opened, _ = open_path_dataset(permutation)
            try:
                np.testing.assert_array_equal(opened.time.values, expected.time.values)
                np.testing.assert_array_equal(opened["sst"].values, expected["sst"].values)
                np.testing.assert_array_equal(opened.time.values, direct.time.values)
                normalized = opened["sst"].load().copy()
            finally:
                opened.close()
        finally:
            for member in members:
                member.close()
        with mx.detect(direct, **_detect_options()) as expected_result:
            with mx.detect(normalized, **_detect_options()) as actual:
                assert_result_equal(actual, expected_result)


@settings(max_examples=4)
@given(lengths=st.lists(st.integers(3, 6), min_size=2, max_size=6), data=st.data())
def test_path_permutation_is_invariant_for_shared_cf_units(lengths, data):
    with tempfile.TemporaryDirectory() as td:
        paths, direct = _write_case(
            Path(td),
            lengths,
            ["days"] * len(lengths),
            [0.01] * len(lengths),
            [10.0] * len(lengths),
        )
        permutation = data.draw(st.permutations(paths))
        opened, _ = open_path_dataset(permutation)
        try:
            np.testing.assert_array_equal(opened.time.values, direct.time.values)
            normalized = opened["sst"].load().copy()
        finally:
            opened.close()
        with mx.detect(direct, **_detect_options()) as expected:
            with mx.detect(normalized, **_detect_options()) as actual:
                assert_result_equal(actual, expected)


def _fd_count() -> int:
    return len(list(Path("/proc/self/fd").iterdir()))


@settings(max_examples=4)
@given(
    lengths=st.lists(st.integers(2, 4), min_size=2, max_size=5),
    n_cycles=st.integers(3, 7),
    data=st.data(),
)
def test_repeated_multifile_open_close_has_zero_fd_growth(lengths, n_cycles, data):
    n_files = len(lengths)
    units = [data.draw(st.sampled_from(["days", "hours"])) for _ in range(n_files)]
    scales = [data.draw(st.sampled_from([0.01, 0.02, 0.05])) for _ in range(n_files)]
    offsets = [data.draw(st.sampled_from([0.0, 10.0, -5.0])) for _ in range(n_files)]
    expected_time = sum(lengths)
    with tempfile.TemporaryDirectory() as td:
        paths, _ = _write_case(Path(td), lengths, units, scales, offsets)
        # One warm-up cycle stabilizes lazy runtime caches/imports before measuring FD delta.
        warm, _ = open_path_dataset(paths)
        try:
            _ = warm["sst"].isel(time=0).values
        finally:
            warm.close()
        gc.collect()
        before = _fd_count()
        for _ in range(n_cycles):
            opened, _ = open_path_dataset(paths)
            try:
                assert opened.sizes["time"] == expected_time
                _ = opened["sst"].isel(time=slice(0, min(2, expected_time))).values
            finally:
                opened.close()
        gc.collect()
        assert _fd_count() == before


@settings(max_examples=6)
@given(
    left=st.lists(st.integers(-50, 50), min_size=2, max_size=5, unique=True),
    right=st.lists(st.integers(-50, 50), min_size=2, max_size=5, unique=True),
    data=st.data(),
)
def test_duplicate_same_grid_timestamps_are_rejected(left, right, data):
    left = sorted(left)
    right = sorted(right)
    source = data.draw(st.sampled_from(["left", "right"]))
    target = data.draw(st.integers(0, len(right) - 1 if source == "left" else len(left) - 1))
    if source == "left":
        right[target] = data.draw(st.sampled_from(left))
    else:
        left[target] = data.draw(st.sampled_from(right))
    raw = np.arange(12 * (len(left) + len(right)), dtype=np.int16).reshape(-1, 3, 4) % 300 - 150
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        paths = []
        for name, times, values in (("a.nc", left, raw[: len(left)]), ("b.nc", right, raw[len(left) :])):
            member = _member(values, 0, "days", 0.01, 10.0)
            member = member.assign_coords(time=np.asarray(times, dtype=np.float64))
            member.time.encoding = {"units": "days since 2000-01-01", "calendar": "standard"}
            path = root / name
            member.to_netcdf(path, engine="netcdf4")
            paths.append(path)
        permutation = data.draw(st.permutations(paths))
        with pytest.raises(ValueError, match="duplicate|overlap|monotonic|increasing"):
            opened, _ = open_path_dataset(permutation)
            opened.close()


@settings(max_examples=6)
@given(
    times=st.lists(st.integers(-50, 50), min_size=3, max_size=7, unique=True),
    first=st.integers(0, 6),
    second=st.integers(0, 6),
)
def test_intramember_nonmonotonic_timestamps_are_rejected(times, first, second):
    times = sorted(times)
    first %= len(times)
    second %= len(times)
    if first == second:
        second = (second + 1) % len(times)
    times[first], times[second] = times[second], times[first]
    raw = np.arange(12 * len(times), dtype=np.int16).reshape(len(times), 3, 4) % 300 - 150
    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / "broken.nc"
        member = _member(raw, 0, "days", 0.01, 10.0).assign_coords(time=np.asarray(times, dtype=np.float64))
        member.time.encoding = {"units": "days since 2000-01-01", "calendar": "standard"}
        member.to_netcdf(path, engine="netcdf4")
        with pytest.raises(ValueError, match="monotonic|increasing|order"):
            opened, _ = open_path_dataset([path])
            opened.close()
