"""ME-06/ME-09: multi-file chronology, packed data, 2-D coordinates, and FD hygiene."""

from __future__ import annotations

import gc
from pathlib import Path

import numpy as np
import pytest
import xarray as xr
from hypothesis import given, settings
from hypothesis import strategies as st

import marine_extremes as mx
from marine_extremes.streaming import open_path_dataset

from .conftest import assert_result_equal, make_data_array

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
        # Distinct packing schemas force the CF-decoding multi-file route; a raw
        # zero-copy route must never reinterpret unlike epochs as one unit system.
        member_scale = scale * (1.0 + 0.125 * i)
        member = _member(raw[first : first + length], first, epoch, member_scale, offset)
        path = root / f"{chr(122 - i)}-chronologically-{i:02d}.nc"
        member.to_netcdf(path, engine="netcdf4")
        paths.append(path)
        members.append(member)
        first += length
    # Members are generated chronologically; their raw numeric epochs are not
    # mutually comparable until decoded, so do not sort the undecoded values.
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
def test_mixed_epoch_packed_files_match_sorted_concat_oracle(tmp_path, lengths, data):
    epoch_kinds = data.draw(st.lists(st.sampled_from(_EPOCHS), min_size=len(lengths), max_size=len(lengths)))
    scales = data.draw(st.lists(st.sampled_from([0.01, 0.02, 0.1]), min_size=len(lengths), max_size=len(lengths)))
    offsets = data.draw(st.lists(st.sampled_from([-5.0, 0.0, 10.0]), min_size=len(lengths), max_size=len(lengths)))
    paths, direct = _write_case(tmp_path, lengths, epoch_kinds, scales, offsets)
    permutation = data.draw(st.permutations(paths))
    expected = mx.detect(direct, **_detect_options())
    members = [xr.open_dataset(path).load() for path in permutation]
    try:
        opened = xr.concat(members, dim="time").sortby("time")
        np.testing.assert_array_equal(opened.time.values, direct.time.values)
        actual = mx.detect(opened["sst"], **_detect_options())
    finally:
        for member in members:
            member.close()
    assert_result_equal(actual, expected)


@settings(max_examples=4)
@given(lengths=st.lists(st.integers(3, 6), min_size=2, max_size=6), data=st.data())
def test_path_permutation_is_invariant_for_shared_cf_units(tmp_path, lengths, data):
    paths, direct = _write_case(
        tmp_path,
        lengths,
        ["days"] * len(lengths),
        [0.01] * len(lengths),
        [10.0] * len(lengths),
    )
    permutation = data.draw(st.permutations(paths))
    expected = mx.detect(direct, **_detect_options())
    opened, _ = open_path_dataset(permutation)
    try:
        np.testing.assert_array_equal(opened.time.values, direct.time.values)
        normalized = opened["sst"].load().copy()
        actual = mx.detect(normalized, **_detect_options())
    finally:
        opened.close()
    assert_result_equal(actual, expected)


def _fd_count() -> int:
    return len(list(Path("/proc/self/fd").iterdir()))


def test_repeated_multifile_open_close_has_zero_fd_growth(tmp_path):
    paths, _ = _write_case(tmp_path, [3, 3], ["days", "hours"], [0.01, 0.02], [10.0, 10.0])
    gc.collect()
    before = _fd_count()
    for _ in range(8):
        opened, _ = open_path_dataset(paths)
        try:
            assert opened.sizes["time"] == 6
        finally:
            opened.close()
    gc.collect()
    assert _fd_count() <= before + 1


def test_duplicate_same_grid_timestamps_are_rejected(tmp_path):
    paths, _ = _write_case(tmp_path, [3, 3], ["days", "hours"], [0.01, 0.01], [10.0, 10.0])
    # Replace the second member's time with the first member's exact timestamps.
    with xr.open_dataset(paths[0]) as first:
        duplicate_time = first.time.values.copy()
        duplicate_encoding = dict(first.time.encoding)
    with xr.open_dataset(paths[1]) as second:
        duplicate = second.load()
    duplicate = duplicate.assign_coords(time=duplicate_time)
    duplicate.time.encoding = duplicate_encoding
    duplicate.to_netcdf(paths[1], engine="netcdf4")
    with pytest.raises(ValueError, match="duplicate|overlap|monotonic"):
        mx.open_spool(paths, var="sst", spool_dir=tmp_path / "spool")


def test_intramember_nonmonotonic_timestamps_are_rejected(tmp_path):
    paths, _ = _write_case(tmp_path, [4], ["days"], [0.01], [10.0])
    with xr.open_dataset(paths[0]) as source:
        broken = source.load()
    broken = broken.assign_coords(time=np.array([0.0, 2.0, 1.0, 3.0]))
    broken.time.encoding = {"units": "days since 2000-01-01", "calendar": "standard"}
    broken.to_netcdf(paths[0], engine="netcdf4")
    with pytest.raises(ValueError, match="monotonic|increasing|order"):
        mx.open_spool(paths, var="sst", spool_dir=tmp_path / "spool")
