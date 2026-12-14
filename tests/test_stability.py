"""Cross-path checks and randomized tests against a separate interval algorithm."""

from itertools import groupby

import numpy as np
import pandas as pd
import pytest
import xarray as xr

import marine_extremes as mx


@pytest.mark.parametrize("kind", ["fixed", "moving", "detrended", "threshold", "external"])
@pytest.mark.parametrize("calendar,frequency", [
    ("standard", "daily"), ("noleap", "daily"), ("360_day", "daily"), ("standard", "monthly"),
])
def test_detection_path_matrix(tmp_path, kind, calendar, frequency):
    """The same science settings must survive masks, preloading, cache hits and two shards."""
    monthly = frequency == "monthly"
    dates = xr.date_range("1999-01-01", "2002-12-30", freq="MS" if monthly else "D", calendar=calendar)
    rng = np.random.default_rng(871)
    values = rng.normal(size=(len(dates), 2, 3)).astype("float32")
    values[8:16] += 7
    values[26:34] -= 7
    values[:, 1, 0] = np.nan
    da = xr.DataArray(values, dims=("time", "y", "x"), coords={
        "time": dates, "y": [0, 1], "x": [0, 1, 2], "lat": (("y", "x"), [[5, 6, 8], [0, 1, 2]]),
        "lon": (("y", "x"), [[174, 178, 179], [-179, -175, 12]]),
    })
    keep = rng.random(da.shape) > .03
    region = {"lon": [170, -170]}
    if kind == "external":
        baseline = mx.ExternalClimatology.from_dataset(mx.compute_climatology(da, freq=frequency, mask=keep))
    else:
        baseline = {
            "fixed": mx.FixedBaseline(), "moving": mx.MovingBaseline(window_years=3),
            "detrended": mx.DetrendedBaseline(), "threshold": mx.FixedThreshold(1, -1),
        }[kind]
    options = dict(event="both", baseline=baseline, freq=frequency, min_duration=2)
    inputs = dict(mask=keep, region=region)
    suffix = {"noleap": "nc", "360_day": "zarr"}.get(calendar, "npz" if monthly else "mat")
    with mx.detect(da, io_strategy="tile", return_diagnostics=True, **inputs, **options) as ref:
        assert len(ref.events) and not ref.valid_ts.values[1, 2].any()
        with mx.detect(da, io_strategy="preread", return_diagnostics=True, **inputs, **options) as ram:
            for name, field in vars(ref).items():
                if isinstance(field, (xr.DataArray, xr.Dataset)):
                    xr.testing.assert_equal(field, getattr(ram, name))
            pd.testing.assert_frame_equal(ref.events.to_pandas(), ram.events.to_pandas(), check_exact=True)
        path = ref.save(tmp_path / f"grid.{suffix}")
        with mx.open(path) as disk:
            for name, field in vars(ref).items():
                if isinstance(field, xr.DataArray):
                    restored = getattr(disk, name)
                    assert restored.dims == field.dims
                    np.testing.assert_array_equal(restored.values, field.values)
            xr.testing.assert_equal(disk.events.count_map(), ref.events.count_map())
        for rank in range(2):
            with mx.open_spool(da, cache_dir=tmp_path / "cache", **inputs) as spool:
                assert spool.cache_hit == bool(rank)
                mx.detect(spool, shard=(rank, 2), out=tmp_path / "events.parquet", **options).close()
        combined = mx.open_shards(tmp_path)
        np.testing.assert_array_equal(combined.grid_offsets, ref.events.grid_offsets)
        xr.testing.assert_equal(combined.count_map(), ref.events.count_map())
        pd.testing.assert_frame_equal(combined.to_pandas(), ref.events.to_pandas(), check_exact=True)


def _intervals(flags, minimum, gap):
    """Keep qualifying runs, then join neighbors separated by at most gap steps."""
    spans = []
    for above, group in groupby(enumerate(flags), key=lambda item: item[1]):
        indices = [i for i, _ in group]
        if not above or len(indices) < minimum:
            continue
        start, end = indices[0], indices[-1]
        if spans and start - spans[-1][1] - 1 <= gap:
            start = spans.pop()[0]
        spans.append((start, end))
    return spans


@pytest.mark.parametrize("seed", range(12))
@pytest.mark.parametrize("compat", ["standard", "m_mhw"])
def test_random_events_match_independent_intervals(seed, compat):
    rng = np.random.default_rng(seed)
    n = int(rng.integers(40, 180))
    data = rng.integers(-2, 3, size=(n, 8)).astype(float)
    data[:, 0] = np.nan
    data[:7, 1], data[-7:, 2] = 2, -2
    keep = rng.random(data.shape) > .08
    minimum, gap = 1 + seed % 4, seed // 4
    time = pd.date_range("2000-01-01", periods=n)
    with mx.detect(data, time=time, event="both", baseline=mx.FixedThreshold(1, -1), mask=keep,
                   min_duration=minimum, max_gap=gap, compat=compat, return_diagnostics=True) as r:
        frame = r.events.to_pandas()
        valid = keep & np.isfinite(data)
        np.testing.assert_array_equal(r.valid_ts, valid.T)
        for side, signed in (("high", data), ("low", -data)):
            exceeds = valid & ((signed > 1) if compat == "standard" else (signed >= 1))
            np.testing.assert_array_equal(getattr(r, f"exceedance_{side}_ts"), exceeds.T)
            membership = np.zeros_like(exceeds.T)
            expected = []
            for pixel, flags in enumerate(exceeds.T):
                for start, end in _intervals(flags, minimum, gap):
                    membership[pixel, start:end + 1] = True
                    expected.append((pixel, start, end, end - start + 1))
            rows = frame.loc[frame.event_type == side, ["pixel_idx", "index_start", "index_end", "duration"]]
            assert list(rows.itertuples(index=False, name=None)) == expected
            np.testing.assert_array_equal(getattr(r, f"event_{side}_ts"), membership)
