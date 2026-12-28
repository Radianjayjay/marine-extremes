"""Cross-path checks and randomized tests against a separate interval algorithm."""

import sys
from itertools import groupby

import numpy as np
import pandas as pd
import pytest
import xarray as xr

import marine_extremes as mx
from scientific_oracle import (
    _assert_event_frames_close,
    _time_parts,
)
from synthetic_data import _base_series, _to_xarray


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

# From test_v1_m5_oracle_and_validator.py
def test_invariance_coordinate_flip_file_reorder_threads_and_sharding(tmp_path):
    times = list(pd.date_range("2000-01-01", "2002-12-31", freq="D"))
    nt = len(times)
    doy = np.array([_time_parts(t)[3] for t in times], dtype=float)
    rng = np.random.default_rng(91)
    arr = 18 + 3 * np.sin(2 * np.pi * doy / 365.25)[:, None, None] + rng.normal(0, 0.3, (nt, 2, 2))
    arr[300:312, 0, 0] += 5
    arr[500:509, 1, 1] -= 5
    da = xr.DataArray(arr, dims=("time", "lat", "lon"),
                      coords={"time": times, "lat": [10.0, 20.0], "lon": [120.0, 130.0]}, name="sst")
    base = mx.FixedBaseline("2000-01-01", "2002-12-31")
    ref = mx.detect(da, baseline=base, event="both")

    # Coordinate flip
    flipped = mx.detect(da.isel(lat=slice(None, None, -1), lon=slice(None, None, -1)), baseline=base, event="both")
    a = ref.events.to_pandas().sort_values(["lat", "lon", "index_start", "event_type"]).reset_index(drop=True)
    b = flipped.events.to_pandas().sort_values(["lat", "lon", "index_start", "event_type"]).reset_index(drop=True)
    assert len(a) == len(b) > 0
    for c in ("lat", "lon", "event_type", "duration", "index_start", "index_end"):
        assert a[c].tolist() == b[c].tolist()
    np.testing.assert_allclose(a["int_max"], b["int_max"], atol=1e-10)

    # Thread count 1 vs 4 (separate processes because Rayon's pool is global/one-shot)
    import os
    import subprocess

    script = (
        "import numpy as np, pandas as pd, xarray as xr, marine_extremes as mx;\n"
        "times = list(pd.date_range('2000-01-01', '2002-12-31', freq='D'))\n"
        "nt = len(times)\n"
        "doy = np.array([t.dayofyear for t in times], dtype=float)\n"
        "rng = np.random.default_rng(91)\n"
        "arr = 18 + 3*np.sin(2*np.pi*doy/365.25)[:, None, None] + rng.normal(0, 0.3, (nt, 2, 2))\n"
        "arr[300:312, 0, 0] += 5; arr[500:509, 1, 1] -= 5\n"
        "da = xr.DataArray(arr, dims=('time','lat','lon'), coords={'time': times, 'lat':[10.,20.], 'lon':[120.,130.]}, name='sst')\n"
        "r = mx.detect(da, baseline=mx.FixedBaseline('2000-01-01','2002-12-31'), event='both')\n"
        "df = r.events.to_pandas().sort_values(['lat','lon','index_start','event_type'])\n"
        "print(len(df), repr(df['duration'].tolist()), repr(df['int_cum'].tolist()))\n"
    )
    thread_outputs = []
    for nthreads in ("1", "4"):
        env = {**os.environ, "RAYON_NUM_THREADS": nthreads}
        out = subprocess.run([sys.executable, "-c", script], env=env, check=True, capture_output=True, text=True).stdout
        thread_outputs.append(out)
    assert thread_outputs[0] == thread_outputs[1]

    # Sharded vs unsharded events match
    outs = {}
    for shard in ((0, 2), (1, 2)):
        stem = tmp_path / f"shard_{shard[0]}.parquet"
        mx.detect(da, baseline=base, event="both", out=stem, shard=shard)
        outs[shard] = stem
    sharded = mx.open_shards([str(p) for p in sorted(tmp_path.glob("shard_*.shard_*.parquet"))])
    unsharded = ref.events
    assert len(sharded) == len(unsharded)
    # File reorder of shards must not change catalog rows/counts
    shards_rev = mx.open_shards([str(p) for p in sorted(tmp_path.glob("shard_*.shard_*.parquet"), reverse=True)])
    assert len(shards_rev) == len(sharded)

    # Lossless NetCDF round trip
    nc_path = tmp_path / "roundtrip.nc"
    ref.save(nc_path)
    with mx.open(nc_path) as reopened:
        pd.testing.assert_frame_equal(reopened.events.to_pandas(), ref.events.to_pandas(), check_exact=True)
        xr.testing.assert_equal(reopened.to_dataset(), ref.to_dataset())

# From test_v1_m5_oracle_and_validator.py
def test_invariance_cache_hit_cold_and_lossless_reopen(tmp_path):
    times, vals = _base_series(n_years=3, seed=101)
    da = _to_xarray(vals, times)
    base = mx.FixedBaseline("2000-01-01", "2002-12-31")
    cache_dir = tmp_path / "cache"
    cold = mx.detect(da, baseline=base, event="both", cache_dir=cache_dir)
    hit = mx.detect(da, baseline=base, event="both", cache_dir=cache_dir)
    assert len(cold.events) == len(hit.events)
    _assert_event_frames_close(cold.events.to_pandas(), hit.events.to_pandas())

    for ext in ("parquet", "nc", "zarr"):
        path = cold.save(tmp_path / f"o.{ext}")
        with mx.open(path) as reopened:
            pd.testing.assert_frame_equal(reopened.events.to_pandas(), cold.events.to_pandas(), check_exact=True)
            if ext != "parquet":
                xr.testing.assert_equal(reopened.to_dataset(), cold.to_dataset())
