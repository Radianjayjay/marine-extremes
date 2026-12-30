from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

import marine_extremes as mx
from tests.support.synthetic import make_grid_da


def test_matlab_time_last_ndarray_and_pandas_series_inputs():
    dates = pd.date_range("2000-01-01", "2005-12-31", freq="D")
    rng = np.random.default_rng(17)
    arr_3d = 20.0 + rng.normal(0.0, 1.0, size=(3, 4, dates.size))  # MATLAB (lat, lon, time) order!
    res = mx.detect(arr_3d, time=dates, event="high")
    assert res.clim.shape == (3, 4, 366)

    s = pd.Series(arr_3d[0, 0, :], index=dates, name="sst")
    res_s = mx.detect(s, event="high")
    np.testing.assert_allclose(res_s.clim.values, res.clim.values[0, 0, :])


def test_float32_fast_path_and_squeeze_singleton_oisst_layout(tmp_path: Path):
    """Verify OISST-like (time, zlev=1, lat, lon) float32/int16 data uses compact f32 path cleanly."""
    rng = np.random.default_rng(808)
    dates = pd.date_range("2000-01-01", "2009-12-31", freq="D")
    nt = dates.size
    doy = dates.dayofyear.to_numpy()
    seas = (19.0 + 3.5 * np.sin(2.0 * np.pi * doy / 365.25))[:, None, None, None]
    noise = rng.normal(0.0, 0.6, size=(nt, 1, 3, 4))
    for t in range(1, nt):
        noise[t] = 0.8 * noise[t - 1] + 0.5 * noise[t]
    arr_f32 = (seas + noise).astype(np.float32)

    da_f32 = xr.DataArray(
        arr_f32,
        dims=("time", "zlev", "lat", "lon"),
        coords={"time": dates, "zlev": [0.0], "lat": [-30.0, -29.0, -28.0], "lon": [150.0, 151.0, 152.0, 153.0]},
        name="sst",
    )

    r_f32 = mx.detect(
        da_f32,
        event="both",
        squeeze_singleton="zlev",
        working_dtype="auto",
        intensity_dtype="float32",
    )
    r_f64 = mx.detect(
        da_f32.astype(np.float64),
        event="both",
        squeeze_singleton=True,
        working_dtype="float64",
    )

    assert r_f32.metadata["working_dtype"] == "float32"
    assert r_f32.intensity_ts.dtype == np.float32
    assert r_f32.clim.dims == ("lat", "lon", "doy")
    assert r_f64.clim.dims == ("lat", "lon", "doy")
    assert len(r_f32.events) == len(r_f64.events)
    np.testing.assert_allclose(r_f32.clim.values, r_f64.clim.values, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(r_f32.intensity_ts.values, r_f64.intensity_ts.values, rtol=1e-5, atol=1e-5)

    # Also test DetrendedBaseline & MovingBaseline under float32 fast path + streaming
    r_det_f32 = mx.detect(
        da_f32,
        event="both",
        baseline=mx.DetrendedBaseline("linear"),
        squeeze_singleton="zlev",
        intensity_dtype="float32",
        out=tmp_path / "f32_det.nc",
    )
    assert r_det_f32.intensity_ts.dtype == np.float32
    assert len(r_det_f32.events) > 10


def test_i4_cf_packed_int16_auto_float32(tmp_path: Path):
    da = make_grid_da()
    nc_in = tmp_path / "packed_int16.nc"
    da.to_dataset(name="sst").to_netcdf(
        nc_in,
        encoding={"sst": {"dtype": "int16", "scale_factor": 0.01, "add_offset": 20.0, "_FillValue": -32768}},
    )
    r = mx.detect(nc_in, var="sst", baseline=("2000-01-01", "2002-12-31"), working_dtype="auto")
    assert r.metadata["working_dtype"] == "float32"


def test_numpy_masked_array_preserves_missing_values_and_identity(tmp_path: Path) -> None:
    t = pd.date_range("2001-01-01", periods=8)
    mask = [False, True, True, True, True, True, True, False]
    masked_int = np.ma.array([2] * 8, mask=mask, dtype=np.int64)
    expected_f64 = masked_int.astype(np.float64).filled(np.nan)

    with (
        mx.detect(masked_int, time=t, baseline=mx.FixedThreshold(1.0), return_diagnostics=True) as r_ma,
        mx.detect(expected_f64, time=t, baseline=mx.FixedThreshold(1.0), return_diagnostics=True) as r_ref,
    ):
        assert len(r_ma.events) == 0
        np.testing.assert_array_equal(r_ma.valid_ts.values, [1, 0, 0, 0, 0, 0, 0, 1])
        np.testing.assert_array_equal(r_ma.valid_ts.values, r_ref.valid_ts.values)
        assert r_ma.metadata["input_hash"] == r_ref.metadata["input_hash"]

    # Float masked array combining mask and explicit NaN
    masked_f32 = np.ma.array([2.0, np.nan, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0], mask=[False, False, True, True, True, True, False, False], dtype=np.float32)
    with mx.detect(masked_f32, time=t, baseline=mx.FixedThreshold(1.0), return_diagnostics=True) as r_f32:
        assert len(r_f32.events) == 0
        np.testing.assert_array_equal(r_f32.valid_ts.values, [1, 0, 0, 0, 0, 0, 1, 1])

    # All-masked integer array
    all_masked = np.ma.array([2] * 8, mask=[True] * 8, dtype=np.int32)
    with mx.detect(all_masked, time=t, baseline=mx.FixedThreshold(1.0), return_diagnostics=True) as r_empty:
        assert len(r_empty.events) == 0
        np.testing.assert_array_equal(r_empty.valid_ts.values, np.zeros(8, dtype=np.uint8))

    # Normal control: unmasked integer MaskedArray produces one 8-day event and matches cached spool
    unmasked_int = np.ma.array([2] * 8, mask=[False] * 8, dtype=np.int64)
    cache_dir = tmp_path / "cache"
    with (
        mx.detect(unmasked_int, time=t, baseline=mx.FixedThreshold(1.0), return_diagnostics=True) as r_unmasked,
        mx.detect(unmasked_int, time=t, baseline=mx.FixedThreshold(1.0), return_diagnostics=True, cache_dir=cache_dir) as r_cached,
    ):
        assert len(r_unmasked.events) == 1
        assert r_unmasked.events.to_pandas()["duration"].tolist() == [8]
        assert len(r_cached.events) == 1
        assert r_cached.metadata["input_hash"] == r_unmasked.metadata["input_hash"]

    # Masked array with spool cache matches direct execution (no stale cache hit from unmasked)
    with mx.detect(masked_int, time=t, baseline=mx.FixedThreshold(1.0), return_diagnostics=True, cache_dir=cache_dir) as r_ma_cached:
        assert len(r_ma_cached.events) == 0
        np.testing.assert_array_equal(r_ma_cached.valid_ts.values, [1, 0, 0, 0, 0, 0, 0, 1])

    # Hidden values under masked entries in FixedThreshold, ExternalClimatology, and boolean mask= never leak.
    arr2 = np.full((8, 2), 2.0, dtype=np.float64)
    th_a = np.ma.array([1.0, 1.0], mask=[True, False])
    th_b = np.ma.array([3.0, 1.0], mask=[True, False])
    with (
        mx.detect(arr2, time=t, baseline=mx.FixedThreshold(th_a)) as ra,
        mx.detect(arr2, time=t, baseline=mx.FixedThreshold(th_b)) as rb,
    ):
        assert len(ra.events) == len(rb.events) == 1
        assert ra.metadata["baseline_hash"] == rb.metadata["baseline_hash"]

    seas2 = np.zeros((2, 366), dtype=np.float64)
    ext_a = np.ma.array(np.broadcast_to([[1.0], [1.0]], (2, 366)).copy(), mask=np.broadcast_to([[True], [False]], (2, 366)))
    ext_b = np.ma.array(np.broadcast_to([[3.0], [1.0]], (2, 366)).copy(), mask=np.broadcast_to([[True], [False]], (2, 366)))
    with (
        mx.detect(arr2, time=t, baseline=mx.ExternalClimatology(seas2, thresh_high=ext_a)) as ea,
        mx.detect(arr2, time=t, baseline=mx.ExternalClimatology(seas2, thresh_high=ext_b)) as eb,
    ):
        assert len(ea.events) == len(eb.events) == 1
        assert ea.metadata["baseline_hash"] == eb.metadata["baseline_hash"]

    m_a = np.ma.array([True, True], mask=[True, False])
    m_b = np.ma.array([False, True], mask=[True, False])
    with (
        mx.detect(arr2, time=t, mask=m_a, baseline=mx.FixedThreshold(1.0)) as ma,
        mx.detect(arr2, time=t, mask=m_b, baseline=mx.FixedThreshold(1.0)) as mb,
    ):
        assert len(ma.events) == len(mb.events) == 1
        assert ma.metadata["input_hash"] == mb.metadata["input_hash"]
