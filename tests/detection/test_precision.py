"""Threshold ties must survive CF decoding before the working buffer is selected."""

import numpy as np
import pytest
import xarray as xr

import marine_extremes as mx
from marine_extremes.streaming import open_path_dataset


def _packed():
    return xr.DataArray(
        np.full((10, 2), 148, dtype=np.int16),
        dims=("time", "station"),
        coords={"time": np.arange("2000-01-01", "2000-01-11", dtype="datetime64[D]")},
        name="oxygen",
        attrs={"scale_factor": np.float32(0.01), "_FillValue": np.int16(-999)},
    )


@pytest.mark.l1
@pytest.mark.parametrize("strategy", ["preread", "tile", "transpose_spool"])
def test_default_precision_preserves_threshold_decision(tmp_path, strategy):
    path = tmp_path / "oxygen.nc"
    _packed().to_netcdf(path)
    exact = float(np.float32(0.01)) * 148
    rounded = float(np.float32(exact))
    assert exact < rounded
    options = dict(
        var="oxygen", io_strategy=strategy, event="high", compat="m_mhw",
        baseline=mx.FixedThreshold(threshold_high=(exact + rounded) / 2, climatology=1.0),
    )
    plan_default = mx.plan(path, **options)
    assert plan_default.decoded_dtype == "float64"
    assert plan_default.working_dtype == "float32"
    with mx.detect(path, **options) as result:
        assert len(result.events) == 2
        assert result.metadata["working_dtype"] == "float32"
        for key in ("decoded_dtype", "compute_dtype", "clim_dtype", "intensity_dtype", "events_dtype"):
            assert result.metadata[key] == "float64"
    plan_f64 = mx.plan(path, working_dtype="float64", **options)
    assert plan_f64.decoded_dtype == plan_f64.working_dtype == "float64"
    with mx.detect(path, working_dtype="float64", **options) as result:
        assert len(result.events) == 0
        for key in ("decoded_dtype", "working_dtype", "compute_dtype", "clim_dtype", "intensity_dtype", "events_dtype"):
            assert result.metadata[key] == "float64"


@pytest.mark.parametrize("storage", ["multi", "zarr"])
def test_double_unpack_with_offset_and_missing_data(tmp_path, storage):
    values = _packed()
    values.attrs["add_offset"] = np.float32(0.1)
    values[0, 0] = -999
    if storage == "multi":
        source = [tmp_path / "a.nc", tmp_path / "b.nc"]
        values[:5].to_netcdf(source[0])
        values[5:].to_netcdf(source[1])
    else:
        pytest.importorskip("zarr")
        source = tmp_path / "data.zarr"
        values.to_dataset().to_zarr(source, consolidated=False)
    ds, _ = open_path_dataset(source)
    with ds:
        data = ds.oxygen.values
        assert data.dtype == np.float64
        assert np.isnan(data[0, 0])
        np.testing.assert_array_equal(data.ravel()[1:], float(ds.oxygen.encoding["scale_factor"]) * 148
                                      + float(ds.oxygen.encoding["add_offset"]))


def test_predecoded_float32_has_distinct_source_and_working_precision(tmp_path):
    data = _packed().astype("float32")
    data.attrs.clear()
    with mx.open_spool(data, spool_dir=tmp_path) as spool:
        assert spool.tile_dtype == np.float32
        with mx.detect(spool, baseline=mx.FixedThreshold(threshold_high=145, climatology=120)) as result:
            assert result.metadata["decoded_dtype"] == "float32"
            assert result.metadata["working_dtype"] == "float32"
    with mx.open_spool(data, working_dtype="float64", spool_dir=tmp_path) as spool:
        assert spool.tile_dtype == np.float64
        with mx.detect(spool, working_dtype="float64", baseline=mx.FixedThreshold(threshold_high=145, climatology=120)) as result:
            assert result.metadata["decoded_dtype"] == "float32"
            assert result.metadata["working_dtype"] == "float64"


def test_high_offset_low_dispersion_standardized_anomaly_and_event_std() -> None:
    import math

    import pandas as pd

    t = pd.date_range("2001-01-01", periods=8)
    expected_z_alt = np.array([-1.0, 1.0] * 4, dtype=np.float64)

    # 1. Large offset where ULP(1e16) == 2.0
    v_large = np.array([1e16, 1e16 + 2.0] * 4, dtype=np.float64)
    with mx.detect(
        v_large, time=t, baseline=mx.FixedThreshold(0.01), working_dtype="float64", return_diagnostics=True
    ) as res:
        np.testing.assert_allclose(res.standardized_anomaly_ts.values, expected_z_alt, rtol=0.0, atol=1e-12)
        df = res.events.to_pandas()
        np.testing.assert_allclose(df["int_std"].values, [math.sqrt(8.0 / 7.0)], rtol=1e-12, atol=0.0)

    # 2. Adjacent float64 values at magnitude 1.0
    nxt = float(np.nextafter(1.0, 2.0))
    v_adj = np.array([1.0, nxt] * 4, dtype=np.float64)
    with mx.detect(
        v_adj, time=t, baseline=mx.FixedThreshold(0.01), working_dtype="float64", return_diagnostics=True
    ) as res:
        np.testing.assert_allclose(res.standardized_anomaly_ts.values, expected_z_alt, rtol=0.0, atol=1e-12)
        df = res.events.to_pandas()
        expected_std = float(np.std(v_adj - v_adj[0], ddof=1))
        np.testing.assert_allclose(df["int_std"].values, [expected_std], rtol=1e-12, atol=0.0)

    # 3. Constant event at large offset must have exact 0.0 variance and std
    v_const = np.full(8, 1e15 + 0.25, dtype=np.float64)
    with mx.detect(
        v_const, time=t, baseline=mx.FixedThreshold(0.01), working_dtype="float64", return_diagnostics=True
    ) as res:
        df = res.events.to_pandas()
        assert df["int_var"].iloc[0] == 0.0
        assert df["int_std"].iloc[0] == 0.0
        assert np.all(np.isnan(res.standardized_anomaly_ts.values))

    # 4. Translation invariance under large constant shift
    base = np.array([2.0, 3.0, 5.0, 4.0, 2.0, 3.0, 5.0, 4.0], dtype=np.float64)
    shifted = base + 1e12
    with (
        mx.detect(base, time=t, baseline=mx.FixedThreshold(0.01), working_dtype="float64", return_diagnostics=True) as r0,
        mx.detect(shifted, time=t, baseline=mx.FixedThreshold(0.01), working_dtype="float64", return_diagnostics=True) as r1,
    ):
        np.testing.assert_allclose(
            r1.standardized_anomaly_ts.values, r0.standardized_anomaly_ts.values, rtol=1e-11, atol=1e-11
        )
        np.testing.assert_allclose(
            r1.events.to_pandas()["int_std"].values, r0.events.to_pandas()["int_std"].values, rtol=1e-11, atol=1e-11
        )
