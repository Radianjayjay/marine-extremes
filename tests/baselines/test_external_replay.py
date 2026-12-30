from __future__ import annotations

import numpy as np
import pytest
import xarray as xr

import marine_extremes as mx
from marine_extremes import _core
from tests.support.synthetic import make_series


def _monthly(start, values):
    times = np.arange(f"{start}", f"{start + len(values)}", dtype="datetime64[M]")
    return xr.DataArray(np.repeat(values, 12), dims="time", coords={"time": times}, name="sst")


def test_external_shrink_preserves_2005_and_detects_full_year():
    ref = _monthly(2005, np.arange(10.0))
    base = mx.MovingBaseline(window_years=31, center=True, boundary="shrink", clim_data=ref)
    with mx.detect(_monthly(2015, [8.15]), baseline=base, freq="monthly", return_valid_count=True) as result:
        np.testing.assert_array_equal(result.n_valid, 10)
        np.testing.assert_allclose(result.clim, 4.5)
        np.testing.assert_allclose(result.thresh_high, 8.1)
        assert result.events.to_pandas().duration.tolist() == [12]


@pytest.mark.parametrize(
    "year,width,center,boundary,selected",
    [
        (2004, 6, True, "shrink", [0, 1, 2]),
        (2015, 6, True, "shrink", [8, 9]),
        (2035, 27, False, "shrink", [4, 5, 6, 7, 8, 9]),
        (2004, 100_000, False, "shrink", []),
        (2100, 31, True, "shrink", []),
        (2100, 2**31 - 1, True, "shrink", list(range(10))),
        (2100, 4, False, "clamp", [6, 7, 8, 9]),
        (1900, 4, True, "clamp", [0, 1, 2, 3]),
    ],
)
def test_external_year_membership_std(year, width, center, boundary, selected):
    base = mx.MovingBaseline(
        window_years=width, center=center, boundary=boundary, clim_data=_monthly(2005, np.arange(10.0))
    )
    with mx.detect(
        _monthly(year, [20.0]),
        baseline=base,
        freq="monthly",
        return_valid_count=True,
        threshold_method="std",
        std_high=1.5,
    ) as result:
        np.testing.assert_array_equal(result.n_valid, len(selected))
        if not selected:
            assert np.isnan(result.clim.values).all()
            assert np.isnan(result.thresh_high.values).all()
            assert len(result.events) == 0
        else:
            np.testing.assert_allclose(result.clim, np.mean(selected))
            np.testing.assert_allclose(result.thresh_high, np.mean(selected) + 1.5 * np.std(selected, ddof=1))


@pytest.mark.parametrize("order", ["linear", "quadratic"])
@pytest.mark.parametrize("deseasonalize", [False, True])
def test_replay_masked_subset_on_later_steps(order, deseasonalize):
    t = np.arange(84)
    doys = (t % 12 + 1).astype(np.uint16)
    fit = ((t >= 6) & (t < 64)).astype(np.uint8)
    values = np.tile(15.0 + 0.02 * t + 0.002 * t**2 + np.sin(doys.astype(float)), (4, 1))
    values[0, 10:20] = np.nan
    values[1] = np.nan
    values[2, 45:62] = np.nan
    values[3, 7:64] = np.nan  # Only one valid point in the fit period.
    active = np.array([0, 2, 3], dtype=np.int64)
    # One sample per month makes the climatology equal to the corrected last year.
    plan = _core.FixedPlan(
        np.full(12, 2006, dtype=np.int32),
        doys[-12:],
        np.ones(12, dtype=np.uint8),
        12,
        0.9,
        0.1,
        0,
        1,
        0.0,
        "type7",
        "window_direct",
        "omit",
        fit_mask=fit,
        full_doys=doys,
        detrend_order=order,
        deseasonalize=deseasonalize,
        clim_slice_start=72,
        det_doys=doys[-12:],
        det_slice_start=72,
    )
    tile = plan.run_detrended_tile(values, active, 4, indexed_rows=True, return_clim=True)
    replay = {}
    seas, _, _, coeffs, _ = plan.compute_detrended_climatology(values[active], replay_out=replay)
    assert coeffs.shape == (3, 3)
    np.testing.assert_array_equal(coeffs, tile["trend"])
    np.testing.assert_array_equal(seas, tile["clim"])
    for key, column in replay.items():
        assert column.shape == (3,)
        np.testing.assert_array_equal(column, tile[key])

    valid = np.isfinite(values[active]) & (fit != 0)
    np.testing.assert_array_equal(replay["trend_n_fit"], valid.sum(axis=1))
    for p in range(2):
        assert replay["trend_t_mean"][p] == t[valid[p]].mean()
        u = (t[-12:] - replay["trend_t_mean"][p]) / replay["trend_scale"][p]
        a1, a2 = replay["trend_a1"][p], replay["trend_a2"][p]
        if replay["trend_raw_quadratic"][p]:
            removed = (coeffs[p, 0] + a1 * u + a2 * u * u) - replay["trend_fit_mean"][p]
        else:
            removed = a1 * u + a2 * (u * u - replay["trend_u2_mean"][p])
        np.testing.assert_array_equal(values[active[p], -12:] - removed, seas[p])
    assert np.isnan(replay["trend_t_mean"][-1])
    assert np.isnan(seas[-1]).all()


def test_optional_rust_replay(monkeypatch, tmp_path):
    from marine_extremes import baselines

    original = baselines._core.FixedPlan
    switches = []

    class RecordingPlan:
        def __init__(self, *args, **kwargs):
            self.plan = original(*args, **kwargs)

        def run_detrended_tile(self, *args, **kwargs):
            switches.append(kwargs.pop("return_replay"))
            default = self.plan.run_detrended_tile(*args, **kwargs)
            compact = self.plan.run_detrended_tile(*args, return_replay=False, **kwargs)
            assert default.keys() - compact.keys() == set(baselines._REPLAY_DTYPES)
            np.testing.assert_array_equal(default["trend"], compact["trend"])
            return compact

    monkeypatch.setattr(baselines._core, "FixedPlan", RecordingPlan)
    with mx.detect(make_series(np.arange(25.)), baseline=mx.DetrendedBaseline(), out=tmp_path / "events.parquet"):
        assert switches == [False]
