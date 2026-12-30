from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

import marine_extremes as mx


def test_degenerate_and_crossed_thresholds_in_both_directions():
    # 1. event="both" + compat="m_mhw": flat -1.8 triggers neither, melt-year warm event still detected,
    #    crossed external thresholds suppress exceedance + warn, crossed scalar FixedThreshold raises.
    t = pd.date_range("2000-01-01", "2004-12-31", freq="D")
    vals = np.full(t.size, -1.8, dtype=np.float64)
    vals[-15:-5] = -1.0  # warm melt-year excursion
    res_eq = mx.detect(vals, time=t, event="both", baseline=("2000-01-01", "2003-12-31"), compat="m_mhw")
    df_eq = res_eq.events.to_pandas()
    assert len(df_eq) == 1 and df_eq["event_type"].iloc[0] == "high"
    assert res_eq.metadata.get("degenerate_threshold_steps", 0) > 0
    assert np.all(np.isfinite(res_eq.thresh_high.values))

    ext_cross = mx.ExternalClimatology(
        seas=np.zeros(366, dtype=np.float64),
        thresh_high=np.full(366, -1.0, dtype=np.float64),
        thresh_low=np.full(366, 1.0, dtype=np.float64),
    )
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always", UserWarning)
        res_cross = mx.detect(np.zeros(t.size), time=t, event="both", baseline=ext_cross)
    assert len(res_cross.events) == 0
    assert res_cross.metadata.get("crossed_threshold_steps") == t.size
    assert any("thresh_high < thresh_low" in str(w.message) for w in rec)

    with pytest.raises(ValueError, match="threshold_high >= threshold_low"):
        mx.detect(vals, time=t, event="both", baseline=mx.FixedThreshold(threshold_high=10.0, threshold_low=20.0))


def test_symmetric_floor_never_crosses_thresholds():
    # R4: Symmetric BoundPolicy::Floor in event="both" never creates spurious crossed thresholds
    t_fl = pd.date_range("2000-01-01", periods=30, freq="D")
    v_fl = np.full(30, -1.8, dtype=np.float64)
    v_fl[10:18] = -1.7
    ext_fl = mx.ExternalClimatology(
        seas=np.full(366, -1.82),
        thresh_high=np.full(366, -1.85),
        thresh_low=np.full(366, -1.90),
    )
    r_fl = mx.detect(
        v_fl, time=t_fl, event="both", baseline=ext_fl, lower_bound=-1.8, bound_policy="floor", min_duration=5
    )
    assert "crossed_threshold_steps" not in r_fl.metadata
    df_fl = r_fl.events.to_pandas()
    assert len(df_fl) == 1 and df_fl["event_type"].iloc[0] == "high"
    assert not bool(df_fl["near_lower_bound"].iloc[0])


def test_reject_fractional_min_valid_count():
    t_fl = pd.date_range("2000-01-01", periods=30, freq="D")
    v_fl = np.full(30, -1.8, dtype=np.float64)
    v_fl[10:18] = -1.7
    # R5: min_valid_count rejects float values cleanly
    with pytest.raises(ValueError, match="min_valid_count"):
        mx.detect(v_fl, time=t_fl, min_valid_count=0.5)  # type: ignore[arg-type]
