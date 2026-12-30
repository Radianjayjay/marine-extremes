from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import marine_extremes as mx


@pytest.mark.l1
def test_seasonal_sampling_bias_on_partial_years():
    # 3. DetrendedBaseline FWL deseasonalize removes seasonal/sea-ice sampling bias on partial years.
    t_part = pd.date_range("2000-01-01", "2005-06-30", freq="D")
    idx_f = np.arange(t_part.size, dtype=np.float64)
    true_slope = 0.002
    y_part = 10.0 + 8.0 * np.sin(2.0 * np.pi * idx_f / 365.25) + true_slope * idx_f
    y_ice = y_part.copy()
    y_ice[(t_part.year <= 2002) & (t_part.month.isin([1, 2, 3]))] = np.nan
    r_fwl = mx.detect(y_ice, time=t_part, baseline=mx.DetrendedBaseline("linear"))
    r_raw = mx.detect(y_ice, time=t_part, baseline=mx.DetrendedBaseline("linear", deseasonalize=False))
    slope_fwl = float(r_fwl.trend["slope_per_step"].values)
    slope_raw = float(r_raw.trend["slope_per_step"].values)
    assert abs(slope_fwl - true_slope) < 5e-5
    assert abs(slope_raw - true_slope) > 5e-4


def test_rank_deficient_quadratic_falls_back_to_linear():
    # R3: FWL quadratic rank-deficiency falls back cleanly to linear when only 1 DOY repeats
    t366 = pd.date_range("2001-01-01", "2002-01-01", freq="D")
    y366 = np.full(t366.size, np.nan, dtype=np.float64)
    y366[0] = 10.0
    y366[365] = 10.5
    y366[1:129] = 10.0 + 0.001 * np.arange(1, 129, dtype=np.float64)
    r_q = mx.detect(y366, time=t366, baseline=mx.DetrendedBaseline("quadratic", deseasonalize=True))
    assert abs(float(r_q.trend["quadratic_per_step2"].values)) < 1e-12
    assert abs(float(r_q.trend["slope_per_step"].values) - (0.5 / 365.0)) < 1e-12
