from __future__ import annotations

import numpy as np
import pandas as pd

import marine_extremes as mx


def test_sparse_fixed_and_moving_valid_counts():
    t_part = pd.date_range("2000-01-01", "2005-06-30", freq="D")
    idx_f = np.arange(t_part.size, dtype=np.float64)
    true_slope = 0.002
    y_part = 10.0 + 8.0 * np.sin(2.0 * np.pi * idx_f / 365.25) + true_slope * idx_f
    # 4a. min_valid_count + compute_climatology(return_valid_count=True)
    y_sparse = y_part.copy()
    y_sparse[t_part.month == 1] = np.nan
    y_sparse[(t_part.year == 2000) & (t_part.month == 1) & (t_part.day == 15)] = 10.0  # only 1 valid sample in Jan 15 pool
    clim_ds = mx.compute_climatology(
        y_sparse, time=t_part, min_valid_count=30, return_valid_count=True
    )
    assert "n_valid" in clim_ds
    assert int(clim_ds["n_valid"].sel(doy=15).values) == 1
    assert np.isnan(clim_ds["seas"].sel(doy=15).values)
    assert int(clim_ds["n_valid"].sel(doy=200).values) >= 50
    assert np.isfinite(clim_ds["seas"].sel(doy=200).values)

    clim_mov = mx.compute_climatology(
        y_sparse, time=t_part, baseline=mx.MovingBaseline(window_years=3), min_valid_count=20, return_valid_count=True
    )
    assert "n_valid" in clim_mov and clim_mov["n_valid"].dims == ("year", "doy")


def test_february_29_uses_single_valid_neighbor():
    # R6: Feb 29 n_valid matches contributing neighbor when only Mar 1 passes min_valid_count
    t_3y = pd.date_range("2000-01-01", "2002-12-31", freq="D")
    y_f29 = np.full(t_3y.size, 10.0, dtype=np.float64)
    # Mask Feb 28 in 2001 & 2002 so Feb 28 has 1 sample (< 2) while Mar 1 has 3 samples (>= 2)
    y_f29[(t_3y.month == 2) & (t_3y.day == 28) & (t_3y.year >= 2001)] = np.nan
    c_f29 = mx.compute_climatology(
        y_f29, time=t_3y, window_half_width=0, smooth_width=1, min_valid_count=2, return_valid_count=True
    )
    assert np.isnan(c_f29["seas"].sel(doy=59).values)
    assert np.isfinite(c_f29["seas"].sel(doy=60).values)
    assert int(c_f29["n_valid"].sel(doy=60).values) == 3
