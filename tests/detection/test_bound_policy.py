from __future__ import annotations

import numpy as np
import pandas as pd

import marine_extremes as mx


def test_non_event_days_remain_zero_for_mask_policy():
    # BoundPolicy::Mask must NOT mask grid non-event days when event="high" or "both"
    n = 20
    t20 = pd.date_range("2000-01-01", periods=n, freq="D")
    vals = np.full(n, -1.60)
    vals[5:12] = -1.00
    for mode in ("high", "both"):
        res = mx.detect(
            vals,
            time=t20,
            event=mode,
            baseline=mx.FixedThreshold(threshold_high=-1.40, threshold_low=-1.80, climatology=-1.80),
            lower_bound=-1.80,
            bound_policy="mask",
            return_event_category_ts=True,
        )
        assert len(res.events) == 1
        assert float(res.intensity_ts.values[0]) == 0.0
        assert int(res.daily_category_ts.values[0]) == 0
