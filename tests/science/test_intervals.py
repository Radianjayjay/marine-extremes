from itertools import groupby

import numpy as np
import pandas as pd
import pytest

import marine_extremes as mx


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
