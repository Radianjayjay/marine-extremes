from __future__ import annotations

import warnings

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

import marine_extremes as mx
from tests.support.synthetic import make_data_array

pytestmark = pytest.mark.property


@settings(max_examples=20)
@given(
    values=st.lists(st.floats(-3, 3, allow_nan=False, allow_infinity=False), min_size=5, max_size=20),
    high=st.floats(-2, -0.01, allow_nan=False, allow_infinity=False),
    low=st.floats(0.01, 2, allow_nan=False, allow_infinity=False),
)
def test_f3_crossed_external_curves_suppress_both_on_every_day(values, high, low):
    da = make_data_array(np.asarray(values, dtype=np.float64))
    baseline = mx.ExternalClimatology(
        seas=np.zeros(366),
        thresh_high=np.full(366, high),
        thresh_low=np.full(366, low),
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        with mx.detect(da, event="both", baseline=baseline, min_duration=1) as result:
            assert len(result.events) == 0
            assert result.metadata["crossed_threshold_steps"] == len(values)
