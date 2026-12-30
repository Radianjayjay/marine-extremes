from __future__ import annotations

import numpy as np
import pytest

from marine_extremes.parameters import (
    _normalize_percentile,
    _resolve_freq_defaults,
    _thresholds,
    _validate_common_params,
    validate_int_param,
    validate_percentile_pair,
)


def test_s10_validate_int_param_accepts_int_and_numpy_int():
    assert validate_int_param("x", 5) == 5
    assert validate_int_param("x", np.int64(7), minimum=0) == 7
    assert validate_int_param("x", 3, minimum=0, maximum=5) == 3


@pytest.mark.parametrize("bad", [True, False, np.bool_(True), 5.0, 5.9, -0.9, "5", None, float("nan"), float("inf")])
def test_s10_validate_int_param_rejects_bool_float_and_nonfinite(bad):
    with pytest.raises(ValueError, match="must be an integer"):
        validate_int_param("x", bad)


@pytest.mark.parametrize(
    "name,bad",
    [
        ("min_duration", 5.9),
        ("min_duration", True),
        ("max_gap", -0.9),
        ("max_gap", 2.5),
        ("max_pad_length", -0.1),
        ("max_pad_length", True),
        ("window_half_width", -0.7),
        ("window_half_width", 2.0),
        ("smooth_width", 2.9),
        ("smooth_width", False),
        ("min_valid_count", 0.5),
        ("min_valid_count", True),
    ],
)
def test_s10_common_params_reject_bad_integer_values(name, bad):
    kwargs = dict(
        min_valid_fraction=0.0,
        min_valid_count=0,
        window_half_width=5,
        smooth_width=31,
        min_duration=5,
        max_gap=2,
        max_pad_length=0,
    )
    kwargs[name] = bad
    with pytest.raises(ValueError, match=name):
        _validate_common_params(**kwargs)


@pytest.mark.parametrize("name,bad", [("min_duration", 5.9), ("min_duration", True), ("max_gap", -0.9), ("window_half_width", -0.7), ("smooth_width", 2.5)])
def test_s10_resolve_freq_defaults_does_not_truncate_floats(name, bad):
    kwargs = dict(window_half_width=None, smooth_width=None, min_duration=None, max_gap=None)
    kwargs[name] = bad
    with pytest.raises(ValueError, match=name):
        _resolve_freq_defaults("daily", **kwargs)


def test_s10_percentile_normalization_and_pair_rules():
    assert _normalize_percentile(0.1, "p") == pytest.approx(0.1)
    assert _normalize_percentile(5, "p") == pytest.approx(0.05)
    assert _normalize_percentile(1, "p") == pytest.approx(1.0)
    assert _normalize_percentile(100, "p") == pytest.approx(1.0)

    lo, hi = validate_percentile_pair(0.1, 0.9)
    assert (lo, hi) == (pytest.approx(0.1), pytest.approx(0.9))
    lo, hi = validate_percentile_pair(5, 95)
    assert (lo, hi) == (pytest.approx(0.05), pytest.approx(0.95))
    lo, hi = validate_percentile_pair(0.5, 1)
    assert (lo, hi) == (pytest.approx(0.5), pytest.approx(1.0))
    # Missing unselected side is permitted for one-sided events.
    lo, hi = validate_percentile_pair(None, 0.9, event="high")
    assert np.isnan(lo)
    assert hi == pytest.approx(0.9)


@pytest.mark.parametrize("bad", [True, False, np.bool_(True), "0.9", float("nan"), float("inf"), -0.01, 101])
def test_s10_percentile_rejects_invalid_scalars(bad):
    with pytest.raises(ValueError, match="p"):
        _normalize_percentile(bad, "p")


@pytest.mark.parametrize("lo,hi", [(0.9, 0.1), (0.5, 0.5), (90, 10), (1, 100)])
def test_s10_percentile_pair_rejects_inverted_or_equal(lo, hi):
    with pytest.raises(ValueError, match="strictly less than"):
        validate_percentile_pair(lo, hi)


def test_s10_thresholds_reject_inverted_for_both_and_one_sided():
    with pytest.raises(ValueError, match="strictly less than"):
        _thresholds("both", "percentile", 0.1, 0.9, 1.0, 1.0)
    with pytest.raises(ValueError, match="strictly less than"):
        _thresholds("high", "percentile", 0.1, 0.9, 1.0, 1.0)
    with pytest.raises(ValueError, match="pctile_high"):
        _thresholds("both", "percentile", None, 0.1, 1.0, 1.0)
