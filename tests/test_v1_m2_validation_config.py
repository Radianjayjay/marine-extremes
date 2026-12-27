"""Regression tests for v1.0.0 Stage M2: calendar, parameter, and config validation."""

from __future__ import annotations

import json

import numpy as np
import pytest
import xarray as xr
import yaml

from marine_extremes.calendar import (
    SUPPORTED_CALENDARS,
    encode_time_axis,
    validate_calendar,
)
from marine_extremes.config import _load_config, _parse_baseline, _parse_mask
from marine_extremes.parameters import (
    _normalize_percentile,
    _resolve_freq_defaults,
    _thresholds,
    _validate_common_params,
    validate_int_param,
    validate_percentile_pair,
)

# ---------------------------------------------------------------------------
# S07: explicit supported calendar table and clear rejection of unknown names
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("calendar", sorted(SUPPORTED_CALENDARS))
def test_s07_supported_calendars_encode_dates(calendar):
    cal = encode_time_axis(["2001-01-01", "2001-01-02", "2001-01-03"], calendar=calendar)
    assert cal.calendar == calendar
    expected = 360 if calendar == "360_day" else (365 if calendar in ("noleap", "365_day") else 366)
    assert cal.year_len == expected


def test_s07_alias_families_validate():
    assert validate_calendar("gregorian") == "gregorian"
    assert validate_calendar(" Standard ") == "standard"
    assert validate_calendar("365_day") == "365_day"
    assert validate_calendar("366_day") == "366_day"
    assert validate_calendar(None) is None


@pytest.mark.parametrize("bad", ["bogus", "", "gregorianish", 360, True])
def test_s07_rejects_unknown_calendar_with_supported_list(bad):
    with pytest.raises(ValueError, match="Supported calendars") as exc:
        encode_time_axis(["2001-01-01", "2001-01-02"], calendar=bad)
    assert "360_day" in str(exc.value)
    assert "proleptic_gregorian" in str(exc.value)


def test_s07_rejects_conflicting_explicit_and_cf_calendar():
    da = xr.DataArray(
        np.array([0.0, 1.0]),
        dims="time",
        attrs={"units": "days since 2001-01-01", "calendar": "360_day"},
    )
    with pytest.raises(ValueError, match="conflicts with CF metadata calendar"):
        encode_time_axis(da, calendar="noleap")


def test_s07_rejects_unknown_cf_calendar():
    da = xr.DataArray(
        np.array([0.0, 1.0]),
        dims="time",
        attrs={"units": "days since 2001-01-01", "calendar": "bogus"},
    )
    with pytest.raises(ValueError, match="Unsupported CF metadata calendar"):
        encode_time_axis(da)


# ---------------------------------------------------------------------------
# S10: strict parameter validation before coercion
# ---------------------------------------------------------------------------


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


# ---------------------------------------------------------------------------
# I05: duplicate YAML/JSON config keys and string booleans
# ---------------------------------------------------------------------------


def test_i05_rejects_duplicate_yaml_keys_top_and_nested(tmp_path):
    top = tmp_path / "top.yaml"
    top.write_text("data: a.nc\nthreshold_high: 1\nthreshold_high: 10\n", encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate key 'threshold_high'"):
        _load_config(top)

    nested = tmp_path / "nested.yaml"
    nested.write_text(
        "data: a.nc\nbaseline:\n  kind: threshold\n  threshold_high: 1\n  threshold_high: 10\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="duplicate key 'threshold_high'.*line"):
        _load_config(nested)


def test_i05_rejects_duplicate_json_keys_with_nested_path(tmp_path):
    path = tmp_path / "dup.json"
    path.write_text(
        json.dumps({"data": "a.nc", "baseline": {"kind": "threshold", "threshold_high": 1}}).replace(
            '"threshold_high": 1', '"threshold_high": 1, "threshold_high": 10'
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError) as exc:
        _load_config(path)
    msg = str(exc.value)
    assert "duplicate key 'threshold_high'" in msg
    assert "$.baseline.threshold_high" in msg


def test_i05_yaml_merge_keys_follow_merge_semantics(tmp_path):
    path = tmp_path / "merge.yaml"
    path.write_text(
        "data: a.nc\n"
        "defaults: &defaults\n"
        "  threshold_high: 20\n"
        "baseline:\n"
        "  <<: *defaults\n"
        "  threshold_high: 25\n",
        encoding="utf-8",
    )
    loaded = _load_config(path)
    assert loaded["baseline"]["threshold_high"] == 25

    dup = tmp_path / "merge_dup.yaml"
    dup.write_text(
        "defaults: &defaults\n"
        "  threshold_high: 20\n"
        "baseline:\n"
        "  <<: *defaults\n"
        "  threshold_high: 25\n"
        "  threshold_high: 30\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="duplicate key 'threshold_high'"):
        _load_config(dup)


def test_i05_rejects_string_booleans_in_config_schema(tmp_path):
    p = tmp_path / "bool.yaml"
    p.write_text('data: a.nc\nreturn_clim: "false"\n', encoding="utf-8")
    with pytest.raises(ValueError, match="must be a boolean"):
        _load_config(p)

    pj = tmp_path / "bool.json"
    pj.write_text(json.dumps({"data": "a.nc", "progress": "true"}), encoding="utf-8")
    with pytest.raises(ValueError, match="must be a boolean"):
        _load_config(pj)

    with pytest.raises(ValueError, match="must be a boolean"):
        _parse_baseline({"kind": "detrended", "deseasonalize": "false"})
    with pytest.raises(ValueError, match="must be a boolean"):
        _parse_mask({"invert_mask": "false"})
    with pytest.raises(ValueError, match="must be a boolean"):
        _parse_mask({"invert_mask": True, "aux_nan_as_valid": "true"})


def test_i05_valid_yaml_and_json_real_booleans_still_load(tmp_path):
    cfg = {"data": "a.nc", "return_clim": False, "progress": True}
    y = tmp_path / "ok.yaml"
    y.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    assert _load_config(y) == cfg
    j = tmp_path / "ok.json"
    j.write_text(json.dumps(cfg), encoding="utf-8")
    assert _load_config(j) == cfg


def test_s10_moving_baseline_window_years_strict_in_config():
    b = _parse_baseline({"kind": "moving", "window_years": np.int64(11)})
    assert b.window_years == 11
    with pytest.raises(ValueError, match="window_years"):
        _parse_baseline({"kind": "moving", "window_years": 11.5})
    with pytest.raises(ValueError, match="window_years"):
        _parse_baseline({"kind": "moving", "window_years": True})
    with pytest.raises(ValueError, match="window_years"):
        _parse_baseline({"kind": "moving", "window_years": 0})


def test_i05_duplicate_yaml_merge_keys_rejected(tmp_path):
    cfg = tmp_path / "dup_merge.yaml"
    cfg.write_text(
        "a: &a {x: 1}\n"
        "b:\n"
        "  <<: *a\n"
        "  <<: {x: 2}\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="duplicate merge key"):
        _load_config(cfg)


def test_calendar_declarations_agree():
    dates = xr.DataArray(np.array(["2000-02-28", "2000-03-01"], dtype="datetime64[D]"), attrs={"calendar": "noleap"})
    cal = encode_time_axis(dates)
    assert cal.calendar == "noleap" and cal.doys.tolist() == [59, 60]
    dates.encoding["calendar"] = "360_day"
    with pytest.raises(ValueError, match="conflicts"):
        encode_time_axis(dates)
    with pytest.raises(ValueError, match="February 29"):
        encode_time_axis(xr.DataArray([np.datetime64("2000-02-29")], attrs={"calendar": "noleap"}))
    dates = xr.DataArray(xr.date_range("2001", periods=2, calendar="noleap", use_cftime=True), attrs={"calendar": "360_day"})
    with pytest.raises(ValueError, match="conflicts"):
        encode_time_axis(dates)


def test_config_resume_all_entry_points(tmp_path, monkeypatch):
    from marine_extremes import config, planning, sharding

    def receive(*args, **kwargs):
        return kwargs["resume"]

    monkeypatch.setattr(config, "detect", receive)
    monkeypatch.setattr(planning, "plan", receive)
    monkeypatch.setattr(sharding, "init_zarr_output", receive)
    path = tmp_path / "resume.yaml"
    for value in ('"true"', 'true', 'false'):
        path.write_text(f"data: input.nc\nout: result.zarr\nresume: {value}\n")
        if value == '"true"':
            with pytest.raises((TypeError, ValueError), match="resume"):
                config.run_from_config(path)
            continue
        for cli in (False, True):
            expected = cli or value == "true"
            assert config.run_from_config(path, resume=cli) is expected
            assert config.plan_from_config(path, resume=cli) is expected
            assert config.init_zarr_from_config(path, shard_count=2, resume=cli) is expected
