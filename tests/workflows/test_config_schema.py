import json

import numpy as np
import pytest
import yaml

from marine_extremes.baselines import (
    DetrendedBaseline,
    FixedBaseline,
    FixedThreshold,
    MovingBaseline,
)
from marine_extremes.config import (
    _load_config,
    _parse_baseline,
    _parse_mask,
)


def test_load_yaml(tmp_path):
    cfg = {"data": "test.nc", "out": "result.nc", "event": "both"}
    path = tmp_path / "config.yaml"
    path.write_text(yaml.dump(cfg))
    assert _load_config(path) == cfg


def test_load_json(tmp_path):
    cfg = {"data": "test.nc", "out": "result.nc", "event": "both"}
    path = tmp_path / "config.json"
    path.write_text(json.dumps(cfg))
    assert _load_config(path) == cfg


def test_load_invalid_suffix(tmp_path):
    path = tmp_path / "config.txt"
    path.write_text("data: test.nc")
    with pytest.raises(ValueError, match="must be .yaml"):
        _load_config(path)


@pytest.mark.l1
def test_parse_baseline_fixed():
    b = _parse_baseline({"kind": "fixed", "start": "1982-01-01", "end": "2011-12-31"})
    assert isinstance(b, FixedBaseline)
    assert b.start == "1982-01-01"
    assert b.end == "2011-12-31"


def test_parse_baseline_fixed_with_clim_data():
    b = _parse_baseline({
        "kind": "fixed",
        "start": "1982-01-01",
        "end": "2011-12-31",
        "clim_data": "clim.nc",
        "clim_var": "sst_clim",
    })
    assert isinstance(b, FixedBaseline)
    assert b.clim_data == "clim.nc"
    assert b.clim_var == "sst_clim"


def test_parse_baseline_detrended():
    b = _parse_baseline({"kind": "detrended", "method": "quadratic"})
    assert isinstance(b, DetrendedBaseline)
    assert b.method == "quadratic"


def test_parse_baseline_detrended_with_fit_period():
    b = _parse_baseline({
        "kind": "detrended",
        "method": "linear",
        "fit_period": ["1982-01-01", "2011-12-31"],
    })
    assert isinstance(b, DetrendedBaseline)
    assert b.fit_period == ("1982-01-01", "2011-12-31")


def test_parse_baseline_moving():
    b = _parse_baseline({"kind": "moving", "window_years": 11, "center": False})
    assert isinstance(b, MovingBaseline)
    assert b.window_years == 11
    assert b.center is False


def test_parse_baseline_moving_with_boundary():
    b = _parse_baseline({
        "kind": "moving",
        "window_years": 31,
        "center": True,
        "boundary": "shrink",
    })
    assert isinstance(b, MovingBaseline)
    assert b.boundary == "shrink"


def test_parse_baseline_threshold():
    b = _parse_baseline({
        "kind": "threshold",
        "threshold_high": 28.0,
        "threshold_low": 10.0,
    })
    assert isinstance(b, FixedThreshold)
    assert b.threshold_high == 28.0
    assert b.threshold_low == 10.0


def test_parse_baseline_default():
    b = _parse_baseline(None)
    assert isinstance(b, FixedBaseline)


@pytest.mark.l1
def test_i05_rejects_duplicate_yaml_keys_top_and_nested(tmp_path):
    top = tmp_path / 'top.yaml'
    top.write_text('data: a.nc\nthreshold_high: 1\nthreshold_high: 10\n', encoding='utf-8')
    with pytest.raises(ValueError, match="duplicate key 'threshold_high'"):
        _load_config(top)
    nested = tmp_path / 'nested.yaml'
    nested.write_text('data: a.nc\nbaseline:\n  kind: threshold\n  threshold_high: 1\n  threshold_high: 10\n', encoding='utf-8')
    with pytest.raises(ValueError, match="duplicate key 'threshold_high'.*line"):
        _load_config(nested)


def test_i05_rejects_duplicate_json_keys_with_nested_path(tmp_path):
    path = tmp_path / 'dup.json'
    path.write_text(json.dumps({'data': 'a.nc', 'baseline': {'kind': 'threshold', 'threshold_high': 1}}).replace('"threshold_high": 1', '"threshold_high": 1, "threshold_high": 10'), encoding='utf-8')
    with pytest.raises(ValueError) as exc:
        _load_config(path)
    msg = str(exc.value)
    assert "duplicate key 'threshold_high'" in msg
    assert '$.baseline.threshold_high' in msg


def test_i05_yaml_merge_keys_follow_merge_semantics(tmp_path):
    path = tmp_path / 'merge.yaml'
    path.write_text('data: a.nc\ndefaults: &defaults\n  threshold_high: 20\nbaseline:\n  <<: *defaults\n  threshold_high: 25\n', encoding='utf-8')
    loaded = _load_config(path)
    assert loaded['baseline']['threshold_high'] == 25
    dup = tmp_path / 'merge_dup.yaml'
    dup.write_text('defaults: &defaults\n  threshold_high: 20\nbaseline:\n  <<: *defaults\n  threshold_high: 25\n  threshold_high: 30\n', encoding='utf-8')
    with pytest.raises(ValueError, match="duplicate key 'threshold_high'"):
        _load_config(dup)


def test_i05_rejects_string_booleans_in_config_schema(tmp_path):
    p = tmp_path / 'bool.yaml'
    p.write_text('data: a.nc\nreturn_clim: "false"\n', encoding='utf-8')
    with pytest.raises(ValueError, match='must be a boolean'):
        _load_config(p)
    pj = tmp_path / 'bool.json'
    pj.write_text(json.dumps({'data': 'a.nc', 'progress': 'true'}), encoding='utf-8')
    with pytest.raises(ValueError, match='must be a boolean'):
        _load_config(pj)
    with pytest.raises(ValueError, match='must be a boolean'):
        _parse_baseline({'kind': 'detrended', 'deseasonalize': 'false'})
    with pytest.raises(ValueError, match='must be a boolean'):
        _parse_mask({'invert_mask': 'false'})
    with pytest.raises(ValueError, match='must be a boolean'):
        _parse_mask({'invert_mask': True, 'aux_nan_as_valid': 'true'})


def test_i05_valid_yaml_and_json_real_booleans_still_load(tmp_path):
    cfg = {'data': 'a.nc', 'return_clim': False, 'progress': True}
    y = tmp_path / 'ok.yaml'
    y.write_text(yaml.safe_dump(cfg), encoding='utf-8')
    assert _load_config(y) == cfg
    j = tmp_path / 'ok.json'
    j.write_text(json.dumps(cfg), encoding='utf-8')
    assert _load_config(j) == cfg


def test_s10_moving_baseline_window_years_strict_in_config():
    b = _parse_baseline({'kind': 'moving', 'window_years': np.int64(11)})
    assert b.window_years == 11
    with pytest.raises(ValueError, match='window_years'):
        _parse_baseline({'kind': 'moving', 'window_years': 11.5})
    with pytest.raises(ValueError, match='window_years'):
        _parse_baseline({'kind': 'moving', 'window_years': True})
    with pytest.raises(ValueError, match='window_years'):
        _parse_baseline({'kind': 'moving', 'window_years': 0})


def test_i05_duplicate_yaml_merge_keys_rejected(tmp_path):
    cfg = tmp_path / 'dup_merge.yaml'
    cfg.write_text('a: &a {x: 1}\nb:\n  <<: *a\n  <<: {x: 2}\n', encoding='utf-8')
    with pytest.raises(ValueError, match='duplicate merge key'):
        _load_config(cfg)
