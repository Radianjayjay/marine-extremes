"""Tests for YAML/JSON config file loader."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import xarray as xr
import yaml

import marine_extremes as mx
from marine_extremes.baselines import (
    DetrendedBaseline,
    FixedBaseline,
    FixedThreshold,
    MovingBaseline,
)
from marine_extremes.config import _load_config, _parse_baseline, _parse_mask, run_from_config


@pytest.fixture
def sample_nc(tmp_path):
    """Create a small test NetCDF file."""
    time = xr.date_range("2000-01-01", periods=365, freq="D")
    lat = np.linspace(-40, -30, 5)
    lon = np.linspace(140, 150, 5)
    sst = np.random.default_rng(42).normal(20, 1, (365, 5, 5)).astype(np.float32)
    ice = np.random.default_rng(43).random((365, 5, 5), dtype=np.float32)
    ds = xr.Dataset(
        {"sst": (["time", "lat", "lon"], sst), "ice": (["time", "lat", "lon"], ice)},
        coords={"time": time, "lat": lat, "lon": lon},
    )
    path = tmp_path / "test.nc"
    ds.to_netcdf(path)
    return path, ds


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


def test_parse_mask_aux(sample_nc):
    path, ds = sample_nc
    mask_cfg = {"aux": "ice", "aux_max": 0.15, "aux_nan_as_valid": True}
    mask = _parse_mask(mask_cfg, ds)
    assert mask is not None
    assert mask.dtype == bool


def test_parse_mask_exclude_value(sample_nc):
    path, ds = sample_nc
    mask_cfg = {"exclude_value": -1.8, "scope": "step", "data_var": "sst"}
    mask = _parse_mask(mask_cfg, ds)
    assert mask is not None


def test_parse_mask_exclude_range(sample_nc):
    path, ds = sample_nc
    mask_cfg = {"exclude_range": [-999, -100], "scope": "step", "data_var": "sst"}
    mask = _parse_mask(mask_cfg, ds)
    assert mask is not None


def test_parse_mask_valid_range(sample_nc):
    path, ds = sample_nc
    mask_cfg = {"valid_range": [-2, 40], "scope": "step", "data_var": "sst"}
    mask = _parse_mask(mask_cfg, ds)
    assert mask is not None


def test_parse_mask_pixel_scope(sample_nc):
    path, ds = sample_nc
    mask_cfg = {"exclude_value": -1.8, "scope": "pixel", "max_excluded_fraction": 0.05, "data_var": "sst"}
    mask = _parse_mask(mask_cfg, ds)
    assert mask is not None


def test_run_from_config_yaml(sample_nc, tmp_path):
    path, ds = sample_nc
    cfg = {
        "data": str(path),
        "var": "sst",
        "out": str(tmp_path / "result.nc"),
        "event": "both",
        "baseline": {"kind": "fixed"},
        "memory_limit": "1GB",
    }
    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text(yaml.dump(cfg))
    result = run_from_config(cfg_path)
    assert len(result.events.to_pandas()) >= 0
    assert (tmp_path / "result.nc").exists()


def test_run_from_config_with_mask(sample_nc, tmp_path):
    path, ds = sample_nc
    cfg = {
        "data": str(path),
        "var": "sst",
        "out": str(tmp_path / "result.nc"),
        "event": "high",
        "baseline": {"kind": "fixed"},
        "memory_limit": "1GB",
        "mask": {"aux": "ice", "aux_max": 0.15, "aux_nan_as_valid": True},
    }
    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text(yaml.dump(cfg))
    result = run_from_config(cfg_path)
    assert len(result.events.to_pandas()) >= 0


def test_run_from_config_full_params(sample_nc, tmp_path):
    """Test with many optional parameters."""
    path, ds = sample_nc
    cfg = {
        "data": str(path),
        "var": "sst",
        "out": str(tmp_path / "result.nc"),
        "event": "both",
        "baseline": {"kind": "fixed"},
        "pctile_high": 0.90,
        "pctile_low": 0.10,
        "lower_bound": -1.8,
        "bound_policy": "flag",
        "min_valid_fraction": 0.0,
        "max_pad_length": 0,
        "return_clim": True,
        "return_intensity_ts": True,
        "return_daily_category_ts": True,
        "working_dtype": "auto",
        "clim_dtype": "float64",
        "intensity_dtype": "float64",
        "memory_limit": "1GB",
        "freq": "daily",
        "compat": "standard",
    }
    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text(yaml.dump(cfg))
    result = run_from_config(cfg_path)
    assert len(result.events.to_pandas()) >= 0


def test_run_from_config_detrended(sample_nc, tmp_path):
    path, ds = sample_nc
    cfg = {
        "data": str(path),
        "var": "sst",
        "out": str(tmp_path / "result.nc"),
        "event": "high",
        "baseline": {"kind": "detrended", "method": "linear"},
        "memory_limit": "1GB",
    }
    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text(yaml.dump(cfg))
    result = run_from_config(cfg_path)
    assert len(result.events.to_pandas()) >= 0


def test_run_from_config_moving(sample_nc, tmp_path):
    path, ds = sample_nc
    cfg = {
        "data": str(path),
        "var": "sst",
        "out": str(tmp_path / "result.nc"),
        "event": "high",
        "baseline": {"kind": "moving", "window_years": 11},
        "memory_limit": "1GB",
    }
    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text(yaml.dump(cfg))
    result = run_from_config(cfg_path)
    assert len(result.events.to_pandas()) >= 0


def test_root_config_covers_all_detect_params():
    """Every detect() parameter must be settable via the root config.yaml."""
    import inspect

    from marine_extremes.api import detect

    root = Path(__file__).resolve().parent.parent / "config.yaml"
    cfg = _load_config(root)
    commented = set()
    for line in root.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if stripped.startswith("#") and ":" in stripped:
            commented.add(stripped.lstrip("# ").split(":")[0].strip())
    missing = set(inspect.signature(detect).parameters) - set(cfg) - commented
    assert not missing, f"detect() params missing from config.yaml: {sorted(missing)}"


def test_config_builder_fields_are_detect_params():
    """Every field id in docs/config-builder.html must map to a real detect() parameter."""
    import inspect
    import re

    from marine_extremes.api import detect

    html = (Path(__file__).resolve().parent.parent / "docs" / "config-builder.html").read_text(encoding="utf-8")
    ids = set(re.findall(r'<(?:input|select|textarea)\b[^>]*\bid="([^"]+)"', html))
    assert {"data", "var", "event", "out"} <= ids
    params = set(inspect.signature(detect).parameters)
    ui_only = {
        "preset", "view-mode", "steps", "cells", "yaml-file",
        "data", "dp-on", "dp-start", "dp-end", "rg-on", "rg-lat0", "rg-lat1", "rg-lon0", "rg-lon1", "lb-on",
        "lb-val", "bkind", "b-start", "b-end", "b-window", "b-center", "b-boundary", "b-method", "b-deseas",
        "b-dstart", "b-dend", "b-thi", "b-tlo", "b-tclim", "b-seas", "b-xhi", "b-xlo", "mask-mode",
        "m-aux-var", "m-aux-file", "m-aux-max", "m-aux-inc", "m-aux-naval", "m-aux-exval", "m-aux-nan",
        "m-scope", "m-maxex", "m-exval", "m-datavar", "m-exr0", "m-exr1", "m-vr0", "m-vr1", "m-file-path",
        "m-file-var", "m-invert",
    }
    unknown = ids - params - ui_only
    assert not unknown, f"config-builder.html ids not in detect(): {sorted(unknown)}"


def test_config_builder_language_toggle():
    """EN mode must leave no Chinese in dropdown options; bilingual options carry both texts."""
    import re

    html = (Path(__file__).resolve().parent.parent / "docs" / "config-builder.html").read_text(encoding="utf-8")
    cjk = re.compile(r"[\u4e00-\u9fff]")
    for option in re.findall(r"<option\b[^>]*>[^<]*</option>", html):
        text = re.sub(r"<[^>]+>", "", option.split(">", 1)[1].rsplit("<", 1)[0])
        attrs = option.split(">", 1)[0]
        if cjk.search(text):
            assert "data-en=" in attrs and "data-zh=" in attrs, f"option mixes languages without data-en/data-zh: {option}"
        if "data-en=" in attrs:
            en = re.search(r'data-en="([^"]*)"', attrs).group(1)
            zh = re.search(r'data-zh="([^"]*)"', attrs).group(1)
            assert not cjk.search(en), f"data-en contains Chinese: {en}"
            assert cjk.search(zh), f"data-zh has no Chinese: {zh}"
    assert "querySelectorAll(\"option[data-en]\")" in html, "setLang must swap option texts"


@pytest.fixture
def run_page_script():
    """Run the standalone pages in an isolated Node context with a minimal DOM."""
    import re
    import shutil
    import subprocess

    node = shutil.which("node")
    if node is None:
        pytest.skip("node not available in PATH")

    html = (Path(__file__).resolve().parent.parent / "docs" / "config-builder.html").read_text(encoding="utf-8")
    overview = Path(__file__).resolve().parents[1] / "index.html"
    scripts = [re.search(r"<script[^>]*>(.*?)</script>", page, re.S).group(1)
               for page in (html, overview.read_text(encoding="utf-8"))]

    scripts.append(re.findall(r"<script[^>]*>(.*?)</script>", html, re.S)[1])
    # Extract default form values/checked flags directly from HTML so the stub mirrors the real page.
    defaults: dict[str, dict[str, object]] = {}
    for m in re.finditer(r'<(input|select)\b([^>]*)>', html):
        tag, attrs = m.group(1), m.group(2)
        id_m = re.search(r'\bid="([^"]+)"', attrs)
        if not id_m:
            continue
        fid = id_m.group(1)
        if tag == "input":
            val_m = re.search(r'\bvalue="([^"]*)"', attrs)
            defaults[fid] = {
                "value": val_m.group(1) if val_m else "",
                "type": "checkbox" if 'type="checkbox"' in attrs else "text",
                "checked": bool(re.search(r'\bchecked\b', attrs)),
            }
        else:
            sel_block = html[m.end(): html.find("</select>", m.end())]
            opt_sel = re.search(r'<option\b[^>]*\bselected\b[^>]*\bvalue="([^"]*)"', sel_block) or re.search(
                r'<option\b[^>]*\bvalue="([^"]*)"[^>]*\bselected\b', sel_block
            )
            opt_first = re.search(r'<option\b[^>]*\bvalue="([^"]*)"', sel_block)
            defaults[fid] = {"value": (opt_sel or opt_first).group(1) if (opt_sel or opt_first) else "", "checked": False}

    harness = r"""
const vm = require("vm");
const defaults = __DEFAULTS__;
const [scriptSrc, overviewSrc, parserSrc] = __SCRIPTS__;

function makeEl(id) {
  const init = defaults[id] || {};
  const classes = new Set();
  return {
    id,
    dataset: {},
    type: init.type,
    closest: () => null,
    value: init.value ?? "",
    checked: Boolean(init.checked),
    innerHTML: "",
    textContent: "",
    classList: {
      toggle(c, force) { if (force === undefined) { classes.has(c) ? classes.delete(c) : classes.add(c); } else if (force) { classes.add(c); } else { classes.delete(c); } },
      add(c) { classes.add(c); },
      remove(c) { classes.delete(c); },
      contains(c) { return classes.has(c); },
    },
    addEventListener(event, callback) { this[event] = callback; },
    appendChild() {},
    setAttribute() {},
    getAttribute() { return ""; },
  };
}

function loadPage(source = scriptSrc, navigator = { language: "en" }, storage = new Map()) {
  const els = {};
  const getEl = (id) => (els[id] ||= makeEl(id));
  const ctx = {
    console,
    setTimeout,
    clearTimeout,
    URLSearchParams,
    document: {
      documentElement: { lang: "en" },
      body: { classList: makeEl("_body").classList },
      getElementById: getEl,
      querySelector: () => null,
      querySelectorAll: selector => selector.startsWith(".form-col ") ? Object.keys(defaults).map(getEl) : [],
      addEventListener() {},
      createElement: () => makeEl("_tmp"),
    },
    navigator,
    window: { location: { search: "" }, addEventListener(event, callback) { this[event] = callback; } },
    localStorage: {
      getItem: key => storage.get(key),
      setItem: (key, value) => storage.set(key, value),
      removeItem: key => storage.delete(key),
    },
    module: { exports: {} },
  };
  vm.runInNewContext(source, ctx);
  return { ctx, getEl, language: () => ctx.document.documentElement.lang };
}
"""
    setup = harness.replace("__DEFAULTS__", json.dumps(defaults)).replace("__SCRIPTS__", json.dumps(scripts))

    def run(scenarios):
        return subprocess.run([node], input=setup + scenarios, capture_output=True, text=True, check=True).stdout

    return run


def test_builder_import_and_preview(run_page_script):
    run_page_script(r"""
const assert = require("node:assert/strict");
const { ctx, getEl } = loadPage();
ctx.jsyaml = vm.runInNewContext(parserSrc + "\njsyaml", {});
const yaml = () => getEl("yaml").textContent;
const original = yaml();
ctx.importYaml("data: model.nc\nout: results.csv\nfreq: monthly\nmax_gap: 0\nthreshold_method: percentile\nprogress: false\n");
assert.match(yaml(), /min_duration: 1/);
assert.doesNotMatch(yaml(), /1982|sst|threshold_method: std/);
assert.match(ctx.pythonReader(ctx.buildConfig().cfg), /read_csv/);
assert.ok(getEl("agent").textContent.includes(yaml()));
const monthly = yaml();
for (const extra of ["unknown: 1", "baseline: {kind: fixed, typo: 2}", "out: bad.nc", "mask: ["]) {
  assert.throws(() => ctx.importYaml(monthly + extra));
  assert.equal(yaml(), monthly);
}
ctx.importYaml(original);
assert.equal(yaml(), original);
getEl("b-start").value = "2025";
assert.ok(ctx.buildConfig().blocked);
getEl("b-start").value = "1982";
getEl("pctile_low").value = "95";
assert.ok(ctx.buildConfig().blocked);
""")


def test_builder_requires_confirmed_paths_and_marks_invalid_fields(run_page_script):
    run_page_script(r"""
const assert = require("node:assert/strict");
const {ctx, getEl} = loadPage();
ctx.jsyaml = vm.runInNewContext(parserSrc + "\njsyaml", {});
const check = blocked => {
  ctx.render();
  for (const id of ["dl-btn", "copy-btn"]) assert.equal(getEl(id).disabled, blocked);
  assert.equal(getEl("agent-box").classList.contains("hidden"), blocked);
};
check(true);
getEl("preset").value = "era5";
getEl("preset").change();
check(true);
getEl("confirm-paths").click();
check(false);
getEl("min_duration").value = "0";
check(true);
assert.ok(ctx.buildConfig().invalid.has("min_duration"));
getEl("min_duration").value = "5";
getEl("out").value = getEl("data").value;
check(true);
assert.ok(ctx.buildConfig().invalid.has("out"));
getEl("out").value = "events.nc";
getEl("bkind").value = "external";
getEl("b-seas").value = "clim.nc";
check(true);
assert.ok(ctx.buildConfig().invalid.has("b-xhi"));
assert.ok(ctx.buildConfig().invalid.has("b-xlo"));
getEl("b-xhi").value = "clim.nc";
check(true);
getEl("event").value = "high";
check(false);
getEl("event").value = "low";
check(true);
getEl("b-xlo").value = "clim.nc";
getEl("event").value = "both";
check(false);
ctx.importYaml("data: ocean.nc\nout: events.nc\n");
check(false);
""")


def test_portal_workbench_redirect_and_readme_links():
    """Root portal embeds real 3-site workbench data; legacy overview redirects; README is PyPI-safe."""
    import re

    root = Path(__file__).resolve().parent.parent
    portal = (root / "index.html").read_text(encoding="utf-8")
    m = re.search(r"const WB_DATA = (\{.*?\});\n", portal)
    assert m, "index.html must embed WB_DATA"
    wb = json.loads(m.group(1))
    assert [s["id"] for s in wb["sites"]] == ["nepac", "tasman", "scs"]
    expected_combos = {"fixed_p90", "fixed_p95", "moving_p90", "moving_p95", "detrended_p90", "detrended_p95"}
    assert [(s["lat"], s["lon"], s["year"]) for s in wb["sites"]] == [
        (46, 215, 2019), (-42, 150, 2016), (20, 115, 2024)
    ]
    for site in wb["sites"]:
        assert set(site["combos"].keys()) == expected_combos
        assert len(site["sst"]) == site["n"]
        for c in site["combos"].values():
            assert len(c["h"]) == site["n"] and len(c["l"]) == site["n"]
            for flag, key in [(1, "h"), (0, "l")]:
                events = [event for event in c["ev"] if event[0] == flag]
                assert len(events) == c["m"][key + "n"]
                assert sum(event[2] - event[1] + 1 for event in events) == c["m"][key + "d"]
            assert max((event[5] for event in c["ev"]), default=0) == c["m"]["md"]
    assert 'href="docs/config-builder.html"' in portal

    redirect = (root / "docs" / "marine_extremes_overview.html").read_text(encoding="utf-8")
    assert "../index.html" in redirect and "window.location.hash" in redirect

    builder = (root / "docs" / "config-builder.html").read_text(encoding="utf-8")
    assert 'href="../index.html"' in builder

    readme_en = (root / "README.md").read_text(encoding="utf-8")
    assert "https://radianjayjay.github.io/marine-extremes/" in readme_en
    assert "https://raw.githubusercontent.com/Radianjayjay/marine-extremes/main/docs/figures/hero-overview-en.png" in readme_en
    assert 'src="docs/' not in readme_en, "PyPI README.md must use absolute raw image URLs"


def test_pages_follow_browser_and_share_manual_language(run_page_script):
    run_page_script(r"""
const assert = require("node:assert/strict");
for (const source of [scriptSrc, overviewSrc]) {
  const storage = new Map([["mx-lang", "en"]]); // 0.2.0 wrote this even on a first visit
  const nav = { languages: ["fr", "zh-Hant-TW", "en"] };
  const page = loadPage(source, nav, storage);
  assert.equal(page.language(), "zh-CN");
  assert.equal(storage.size, 1);
  nav.languages = ["en-US", "zh-CN"];
  page.ctx.window.languagechange();
  assert.equal(page.language(), "en");
  page.getEl("lang-zh").click();
  assert.equal(page.language(), "zh-CN");
  for (const next of [scriptSrc, overviewSrc]) {
    assert.equal(loadPage(next, nav, storage).language(), "zh-CN");
  }
  page.getEl("lang-en").click();
  assert.equal(loadPage(source, {language: "zh-CN"}, storage).language(), "zh-CN");
  assert.equal(loadPage(source, {language: "es"}).language(), "en");
  const blocked = loadPage(source, {language: "zh"}, null);
  assert.equal(blocked.language(), "zh-CN");
  blocked.getEl("lang-en").click();
  assert.equal(blocked.language(), "en");
}
""")


def test_config_builder_yaml_serialization_and_edge_cases(run_page_script):
    """Generated YAML must survive PyYAML on globs, Windows paths, and bad inputs."""
    scenarios = r"""
function runScenario(overrides) {
  const { ctx, getEl } = loadPage();
  for (const [k, v] of Object.entries(overrides)) {
    const el = getEl(k);
    if (typeof v === "boolean") el.checked = v;
    else el.value = String(v);
  }
  const { cfg, warns, blocked } = ctx.module.exports.buildConfig();
  ctx.module.exports.syncVisibility();
  const yamlText = ctx.module.exports.emitYaml(cfg);
  return {
    yamlText,
    warns, blocked,
    hints: blocked ? [] : ctx.module.exports.runHints(cfg, false),
    matLayoutHidden: getEl("fld-mat_layout").classList.contains("hidden"),
    compatHidden: getEl("fld-compat").classList.contains("hidden"),
    climWinHidden: getEl("fld-clim-windows").classList.contains("hidden"),
    pctilesHidden: getEl("fld-pctiles").classList.contains("hidden"),
    stdsHidden: getEl("fld-stds").classList.contains("hidden"),
  };
}

function runMonthlyToggleScenario(extraOverrides) {
  const { ctx, getEl } = loadPage();
  getEl("freq").value = "monthly";
  ctx.module.exports.onFreqChange();
  for (const [k, v] of Object.entries(extraOverrides || {})) {
    const el = getEl(k);
    if (typeof v === "boolean") el.checked = v;
    else el.value = String(v);
  }
  ctx.module.exports.syncVisibility();
  const { cfg, warns } = ctx.module.exports.buildConfig();
  return {
    yamlText: ctx.module.exports.emitYaml(cfg),
    warns,
    bkindHidden: getEl("bkind").classList.contains("hidden"),
    bFixedHidden: getEl("b-fixed").classList.contains("hidden"),
    bMovingHidden: getEl("b-moving").classList.contains("hidden"),
    compatHidden: getEl("fld-compat").classList.contains("hidden"),
    maxGapHidden: getEl("fld-max-gap").classList.contains("hidden"),
    calendarHidden: getEl("fld-calendar").classList.contains("hidden"),
    climWinHidden: getEl("fld-clim-windows").classList.contains("hidden"),
    maxPadHidden: getEl("fld-max-pad").classList.contains("hidden"),
    pctilesHidden: getEl("fld-pctiles").classList.contains("hidden"),
    stdsHidden: getEl("fld-stds").classList.contains("hidden"),
    stdLowHidden: getEl("fld-std-low").classList.contains("hidden"),
  };
}

const results = {
  globStar: runScenario({ data: "*.nc" }),
  globBracket: runScenario({ data: "[12]*.nc" }),
  yamlDotNan: runScenario({ data: ".nan" }),
  matDetectc: runScenario({ out: "outputs/res.nc", out_format: "mat_detectc", mat_layout: "detectc" }),
  matV73Detectc: runScenario({ out: "outputs/res.nc", out_format: "mat", mat_layout: "detectc" }),
  winPath: runScenario({ out: "C:\\v1.0\\result", out_format: "mat" }),
  badMaskNums: runScenario({ "mask-mode": "values", "m-exval": "-2.0 C", "m-exr0": "abc", "m-exr1": "-2" }),
  emptyMinDur: runScenario({ min_duration: "" }),
  monthlyStd: runMonthlyToggleScenario({ bkind: "moving", calendar: "noleap", out_format: "mat_detectc", std_low: "1.5" }),
  monthlyHighOnly: runMonthlyToggleScenario({ event: "high", std_low: "" }),
  csvEntries: runScenario({ out: "outputs/res.nc", out_format: "csv_entries" }),
  auxMask: runScenario({
    "mask-mode": "aux",
    "m-aux-var": "sic",
    "m-aux-max": "15",
    "m-aux-inc": "left",
    "m-aux-naval": "255",
    "m-aux-exval": "253, 254",
    "m-aux-nan": "true",
  }),
  auxMaskOverlap: runScenario({
    "mask-mode": "aux",
    "m-aux-var": "sic",
    "m-aux-max": "15",
    "m-aux-naval": "254, 255",
    "m-aux-exval": "255",
    "m-aux-nan": "true",
  }),
  auxMaskNoRule: runScenario({
    "mask-mode": "aux",
    "m-aux-var": "sic",
    "m-aux-max": "",
    "m-aux-naval": "255",
    "m-aux-exval": "",
    "m-aux-nan": "true",
  }),
  auxMaskBad: runScenario({
    "mask-mode": "aux",
    "m-aux-var": "sic",
    "m-aux-max": "15",
    "m-aux-naval": "notnum",
    "m-aux-exval": "Infinity",
    "m-aux-nan": "true",
  }),
  missingMask: runScenario({"mask-mode":"file"}),
  partialMask: runScenario({"mask-mode":"values", "m-exval":"99,abc", "m-vr0":"2"}),
  missingBound: runScenario({"lb-on":true,"lb-val":""}),
  badClim: runScenario({clim_out:"clim.csv"}),
  badCount: runScenario({min_valid_count:-1}),
  tiny: runScenario({pctile_low:1e-7, "rg-on":true, "rg-lat0":-1e-7}),
  persistent: runScenario({ cache_dir: "scratch/cache" }),
  badPersistent: runScenario({ cache_dir: "scratch/cache", io_strategy: "tile" }),
  cacheConflict: runScenario({ cache_dir: "cache", spool_dir: "tmp" }),
  shardManualZarr: runScenario({ out: "outputs/res.zarr", shard: "1/4", zarr_region: true }),
  shardAutoZarr: runScenario({ out: "outputs/res.zarr", shard: "auto", zarr_region: true }),
  shardExplicit: runScenario({ out: "outputs/res.parquet", shard: "0/16" }),
  shardBadAndZarrWarn: runScenario({ out: "outputs/res.nc", shard: "16/16", zarr_region: true }),
};
process.stdout.write(JSON.stringify(results));
"""
    res = json.loads(run_page_script(scenarios))

    for case in ("missingMask", "partialMask", "missingBound", "badClim", "badCount",
                 "auxMaskOverlap", "auxMaskNoRule", "auxMaskBad"):
        assert res[case]["blocked"] and not res[case]["hints"], case
    tiny = yaml.safe_load(res["tiny"]["yamlText"])
    assert tiny["pctile_low"] == 1e-7 and tiny["region"]["lat"][0] == -1e-7

    # 1. Globs starting with '*' / '[' and YAML special float '.nan' stay quoted strings under PyYAML.
    assert yaml.safe_load(res["globStar"]["yamlText"])["data"] == "*.nc"
    assert yaml.safe_load(res["globBracket"]["yamlText"])["data"] == "[12]*.nc"
    assert yaml.safe_load(res["yamlDotNan"]["yamlText"])["data"] == ".nan"

    # 2. mat_detectc hides #fld-mat_layout and omits mat_layout; mat exposes it and emits detectc.
    assert res["matDetectc"]["matLayoutHidden"] is True
    parsed_dc = yaml.safe_load(res["matDetectc"]["yamlText"])
    assert parsed_dc["out_format"] == "mat_detectc"
    assert "mat_layout" not in parsed_dc

    assert res["matV73Detectc"]["matLayoutHidden"] is False
    parsed_mat = yaml.safe_load(res["matV73Detectc"]["yamlText"])
    assert parsed_mat["out_format"] == "mat"
    assert parsed_mat["mat_layout"] == "detectc"

    # 3. Windows path with dot in parent folder appends .mat cleanly and round-trips through PyYAML.
    parsed_win = yaml.safe_load(res["winPath"]["yamlText"])
    assert parsed_win["out"] == r"C:\v1.0\result.mat"

    # 4. Non-numeric value-mask fields and empty min_duration warn instead of emitting NaN / null.
    assert "NaN" not in res["badMaskNums"]["yamlText"]
    assert len(res["badMaskNums"]["warns"]) >= 2
    assert "min_duration" not in yaml.safe_load(res["emptyMinDur"]["yamlText"])
    assert res["emptyMinDur"]["warns"]

    # 5. Monthly toggle hides baseline.kind (shows start/end only), defaults to std (1σ), hides all daily-only controls.
    ms = res["monthlyStd"]
    assert ms["bkindHidden"] is True and ms["bFixedHidden"] is False and ms["bMovingHidden"] is True
    assert ms["compatHidden"] is True and ms["maxGapHidden"] is True
    assert ms["calendarHidden"] is True and ms["climWinHidden"] is True and ms["maxPadHidden"] is True
    assert ms["pctilesHidden"] is True and ms["stdsHidden"] is False
    parsed_ms = yaml.safe_load(ms["yamlText"])
    assert parsed_ms["freq"] == "monthly"
    assert parsed_ms["baseline"] == {"kind": "fixed", "start": "1982-01-01", "end": "2011-12-31"}
    assert parsed_ms["data"] == "data/SST_monthly_1982_2025.nc"
    assert parsed_ms["threshold_method"] == "std"
    assert parsed_ms["std_high"] == 1.0 and parsed_ms["std_low"] == 1.5
    assert parsed_ms["min_duration"] == 1
    for daily_key in ("pctile_high", "pctile_low", "max_gap", "compat", "calendar", "out_format"):
        assert daily_key not in parsed_ms

    # 5b. High-only event hides & omits std_low without warning even if std_low is blank.
    mh = res["monthlyHighOnly"]
    assert mh["stdLowHidden"] is True and not mh["warns"]
    parsed_mh = yaml.safe_load(mh["yamlText"])
    assert parsed_mh["std_high"] == 1.0 and "std_low" not in parsed_mh

    # 6. csv_entries rewrites .nc -> .csv and emits out_format: csv_entries.
    parsed_ce = yaml.safe_load(res["csvEntries"]["yamlText"])
    assert parsed_ce["out"] == "outputs/res.csv"
    assert parsed_ce["out_format"] == "csv_entries"

    # 7. Auxiliary mask builder serializes aux_na_value / aux_exclude_value and catches overlap / no-op / bad numbers.
    parsed_aux = yaml.safe_load(res["auxMask"]["yamlText"])["mask"]
    assert not res["auxMask"]["warns"]
    assert parsed_aux["aux"] == "sic"
    assert parsed_aux["aux_max"] == 15
    assert parsed_aux["aux_inclusive"] == "left"
    assert parsed_aux["aux_na_value"] == 255
    assert parsed_aux["aux_exclude_value"] == [253, 254]
    assert parsed_aux["aux_nan_as_valid"] is True

    assert any("overlap" in w[1].lower() for w in res["auxMaskOverlap"]["warns"])
    assert any("aux_na_value" in w[1] for w in res["auxMaskNoRule"]["warns"])
    assert len(res["auxMaskBad"]["warns"]) >= 2
    assert "NaN" not in res["auxMaskBad"]["yamlText"] and "Infinity" not in res["auxMaskBad"]["yamlText"]

    # 8. HPC shard and zarr_region controls serialize cleanly and warn on invalid shard / non-zarr output.
    assert yaml.safe_load(res["persistent"]["yamlText"])["cache_dir"] == "scratch/cache"
    assert any("cache_dir" in w[1] for w in res["badPersistent"]["warns"])
    assert res["badPersistent"]["blocked"] and res["cacheConflict"]["blocked"]
    assert res["shardBadAndZarrWarn"]["blocked"]
    assert not res["persistent"]["blocked"]
    assert res["shardManualZarr"]["hints"][0][1].endswith("--init-zarr --shards 4")
    assert "res.shard_*_of_0004.parquet" in res["shardManualZarr"]["hints"][-1][1]
    assert res["shardAutoZarr"]["hints"][0][1].endswith("--init-zarr --shards N")
    assert res["shardExplicit"]["hints"][0][1] == "marine-extremes-run config.yaml --dry-run"
    assert res["shardExplicit"]["hints"][1][1] == "marine-extremes-run config.yaml"
    assert "res.shard_*_of_0016.parquet" in res["shardExplicit"]["hints"][-1][1]
    parsed_sz = yaml.safe_load(res["shardAutoZarr"]["yamlText"])
    assert not res["shardAutoZarr"]["warns"]
    assert parsed_sz["shard"] == "auto" and parsed_sz["zarr_region"] is True

    parsed_se = yaml.safe_load(res["shardExplicit"]["yamlText"])
    assert not res["shardExplicit"]["warns"]
    assert parsed_se["shard"] == "0/16" and "zarr_region" not in parsed_se

    assert any("shard" in w[1].lower() for w in res["shardBadAndZarrWarn"]["warns"])
    assert any("zarr_region" in w[1] for w in res["shardBadAndZarrWarn"]["warns"])
    parsed_sbad = yaml.safe_load(res["shardBadAndZarrWarn"]["yamlText"])
    assert "shard" not in parsed_sbad and parsed_sbad["zarr_region"] is True


def test_out_format_rewrites_conflicting_extension(sample_nc, tmp_path):
    path, _ = sample_nc
    cfg = {
        "data": str(path),
        "var": "sst",
        "out": str(tmp_path / "result.nc"),
        "out_format": "mat_detectc",
        "baseline": {"kind": "fixed"},
        "memory_limit": "1GB",
    }
    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text(yaml.dump(cfg))
    result = run_from_config(cfg_path)
    assert result.out_path == tmp_path / "result.mat"
    assert not (tmp_path / "result.nc").exists()
    assert (tmp_path / "result.mat").read_bytes()[:10] == b"MATLAB 7.3"
    result.close()

    da = xr.DataArray(
        np.random.default_rng(1).normal(20, 1, (400, 2, 2)),
        dims=("time", "lat", "lon"),
        coords={"time": pd.date_range("2010-01-01", periods=400)},
    )
    with mx.detect(da, baseline=("2010-01-01", "2010-12-31"), out=tmp_path / "direct.nc", out_format="mat") as res:
        assert res.out_path == tmp_path / "direct.mat"
    with mx.detect(da, baseline=("2010-01-01", "2010-12-31"), out=tmp_path / "auto.nc") as res:
        assert res.out_path == tmp_path / "auto.nc"
    with mx.detect(da, baseline=("2010-01-01", "2010-12-31"), out=tmp_path / "plain", out_format="netcdf") as res:
        assert res.out_path == tmp_path / "plain.nc"


def test_run_from_config_rejects_overlapping_output(sample_nc, tmp_path):
    path, ds = sample_nc
    cfg_path = tmp_path / "bad.yaml"
    cfg_path.write_text(yaml.dump({"data": str(path), "out": str(path)}))
    with pytest.raises(ValueError, match="overlaps input"):
        run_from_config(cfg_path)


def test_run_from_config_custom_compat_named_custom(sample_nc, tmp_path):
    path, ds = sample_nc
    cfg = {
        "data": str(path),
        "var": "sst",
        "event": "high",
        "baseline": {"kind": "fixed"},
        "memory_limit": "1GB",
        "compat": {"quantile_method": "type5", "strict_inequality": False, "var_ddof": 0},
    }
    cfg_path = tmp_path / "c.yaml"
    cfg_path.write_text(yaml.dump(cfg))
    with run_from_config(cfg_path) as result:
        assert result.metadata["compat"] == "custom"


def test_run_from_config_mask_file_plus_aux_file(sample_nc, tmp_path):
    path, ds = sample_nc
    spatial = xr.DataArray(
        np.ones((5, 5), dtype=bool), dims=["lat", "lon"],
        coords={"lat": ds.lat, "lon": ds.lon},
    )
    spatial[0, 0] = False
    mask_path = tmp_path / "roi.nc"
    spatial.to_dataset(name="roi").to_netcdf(mask_path)
    aux_path = tmp_path / "ice.nc"
    ds[["ice"]].to_netcdf(aux_path)
    cfg = {
        "data": str(path),
        "var": "sst",
        "event": "high",
        "baseline": {"kind": "fixed"},
        "memory_limit": "1GB",
        "mask": {
            "file": str(mask_path), "var": "roi",
            "aux_file": str(aux_path), "aux": "ice",
            "aux_max": 0.15, "aux_nan_as_valid": True,
        },
    }
    cfg_path = tmp_path / "c.yaml"
    cfg_path.write_text(yaml.dump(cfg))
    with run_from_config(cfg_path) as result:
        assert len(result.events) >= 0


def test_detect_rejects_out_overlapping_input(sample_nc, tmp_path):
    path, _ = sample_nc
    orig = path.read_bytes()
    with pytest.raises(ValueError, match="overlaps input"):
        mx.detect(str(path), var="sst", out=str(path), memory_limit="1GB")
    assert path.read_bytes() == orig
    with pytest.raises(ValueError, match="overlaps input"):
        mx.detect([str(path)], var="sst", out=str(path), memory_limit="1GB")
    assert path.read_bytes() == orig
    ds = xr.open_dataset(path)
    try:
        with pytest.raises(ValueError, match="overlaps input"):
            mx.detect(ds, var="sst", out=str(path), memory_limit="1GB")
        with pytest.raises(ValueError, match="overlaps input"):
            mx.detect(ds.sst, out=str(path), memory_limit="1GB")
    finally:
        ds.close()
    assert path.read_bytes() == orig


def test_detect_in_memory_input_still_guards_output_dirs(tmp_path):
    times = pd.date_range("2000-01-01", periods=400)
    arr = 20 + np.random.default_rng(0).normal(0, 1, (400, 2, 2))
    keep = tmp_path / "keep.zarr"
    keep.mkdir()
    (keep / "precious.txt").write_text("keep")
    with pytest.raises(ValueError, match="non-Zarr directory"):
        mx.detect(arr, time=times, out=str(keep), memory_limit="1GB")
    assert (keep / "precious.txt").read_text() == "keep"
    with pytest.raises(ValueError, match="existing directory"):
        mx.detect(arr, time=times, out="", out_format="zarr", memory_limit="1GB")


def test_detect_numeric_sequence_with_out_still_works(tmp_path):
    times = pd.date_range("2000-01-01", periods=400)
    values = (20 + np.random.default_rng(0).normal(0, 1, 400)).tolist()
    with mx.detect(values, time=times, out=str(tmp_path / "seq.nc"), memory_limit="1GB") as res:
        assert len(res.events) >= 0


def test_detect_region_matches_presliced_input(sample_nc, tmp_path):
    path, ds = sample_nc
    warm = ds.sst.values.copy()
    warm[100:130, 2, 2] += 8.0
    ds = ds.assign(sst=(ds.sst.dims, warm))
    ds.to_netcdf(path)
    region = {"lat": [-38.0, -32.0], "lon": [142.0, 148.0]}
    with mx.detect(
        str(path), var="sst", region=region, event="both",
        baseline=("2000-01-01", "2000-06-30"), memory_limit="1GB",
        out=str(tmp_path / "reg.nc"),
    ) as r_reg:
        n_reg = len(r_reg.events)
        assert n_reg > 0
        assert r_reg.events.spatial_shape == ds.sst.sel(lat=slice(-38.0, -32.0), lon=slice(142.0, 148.0)).shape[1:]
        df_reg = r_reg.events.to_pandas().sort_values(["date_start", "lat_idx", "lon_idx"]).reset_index(drop=True)
    sliced = ds.sst.sel(lat=slice(-38.0, -32.0), lon=slice(142.0, 148.0))
    with mx.detect(
        sliced, event="both", baseline=("2000-01-01", "2000-06-30"),
        memory_limit="1GB", out=str(tmp_path / "pre.nc"),
    ) as r_pre:
        assert len(r_pre.events) == n_reg
        df_pre = r_pre.events.to_pandas().sort_values(["date_start", "lat_idx", "lon_idx"]).reset_index(drop=True)
        pd.testing.assert_frame_equal(df_reg, df_pre)
    with pytest.raises(ValueError, match="time dimension"):
        mx.detect(str(path), var="sst", region={"time": [2000, 2001]}, memory_limit="1GB")


def test_detect_region_slices_full_grid_mask(sample_nc, tmp_path):
    path, ds = sample_nc
    warm = ds.sst.values.copy()
    warm[100:130, 2, :] += 8.0
    ds = ds.assign(sst=(ds.sst.dims, warm))
    ds.to_netcdf(path)
    mask = xr.DataArray(
        np.ones((365, 5, 5), dtype=bool), dims=["time", "lat", "lon"],
        coords={"time": ds.time, "lat": ds.lat, "lon": ds.lon},
    )
    mask[:, 2, :] = False
    with mx.detect(
        str(path), var="sst", region={"lat": [-38.0, -32.0]}, mask=mask,
        baseline=("2000-01-01", "2000-06-30"), memory_limit="1GB",
        out=str(tmp_path / "reg_mask.nc"),
    ) as res:
        assert res.events.spatial_shape == (3, 5)
        assert len(res.events) == 0
    with mx.detect(
        str(path), var="sst", region={"lat": [-38.0, -32.0]},
        baseline=("2000-01-01", "2000-06-30"), memory_limit="1GB",
        out=str(tmp_path / "reg_nomask.nc"),
    ) as res:
        assert len(res.events) > 0


def test_monthly_std_threshold_fixed_detrended_moving_and_config(tmp_path):
    """Monthly input with mean +/- k*std detects exact months across baselines and YAML config."""
    times = pd.date_range("2000-01-01", periods=20 * 12, freq="MS")
    rng = np.random.default_rng(7)
    months = np.arange(len(times)) % 12
    base_curve = 18.0 + 4.0 * np.sin(2.0 * np.pi * months / 12.0)
    vals = base_curve + rng.normal(0.0, 0.5, size=len(times))
    # Inject a strong warm event in 2015-07 (idx = 15*12 + 6) and cold event in 2016-01 (idx = 16*12)
    vals[15 * 12 + 6] += 4.5
    vals[16 * 12 + 0] -= 4.5
    da = xr.DataArray(
        vals[:, None, None],
        dims=("time", "lat", "lon"),
        coords={"time": times, "lat": [5.0], "lon": [190.0]},
        name="sst",
    )

    # Exact climatology check (ddof=1 default and ddof=0 via oliver)
    clim_ds = mx.compute_climatology(
        da, baseline=("2000-01-01", "2014-12-31"), freq="monthly",
        threshold_method="std", std_high=1.0, std_low=1.5,
    )
    ref_mat = vals[: 15 * 12].reshape(15, 12)
    np.testing.assert_allclose(clim_ds["seas"].values[0, 0], ref_mat.mean(axis=0), rtol=1e-12)
    np.testing.assert_allclose(clim_ds["thresh_high"].values[0, 0], ref_mat.mean(axis=0) + 1.0 * ref_mat.std(axis=0, ddof=1), rtol=1e-12)
    np.testing.assert_allclose(clim_ds["thresh_low"].values[0, 0], ref_mat.mean(axis=0) - 1.5 * ref_mat.std(axis=0, ddof=1), rtol=1e-12)

    clim_ddof0 = mx.compute_climatology(
        da, baseline=("2000-01-01", "2014-12-31"), freq="monthly",
        threshold_method="std", std_high=1.0, std_low=1.0, compat="oliver",
    )
    np.testing.assert_allclose(clim_ddof0["thresh_high"].values[0, 0], ref_mat.mean(axis=0) + ref_mat.std(axis=0, ddof=0), rtol=1e-12)

    # Detection via FixedBaseline, DetrendedBaseline, MovingBaseline, and YAML config
    nc_path = tmp_path / "monthly.nc"
    da.to_dataset().to_netcdf(nc_path)
    cfg = {
        "data": str(nc_path),
        "var": "sst",
        "out": str(tmp_path / "monthly_entries.csv"),
        "out_format": "csv_entries",
        "freq": "monthly",
        "event": "both",
        "baseline": {"kind": "fixed", "start": "2000-01-01", "end": "2014-12-31"},
        "threshold_method": "std",
        "std_high": 1.0,
        "std_low": 1.0,
        "min_duration": 1,
        "max_gap": 0,
    }
    cfg_path = tmp_path / "monthly.yaml"
    cfg_path.write_text(yaml.dump(cfg))
    with run_from_config(cfg_path) as res:
        assert res.metadata["threshold_method"] == "std"
        df = res.events.to_pandas()
        assert ((df["event_type"] == "high") & (df["date_start"].astype(str).str.startswith("2015-07"))).any()
        assert ((df["event_type"] == "low") & (df["date_start"].astype(str).str.startswith("2016-01"))).any()

    with mx.detect(da, freq="monthly", event="both", baseline=mx.DetrendedBaseline("linear"), threshold_method="std", std_high=1.0, std_low=1.0) as r_det:
        assert len(r_det.events) > 0
    with mx.detect(da, freq="monthly", event="both", baseline=mx.MovingBaseline(window_years=11), threshold_method="std", std_high=1.0, std_low=1.0) as r_mov:
        assert len(r_mov.events) > 0

    with pytest.raises(ValueError, match="threshold_method"):
        mx.detect(da, freq="monthly", threshold_method="zscore")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="std_high"):
        mx.detect(da, freq="monthly", threshold_method="std", std_high=0.0)

    # Single-year monthly pool (valid == 1) with ddof=1 leaves std thresholds NaN while seas stays finite
    one_yr = da.isel(time=slice(0, 12))
    c_one = mx.compute_climatology(one_yr, freq="monthly", threshold_method="std", std_high=1.0, std_low=1.0)
    assert np.all(np.isfinite(c_one["seas"].values))
    assert np.all(np.isnan(c_one["thresh_high"].values))
    assert np.all(np.isnan(c_one["thresh_low"].values))


def test_region_aliases_and_longitude_wraparound(tmp_path):
    """region resolves lat/latitude & lon/longitude aliases, converts 0..360/-180..180, and wraps 180°/0°."""
    times = pd.date_range("2010-01-01", periods=120)
    rng = np.random.default_rng(11)

    # 1. 0..360 longitude with latitude/longitude dim names
    lats = np.array([-20.0, -10.0, 0.0, 10.0, 20.0])
    lons_360 = np.arange(0.0, 360.0, 10.0)
    da_360 = xr.DataArray(
        20.0 + rng.normal(0.0, 0.5, (len(times), len(lats), len(lons_360))),
        dims=("time", "latitude", "longitude"),
        coords={"time": times, "latitude": lats, "longitude": lons_360},
        name="sst",
    )
    # Alias lat/lon + negative bounds [-170, -120] on 0..360 grid -> [190..240]
    with mx.detect(da_360, region={"lat": [-10.0, 10.0], "lon": [-170.0, -120.0]}, memory_limit="1GB") as r1:
        assert r1.events.spatial_dims == ("latitude", "longitude")
        np.testing.assert_allclose(r1.events.spatial_coords["latitude"], [-10.0, 0.0, 10.0])
        np.testing.assert_allclose(r1.events.spatial_coords["longitude"], [190.0, 200.0, 210.0, 220.0, 230.0, 240.0])

    # Wrap across prime meridian [350, 20] on 0..360 grid -> [350, 0, 10, 20]
    with mx.detect(da_360, region={"lat": [0.0, 10.0], "lon": [350.0, 20.0]}, memory_limit="1GB") as r2:
        np.testing.assert_allclose(r2.events.spatial_coords["longitude"], [350.0, 0.0, 10.0, 20.0])

    # 2. -180..180 longitude wrapping across antimeridian [170, -170] with matching DataArray mask
    lons_180 = np.arange(-175.0, 180.0, 10.0)
    da_180 = xr.DataArray(
        20.0 + rng.normal(0.0, 0.5, (len(times), len(lats), len(lons_180))),
        dims=("time", "latitude", "longitude"),
        coords={"time": times, "latitude": lats, "longitude": lons_180},
        name="sst",
    )
    # Alias mask dims (lat/lon) against latitude/longitude data dims + descending lon wraparound
    mask_alias = xr.DataArray(
        np.ones((len(lats), len(lons_180)), dtype=bool),
        dims=("lat", "lon"),
        coords={"lat": lats, "lon": lons_180},
    )
    with mx.detect(da_180, region={"lat": [0.0, 10.0], "lon": [170.0, -170.0]}, mask=mask_alias, memory_limit="1GB") as r3:
        np.testing.assert_allclose(r3.events.spatial_coords["longitude"], [175.0, -175.0])

    da_desc = da_180.isel(longitude=slice(None, None, -1))
    with mx.detect(da_desc, region={"lat": [0.0, 10.0], "lon": [170.0, -170.0]}, memory_limit="1GB") as r4:
        np.testing.assert_allclose(r4.events.spatial_coords["longitude"], [175.0, -175.0])


def test_csv_entries_and_to_entries_chronological_format(tmp_path):
    """csv_entries and EventCatalog.to_entries() export chronological YYYYMMDD-YYYYMMDD + N/S/E/W rows."""
    times = pd.date_range("2001-01-01", periods=365)
    vals = np.full((365, 2, 2), 20.0)
    # Create an earlier event on pixel (1, 1) and a later event on pixel (0, 0) to verify chronological sort
    vals[10:16, 1, 1] = 28.0  # 20010111-20010116 at -33.5°S, 150.5°E
    vals[40:46, 0, 0] = 29.0  # 20010210-20010215 at 5°N, 170°W (lon=190.0)
    da = xr.DataArray(
        vals,
        dims=("time", "lat", "lon"),
        coords={"time": times, "lat": [5.0, -33.5], "lon": [190.0, 150.5]},
        name="sst",
    )
    out_csv = tmp_path / "events_entries.nc"
    with mx.detect(
        da, event="high", baseline=mx.FixedThreshold(threshold_high=25.0, climatology=20.0),
        out=out_csv, out_format="csv_entries",
    ) as res:
        assert res.out_path == tmp_path / "events_entries.csv"
        assert len(res.events) == 2
        df_disk = pd.read_csv(res.out_path)
        assert list(df_disk["period"]) == ["20010111-20010116", "20010210-20010215"]
        assert list(df_disk["location"]) == ["33.5°S, 150.5°E", "5°N, 170°W"]
        pd.testing.assert_frame_equal(df_disk, res.events.to_entries(), check_dtype=False)

    # 1D station (no lat/lon) omits location column cleanly
    with mx.detect(
        vals[:, 0, 0], time=times, event="high",
        baseline=mx.FixedThreshold(threshold_high=25.0, climatology=20.0),
        out=tmp_path / "station_entries.csv", out_format="entries",
    ) as res_1d:
        df_1d = pd.read_csv(res_1d.out_path)
        assert "location" not in df_1d.columns
        assert list(df_1d["period"]) == ["20010210-20010215"]

    # Reopening csv_entries via mx.open() parses YYYYMMDD integer dates cleanly (including pre-1000 years)
    with mx.open(tmp_path / "events_entries.csv") as reopened:
        assert len(reopened.events) == 2
        assert str(reopened.events.to_pandas()["date_start"].iloc[0]).startswith("2001-01-11")
    from marine_extremes.calendar import parse_csv_date_series
    early = parse_csv_date_series(pd.Series([5000101, 5000110]), calendar="noleap")
    assert early.to_pylist() == ["0500-01-01", "0500-01-10"]

    # Zero events, string coordinates, and projected x/y coordinates never crash or emit fake degrees
    with mx.detect(
        da, event="high", baseline=mx.FixedThreshold(threshold_high=99.0, climatology=20.0),
        out=tmp_path / "empty_entries.csv", out_format="csv_entries",
    ) as res_empty:
        assert len(res_empty.events) == 0
        assert len(pd.read_csv(res_empty.out_path)) == 0

    da_str = xr.DataArray(
        vals[:, :, 0], dims=("time", "lat"), coords={"time": times, "lat": ["A", "B"]}, name="sst"
    )
    with mx.detect(da_str, event="high", baseline=mx.FixedThreshold(threshold_high=25.0, climatology=20.0)) as r_str:
        e_str = r_str.events.to_entries()
        assert "location" not in e_str.columns and len(e_str) == 1

    da_xy = xr.DataArray(
        vals, dims=("time", "y", "x"),
        coords={"time": times, "y": [500000.0, 600000.0], "x": [100000.0, 200000.0]}, name="sst",
    )
    with mx.detect(da_xy, event="high", baseline=mx.FixedThreshold(threshold_high=25.0, climatology=20.0)) as r_xy:
        assert "location" not in r_xy.events.to_entries().columns


def test_run_from_config_region_preslices_aux_mask_including_wrap(tmp_path, monkeypatch):
    """run_from_config keeps mask.aux lazy through build_mask and region-slices it (including wrapped lon) before evaluation."""
    import marine_extremes.config as cfg_mod
    from marine_extremes.masking import LazyMask

    times = pd.date_range("2000-01-01", "2002-12-31", freq="D")
    nt = len(times)
    lats = np.arange(-20.0, 80.0, 10.0)   # 10 lats
    lons = np.arange(0.0, 360.0, 10.0)    # 36 lons in 0..360
    rng = np.random.default_rng(7)
    sst = 20.0 + rng.normal(0.0, 0.3, size=(nt, lats.size, lons.size))
    sst[40:50, 8:10, 0] = 28.0   # lat=60,70 lon=0
    sst[40:50, 8:10, 35] = 28.0  # lat=60,70 lon=350 (-10)
    ice = np.full((nt, lats.size, lons.size), np.nan, dtype=np.float32)
    ice[:, 9, 0] = 0.5  # mask out lat=70, lon=0

    nc_path = tmp_path / "global_ice.nc"
    xr.Dataset(
        {
            "sst": (("time", "lat", "lon"), sst),
            "ice": (("time", "lat", "lon"), ice),
        },
        coords={"time": times, "lat": lats, "lon": lons},
    ).to_netcdf(nc_path)

    built_masks: list[object] = []
    orig_build_mask = cfg_mod.build_mask

    def spy_build_mask(*args, **kwargs):
        out = orig_build_mask(*args, **kwargs)
        built_masks.append(out)
        return out

    seen_eval_aux_shapes: list[tuple[int, ...]] = []
    orig_eval = LazyMask.eval_tile_for_rust_inplace

    def spy_eval(self, *args, **kwargs):
        if self._aux_arr is not None:
            seen_eval_aux_shapes.append(tuple(self._aux_arr.shape))
        return orig_eval(self, *args, **kwargs)

    monkeypatch.setattr(cfg_mod, "build_mask", spy_build_mask)
    monkeypatch.setattr(LazyMask, "eval_tile_for_rust_inplace", spy_eval)

    cfg_path = tmp_path / "wrap_ice.yaml"
    out_path = tmp_path / "wrap_ice.parquet"
    cfg_path.write_text(
        f"data: {nc_path}\n"
        "var: sst\n"
        f"out: {out_path}\n"
        "event: high\n"
        "region: {lat: [60, 70], lon: [-10, 10]}\n"
        "baseline:\n  kind: threshold\n  threshold_high: 25.0\n  climatology: 20.0\n"
        "mask:\n  aux: ice\n  aux_max: 0.15\n  aux_nan_as_valid: true\n  scope: step\n",
        encoding="utf-8",
    )

    with mx.run_from_config(cfg_path) as res:
        # Must stay lazy in config.py (hash parity with Python API) and slice to (nt, 2 lats, 3 lons: 350, 0, 10) before evaluation
        assert len(built_masks) == 1 and isinstance(built_masks[0], LazyMask)
        assert seen_eval_aux_shapes and set(seen_eval_aux_shapes) == {(nt, 2, 3)}
        df = res.events.to_pandas()
        # lat=60,70 at lon=350 (2 events) + lat=60 at lon=0 (1 event); lat=70 at lon=0 is ice-masked
        assert len(df) == 3
        assert not ((df["lat"] == 70.0) & (df["lon"] == 0.0)).any()


def test_run_from_config_shard_and_init_zarr_validation(sample_nc, tmp_path):
    """Config YAML shard/zarr_region, CLI overrides, and init_zarr_from_config guardrails."""
    from marine_extremes.config import init_zarr_from_config
    from marine_extremes.config import main as run_cli_main

    path, _ = sample_nc
    out_pq = tmp_path / "cfg_sharded.parquet"
    cfg_path = tmp_path / "cfg_shard.yaml"
    cfg_path.write_text(
        yaml.dump(
            {
                "data": str(path),
                "var": "sst",
                "out": str(out_pq),
                "event": "high",
                "baseline": {"kind": "fixed"},
                "shard": "0/2",
            }
        ),
        encoding="utf-8",
    )

    # YAML shard=0/2 runs shard 0, while explicit shard="1/2" overrides YAML
    with run_from_config(cfg_path) as r0:
        assert r0.metadata["shard_index"] == 0 and r0.metadata["shard_count"] == 2
        assert r0.out_path == tmp_path / "cfg_sharded.shard_0000_of_0002.parquet"
    with run_from_config(cfg_path, shard="1/2") as r1:
        assert r1.metadata["shard_index"] == 1 and r1.metadata["shard_count"] == 2
        assert r1.out_path == tmp_path / "cfg_sharded.shard_0001_of_0002.parquet"

    # init_zarr_from_config rejects non-.zarr output and missing out
    with pytest.raises(ValueError, match="\\.zarr"):
        init_zarr_from_config(cfg_path, shard_count=2)

    cfg_no_out = tmp_path / "cfg_no_out.yaml"
    cfg_no_out.write_text(yaml.dump({"data": str(path), "var": "sst"}), encoding="utf-8")
    with pytest.raises(ValueError, match="must specify 'out'"):
        init_zarr_from_config(cfg_no_out, shard_count=2)

    # CLI --init-zarr without valid --shards fails cleanly
    with pytest.raises(SystemExit):
        run_cli_main([str(cfg_path), "--init-zarr"])
    with pytest.raises(SystemExit):
        run_cli_main([str(cfg_path), "--init-zarr", "--shards", "0"])


def test_external_harmonic_diagnostics_yaml(tmp_path, sample_nc):
    path, ds = sample_nc
    seasonal = mx.fit_seasonal(ds.sst)
    fit = tmp_path / "seasonal.nc"
    seasonal.to_netcdf(fit)
    cfg = {
        "data": str(path), "var": "sst", "out": str(tmp_path / "det.nc"),
        "event": "both", "return_diagnostics": True,
        "baseline": {"kind": "external", "seas": str(fit), "thresh_high": str(fit), "thresh_low": str(fit)},
    }
    config = tmp_path / "fit.yaml"
    config.write_text(yaml.safe_dump(cfg))
    reference = mx.detect(ds.sst, baseline=mx.ExternalClimatology.from_dataset(seasonal), event="both", return_diagnostics=True)
    with run_from_config(config) as result:
        np.testing.assert_allclose(result.anomaly_ts, reference.anomaly_ts)
        assert result.events.to_arrow().equals(reference.events.to_arrow())
