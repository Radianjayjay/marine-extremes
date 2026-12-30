import json

import pytest
import yaml

from marine_extremes import config as config_backend
from tests.workflows.builder import (
    _run_builder,
    _synthetic_netcdf,
    _write_yaml,
)
from tests.workflows.test_web_handoff import browser as browser
from tests.workflows.test_web_handoff import page as page

pytestmark = pytest.mark.usefixtures("_builder_repo_cwd")


def test_config_builder_fields_are_detect_params(repo_root):
    """Every field id in docs/config-builder.html must map to a real detect() parameter."""
    import inspect
    import re

    from marine_extremes.api import detect

    html = (repo_root / "docs" / "config-builder.html").read_text(encoding="utf-8")
    ids = set(re.findall(r'<(?:input|select|textarea)\b[^>]*\bid="([^"]+)"', html))
    assert {"data", "var", "event", "out"} <= ids
    params = set(inspect.signature(detect).parameters)
    ui_only = {
        "preset", "steps", "cells", "yaml-file", "agent-trial",
        "data", "dp-on", "dp-start", "dp-end", "rg-on", "rg-lat0", "rg-lat1", "rg-lon0", "rg-lon1", "lb-on",
        "lb-val", "bkind", "b-start", "b-end", "b-window", "b-center", "b-boundary", "b-method", "b-deseas",
        "b-dstart", "b-dend", "b-thi", "b-tlo", "b-tclim", "b-seas", "b-xhi", "b-xlo", "mask-mode",
        "m-aux-var", "m-aux-file", "m-aux-max", "m-aux-inc", "m-aux-naval", "m-aux-exval", "m-aux-nan",
        "m-scope", "m-maxex", "m-exval", "m-datavar", "m-exr0", "m-exr1", "m-vr0", "m-vr1", "m-file-path",
        "m-file-var", "m-invert",
    }
    unknown = ids - params - ui_only
    assert not unknown, f"config-builder.html ids not in detect(): {sorted(unknown)}"


def test_config_builder_language_toggle(repo_root):
    """EN mode must leave no Chinese in dropdown options; bilingual options carry both texts."""
    import re

    html = (repo_root / "docs" / "config-builder.html").read_text(encoding="utf-8")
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


def test_builder_bilingual_science_and_resume_guidance(repo_root):
    html = (repo_root / "docs" / "config-builder.html").read_text(encoding="utf-8")
    assert "gap-merged days can reverse the sign" in html and "合并间隔内的有效距平" in html
    assert "Rates can be zero" in html and "速率可以为零" in html
    assert html.count("For the low tail only") >= 2 and html.count("仅在低值检测中") >= 2
    cutoff = next(line for line in html.splitlines() if 'class="param-key">aux_max<' in line)
    assert "is-def" not in cutoff and "example" in cutoff and "示例" in cutoff
    for value in ("<code>None</code>", "15%", "<code>0.15</code>", "<code>15</code>"):
        assert cutoff.count(value) == 2
    assert "Parquet, NetCDF and Zarr" in html and "Parquet、NetCDF 和 Zarr" in html
    assert "Other formats are recomputed" in html and "其他格式会重新计算" in html
    resume = next(line for line in html.splitlines() if 'id="resume"' in line)
    assert resume.count(".mx_shards/") == 2
    assert "identity and content integrity" in resume and "身份和内容完整性" in resume
    assert "input-buffer memory and spool storage" in html and "输入缓冲区内存和临时文件占用" in html
    agreement = next(line for line in html.splitlines() if "4,344,897" in line)
    assert agreement.count('compat="m_mhw"') == 2


def test_unfinished_duration_survives_cancelled_import_and_frequency_changes(page, repo_root):
    page.goto((repo_root / "docs/config-builder.html").as_uri())
    page.fill("#data", "observations.nc")
    page.fill("#out", "events.nc")
    assert page.is_enabled("#dl-btn")
    duration = page.locator("#min_duration")
    duration.evaluate("el => el.closest('details').open = true")
    duration.press_sequentially("1e")

    def assert_invalid():
        assert duration.evaluate("el => el.value === '' && el.validity.badInput")
        assert page.inner_text("#preview-state") == "Check settings"
        for button in ("#dl-btn", "#copy-btn", "#copy-agent-btn"):
            assert page.is_disabled(button)

    assert_invalid()
    page.get_by_text("Import YAML locally", exact=True).click()
    page.set_input_files("#yaml-file", {
        "name": "invalid.yaml", "mimeType": "text/yaml",
        "buffer": b"data: replacement.nc\nout: new.nc\nmin_duration: 0\n",
    })
    page.locator("#import-status").filter(has_text="Import cancelled").wait_for()
    assert page.input_value("#data") == "observations.nc"
    assert_invalid()
    for frequency in ("monthly", "daily"):
        page.click(f'[data-freq-btn="{frequency}"]')
        assert page.input_value("#freq") == frequency
        assert_invalid()
    duration.press("End")
    duration.press("2")
    assert yaml.safe_load(page.text_content("#yaml"))["min_duration"] == 100
    assert page.is_enabled("#dl-btn")
    duration.select_text()
    duration.press_sequentially("1e")
    assert_invalid()
    page.evaluate(r'() => importYaml("data: replacement.nc\nout: new.nc\nfreq: monthly")')
    assert yaml.safe_load(page.text_content("#yaml"))["min_duration"] == 1
    assert page.is_enabled("#dl-btn")


def test_builder_import_and_preview(run_page_script):
    run_page_script(r"""
const assert = require("node:assert/strict");
const { ctx, getEl } = loadPage();
ctx.jsyaml = vm.runInNewContext(parserSrc + "\njsyaml", {});
const yaml = () => getEl("yaml").textContent;
getEl("data").value = "daily.nc";
getEl("out").value = "events.nc";
getEl("b-end").value = "2011";
ctx.render();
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


def test_mask_round_trip_and_explicit_defaults(run_page_script):
    run_page_script(r"""
const assert = require("node:assert/strict");
const {ctx, getEl} = loadPage();
ctx.jsyaml = vm.runInNewContext(parserSrc + "\njsyaml", {});
const load = mask => ctx.importYaml(JSON.stringify({data: "in.nc", out: "out.nc", baseline: [1982, 2011], mask}));
const exported = () => JSON.parse(JSON.stringify(ctx.jsyaml.load(getEl("yaml").textContent)));
for (const mask of [
  {exclude_value: -999, atol: 0.01, valid_range: [null, 5]},
  {file: "ocean.nc", align_time: "date", time_dim: "time_counter", scope: "pixel", max_excluded_fraction: 0.1},
  {aux: "ice", aux_min: 0, aux_max: 0.15, aux_nan_as_valid: false, atol: 0},
]) {
  load({scope: "step", max_excluded_fraction: 0, aux_inclusive: true, ...mask});
  assert.deepEqual(exported().mask, mask);
  assert.deepEqual(exported().baseline, {kind: "fixed", start: "1982", end: "2011"});
}
getEl("mask-mode").value = "values";
getEl("m-exval").value = "99";
ctx.render();
assert.deepEqual(exported().mask, {exclude_value: 99, atol: 0});
const before = exported();
assert.throws(() => load({exclude_value: 0, aux_min: 1}), /mask.aux_min/);
assert.throws(() => load({aux: "ice", aux_min: 5, aux_max: 2, aux_nan_as_valid: true}), /aux_min/);
for (const [key, value] of [
  ["atol", -1], ["atol", "0.1"], ["atol", false], ["aux_min", "0"], ["aux_min", null],
  ["aux_max", "5"], ["aux_max", true], ["align_time", "nearest"], ["time_dim", false],
]) {
  assert.throws(() => load({aux: "ice", aux_max: 5, aux_nan_as_valid: true, [key]: value}),
    error => error.message.includes("mask." + key));
}
for (const key of ["atol", "aux_min", "aux_max"]) {
  assert.throws(() => ctx.importYaml("data: in.nc\nout: out.nc\nmask: {aux: ice, aux_nan_as_valid: true, " + key + ": 1e999}"),
    error => error.message.includes("mask." + key));
}
assert.deepEqual(exported(), before);
// Simulate a serializer regression. Saved passthrough values must not conceal it.
const emit = ctx.emitYaml;
ctx.emitYaml = cfg => emit(cfg).replace(/^  time_dim: .*$/m, "");
assert.throws(() => load({file: "mask.nc", time_dim: "t"}), /mask.time_dim/);
assert.deepEqual(exported(), before);
""")


def test_imported_climatology_only_applies_to_fixed_and_moving(run_page_script):
    run_page_script(r"""
const assert = require("node:assert/strict");
const {ctx, getEl} = loadPage();
ctx.jsyaml = vm.runInNewContext(parserSrc + "\njsyaml", {});
const extra = {clim_data: "ref.nc", clim_var: "sst", clim_time: "t"};
const load = kind => ctx.importYaml(JSON.stringify({data: "in.nc", out: "out.nc",
  baseline: {kind, start: 1982, end: 2011, ...extra}}));
load("fixed");
getEl("b-thi").value = "30";
getEl("b-seas").value = getEl("b-xhi").value = "external.nc";
for (const kind of ["detrended", "threshold", "external", "moving", "fixed"]) {
  getEl("bkind").value = kind;
  const {cfg, warns, blocked} = ctx.buildConfig();
  assert.equal(blocked, false, kind);
  const supported = ["fixed", "moving"].includes(kind);
  for (const [key, value] of Object.entries(extra)) assert.equal(cfg.baseline[key], supported ? value : undefined);
  assert.equal(warns.some(pair => pair.every(s => s.includes("clim_data"))), !supported);
}
assert.throws(() => load("detrended"), /baseline.clim_data/);
assert.equal(ctx.buildConfig().cfg.baseline.clim_data, "ref.nc");
for (const [key, value] of [["clim_data", ["ok.nc", false]], ["clim_time", {}], ["clim_var", " "]]) {
  assert.throws(() => ctx.importYaml(JSON.stringify({data: "in.nc", out: "out.nc",
    baseline: {kind: "fixed", ...extra, [key]: value}})), error => error.message.includes("baseline." + key));
}
ctx.importYaml("data: in.nc\nout: out.nc\nbaseline: {kind: moving, clim_data: hist.nc, clim_time: null, clim_var: tos}");
assert.equal(ctx.buildConfig().cfg.baseline.clim_time, null);
""")


def test_builder_invalid_optional_numbers_block_export_only_when_active(run_page_script):
    run_page_script(r"""
const assert = require("node:assert/strict");
const {ctx, getEl} = loadPage();
getEl("data").value = "in.nc";
getEl("out").value = "out.nc";
getEl("b-thi").value = "30";
getEl("b-tlo").value = "10";
for (const id of ["b-tclim", "window_half_width", "smooth_width", "max_pad_length"]) {
  getEl("bkind").value = id === "b-tclim" ? "threshold" : "fixed";
  getEl("freq").value = "daily";
  const field = getEl(id);
  field.validity = {badInput: true}; // Chromium exposes an incomplete exponent as an empty value.
  ctx.render();
  assert.ok(ctx.buildConfig().invalid.has(id), id);
  for (const button of ["dl-btn", "copy-btn", "copy-agent-btn"]) assert.ok(getEl(button).disabled);
  assert.equal(getEl("agent").textContent, "");
  getEl("freq").value = "monthly";
  assert.equal(ctx.buildConfig().blocked, false);
  field.validity.badInput = false;
  getEl("freq").value = "daily";
  assert.equal(ctx.buildConfig().blocked, false);
}
""")


def test_builder_calendar_bounds_and_mask_ranges(run_page_script):
    run_page_script(r"""
const assert = require("node:assert/strict");
const {ctx, getEl} = loadPage();
getEl("data").value = "in.nc";
getEl("out").value = "out.nc";
for (const prefix of ["b-", "dp-"]) {
  getEl("dp-on").checked = prefix === "dp-";
  for (const [start, end, calendar, blocked] of [
    ["2000-13-01", "2001", "", true], ["2000-02-29", "2000-02", "noleap", true],
    ["2000-02-29", "2000-02", "standard", false], ["2000-02-30", "2000", "360_day", false],
    ["-0040-01-01", "-0050-12-31", "", true], ["-0050", "-0040-01", "", false],
  ]) {
    getEl(prefix + "start").value = start;
    getEl(prefix + "end").value = end;
    getEl("calendar").value = calendar;
    assert.equal(ctx.buildConfig().blocked, blocked, prefix + start);
  }
}
getEl("mask-mode").value = "values";
for (const prefix of ["m-exr", "m-vr"]) {
  getEl(prefix + "0").value = "5";
  getEl(prefix + "1").value = "2";
  assert.ok(ctx.buildConfig().invalid.has("mask-mode"));
  getEl(prefix + "1").value = "";
  assert.equal(ctx.buildConfig().blocked, false);
}
""")


def test_builder_requires_entered_paths_and_marks_invalid_fields(run_page_script):
    run_page_script(r"""
const assert = require("node:assert/strict");
const {ctx, getEl} = loadPage();
ctx.jsyaml = vm.runInNewContext(parserSrc + "\njsyaml", {});
const check = blocked => {
  ctx.render();
  for (const id of ["dl-btn", "copy-btn"]) assert.equal(getEl(id).disabled, blocked);
  assert.equal(getEl("agent-box").disabled, blocked);
};
check(true);
getEl("preset").value = "era5";
getEl("preset").change();
check(true);
assert.equal(getEl("data").value, "");
assert.equal(getEl("out").value, "");
getEl("data").value = "observations.nc";
getEl("out").value = "results.nc";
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


def test_monthly_zarr_uses_fixed_baseline_after_daily_selection(run_page_script):
    run_page_script(r"""
const assert = require("node:assert/strict");
for (const daily of ["detrended", "threshold", "external"]) {
  const {ctx, getEl} = loadPage();
  getEl("data").value = "monthly.nc";
  getEl("out").value = "events.zarr";
  getEl("shard").value = "0/2";
  getEl("zarr_region").checked = true;
  getEl("bkind").value = daily;
  getEl("freq").value = "monthly";
  ctx.onFreqChange();
  getEl("return_intensity_ts").checked = getEl("return_daily_category_ts").checked = false;
  getEl("return_clim").checked = false;
  assert.ok(ctx.buildConfig().invalid.has("zarr_region"), daily);
  getEl("return_clim").checked = true;
  const {cfg, blocked} = ctx.buildConfig();
  assert.equal(cfg.baseline.kind, "fixed");
  assert.equal(blocked, false, daily);
}
""")


def test_builder_memory_limit(run_page_script):
    run_page_script(r"""
const assert = require("node:assert/strict");
const {ctx, getEl} = loadPage();
getEl("data").value = "input.nc";
getEl("out").value = "events.nc";
for (const value of ["-1GB", "0GB", "0.9B", "1Gi", "2PB", "NaN", "9".repeat(308) + "TB"]) {
  getEl("memory_limit").value = value;
  assert.ok(ctx.buildConfig().invalid.has("memory_limit"), value);
}
for (const value of ["auto", "AUTO", "1024", "1.5 GB", "512MiB", "4k"]) {
  getEl("memory_limit").value = value;
  assert.equal(ctx.buildConfig().blocked, false, value);
}
""")


def test_config_builder_yaml_serialization_and_edge_cases(run_page_script):
    """Generated YAML must survive PyYAML on globs, Windows paths, and bad inputs."""
    scenarios = r"""
function runScenario(overrides) {
  const { ctx, getEl } = loadPage();
  for (const [k, v] of Object.entries({data: "input.nc", out: "events.nc", ...overrides})) {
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
  getEl("data").value = "monthly.nc";
  getEl("out").value = "events.nc";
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
  tiny: runScenario({pctile_low:1e-7, "rg-on":true, "rg-lat0":-1e-7, "rg-lat1":1, "rg-lon0":0, "rg-lon1":1}),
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

    # 4. Reject non-numeric masks and use the daily default when duration is blank.
    assert "NaN" not in res["badMaskNums"]["yamlText"]
    assert len(res["badMaskNums"]["warns"]) >= 2
    assert yaml.safe_load(res["emptyMinDur"]["yamlText"])["min_duration"] == 5
    assert not res["emptyMinDur"]["warns"]

    # 5. Monthly toggle hides baseline.kind (shows start/end only), defaults to std (1σ), hides all daily-only controls.
    ms = res["monthlyStd"]
    assert ms["bkindHidden"] is True and ms["bFixedHidden"] is False and ms["bMovingHidden"] is True
    assert ms["compatHidden"] is True and ms["maxGapHidden"] is True
    assert ms["calendarHidden"] is True and ms["climWinHidden"] is True and ms["maxPadHidden"] is True
    assert ms["pctilesHidden"] is True and ms["stdsHidden"] is False
    parsed_ms = yaml.safe_load(ms["yamlText"])
    assert parsed_ms["freq"] == "monthly"
    assert parsed_ms["baseline"] == {"kind": "fixed"}
    assert parsed_ms["data"] == "monthly.nc"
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
    assert res["shardAutoZarr"]["hints"][1][1].endswith("--dry-run --shard 0/16")
    assert "--dry-run --shard 0/16" in res["shardAutoZarr"]["yamlText"]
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


def test_layout_builder(tmp_path):
    opts = dict(data=str(_synthetic_netcdf(tmp_path)), var="sst", out=str(tmp_path / "e.nc"), output_layout="latitude")
    built = _run_builder(**opts, lat_chunk_size="1")
    assert not built["blocked"], built["warns"]
    assert "e_lat_001.nc" in str(built["hints"])
    with config_backend.run_from_config(_write_yaml(tmp_path, built)) as result:
        assert len(result.metadata["output_paths"]) == 2
    assert _run_builder(**opts, lat_chunk_size="0")["blocked"]
    assert _run_builder(**opts, shard="0/2")["blocked"]
    assert _run_builder(**opts, out_format="parquet")["blocked"]
