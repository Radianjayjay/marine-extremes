import json
import subprocess
from html.parser import HTMLParser
from pathlib import Path

import pytest
import yaml

from marine_extremes import config as config_backend
from tests.workflows.builder import (
    BUILDER_PATH,
    NODE,
    _page,
    _run_builder,
    _synthetic_netcdf,
    _write_yaml,
)

pytestmark = pytest.mark.usefixtures("_builder_repo_cwd")


CALENDARS = {
    "standard",
    "gregorian",
    "proleptic_gregorian",
    "noleap",
    "365_day",
    "360_day",
    "all_leap",
    "366_day",
    "julian",
}


def _planner_copy(path: Path) -> Path:
    """Adapt execution/output spellings to mx.plan's deliberately narrower API."""
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    cfg.pop("provenance", None)
    cfg.pop("resume", None)
    path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    return path


def _valid_builder_config(tmp_path: Path, baseline: str = "fixed") -> dict[str, object]:
    data = _synthetic_netcdf(tmp_path)
    overrides: dict[str, object] = {
        "data": str(data),
        "var": "sst",
        "out": str(tmp_path / f"events-{baseline}.nc"),
        "out_format": "netcdf",
        "event": "both",
        "bkind": baseline,
        "b-start": "2000-01-01",
        "b-end": "2005-12-31",
        "rg-on": True,
        "rg-lat0": "-10",
        "rg-lat1": "10",
        "rg-lon0": "350",
        "rg-lon1": "10",
    }
    if baseline == "moving":
        overrides["b-window"] = "11"
    if baseline == "threshold":
        overrides.update({"b-thi": "30", "b-tlo": "10", "b-tclim": "20"})
    result = _run_builder(**overrides)
    assert not result["blocked"], result["warns"]
    assert result["cfg"]["region"] == {"lat": [-10, 10], "lon": [350, 10]}
    return result


class _BuilderControls(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.controls: list[dict[str, object]] = []
        self._select: dict[str, object] | None = None
        self._option_has_value = False

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        values = dict(attrs)
        if tag == "input" and values.get("id"):
            self.controls.append({
                "id": values["id"], "type": values.get("type", "text"),
                "value": values.get("value") or "", "checked": "checked" in values,
            })
        elif tag == "select" and values.get("id"):
            self._select = {"id": values["id"], "type": "select", "value": "", "checked": False}
            self.controls.append(self._select)
        elif tag == "option" and self._select is not None:
            self._option_has_value = "value" in values
            if "selected" in values or not self._select["value"]:
                self._select["value"] = values.get("value") or ""

    def handle_endtag(self, tag: str) -> None:
        if tag == "select":
            self._select = None

    def handle_data(self, data: str) -> None:
        if self._select is not None and not self._option_has_value and not self._select["value"]:
            self._select["value"] = data.strip()


def test_calendar_selector_matches_backend() -> None:
    parser = _page(BUILDER_PATH)
    assert set(parser.select_options["calendar"]) - {""} == CALENDARS


def test_numeric_looking_strings_remain_strings_in_yaml() -> None:
    result = _run_builder(data="1_2", var="1_2.5", out="events.nc", time_dim="0xF_F")
    assert not result["blocked"], result["warns"]
    parsed = yaml.safe_load(result["yaml"])
    assert (parsed["data"], parsed["var"], parsed["time_dim"]) == ("1_2", "1_2.5", "0xF_F")


def test_missing_output_path_message() -> None:
    result = _run_builder(data="data.nc")
    assert "Enter the output path before downloading." in [en for _, en in result["warns"]]


@pytest.mark.skipif(NODE is None, reason="Node.js is required")
@pytest.mark.parametrize("baseline", ["fixed", "detrended", "moving", "threshold"])
def test_generated_baselines_and_cyclic_region_validate_with_backend(
    tmp_path: Path, baseline: str
) -> None:
    result = _valid_builder_config(tmp_path, baseline)
    path = _write_yaml(tmp_path, result)
    loaded = config_backend._load_config(path)
    assert loaded["baseline"]["kind"] == baseline
    assert loaded["provenance"] == "full"
    assert loaded["resume"] is False

    # JSON is a supported config input too.
    json_path = tmp_path / f"{baseline}.json"
    json_path.write_text(json.dumps(loaded), encoding="utf-8")
    assert config_backend._load_config(json_path) == loaded

    plan = config_backend.plan_from_config(_planner_copy(path))
    assert plan.time_len > 0
    assert plan.shard_spatial_shape
    config_backend.main([str(path), "--dry-run", "--json"])


@pytest.mark.skipif(NODE is None, reason="Node.js is required")
def test_provenance_resume_and_cli_hints(tmp_path: Path) -> None:
    result = _valid_builder_config(tmp_path)
    updated = _run_builder(
        data=result["cfg"]["data"], var=result["cfg"]["var"], out=result["cfg"]["out"], out_format="netcdf",
        event="both", bkind="fixed", **{"b-start": "2000-01-01", "b-end": "2005-12-31"},
        provenance="minimal", resume=True, shard="0/1",
    )
    assert not updated["blocked"], updated["warns"]
    assert updated["cfg"]["provenance"] == "minimal"
    assert updated["cfg"]["resume"] is True
    commands = [command for _, command in updated["hints"]]
    assert "marine-extremes-run config.yaml --dry-run" in commands
    assert "marine-extremes-run config.yaml --resume" in commands
    loaded = config_backend._load_config(_write_yaml(tmp_path, updated, "resume.yaml"))
    assert loaded["provenance"] == "minimal"
    assert loaded["resume"] is True
    assert loaded["shard"] == "0/1"


@pytest.mark.skipif(NODE is None, reason="Node.js is required")
def test_unmodified_generated_config_cli_dry_run(tmp_path: Path) -> None:
    result = _valid_builder_config(tmp_path)
    path = _write_yaml(tmp_path, result)
    config_backend.main([str(path), "--dry-run", "--json"])


@pytest.mark.skipif(NODE is None, reason="Node.js is required")
@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("min_duration", "1.5"),
        ("max_gap", "0.5"),
        ("window_half_width", "2.5"),
        ("smooth_width", "3.5"),
        ("b-window", "11.5"),
    ],
)
def test_noninteger_fields_rejected_by_builder_and_backend(tmp_path: Path, field: str, value: str) -> None:
    baseline = "moving" if field == "b-window" else "fixed"
    result = _valid_builder_config(tmp_path, baseline)
    cfg = result["cfg"]
    overrides = {
        "data": cfg["data"], "var": cfg["var"], "out": cfg["out"], "out_format": "netcdf", "event": "both",
        "bkind": baseline, field: value,
        **{"b-start": "2000-01-01", "b-end": "2005-12-31"},
    }
    invalid = _run_builder(**overrides)
    assert invalid["blocked"]
    assert field in invalid["invalid"]
    path = _write_yaml(tmp_path, invalid, f"invalid-{field}.yaml")
    with pytest.raises(ValueError):
        config_backend.plan_from_config(_planner_copy(path))


@pytest.mark.skipif(NODE is None, reason="Node.js is required")
def test_inverted_percentiles_rejected_by_builder_and_backend(tmp_path: Path) -> None:
    result = _valid_builder_config(tmp_path)
    cfg = result["cfg"]
    invalid = _run_builder(
        data=cfg["data"], var=cfg["var"], out=cfg["out"], out_format="netcdf", event="both",
        pctile_low="0.95", pctile_high="0.90",
    )
    assert invalid["blocked"]
    assert "pctile_low" in invalid["invalid"]
    path = _write_yaml(tmp_path, invalid, "inverted.yaml")
    with pytest.raises(ValueError, match="pctile_low"):
        config_backend.plan_from_config(_planner_copy(path))


@pytest.mark.skipif(NODE is None, reason="Node.js is required")
def test_unsupported_calendar_rejected_by_builder_and_backend(tmp_path: Path) -> None:
    result = _valid_builder_config(tmp_path)
    cfg = result["cfg"]
    invalid = _run_builder(
        data=cfg["data"], var=cfg["var"], out=cfg["out"], out_format="netcdf", calendar="martian",
    )
    assert invalid["blocked"]
    assert "calendar" in invalid["invalid"]
    invalid["cfg"]["calendar"] = "martian"  # The builder blocks and omits an invalid selector value.
    invalid["yaml"] = yaml.safe_dump(invalid["cfg"], sort_keys=False)
    path = _write_yaml(tmp_path, invalid, "calendar.yaml")
    with pytest.raises(ValueError, match="calendar"):
        config_backend.plan_from_config(_planner_copy(path))


def _builder_yaml_parser(html: str) -> str:
    start = html.index("/*! js-yaml")
    vendor = html[start:html.index("</script>", start)]
    return f'const jsyaml = require("vm").runInNewContext({json.dumps(vendor)} + ";this.jsyaml", {{}});'


@pytest.mark.skipif(NODE is None, reason="Node.js is required")
def test_duplicate_yaml_keys_rejected_by_builder_and_backend(tmp_path: Path) -> None:
    duplicate = 'data: "first.nc"\ndata: "second.nc"\nout: "events.nc"\n'
    script = f"""
{_builder_yaml_parser(BUILDER_PATH.read_text(encoding="utf-8"))}
let error = null;
try {{ jsyaml.load({json.dumps(duplicate)}, {{schema: jsyaml.JSON_SCHEMA}}); }}
catch (caught) {{ error = caught.message; }}
console.log(JSON.stringify({{error}}));
"""
    completed = subprocess.run([NODE], input=script, text=True, capture_output=True, check=True)
    assert "duplicated mapping key" in json.loads(completed.stdout)["error"]
    path = tmp_path / "duplicate.yaml"
    path.write_text(duplicate, encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate"):
        config_backend._load_config(path)


@pytest.mark.skipif(NODE is None, reason="Node.js is required")
@pytest.mark.parametrize("event,value,unused", [("high", "5", "low"), ("low", "95", "high")])
def test_one_sided_percentile(tmp_path, event, value, unused):
    result = _run_builder(data=str(_synthetic_netcdf(tmp_path)), var="sst", out=str(tmp_path / "events.nc"),
                          event=event, **{f"pctile_{event}": value})
    assert not result["blocked"], result["warns"]
    assert f"pctile_{unused}: null" in result["yaml"]
    config_backend.plan_from_config(_write_yaml(tmp_path, result))


@pytest.mark.skipif(NODE is None, reason="Node.js is required")
def test_r1_s08_config_builder_threshold_window_cap_and_import() -> None:
    html = BUILDER_PATH.read_text(encoding="utf-8")
    assert 'max="65535"' in html
    assert "fld-b-thi" in html and "fld-b-tlo" in html

    # Execute builder JS directly in Node (same slice pattern as test_v1_html_and_config_builder.py).
    start = html.index("const $ = (id)")
    end = html.index("function syncVisibility()", start)
    js_slice = html[start:end]
    node_test = r"""
const fs = require("fs");
const html = fs.readFileSync(process.argv[1], "utf8");
const inputs = new Map();
function makeEl(id, val = "", checked = false, tagName = "INPUT", options = []) {
  return {
    id, value: val, checked, hidden: false, disabled: false, textContent: "", innerHTML: "", dataset: {}, style: {},
    tagName, type: checked ? "checkbox" : "text", options,
    classList: { toggle() {}, add() {}, remove() {}, contains() { return false; } },
    setAttribute() {}, addEventListener() {}, focus() {}, closest() { return null; }, appendChild() {}, replaceChildren() {}, querySelector() { return null; }, querySelectorAll() { return []; },
  };
}
for (const m of html.matchAll(/<(input|select|textarea)[^>]*\bid="([^"]+)"[^>]*>/g)) {
  const tag = m[0];
  const tagName = m[1].toUpperCase();
  const id = m[2];
  const vmMatch = tag.match(/\bvalue="([^"]*)"/);
  const checked = /\bchecked\b/.test(tag);
  const el = makeEl(id, vmMatch ? vmMatch[1] : "", checked, tagName);
  const typeMatch = tag.match(/\btype="([^"]*)"/);
  if (typeMatch) el.type = typeMatch[1];
  inputs.set(id, el);
}
for (const m of html.matchAll(/<select[^>]*\bid="([^"]+)"[^>]*>([\s\S]*?)<\/select>/g)) {
  const el = inputs.get(m[1]);
  const opts = [...m[2].matchAll(/<option[^>]*value="([^"]*)"[^>]*>/g)].map(o => ({ value: o[1] }));
  el.options = opts;
  const selOpt = m[2].match(/<option[^>]*selected[^>]*value="([^"]*)"|<option[^>]*value="([^"]*)"[^>]*selected/);
  el.value = selOpt ? (selOpt[1] ?? selOpt[2]) : (opts[0] ? opts[0].value : "");
}
function pythonReader() { return "python reader"; }
function applyPreset() {}
function render() {}
function syncVisibility() {}
function showToast() {}
const document = {
  documentElement: { lang: "en" },
  body: { classList: { toggle() {}, add() {}, remove() {}, contains() { return false; } } },
  getElementById(id) { if (!inputs.has(id)) inputs.set(id, makeEl(id)); return inputs.get(id); },
  createElement() { return makeEl(""); },
  querySelector() { return null; },
  querySelectorAll() { return [...inputs.values()]; },
};
const window = { addEventListener() {}, location: { search: "" } };
const localStorage = { getItem() { return null; }, setItem() {} };
""" + _builder_yaml_parser(html) + js_slice + r"""
// 1. Single-direction high threshold (pH=8.2) must NOT be blocked by default b-tlo=15.0
document.getElementById("data").value = "ph.nc";
document.getElementById("out").value = "ph_out.nc";
document.getElementById("event").value = "high";
document.getElementById("bkind").value = "threshold";
document.getElementById("b-thi").value = "8.2";
document.getElementById("b-tlo").value = "15.0";
const r1 = buildConfig();
if (r1.blocked) throw new Error("Single-direction high threshold blocked: " + JSON.stringify(r1.warns));
if (r1.cfg.baseline.threshold_high !== 8.2 || "threshold_low" in r1.cfg.baseline) {
  throw new Error("Unexpected single-direction threshold config: " + JSON.stringify(r1.cfg.baseline));
}

// 2. smooth_width=65536 must be blocked
document.getElementById("bkind").value = "fixed";
document.getElementById("smooth_width").value = "65536";
const r2 = buildConfig();
if (!r2.blocked) throw new Error("Expected smooth_width=65536 to be blocked");
document.getElementById("smooth_width").value = "";

// 3. importYaml accepts explicit defaults & aux_min / atol / clim_data
const sampleObj = {
  data: "sst.nc",
  out: "out.nc",
  working_dtype: "auto",
  baseline: { kind: "fixed", start: "1982", end: "2011", clim_data: "ref.nc" },
  mask: { aux: "deptho", aux_file: "bathy.nc", aux_min: 100, atol: 0.001, aux_nan_as_valid: true, invert_mask: false },
};
importYaml(JSON.stringify(sampleObj));
"""
    proc = subprocess.run(
        [NODE, "-e", node_test, str(BUILDER_PATH)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Node test failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"


def test_r2_13_config_builder_import_and_zarr_validation() -> None:
    if NODE is None:
        pytest.skip("Node.js is required to execute the config builder")
    text = BUILDER_PATH.read_text(encoding="utf-8")
    parser = _BuilderControls()
    parser.feed(text)
    for control in parser.controls:
        if control["id"] == "mask-mode":
            control["value"] = "none"
    start = text.index("const $ = (id)")
    javascript = text[start:text.index("const presets =", start)]
    import_start = text.index("// Only import fields")
    javascript += text[import_start:text.index('$("yaml-file")', import_start)]
    prelude = f"""
const controlsSpec = {json.dumps(parser.controls)};
const elements = {{}};
const controlElements = controlsSpec.map(spec => {{
  const el = {{...spec, dataset: {{}}, classList: {{toggle() {{}}}}, focus() {{}},
    closest() {{ return null; }}, addEventListener() {{}}}};
  elements[spec.id] = el;
  return el;
}});
const document = {{
  documentElement: {{lang: "en"}}, body: {{classList: {{toggle() {{}}}}}},
  querySelectorAll() {{ return controlElements; }},
  getElementById(id) {{
    if (!elements[id]) elements[id] = {{id, value: "", checked: false, dataset: {{}},
      classList: {{toggle() {{}}}}, focus() {{}}, closest() {{return null;}}, addEventListener() {{}}}};
    return elements[id];
  }},
}};
const window = {{}};
{_builder_yaml_parser(text)}
const userTouched = new Set();
function pythonReader() {{ return "python reader"; }}
"""
    finish = r"""
syncVisibility = () => {};
render = () => {};
setView = () => {};
updateExamples = () => {};
const valid = {data: "in.nc", out: "out.nc",
  baseline: {kind: "fixed", start: "2000", end: "2001", clim_data: "ref.nc"}};
importYaml(JSON.stringify(valid));
if (buildConfig().cfg.working_dtype !== "float32") throw Error("Expected single precision by default");
for (const working_dtype of ["auto", "float32", "float64"]) {
  importYaml(JSON.stringify({...valid, working_dtype}));
  if (buildConfig().cfg.working_dtype !== working_dtype) throw Error("Lost explicit precision");
}
const expectedPassthrough = JSON.stringify(importedPassthrough);
let importFailed = false;
try { importYaml(JSON.stringify({data: "in.nc", out: "out.nc", unknown: 1})); }
catch (_) { importFailed = true; }
const passthroughRestored = importFailed && JSON.stringify(importedPassthrough) === expectedPassthrough;
for (const event of ["high", "low"]) {
  const cfg = {data: "in.nc", out: "out.nc", event,
    pctile_high: event === "high" ? 0.9 : null,
    pctile_low: event === "low" ? 0.1 : null,
    baseline: {kind: "fixed", start: "2000", end: "2001"}};
  importYaml(JSON.stringify(cfg));
}
let zeroGridError = "";
try {
  importYaml(JSON.stringify({data: "in.nc", out: "out.zarr", out_format: "zarr",
    shard: "0/2", zarr_region: true, return_clim: false, return_intensity_ts: false,
    return_daily_category_ts: false, return_event_category_ts: false, return_diagnostics: false,
    baseline: {kind: "fixed", start: "2000", end: "2001"}}));
} catch (error) { zeroGridError = String(error.message); }
console.log(JSON.stringify({passthroughRestored, highLowImports: true, zeroGridError}));
"""
    completed = subprocess.run(
        [NODE], input=prelude + javascript + finish, text=True, capture_output=True, check=False
    )
    assert completed.returncode == 0, completed.stderr
    result = json.loads(completed.stdout)
    assert result["passthroughRestored"]
    assert result["highLowImports"]
    assert "at least one grid output variable" in result["zeroGridError"]


@pytest.mark.skipif(NODE is None, reason="Node.js is required")
def test_zarr_region_grid_output_parity_with_backend(tmp_path: Path) -> None:
    p = _synthetic_netcdf(tmp_path)
    # 1. Fixed baseline with only return_valid_count=True produces n_valid grid: builder & backend both accept.
    fixed_nv = _run_builder(
        data=str(p),
        var="sst",
        out=str(tmp_path / "fixed_nv.zarr"),
        out_format="zarr",
        shard="0/2",
        zarr_region=True,
        return_clim=False,
        return_valid_count=True,
        return_intensity_ts=False,
        return_daily_category_ts=False,
        return_event_category_ts=False,
        bkind="fixed",
    )
    assert not fixed_nv["blocked"], fixed_nv["warns"]
    fixed_path = _write_yaml(tmp_path, fixed_nv, "fixed_nv.yaml")
    assert config_backend.init_zarr_from_config(fixed_path, shard_count=2).is_dir()

    # 2. FixedThreshold with only return_clim=True produces no grid: builder & backend both reject.
    thresh_clim = _run_builder(
        data=str(p),
        var="sst",
        out=str(tmp_path / "thresh_clim.zarr"),
        out_format="zarr",
        shard="0/2",
        zarr_region=True,
        return_clim=True,
        return_valid_count=False,
        return_intensity_ts=False,
        return_daily_category_ts=False,
        return_event_category_ts=False,
        bkind="threshold",
        **{"b-thi": "1", "b-tlo": "0"},
    )
    assert thresh_clim["blocked"]
    assert "zarr_region" in thresh_clim["invalid"]
    thresh_path = _write_yaml(tmp_path, thresh_clim, "thresh_clim.yaml")
    with pytest.raises(ValueError, match="at least one grid output variable"):
        config_backend.init_zarr_from_config(thresh_path, shard_count=2)
