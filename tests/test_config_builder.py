"""Standalone HTML configuration-builder and documentation tests."""

import json
import shutil
import subprocess
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import unquote, urlsplit

import numpy as np
import pandas as pd
import pytest
import xarray as xr
import yaml

from marine_extremes import config as config_backend

HTML_PATHS = (
    Path("index.html"),
    Path("docs") / "config-builder.html",
    Path("docs") / "marine_extremes_overview.html",
)

PRIVATE_PATHS = ("/home/" + "radian", "/data1/", ".planning/")

VOID_TAGS = {
    "area", "base", "br", "col", "embed", "hr", "img", "input", "link",
    "meta", "param", "source", "track", "wbr",
}

class PageParser(HTMLParser):
    """Small strict parser for these explicitly closed, standalone pages."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.stack: list[str] = []
        self.errors: list[str] = []
        self.ids: set[str] = set()
        self.links: list[str] = []
        self.lang_counts = {"en": 0, "zh": 0}
        self.controls: dict[str, dict[str, object]] = {}
        self.select_options: dict[str, list[str]] = {}
        self._select: str | None = None
        self.doctype = False
        self.tags: set[str] = set()

    def handle_decl(self, decl: str) -> None:
        self.doctype = decl.lower() == "doctype html"

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attrs_dict = dict(attrs)
        self.tags.add(tag)
        if tag not in VOID_TAGS:
            self.stack.append(tag)
        element_id = attrs_dict.get("id")
        if element_id:
            if element_id in self.ids:
                self.errors.append(f"duplicate id: {element_id}")
            self.ids.add(element_id)
        classes = set((attrs_dict.get("class") or "").split())
        for lang in self.lang_counts:
            if lang in classes:
                self.lang_counts[lang] += 1
        if tag == "a" and attrs_dict.get("href"):
            self.links.append(attrs_dict["href"] or "")
        if element_id and tag in {"input", "select", "textarea"}:
            control: dict[str, object] = {
                "type": attrs_dict.get("type", tag),
                "value": attrs_dict.get("value", "") or "",
                "checked": "checked" in attrs_dict,
            }
            self.controls[element_id] = control
            if tag == "select":
                self._select = element_id
                self.select_options[element_id] = []
        if tag == "option" and self._select:
            value = attrs_dict.get("value", "") or ""
            self.select_options[self._select].append(value)
            control = self.controls[self._select]
            if "selected" in attrs_dict or len(self.select_options[self._select]) == 1:
                control["value"] = value

    def handle_startendtag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        self.handle_starttag(tag, attrs)
        if tag not in VOID_TAGS:
            self.handle_endtag(tag)

    def handle_endtag(self, tag: str) -> None:
        if tag == "select":
            self._select = None
        if not self.stack or self.stack[-1] != tag:
            self.errors.append(f"unexpected </{tag}>; stack={self.stack[-4:]}")
            return
        self.stack.pop()

def _page(path: Path) -> PageParser:
    parser = PageParser()
    parser.feed(path.read_text(encoding="utf-8"))
    parser.close()
    return parser

# From test_v1_html_and_config_builder.py
@pytest.mark.parametrize("path", HTML_PATHS, ids=lambda path: path.name)
def test_html_structure_version_bilingual_and_privacy(path: Path) -> None:
    text = path.read_text(encoding="utf-8")
    parser = _page(path)
    assert parser.doctype
    assert {"html", "head", "body"} <= parser.tags
    assert not parser.errors
    assert not parser.stack
    assert "1.0.0rc2" not in text
    assert not [private for private in PRIVATE_PATHS if private in text]
    assert parser.lang_counts["en"] == parser.lang_counts["zh"]
    if path.name == "marine_extremes_overview.html":
        assert "项目总览" in text
        assert 'http-equiv="refresh"' in text
        assert "../index.html" in text

# From test_v1_html_and_config_builder.py
@pytest.mark.parametrize("path", HTML_PATHS, ids=lambda path: path.name)
def test_relative_links_and_anchors_resolve(path: Path) -> None:
    parser = _page(path)
    pages = {candidate: _page(candidate) for candidate in HTML_PATHS}
    for href in parser.links:
        if href == "#":
            continue
        parts = urlsplit(href)
        if parts.scheme or parts.netloc:
            continue
        target = path if not parts.path else (path.parent / unquote(parts.path)).resolve()
        assert target.is_file(), f"{path.name}: missing link target {href}"
        if parts.fragment:
            target_parser = pages.get(target) or _page(target)
            assert unquote(parts.fragment) in target_parser.ids, (
                f"{path.name}: missing anchor {href}"
            )

# From test_v1_html_and_config_builder.py
def test_homepage_keeps_benchmark_summary_without_archived_details() -> None:
    text = HTML_PATHS[0].read_text(encoding="utf-8")
    assert 'pip install "marine-extremes[io]==1.0.0' not in text
    assert "--dry-run" in text
    bench = text.split('id="bench"', 1)[1].split("</section>", 1)[0]
    assert text.index('id="bench"') < text.index('id="workbench"') < text.index('id="results"')
    assert text.index('href="#bench"') < text.index('href="#workbench"')
    assert 'id="bench-h"' in bench and 'class="bench-foot"' not in bench
    assert "i9-10920X" not in text and "benchmarks/oisst-8core/" not in bench
    for lang, readme in (("en", "README.md"), ("zh", "README.zh-CN.md")):
        content = Path(readme).read_text()
        assert "benchmarks/oisst-8core/README.md" in content
        for doc in (bench, content):
            assert all(value in doc for value in ("14.93", "13.49", "8.88", "5.07", "4,344,899", "4,344,043"))
            assert "oisst-agreement-" not in doc and "51,533" not in doc
            for layout in ("", "-mobile"):
                path = f"docs/figures/oisst-{lang}{layout}.svg"
                assert path in doc and Path(path).is_file()
    assert "<details" not in bench
    for removed in ("wb-note", "install-notes", "What’s new in 1.0",
                    "Use gridded SST and oxygen arrays with lat/lon dimensions"):
        assert removed not in text


BUILDER_PATH = HTML_PATHS[1]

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

# From test_v1_html_and_config_builder.py
def test_calendar_selector_matches_backend() -> None:
    parser = _page(BUILDER_PATH)
    assert set(parser.select_options["calendar"]) - {""} == CALENDARS

NODE = shutil.which("node")

def _planner_copy(path: Path) -> Path:
    """Adapt execution/output spellings to mx.plan's deliberately narrower API."""
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    cfg.pop("provenance", None)
    cfg.pop("resume", None)
    path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    return path

def _builder_javascript() -> str:
    text = BUILDER_PATH.read_text(encoding="utf-8")
    start = text.index("const $ = (id)")
    end = text.index("const presets =", start)
    return text[start:end]

def _run_builder(**overrides: object) -> dict[str, object]:
    if NODE is None:
        pytest.skip("Node.js is required to execute the config builder")
    parser = _page(BUILDER_PATH)
    request = {
        "ids": sorted(parser.ids),
        "controls": parser.controls,
        "overrides": overrides,
    }
    prelude = f"""
const request = {json.dumps(request)};
const elements = {{}};
for (const id of request.ids) {{
  const saved = request.controls[id] || {{}};
  elements[id] = {{
    value: saved.value || "", checked: saved.checked || false,
    classList: {{toggle() {{}}}}, focus() {{}}, dataset: {{}},
  }};
}}
function pythonReader() {{ return "python reader"; }}
const document = {{
  documentElement: {{lang: "en"}}, body: {{classList: {{toggle() {{}}}}}},
  getElementById(id) {{
    if (!elements[id]) elements[id] = {{value: "", checked: false,
      classList: {{toggle() {{}}}}, focus() {{}}, dataset: {{}}}};
    return elements[id];
  }},
}};
"""
    finish = """
for (const [id, value] of Object.entries(request.overrides)) {
  const element = document.getElementById(id);
  if (typeof value === "boolean") element.checked = value;
  else element.value = String(value);
}
const result = buildConfig();
const yaml = emitYaml(result.cfg);
console.log(JSON.stringify({
  cfg: result.cfg, blocked: result.blocked, invalid: [...result.invalid],
  warns: result.warns, yaml,
  hints: result.blocked ? [] : runHints(result.cfg, false),
}));
"""
    completed = subprocess.run(
        [NODE],
        input=prelude + _builder_javascript() + finish,
        text=True,
        capture_output=True,
        check=True,
    )
    return json.loads(completed.stdout)

def _synthetic_netcdf(tmp_path: Path) -> Path:
    path = tmp_path / "synthetic.nc"
    time = pd.date_range("2000-01-01", "2005-12-31", freq="D")
    lat = np.array([-5.0, 5.0])
    lon = np.array([0.0, 5.0, 180.0, 355.0])
    phase = np.arange(time.size, dtype=np.float64) * (2 * np.pi / 365.25)
    values = 15 + 10 * np.sin(phase)[:, None, None] + np.zeros((1, lat.size, lon.size))
    xr.Dataset(
        {
            "sst": (("time", "lat", "lon"), values),
            "ice": (("time", "lat", "lon"), np.zeros_like(values)),
        },
        coords={"time": time, "lat": lat, "lon": lon},
    ).to_netcdf(path)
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

def _write_yaml(tmp_path: Path, result: dict[str, object], name: str = "config.yaml") -> Path:
    path = tmp_path / name
    path.write_text(str(result["yaml"]), encoding="utf-8")
    return path

# From test_v1_html_and_config_builder.py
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

# From test_v1_html_and_config_builder.py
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

# From test_v1_html_and_config_builder.py
@pytest.mark.skipif(NODE is None, reason="Node.js is required")
def test_unmodified_generated_config_cli_dry_run(tmp_path: Path) -> None:
    result = _valid_builder_config(tmp_path)
    path = _write_yaml(tmp_path, result)
    config_backend.main([str(path), "--dry-run", "--json"])

# From test_v1_html_and_config_builder.py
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

# From test_v1_html_and_config_builder.py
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

# From test_v1_html_and_config_builder.py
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

# From test_v1_html_and_config_builder.py
@pytest.mark.skipif(NODE is None, reason="Node.js is required")
def test_duplicate_yaml_keys_rejected_by_builder_and_backend(tmp_path: Path) -> None:
    text = BUILDER_PATH.read_text(encoding="utf-8")
    vendor_start = text.index("/*! js-yaml")
    vendor_end = text.index("</script>", vendor_start)
    vendor = text[vendor_start:vendor_end]
    duplicate = 'data: "first.nc"\ndata: "second.nc"\nout: "events.nc"\n'
    script = f"""
const vm = require("vm");
const context = {{}};
context.jsyaml = vm.runInNewContext({json.dumps(vendor)} + ";this.jsyaml", {{}});
let error = null;
try {{ context.jsyaml.load({json.dumps(duplicate)}, {{schema: context.jsyaml.JSON_SCHEMA}}); }}
catch (caught) {{ error = caught.message; }}
console.log(JSON.stringify({{error}}));
"""
    completed = subprocess.run([NODE], input=script, text=True, capture_output=True, check=True)
    assert "duplicated mapping key" in json.loads(completed.stdout)["error"]
    path = tmp_path / "duplicate.yaml"
    path.write_text(duplicate, encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate"):
        config_backend._load_config(path)

# From test_v1_html_and_config_builder.py
@pytest.mark.skipif(NODE is None, reason="Node.js is required")
@pytest.mark.parametrize("event,value,unused", [("high", "5", "low"), ("low", "95", "high")])
def test_one_sided_percentile(tmp_path, event, value, unused):
    result = _run_builder(data=str(_synthetic_netcdf(tmp_path)), var="sst", out=str(tmp_path / "events.nc"),
                          event=event, **{f"pctile_{event}": value})
    assert not result["blocked"], result["warns"]
    assert f"pctile_{unused}: null" in result["yaml"]
    config_backend.plan_from_config(_write_yaml(tmp_path, result))

# From test_v1_r1_core_runtime_config_fixes.py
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
const jsyaml = { JSON_SCHEMA: 0, load: (s) => JSON.parse(s) };
""" + js_slice + r"""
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

# From test_v1_r2_core_runtime_geo_fixes.py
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
const jsyaml = {{load: JSON.parse, JSON_SCHEMA: null}};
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
if (buildConfig().cfg.working_dtype !== "float64") throw Error("Expected double precision by default");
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


@pytest.fixture(autouse=True)
def _builder_repo_cwd(monkeypatch, repo_root):
    """Resolve collection-time page paths from pytest's root, not this file."""
    monkeypatch.chdir(repo_root)

# Existing standalone builder and portal tests moved from test_config.py.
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

@pytest.fixture
def run_page_script(repo_root):
    """Run the standalone pages in an isolated Node context with a minimal DOM."""
    import re
    import shutil
    import subprocess

    node = shutil.which("node")
    if node is None:
        pytest.skip("node not available in PATH")

    html = (repo_root / "docs" / "config-builder.html").read_text(encoding="utf-8")
    overview = repo_root / "index.html"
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
    defaultValue: init.type === "text" ? init.value : "",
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

def test_portal_workbench_redirect_and_readme_links(repo_root):
    """Root portal embeds real 3-site workbench data; legacy overview redirects; README is PyPI-safe."""
    import re

    root = repo_root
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
    for lang, readme in (("en", readme_en), ("zh", (root / "README.zh-CN.md").read_text(encoding="utf-8"))):
        assert "hero-overview-" not in readme
        assert readme.index(f"oisst-{lang}.svg") < readme.index('<a id="demo">')
        assert f"oisst-{lang}-mobile.svg" in readme
        first_row = readme.split("<tbody>", 1)[1].split("</tr>", 1)[0]
        assert "docs/config-builder.html" in first_row
        assert "#workbench" not in readme.split("</table>", 1)[0]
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
