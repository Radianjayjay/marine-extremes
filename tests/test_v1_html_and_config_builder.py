"""Verify the standalone v1 pages against the real configuration backend."""

from __future__ import annotations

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

ROOT = Path(__file__).resolve().parents[1]
HTML_PATHS = (
    ROOT / "index.html",
    ROOT / "docs" / "config-builder.html",
    ROOT / "docs" / "marine_extremes_overview.html",
)
BUILDER_PATH = HTML_PATHS[1]
NODE = shutil.which("node")
PRIVATE_PATHS = ("/home/" + "radian", "/data1/", ".planning/")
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
            if "selected" in attrs_dict or not control["value"]:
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


@pytest.mark.parametrize("path", HTML_PATHS, ids=lambda path: path.name)
def test_html_structure_version_bilingual_and_privacy(path: Path) -> None:
    text = path.read_text(encoding="utf-8")
    parser = _page(path)
    assert parser.doctype
    assert {"html", "head", "body"} <= parser.tags
    assert not parser.errors
    assert not parser.stack
    assert "1.0.0rc2" in text
    assert not [private for private in PRIVATE_PATHS if private in text]
    assert parser.lang_counts["en"] == parser.lang_counts["zh"]
    if path.name == "marine_extremes_overview.html":
        assert "项目总览" in text
        assert 'http-equiv="refresh"' in text
        assert "../index.html" in text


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


def test_release_and_historical_benchmark_labels() -> None:
    text = HTML_PATHS[0].read_text(encoding="utf-8")
    assert 'pip install "marine-extremes[io]==1.0.0' not in text
    assert "not yet on PyPI" in text
    assert "尚未发布到 PyPI" in text
    assert "0.1.7 benchmarks" in text
    assert "marine-extremes 0.2.3" in text
    for feature in ("mx.plan()", "--dry-run", "--resume", ".mx_shards", "detrend replay", "cyclic longitude", "strict validation"):
        assert feature in text


def test_calendar_selector_matches_backend() -> None:
    parser = _page(BUILDER_PATH)
    assert set(parser.select_options["calendar"]) - {""} == CALENDARS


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


def _planner_copy(path: Path) -> Path:
    """Adapt execution/output spellings to mx.plan's deliberately narrower API."""
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    cfg.pop("provenance", None)
    cfg.pop("resume", None)
    path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    return path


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
        data=result["cfg"]["data"], out=result["cfg"]["out"], out_format="netcdf",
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
        "data": cfg["data"], "out": cfg["out"], "out_format": "netcdf", "event": "both",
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
        data=cfg["data"], out=cfg["out"], out_format="netcdf", event="both",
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
        data=cfg["data"], out=cfg["out"], out_format="netcdf", calendar="martian",
    )
    assert invalid["blocked"]
    assert "calendar" in invalid["invalid"]
    invalid["cfg"]["calendar"] = "martian"  # The builder blocks and omits an invalid selector value.
    invalid["yaml"] = yaml.safe_dump(invalid["cfg"], sort_keys=False)
    path = _write_yaml(tmp_path, invalid, "calendar.yaml")
    with pytest.raises(ValueError, match="calendar"):
        config_backend.plan_from_config(_planner_copy(path))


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


@pytest.mark.skipif(NODE is None, reason="Node.js is required")
@pytest.mark.parametrize("event,value,unused", [("high", "5", "low"), ("low", "95", "high")])
def test_one_sided_percentile(tmp_path, event, value, unused):
    result = _run_builder(data=str(_synthetic_netcdf(tmp_path)), out=str(tmp_path / "events.nc"),
                          event=event, **{f"pctile_{event}": value})
    assert not result["blocked"], result["warns"]
    assert f"pctile_{unused}: null" in result["yaml"]
    config_backend.plan_from_config(_write_yaml(tmp_path, result))
