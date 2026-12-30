import json
import shutil
import subprocess
from html.parser import HTMLParser
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import xarray as xr

HTML_PATHS = (
    Path("index.html"),
    Path("docs") / "config-builder.html",
    Path("docs") / "marine_extremes_overview.html",
)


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


BUILDER_PATH = HTML_PATHS[1]


NODE = shutil.which("node")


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


def _write_yaml(tmp_path: Path, result: dict[str, object], name: str = "config.yaml") -> Path:
    path = tmp_path / name
    path.write_text(str(result["yaml"]), encoding="utf-8")
    return path
