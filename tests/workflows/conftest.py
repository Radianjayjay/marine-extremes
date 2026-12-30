import json

import pytest


@pytest.fixture
def _builder_repo_cwd(monkeypatch, repo_root):
    """Resolve collection-time page paths from pytest's root, not this file."""
    monkeypatch.chdir(repo_root)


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
