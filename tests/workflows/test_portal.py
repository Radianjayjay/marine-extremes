import json
from pathlib import Path
from urllib.parse import unquote, urlsplit

import pytest

from tests.workflows.builder import HTML_PATHS, _page

pytestmark = pytest.mark.usefixtures("_builder_repo_cwd")


PRIVATE_PATHS = ("/home/" + "radian", "/data1/", ".planning/")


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
