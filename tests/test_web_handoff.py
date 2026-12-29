"""Browser regressions for the offline portal and configuration handoff."""

import json
from pathlib import Path

import pytest
import yaml

PROJECT_LINE = "marine-extremes · https://github.com/Radianjayjay/marine-extremes"


def assert_package_header(prompt):
    assert prompt.splitlines()[0] == PROJECT_LINE
    assert 'python -m pip install "marine-extremes[io]"' in prompt
    assert "import marine_extremes as mx" in prompt
    assert "marine-extremes-run" in prompt


@pytest.fixture(scope="module")
def browser():
    playwright = pytest.importorskip("playwright.sync_api")
    with playwright.sync_playwright() as engine:
        try:
            chromium = engine.chromium.launch()
        except playwright.Error as exc:
            if "Executable doesn't exist" in str(exc):
                pytest.skip("Install the Playwright Chromium browser to run the web tests")
            raise
        yield chromium
        chromium.close()


@pytest.fixture
def page(browser):
    page = browser.new_page(locale="en-US", reduced_motion="reduce")
    page.set_default_timeout(4000)
    errors = []
    page.on("pageerror", lambda error: errors.append(str(error)))
    page.add_init_script("""
        Object.defineProperty(navigator, "clipboard", {value: {
            writeText: async text => { window.copied = text; }
        }});
    """)
    yield page
    page.close()
    assert not errors


def test_prompt_switch_and_copy_feedback(page, repo_root):
    page.goto((repo_root / "index.html").as_uri())
    page.click("#lang-zh")
    page.click('[data-agent-preset="mcp"]')
    page.click('[data-eco="cli"]')
    page.click('.hero__cta a[href="#ecosystem"]')
    panel = page.locator('[data-eco-panel="agent"]')
    assert panel.is_visible()
    assert page.get_attribute('[data-agent-preset="guided"]', "aria-pressed") == "true"
    button = page.locator('[data-copy-target="eco-code-agent"]')
    for preset, marker in (("guided", "config-builder.html"), ("mcp", "mcpServers"),
                           ("skill", "npx skills add"), ("demo", "FixedThreshold")):
        page.click(f'[data-agent-preset="{preset}"]')
        assert page.text_content("#copy-status") == ""
        assert button.is_enabled()
        button.press("Enter")
        copied = page.evaluate("window.copied")
        assert marker in copied and copied == page.text_content("#eco-code-agent")
        if preset == "mcp":
            assert json.loads(copied)["mcpServers"]["marine-extremes"]["command"] == "marine-extremes-mcp"
        else:
            assert_package_header(copied)
        assert page.text_content("#copy-status") == "已复制"
        expected = "复制 JSON" if preset == "mcp" else "复制提示词"
        assert panel.get_by_role("button", name=expected, exact=True).is_visible()
        assert page.is_visible("#mcp-setup") == (preset == "mcp")
        assert page.is_visible("#agent-description") == (preset != "mcp")
    page.wait_for_function('document.querySelector("#copy-status").textContent === ""')
    assert panel.get_by_role("button", name="复制提示词", exact=True).is_visible()
    button.press("Enter")
    page.click("#lang-en")
    assert page.text_content("#copy-status") == ""
    assert panel.get_by_role("button", name="Copy prompt", exact=True).is_visible()


def test_clipboard_denied_and_late_response(page, repo_root):
    page.goto((repo_root / "index.html").as_uri())
    page.evaluate("""() => {
        navigator.clipboard.writeText = () => new Promise(resolve => window.finishCopy = resolve);
    }""")
    page.click('[data-copy-target="eco-code-agent"]')
    page.click('[data-agent-preset="mcp"]')
    page.evaluate("window.finishCopy()")
    assert page.text_content("#copy-status") == ""
    page.evaluate("""() => {
        navigator.clipboard.writeText = async () => { throw Error("denied"); };
        document.execCommand = () => false;
    }""")
    page.click('[data-copy-target="eco-code-agent"]')
    assert page.evaluate("getSelection().toString()") == page.text_content("#eco-code-agent")
    assert "manually" in page.text_content("#copy-status")


@pytest.mark.parametrize("width", [320, 390, 1440])
def test_builder_handoff_and_download(page, repo_root: Path, width):
    page.set_viewport_size({"width": width, "height": 844})
    page.goto((repo_root / "docs/config-builder.html").as_uri())
    button = page.locator("#copy-agent-btn")
    assert button.is_disabled()
    page.fill("#data", "data/observations.nc")
    page.fill("#out", "output/trial.nc")
    assert button.is_enabled()
    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
    box = button.bounding_box()
    assert 0 <= box["y"] <= 844 - box["height"]
    button.press("Enter")
    prompt = page.evaluate("window.copied")
    assert prompt.splitlines()[0] == PROJECT_LINE
    assert "--dry-run" in prompt and "data/observations.nc" in prompt
    with page.expect_download() as result:
        page.click("#dl-btn")
    downloaded = result.value.path().read_text(encoding="utf-8")
    assert prompt.split("```yaml\n")[1].split("\n```")[0] == downloaded
    page.click("#lang-zh")
    translated = page.text_content("#yaml")
    assert "# 预检：" in translated and "# Check:" in downloaded
    assert yaml.safe_load(translated) == yaml.safe_load(downloaded)
    assert page.get_by_role("button", name="复制 AI 提示词").is_visible()
    page.click("#copy-agent-btn")
    assert page.evaluate("window.copied").splitlines()[0] == PROJECT_LINE
    assert "等我确认" in page.evaluate("window.copied")
    page.fill("#out", "data/observations.nc")
    assert page.text_content("#copy-status") == ""
    assert button.is_disabled() and page.is_disabled("#dl-btn")
    assert page.text_content("#agent") == ""


def test_non_temperature_variables_and_directions(page, repo_root):
    page.goto((repo_root / "docs/config-builder.html").as_uri())
    for variable in ("so", "o2", "ph", "spco2", "chl", "custom"):
        page.select_option("#preset", variable)
        if variable != "custom":
            assert page.get_attribute("#var", "placeholder") == variable
        page.fill("#var", "my_scalar" if variable == "custom" else variable)
        assert "OISST" not in page.input_value("#data")
        page.fill("#data", "ocean.nc")
        page.fill("#out", "events.nc")
        for direction in ("high", "low", "both"):
            page.select_option("#event", direction)
            assert page.is_enabled("#copy-agent-btn")
            config = page.evaluate('jsyaml.load(document.querySelector("#yaml").textContent)')
            assert config["var"] == ("my_scalar" if variable == "custom" else variable)
            assert config["event"] == direction
            assert page.text_content("#yaml") in page.text_content("#agent")


def test_field_notes_are_optional_and_preserve_config(page, repo_root):
    page.goto((repo_root / "docs/config-builder.html").as_uri())
    page.fill("#data", "input.nc")
    page.fill("#out", "results.nc")
    before = page.text_content("#yaml")
    notes = page.locator(".field-help")
    assert notes.count() > 0 and not page.locator(".field-help:not([hidden])").count()
    assert not page.locator('label[for="var"] .f-key').is_visible()
    question = page.locator('[aria-controls="help-data"]')
    question.press("Enter")
    assert question.get_attribute("aria-expanded") == "true"
    page.click("#help-data .help-reference")
    assert page.locator("[data-ref-body]").is_visible()
    page.keyboard.press("Escape")
    assert page.locator(".field-help:not([hidden])").count() == 1
    page.click("#help-mode")
    assert page.locator(".field-help:not([hidden])").count() == notes.count()
    page.click('[data-view-btn="advanced"]')
    assert page.locator('label[for="var"] .f-key').is_visible()
    assert page.text_content("#yaml") == before
    page.reload()
    assert page.locator(".field-help:not([hidden])").count() == notes.count()
    page.click("#help-mode")
    assert not page.locator(".field-help:not([hidden])").count()
    assert not page.input_value("#data")
    assert page.is_disabled("#copy-agent-btn")


@pytest.mark.parametrize("lang,heading", [("en", "Quantile"), ("zh", "分位数")])
def test_mobile_reference_keeps_column_meanings(page, repo_root, lang, heading):
    page.set_viewport_size({"width": 320, "height": 740})
    page.goto((repo_root / "docs/config-builder.html").as_uri())
    page.click(f"#lang-{lang}")
    page.reload()
    page.goto((repo_root / "docs/config-builder.html").as_uri() + "?ref=compat")
    cell = page.locator(".ref-table:visible td[data-label-en='Quantile']").first
    assert heading in cell.evaluate("el => getComputedStyle(el, '::before').content")
    for section in ("compat", "outputs", "sec-1"):
        page.click(f'[data-ref-sec-tab="{section}"]')
        tables = page.locator(".ref-table-wrap:visible")
        assert tables.count()
        assert tables.evaluate_all("els => els.every(el => el.scrollWidth <= el.clientWidth)")


def test_output_extension_and_path_conflicts(page, repo_root):
    page.goto((repo_root / "docs/config-builder.html").as_uri())
    page.fill("#data", "inputs/temperature.nc")
    page.fill("#out", "results.v1/events")
    for fmt, suffix in [("", ".nc"), ("mat", ".mat"), ("zarr", ".zarr")]:
        page.select_option("#out_format", fmt)
        expected = "results.v1/events" + suffix
        assert page.is_enabled("#dl-btn")
        assert page.input_value("#out") == "results.v1/events"
        assert expected in page.inner_text("#out-preview")
        assert yaml.safe_load(page.text_content("#yaml"))["out"] == expected
        assert expected in page.text_content("#agent")
    page.select_option("#out_format", "")
    page.fill("#out", "results.v1/events.mat")
    assert page.is_hidden("#out-preview")
    assert yaml.safe_load(page.text_content("#yaml"))["out"] == "results.v1/events.mat"
    for path in ("inputs/temperature", "outputs/", "outputs/bad.ncc", ""):
        page.fill("#out", path)
        assert page.is_disabled("#dl-btn")
        assert page.is_disabled("#copy-agent-btn")

def test_examples_are_placeholders_only(page, repo_root):
    page.goto((repo_root / "docs/config-builder.html").as_uri())
    for field in ("data", "out", "var", "b-start", "b-end"):
        control = page.locator("#" + field)
        assert control.input_value() == ""
        assert control.get_attribute("placeholder")
        control.focus()
        assert control.evaluate("el => getComputedStyle(el, '::placeholder').opacity") == "0"
        control.blur()
        assert control.evaluate("el => getComputedStyle(el, '::placeholder').opacity") == "1"
    assert page.is_disabled("#dl-btn")
    assert not page.inner_text("#warns")
    page.fill("#data", "ocean.nc")
    page.fill("#out", "events")
    page.select_option("#preset", "so")
    config = yaml.safe_load(page.text_content("#yaml"))
    assert config["data"] == "ocean.nc" and config["out"] == "events.nc"
    assert "var" not in config and config["baseline"] == {"kind": "fixed"}
    assert page.is_enabled("#dl-btn")
    page.fill("#var", "salt")
    page.select_option("#preset", "custom")
    page.focus("#var")
    assert page.input_value("#var") == "salt"
    assert "salt" in page.text_content("#agent")


def test_output_layout_preview(page, repo_root):
    page.goto((repo_root / "docs/config-builder.html").as_uri())
    page.fill("#data", "inputs/*.nc")
    page.fill("#out", "results/events.nc")
    page.select_option("#output_layout", "yearly")
    page.locator("#dp-on").check(force=True)
    page.fill("#dp-start", "1982-01-01")
    page.fill("#dp-end", "2025-12-31")
    preview = page.text_content("#layout-preview")
    assert "events_1982.nc" in preview and "events_2025.nc" in preview and "×44" in preview
    page.select_option("#output_layout", "latitude")
    page.fill("#lat_chunk_size", "10")
    assert yaml.safe_load(page.text_content("#yaml"))["lat_chunk_size"] == 10
    page.select_option("#output_layout", "single")
    assert page.is_hidden("#lat_chunk_size")
    assert "output_layout" not in yaml.safe_load(page.text_content("#yaml"))


@pytest.mark.parametrize("lang,phrase", [("zh", "开始日期"), ("en", "start date")])
def test_layout_help_is_optional(page, repo_root, lang, phrase):
    page.goto((repo_root / "docs/config-builder.html").as_uri())
    page.click(f"#lang-{lang}")
    before = page.text_content("#yaml")
    assert not page.locator('.form-col [data-focus-field="shard"]').count()
    assert page.locator("#shard").count() == 1
    assert page.is_hidden("#layout-preview")
    button = page.locator('[aria-controls="help-output_layout"]')
    assert page.is_hidden("#help-output_layout")
    button.click()
    assert phrase in page.inner_text("#help-output_layout")
    button.click()
    assert page.is_hidden("#help-output_layout")
    assert page.text_content("#yaml") == before


def test_variable_presets_and_local_import(page, repo_root):
    page.goto((repo_root / "docs/config-builder.html").as_uri())
    page.click("#lang-zh")
    assert page.locator("#view-mode .scale-btn__title").all_inner_texts() == ["基础", "高级"]
    assert page.input_value("#preset") == "sst"
    assert "OISST" not in page.get_attribute("#data", "placeholder")
    page.select_option("#preset", "oisst")
    assert "OISST" in page.get_attribute("#data", "placeholder")
    assert "MHW" in page.inner_text("#event-example") and "MCS" in page.inner_text("#event-example")
    page.fill("#data", "data.nc")
    page.fill("#out", "out.nc")
    config = page.text_content("#yaml")
    page.fill("#out", "changed.nc")
    page.get_by_text("从本地导入 YAML", exact=True).click()
    with page.expect_file_chooser() as chooser:
        page.locator('label[for="yaml-file"]').click()
    chooser.value.set_files({"name": "config.yaml", "mimeType": "text/yaml", "buffer": config.encode()})
    page.wait_for_function("document.getElementById('out').value === 'out.nc'")


def test_axis_controls_align_and_stack(page, repo_root):
    page.goto((repo_root / "docs/config-builder.html").as_uri())
    page.click("#lang-zh")
    page.click('[data-view-btn="advanced"]')
    page.locator("#align_time").evaluate("el => el.closest('details').open = true")
    page.set_viewport_size({"width": 1440, "height": 900})
    page.click('[aria-controls="help-align_time"]')
    assert page.locator("#squeeze_singleton").bounding_box()["y"] == page.locator("#align_time").bounding_box()["y"]
    page.set_viewport_size({"width": 320, "height": 720})
    assert page.locator("#squeeze_singleton").bounding_box()["y"] < page.locator("#align_time").bounding_box()["y"]
    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")


def test_input_defaults_are_hints_and_preserve_edits(page, repo_root):
    page.goto((repo_root / "docs/config-builder.html").as_uri())
    page.click('[data-view-btn="advanced"]')
    page.evaluate("document.querySelectorAll('details.card').forEach(el => el.open = true)")
    page.fill("#data", "ocean.nc")
    page.fill("#out", "events.nc")
    before = page.text_content("#yaml")
    config = yaml.safe_load(before)
    assert config["memory_limit"] == "auto" and config["min_duration"] == 5 and config["max_gap"] == 2
    defaults = page.locator('.form-col input[value]:not([type="checkbox"])')
    assert defaults.count() == 11
    for field in defaults.all():
        assert field.input_value() == ""
        assert field.get_attribute("placeholder") == field.get_attribute("value")
    for key in ("memory_limit", "time_dim", "min_duration", "pctile_high", "max_gap"):
        field = page.locator("#" + key)
        field.focus()
        assert field.input_value() == ""
        assert field.evaluate("el => getComputedStyle(el, '::placeholder').opacity") == "0"
        field.blur()
        assert field.evaluate("el => getComputedStyle(el, '::placeholder').opacity") == "1"
    assert page.text_content("#yaml") == before
    page.click("#memory_limit")
    page.keyboard.type("4GB")
    page.focus("#time_dim")
    page.focus("#memory_limit")
    assert page.input_value("#memory_limit") == "4GB"
    assert yaml.safe_load(page.text_content("#yaml"))["memory_limit"] == "4GB"
    page.fill("#memory_limit", "")
    page.click('[data-freq-btn="monthly"]')
    assert page.get_attribute("#min_duration", "placeholder") == "1"
    assert yaml.safe_load(page.text_content("#yaml"))["min_duration"] == 1
    page.click('[data-freq-btn="daily"]')
    assert page.text_content("#yaml") == before
    page.evaluate("text => importYaml(text)", before)
    page.focus("#memory_limit")
    assert page.input_value("#memory_limit") == "auto"
    page.focus("#min_duration")
    assert page.input_value("#min_duration") == "5"


@pytest.mark.parametrize("width", [390, 1024])
def test_benchmark_layout_and_language(page, repo_root, width):
    page.set_viewport_size({"width": width, "height": 844})
    page.goto((repo_root / "index.html").as_uri())
    visible = page.locator("#bench img:visible")
    suffix = "-mobile" if width < 680 else ""
    for lang in ("en", "zh"):
        if lang == "zh":
            page.locator("#lang-zh-m" if width == 390 else "#lang-zh").evaluate("button => button.click()")
        assert visible.count() == 1
        visible.evaluate("img => img.decode()")
        assert visible.evaluate("img => img.currentSrc").endswith(f"/oisst-{lang}{suffix}.svg")
        assert page.locator("#bench").evaluate("el => el.scrollWidth <= innerWidth")
        assert page.locator("#bench input, #bench-match").count() == 0


@pytest.mark.parametrize("language,readme", [("zh", "README.zh-CN.md"), ("en", "README.md")])
def test_guided_prompt_matches_readme_and_starts_with_builder(page, repo_root, language, readme):
    page.goto((repo_root / "index.html").as_uri())
    page.click(f"#lang-{language}")
    page.click('[data-agent-preset="guided"]')
    page.click('[data-copy-target="eco-code-agent"]')
    prompt = page.evaluate("window.copied")
    source = (repo_root / readme).read_text(encoding="utf-8")
    assert f"```text\n{prompt}\n```" in source
    builder = "https://radianjayjay.github.io/marine-extremes/docs/config-builder.html"
    action = "复制 AI 提示词" if language == "zh" else "Copy AI Prompt"
    assert prompt.index("docs/config-builder.html") < prompt.index(builder) < prompt.index(action)
    assert prompt.index(action) < prompt.index("marine-extremes-run config.yaml --dry-run")


@pytest.mark.parametrize("lang,direct,trial", [
    ("zh", "无需试算", "单独的配置"),
    ("en", "Skip the trial", "separate configuration"),
])
def test_optional_trial_only_affects_prompt(page, repo_root, lang, direct, trial):
    page.goto((repo_root / "docs/config-builder.html").as_uri())
    page.click("#lang-" + lang)
    page.fill("#data", "data/observations.nc")
    page.fill("#out", "output/events.nc")
    original = page.text_content("#yaml")
    assert page.is_hidden("#agent")
    assert page.is_visible("#agent-trial")
    assert not page.is_checked("#agent-trial")
    for enabled in (False, True, False):
        page.set_checked("#agent-trial", enabled)
        assert page.is_hidden("#agent")
        page.click("#copy-agent-btn")
        prompt = page.evaluate("window.copied")
        assert_package_header(prompt)
        assert (trial in prompt) == enabled
        assert (direct in prompt) != enabled
        assert "--dry-run" in prompt
        assert original == page.text_content("#yaml") == prompt.split("```yaml\n")[1].split("\n```")[0]
        page.click("#agent-box")
        assert page.is_visible("#agent") and page.text_content("#agent") == prompt
        page.click("#agent-box")



@pytest.mark.parametrize("language", ["zh", "en"])
def test_view_buttons_match_time_scale_and_preserve_config(page, repo_root, language):
    page.goto((repo_root / "docs/config-builder.html").as_uri())
    page.click("#lang-" + language)
    page.fill("#data", "data/observations.nc")
    page.fill("#out", "output/events.nc")
    config = page.text_content("#yaml")
    for width in (1440, 1024, 390):
        page.set_viewport_size({"width": width, "height": 860})
        sizes = page.locator(".scale-btn").evaluate_all(
            "buttons => buttons.map(b => [b.offsetWidth, b.offsetHeight])"
        )
        assert len(sizes) == 4 and sizes == [sizes[0]] * 4
    for mode in ("advanced", "basic"):
        page.locator(f'[data-view-btn="{mode}"]').press("Enter")
        assert page.get_attribute('[data-view-btn][aria-pressed="true"]', "data-view-btn") == mode
        assert page.locator(".form-col > details.card").nth(2).is_visible() == (mode == "advanced")
        assert page.text_content("#yaml") == config


def test_frequency_scopes_rules_duration_and_reference_actions(page, repo_root):
    page.goto((repo_root / "docs/config-builder.html").as_uri())
    page.click("#lang-zh")
    page.fill("#data", "data/observations.nc")
    page.fill("#out", "output/events.nc")
    page.locator(".form-col > details.card").nth(1).evaluate("el => el.open = true")
    assert page.is_hidden("#threshold_method")
    assert page.inner_text("#threshold-summary") == "分位数法"
    page.fill("#min_duration", "7")
    page.click('[data-freq-btn="monthly"]')
    assert page.is_hidden("#threshold_method")
    assert page.inner_text("#threshold-summary") == "均值 ± k 倍标准差"
    assert page.is_hidden("#bkind") and page.is_hidden("#max_gap")
    assert yaml.safe_load(page.text_content("#yaml"))["min_duration"] == 1
    for selector in ('[data-focus-field="max_gap"]', '[data-select-baseline="moving"]', '[data-select-compat]'):
        button = page.locator(selector).first
        assert button.evaluate("el => el.classList.contains('hidden')")
        button.evaluate("el => el.click()")
        assert page.input_value("#freq") == "monthly"
    page.fill("#min_duration", "3")
    page.click('[data-view-btn="advanced"]')
    page.select_option("#threshold_method", "percentile")
    page.click('[data-freq-btn="daily"]')
    assert page.input_value("#min_duration") == "7"
    page.select_option("#threshold_method", "std")
    page.click('[data-freq-btn="monthly"]')
    assert page.input_value("#threshold_method") == "percentile"
    assert page.input_value("#min_duration") == "3"
    page.click('[data-view-btn="basic"]')
    assert page.inner_text("#threshold-summary") == "分位数法"
    page.click("#lang-en")
    assert page.inner_text("#threshold-summary") == "Percentiles"


@pytest.mark.parametrize("language", ["zh", "en"])
def test_advanced_field_alignment(page, repo_root, language):
    page.goto((repo_root / "docs/config-builder.html").as_uri())
    page.click("#lang-" + language)
    page.click('[data-view-btn="advanced"]')
    page.locator(".form-col details").evaluate_all("items => items.forEach(el => el.open = true)")
    for width in (320, 390, 580, 768, 1024, 1150, 1440):
        page.set_viewport_size({"width": width, "height": 850})
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
        misaligned = page.locator(".form-col .row2").evaluate_all("""rows => rows.flatMap(row => {
            const controls = [...row.children].map(cell => cell.querySelector('input:not([type=checkbox]),select'))
                .filter(el => el?.offsetWidth);
            if (controls.length !== 2) return [];
            const [a, b] = controls.map(el => el.getBoundingClientRect());
            return a.left !== b.left && Math.abs(a.bottom - b.bottom) > 1 ? controls.map(el => el.id) : [];
        })""")
        assert not misaligned, (width, misaligned)


def test_cli_copy_stops_after_preflight(page, repo_root):
    page.goto((repo_root / "index.html").as_uri())
    page.click('[data-eco="cli"]')
    page.click('[data-copy-target="eco-code-cli"]')
    commands = page.evaluate("window.copied").splitlines()
    assert commands[-1] == "marine-extremes-run config.yaml --dry-run"
    assert "marine-extremes-run config.yaml" not in commands


@pytest.mark.parametrize("language,readme", [("zh", "README.zh-CN.md"), ("en", "README.md")])
def test_simulation_prompt_matches_readme(page, repo_root, language, readme):
    page.goto((repo_root / "index.html").as_uri())
    page.click(f"#lang-{language}")
    page.click('[data-agent-preset="demo"]')
    prompt = page.text_content("#eco-code-agent")
    assert f"```text\n{prompt}\n```" in (repo_root / readme).read_text(encoding="utf-8")


@pytest.mark.parametrize("width,lang", [(320, "zh"), (1440, "en")])
def test_yaml_is_always_visible_at_end_of_panel(page, repo_root, width, lang):
    page.set_viewport_size({"width": width, "height": 844})
    page.goto((repo_root / "docs/config-builder.html").as_uri())
    page.click("#lang-" + lang)
    panel = page.locator(".preview-col > #yaml-preview:last-child")
    assert panel.locator("#yaml").is_visible()
    assert panel.locator("strong").inner_text() == "config.yaml"
    assert page.locator("#review-config").count() == 0
    assert page.is_disabled("#copy-btn")
    page.fill("#data", "data/observations.nc")
    page.fill("#out", "output/events.nc")
    assert page.is_enabled("#copy-btn")
    assert "output/events.nc" in panel.locator("#yaml").inner_text()
    assert page.evaluate("""() => ['.preview-col', '#yaml'].every(selector => {
        const el = document.querySelector(selector);
        return el.scrollHeight <= el.clientHeight + 1 && el.scrollWidth <= el.clientWidth + 1;
    })""")
    assert panel.evaluate("el => el.getBoundingClientRect().top >= document.querySelector('#preview').getBoundingClientRect().bottom")


@pytest.mark.parametrize("width,height", [(1024, 680), (1440, 900)])
def test_preview_stays_beside_form_without_covering_yaml(page, repo_root, width, height):
    page.set_viewport_size({"width": width, "height": height})
    page.emulate_media(reduced_motion="reduce")
    page.goto((repo_root / "docs/config-builder.html").as_uri())
    page.fill("#data", "data/observations.nc")
    page.fill("#out", "output/events.nc")
    panel = page.locator(".preview-col")
    page.evaluate("window.scrollTo(0, 700)")
    top = panel.bounding_box()["y"]
    assert 0 < top < height / 4
    page.evaluate("window.scrollBy(0, 800)")
    assert panel.bounding_box()["y"] == pytest.approx(top, abs=1)
    assert 0 < page.locator("#yaml").bounding_box()["y"] < height
    page.evaluate("window.scrollTo(0, document.body.scrollHeight)")
    assert page.evaluate("""() => {
        const yaml = document.querySelector('#yaml').getBoundingClientRect();
        const actions = document.querySelector('.preview-actions').getBoundingClientRect();
        return actions.bottom <= yaml.top && yaml.bottom <= innerHeight;
    }""")


@pytest.mark.parametrize("width,lang", [(320, "zh"), (1440, "en")])
def test_config_status_explains_disabled_actions(page, repo_root, width, lang):
    page.set_viewport_size({"width": width, "height": 844})
    page.goto((repo_root / "docs/config-builder.html").as_uri())
    page.click("#lang-" + lang)
    status = page.get_by_role("status").and_(page.locator("#preview-state"))
    assert status.inner_text() == ("缺少输入和输出路径" if lang == "zh" else "Input and output paths missing")
    assert page.locator(".preview-actions > button:visible").count() == 2
    page.fill("#data", "data/sst.nc")
    assert status.inner_text() == ("缺少输出路径" if lang == "zh" else "Output path missing")
    page.fill("#out", "events.invalid")
    assert status.inner_text() == ("配置有误" if lang == "zh" else "Check settings")
    assert page.is_visible("#yaml") and page.is_disabled("#dl-btn")
    page.fill("#out", "events.nc")
    assert status.inner_text() == ("配置已就绪" if lang == "zh" else "Config ready")
    assert page.is_enabled("#dl-btn")
    page.fill("#data", "")
    assert status.inner_text() == ("缺少输入路径" if lang == "zh" else "Input path missing")

@pytest.mark.parametrize("width", [320, 728, 1100])
def test_home_menu_access(page, repo_root, width):
    page.set_viewport_size({"width": width, "height": 844})
    page.goto((repo_root / "index.html").as_uri())
    for lang, label in [("zh", "菜单"), ("en", "Menu")]:
        page.click("#lang-" + lang)
        assert page.inner_text("#nav-toggle").strip() == label
        if width >= 700:
            assert page.is_visible('.nav__links a[href="#bench"]')
            assert page.is_visible(".nav__cta-top")
        page.click("#nav-toggle")
        assert page.is_visible('#nav-drawer a[href="docs/config-builder.html"]')
        page.keyboard.press("Escape")
        assert page.is_hidden("#nav-drawer")
