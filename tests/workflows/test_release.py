"""CI/release workflow tests, separated from runtime and IO domains."""

import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
import yaml


def _load_workflow(repo_root: Path, name: str) -> dict[str, Any]:
    data = yaml.safe_load((repo_root / ".github" / "workflows" / name).read_text(encoding="utf-8"))
    assert isinstance(data, dict)
    return data

def _workflow_triggers(workflow: dict[str, Any]) -> dict[str, Any]:
    triggers = workflow.get("on")
    if triggers is None:
        triggers = workflow.get(True)
    assert isinstance(triggers, dict)
    return triggers

def test_ci_workflow_matrix_extras_and_checks(repo_root) -> None:
    workflow = _load_workflow(repo_root, "ci.yml")
    triggers = _workflow_triggers(workflow)
    assert "push" in triggers and "pull_request" in triggers
    assert workflow["env"]["MPLBACKEND"] == "Agg"
    job = workflow["jobs"]["test"]
    versions = job["strategy"]["matrix"]["python-version"]
    assert versions == ["3.11", "3.12", "3.13", "3.14"]
    steps = job["steps"]
    runs = "\n".join(str(step.get("run", "")) for step in steps)
    assert "cargo fmt --check" in runs
    assert "cargo clippy --lib --locked -- -D warnings" in runs
    assert "cargo test --lib --locked" in runs
    assert "maturin build --release --locked" in runs
    assert "ruff check" in runs
    assert "pytest" in runs
    assert "[io,plot,mcp,dev]" in runs
    assert "MPLBACKEND" in str(workflow["env"])

def _git(cwd: Path, *args: str) -> None:
    subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True, text=True)

def _make_release_repo(
    tmp_path: Path,
    *,
    py_ver: str = "1.0.0",
    cargo_ver: str = "1.0.0",
    init_ver: str = "1.0.0",
    tag: str | None = "v1.0.0",
    extra_commit: bool = False,
) -> Path:
    repo = tmp_path / "repo"
    repo.mkdir(parents=True)
    (repo / "pyproject.toml").write_text(
        f'[project]\nname = "marine-extremes"\nversion = "{py_ver}"\n', encoding="utf-8"
    )
    (repo / "Cargo.toml").write_text(
        f'[package]\nname = "marine-extremes"\nversion = "{cargo_ver}"\n', encoding="utf-8"
    )
    (repo / "CITATION.cff").write_text(f'version: "{py_ver}"\n', encoding="utf-8")
    pkg = repo / "python" / "marine_extremes"
    pkg.mkdir(parents=True)
    (pkg / "__init__.py").write_text(f'__version__ = "{init_ver}"\n', encoding="utf-8")
    _git(repo, "init", "-q")
    _git(repo, "config", "user.email", "ci@example.test")
    _git(repo, "config", "user.name", "CI")
    _git(repo, "add", ".")
    _git(repo, "commit", "-q", "-m", "release")
    if tag is not None:
        _git(repo, "tag", tag)
    if extra_commit:
        (repo / "marker.txt").write_text("moved\n", encoding="utf-8")
        _git(repo, "add", "marker.txt")
        _git(repo, "commit", "-q", "-m", "post-tag")
    return repo

def _extract_python_heredoc(run: str) -> str:
    match = re.search(r"python - <<'PY'\n(.*?)\nPY\s*$", run, flags=re.S)
    assert match is not None, f"Could not find python heredoc in step:\n{run}"
    return match.group(1)

def _run_version_guard(
    repo_root: Path,
    tmp_path: Path,
    repo: Path,
    *,
    event: str = "release",
    ref_type: str = "tag",
    ref_name: str = "v1.0.0",
    event_tag: str = "v1.0.0",
    input_tag: str = "",
) -> subprocess.CompletedProcess[str]:
    workflow = _load_workflow(repo_root, "release.yml")
    guard_step = next(step for step in workflow["jobs"]["verify"]["steps"] if step.get("id") == "version_guard")
    code = _extract_python_heredoc(guard_step["run"])
    output_file = tmp_path / "github_output.txt"
    output_file.write_text("", encoding="utf-8")
    env = os.environ.copy()
    env.update(
        {
            "EVENT_NAME": event,
            "REF_TYPE": ref_type,
            "REF_NAME": ref_name,
            "RELEASE_EVENT_TAG": event_tag,
            "RELEASE_TAG_INPUT": input_tag,
            "GITHUB_OUTPUT": str(output_file),
        }
    )
    return subprocess.run(
        [sys.executable, "-c", code],
        cwd=repo,
        env=env,
        capture_output=True,
        text=True,
    )

@pytest.mark.parametrize(
    ("tag", "py_ver", "cargo_ver", "init_ver", "expected_prerelease"),
    [
        ("v1.0.0", "1.0.0", "1.0.0", "1.0.0", "false"),
        ("v1.0.0rc1", "1.0.0rc1", "1.0.0-rc.1", "1.0.0rc1", "true"),
        ("v2.3.4a2", "2.3.4a2", "2.3.4-a.2", "2.3.4a2", "true"),
        ("v2.3.4b3", "2.3.4b3", "2.3.4-b.3", "2.3.4b3", "true"),
        ("v2.3.4dev1", "2.3.4.dev1", "2.3.4-dev.1", "2.3.4.dev1", "true"),
        ("v2.3.4.dev1", "2.3.4.dev1", "2.3.4-dev.1", "2.3.4.dev1", "true"),
    ],
)
def test_release_version_guard_accepts_exact_mappings(repo_root,
    tmp_path: Path,
    tag: str,
    py_ver: str,
    cargo_ver: str,
    init_ver: str,
    expected_prerelease: str,
) -> None:
    repo = _make_release_repo(
        tmp_path,
        py_ver=py_ver,
        cargo_ver=cargo_ver,
        init_ver=init_ver,
        tag=tag,
    )
    result = _run_version_guard(repo_root, tmp_path, repo, ref_name=tag, event_tag=tag)
    assert result.returncode == 0, result.stderr
    output = (tmp_path / "github_output.txt").read_text(encoding="utf-8")
    assert f"is_prerelease={expected_prerelease}" in output
    assert f"release_tag={tag}" in output
    assert f"py_version={py_ver}" in output
    assert f"cargo_version={cargo_ver}" in output

@pytest.mark.parametrize(
    ("tag", "py_ver", "cargo_ver", "init_ver"),
    [
        ("v1.0.0rc1", "1.0.0", "1.0.0", "1.0.0"),
        ("v1.0.0", "1.0.0rc1", "1.0.0-rc.1", "1.0.0rc1"),
        ("v1.0.0rc1", "1.0.0rc1", "1.0.0rc1", "1.0.0rc1"),
        ("v1.0.0rc1", "1.0.0rc2", "1.0.0-rc.1", "1.0.0rc2"),
        ("v1.0.0rc1", "1.0.0rc1", "1.0.0-rc.1", "1.0.0"),
        ("1.0.0", "1.0.0", "1.0.0", "1.0.0"),
        ("v1.0.0-rc", "1.0.0-rc", "1.0.0-rc", "1.0.0-rc"),
    ],
)
def test_release_version_guard_rejects_mismatched_or_masqueraded_versions(repo_root,
    tmp_path: Path,
    tag: str,
    py_ver: str,
    cargo_ver: str,
    init_ver: str,
) -> None:
    repo = _make_release_repo(
        tmp_path,
        py_ver=py_ver,
        cargo_ver=cargo_ver,
        init_ver=init_ver,
        tag=tag,
    )
    result = _run_version_guard(repo_root, tmp_path, repo, ref_name=tag, event_tag=tag)
    assert result.returncode != 0

def test_release_version_guard_rejects_commit_tag_divergence_and_non_tag_release(repo_root,
    tmp_path: Path,
) -> None:
    repo_moved = _make_release_repo(tmp_path / "moved", tag="v1.0.0", extra_commit=True)
    result = _run_version_guard(repo_root, tmp_path / "moved", repo_moved, ref_name="v1.0.0", event_tag="v1.0.0")
    assert result.returncode != 0

    repo_branch = _make_release_repo(tmp_path / "branch", tag="v1.0.0")
    result = _run_version_guard(
        repo_root,
        tmp_path / "branch",
        repo_branch,
        ref_type="branch",
        ref_name="main",
        event_tag="v1.0.0",
    )
    assert result.returncode != 0

    repo_missing = _make_release_repo(tmp_path / "missing", tag=None)
    result = _run_version_guard(repo_root, tmp_path / "missing", repo_missing, ref_name="v1.0.0", event_tag="v1.0.0")
    assert result.returncode != 0

def test_release_version_guard_manual_dispatch_with_exact_tag_commit(repo_root, tmp_path: Path) -> None:
    repo = _make_release_repo(tmp_path, tag="v1.0.0")
    result = _run_version_guard(
        repo_root,
        tmp_path,
        repo,
        event="workflow_dispatch",
        ref_type="branch",
        ref_name="main",
        event_tag="",
        input_tag="v1.0.0",
    )
    assert result.returncode == 0, result.stderr

def _condition_context(
    *,
    event_name: str,
    ref_type: str,
    ref_name: str,
    release_tag_input: str,
    publish_requested: bool,
    verified_tag: str,
    verify_result: str = "success",
    wheels_result: str = "success",
    sdist_result: str = "success",
) -> dict[str, Any]:
    return {
        "github": {"event_name": event_name, "ref_type": ref_type, "ref_name": ref_name},
        "inputs": {"release_tag": release_tag_input, "publish_to_pypi": publish_requested},
        "needs": {
            "verify": {"result": verify_result, "outputs": {"release_tag": verified_tag}},
            "wheels": {"result": wheels_result},
            "sdist": {"result": sdist_result},
        },
    }

def _eval_condition(expr: str, context: dict[str, Any]) -> bool:
    code = re.sub(
        r"needs\.([A-Za-z0-9_]+)\.outputs\.([A-Za-z0-9_-]+)",
        r"ctx['needs']['\1']['outputs']['\2']",
        expr,
    )
    code = re.sub(
        r"needs\.([A-Za-z0-9_]+)\.result",
        r"ctx['needs']['\1']['result']",
        code,
    )
    code = re.sub(
        r"github\.([A-Za-z0-9_]+)",
        r"ctx['github']['\1']",
        code,
    )
    code = re.sub(
        r"inputs\.([A-Za-z0-9_-]+)",
        r"ctx['inputs']['\1']",
        code,
    )
    code = re.sub(r"\btrue\b", "True", code)
    code = re.sub(r"\bfalse\b", "False", code)
    code = code.replace("&&", " and ").replace("||", " or ")
    return bool(eval(code, {"__builtins__": {}, "always": lambda: True}, {"ctx": context}))

def test_release_publish_condition_blocks_manual_dispatch_without_tag_and_failures(repo_root) -> None:
    workflow = _load_workflow(repo_root, "release.yml")
    publish = workflow["jobs"]["publish"]
    condition = str(publish["if"])
    assert set(publish["needs"]) == {"verify", "wheels", "sdist"}

    no_tag = _condition_context(
        event_name="workflow_dispatch",
        ref_type="branch",
        ref_name="main",
        release_tag_input="",
        publish_requested=True,
        verified_tag="",
    )
    assert _eval_condition(condition, no_tag) is False
    no_tag_with_bogus_output = {**no_tag, "needs": {**no_tag["needs"], "verify": {"result": "success", "outputs": {"release_tag": "v1.0.0"}}}}
    assert _eval_condition(condition, no_tag_with_bogus_output) is False

    tag_no_publish = _condition_context(
        event_name="workflow_dispatch",
        ref_type="branch",
        ref_name="main",
        release_tag_input="v1.0.0",
        publish_requested=False,
        verified_tag="v1.0.0",
    )
    assert _eval_condition(condition, tag_no_publish) is False

    approved = _condition_context(
        event_name="workflow_dispatch",
        ref_type="branch",
        ref_name="main",
        release_tag_input="v1.0.0",
        publish_requested=True,
        verified_tag="v1.0.0",
    )
    assert _eval_condition(condition, approved) is True
    assert _eval_condition(condition, {**approved, "needs": {**approved["needs"], "verify": {"result": "failure", "outputs": {"release_tag": "v1.0.0"}}}}) is False
    assert _eval_condition(condition, {**approved, "needs": {**approved["needs"], "wheels": {"result": "failure"}}}) is False
    assert _eval_condition(condition, {**approved, "needs": {**approved["needs"], "sdist": {"result": "failure"}}}) is False

    release_event = _condition_context(
        event_name="release",
        ref_type="tag",
        ref_name="v1.0.0",
        release_tag_input="",
        publish_requested=False,
        verified_tag="v1.0.0",
    )
    assert _eval_condition(condition, release_event) is True

    guard_step = next(step for step in workflow["jobs"]["verify"]["steps"] if step.get("id") == "version_guard")
    guard_if = str(guard_step["if"])
    assert _eval_condition(guard_if, no_tag) is False
    assert _eval_condition(guard_if, {**no_tag, "inputs": {"release_tag": "v1.0.0"}}) is True
    assert _eval_condition(guard_if, {**no_tag, "github": {"event_name": "release"}}) is True

def workflows_sdist_has_checksum(workflow: dict[str, Any]) -> bool:
    steps = workflow["jobs"]["sdist"]["steps"]
    runs = "\n".join(str(step.get("run", "")) for step in steps)
    return "SHA256SUMS.txt" in runs and "*.tar.gz" in runs

def test_release_workflow_builds_smoke_tests_and_checksums_all_wheels(repo_root) -> None:
    workflow = _load_workflow(repo_root, "release.yml")
    wheels_job = workflow["jobs"]["wheels"]
    assert wheels_job["needs"] == "verify"
    entries = wheels_job["strategy"]["matrix"]["include"]
    platforms = {(entry["os"], entry["target"]) for entry in entries}
    assert platforms == {
        ("ubuntu-latest", "x86_64"),
        ("ubuntu-24.04-arm", "aarch64"),
        ("macos-15", "aarch64"),
        ("macos-15-intel", "x86_64"),
        ("windows-latest", "x64"),
    }
    assert len(entries) == 5
    steps = wheels_job["steps"]
    smoke_index = next(i for i, step in enumerate(steps) if "smoke-test" in str(step.get("name", "")))
    checksum_index = next(i for i, step in enumerate(steps) if "SHA-256" in str(step.get("name", "")))
    upload_index = next(i for i, step in enumerate(steps) if str(step.get("uses", "")).startswith("actions/upload-artifact"))
    assert smoke_index < upload_index
    assert checksum_index < upload_index
    smoke_run = str(steps[smoke_index]["run"])
    assert "import marine_extremes as mx" in smoke_run
    assert "mx.detect" in smoke_run
    assert ".parquet" in smoke_run
    assert "mx.open" in smoke_run
    assert "site-packages" in smoke_run
    assert "[io,plot,mcp,dev]" in smoke_run
    assert "SHA256SUMS.txt" in str(steps[checksum_index]["run"])
    assert "actions/upload-artifact" in str(steps[upload_index]["uses"])
    assert "SHA256SUMS.txt" in str(steps[upload_index]["with"]["path"])
    assert smoke_run.index("parse_wheel_filename(") < smoke_run.index("tags.isdisjoint(sys_tags())") < smoke_run.index("[io,plot,mcp,dev]")
    assert workflows_sdist_has_checksum(workflow)
    steps = workflow["jobs"]["sdist"]["steps"]
    rebuild = next(step["run"] for step in steps if "Rebuild" in step.get("name", ""))
    assert rebuild.index("mktemp -d") < rebuild.index("tar -xzf dist/*.tar.gz") < rebuild.index('cd "$work"')
    assert rebuild.index("maturin build --release --locked") < rebuild.index("pip install wheels/*.whl")
    assert "import marine_extremes as mx" in rebuild and "EXPECTED_PY_VERSION" in rebuild

def test_release_workflow_gates_uploads_with_strict_checks_and_prerelease_marking(repo_root) -> None:
    workflow = _load_workflow(repo_root, "release.yml")
    verify = workflow["jobs"]["verify"]
    guard_step = next(step for step in verify["steps"] if step.get("id") == "version_guard")
    guard_run = str(guard_step["run"])
    assert "github.ref_type" in str(guard_step["env"]) or "REF_TYPE" in str(guard_step["env"])
    assert "git rev-list -n 1" in guard_run
    assert "git rev-parse HEAD" in guard_run
    assert "expected_cargo" in guard_run
    assert "is_prerelease" in guard_run
    checkout = next(step for step in verify["steps"] if str(step.get("uses", "")).startswith("actions/checkout"))
    assert checkout["with"]["fetch-depth"] == 0

    publish = workflow["jobs"]["publish"]
    steps = publish["steps"]
    names = [str(step.get("name", "")) for step in steps]
    auth_index = next(i for i, name in enumerate(names) if "publish authorization" in name)
    checksum_index = next(i for i, name in enumerate(names) if "SHA-256" in name)
    duplicate_index = next(i for i, name in enumerate(names) if "duplicate PyPI" in name)
    pypi_index = next(i for i, step in enumerate(steps) if "gh-action-pypi-publish" in str(step.get("uses", "")))
    release_index = next(i for i, step in enumerate(steps) if "action-gh-release" in str(step.get("uses", "")))
    assert auth_index < checksum_index < duplicate_index < pypi_index < release_index
    assert "git rev-list -n 1" in str(steps[auth_index]["run"])
    assert "git rev-parse HEAD" in str(steps[auth_index]["run"])
    assert steps[pypi_index]["with"]["skip-existing"] is False
    release_step = steps[release_index]
    assert release_step["with"]["prerelease"] == "${{ needs.verify.outputs.is_prerelease == 'true' }}"
    assert "is_prerelease" in str(release_step["with"]["make_latest"])
    release_files = str(release_step["with"]["files"])
    assert "*.whl" in release_files
    assert "*.tar.gz" in release_files
    assert "SHA256SUMS.txt" in release_files
    publish_steps_runs = "\n".join(str(step.get("run", "")) for step in steps)
    assert "wheel_count != 5" in publish_steps_runs
    assert "sdist_count != 1" in publish_steps_runs
    assert "Publish blocked" in publish_steps_runs

def test_r1_s01_release_workflow_build_only_sdist_check(repo_root: Path) -> None:
    text = (repo_root / ".github" / "workflows" / "release.yml").read_text(encoding="utf-8")
    assert "manifest_versions" in text
    assert "steps.manifest_versions.outputs.py_version" in text
    assert 'os.environ.get("EXPECTED_PY_VERSION", "")' in text


def test_release_guard_rejects_wrong_citation(repo_root, tmp_path):
    repo = _make_release_repo(tmp_path)
    (repo / "CITATION.cff").write_text('version: "0.9.0"\n', encoding="utf-8")
    result = _run_version_guard(repo_root, tmp_path, repo)
    assert result.returncode != 0 and "CITATION.cff" in result.stderr
