from __future__ import annotations

import builtins
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import xarray as xr
import yaml

import marine_extremes as mx
from marine_extremes import runtime
from marine_extremes.io import tabular

REPO_ROOT = Path(__file__).resolve().parents[1]

_SCHEDULER_ENV_VARS = (
    "SLURM_MEM_PER_NODE",
    "SLURM_MEM_PER_CPU",
    "SLURM_CPUS_PER_TASK",
    "SLURM_CPUS_ON_NODE",
    "SLURM_NTASKS_PER_NODE",
    "SLURM_TASKS_PER_NODE",
    "SLURM_NODEID",
    "SLURM_STEP_NUM_TASKS",
    "PBS_RESC_MEM",
    "PBS_NP",
    "NCPUS",
    "OMPI_COMM_WORLD_LOCAL_SIZE",
    "PMI_LOCAL_SIZE",
)


def _clear_scheduler_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for var in _SCHEDULER_ENV_VARS:
        monkeypatch.delenv(var, raising=False)


def _patch_meminfo(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, meminfo_kb: int) -> None:
    meminfo = tmp_path / "meminfo"
    meminfo.write_text(f"MemTotal: {meminfo_kb} kB\nMemAvailable: {meminfo_kb} kB\n", encoding="ascii")
    real_open = builtins.open

    def fake_open(file: Any, *args: Any, **kwargs: Any) -> Any:
        if str(file) == "/proc/meminfo":
            return real_open(meminfo, *args, **kwargs)
        return real_open(file, *args, **kwargs)

    monkeypatch.setattr(builtins, "open", fake_open)


def _forbid_cgroup_reads(monkeypatch: pytest.MonkeyPatch) -> None:
    def raise_oserror(self: Path, **kwargs: Any) -> str:
        raise OSError("no cgroup fixture")

    monkeypatch.setattr(runtime.Path, "read_text", raise_oserror)


def test_r01_pbs_resc_mem_cap_smaller_than_floor_is_hard_ceiling(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _clear_scheduler_env(monkeypatch)
    _patch_meminfo(monkeypatch, tmp_path, 64 * 1024 * 1024)
    _forbid_cgroup_reads(monkeypatch)
    monkeypatch.setenv("PBS_RESC_MEM", "256mb")

    allowed = runtime.parse_memory_limit("auto")
    assert 0 < allowed <= 256 * 1024**2
    assert allowed == int(256 * 1000**2 * 0.8)

    probe = runtime.probe_host_resources()
    assert set(probe) == {
        "avail_bytes",
        "hard_cap_bytes",
        "scheduler_cap_bytes",
        "cgroup_cap_bytes",
        "auto_budget_bytes",
        "cpu_quota",
        "nofile_soft",
        "nofile_hard",
    }
    assert probe["avail_bytes"] == 64 * 1024**3
    assert probe["scheduler_cap_bytes"] == 256 * 1000**2
    assert probe["cgroup_cap_bytes"] is None
    assert probe["hard_cap_bytes"] == 256 * 1000**2
    assert probe["auto_budget_bytes"] == allowed


def test_r01_cgroup_cap_precedence_and_kernel_sentinels(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _clear_scheduler_env(monkeypatch)
    _patch_meminfo(monkeypatch, tmp_path, 64 * 1024 * 1024)
    monkeypatch.setenv("SLURM_MEM_PER_NODE", "1024")

    cgroup_values = {
        "/sys/fs/cgroup/memory.max": "max\n",
        "/sys/fs/cgroup/memory/memory.limit_in_bytes": "9223372036854771712\n",
    }

    def fake_read_text(self: Path, **kwargs: Any) -> str:
        key = str(self)
        if key in cgroup_values:
            return cgroup_values[key]
        raise OSError(key)

    monkeypatch.setattr(runtime.Path, "read_text", fake_read_text)
    probe = runtime.probe_host_resources()
    assert probe["cgroup_cap_bytes"] is None
    assert probe["scheduler_cap_bytes"] == 1024 * 1024**2
    assert probe["hard_cap_bytes"] == 1024 * 1024**2
    assert probe["auto_budget_bytes"] == int(1024 * 1024**2 * 0.8)

    cgroup_values["/sys/fs/cgroup/memory.max"] = "536870912\n"
    probe = runtime.probe_host_resources()
    assert probe["cgroup_cap_bytes"] == 512 * 1024**2
    assert probe["hard_cap_bytes"] == 512 * 1024**2
    assert probe["auto_budget_bytes"] == int(512 * 1024**2 * 0.8)
    assert probe["auto_budget_bytes"] <= probe["hard_cap_bytes"]


def test_r01_hard_cap_never_exceeded_when_available_memory_is_tiny(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _clear_scheduler_env(monkeypatch)
    _patch_meminfo(monkeypatch, tmp_path, 1000)
    _forbid_cgroup_reads(monkeypatch)
    monkeypatch.setenv("SLURM_MEM_PER_NODE", "4096")

    allowed = runtime.parse_memory_limit("auto")
    assert 0 < allowed <= 1000 * 1024
    assert allowed == int(1000 * 1024 * 0.8)


@pytest.mark.parametrize(
    "value",
    [
        True,
        False,
        0,
        -1,
        float("nan"),
        float("inf"),
        float("-inf"),
        "nan",
        "inf",
        "1" * 400 + "GB",
        "-1GB",
        "0",
        "automatic",
        None,
        object(),
    ],
)
def test_r01_parse_memory_limit_rejects_invalid_values(value: Any) -> None:
    with pytest.raises(ValueError):
        runtime.parse_memory_limit(value)


def test_r01_nested_cgroup_usage_and_multitask_quotas(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _clear_scheduler_env(monkeypatch)
    _patch_meminfo(monkeypatch, tmp_path, 64 * 1024 * 1024)

    gib = 1024**3
    cgroup_files = {
        "/proc/self/cgroup": "0::/kubepods.slice/pod123\n",
        "/sys/fs/cgroup/memory.max": "max\n",
        "/sys/fs/cgroup/kubepods.slice/memory.max": str(10 * gib) + "\n",
        "/sys/fs/cgroup/kubepods.slice/memory.current": str(9 * gib) + "\n",
        "/sys/fs/cgroup/kubepods.slice/pod123/memory.max": "max\n",
    }

    def fake_read_text(self: Path, **kwargs: Any) -> str:
        key = str(self)
        if key in cgroup_files:
            return cgroup_files[key]
        raise OSError(key)

    monkeypatch.setattr(runtime.Path, "read_text", fake_read_text)
    probe = runtime.probe_host_resources()
    assert probe["cgroup_cap_bytes"] == 10 * gib
    assert probe["avail_bytes"] == 1 * gib
    assert probe["auto_budget_bytes"] == runtime._auto_memory_bytes() == int(1 * gib * 0.8)

    # SLURM_MEM_PER_NODE=0MB acts as unlimited sentinel (does not fall back to SLURM_MEM_PER_CPU).
    monkeypatch.setenv("SLURM_MEM_PER_NODE", "0MB")
    monkeypatch.setenv("SLURM_MEM_PER_CPU", "512")
    assert runtime._scheduler_memory_bytes() is None

    # Multi-task PBS / Slurm CPU division avoids oversubscription.
    _clear_scheduler_env(monkeypatch)
    monkeypatch.setattr(runtime.os, "cpu_count", lambda: 64)
    if hasattr(runtime.os, "sched_getaffinity"):
        monkeypatch.setattr(runtime.os, "sched_getaffinity", lambda pid: set(range(32)))
    monkeypatch.setenv("SLURM_NTASKS_PER_NODE", "4")
    monkeypatch.setenv("SLURM_CPUS_ON_NODE", "32")
    assert runtime._cpu_quota() == 8

    _clear_scheduler_env(monkeypatch)
    monkeypatch.setenv("PBS_NP", "56")
    monkeypatch.setenv("PBS_NUM_NODES", "2")
    assert runtime._cpu_quota() == 28


def test_r01_unconstrained_auto_budget_unchanged(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _clear_scheduler_env(monkeypatch)
    _forbid_cgroup_reads(monkeypatch)
    _patch_meminfo(monkeypatch, tmp_path, 64 * 1024 * 1024)
    assert runtime.parse_memory_limit("auto") == int(64 * 1024**3 * 0.8)


def _smoke_field() -> xr.DataArray:
    time = np.arange("2001-01-01", "2001-02-10", dtype="datetime64[D]")
    values = np.where(np.arange(time.size) % 5 == 0, 2.0, 0.0)
    data = np.broadcast_to(values[:, None, None], (time.size, 2, 2)).copy()
    return xr.DataArray(
        data,
        dims=("time", "lat", "lon"),
        coords={"time": time, "lat": [0.0, 1.0], "lon": [10.0, 11.0]},
        name="sst",
    )


@pytest.mark.parametrize("folder", ["model=CanESM", "event_type=both", "ordinary"])
def test_g03_single_parquet_file_has_no_hive_partition_columns(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, folder: str
) -> None:
    path = tmp_path / folder / "events.parquet"
    with mx.detect(_smoke_field(), baseline=mx.FixedThreshold(1.0), out=path):
        pass

    def fail_read_table(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("single-file Parquet reads must not call pq.read_table")

    monkeypatch.setattr(tabular.pq, "read_table", fail_read_table)
    with mx.open(path) as lazy, mx.open(path, events_in_memory=True) as eager:
        expected = eager.events.to_pandas()
        actual = lazy.events.to_pandas()
        assert actual.columns.tolist() == expected.columns.tolist()
        assert "model" not in actual.columns
        assert actual.equals(expected)


def test_g04_csv_adapter_optional_dtype_and_keep_default_na(tmp_path: Path) -> None:
    csv_path = tmp_path / "stations.csv"
    csv_path.write_text("station,event_type\nNA,high\nOC,low\n001,high\n", encoding="utf-8")

    table = tabular._CsvAdapter.read_events(
        csv_path,
        dtype={"station": str},
        keep_default_na=False,
    )
    assert table.column("station").to_pylist() == ["NA", "OC", "001"]

    _, catalog, _, _ = tabular._CsvAdapter().open(
        csv_path,
        events_in_memory=True,
        dtype={"station": str},
        keep_default_na=False,
    )
    assert catalog is not None


def _load_workflow(name: str) -> dict[str, Any]:
    data = yaml.safe_load((REPO_ROOT / ".github" / "workflows" / name).read_text(encoding="utf-8"))
    assert isinstance(data, dict)
    return data


def _workflow_triggers(workflow: dict[str, Any]) -> dict[str, Any]:
    triggers = workflow.get("on")
    if triggers is None:
        triggers = workflow.get(True)
    assert isinstance(triggers, dict)
    return triggers


def test_ci_workflow_matrix_extras_and_checks() -> None:
    workflow = _load_workflow("ci.yml")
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


def _extract_python_heredoc(run: str) -> str:
    match = re.search(r"python - <<'PY'\n(.*?)\nPY\s*$", run, flags=re.S)
    assert match is not None, f"Could not find python heredoc in step:\n{run}"
    return match.group(1)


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


def _run_version_guard(
    tmp_path: Path,
    repo: Path,
    *,
    event: str = "release",
    ref_type: str = "tag",
    ref_name: str = "v1.0.0",
    event_tag: str = "v1.0.0",
    input_tag: str = "",
) -> subprocess.CompletedProcess[str]:
    workflow = _load_workflow("release.yml")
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
def test_release_version_guard_accepts_exact_mappings(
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
    result = _run_version_guard(tmp_path, repo, ref_name=tag, event_tag=tag)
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
def test_release_version_guard_rejects_mismatched_or_masqueraded_versions(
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
    result = _run_version_guard(tmp_path, repo, ref_name=tag, event_tag=tag)
    assert result.returncode != 0


def test_release_version_guard_rejects_commit_tag_divergence_and_non_tag_release(
    tmp_path: Path,
) -> None:
    repo_moved = _make_release_repo(tmp_path / "moved", tag="v1.0.0", extra_commit=True)
    result = _run_version_guard(tmp_path / "moved", repo_moved, ref_name="v1.0.0", event_tag="v1.0.0")
    assert result.returncode != 0

    repo_branch = _make_release_repo(tmp_path / "branch", tag="v1.0.0")
    result = _run_version_guard(
        tmp_path / "branch",
        repo_branch,
        ref_type="branch",
        ref_name="main",
        event_tag="v1.0.0",
    )
    assert result.returncode != 0

    repo_missing = _make_release_repo(tmp_path / "missing", tag=None)
    result = _run_version_guard(tmp_path / "missing", repo_missing, ref_name="v1.0.0", event_tag="v1.0.0")
    assert result.returncode != 0


def test_release_version_guard_manual_dispatch_with_exact_tag_commit(tmp_path: Path) -> None:
    repo = _make_release_repo(tmp_path, tag="v1.0.0")
    result = _run_version_guard(
        tmp_path,
        repo,
        event="workflow_dispatch",
        ref_type="branch",
        ref_name="main",
        event_tag="",
        input_tag="v1.0.0",
    )
    assert result.returncode == 0, result.stderr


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


def test_release_publish_condition_blocks_manual_dispatch_without_tag_and_failures() -> None:
    workflow = _load_workflow("release.yml")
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


def test_release_workflow_builds_smoke_tests_and_checksums_all_wheels() -> None:
    workflow = _load_workflow("release.yml")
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


def workflows_sdist_has_checksum(workflow: dict[str, Any]) -> bool:
    steps = workflow["jobs"]["sdist"]["steps"]
    runs = "\n".join(str(step.get("run", "")) for step in steps)
    return "SHA256SUMS.txt" in runs and "*.tar.gz" in runs


def test_release_workflow_gates_uploads_with_strict_checks_and_prerelease_marking() -> None:
    workflow = _load_workflow("release.yml")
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


@pytest.mark.parametrize("variable", ["SLURM_CPUS_ON_NODE", "PBS_NP", "NCPUS"])
def test_node_quota_before_rank_affinity(monkeypatch, variable):
    _clear_scheduler_env(monkeypatch)
    monkeypatch.setenv("PBS_NUM_NODES", "1")
    monkeypatch.setenv("OMPI_COMM_WORLD_LOCAL_SIZE", "4")
    monkeypatch.setenv(variable, "32")
    for pinned in (8, 32, 4):
        monkeypatch.setattr(runtime.os, "sched_getaffinity", lambda pid, n=pinned: set(range(n)), raising=False)
        assert runtime._cpu_quota() == min(8, pinned)
