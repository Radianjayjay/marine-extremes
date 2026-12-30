from __future__ import annotations

from pathlib import Path

import pytest

import marine_extremes as mx
from marine_extremes import _core
from marine_extremes import runtime as runtime_mod
from marine_extremes.sharding import (
    ShardSpec,
    merge_shards,
    parse_shard,
)
from tests.support.shards import _clear_hpc_env, _make_test_grid


def test_runtime_scheduler_scratch_priority_and_fallbacks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _clear_hpc_env(monkeypatch)
    slurm_dir = tmp_path / "slurm_tmp"
    pbs_dir = tmp_path / "pbs_jobfs"
    local_scratch = tmp_path / "local_scratch"
    fallback_tmp = tmp_path / "fallback_tmp"
    out_dir = tmp_path / "out_dir"
    for d in (slurm_dir, pbs_dir, local_scratch, fallback_tmp, out_dir):
        d.mkdir()

    monkeypatch.setattr(runtime_mod.tempfile, "gettempdir", lambda: str(fallback_tmp))
    monkeypatch.setattr(runtime_mod, "is_network_filesystem", lambda p: (False, "ext4"))
    monkeypatch.setattr(runtime_mod, "check_spool_disk_space", lambda p, n: (True, n, n * 10))

    # 1. SLURM_TMPDIR beats PBS_JOBFS, LOCAL_SCRATCH, and tempfile.gettempdir
    monkeypatch.setenv("SLURM_TMPDIR", str(slurm_dir))
    monkeypatch.setenv("PBS_JOBFS", str(pbs_dir))
    monkeypatch.setenv("LOCAL_SCRATCH", str(local_scratch))
    root, is_net, fs = runtime_mod.resolve_spool_root(None, out_dir / "ev.parquet", 1024)
    assert root == slurm_dir and is_net is False and fs == "ext4"

    # 2. If SLURM_TMPDIR is on NFS, skip to PBS_JOBFS
    monkeypatch.setattr(
        runtime_mod,
        "is_network_filesystem",
        lambda p: (True, "nfs4") if str(p).startswith(str(slurm_dir)) else (False, "xfs"),
    )
    root2, is_net2, fs2 = runtime_mod.resolve_spool_root(None, out_dir / "ev.parquet", 1024)
    assert root2 == pbs_dir and is_net2 is False and fs2 == "xfs"

    # 3. If PBS_JOBFS lacks space, skip to LOCAL_SCRATCH
    monkeypatch.setattr(
        runtime_mod,
        "check_spool_disk_space",
        lambda p, n: (False, n, 0) if str(p).startswith(str(pbs_dir)) else (True, n, n * 10),
    )
    root3, is_net3, _ = runtime_mod.resolve_spool_root(None, out_dir / "ev.parquet", 1024)
    assert root3 == local_scratch and is_net3 is False

    # 4. Nonexistent scheduler dirs fall back cleanly to tempfile.gettempdir()
    monkeypatch.setenv("SLURM_TMPDIR", str(tmp_path / "does_not_exist"))
    monkeypatch.delenv("PBS_JOBFS")
    monkeypatch.delenv("LOCAL_SCRATCH")
    root4, _, _ = runtime_mod.resolve_spool_root(None, out_dir / "ev.parquet", 1024)
    assert root4 == fallback_tmp


def test_runtime_scheduler_memory_budget(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import builtins

    _clear_hpc_env(monkeypatch)
    meminfo = tmp_path / "meminfo"
    # 64 GiB MemAvailable so scheduler limits become the binding minimum
    meminfo.write_text("MemTotal:       67108864 kB\nMemAvailable:   67108864 kB\n", encoding="ascii")
    real_open = builtins.open

    def fake_open(file, *args, **kwargs):
        if str(file) == "/proc/meminfo":
            return real_open(meminfo, *args, **kwargs)
        return real_open(file, *args, **kwargs)

    monkeypatch.setattr(builtins, "open", fake_open)
    monkeypatch.setattr(runtime_mod.Path, "read_text", lambda self, **kw: (_ for _ in ()).throw(OSError()))

    # 1. SLURM_MEM_PER_NODE (default MiB)
    monkeypatch.setenv("SLURM_MEM_PER_NODE", "4096")
    assert runtime_mod._scheduler_memory_bytes() == 4096 * 1024**2
    assert runtime_mod.parse_memory_limit("auto") == int(4096 * 1024**2 * 0.8)

    # 2. SLURM_MEM_PER_NODE with explicit suffix
    monkeypatch.setenv("SLURM_MEM_PER_NODE", "8G")
    assert runtime_mod._scheduler_memory_bytes() == 8 * 1024**3

    # 3. SLURM_MEM_PER_CPU * SLURM_CPUS_PER_TASK (when SLURM_MEM_PER_NODE unset)
    monkeypatch.delenv("SLURM_MEM_PER_NODE")
    monkeypatch.setenv("SLURM_MEM_PER_CPU", "2048")
    monkeypatch.setenv("SLURM_CPUS_PER_TASK", "4")
    assert runtime_mod._scheduler_memory_bytes() == 4 * 2048 * 1024**2
    assert runtime_mod.parse_memory_limit("auto") == int(4 * 2048 * 1024**2 * 0.8)

    # 4. PBS_RESC_MEM (bytes or suffixed)
    monkeypatch.delenv("SLURM_MEM_PER_CPU")
    monkeypatch.delenv("SLURM_CPUS_PER_TASK")
    monkeypatch.setenv("PBS_RESC_MEM", str(2 * 1024**3))
    assert runtime_mod._scheduler_memory_bytes() == 2 * 1024**3
    assert runtime_mod.parse_memory_limit("auto") == int(2 * 1024**3 * 0.8)

    monkeypatch.setenv("PBS_RESC_MEM", "3gb")
    assert runtime_mod._scheduler_memory_bytes() == 3 * 1000**3

    # 5. Tiny scheduler cap is strictly honored (R01: hard cap precedes 512 MiB floor)
    monkeypatch.setenv("PBS_RESC_MEM", "256m")
    assert runtime_mod.parse_memory_limit("auto") == int(256 * 1024**2 * 0.8)


def test_runtime_resolve_thread_count_and_configure_threads(monkeypatch: pytest.MonkeyPatch) -> None:
    _clear_hpc_env(monkeypatch)
    monkeypatch.setattr(runtime_mod.os, "cpu_count", lambda: 64)
    if hasattr(runtime_mod.os, "sched_getaffinity"):
        monkeypatch.setattr(runtime_mod.os, "sched_getaffinity", lambda pid: set(range(64)))

    # Explicit RAYON_NUM_THREADS always defers to Rayon (returns None)
    monkeypatch.setenv("RAYON_NUM_THREADS", "6")
    monkeypatch.setenv("SLURM_CPUS_PER_TASK", "12")
    assert runtime_mod.resolve_thread_count() is None

    # SLURM_CPUS_PER_TASK takes precedence over PBS_NP / NCPUS
    monkeypatch.delenv("RAYON_NUM_THREADS")
    monkeypatch.setenv("PBS_NP", "8")
    assert runtime_mod.resolve_thread_count() == 12

    monkeypatch.delenv("SLURM_CPUS_PER_TASK")
    assert runtime_mod.resolve_thread_count() == 8

    monkeypatch.delenv("PBS_NP")
    monkeypatch.setenv("NCPUS", "4")
    assert runtime_mod.resolve_thread_count() == 4

    # Affinity smaller than os.cpu_count() is detected when no scheduler vars set
    monkeypatch.delenv("NCPUS")
    if hasattr(runtime_mod.os, "sched_getaffinity"):
        monkeypatch.setattr(runtime_mod.os, "cpu_count", lambda: 16)
        monkeypatch.setattr(runtime_mod.os, "sched_getaffinity", lambda pid: {0, 1, 2})
        assert runtime_mod.resolve_thread_count() == 3
        monkeypatch.setattr(runtime_mod.os, "sched_getaffinity", lambda pid: set(range(16)))
        assert runtime_mod.resolve_thread_count() is None

    # Rust configure_threads is safe, idempotent, and rejects 0
    with pytest.raises(ValueError, match=">= 1"):
        _core.configure_threads(0)
    res = _core.configure_threads(2)
    assert isinstance(res, bool)


def test_scheduler_quota_edge_cases_and_custom_compat_hash(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _clear_hpc_env(monkeypatch)
    monkeypatch.setattr(runtime_mod.os, "cpu_count", lambda: 64)
    if hasattr(runtime_mod.os, "sched_getaffinity"):
        monkeypatch.setattr(runtime_mod.os, "sched_getaffinity", lambda pid: set(range(64)))
    # NCPUS takes precedence over multi-node total PBS_NP
    monkeypatch.setenv("PBS_NP", "64")
    monkeypatch.setenv("NCPUS", "4")
    assert runtime_mod.resolve_thread_count() == 4

    # SLURM_MEM_PER_NODE=0 ("all memory") does not fall back to SLURM_MEM_PER_CPU
    _clear_hpc_env(monkeypatch)
    monkeypatch.setenv("SLURM_MEM_PER_NODE", "0")
    monkeypatch.setenv("SLURM_MEM_PER_CPU", "1024")
    assert runtime_mod._scheduler_memory_bytes() is None

    # Multi-task-per-node SLURM_MEM_PER_CPU without SLURM_CPUS_PER_TASK does not multiply by SLURM_CPUS_ON_NODE
    _clear_hpc_env(monkeypatch)
    monkeypatch.setenv("SLURM_MEM_PER_CPU", "2048")
    monkeypatch.setenv("SLURM_CPUS_ON_NODE", "16")
    monkeypatch.setenv("SLURM_NTASKS_PER_NODE", "16")
    assert runtime_mod._scheduler_memory_bytes() == 2048 * 1024**2

    # srun SLURM_PROCID / SLURM_NTASKS auto-sharding
    _clear_hpc_env(monkeypatch)
    monkeypatch.setenv("SLURM_PROCID", "2")
    monkeypatch.setenv("SLURM_NTASKS", "8")
    assert parse_shard("auto") == ShardSpec(2, 8)

    # Custom CompatProfile differences produce distinct config hashes
    da = _make_test_grid(n_lat=4, n_lon=4, seed=1005)
    c1 = mx.CompatProfile(name="custom", strict_inequality=True)
    c2 = mx.CompatProfile(name="custom", strict_inequality=False)
    with mx.detect(da, event="high", compat=c1, out=tmp_path / "cp1.parquet", shard="0/2") as r1:
        p1 = r1.out_path
    with mx.detect(da, event="high", compat=c2, out=tmp_path / "cp2.parquet", shard="1/2") as r2:
        p2 = r2.out_path
    with pytest.raises(ValueError, match="config hash mismatch"):
        merge_shards([p1, p2], tmp_path / "cp_merged.parquet")
