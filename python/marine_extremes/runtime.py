"""Host runtime environment detection: memory budgets, filesystem probing, and spool root selection."""

from __future__ import annotations

import ast
import math
import multiprocessing as mp
import os
import re
import shutil
import sys
import tempfile
from pathlib import Path

_MEM_RE = re.compile(r"^\s*(\d+(?:\.\d+)?)\s*([kmgt]?i?b?)?\s*$", re.IGNORECASE)
_MEM_UNITS = {
    "": 1,
    "b": 1,
    "k": 1024,
    "kb": 1000,
    "kib": 1024,
    "m": 1024**2,
    "mb": 1000**2,
    "mib": 1024**2,
    "g": 1024**3,
    "gb": 1000**3,
    "gib": 1024**3,
    "t": 1024**4,
    "tb": 1000**4,
    "tib": 1024**4,
}

_NETWORK_FS_TYPES: frozenset[str] = frozenset({
    "nfs", "nfs4", "lustre", "gpfs", "cifs", "smb3", "smbfs",
    "fuse.sshfs", "ceph", "glusterfs", "beegfs", "panfs", "wekafs", "afs", "ocfs2",
})

_FALLOCATE_SAFE_FS: frozenset[str] = frozenset({"ext4", "xfs", "btrfs", "tmpfs", "f2fs"})

_SCHEDULER_SCRATCH_VARS: tuple[str, ...] = (
    "SLURM_TMPDIR",
    "PBS_JOBFS",
    "JOBFS",
    "LOCAL_SCRATCH",
    "LSCRATCH",
)


def _parse_scheduler_mem(raw: str | None, *, default_unit: str) -> int | None:
    """Parse a scheduler memory limit string (Slurm/PBS) into bytes, or None if unset/invalid."""
    if not raw:
        return None
    s = raw.strip()
    if not s:
        return None
    m = _MEM_RE.match(s)
    if not m:
        return None
    num = float(m.group(1))
    unit = (m.group(2) or default_unit).lower()
    mult = _MEM_UNITS.get(unit)
    if mult is None:
        return None
    val = int(num * mult)
    return val if val > 0 else None


def _parse_leading_positive_int(raw: str | None) -> int | None:
    if not raw:
        return None
    m = re.match(r"^\s*(\d+)", raw)
    if not m:
        return None
    val = int(m.group(1))
    return val if val > 0 else None


def _parse_slurm_tasks_per_node(raw: str | None) -> int | None:
    """Parse Slurm SLURM_TASKS_PER_NODE (e.g. '4(x2)', '1(x2),4') for this node (via SLURM_NODEID) or max."""
    if not raw:
        return None
    counts: list[tuple[int, int]] = []
    for seg in raw.split(","):
        m = re.match(r"^\s*(\d+)(?:\s*\(\s*x\s*(\d+)\s*\))?\s*$", seg, re.IGNORECASE)
        if not m:
            return _parse_leading_positive_int(raw)
        n = int(m.group(1))
        rep = int(m.group(2)) if m.group(2) else 1
        if n <= 0 or rep <= 0:
            return None
        counts.append((n, rep))
    if not counts:
        return None
    node_id_raw = os.environ.get("SLURM_NODEID", "").strip()
    if node_id_raw:
        try:
            node_id = int(node_id_raw)
        except ValueError:
            node_id = -1
        if node_id >= 0:
            cursor = 0
            for n, rep in counts:
                if node_id < cursor + rep:
                    return n
                cursor += rep
    return max(n for n, _ in counts)


def _local_tasks_per_node() -> int:
    """Return the per-node local task count for shared-node MPI/srun allocations (default 1)."""
    for var in (
        "OMPI_COMM_WORLD_LOCAL_SIZE",
        "PMI_LOCAL_SIZE",
        "SLURM_NTASKS_PER_NODE",
    ):
        val = _parse_leading_positive_int(os.environ.get(var))
        if val is not None:
            return val
    slurm_tasks = _parse_slurm_tasks_per_node(os.environ.get("SLURM_TASKS_PER_NODE"))
    return slurm_tasks if slurm_tasks is not None else 1


def _scheduler_memory_bytes() -> int | None:
    """Return the active Slurm/PBS memory allocation limit in bytes, or None if unset."""
    limits: list[int] = []
    local_tasks = _local_tasks_per_node()

    raw_slurm_node = os.environ.get("SLURM_MEM_PER_NODE", "").strip()
    if raw_slurm_node == "0":
        # Slurm sets SLURM_MEM_PER_NODE=0 to mean "all memory on node"; do not fall back to SLURM_MEM_PER_CPU.
        pass
    else:
        slurm_node = _parse_scheduler_mem(raw_slurm_node, default_unit="m")
        if slurm_node is not None:
            limits.append(max(1, slurm_node // local_tasks))
        else:
            slurm_cpu = _parse_scheduler_mem(os.environ.get("SLURM_MEM_PER_CPU"), default_unit="m")
            if slurm_cpu is not None:
                cpus = _parse_leading_positive_int(os.environ.get("SLURM_CPUS_PER_TASK"))
                if cpus is None:
                    multi_task = local_tasks > 1 or (
                        (_parse_leading_positive_int(os.environ.get("SLURM_STEP_NUM_TASKS")) or 0) > 1
                    )
                    cpus = (
                        1
                        if multi_task
                        else (_parse_leading_positive_int(os.environ.get("SLURM_CPUS_ON_NODE")) or 1)
                    )
                limits.append(slurm_cpu * cpus)

    pbs_mem = _parse_scheduler_mem(os.environ.get("PBS_RESC_MEM"), default_unit="")
    if pbs_mem is not None:
        limits.append(max(1, pbs_mem // local_tasks))

    return min(limits) if limits else None


_THREADS_CONFIGURED: bool = False
_CONFIGURED_THREADS: int | None = None


def resolve_thread_count() -> int | None:
    """Return an explicit scheduler/affinity CPU quota cap, or None to defer to Rayon defaults.

    If ``RAYON_NUM_THREADS`` is set, returns ``None`` so Rayon honors the user's setting.
    """
    if os.environ.get("RAYON_NUM_THREADS", "").strip():
        return None
    return _cpu_quota()


def _cpu_quota() -> int | None:
    aff: int | None = None
    if hasattr(os, "sched_getaffinity"):
        try:
            a = len(os.sched_getaffinity(0))
            if a > 0:
                aff = a
        except OSError:
            aff = None
    total = os.cpu_count() or 0
    cap = aff if aff is not None else (total if total > 0 else None)
    # Prefer per-node/per-chunk NCPUS over total-job PBS_NP on multi-node PBS allocations.
    for var in ("SLURM_CPUS_PER_TASK", "NCPUS", "PBS_NP"):
        val = _parse_leading_positive_int(os.environ.get(var))
        if val is not None:
            return min(val, cap) if cap is not None else val
    if aff is not None and 0 < aff < total:
        return aff
    return None


def pool_cpu_count() -> int:
    """Spawn imports the caller again. Only use pools from a guarded entry point."""
    cpus = _cpu_quota() or os.cpu_count() or 1
    if cpus < 2 or mp.current_process().name != "MainProcess":
        return 1
    main = sys.modules["__main__"]
    if getattr(getattr(main, "__spec__", None), "name", "").endswith(".__main__"):
        return cpus  # multiprocessing skips package entry points
    path = getattr(main, "__file__", None)
    if not path:
        return 1
    frame = sys._getframe()
    while frame and (frame.f_globals is not vars(main) or frame.f_code.co_name != "<module>"):
        frame = frame.f_back
    if frame is None:
        return 1
    try:
        body = ast.parse(Path(path).read_bytes()).body
    except (OSError, SyntaxError, ValueError):
        return 1
    for stmt in body:
        if isinstance(stmt, ast.If) and stmt.body[0].lineno <= frame.f_lineno <= stmt.body[-1].end_lineno:
            if ast.unparse(stmt.test) in ("__name__ == '__main__'", "'__main__' == __name__"):
                return cpus
    return 1


def configure_runtime_threads() -> int | None:
    """Lazily cap Rayon's global thread pool to scheduler/affinity CPU quota (safe & idempotent)."""
    global _THREADS_CONFIGURED, _CONFIGURED_THREADS
    if _THREADS_CONFIGURED:
        return _CONFIGURED_THREADS
    n = resolve_thread_count()
    if n is not None and n > 0:
        from marine_extremes import _core

        _core.configure_threads(n)
    _CONFIGURED_THREADS = n
    _THREADS_CONFIGURED = True
    return n


def parse_memory_limit(memory_limit: str | int | float) -> int:
    """Parse a memory budget (``'auto'``, ``'4GB'``, ``'512MB'``, or integer bytes).

    ``'auto'`` scales from available host RAM, but an authoritative cgroup or
    Slurm/PBS hard cap is always respected first and is never exceeded.
    """
    if isinstance(memory_limit, str) and memory_limit.strip().lower() == "auto":
        return _auto_memory_bytes()
    if isinstance(memory_limit, bool):
        raise ValueError("memory_limit must be a positive number of bytes or a size string")
    if isinstance(memory_limit, (int, float)):
        if not math.isfinite(float(memory_limit)):
            raise ValueError("memory_limit must be finite")
        val = int(memory_limit)
        if val <= 0:
            raise ValueError("memory_limit must be positive")
        return val
    if not isinstance(memory_limit, str):
        raise ValueError(f"Invalid memory_limit specification: {memory_limit!r}")
    m = _MEM_RE.match(memory_limit)
    if not m:
        raise ValueError(f"Invalid memory_limit specification: {memory_limit!r}")
    num = float(m.group(1))
    unit = (m.group(2) or "").lower()
    if unit not in _MEM_UNITS:
        raise ValueError(f"Unsupported memory unit '{unit}' in {memory_limit!r}")
    out = int(num * _MEM_UNITS[unit])
    if out <= 0:
        raise ValueError("memory_limit must be positive")
    return out


def _available_memory_bytes() -> int:
    available: int | None = None
    try:
        with open("/proc/meminfo", encoding="ascii") as fh:
            for line in fh:
                if line.startswith("MemAvailable:"):
                    available = int(line.split()[1]) * 1024
                    break
    except (OSError, ValueError):
        pass
    if available is None:
        if hasattr(os, "sysconf") and "SC_PHYS_PAGES" in os.sysconf_names and "SC_PAGE_SIZE" in os.sysconf_names:
            try:
                available = os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
            except (OSError, ValueError):
                available = None
    if available is None or available <= 0:
        available = 4 * 1024**3
    return int(available)


def _cgroup_memory_cap_bytes() -> int | None:
    caps: list[int] = []
    for limit_path in ("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory/memory.limit_in_bytes"):
        try:
            raw = Path(limit_path).read_text(encoding="ascii").strip()
        except OSError:
            continue
        if not raw or raw == "max":
            continue
        try:
            cap = int(raw)
        except ValueError:
            continue
        # Ignore kernel "unlimited" sentinels such as 9223372036854771712.
        if 0 < cap < (1 << 60):
            caps.append(cap)
    return min(caps) if caps else None


def _nofile_limits() -> tuple[int | None, int | None]:
    try:
        import resource

        soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    except Exception:
        return None, None
    soft_val = int(soft) if soft is not None and soft >= 0 else None
    hard_val = int(hard) if hard is not None and hard >= 0 else None
    return soft_val, hard_val


def _compute_auto_memory_budget(available: int, hard_cap: int | None) -> int:
    if hard_cap is not None:
        effective = min(available, hard_cap)
        return max(1, min(hard_cap, int(effective * 0.8)))
    # Preserve the historical unconstrained floor; no external hard cap applies.
    return max(int(available * 0.8), 512 * 1024**2)


def probe_host_resources() -> dict[str, int | None]:
    """Probe host memory, authoritative hard caps, auto memory budget, CPU and NOFILE limits."""
    available = _available_memory_bytes()
    cgroup_cap = _cgroup_memory_cap_bytes()
    scheduler_cap = _scheduler_memory_bytes()
    caps = [cap for cap in (cgroup_cap, scheduler_cap) if cap is not None]
    hard_cap = min(caps) if caps else None
    soft, hard = _nofile_limits()
    return {
        "avail_bytes": available,
        "hard_cap_bytes": hard_cap,
        "scheduler_cap_bytes": scheduler_cap,
        "cgroup_cap_bytes": cgroup_cap,
        "auto_budget_bytes": _compute_auto_memory_budget(available, hard_cap),
        "cpu_quota": _cpu_quota(),
        "nofile_soft": soft,
        "nofile_hard": hard,
    }


def _auto_memory_bytes() -> int:
    available = _available_memory_bytes()
    cgroup_cap = _cgroup_memory_cap_bytes()
    scheduler_cap = _scheduler_memory_bytes()
    caps = [cap for cap in (cgroup_cap, scheduler_cap) if cap is not None]
    hard_cap = min(caps) if caps else None
    return _compute_auto_memory_budget(available, hard_cap)


def _max_open_spool_handles() -> int:
    try:
        import resource

        soft, _ = resource.getrlimit(resource.RLIMIT_NOFILE)
        if soft > 0:
            return max(16, min(512, int(soft) // 2))
    except Exception:
        pass
    return 256


def _unescape_proc_mount_path(raw: str) -> str:
    return (
        raw.replace("\\040", " ")
        .replace("\\011", "\t")
        .replace("\\012", "\n")
        .replace("\\134", "\\")
    )


def filesystem_type_for_path(path: Path, *, mounts_file: Path = Path("/proc/mounts")) -> str | None:
    """Return the Linux mount filesystem type for ``path`` via ``/proc/mounts``, or ``None`` if unavailable."""
    if not mounts_file.is_file():
        return None
    probe = path
    while not probe.exists() and probe != probe.parent:
        probe = probe.parent
    try:
        resolved = str(probe.resolve())
    except OSError:
        resolved = str(probe)
    best_len = -1
    best_fs: str | None = None
    try:
        with open(mounts_file, encoding="utf-8", errors="replace") as fh:
            for line in fh:
                parts = line.split()
                if len(parts) < 3:
                    continue
                mp = _unescape_proc_mount_path(parts[1])
                if resolved == mp or (mp == "/" and resolved.startswith("/")) or resolved.startswith(mp.rstrip("/") + "/"):
                    # Later entries at the same mountpoint overmount earlier ones (e.g. autofs -> nfs4).
                    if len(mp) >= best_len:
                        best_len = len(mp)
                        best_fs = parts[2].lower()
    except OSError:
        return None
    return best_fs


def is_network_filesystem(path: Path) -> tuple[bool, str | None]:
    """Return ``(is_network, fs_type)`` for ``path`` (best-effort; returns ``(False, None)`` outside Linux)."""
    fs = filesystem_type_for_path(path)
    return (fs in _NETWORK_FS_TYPES if fs is not None else False), fs


def check_spool_disk_space(spool_root: Path, expected_bytes: int) -> tuple[bool, int, int]:
    """Return ``(ok, required_bytes, free_bytes)`` checking ``free >= 1.15 * expected_bytes``."""
    probe = spool_root
    while not probe.exists() and probe != probe.parent:
        probe = probe.parent
    free_bytes = int(shutil.disk_usage(probe).free)
    required_bytes = int(math.ceil(expected_bytes * 1.15))
    return free_bytes >= required_bytes, required_bytes, free_bytes


def _safe_spool_space_ok(root: Path, expected_bytes: int) -> bool:
    try:
        probe = root
        while not probe.exists() and probe != probe.parent:
            probe = probe.parent
        if not os.access(probe, os.W_OK):
            return False
        ok, _, _ = check_spool_disk_space(root, expected_bytes)
        return ok
    except OSError:
        return False


def resolve_spool_root(
    spool_dir: str | Path | None,
    out_path: Path | None,
    expected_bytes: int,
) -> tuple[Path, bool, str | None]:
    """Choose the fastest spool directory with sufficient space, preferring HPC local scratch then local temp."""
    if spool_dir is not None:
        p = Path(spool_dir)
        is_net, fs = is_network_filesystem(p)
        return p, is_net, fs

    for env_var in _SCHEDULER_SCRATCH_VARS:
        raw = os.environ.get(env_var, "").strip()
        if not raw:
            continue
        cand = Path(raw)
        try:
            if not cand.is_dir() or not os.access(cand, os.W_OK):
                continue
        except OSError:
            continue
        cand_net, cand_fs = is_network_filesystem(cand)
        if cand_net:
            continue
        if _safe_spool_space_ok(cand, expected_bytes):
            return cand, False, cand_fs

    tmp: Path | None
    try:
        tmp = Path(tempfile.gettempdir())
    except OSError:
        tmp = None

    if tmp is not None:
        tmp_ok = _safe_spool_space_ok(tmp, expected_bytes)
        tmp_net, tmp_fs = is_network_filesystem(tmp)
        if tmp_ok and not tmp_net:
            return tmp, False, tmp_fs
    else:
        tmp_ok, tmp_net, tmp_fs = False, False, None

    if out_path is not None:
        op = Path(out_path).parent
        op_ok = _safe_spool_space_ok(op, expected_bytes)
        op_net, op_fs = is_network_filesystem(op)
        if op_ok and (not op_net or not tmp_ok):
            return op, op_net, op_fs
        if tmp is None:
            return op, op_net, op_fs

    if tmp is None:
        raise FileNotFoundError("No usable temporary directory found for spool_dir.")
    return tmp, tmp_net, tmp_fs
