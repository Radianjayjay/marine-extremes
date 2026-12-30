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
from typing import Any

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
    try:
        num = float(m.group(1))
    except ValueError:
        return None
    if not math.isfinite(num):
        return None
    unit = (m.group(2) or default_unit).lower()
    mult = _MEM_UNITS.get(unit)
    if mult is None:
        return None
    try:
        val = int(num * mult)
    except OverflowError:
        return None
    return val if val > 0 else None


def _is_zero_mem_sentinel(raw: str) -> bool:
    """Return True for Slurm unlimited-memory zero sentinels like '0', '0M', '0MB', '0G'."""
    m = _MEM_RE.match(raw.strip())
    if not m:
        return False
    try:
        num = float(m.group(1))
    except ValueError:
        return False
    unit = (m.group(2) or "m").lower()
    return math.isfinite(num) and num == 0.0 and unit in _MEM_UNITS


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
    if raw_slurm_node and _is_zero_mem_sentinel(raw_slurm_node):
        # Slurm sets SLURM_MEM_PER_NODE=0 (or 0M/0MB) to mean "all memory on node"; do not fall back to SLURM_MEM_PER_CPU.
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
    local_tasks = _local_tasks_per_node()

    quota = _parse_leading_positive_int(os.environ.get("SLURM_CPUS_PER_TASK"))
    if quota is None:
        node = (_parse_leading_positive_int(os.environ.get("SLURM_CPUS_ON_NODE"))
                or _parse_leading_positive_int(os.environ.get("NCPUS")))
        if node is None:
            job = _parse_leading_positive_int(os.environ.get("PBS_NP"))
            if job:
                node = job // (_parse_leading_positive_int(os.environ.get("PBS_NUM_NODES")) or 1)
            elif local_tasks > 1:
                node = total or None
        if node is not None:
            quota = max(1, node // local_tasks)
    if quota is not None:
        return min(quota, cap) if cap else quota

    if aff is not None and (not total or aff < total):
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
    try:
        num = float(m.group(1))
    except ValueError as exc:
        raise ValueError(f"Invalid memory_limit specification: {memory_limit!r}") from exc
    if not math.isfinite(num):
        raise ValueError("memory_limit must be finite")
    unit = (m.group(2) or "").lower()
    if unit not in _MEM_UNITS:
        raise ValueError(f"Unsupported memory unit '{unit}' in {memory_limit!r}")
    try:
        out = int(num * _MEM_UNITS[unit])
    except OverflowError as exc:
        raise ValueError("memory_limit must be finite") from exc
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


def _read_cgroup_int(path: Path) -> int | None:
    try:
        raw = path.read_text(encoding="ascii").strip()
    except OSError:
        return None
    if not raw or raw == "max":
        return None
    try:
        val = int(raw)
    except ValueError:
        return None
    # Ignore kernel "unlimited" sentinels such as 9223372036854771712.
    return val if 0 < val < (1 << 60) else None


def _cgroup_memory_dirs(*, proc_cgroup: Path = Path("/proc/self/cgroup")) -> list[tuple[Path, str, str]]:
    """Return candidate (cgroup_dir, limit_filename, current_filename) pairs from leaf to root."""
    entries: list[tuple[Path, str, str]] = []
    seen: set[tuple[Path, str]] = set()

    def _add_hierarchy(root: Path, rel: str, limit_name: str, usage_name: str) -> None:
        parts = [p for p in rel.strip("/").split("/") if p]
        for depth in range(len(parts), -1, -1):
            d = root.joinpath(*parts[:depth]) if depth else root
            key = (d, limit_name)
            if key not in seen:
                seen.add(key)
                entries.append((d, limit_name, usage_name))

    try:
        lines = proc_cgroup.read_text(encoding="ascii").splitlines()
    except OSError:
        lines = []
    for line in lines:
        fields = line.split(":", 2)
        if len(fields) != 3:
            continue
        _, controllers, rel = fields
        if controllers == "":
            _add_hierarchy(Path("/sys/fs/cgroup"), rel, "memory.max", "memory.current")
        else:
            ctrl_set = {c.strip() for c in controllers.split(",")}
            if "memory" in ctrl_set:
                _add_hierarchy(Path("/sys/fs/cgroup/memory"), rel, "memory.limit_in_bytes", "memory.usage_in_bytes")

    # Always include root fallbacks so minimal container layouts & unit tests remain covered.
    _add_hierarchy(Path("/sys/fs/cgroup"), "", "memory.max", "memory.current")
    _add_hierarchy(Path("/sys/fs/cgroup/memory"), "", "memory.limit_in_bytes", "memory.usage_in_bytes")
    return entries


def _read_cgroup_anon_bytes(d: Path, *, is_v2: bool, current: int | None = None) -> int | None:
    """Read non-reclaimable memory, including tmpfs/shmem, from cgroup memory.stat."""
    stat_path = d / "memory.stat"
    try:
        lines = stat_path.read_text(encoding="ascii").splitlines()
    except OSError:
        return None
    stats: dict[str, int] = {}
    for line in lines:
        parts = line.split()
        if len(parts) == 2 and parts[1].isdigit():
            stats[parts[0]] = int(parts[1])
    if is_v2:
        if "anon" not in stats:
            return None
        non_reclaimable = stats["anon"] + stats.get("shmem", 0)
        if current is not None and {"inactive_file", "active_file"} <= stats.keys():
            non_reclaimable = max(non_reclaimable, current - stats["inactive_file"] - stats["active_file"])
        return max(0, min(non_reclaimable, current)) if current is not None else non_reclaimable
    # v1 cache includes shmem, so count it with RSS rather than as reclaimable cache.
    for rss in ("total_rss", "rss"):
        if rss in stats:
            shmem = stats.get("total_shmem" if rss == "total_rss" else "shmem", stats.get("shmem", 0))
            return stats[rss] + shmem
    return None


def _cgroup_memory_limits() -> tuple[int | None, int | None]:
    """Return (hard_cap_bytes, remaining_avail_bytes) across this process's cgroup hierarchy."""
    caps: list[int] = []
    avails: list[int] = []
    for d, limit_name, usage_name in _cgroup_memory_dirs():
        cap = _read_cgroup_int(d / limit_name)
        if cap is None:
            continue
        caps.append(cap)
        # Prefer non-reclaimable memory so page cache does not collapse memory_limit='auto'.
        current = _read_cgroup_int(d / usage_name)
        usage = _read_cgroup_anon_bytes(d, is_v2=(usage_name == "memory.current"), current=current)
        if usage is None:
            usage = current
        if usage is not None:
            avails.append(max(1, cap - usage))
    return (min(caps) if caps else None), (min(avails) if avails else None)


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


def _memory_limits() -> tuple[int, int | None, int | None, int | None]:
    host_available = _available_memory_bytes()
    cgroup_cap, cgroup_avail = _cgroup_memory_limits()
    available = min(host_available, cgroup_avail) if cgroup_avail is not None else host_available
    scheduler_cap = _scheduler_memory_bytes()
    caps = [cap for cap in (cgroup_cap, scheduler_cap) if cap is not None]
    hard_cap = min(caps) if caps else None
    return available, hard_cap, scheduler_cap, cgroup_cap


def probe_host_resources() -> dict[str, int | None]:
    available, hard_cap, scheduler_cap, cgroup_cap = _memory_limits()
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
    available, hard_cap, _, _ = _memory_limits()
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


def _lock_spool_handle(fh: Any, *, blocking: bool) -> None:
    """Exclusively lock an open spool lockfile without changing the process file table."""
    if os.name == "nt":
        import msvcrt

        fh.seek(0)
        msvcrt.locking(fh.fileno(), msvcrt.LK_LOCK if blocking else msvcrt.LK_NBLCK, 1)
    else:
        import fcntl

        fcntl.flock(fh.fileno(), fcntl.LOCK_EX | (0 if blocking else fcntl.LOCK_NB))


def _acquire_spool_lock(path: Path) -> Any:
    fh = path.open("a+b")
    try:
        fh.seek(0, os.SEEK_END)
        if fh.tell() == 0:
            fh.write(b"\0")
            fh.flush()
        _lock_spool_handle(fh, blocking=True)
        return fh
    except BaseException:
        fh.close()
        raise


def _spool_lock_held(path: Path) -> bool:
    try:
        with path.open("r+b") as fh:
            _lock_spool_handle(fh, blocking=False)
    except FileNotFoundError:
        return False
    except OSError:
        # A held lock (or an OS that cannot probe it) must never permit deletion.
        return True
    return False


def _tree_is_stale(path: Path, cutoff: float) -> bool:
    """Stop on the first recent entry. Propagate scan errors so callers keep the tree."""
    with os.scandir(path) as entries:
        for entry in entries:
            if entry.stat(follow_symlinks=False).st_mtime >= cutoff:
                return False
            if entry.is_dir(follow_symlinks=False) and not _tree_is_stale(Path(entry.path), cutoff):
                return False
    return True


def sweep_stale_spools(spool_root: Path, *, max_age_seconds: float = 86400.0) -> int:
    """Best-effort cleanup of abandoned temporary .mx_spool_* directories older than max_age_seconds."""
    import shutil
    import time

    removed = 0
    now = time.time()
    try:
        entries = list(spool_root.iterdir())
    except OSError:
        return 0
    for entry in entries:
        if not entry.name.startswith(".mx_spool_") or entry.is_symlink() or not entry.is_dir():
            continue
        # Never touch persistent cache_dir entries containing a manifest.
        if (entry / "manifest.json").exists():
            continue
        try:
            st = entry.stat()
            if (now - st.st_mtime) < max_age_seconds or _spool_lock_held(entry / ".mx.lock"):
                continue
            if not _tree_is_stale(entry, now - max_age_seconds):
                continue
            shutil.rmtree(entry, ignore_errors=True)
            if not entry.exists():
                removed += 1
        except OSError:
            continue
    return removed


def resolve_spool_root(
    spool_dir: str | Path | None,
    out_path: Path | None,
    expected_bytes: int,
) -> tuple[Path, bool, str | None]:
    selected = _select_spool_root(spool_dir, out_path, expected_bytes)
    if spool_dir is not None:
        sweep_stale_spools(selected[0])
    return selected


def _select_spool_root(spool_dir, out_path, expected_bytes):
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
        if tempfile.tempdir is not None:
            tmp = Path(tempfile.gettempdir())
        else:
            # Avoid gettempdir's write probe and its last-resort current directory.
            candidates = map(Path, tempfile._candidate_tempdir_list()[:-1])
            tmp = next((p.absolute() for p in candidates if p.is_dir() and os.access(p, os.W_OK)), None)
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
