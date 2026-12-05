"""Host runtime environment detection: memory budgets, filesystem probing, and spool root selection."""

from __future__ import annotations

import math
import os
import re
import shutil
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


def parse_memory_limit(memory_limit: str | int | float) -> int:
    """Parse a memory budget (``'auto'``, ``'4GB'``, ``'512MB'``, or integer bytes).

    ``'auto'`` uses 80% of currently available RAM (cgroup-aware on Linux),
    floored at 512 MiB so tiny containers still make progress. On non-Linux
    hosts without ``/proc/meminfo`` it falls back to 80% of total physical
    RAM (4 GiB when total RAM cannot be queried).
    """
    if isinstance(memory_limit, str) and memory_limit.strip().lower() == "auto":
        return _auto_memory_bytes()
    if isinstance(memory_limit, (int, float)):
        val = int(memory_limit)
        if val <= 0:
            raise ValueError("memory_limit must be positive")
        return val
    m = _MEM_RE.match(str(memory_limit))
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


def _auto_memory_bytes() -> int:
    available: int | None = None
    try:
        with open("/proc/meminfo", encoding="ascii") as fh:
            for line in fh:
                if line.startswith("MemAvailable:"):
                    available = int(line.split()[1]) * 1024
                    break
    except OSError:
        pass
    if available is None:
        if hasattr(os, "sysconf") and "SC_PHYS_PAGES" in os.sysconf_names and "SC_PAGE_SIZE" in os.sysconf_names:
            try:
                available = os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
            except (OSError, ValueError):
                available = None
    if available is None:
        available = 4 * 1024**3
    for limit_path in ("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory/memory.limit_in_bytes"):
        try:
            raw = Path(limit_path).read_text(encoding="ascii").strip()
            if raw != "max":
                cap = int(raw)
                if 0 < cap < available:
                    available = cap
        except (OSError, ValueError):
            continue
    return max(int(available * 0.8), 512 * 1024**2)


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
    """Choose the fastest spool directory with sufficient space, preferring local temp over network mounts."""
    if spool_dir is not None:
        p = Path(spool_dir)
        is_net, fs = is_network_filesystem(p)
        return p, is_net, fs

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
