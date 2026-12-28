"""I/O worker limits: thread environment, reader allowances and pool sizing."""

from __future__ import annotations

import os
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from marine_extremes import runtime

_IO_WORKER_THREAD_ENV = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "RAYON_NUM_THREADS")
_SPAWN_ENV_LOCK = threading.Lock()
_SPAWN_ENV_REFCOUNT = 0
_SPAWN_ENV_SAVED: dict[str, str | None] = {}

def _init_io_worker() -> None:
    for name in _IO_WORKER_THREAD_ENV:
        os.environ[name] = "1"

@contextmanager
def _single_thread_spawn_env() -> Iterator[None]:
    """Pin BLAS/OpenMP/Rayon thread envs safely across threads while spawning I/O workers."""
    global _SPAWN_ENV_REFCOUNT
    with _SPAWN_ENV_LOCK:
        if _SPAWN_ENV_REFCOUNT == 0:
            _SPAWN_ENV_SAVED.clear()
            for name in _IO_WORKER_THREAD_ENV:
                _SPAWN_ENV_SAVED[name] = os.environ.get(name)
                os.environ[name] = "1"
        _SPAWN_ENV_REFCOUNT += 1
    try:
        yield
    finally:
        with _SPAWN_ENV_LOCK:
            _SPAWN_ENV_REFCOUNT -= 1
            if _SPAWN_ENV_REFCOUNT == 0:
                for name, value in _SPAWN_ENV_SAVED.items():
                    if value is None:
                        os.environ.pop(name, None)
                    else:
                        os.environ[name] = value
                _SPAWN_ENV_SAVED.clear()

_WORKER_BYTES = 256 * 1024**2

def _reader_allowance(resources: dict, budget: int | None = None) -> int:
    # Available memory already excludes resident pages. Total caps include the parent.
    available = resources["avail_bytes"]
    caps = [n for n in (resources.get("hard_cap_bytes"), budget) if n is not None]
    if not caps:
        return available
    try:
        resident = int(Path("/proc/self/statm").read_text().split()[1]) * os.sysconf("SC_PAGE_SIZE")
    except (OSError, ValueError, IndexError, AttributeError):
        resident = _WORKER_BYTES
    return max(0, min(available, min(caps) - max(resident, _WORKER_BYTES)))

def _pool_limit(path: Path, resources: dict, *, allowance: int | None = None) -> tuple[int, bool, str]:
    cpus = runtime.pool_cpu_count()
    soft = resources.get("nofile_soft")
    # Reserve handles for input, output, and the executor's control pipes.
    fd_cap = max(1, (soft - 16) // 4) if soft and soft > 0 else 8
    network, _ = runtime.is_network_filesystem(path)
    memory = _reader_allowance(resources) if allowance is None else allowance
    ram_cap = max(1, memory // _WORKER_BYTES)
    limit = min(cpus, fd_cap, ram_cap, 4 if network else 8)
    location = "network" if network else "local"
    reason = f"{location} input, CPU/spawn cap {cpus}, FD cap {fd_cap}, RAM cap {ram_cap}"
    if cpus == 1:
        reason += " (single CPU or unguarded entry point)"
    return limit, network, reason
