"""Walltime, peak memory (VmHWM / ru_maxrss), and JSON capture helpers."""

from __future__ import annotations

import json
import resource
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any


def peak_rss_gb() -> float:
    """Peak resident set size for this process in GiB (Linux VmHWM when available)."""
    try:
        for line in Path("/proc/self/status").read_text().splitlines():
            if line.startswith("VmHWM:"):
                return int(line.split()[1]) / 1024**2
    except OSError:
        pass
    maxrss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return maxrss / 1024**3 if sys.platform == "darwin" else maxrss / 1024**2


@contextmanager
def timer():
    """Yield a mutable dict populated with ``seconds`` on exit."""
    stats: dict[str, Any] = {}
    t0 = time.perf_counter()
    try:
        yield stats
    finally:
        stats["seconds"] = time.perf_counter() - t0


def measure(fn, *args, **kwargs) -> tuple[Any, float]:
    """Call ``fn`` and return ``(result, elapsed_seconds)``."""
    t0 = time.perf_counter()
    result = fn(*args, **kwargs)
    return result, time.perf_counter() - t0


def emit_json(payload: dict[str, Any], *, path: Path | None = None, indent: int = 2) -> str:
    """Serialize ``payload`` to JSON and optionally write it to ``path``."""
    text = json.dumps(payload, indent=indent, sort_keys=False)
    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text + "\n")
    return text


def capture_stats(result: Any, *, elapsed: float) -> dict[str, Any]:
    """Build a standard benchmark stats dict (walltime, peak RSS, event count)."""
    return {
        "seconds": round(elapsed, 3),
        "peak_rss_gb": round(peak_rss_gb(), 3),
        "n_events": len(getattr(result, "events", [])),
    }
