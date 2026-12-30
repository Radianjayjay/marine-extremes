"""Input and output path resolution for detection runs."""

from __future__ import annotations

import glob as glob_mod
import json
from collections.abc import Callable, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
from typing import Any

_OUTPUT_CHECK: ContextVar[Callable | None] = ContextVar("output_check", default=None)


@contextmanager
def output_check(check):
    """Apply a caller's path policy after suffix, shard and layout expansion."""
    token = _OUTPUT_CHECK.set(check)
    try:
        yield
    finally:
        _OUTPUT_CHECK.reset(token)


def check_output_scope(path: Path) -> None:
    if check := _OUTPUT_CHECK.get():
        check(path, path.parent)  # Staging files and locks are siblings.


def _paths_overlap(a: Path, b: Path) -> bool:
    ra, rb = a.resolve(), b.resolve()
    return ra == rb or ra in rb.parents or rb in ra.parents

def validate_output_path(out: str | Path, input_paths: Sequence[Path]) -> None:
    """Reject output paths that overlap input datasets or non-Zarr directories."""
    out_str = str(out)
    if not out_str.strip():
        raise ValueError("Output path must be a non-empty string.")
    out_p = Path(out_str)
    check_output_scope(out_p)
    for in_p in input_paths:
        if _paths_overlap(out_p, in_p) or (out_p.exists() and in_p.exists() and out_p.samefile(in_p)):
            raise ValueError(
                f"Output path '{out_str}' overlaps input dataset path '{in_p}'; choose a different output path."
            )
    if out_p.exists() and out_p.is_dir():
        if out_p.suffix.lower() != ".zarr":
            raise ValueError(f"Output path '{out_str}' is an existing directory.")
        if not ((out_p / "zarr.json").exists() or (out_p / ".zgroup").exists()):
            raise ValueError(f"Refusing to overwrite non-Zarr directory '{out_str}' with Zarr output.")

        attrs = out_p / ("zarr.json" if (out_p / "zarr.json").exists() else ".zattrs")
        doc = json.loads(attrs.read_text()) if attrs.exists() else {}
        if "marine_extremes_format" not in doc.get("attributes", doc):
            raise ValueError(f"Refusing to overwrite an unrelated Zarr store '{out_str}'.")

def resolve_config_input_paths(data: Any) -> list[Path]:
    """Resolve a config ``data`` value (path, glob, or sequence of paths) to concrete paths."""
    if isinstance(data, (str, Path)):
        paths, _ = resolve_input_paths(data)
        return paths
    if isinstance(data, Sequence):
        resolved: list[Path] = []
        for item in data:
            paths, _ = resolve_input_paths(item)
            resolved.extend(paths)
        return resolved
    return []

def resolve_input_paths(path: str | Path) -> tuple[list[Path], bool]:
    """Resolve an existing file/Zarr store or glob pattern to concrete path(s)."""
    p_str = str(path)
    if not p_str.strip():
        raise ValueError("Input path must be a non-empty string.")
    p = Path(p_str)
    if p.exists():
        return [p], False
    if any(ch in p_str for ch in ("*", "?", "[")):
        matched = sorted(glob_mod.glob(p_str))
        if not matched:
            raise FileNotFoundError(f"No files matched glob pattern: {p_str!r}")
        return [Path(m) for m in matched], True
    raise FileNotFoundError(f"Input path does not exist: {p}")
