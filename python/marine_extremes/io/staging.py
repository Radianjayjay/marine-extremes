"""Save-target validation, output locking, staging paths, and atomic publication."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import socket
import threading
import time
import uuid
from collections.abc import Callable, Iterable, Iterator
from contextlib import ExitStack, contextmanager, nullcontext
from contextvars import ContextVar
from pathlib import Path
from typing import Any

from marine_extremes import runtime
from marine_extremes.inputs.paths import _paths_overlap, check_output_scope
from marine_extremes.io.formats import _EXT_TO_FORMAT

_HOST_ID = hashlib.blake2s(socket.gethostname().encode(), digest_size=8).hexdigest()
_STAGE_NAME = re.compile(
    r"\.(.+)\.tmp\.(\d+)\.(?:([0-9a-f]{16})\.)?\d+\.[0-9a-f]{8}(\.[^.]+)?"
)


def _staging_path(path: Path, owner: Any) -> Path:
    """Build a unique sibling temp path for atomic replacement on finalize."""
    suffix = path.suffix
    stem = path.name[: -len(suffix)] if suffix else path.name
    return path.parent / f".{stem}.tmp.{os.getpid()}.{_HOST_ID}.{id(owner)}.{uuid.uuid4().hex[:8]}{suffix}"

def _cleanup_path(path: Path | None) -> None:
    """Best-effort removal of an uncommitted staging file, symlink, or directory."""
    if path is None or not (path.exists() or path.is_symlink()):
        return
    try:
        if path.is_dir() and not path.is_symlink():
            shutil.rmtree(path, ignore_errors=True)
        else:
            path.unlink(missing_ok=True)
    except Exception:
        pass

def _zarr_store_attrs(path: Path) -> dict[str, Any]:
    """Read root attributes from a Zarr v2/v3 directory without opening it for writing."""
    try:
        if (path / "zarr.json").is_file():
            raw = json.loads((path / "zarr.json").read_text(encoding="utf-8"))
            attrs = raw.get("attributes", {}) if isinstance(raw, dict) else {}
        elif (path / ".zattrs").is_file():
            attrs = json.loads((path / ".zattrs").read_text(encoding="utf-8"))
        else:
            return {}
    except (OSError, ValueError, TypeError):
        return {}
    return attrs if isinstance(attrs, dict) else {}


def _zarr_store_is_owned(path: Path) -> bool:
    """Recognize stores written by marine-extremes without opening them for writing."""
    attrs = _zarr_store_attrs(path)
    return any(
        key in attrs
        for key in ("marine_extremes_format", "marine_extremes_metadata_json", "marine_extremes_zarr_region_init")
    )


def _zarr_store_is_region(path: Path) -> bool:
    """Return True when a Zarr directory is a coordinator-initialized region store."""
    attrs = _zarr_store_attrs(path)
    if attrs.get("marine_extremes_zarr_region_init") is True or "zarr_shard_bounds" in attrs:
        return True
    try:
        meta = json.loads(attrs.get("marine_extremes_metadata_json", "{}"))
    except (TypeError, ValueError):
        meta = {}
    return isinstance(meta, dict) and (
        meta.get("marine_extremes_zarr_region_init") is True or "zarr_shard_bounds" in meta
    )


class _ProtectedPaths:
    def __init__(self, paths):
        self.paths = {Path(p).expanduser().resolve(strict=False) for p in paths}
        self.ancestors = {parent: p for p in self.paths for parent in p.parents}

    def check(self, target):
        conflict = self.ancestors.get(target) or next(
            (p for p in (target, *target.parents) if p in self.paths), None
        )
        if conflict is not None:
            raise ValueError(f"Output target '{target}' overlaps protected input/companion path '{conflict}'.")


def validate_save_target(
    path: str | Path,
    *,
    fmt: str | None = None,
    protected_paths: Iterable[str | Path] | _ProtectedPaths = (),
    companion_paths: Iterable[str | Path] = (),
    overwrite: bool = True,
    allow_region_store: bool = False,
) -> Path:
    """Validate an output and its companions before creating staging artifacts.

    The guard rejects input/output collisions, nested outputs, final-component symlinks,
    plain directories, and existing Zarr stores not owned by marine-extremes. It never
    mutates the target. Public ``EventCatalog.save()`` integrations should call this
    helper immediately after converting their destination to ``Path``.
    """
    raw = Path(path).expanduser()
    resolved = raw.resolve(strict=False)
    effective_fmt = fmt or _EXT_TO_FORMAT.get(raw.suffix.lower())
    companions = tuple(Path(p).expanduser() for p in companion_paths)
    protected = protected_paths if isinstance(protected_paths, _ProtectedPaths) else _ProtectedPaths(protected_paths)
    targets = [resolved, *(p.resolve(strict=False) for p in companions)]
    for i, target in enumerate(targets):
        original = raw if i == 0 else companions[i - 1]
        target_fmt = effective_fmt if i == 0 else _EXT_TO_FORMAT.get(original.suffix.lower())
        check_output_scope(original)
        if original.is_symlink():
            raise ValueError(f"Output target '{original}' is a symlink; refusing to replace it.")
        protected.check(target)
        for previous in targets[:i]:
            if _paths_overlap(target, previous):
                raise ValueError(f"Output targets '{previous}' and '{target}' must not overlap.")
        if not target.exists():
            continue
        if not overwrite:
            raise FileExistsError(f"Output target already exists: '{target}'.")
        if target.is_dir():
            if target_fmt != "zarr":
                raise ValueError(f"Output target '{target}' is a directory, not a {target_fmt or 'file'} output.")
            if not _zarr_store_is_owned(target):
                raise FileExistsError(
                    f"Refusing to overwrite foreign or unrecognized Zarr directory '{target}'. "
                    "Choose a fresh path or remove it explicitly after verifying its contents."
                )
            if not allow_region_store and _zarr_store_is_region(target):
                raise FileExistsError(
                    f"Refusing to replace zarr_region store '{target}' with an ordinary output. "
                    "Use init_zarr_output(..., reinitialize=True) or choose a fresh path."
                )
        elif target_fmt == "zarr":
            raise FileExistsError(f"Refusing to replace non-Zarr file '{target}' with a Zarr store.")
    return resolved


def _remove_published(path: Path) -> None:
    if path.is_dir() and not path.is_symlink():
        shutil.rmtree(path)
    elif path.exists() or path.is_symlink():
        path.unlink()


_HELD_EXCLUSIVE_LOCKS: set[tuple[int, threading.Thread, Path]] = set()


def _lock_owner(path: Path) -> tuple[int, threading.Thread, Path]:
    return os.getpid(), threading.current_thread(), path.parent.resolve() / path.name


def _lock_path(path: Path) -> Path:
    return path.with_name(f".{path.name}.mx.lock")


def _output_lock(path: Path, *, shared: bool = False, transient: bool = False):
    return _publication_locks({path.parent: [path]}, shared=shared, transient=transient)


def _gate_entry(target):
    return json.dumps(os.path.normcase(target.name)).encode() + b"\n"


_GATE_TIMEOUT = 30.0


def _gate_conflict(gate, group):
    # A ready lock belongs to the exact manifest read below. Probes take a
    # shared lock so simultaneous readers cannot mistake each other for a writer.
    path = _lock_path(gate)
    try:
        with path.open("rb") as busy:
            before = os.fstat(busy.fileno())
            busy.seek(1)  # Windows locks the first byte.
            wanted = {_gate_entry(p) for p in group}
            digest = hashlib.blake2s(digest_size=16)
            overlap = False
            for line in busy:
                digest.update(line)
                overlap |= line in wanted
            ready = gate.with_name(f"mx-publish-{digest.hexdigest()}")
            if not overlap or not _lock_path(ready).exists():
                return False
            try:
                with _file_lock(ready, shared=True, transient=True):
                    return False
            except ValueError as exc:
                if not isinstance(exc.__cause__, (BlockingIOError, PermissionError)):
                    return False
                # The owner may have left and another batch reused the gate.
                current = path.lstat()
                return (os.path.samestat(before, current) and before.st_mtime_ns == current.st_mtime_ns
                        and before.st_size == current.st_size)
    except FileNotFoundError:
        return False


@contextmanager
def _publication_locks(by_parent, *, shared=False, transient=True):
    deadline = time.monotonic() + _GATE_TIMEOUT
    delay = 0.01
    with ExitStack() as locks:
        while True:
            for parent, group in by_parent.items():
                batch = len(group) > 2
                gate = parent / "mx-publish"
                if not batch:
                    # Claim real targets first. A competing writer must fail immediately.
                    for target in group:
                        locks.enter_context(_file_lock(target, shared=shared, transient=transient))
                    if not _lock_path(gate).exists():
                        continue
                try:
                    if batch:
                        handle = locks.enter_context(_file_lock(gate, transient=True))
                    else:
                        with _file_lock(gate, shared=True, transient=True):
                            pass
                except (ValueError, FileNotFoundError):
                    locks.close()
                    if _gate_conflict(gate, group):
                        raise ValueError(f"Output is locked by another writer in '{parent}'.") from None
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        raise ValueError(f"Publication timed out waiting for locked directory '{parent}'.") from None
                    time.sleep(min(delay, remaining))
                    delay = min(delay * 2, 0.25)
                    break
                if batch:
                    handle.seek(1)
                    handle.truncate()
                    digest = hashlib.blake2s(digest_size=16)
                    for target in group:
                        line = _gate_entry(target)
                        handle.write(line)
                        digest.update(line)
                    handle.flush()
                    ready = parent / f"mx-publish-{digest.hexdigest()}"
                    # This descriptor certifies the manifest; only the directory
                    # gate represents an output reservation in _HELD_EXCLUSIVE_LOCKS.
                    locks.enter_context(_file_lock(ready, transient=True, track=False))
                    for target in group:
                        if _lock_path(target).exists():
                            with _file_lock(target, transient=True):
                                pass
            else:
                yield
                return


@contextmanager
def _file_lock(path: Path, *, shared: bool = False, transient: bool = False, track: bool = True):
    lock = _lock_path(path)
    lock_key = _lock_owner(path)
    try:
        handle = lock.open("x+b")
        created = True
    except FileExistsError:
        handle = lock.open("r+b")
        created = False
    with handle:
        try:
            if os.name == "nt":
                import msvcrt

                msvcrt.locking(handle.fileno(), msvcrt.LK_NBRLCK if shared else msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                mode = fcntl.LOCK_SH if shared else fcntl.LOCK_EX
                fcntl.flock(handle, mode | fcntl.LOCK_NB)
            # An earlier holder may have unlinked this inode after we opened it.
            identity = os.fstat(handle.fileno())
            if not os.path.samestat(identity, lock.lstat()):
                raise OSError("lock replaced")
        except OSError as exc:
            raise ValueError(f"Output is locked by another writer: '{path}'.") from exc
        if not shared and track:
            _HELD_EXCLUSIVE_LOCKS.add(lock_key)
        try:
            yield handle
        finally:
            if not shared and track:
                _HELD_EXCLUSIVE_LOCKS.discard(lock_key)
            if transient and created and lock.exists() and os.path.samestat(identity, lock.lstat()):
                if os.name == "nt":
                    handle.close()
                lock.unlink()


class _StageLock:
    """Exclusive lock held for a staging path's whole lifetime so stale-stage sweeps skip live writers."""

    def __init__(self, stage: Path) -> None:
        self._lock: Any = _file_lock(stage, transient=True)
        self._lock.__enter__()

    def release(self) -> None:
        if self._lock is not None:
            self._lock.__exit__(None, None, None)
            self._lock = None


def _stage_owner_alive_elsewhere(pid: int, host: str | None) -> bool:
    """True when another live process on this host created ``stage`` (never checked on Windows)."""
    if os.name == "nt":  # os.kill(pid, 0) terminates the target on Windows.
        return False
    if host is not None and host != _HOST_ID:
        return False
    if pid == os.getpid():
        # This process protects its own stages through _StageLock and the ``active`` set instead.
        return False
    try:
        os.kill(pid, 0)
    except (ProcessLookupError, OverflowError):
        return False
    except PermissionError:
        return True
    return True


def _sweep_stale_stages(parent: Path, targets: set[tuple[str, str]], active: set[Path]) -> None:
    """Check all publication targets in this directory in one pass."""
    cutoff = time.time() - 86400
    for stage in parent.iterdir():
        match = _STAGE_NAME.fullmatch(stage.name)
        if not match or stage in active:
            continue
        stem, pid, host, suffix = match.groups()
        if (stem, suffix or "") not in targets:
            continue
        try:
            if stage.is_symlink() or stage.lstat().st_mtime >= cutoff or _stage_owner_alive_elsewhere(int(pid), host):
                continue
            if host is not None and host != _HOST_ID and runtime.is_network_filesystem(stage)[0]:
                # A remote PID cannot be checked and the mount may only enforce local locks.
                if stage.with_name(f".{stage.name}.mx.lock").exists():
                    continue
            with _file_lock(stage, transient=True), ExitStack() as locks:
                if stage.is_dir() and not runtime._tree_is_stale(stage, cutoff):
                    continue
                if os.name != "nt" and stage.is_file():
                    # HDF5 writers can lock the staging file itself.
                    import fcntl

                    handle = locks.enter_context(stage.open("rb"))
                    fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
                if stage.lstat().st_mtime < cutoff:
                    _cleanup_path(stage)
        except (OSError, ValueError):
            continue


#: Thread-scoped check run inside every ``publish_staged_outputs`` until its ``publish_verification`` block exits.
_PENDING_PUBLISH_VERIFY: ContextVar[Callable[[], None] | None] = ContextVar("pending_publish_verify", default=None)


@contextmanager
def publish_verification(check: Callable[[], None]) -> Iterator[None]:
    """Run ``check`` inside each ``publish_staged_outputs`` call made on this thread until the block exits.

    The check runs after the destinations are replaced and rolls them back when it fails, exactly like the
    ``verify`` argument, for callers that cannot thread that argument through to the actual publisher.
    """
    token = _PENDING_PUBLISH_VERIFY.set(check)
    try:
        yield
    finally:
        _PENDING_PUBLISH_VERIFY.reset(token)


def publish_staged_outputs(
    items: Iterable[tuple[str | Path, str | Path]],
    *,
    verify: Callable[[], None] | None = None,
    exclusive: Iterable[Path] = (),
) -> None:
    """Publish sibling staging paths as one recoverable transaction.

    All originals are moved to unique backups before any new artifact is published.
    On failure, published artifacts are removed and every original is restored. A
    backup is deleted only after the whole transaction succeeds; failed restoration
    leaves it in place and reports its exact recovery path.
    """
    verify = verify or _PENDING_PUBLISH_VERIFY.get()
    pairs = [(Path(src), Path(dst)) for src, dst in items]
    if not pairs:
        return
    for src, dst in pairs:
        if src.parent.resolve(strict=False) != dst.parent.resolve(strict=False):
            raise ValueError(f"Staged output '{src}' and destination '{dst}' must be on the same filesystem.")
        if not src.exists():
            raise FileNotFoundError(f"Staged output is missing or was not completely written: '{src}'.")
    targets = sorted({dst.parent.resolve() / dst.name for _, dst in pairs})
    if len(targets) != len(pairs):
        raise ValueError("Duplicate publication destination.")
    active = {src.parent.resolve() / src.name for src, _ in pairs}
    by_parent: dict[Path, list[Path]] = {}
    for target in targets:
        by_parent.setdefault(target.parent, []).append(target)
    with _publication_locks(by_parent):
        for parent, group in by_parent.items():
            # Split exports publish to unique staging names before the final batch.
            final = {(p.stem, p.suffix) for p in group if not _STAGE_NAME.fullmatch(p.name)}
            if final:
                _sweep_stale_stages(parent, final, active)
        for path in exclusive:
            validate_save_target(path, overwrite=False)
        _publish_locked(pairs, verify)


def _publish_locked(pairs: list[tuple[Path, Path]], verify: Callable[[], None] | None) -> None:
    backups: list[tuple[Path, Path | None]] = []
    published: list[tuple[Path, os.stat_result]] = []
    try:
        for src, dst in pairs:
            backup: Path | None = None
            if dst.exists() or dst.is_symlink():
                original = dst.lstat()
                region = dst.with_suffix(".region")
                is_region_locked = _lock_owner(region) in _HELD_EXCLUSIVE_LOCKS
                # Surface an active worker lock before refusing ordinary region replacement.
                check_workers = dst.is_dir() and not is_region_locked and _zarr_store_is_region(dst)
                with _file_lock(region, transient=True) if check_workers else nullcontext():
                    validate_save_target(dst, fmt="zarr" if src.is_dir() else "file", allow_region_store=is_region_locked)
                backup = dst.parent / f".{dst.name}.old.{os.getpid()}.{uuid.uuid4().hex}"
                os.replace(dst, backup)
            backups.append((dst, backup))
            if backup is not None and not os.path.samestat(original, backup.lstat()):
                raise OSError(f"Output destination changed before backup: '{dst}'.")
        for src, dst in pairs:
            identity = src.lstat()
            os.replace(src, dst)
            published.append((dst, identity))
        for _, dst in pairs:
            if not dst.exists():
                raise OSError(f"Published output '{dst}' is missing after replacement.")
        if verify is not None:
            verify()
        for dst, identity in published:
            if not os.path.samestat(identity, dst.lstat()):
                raise OSError(f"Published destination changed during publication: '{dst}'.")
    except BaseException as publish_error:
        recovery_errors: list[str] = []
        for dst, identity in reversed(published):
            try:
                if (dst.exists() or dst.is_symlink()) and os.path.samestat(identity, dst.lstat()):
                    _remove_published(dst)
            except BaseException as exc:
                recovery_errors.append(f"remove new '{dst}': {exc}")
        for dst, backup in reversed(backups):
            if backup is None or not (backup.exists() or backup.is_symlink()):
                continue
            try:
                if dst.exists() or dst.is_symlink():
                    raise OSError("destination changed during publication")
                os.replace(backup, dst)
            except BaseException as exc:
                recovery_errors.append(f"restore '{dst}' from backup '{backup}': {exc}")
        if recovery_errors:
            raise OSError(
                f"Output publication failed: {publish_error}. Rollback also failed; "
                f"original backups were retained where possible. " + "; ".join(recovery_errors)
            ) from publish_error
        raise
    else:
        for _, backup in backups:
            if backup is not None and (backup.exists() or backup.is_symlink()):
                _cleanup_path(backup)


def _replace_directory(src_dir: Path, dst: Path) -> None:
    """Swap a staged directory into place with recoverable rollback."""
    publish_staged_outputs(((src_dir, dst),))
