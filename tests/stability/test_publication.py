from __future__ import annotations

from pathlib import Path

import pytest
import zarr

import marine_extremes as mx
import marine_extremes.api as api
from marine_extremes.io.common import (
    _output_lock,
    publish_staged_outputs,
)
from marine_extremes.io.zarr import shard_marker_path
from marine_extremes.sharding import (
    merge,
)
from tests.support.shards import _grid, _make_test_grid, _options
from tests.support.synthetic import _daily_sst


@pytest.mark.parametrize("failure", ["copy", "replace", "companion"])
def test_merge_pair_stages_before_publication_and_rolls_back(tmp_path, monkeypatch, failure):
    import errno


    out, clim = tmp_path / "result.nc", tmp_path / "clim.nc"
    with mx.detect(_make_test_grid(n_lat=2, n_lon=2), out=out, clim_out=clim, shard=(0, 1)) as result:
        shard = result.out_path
    out.write_bytes(b"primary")
    clim.write_bytes(b"companion")
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    monkeypatch.setattr(merge, "_select_netcdf_staging_path", lambda path, inputs: scratch / path.name)
    replace, copy = merge.os.replace, merge.shutil.copyfileobj

    def checked_replace(src, dst):
        if Path(src).parent == scratch:
            raise OSError(errno.EXDEV, "cross-device")
        if ".old." not in Path(src).name and (
            (dst == out and failure == "replace") or (dst == clim and failure == "companion")
        ):
            raise OSError("publish failed")
        return replace(src, dst)

    def checked_copy(src, dst, **kwargs):
        assert out.read_bytes() == b"primary" and clim.read_bytes() == b"companion"
        if failure == "copy" and Path(src.name).name == out.name:
            raise OSError("copy failed")
        return copy(src, dst, **kwargs)

    monkeypatch.setattr(merge.os, "replace", checked_replace)
    monkeypatch.setattr(merge.shutil, "copyfileobj", checked_copy)
    with pytest.raises(OSError, match="failed"):
        mx.merge_shards([shard], out, clim_out=clim)
    assert out.read_bytes() == b"primary" and clim.read_bytes() == b"companion"
    assert not list(scratch.iterdir()) and not list(tmp_path.glob(".*.tmp.*"))


def test_post_publish_pair_verification_restores_both_originals(tmp_path: Path) -> None:
    from marine_extremes.io.common import publish_staged_outputs

    destinations = [tmp_path / "events.nc", tmp_path / "clim.nc"]
    staged = [tmp_path / ".events.tmp.nc", tmp_path / ".clim.tmp.nc"]
    for destination, temporary in zip(destinations, staged, strict=True):
        destination.write_bytes(b"original " + destination.name.encode())
        temporary.write_bytes(b"replacement " + destination.name.encode())

    def reject_published_pair() -> None:
        raise OSError("simulated post-publish verification failure")

    with pytest.raises(OSError, match="post-publish verification"):
        publish_staged_outputs(zip(staged, destinations, strict=True), verify=reject_published_pair)
    for destination in destinations:
        assert destination.read_bytes() == b"original " + destination.name.encode()
    assert not list(tmp_path.glob("*.old.*"))


def test_publish_staged_outputs_rejects_dangling_symlink(tmp_path: Path) -> None:
    from marine_extremes.io.common import publish_staged_outputs

    dangling = tmp_path / "dangling.parquet"
    dangling.symlink_to(tmp_path / "nonexistent_target.parquet")
    staged = tmp_path / ".staged.parquet"
    staged.write_bytes(b"payload")
    with pytest.raises(ValueError, match="symlink"):
        publish_staged_outputs([(staged, dangling)])
    assert dangling.is_symlink() and staged.read_bytes() == b"payload"


def test_region_rotation_only_removes_verified_companions(tmp_path):
    da = _grid()
    store = tmp_path / "c[1].zarr"
    mx.init_zarr_output(da, store, shard_count=2, **_options())
    sentinel = tmp_path / "c1.shard_notes_of_lab.parquet"
    sentinel.write_bytes(b"lab")
    other = tmp_path / "c[1].shard_notes_of_lab.parquet"
    other.write_bytes(b"lab")
    with mx.detect(da, out=store, shard=(0, 2), zarr_region=True, **_options()) as result:
        companion = Path(result.metadata["zarr_region_events_path"])
    mx.init_zarr_output(da, store, shard_count=2, resume=True, **_options(min_duration=2))
    assert sentinel.read_bytes() == other.read_bytes() == b"lab"
    assert not companion.exists()
    companion.write_bytes(b"foreign")
    with pytest.raises(FileExistsError, match="unverified companion"):
        mx.init_zarr_output(da, store, shard_count=2, resume=True, **_options())
    assert companion.read_bytes() == b"foreign"


def test_foreign_ordinary_and_legacy_region_protection(tmp_path):

    da = _grid()
    foreign = tmp_path / "foreign.zarr"
    zarr.open_group(foreign, mode="w").attrs["experiment_hash"] = "someone else's"
    ordinary = tmp_path / "ordinary.zarr"
    with mx.detect(da, **_options()) as result:
        with pytest.raises(FileExistsError, match="foreign"):
            result.save(foreign)
        result.save(ordinary)
    legacy = mx.init_zarr_output(da, tmp_path / "legacy.zarr", shard_count=2, **_options())
    del zarr.open_group(legacy, mode="r+").attrs["run_id"]
    for path in (ordinary, legacy):
        original = (path / "zarr.json").read_bytes()
        with pytest.raises(ValueError, match="run_id"):
            mx.init_zarr_output(da, path, shard_count=2, resume=True, **_options())
        with pytest.raises(ValueError, match="run_id"):
            mx.detect(da, out=path, shard=(0, 2), zarr_region=True, resume=True, **_options())
        assert (path / "zarr.json").read_bytes() == original


def test_interrupted_region_rewrite_invalidates_marker_and_locks_shard(tmp_path, monkeypatch):
    da = _grid()
    options = _options(baseline=mx.FixedBaseline())
    path = mx.init_zarr_output(da, tmp_path / "x.zarr", shard_count=2, **options)
    kwargs = dict(out=path, shard=(0, 2), zarr_region=True, clim_out=tmp_path / "side.nc", **options)
    with mx.detect(da, **kwargs) as result:
        side = Path(result.metadata["clim_out"])
        original = side.read_bytes()
    marker = shard_marker_path(path, 0, 2)
    assert marker.exists()

    def interrupted(*args, **kw):
        assert not marker.exists()
        with pytest.raises(ValueError, match="locked"):
            mx.detect(da, **kwargs)
        raise RuntimeError("interrupted")

    monkeypatch.setattr(api, "run_tiles", interrupted)
    with pytest.raises(RuntimeError, match="interrupted"):
        mx.detect(da, **kwargs)
    assert not marker.exists() and side.read_bytes() == original
    monkeypatch.undo()
    with mx.detect(da, resume=True, **kwargs) as result:
        assert not result.metadata.get("resumed")


def test_rollback_preserves_replaced_destination(tmp_path):
    from marine_extremes.io.common import publish_staged_outputs

    target, first, second = (tmp_path / name for name in ("target", "first", "second"))
    target.write_text("original")
    first.write_text("first")
    second.write_text("second")

    def interfere():
        with pytest.raises(ValueError, match="locked"):
            publish_staged_outputs([(second, target)])
        second.replace(target)
        raise RuntimeError("interleaved")

    with pytest.raises(OSError, match="destination changed"):
        publish_staged_outputs([(first, target)], verify=interfere)
    assert target.read_text() == "second"
    assert next(tmp_path.glob(".target.old.*")).read_text() == "original"


def test_run_change_before_marker_rolls_back_both_companions(tmp_path, monkeypatch):

    from marine_extremes.io import zarr as adapter

    da = _grid()
    options = _options(baseline=mx.FixedBaseline())
    path = mx.init_zarr_output(da, tmp_path / "x.zarr", shard_count=2, **options)
    kwargs = dict(out=path, shard=(0, 2), zarr_region=True, clim_out=tmp_path / "side.nc", **options)
    with mx.detect(da, **kwargs) as result:
        files = [Path(result.metadata[k]) for k in ("clim_out", "zarr_region_events_path")]
    originals = [p.stat().st_ino for p in files]
    marker = shard_marker_path(path, 0, 2)
    publish = adapter._write_shard_marker

    def changed(*args):
        assert not marker.exists()
        assert all(p.stat().st_ino != ino for p, ino in zip(files, originals, strict=True))
        zarr.open_group(path, mode="r+").attrs["run_id"] = "changed"
        return publish(*args)

    monkeypatch.setattr(adapter, "_write_shard_marker", changed)
    with pytest.raises(ValueError, match="run_id changed"):
        mx.detect(da, **kwargs)
    assert not marker.exists()
    assert [p.stat().st_ino for p in files] == originals


def test_f01_merge_shards_respects_destination_lock_and_restores_on_failure(tmp_path: Path) -> None:
    da = _daily_sst()
    base = mx.FixedBaseline("2000", "2002")
    out_base = tmp_path / "merged.parquet"
    clim_base = tmp_path / "clim.nc"
    shards = []
    for idx in range(2):
        r = mx.detect(
            da,
            baseline=base,
            shard=f"{idx}/2",
            out=out_base,
            clim_out=clim_base,
            return_clim=True,
        )
        shards.append(r.out_path)
        r.close()

    # Pre-seed an existing clim_out and hold its lock to simulate concurrent publisher B.
    clim_base.write_bytes(b"existing-clim-from-B")
    with _output_lock(clim_base.resolve()):
        with pytest.raises(ValueError, match="locked by another writer"):
            mx.merge_shards(shards, out=out_base, clim_out=clim_base)
    assert clim_base.read_bytes() == b"existing-clim-from-B"
    assert not out_base.exists()


def test_region_replacement_requires_owning_thread(tmp_path):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier

    store = mx.init_zarr_output(_grid(), tmp_path / "region.zarr", shard_count=2, **_options())
    stage = tmp_path / "other.zarr"
    stage.mkdir()
    barrier = Barrier(2, timeout=10)

    def publish():
        barrier.wait()
        publish_staged_outputs([(stage, store)])

    with ThreadPoolExecutor(max_workers=1) as pool, _output_lock(store.with_suffix(".region")):
        other = pool.submit(publish)
        barrier.wait()
        with pytest.raises(ValueError, match="locked by another writer"):
            other.result(timeout=10)
    assert stage.exists() and (store / "zarr.json").exists()


def test_f02_ordinary_zarr_cannot_replace_region_store(tmp_path: Path) -> None:
    da = _daily_sst()
    base = mx.FixedBaseline("2000", "2002")
    store = tmp_path / "ocean.zarr"
    mx.init_zarr_output(da, store, shard_count=2, baseline=base, return_clim=True)

    # Ordinary detect(..., out=store) is rejected up front.
    with pytest.raises(FileExistsError, match="zarr_region store"):
        mx.detect(da, baseline=base, out=store, return_clim=True)

    # Even direct publish_staged_outputs respects an active region worker's shared lock.
    stage = tmp_path / ".stage.zarr"
    stage.mkdir()
    with _output_lock(store.resolve().with_suffix(".region"), shared=True):
        with pytest.raises(ValueError, match="locked by another writer"):
            publish_staged_outputs([(stage, store)])
    # And without a worker lock, ordinary replacement is still refused.
    with pytest.raises(FileExistsError, match="zarr_region store"):
        publish_staged_outputs([(stage, store)])
