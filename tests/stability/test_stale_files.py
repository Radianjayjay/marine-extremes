from __future__ import annotations

import json
import os
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import xarray as xr
import zarr

import marine_extremes as mx
from marine_extremes import runtime
from marine_extremes.io import common
from marine_extremes.io.zarr import _ZarrWriter
from marine_extremes.streaming import iter_spatial_tiles
from tests.support.synthetic import make_spool_grid

OPTIONS = dict(
    baseline=mx.FixedThreshold(0), return_clim=False, return_intensity_ts=True, return_daily_category_ts=False
)


def test_r1_s02_and_s04_flat_shard_bounded_preread_and_stale_spool_sweep(tmp_path: Path) -> None:
    time = pd.date_range('2000-01-01', periods=30, freq='D')
    da = xr.DataArray(np.arange(30 * 2 * 6, dtype=np.float32).reshape(30, 2, 6), dims=('time', 'lat', 'lon'), coords={'time': time, 'lat': [0.0, 1.0], 'lon': np.arange(6, dtype=float)}, name='sst')
    nc = tmp_path / 'flat.nc'
    da.to_netcdf(nc)
    r_tile = mx.detect(nc, baseline=mx.FixedBaseline('2000', '2000'), shard='2/4', io_strategy='tile', return_clim=True)
    r_pre = mx.detect(nc, baseline=mx.FixedBaseline('2000', '2000'), shard='2/4', io_strategy='preread', return_clim=True)
    r_sp = mx.detect(nc, baseline=mx.FixedBaseline('2000', '2000'), shard='2/4', io_strategy='transpose_spool', spool_dir=tmp_path, return_clim=True)
    assert np.allclose(r_tile.clim.values, r_pre.clim.values, equal_nan=True)
    assert np.allclose(r_tile.clim.values, r_sp.clim.values, equal_nan=True)
    r_tile.close()
    r_pre.close()
    r_sp.close()
    stale = tmp_path / '.mx_spool_old_crash'
    stale.mkdir()
    old_t = 1000000000.0
    os.utime(stale, (old_t, old_t))
    cached = tmp_path / '.mx_spool_cached_keep'
    cached.mkdir()
    (cached / 'manifest.json').write_text('{}', encoding='utf-8')
    os.utime(cached, (old_t, old_t))
    removed = runtime.sweep_stale_spools(tmp_path)
    assert removed == 1
    assert not stale.exists()
    assert cached.exists()


def test_stale_sweep_excludes_locked_fresh_and_unrelated_files(tmp_path):
    target = tmp_path / "result.nc"
    old, locked, fresh, staged = [common._staging_path(target, object()) for _ in range(4)]
    other = common._staging_path(tmp_path / "result.mat", object())
    for path in (old, locked, fresh, staged, other):
        path.write_text("data")
        if path != fresh:
            os.utime(path, (1, 1))
    with common._output_lock(locked):
        common.publish_staged_outputs([(staged, target)])
    assert not old.exists()
    assert all(p.exists() for p in (target, locked, fresh, other))


def test_stale_sweep_skips_direct_file_lock(tmp_path):
    fcntl = pytest.importorskip("fcntl")
    target = tmp_path / "result.nc"
    locked = common._staging_path(target, object())
    with locked.open("wb") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        os.utime(locked, (1, 1))
        common._sweep_stale_stages(target.parent, {(target.stem, target.suffix)}, set())
        assert locked.exists()


def test_r2_06_locked_live_spool_survives_stale_sweep(tmp_path: Path, monkeypatch) -> None:
    root = tmp_path / 'spools'
    root.mkdir()
    with mx.open_spool(make_spool_grid(n_lat=2), spool_dir=root):
        live = next(root.glob('.mx_spool_*'))
        abandoned = root / '.mx_spool_abandoned'
        abandoned.mkdir()
        (abandoned / '.mx.lock').write_bytes(b'\x00')
        (abandoned / 'tile.bin').write_bytes(b'old')
        old = time.time() - 26 * 3600
        for directory in (live, abandoned):
            for path in (directory, *directory.iterdir()):
                os.utime(path, (old, old))
        monkeypatch.setattr(time, 'time', lambda: old + 26 * 3600)
        runtime.resolve_spool_root(root, None, 1)
        assert live.is_dir()
        assert not abandoned.exists()


def test_live_zarr_stage_survives_stale_sweep_and_publishes(tmp_path, grid):
    target = tmp_path / "live.zarr"
    with mx.detect(grid, **OPTIONS) as result:
        spec = common.OutputSpec.from_result(result, "zarr")[0]
        writer = _ZarrWriter(target, spec)
        try:
            tile = next(iter(iter_spatial_tiles(spec.spatial_dims, spec.spatial_shape, 12)))
            writer.write_grid_tile("intensity_ts", tile, result.intensity_ts.values, 1)
            # Nested chunk writes never touch the staging root mtime: a >24h-old directory looks abandoned.
            os.utime(writer._tmp_path, (1, 1))
            stage = writer._tmp_path

            competitor = common._staging_path(target, object())  # a concurrent publisher on the same target
            competitor.mkdir()
            (competitor / ".zgroup").write_text('{"zarr_format": 2}')
            common.publish_staged_outputs([(competitor, target)])
            assert stage.is_dir(), "a live writer's staging directory was swept"
            shutil.rmtree(target)  # the competitor won the destination; the live writer republishes below

            writer.finalize(None, np.zeros(int(np.prod(spec.spatial_shape)) + 1, dtype=np.int64))
        finally:
            writer.close()
        expected = np.asarray(result.intensity_ts.values)

    reopened = mx.open(target)
    assert np.array_equal(np.asarray(reopened.intensity_ts.values), expected)
    recorded = json.loads(zarr.open_group(target, mode="r").attrs["marine_extremes_grid_chunks"])
    chunks = [rel for entries in recorded.values() for rel, _size in entries]
    assert chunks and all((target / rel).is_file() for rel in chunks)
    assert not list(tmp_path.glob(".live.zarr.tmp.*")), "staging leftovers after publish"


def test_abandoned_stage_of_dead_pid_is_swept(tmp_path):
    target = tmp_path / "out.zarr"
    dead_pid = 2**31 - 1  # above any kernel pid_max: os.kill(pid, 0) raises ProcessLookupError
    stage = common._staging_path(target, object())
    stage.mkdir()
    abandoned = stage.with_name(stage.name.replace(f".tmp.{os.getpid()}.", f".tmp.{dead_pid}."))
    stage.rename(abandoned)
    os.utime(abandoned, (1, 1))

    other = common._staging_path(target, object())
    other.write_bytes(b"new")
    common.publish_staged_outputs([(other, target)])
    assert not abandoned.exists()
    assert target.read_bytes() == b"new"


def test_publication_sweeps_once_and_ignores_foreign_pid(tmp_path, monkeypatch):
    from marine_extremes.io import staging

    pairs = []
    for name in ("a.nc", "b.nc"):
        target = tmp_path / name
        stage = common._staging_path(target, object())
        stage.write_bytes(b"new")
        pairs.append((stage, target))
    foreign = tmp_path / f".a.tmp.{os.getppid()}.0123456789abcdef.123.12345678.nc"
    foreign.write_bytes(b"old")
    os.utime(foreign, (1, 1))
    unrelated = tmp_path / ".a.nc.tmp.123.456.12345678"
    unrelated.write_bytes(b"keep")
    os.utime(unrelated, (1, 1))
    scans = []
    original = Path.iterdir

    def counted(path):
        scans.append(path)
        return original(path)

    monkeypatch.setattr(Path, "iterdir", counted)
    monkeypatch.setattr(staging, "_HOST_ID", "fedcba9876543210")
    common.publish_staged_outputs(pairs)
    assert scans == [tmp_path.resolve()]
    assert not foreign.exists()
    assert unrelated.exists()
    assert all(target.read_bytes() == b"new" for _, target in pairs)


def test_remote_staging_sweep_checks_nested_chunk_times(tmp_path, monkeypatch):
    from marine_extremes.io import staging

    monkeypatch.setattr(runtime, "is_network_filesystem", lambda path: (True, "nfs"))
    stage = tmp_path / ".out.tmp.42.0123456789abcdef.1.12345678.zarr"
    chunk = stage / "sst" / "c" / "0"
    chunk.parent.mkdir(parents=True)
    chunk.write_bytes(b"active")
    for path in (chunk.parent, stage / "sst", stage):
        os.utime(path, (1, 1))
    staging._sweep_stale_stages(tmp_path, {("out", ".zarr")}, set())
    assert chunk.exists()
    os.utime(chunk, (1, 1))
    staging._sweep_stale_stages(tmp_path, {("out", ".zarr")}, set())
    assert not stage.exists()
