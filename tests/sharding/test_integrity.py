from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import pytest
import zarr

import marine_extremes as mx
from marine_extremes.io import common
from marine_extremes.io import zarr as zarr_mod
from marine_extremes.io.zarr import inspect_zarr_shards, region_plan, shard_marker_path, verified_marker
from marine_extremes.sharding import catalog as shard_catalog
from marine_extremes.sharding import (
    merge,
)
from tests.support.shards import OPTIONS
from tests.support.synthetic import _daily_sst, make_grid_da


def _write_shards(tmp_path, grid):
    shards, clims = [], []
    for i in range(2):
        with mx.detect(grid, out=tmp_path / f"s{i}.parquet", clim_out=tmp_path / f"c{i}.nc", shard=(i, 2),
                       baseline=mx.FixedBaseline(), **{k: v for k, v in OPTIONS.items() if k != "baseline"}) as result:
            shards.append(Path(result.out_path))
            clims.append(Path(result.metadata["clim_out"]))
    return shards, clims


def _chunk_file(var_dir: Path) -> Path:
    files = [p for p in (var_dir / "c").iterdir() if p.is_file()]  # chunk payloads only, never zarr.json
    assert files, f"no chunks under {var_dir}"
    return sorted(files)[0]


@pytest.mark.parametrize(
    "fmt,ext",
    [
        ("netcdf", "nc"),
        ("parquet", "parquet"),
        ("csv_entries", "csv"),
        ("mat", "mat"),
        ("mat_detectc", "mat"),
        ("npz", "npz"),
    ],
)
def test_save_respects_output_lock(tmp_path, grid, fmt, ext):
    target = tmp_path / f"existing.{ext}"
    target.write_bytes(b"original")
    with mx.detect(grid, **OPTIONS) as result, common._output_lock(target):
        with pytest.raises(ValueError, match="locked"):
            result.save(target, out_format=fmt)
    assert target.read_bytes() == b"original"
    assert not list(tmp_path.glob(".*.tmp.*"))


def test_clim_writer_respects_output_lock(tmp_path):
    target = tmp_path / "clim.nc"
    with common._output_lock(target), pytest.raises(ValueError, match="locked"):
        mx.detect(make_grid_da(), baseline=mx.FixedBaseline(), clim_out=target)
    assert not target.exists()


def test_post_verify_replacement_retains_backup_and_rolls_back_pair(tmp_path):
    a, b, x, y, other = [tmp_path / name for name in ("a", "b", "x", "y", "other")]
    for path in (a, b, x, y, other):
        path.write_text(path.name)
    with pytest.raises(OSError, match="destination changed"):
        common.publish_staged_outputs([(x, a), (y, b)], verify=lambda: other.replace(a))
    assert a.read_text() == "other" and b.read_text() == "b"
    assert next(tmp_path.glob(".a.old.*")).read_text() == "a"


def test_foreign_directory_appears_after_preflight(tmp_path):
    stage, target = tmp_path / "stage.zarr", tmp_path / "out.zarr"
    common.validate_save_target(target)
    stage.mkdir()
    target.mkdir()
    (target / "unrelated").write_text("keep")
    with pytest.raises(FileExistsError, match="foreign"):
        common.publish_staged_outputs([(stage, target)])
    assert (target / "unrelated").read_text() == "keep"


def test_delete_shards_skips_replaced_primary_and_companion(tmp_path, monkeypatch):
    out, clim = tmp_path / "merged.parquet", tmp_path / "clim.zarr"
    shards, companions = [], []
    da = make_grid_da()
    for i in range(2):
        with mx.detect(da, out=out, clim_out=clim, shard=(i, 2), baseline=mx.FixedBaseline()) as result:
            shards.append(result.out_path)
            companions.append(Path(result.metadata["clim_out"]))

    def replace_after_publication(pairs):
        common.publish_staged_outputs(pairs)
        for target in (shards[0], companions[1] / "zarr.json"):
            stage = tmp_path / "replacement"
            stage.write_bytes(b"new")
            stage.replace(target)

    monkeypatch.setattr(merge, "publish_staged_outputs", replace_after_publication)
    with pytest.warns(UserWarning, match="changed during merge") as caught:
        mx.merge_shards(shards, out, clim_out=clim, delete_shards=True)
    assert len(caught) == 2
    assert shards[0].read_bytes() == (companions[1] / "zarr.json").read_bytes() == b"new"
    assert not shards[1].exists() and not companions[0].exists()


def test_region_save_uses_worker_slice_and_resume_rejects_chunk_loss(tmp_path, grid):
    store = mx.init_zarr_output(grid, tmp_path / 'regions.zarr', shard_count=2, **OPTIONS)
    options = dict(out=store, shard=(1, 2), zarr_region=True, **OPTIONS)
    for resume in (False, True):
        with mx.detect(grid, resume=resume, **options) as result:
            assert bool(result.metadata.get('resumed')) == resume
            np.testing.assert_array_equal(result.intensity_ts.lat, result.events.spatial_coords['lat'])
            with mx.open(result.save(tmp_path / 'worker.nc')) as saved:
                np.testing.assert_array_equal(saved.intensity_ts.lat, grid.lat[2:])
                np.testing.assert_allclose(saved.intensity_ts, grid[:, 2:].transpose('lat', 'lon', 'time'))
    marker = json.loads(shard_marker_path(store, 1, 2).read_text())
    assert set(marker['grid_chunks']) == {'intensity_ts', 'intensity_high_ts'}
    key, size = marker['grid_chunks']['intensity_ts'][0]
    chunk = store / key
    assert chunk.stat().st_size == size and key.startswith('intensity_ts/c/1/')
    root = zarr.open_group(store, mode='r')
    bounds = region_plan(root)[1]
    original = tmp_path / 'chunk'
    chunk.rename(original)
    chunk.symlink_to(original)
    assert verified_marker(store, root.attrs, bounds) is None
    chunk.unlink()
    chunk.write_bytes(b'')
    assert verified_marker(store, root.attrs, bounds) is None
    chunk.unlink()
    with mx.detect(grid, resume=True, **options) as result:
        assert not result.metadata.get('resumed') and chunk.is_file()


@pytest.mark.parametrize('change_shape', [True, False])
def test_save_rejects_mismatched_grids(tmp_path, grid, change_shape):
    with mx.detect(grid, **OPTIONS) as result:
        arr = result.intensity_ts
        result.intensity_ts = arr.isel(lat=slice(1)) if change_shape else arr.assign_coords(lat=arr.lat + 1)
        with pytest.raises(ValueError, match='spatial shape or coordinates'):
            result.save(tmp_path / 'mismatch.nc')


def test_region_init_resolves_squeeze_alias(tmp_path, grid):
    da = grid.rename(lat='latitude', lon='longitude')
    options = dict(region={'lat': [0, 0]}, squeeze_singleton='lat', **OPTIONS)
    path = mx.init_zarr_output(da, tmp_path / 'region.zarr', shard_count=2, **options)
    with mx.detect(da, out=path, zarr_region=True, shard=(0, 2), **options) as result:
        assert result.intensity_ts.dims == ('longitude', 'time')


def test_merge_aborts_when_shard_replaced_before_row_copy(tmp_path, grid):
    shards, clims = _write_shards(tmp_path, grid)
    dest, clim_dest = tmp_path / "merged.parquet", tmp_path / "merged_clim.nc"
    real_stage = merge._stage_merge

    def replace_then_stage(*args, **kwargs):
        pq.write_table(pq.read_table(shards[0]).slice(0, 1), shards[0])  # replaced after identities were captured
        return real_stage(*args, **kwargs)

    with pytest.MonkeyPatch.context() as monkey:
        monkey.setattr(merge, "_stage_merge", replace_then_stage)
        with pytest.raises(ValueError, match="changed during merge"):
            merge.merge_shards(shards, dest, clim_out=clim_dest)
    assert not dest.exists() and not clim_dest.exists()
    assert not [p for p in tmp_path.iterdir() if p.name.startswith(".")]


def test_merged_catalog_offsets_match_per_shard_counts(tmp_path, grid, monkeypatch):
    shards, _ = _write_shards(tmp_path, grid)
    dest = tmp_path / "merged.parquet"
    merge.merge_shards(shards, dest)
    real_diff = np.diff

    def blockwise_only(a, *args, **kwargs):
        assert a.size <= shard_catalog._COUNT_BLOCK_PIXELS + 2, "full-grid np.diff allocated"
        return real_diff(a, *args, **kwargs)

    monkeypatch.setattr(shard_catalog, "_COUNT_BLOCK_PIXELS", 5)  # the 12-pixel grid spans several blocks
    monkeypatch.setattr(shard_catalog.np, "diff", blockwise_only)
    merged = mx.open(dest).events.grid_offsets
    per_shard = [mx.open(s).events.grid_offsets for s in shards]
    expected = np.concatenate([[0], np.concatenate([real_diff(m) for m in per_shard])]).cumsum()
    assert np.array_equal(merged, expected)


@pytest.mark.parametrize("kind", ["out", "clim_out"])
def test_standalone_zarr_resume_rejects_missing_grid_chunk(tmp_path, grid, kind):
    paths = dict(out=tmp_path / "s.zarr") if kind == "out" else dict(out=tmp_path / "s.parquet", clim_out=tmp_path / "c.zarr")
    options = {**OPTIONS, "baseline": mx.FixedBaseline()} if kind == "clim_out" else OPTIONS
    with mx.detect(grid, resume=True, shard=(0, 1), **paths, **options) as first:
        store = Path(first.out_path if kind == "out" else first.metadata["clim_out"])
    chunk = _chunk_file(store / "lat")  # a coordinate chunk: metadata-only verification never reads it
    chunk.unlink()
    with mx.detect(grid, resume=True, shard=(0, 1), **paths, **options) as second:
        assert not second.metadata.get("resumed")
    assert chunk.is_file(), "missing chunk was not recomputed"


def test_region_completion_rejects_marker_hash_and_companion_row_mismatch(tmp_path, grid):
    store = mx.init_zarr_output(grid, tmp_path / 'regions.zarr', shard_count=2, **OPTIONS)
    companions = []
    for i in range(2):
        with mx.detect(grid, out=store, shard=(i, 2), zarr_region=True, **OPTIONS) as result:
            companions.append(Path(result.metadata['zarr_region_events_path']))

    def inspect():
        root = zarr.open_group(store, mode='r')
        return inspect_zarr_shards(root, store)
    assert inspect()['status'] == 'complete'
    marker_path = shard_marker_path(store, 0, 2)
    marker = json.loads(marker_path.read_text())
    marker_path.write_text(json.dumps({**marker, 'shard_config_hash': '0' * 64}))
    report = inspect()
    assert report['status'] == 'incomplete' and report['mismatched_shards'] == [0, 1], 'inconsistent shard_config_hash accepted'
    marker_path.write_text(json.dumps(marker))
    assert inspect()['status'] == 'complete'
    table = pq.read_table(companions[1])
    pq.write_table(table.slice(0, table.num_rows - 1), companions[1])
    marker_path = shard_marker_path(store, 1, 2)
    marker = json.loads(marker_path.read_text())
    marker_path.write_text(json.dumps({**marker, 'companion_size': companions[1].stat().st_size, 'companion_sha256': zarr_mod.file_sha256(companions[1])}))
    report = inspect()
    assert report['status'] == 'incomplete' and report['mismatched_shards'] == [1], 'tampered companion row count accepted'


@pytest.mark.parametrize('name', ['lat+', 'a['])
def test_zarr_resume_literal_dimension(tmp_path, grid, name):
    data = grid.rename(lat=name)
    for repeat in (False, True):
        with mx.detect(data, out=tmp_path / 's.zarr', resume=True, shard=(0, 1), **OPTIONS) as result:
            assert bool(result.metadata.get('resumed')) == repeat


@pytest.mark.parametrize('coord', ['lat', 'lon', 'time'])
def test_shared_zarr_missing_coordinate(tmp_path, grid, coord):
    store = mx.init_zarr_output(grid, tmp_path / 's.zarr', shard_count=2, **OPTIONS)
    for i in range(2):
        with mx.detect(grid, out=store, shard=(i, 2), zarr_region=True, **OPTIONS):
            pass
    _chunk_file(store / coord).unlink()
    with pytest.raises(ValueError, match='coordinate'):
        mx.open(store)


def test_f03_resume_rejects_incomplete_detrended_clim_parquet_primary(tmp_path: Path) -> None:
    da = _daily_sst(trend=0.005)
    base = mx.DetrendedBaseline(method="linear", start="2000", end="2002")
    out_pq = tmp_path / "events.parquet"
    clim_zarr = tmp_path / "clim.zarr"

    r0 = mx.detect(
        da,
        baseline=base,
        shard="0/2",
        out=out_pq,
        clim_out=clim_zarr,
        return_clim=True,
        return_valid_count=True,
    )
    shard_clim = Path(r0.metadata["clim_out"])
    r0.close()

    # Valid resume succeeds.
    r1 = mx.detect(
        da,
        baseline=base,
        shard="0/2",
        out=out_pq,
        clim_out=clim_zarr,
        return_clim=True,
        return_valid_count=True,
        resume=True,
    )
    assert r1.metadata.get("resumed") is True
    r1.close()

    # Delete a required replay column (`trend_scale`): resume must reject & recompute.
    shutil.rmtree(shard_clim / "trend_scale")
    r2 = mx.detect(
        da,
        baseline=base,
        shard="0/2",
        out=out_pq,
        clim_out=clim_zarr,
        return_clim=True,
        return_valid_count=True,
        resume=True,
    )
    assert not r2.metadata.get("resumed")
    r2.close()
    assert (shard_clim / "trend_scale").is_dir()

    # Remove required replay attribute (`trend_time_origin`): resume must reject & recompute.
    root = zarr.open_group(str(shard_clim), mode="r+")
    del root.attrs["trend_time_origin"]
    r3 = mx.detect(
        da,
        baseline=base,
        shard="0/2",
        out=out_pq,
        clim_out=clim_zarr,
        return_clim=True,
        return_valid_count=True,
        resume=True,
    )
    assert not r3.metadata.get("resumed")
    r3.close()


def test_f05_damaged_modern_zarr_manifest_rejected(tmp_path: Path) -> None:
    da = _daily_sst()
    base = mx.FixedBaseline('2000', '2002')
    store = tmp_path / 'damaged.zarr'
    mx.init_zarr_output(da, store, shard_count=2, baseline=base, return_clim=True)
    root = zarr.open_group(str(store), mode='r+')
    del root.attrs['run_id']
    with pytest.raises(ValueError, match='not initialized|invalid run_id|manifest'):
        inspect_zarr_shards(zarr.open_group(str(store), mode='r'), store)
    with pytest.raises(ValueError):
        mx.open(store)
