"""Round-one persistence, region worker and merge regressions."""

import base64
import json
import os
from pathlib import Path

import netCDF4
import numpy as np
import pytest
import zarr

import marine_extremes as mx
from conftest import make_grid_da
from marine_extremes.io import common
from marine_extremes.io.sinks import FileResultSink
from marine_extremes.io.tabular import _CsvAdapter, _CsvEntriesWriter
from marine_extremes.io.zarr import region_plan, shard_marker_path, verified_marker
from marine_extremes.sharding import merge

OPTIONS = dict(
    baseline=mx.FixedThreshold(0), return_clim=False, return_intensity_ts=True, return_daily_category_ts=False
)


@pytest.fixture
def grid():
    return make_grid_da(shape=(4, 3)).isel(time=slice(12)).assign_coords(lat=np.arange(4))


@pytest.mark.parametrize("ext", ["nc", "zarr"])
def test_reserved_spatial_names_and_merge_chunks(tmp_path, ext):
    da = make_grid_da(shape=(20, 2)).isel(time=slice(12)).rename(lat="events", lon="grid_offsets")
    path = tmp_path / f"merged.{ext}"
    paths = []
    for i in range(2):
        with mx.detect(da, out=path, shard=(i, 2), **OPTIONS) as result:
            paths.append(result.out_path)
    mx.merge_shards(paths, path)
    with mx.open(path) as merged:
        assert merged.events.spatial_dims == ("events", "grid_offsets")
        assert merged.events.to_arrow()["pixel_idx"].to_pylist() == list(range(40))
        assert merged.intensity_ts.encoding["chunks" if ext == "zarr" else "chunksizes"][0] == 16


def test_mat_reserved_spatial_names(tmp_path, grid):
    path = tmp_path / "reserved.mat"
    mx.detect(grid.rename(lat="events", lon="grid_offsets"), out=path, **OPTIONS).close()
    for eager in (True, False):
        with mx.open(path, events_in_memory=eager) as result:
            assert result.events.to_arrow()["coord_events"].to_pylist() == np.repeat(grid.lat.values, 3).tolist()
            np.testing.assert_array_equal(result.events.grid_offsets, np.arange(13))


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
    store = mx.init_zarr_output(grid, tmp_path / "regions.zarr", shard_count=2, **OPTIONS)
    options = dict(out=store, shard=(1, 2), zarr_region=True, **OPTIONS)
    for resume in (False, True):
        with mx.detect(grid, resume=resume, **options) as result:
            assert bool(result.metadata.get("resumed")) == resume
            np.testing.assert_array_equal(result.intensity_ts.lat, result.events.spatial_coords["lat"])
            with mx.open(result.save(tmp_path / "worker.nc")) as saved:
                np.testing.assert_array_equal(saved.intensity_ts.lat, grid.lat[2:])
                np.testing.assert_allclose(saved.intensity_ts, grid[:, 2:].transpose("lat", "lon", "time"))
    marker = json.loads(shard_marker_path(store, 1, 2).read_text())
    assert set(marker["grid_chunks"]) == {"intensity_ts", "intensity_high_ts"}
    key, size = marker["grid_chunks"]["intensity_ts"][0]
    chunk = store / key
    assert chunk.stat().st_size == size and key.startswith("intensity_ts/c/1/")
    root = zarr.open_group(store, mode="r")
    bounds = region_plan(root)[1]
    original = tmp_path / "chunk"
    chunk.rename(original)
    chunk.symlink_to(original)
    assert verified_marker(store, root.attrs, bounds) is None
    chunk.unlink()
    chunk.write_bytes(b"")
    assert verified_marker(store, root.attrs, bounds) is None
    chunk.unlink()
    with mx.detect(grid, resume=True, **options) as result:
        assert not result.metadata.get("resumed") and chunk.is_file()


@pytest.mark.parametrize("change_shape", [True, False])
def test_save_rejects_mismatched_grids(tmp_path, grid, change_shape):
    with mx.detect(grid, **OPTIONS) as result:
        arr = result.intensity_ts
        result.intensity_ts = arr.isel(lat=slice(1)) if change_shape else arr.assign_coords(lat=arr.lat + 1)
        with pytest.raises(ValueError, match="spatial shape or coordinates"):
            result.save(tmp_path / "mismatch.nc")


def test_parquet_releases_writer_offsets_before_reopen(tmp_path, grid, monkeypatch):
    close = FileResultSink.close
    sizes = []

    def record(sink):
        sizes.append(sink._offsets.size)
        close(sink)

    monkeypatch.setattr(FileResultSink, "close", record)
    with mx.detect(grid, out=tmp_path / "result.parquet", **OPTIONS) as result:
        assert sizes[0] == 0
        np.testing.assert_array_equal(result.events.grid_offsets, np.arange(13))


def test_csr_decode_bounded_across_unaligned_input_and_output_blocks(monkeypatch):
    offsets = np.random.default_rng(7).integers(0, 1 << 24, size=1_100_000, dtype=np.int64).cumsum()
    offsets[0] = 0
    encoded = common._encode_csr_counts(offsets)
    decoder = common.zlib.decompressobj()

    class BoundedDecoder:
        def decompress(self, data, max_length):
            assert 0 < max_length <= 8 << 20
            return decoder.decompress(data, max_length)

        def __getattr__(self, name):
            return getattr(decoder, name)

    monkeypatch.setattr(common.zlib, "decompressobj", BoundedDecoder)
    np.testing.assert_array_equal(common._decode_csr_counts(encoded, offsets.nbytes), offsets)


def test_csr_rejects_trailing_bytes_after_full_output_block():
    offsets = np.zeros((1 << 20) + 2, dtype=np.int64)
    raw = base64.b64decode(common._encode_csr_counts(offsets))
    with pytest.raises(ValueError, match="Trailing"):
        common._decode_csr_counts(base64.b64encode(raw + b"x"), offsets.nbytes)


def test_csv_mixed_calendar_chunks(tmp_path):
    path = tmp_path / "events.csv"
    path.write_text("date_start,date_end\n2001-02-01,2001-02-02\n2001-02-29,2001-02-30\n")
    table = _CsvAdapter.read_events(path, mem_bytes=4096)
    assert table["date_start"].to_pylist() == ["2001-02-01", "2001-02-29"]
    assert table["date_end"].to_pylist() == ["2001-02-02", "2001-02-30"]


@pytest.mark.parametrize("ext", ["npz", "mat"])
def test_persisted_cyclic_longitude(tmp_path, grid, ext):
    da = grid.isel(lat=0, drop=True).rename(lon="x").assign_coords(x=[-175, 0, 175])
    da.x.attrs["standard_name"] = "longitude"
    path = tmp_path / f"cyclic.{ext}"
    mx.detect(da, out=path, **OPTIONS).close()
    with mx.open(path) as result:
        np.testing.assert_array_equal(result.events.count_map(region={"x": [170, -170]}), [1, 0, 1])


def test_region_init_resolves_squeeze_alias(tmp_path, grid):
    da = grid.rename(lat="latitude", lon="longitude")
    options = dict(region={"lat": [0, 0]}, squeeze_singleton="lat", **OPTIONS)
    path = mx.init_zarr_output(da, tmp_path / "region.zarr", shard_count=2, **options)
    with mx.detect(da, out=path, zarr_region=True, shard=(0, 2), **options) as result:
        assert result.intensity_ts.dims == ("longitude", "time")


def test_merged_trend_sample_count_preserves_int64(tmp_path):
    da = make_grid_da()
    out, clim = tmp_path / "merged.nc", tmp_path / "clim.nc"
    shards = []
    for i in range(2):
        with mx.detect(da, baseline=mx.DetrendedBaseline(), out=out, clim_out=clim, shard=(i, 2)) as result:
            shards.append(result.out_path)
    mx.merge_shards(shards, out, clim_out=clim)
    with netCDF4.Dataset(clim) as ds:
        assert ds["trend_n_fit"].dtype == np.dtype("int64")
        np.testing.assert_array_equal(ds["trend_n_fit"][:], da.sizes["time"])


def test_csr_parity_counts_mismatches_in_bounded_blocks(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from benchmarks.verify_parity import _compare_csr, _Diagnostics

    class Catalog:
        grid_offsets = np.zeros(2_000_003, dtype=np.int64)

        def __len__(self):
            return 0

    a, b = Catalog(), Catalog()
    b.grid_offsets = a.grid_offsets.copy()
    b.grid_offsets[1_000_001:-1] = 1
    count = np.count_nonzero
    lengths = []

    def bounded(block):
        lengths.append(block.size)
        return count(block)

    diag = _Diagnostics()
    monkeypatch.setattr(np, "count_nonzero", bounded)
    _compare_csr(a, b, diag)
    assert lengths == [1_000_000, 1_000_000, 3]
    assert diag.first_diff["index"] == 1_000_001 and diag.diff_count == 1_000_001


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
        common._sweep_stale_stages(target, set())
        assert locked.exists()


def test_entries_sort_hard_memory_limit(tmp_path, grid):
    with mx.detect(grid, **OPTIONS) as result:
        writer = _CsvEntriesWriter(
            tmp_path / "entries.csv", common.OutputSpec.from_result(result, "csv_entries")[0], mem_bytes=1
        )
        with pytest.raises(MemoryError, match="memory_limit"):
            writer.write_events_table(result.events.to_arrow())
