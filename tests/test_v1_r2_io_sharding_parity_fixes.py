"""Round-two IO, sharding and parity-tool regressions (R2-15 .. R2-23)."""

import csv
import dataclasses
import importlib.util
import json
import math
import os
import re
import shutil
import sys
from pathlib import Path

import netCDF4
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pytest
import xarray as xr
import zarr

import marine_extremes as mx
from conftest import make_grid_da
from marine_extremes import catalog as catalog_mod
from marine_extremes import runtime as runtime_mod
from marine_extremes import streaming as streaming_mod
from marine_extremes.io import common
from marine_extremes.io import zarr as zarr_mod
from marine_extremes.io.zarr import _ZarrWriter, inspect_zarr_shards, shard_marker_path
from marine_extremes.sharding import catalog as shard_catalog
from marine_extremes.sharding import merge
from marine_extremes.streaming import iter_spatial_tiles

OPTIONS = dict(
    baseline=mx.FixedThreshold(0), return_clim=False, return_intensity_ts=True, return_daily_category_ts=False
)
# FixedBaseline produces a climatology, so ``clim``/``doy``/``year`` outputs exist to collide with.
CLIM_OPTIONS = {**OPTIONS, "baseline": mx.FixedBaseline(), "return_clim": True}


@pytest.fixture
def grid():
    return make_grid_da(shape=(4, 3)).isel(time=slice(12)).assign_coords(lat=np.arange(4))


@pytest.fixture(scope="module")
def parity():
    spec = importlib.util.spec_from_file_location(
        "verify_parity_r2", Path(__file__).resolve().parents[1] / "benchmarks" / "verify_parity.py"
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # dataclasses resolve their module through sys.modules
    spec.loader.exec_module(module)
    return module


def _chunk_file(var_dir: Path) -> Path:
    files = [p for p in (var_dir / "c").iterdir() if p.is_file()]  # chunk payloads only, never zarr.json
    assert files, f"no chunks under {var_dir}"
    return sorted(files)[0]


# -- R2-15: stale sweep must spare live stages -------------------------------------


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


# -- R2-16: merge must not combine replaced shards ---------------------------------


def _write_shards(tmp_path, grid):
    shards, clims = [], []
    for i in range(2):
        with mx.detect(grid, out=tmp_path / f"s{i}.parquet", clim_out=tmp_path / f"c{i}.nc", shard=(i, 2),
                       baseline=mx.FixedBaseline(), **{k: v for k, v in OPTIONS.items() if k != "baseline"}) as result:
            shards.append(Path(result.out_path))
            clims.append(Path(result.metadata["clim_out"]))
    return shards, clims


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


# -- R2-17: standalone resume / shared store completion ---------------------------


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
    store = mx.init_zarr_output(grid, tmp_path / "regions.zarr", shard_count=2, **OPTIONS)
    companions = []
    for i in range(2):
        with mx.detect(grid, out=store, shard=(i, 2), zarr_region=True, **OPTIONS) as result:
            companions.append(Path(result.metadata["zarr_region_events_path"]))

    def inspect():
        root = zarr.open_group(store, mode="r")
        return inspect_zarr_shards(root, store)

    assert inspect()["status"] == "complete"

    marker_path = shard_marker_path(store, 0, 2)
    marker = json.loads(marker_path.read_text())
    marker_path.write_text(json.dumps({**marker, "shard_config_hash": "0" * 64}))
    report = inspect()
    assert report["status"] == "incomplete" and report["mismatched_shards"] == [0, 1], "inconsistent shard_config_hash accepted"
    marker_path.write_text(json.dumps(marker))
    assert inspect()["status"] == "complete"

    table = pq.read_table(companions[1])
    pq.write_table(table.slice(0, table.num_rows - 1), companions[1])
    marker_path = shard_marker_path(store, 1, 2)
    marker = json.loads(marker_path.read_text())
    # Keep the size/digest consistent so only the recorded n_events can disagree with the Parquet footer.
    marker_path.write_text(json.dumps({
        **marker, "companion_size": companions[1].stat().st_size, "companion_sha256": zarr_mod.file_sha256(companions[1]),
    }))
    report = inspect()
    assert report["status"] == "incomplete" and report["mismatched_shards"] == [1], "tampered companion row count accepted"


# -- R2-18: spatial dims colliding with outputs ------------------------------------


@pytest.mark.parametrize(
    ("rename", "options"),
    [
        ({"lat": "doy"}, CLIM_OPTIONS),
        ({"lat": "year"}, {**CLIM_OPTIONS, "baseline": mx.MovingBaseline(window_years=2, center=True, boundary="clamp")}),
        ({"lat": "clim"}, CLIM_OPTIONS),
        ({"lat": "intensity_ts"}, OPTIONS),
    ],
)
def test_colliding_spatial_dim_rejected_upfront(grid, rename, options):
    with pytest.raises(ValueError, match="collide with output variable or dimension names"):
        mx.detect(grid.rename(**rename), **options)


def test_to_dataset_rejects_colliding_spatial_dim(grid):
    with mx.detect(grid, **CLIM_OPTIONS) as result:
        colliding = dataclasses.replace(result, intensity_ts=result.intensity_ts.rename(lat="clim"))
        with pytest.raises(ValueError, match="collide with output variable names"):
            colliding.to_dataset()


# -- R2-19: reserved spatial dim names ---------------------------------------------


@pytest.mark.parametrize("fmt", ["mat_detectc", "feather"])
def test_reserved_spatial_dim_reopens(tmp_path, grid, fmt):
    renamed = grid.rename(lon="pixel")
    out = tmp_path / ("events.mat" if fmt == "mat_detectc" else "events.feather")
    with mx.detect(renamed, out=out, out_format=fmt, **OPTIONS):
        pass
    reopened = mx.open(out)
    assert reopened.events.spatial_dims == ("lat", "pixel")
    assert set(reopened.events.spatial_coords["pixel"].tolist()) <= set(np.asarray(renamed["pixel"].values).tolist())


def test_netcdf_event_table_keeps_reserved_long_string_coords(tmp_path, grid):
    lat_vals = [f"station-{i}-" + "é" * 130 for i in range(4)]  # > 256 UTF-8 bytes each
    da = grid.assign_coords(lat=np.array(lat_vals)).rename(lat="event_type", lon="coord_event_type")
    out = tmp_path / "e.nc"
    with mx.detect(da, out=out, **OPTIONS):
        pass
    reopened = mx.open(out)
    assert reopened.events.spatial_dims == ("event_type", "coord_event_type")
    assert reopened.events.spatial_coords["event_type"].tolist() == lat_vals
    table = reopened.events.to_arrow()  # the /events string columns are sized per event-table column name
    assert set(table["coord_event_type"].to_pylist()) == set(lat_vals)
    assert set(table["coord_coord_event_type"].to_pylist()) == set(np.asarray(da.coord_event_type.values).tolist())


# -- R2-20: CSV column mapping and strict booleans ---------------------------------


def test_csv_round_trips_coord_escaped_dims(tmp_path, grid):
    da = grid.rename(lat="x", lon="coord_x")
    out = tmp_path / "e.csv"
    with mx.detect(da, out=out, out_format="csv", **OPTIONS):
        pass
    reopened = mx.open(out)
    assert reopened.events.spatial_dims == ("x", "coord_x")
    coords = reopened.events.spatial_coords
    assert coords["x"].tolist() == np.asarray(da.x.values).tolist()
    assert coords["coord_x"].tolist() == np.asarray(da.coord_x.values).tolist()


@pytest.mark.parametrize("bad_token", ["", "yes", "1.0"])
def test_csv_string_stations_and_invalid_boolean_token(tmp_path, grid, bad_token):
    stations = ["001", "NA", "10", "5"]
    out = tmp_path / "e.csv"
    with mx.detect(grid.assign_coords(lat=stations), out=out, out_format="csv", **OPTIONS):
        pass
    assert mx.open(out).events.spatial_coords["lat"].tolist() == stations

    with out.open(newline="") as fh:
        rows = list(csv.reader(fh))
    col = rows[0].index("truncated_start")
    assert rows[1][col] in ("True", "False", "true", "false", "1", "0")
    rows[1][col] = bad_token
    with out.open("w", newline="") as fh:
        csv.writer(fh).writerows(rows)
    with pytest.raises(ValueError, match="invalid boolean token"):
        mx.open(out)


# -- R2-21: blockwise CSR validation and filtered iteration ------------------------


def test_row_runs_and_iter_filtered_match_full_scan(tmp_path, grid):
    with mx.detect(grid, out=tmp_path / "e.parquet", **OPTIONS):
        pass
    cat = mx.open(tmp_path / "e.parquet").events
    n = cat.n_pixels
    masks = {
        "sparse": np.arange(n) % 3 == 0,
        "dense": np.arange(n) % 3 != 0,
        "single": np.arange(n) == n // 2,
        "empty": np.zeros(n, dtype=bool),
        "all": np.ones(n, dtype=bool),
        "random": np.random.default_rng(0).random(n) < 0.5,
    }
    for name, mask in masks.items():
        expected = np.zeros(int(cat.grid_offsets[-1]), dtype=bool)
        for pix in np.flatnonzero(mask):
            expected[cat.grid_offsets[pix] : cat.grid_offsets[pix + 1]] = True
        covered = np.zeros(expected.size, dtype=bool)
        for start, stop in cat._row_runs(mask):
            covered[start:stop] = True
        assert np.array_equal(covered, expected), name

    table = cat.to_arrow()
    pixels = table["pixel_idx"].to_numpy()
    for lat_limit in ([1, 2], [0, 0], [3, 3], [0, 3]):
        mask = (pixels // 3 >= lat_limit[0]) & (pixels // 3 <= lat_limit[1])
        frames = list(cat.iter_filtered(columns=["pixel_idx"], region={"lat": lat_limit}))
        got = pd.concat(frames)["pixel_idx"].to_numpy() if frames else np.array([], dtype=np.int64)
        assert np.array_equal(np.sort(got), np.sort(pixels[mask])), lat_limit


def test_offset_validation_catches_errors_beyond_block_boundary():
    block = catalog_mod._CSR_BLOCK_PIXELS
    n_pixels = 2 * block + 2
    offsets = np.zeros(n_pixels + 1, dtype=np.int64)
    offsets[block + 5 :] = -1
    with pytest.raises(ValueError, match=re.escape(f"got -1 at index {block + 5}")):
        catalog_mod._validate_csr_offsets_structure(offsets, n_pixels)
    offsets = np.arange(n_pixels + 1, dtype=np.int64)
    offsets[block + 7] = 0
    with pytest.raises(ValueError, match="monotonically non-decreasing"):
        catalog_mod._validate_csr_offsets_structure(offsets, n_pixels)
    offsets = np.arange(n_pixels + 1, dtype=np.uint64)
    offsets[block + 9] = np.uint64(2**63)
    with pytest.raises(ValueError, match="exceeding int64 max"):
        catalog_mod._validate_csr_offsets_structure(offsets, n_pixels)


# -- R2-22: save() tile budget -----------------------------------------------------


@pytest.mark.parametrize(("auto_limit", "expected"), [(10 * 2**30, 2**29), (64 * 2**20, 64 * 2**20)])
def test_save_tile_budget_skips_event_dirs_and_caps(tmp_path, grid, monkeypatch, auto_limit, expected):
    seen = {}

    def fake_estimate(mem_bytes, *args, **kwargs):
        seen.update(mem_bytes=mem_bytes, args=args)
        return 4

    monkeypatch.setattr(streaming_mod, "estimate_max_tile_pixels", fake_estimate)
    monkeypatch.setattr(runtime_mod, "parse_memory_limit", lambda spec: auto_limit if spec == "auto" else 2**29)
    with mx.detect(grid, **OPTIONS) as result:
        result.save(tmp_path / "copy.zarr")
    assert seen["args"][0] == 0  # n_event_dirs: save() streams events instead of detecting them
    assert seen["mem_bytes"] == expected
    assert (tmp_path / "copy.zarr").is_dir()


# -- R2-23: verify_parity hardening ------------------------------------------------


@pytest.mark.parametrize("tol", [math.nan, math.inf, -1.0, -math.inf])
def test_verify_parity_rejects_bad_tolerance(parity, tol):
    for name in ("atol", "rtol"):
        with pytest.raises(ValueError, match=f"{name} must be finite and non-negative"):
            parity.verify_parity("a", "b", **{name: tol})


@pytest.mark.parametrize("flag", ["--atol", "--rtol"])
def test_verify_parity_cli_rejects_bad_tolerance(parity, flag):
    assert parity.main(["a.nc", "b.nc", flag, "nan"]) == 2


def _write_packed_coord(path, add_offset, payload=(1, 2, 3)):
    with netCDF4.Dataset(path, "w") as nc:
        nc.createDimension("lon", len(payload))
        var = nc.createVariable("lon", "i2", ("lon",))
        var.scale_factor, var.add_offset = np.float32(0.5), np.float32(add_offset)
        var[:] = np.asarray(payload, dtype=np.int16)


def test_verify_parity_compares_packed_coords(parity, tmp_path):
    a, b, c = (tmp_path / f"{name}.nc" for name in "abc")
    _write_packed_coord(a, 0.0)
    _write_packed_coord(b, 5.0)  # identical int16 payload, different add_offset
    _write_packed_coord(c, 0.0, payload=(1, 2, 4))  # identical packing, one raw value differs
    coords = [xr.open_dataset(p, mask_and_scale=False).coords for p in (a, b, c)]

    diag = parity._Diagnostics()
    parity._compare_coords(coords[0], coords[1], diag, "grid_coords", 1024)
    assert diag.first_diff["column"] == "lon:decoding"

    diag = parity._Diagnostics()
    parity._compare_coords(coords[0], coords[2], diag, "grid_coords", 1024)
    assert diag.diff_count == 1 and diag.first_diff["index"] == 2


def test_verify_parity_integer_coords_compare_exactly(parity):
    big = 2**53
    diag = parity._Diagnostics()
    parity._compare_spatial_coords({"station": np.array([big, big + 1], dtype=np.int64)},
                                   {"station": np.array([big, big], dtype=np.int64)}, diag)
    assert diag.diff_count == 1
    assert (diag.first_diff["index"], diag.first_diff["ref"], diag.first_diff["cand"]) == (1, big + 1, big)


@pytest.mark.parametrize("dims", [("coord_pixel", "lon"), ("pixel", "coord_pixel"), ("x_idx", "x")])
def test_csv_collision_roundtrip(tmp_path, grid, dims):
    data = grid.rename(lat=dims[0], lon=dims[1])
    path = tmp_path / "events.csv"
    with mx.detect(data, out=path, **OPTIONS):
        pass
    with mx.open(path) as result:
        assert result.events.spatial_dims == dims
        for d in dims:
            np.testing.assert_array_equal(result.events.spatial_coords[d], data[d])


@pytest.mark.parametrize("name", ["lat+", "a["])
def test_zarr_resume_literal_dimension(tmp_path, grid, name):
    data = grid.rename(lat=name)
    for repeat in (False, True):
        with mx.detect(data, out=tmp_path / "s.zarr", resume=True, shard=(0, 1), **OPTIONS) as result:
            assert bool(result.metadata.get("resumed")) == repeat


@pytest.mark.parametrize("coord", ["lat", "lon", "time"])
def test_shared_zarr_missing_coordinate(tmp_path, grid, coord):
    store = mx.init_zarr_output(grid, tmp_path / "s.zarr", shard_count=2, **OPTIONS)
    for i in range(2):
        with mx.detect(grid, out=store, shard=(i, 2), zarr_region=True, **OPTIONS):
            pass
    _chunk_file(store / coord).unlink()
    with pytest.raises(ValueError, match="coordinate"):
        mx.open(store)
