import numpy as np
import pytest
import xarray as xr

import marine_extremes as mx


@pytest.fixture
def data():
    dates = np.arange("2000-12-26", "2001-01-09", dtype="datetime64[D]")
    values = np.ones((14, 2, 3))
    values[:7, 1, :] = 0
    return xr.DataArray(values, name="sst", dims=("time", "lon", "lat"),
                        coords={"time": dates, "lat": [20, 10, 0], "lon": [0, 1]})


BASE = mx.FixedThreshold(threshold_high=0.5)


@pytest.mark.parametrize("layout", ["yearly", "monthly", "input", "latitude"])
def test_layout(tmp_path, data, layout):
    for i, cut in enumerate([slice(None, 5), slice(5, None)]):
        data.isel(time=cut).to_netcdf(tmp_path / f"in{i}.nc")
    args = dict(data=str(tmp_path / "in*.nc"), out=tmp_path / "events.nc", baseline=BASE,
                output_layout=layout, return_diagnostics=True, detect_period=("2000-12-27", "2001-01-08"))
    if layout == "latitude":
        args["lat_chunk_size"] = 2
    assert "2 NetCDF files" in mx.plan(**args).summary()
    with mx.detect(**args) as result:
        paths = result.metadata["output_paths"]
        assert len(paths) == 2 and not args["out"].exists()
        with mx.open(paths[0]) as a, mx.open(paths[1]) as b:
            assert len(a.events) + len(b.events) == len(result.events) == 6
            axis = "lat" if layout == "latitude" else "time"
            for key in result.to_dataset().data_vars:
                joined = xr.concat([a.to_dataset()[key], b.to_dataset()[key]], dim=axis)
                xr.testing.assert_equal(joined, result.to_dataset()[key])
            if layout == "latitude":
                assert b.events.to_pandas().pixel_idx.tolist() == [0, 1]
                assert b.events.to_pandas().lat_idx.tolist() == [0, 0]
                assert b.events.grid_offsets.tolist() == [0, 1, 2]
            else:
                assert a.intensity_ts.sizes["time"] == (4 if layout == "input" else 5)
                assert a.events.to_pandas().duration.tolist() == [13] * 3
                assert b.events.to_pandas().duration.tolist() == [7] * 3
    assert not list(tmp_path.glob(".*.tmp.*"))
    with pytest.raises(FileExistsError):
        mx.detect(**args)


def test_layout_validation(data, tmp_path):
    for opts in [dict(output_layout="monthly", shard="0/2"), dict(output_layout="bad"),
                 dict(lat_chunk_size=1), dict(output_layout="latitude", lat_chunk_size=0)]:
        with pytest.raises(ValueError):
            mx.detect(data, out=tmp_path / "r.nc", baseline=BASE, **opts)
    assert not list(tmp_path.glob("*.nc"))


def test_failed_export_leaves_no_parts(tmp_path, data, monkeypatch):
    from marine_extremes.io import layout

    original = layout._copy_grids

    def fail_second(*args):
        if args[3].start:
            raise OSError("disk full")
        original(*args)

    monkeypatch.setattr(layout, "_copy_grids", fail_second)
    with pytest.raises(OSError, match="disk full"):
        mx.detect(data, out=tmp_path / "events.nc", output_layout="yearly", baseline=BASE)
    assert not list(tmp_path.glob("*.nc"))


def test_empty_part_and_side_output(tmp_path, data):
    with mx.detect(data, out=tmp_path / "events.nc", output_layout="monthly",
                   clim_out=tmp_path / "clim.nc", return_clim=True, min_duration=20) as result:
        for path in result.metadata["output_paths"]:
            with mx.open(path) as part:
                assert len(part.events) == 0
                xr.testing.assert_equal(part.clim, result.clim)
        assert (tmp_path / "clim.nc").exists()


def test_export_parts_batched_single_pass_many_parts_and_lat_split(tmp_path, monkeypatch):
    from marine_extremes.io import layout as layout_mod

    # 24 months (> 16 batch limit), with alternating empty-event months
    dates = np.arange("2000-01-01", "2002-01-01", dtype="datetime64[D]")
    vals = np.zeros((len(dates), 2, 21), dtype=np.float32)
    months = dates.astype("datetime64[M]").astype(int) % 12
    # Create events only on even months (leaves 12 months empty)
    hot = (months % 2 == 0) & ((dates.astype("datetime64[D]") - dates.astype("datetime64[M]")).astype(int) < 6)
    vals[hot, :, :] = 1.0
    da = xr.DataArray(
        vals, name="sst", dims=("time", "lon", "lat"),
        coords={"time": dates, "lon": [0.0, 1.0], "lat": np.arange(21, dtype=np.float64)},
    )

    # Track how many times non-index event columns are read during _fanout_events.
    duration_reads = 0
    orig_fanout = layout_mod._fanout_events

    class _CountingVar:
        def __init__(self, inner, is_dur):
            self._inner = inner
            self._is_dur = is_dur

        def __getitem__(self, key):
            nonlocal duration_reads
            if self._is_dur:
                duration_reads += 1
            return self._inner[key]

    class _CountingGroup:
        def __init__(self, grp):
            self._grp = grp
            self.dimensions = grp.dimensions

        def __getitem__(self, name):
            return _CountingVar(self._grp[name], name == "duration")

    def spy_fanout(src, writers, spec):
        return orig_fanout(_CountingGroup(src), writers, spec)

    monkeypatch.setattr(layout_mod, "_fanout_events", spy_fanout)

    # 1. Monthly split: 24 parts -> ceil(24/16) = 2 batches, 1 chunk (< 65536 rows) -> 2 reads of 'duration'
    with mx.detect(da, out=tmp_path / "monthly.nc", output_layout="monthly", baseline=BASE) as res_m:
        paths = res_m.metadata["output_paths"]
        assert len(paths) == 24
        assert duration_reads == 2
        total_events = 0
        empty_parts = 0
        datasets = []
        for p in paths:
            with mx.open(p) as part:
                total_events += len(part.events)
                if len(part.events) == 0:
                    empty_parts += 1
                datasets.append(part.to_dataset().load())
        assert total_events == len(res_m.events) > 0
        assert empty_parts == 12
        joined_int = xr.concat([d["intensity_ts"] for d in datasets], dim="time")
        xr.testing.assert_equal(joined_int, res_m.to_dataset()["intensity_ts"])

    # 2. Latitude split: 21 parts (> 16 batch limit) on non-outer dim 'lat'
    duration_reads = 0
    with mx.detect(
        da, out=tmp_path / "lat.nc", output_layout="latitude", lat_chunk_size=1, baseline=BASE
    ) as res_l:
        paths = res_l.metadata["output_paths"]
        assert len(paths) == 21
        assert duration_reads == 2
        total_events = 0
        datasets = []
        for p in paths:
            with mx.open(p) as part:
                total_events += len(part.events)
                df = part.events.to_pandas()
                assert set(df["lat_idx"].tolist()) == {0}
                assert part.events.grid_offsets[-1] == len(df)
                datasets.append(part.to_dataset().load())
        assert total_events == len(res_l.events)
        joined_int = xr.concat([d["intensity_ts"] for d in datasets], dim="lat")
        xr.testing.assert_equal(joined_int, res_l.to_dataset()["intensity_ts"])


def test_single_writer_uses_fanout(tmp_path, data):
    with mx.detect(data, out=tmp_path / "events.nc", output_layout="latitude", baseline=BASE) as result:
        [path] = result.metadata["output_paths"]
        with mx.open(path) as part:
            np.testing.assert_array_equal(part.events.grid_offsets, result.events.grid_offsets)
            assert len(part.events) == 6


def test_split_preflight_refuses_insufficient_descriptors(tmp_path, data, monkeypatch):
    from marine_extremes import runtime

    monkeypatch.setattr(runtime, "_nofile_limits", lambda: (8, 8))
    for run in (mx.plan, mx.detect):
        with pytest.raises(OSError, match="free file descriptors"):
            run(data, out=tmp_path / "events.nc", output_layout="monthly", baseline=BASE)
    assert not list(tmp_path.iterdir())


def test_many_targets_bounded_locks_and_rollback(tmp_path, monkeypatch):
    from marine_extremes.io import staging

    pairs = [(tmp_path / f"stage{i}", tmp_path / f"part{i}.nc") for i in range(200)]
    for stage, _ in pairs:
        stage.write_bytes(b"new")
    old = pairs[0][1]
    old.write_bytes(b"old")
    other = tmp_path / "other"
    other.write_bytes(b"competing")
    with staging._output_lock(pairs[-1][1]), pytest.raises(ValueError, match="locked"):
        staging.publish_staged_outputs(pairs)
    assert old.read_bytes() == b"old"

    def fail():
        monkeypatch.setattr(staging.time, "sleep", lambda _: pytest.fail("waited on the same destination"))
        assert len(staging._HELD_EXCLUSIVE_LOCKS) == 1
        with pytest.raises(ValueError, match="locked"):
            staging.publish_staged_outputs([(other, old)])
        raise RuntimeError("verify")

    with pytest.raises(RuntimeError, match="verify"):
        staging.publish_staged_outputs(pairs, verify=fail)
    assert old.read_bytes() == b"old"
    assert not any(dst.exists() for _, dst in pairs[1:])
    for stage, _ in pairs:
        stage.write_bytes(b"new")
    staging.publish_staged_outputs(pairs)
    assert all(dst.read_bytes() == b"new" for _, dst in pairs)


def test_split_preflight_indexes_sources_once(tmp_path, monkeypatch):
    from pathlib import Path
    from types import SimpleNamespace

    from marine_extremes.io.layout import output_parts

    resolve = Path.resolve
    calls = []

    def counted(path, *args, **kwargs):
        calls.append(path)
        return resolve(path, *args, **kwargs)

    monkeypatch.setattr(Path, "resolve", counted)
    for n in (8, 16, 32):
        manifest = SimpleNamespace(time_cum_offsets=np.arange(n + 1))
        opened = SimpleNamespace(time_dim="time", closers=[SimpleNamespace(_mx_multifile_manifest=manifest)])
        ctx = SimpleNamespace(opened=opened, cal_det=SimpleNamespace(years=np.arange(n)), det_slice=slice(None))
        args = ("input", None, tmp_path / "sst.nc", "netcdf", None, ctx)
        calls.clear()
        parts = output_parts(*args, [tmp_path / f"in{i}.nc" for i in range(n)])
        assert len(parts) == n and len(calls) <= 3 * n
    for protected in (parts[-1].path, tmp_path, parts[-1].path / "data"):
        with pytest.raises(ValueError, match="overlaps protected"):
            output_parts(*args, [protected])


@pytest.mark.parametrize("count", [1, 3])
def test_directory_contention_releases_targets_before_retry(tmp_path, monkeypatch, count):
    from marine_extremes.io import staging

    pairs = [(tmp_path / f"stage{i}", tmp_path / f"oxygen{i}.parquet") for i in range(count)]
    for stage, _ in pairs:
        stage.write_bytes(b"new")
    gate = staging._StageLock(tmp_path / "mx-publish")
    waits = []

    def release(delay):
        assert not staging._lock_path(pairs[0][1]).exists()
        waits.append(delay)
        gate.release()

    monkeypatch.setattr(staging.time, "sleep", release)
    try:
        if count == 1:
            with staging._file_lock(pairs[0][1], transient=True), pytest.raises(ValueError, match="locked"):
                staging.publish_staged_outputs(pairs)
            assert not waits
        staging.publish_staged_outputs(pairs)
        assert len(waits) == 1 and all(dst.read_bytes() == b"new" for _, dst in pairs)
    finally:
        gate.release()


def test_split_catalog_holds_combined_lock_until_close(tmp_path, data):
    import os

    from marine_extremes.io import staging

    with mx.detect(data, out=tmp_path / "events.nc", output_layout="monthly", baseline=BASE) as result:
        stage, = tmp_path.glob(".events.tmp.*.nc")
        lock = staging._lock_path(stage)
        assert lock.exists()
        os.utime(stage, (1, 1))
        staging._sweep_stale_stages(tmp_path, {("events", ".nc")}, set())
        assert stage.exists() and len(result.events.to_pandas()) == 6
    assert not stage.exists() and not lock.exists()


def test_split_stale_scans_are_bounded_per_directory(tmp_path, data, monkeypatch):
    from marine_extremes.io import staging

    sweep = staging._sweep_stale_stages
    scans = []

    def tracked(parent, targets, active):
        if parent == tmp_path:
            scans.append(targets)
        return sweep(parent, targets, active)

    monkeypatch.setattr(staging, "_sweep_stale_stages", tracked)
    counts = []
    for n in (3, 9):
        grid = data.reindex(lat=np.arange(n), method="nearest")
        scans.clear()
        with mx.detect(grid, out=tmp_path / f"events{n}.nc", output_layout="latitude",
                       lat_chunk_size=1, baseline=BASE) as result:
            paths = result.metadata["output_paths"]
            assert len(paths) == n
        counts.append(len(scans))
    assert 0 < counts[1] <= counts[0], counts


def test_existing_directory_lock_replaces_stale_target_list(tmp_path):
    from marine_extremes.io import staging

    gate = staging._lock_path(tmp_path / "mx-publish")
    gate.write_bytes(b"\0" + staging._gate_entry(tmp_path / "previous-generation.nc") * 10)
    targets = [tmp_path / f"{i}.nc" for i in range(3)]
    with staging._publication_locks({tmp_path: targets}):
        with gate.open("rb") as handle:
            handle.seek(1)
            assert handle.readlines() == [staging._gate_entry(p) for p in targets]


@pytest.mark.parametrize("count", [1, 3])
def test_disjoint_publication_outlasts_old_retry_window(tmp_path, count):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event

    from marine_extremes.io import staging

    targets = [tmp_path / f"a{i}.nc" for i in range(3)]
    pairs = [(tmp_path / f"stage{i}", tmp_path / f"b{i}.nc") for i in range(count)]
    for src, _ in pairs:
        src.write_bytes(b"new")
    started = Event()

    def write():
        started.set()
        staging.publish_staged_outputs(pairs)

    with ThreadPoolExecutor(1) as pool:
        with staging._publication_locks({tmp_path: targets}):
            task = pool.submit(write)
            assert started.wait(5)
            with pytest.raises(TimeoutError):
                task.result(timeout=1.3)
            assert not any(dst.exists() for _, dst in pairs)
        task.result(timeout=5)
    assert all(dst.read_bytes() == b"new" for _, dst in pairs)


def test_gate_wait_has_deadline_and_releases_targets(tmp_path, monkeypatch):
    from marine_extremes.io import staging

    targets = [tmp_path / f"a{i}.nc" for i in range(3)]
    other = tmp_path / "b.nc"
    elapsed = [0.0]
    monkeypatch.setattr(staging.time, "monotonic", lambda: elapsed[0])
    monkeypatch.setattr(staging.time, "sleep", lambda s: elapsed.__setitem__(0, elapsed[0] + s))
    with staging._publication_locks({tmp_path: targets}):
        with pytest.raises(ValueError, match="locked"):
            with staging._publication_locks({tmp_path: [other, targets[2], tmp_path / 'c']}):
                pytest.fail("overlapping batches")
        assert not elapsed[0]
        with pytest.raises(ValueError, match="timed out"):
            with staging._output_lock(other, transient=True):
                pytest.fail("entered during publication")
        assert 1.3 < elapsed[0] <= 60
        assert not staging._lock_path(other).exists()
    with staging._output_lock(other, transient=True):
        pass


@pytest.mark.parametrize("suffix", [b"", b'"unfinished'])
def test_unconfirmed_gate_contents_are_not_a_conflict(tmp_path, monkeypatch, suffix):
    import hashlib

    from marine_extremes.io import staging

    target = tmp_path / "old.nc"
    gate = tmp_path / "mx-publish"
    manifest = staging._gate_entry(target) + suffix
    staging._lock_path(gate).write_bytes(b"\0" + manifest)
    # A crashed writer may have left both files behind, without a live lock.
    digest = hashlib.blake2s(manifest, digest_size=16).hexdigest()
    staging._lock_path(tmp_path / f"mx-publish-{digest}").touch()
    holder = staging._StageLock(gate)
    monkeypatch.setattr(staging.time, "sleep", lambda _: holder.release())
    try:
        with staging._output_lock(target, transient=True):
            pass
    finally:
        holder.release()
