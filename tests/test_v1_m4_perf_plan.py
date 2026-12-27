"""Bounded NetCDF reads, resource accounting and read-only planning."""

import json
from concurrent.futures import Future

import numpy as np
import pandas as pd
import pytest
import xarray as xr

import marine_extremes as mx
from marine_extremes import api, config, runtime, spool, streaming


def _grid():
    values = (np.arange(64 * 3 * 4) % 60).astype("i2").reshape(64, 3, 4)
    values[11:22] = 78
    values[25:27] = -1
    values[42:46] = -2
    return xr.DataArray(
        values, dims=("time", "lat", "lon"), name="sst",
        coords={"time": xr.date_range("2001", periods=64), "lat": [1, 2, 3], "lon": [101, 102, 103, 104]},
        attrs={"valid_range": np.array([1, 80], "i2"), "_Unsigned": "true", "_FillValue": np.int16(-1),
               "scale_factor": np.float32(0.25), "add_offset": np.float32(5)},
    )


@pytest.fixture(scope="module")
def inputs(tmp_path_factory):
    root = tmp_path_factory.mktemp("packed")
    result = {}
    for n in (1, 2, 64):
        paths = [root / f"set{n}-{n-i:02}.nc" for i in range(n)]
        for i, path in enumerate(paths):
            _grid()[i * 64 // n:(i + 1) * 64 // n].to_netcdf(
                path, encoding={"sst": {"zlib": True, "chunksizes": (1, 3, 4)}}
            )
        result[n] = paths[0] if n == 1 else paths[::-1]
    return result


@pytest.mark.parametrize("count", [1, 2, 64])
@pytest.mark.parametrize("budget", ["1MiB", "12KiB"])
def test_exact_strategies(inputs, count, budget, tmp_path, monkeypatch):
    monkeypatch.delenv("MX_SPOOL_WORKERS", raising=False)
    monkeypatch.setattr(runtime, "pool_cpu_count", lambda: 2)
    options = dict(
        event="both", baseline=mx.FixedThreshold(18, 9, 12), min_duration=2,
        memory_limit=budget, region={"lat": [1, 2], "lon": [102, 104]},
        spool_dir=tmp_path, return_diagnostics=True, return_event_category_ts=True,
    )
    with mx.detect(inputs[1], io_strategy="tile", **options) as reference:
        fields = reference.to_dataset()
        events = reference.events.to_pandas()
        assert len(events)
        for strategy in ("tile", "preread", "transpose_spool", "auto"):
            estimate = mx.plan(inputs[count], io_strategy=strategy, **options)
            with mx.detect(inputs[count], io_strategy=strategy, **options) as actual:
                xr.testing.assert_equal(fields, actual.to_dataset())
                pd.testing.assert_frame_equal(events, actual.events.to_pandas(), check_exact=True)
                for key in ("source_file_count", "io_workers", "io_strategy", "n_tiles"):
                    assert actual.metadata[key] == getattr(estimate, key)
                assert actual.metadata["timing_breakdown"]["io_strategy"] == estimate.io_strategy
                assert actual.metadata["io_reason"]
                assert estimate.source_file_count == count
                if strategy != "auto":
                    assert estimate.io_strategy == strategy
                elif budget == "1MiB":
                    assert estimate.n_tiles == 1
                    assert estimate.io_strategy == "tile"
                elif count == 64:
                    assert estimate.n_tiles > 1
                if count == 64 and strategy != "tile":
                    # B-26 enforces per-worker memory allowance (256 MiB/worker), so tiny budgets stay serial.
                    assert estimate.io_workers == 1
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("event,tails", [("high", 2), ("low", 2), ("both", 3)])
def test_resident_grid_matches_sink(event, tails):
    data = _grid().astype("float32")
    data.attrs.clear()
    opts = dict(event=event, shard="0/2", return_valid_count=True, return_diagnostics=True,
                return_event_category=True, clim_dtype="float32", intensity_dtype="float32")
    estimate = mx.plan(data, **opts)
    assert estimate.spatial_shape == (3, 4) and estimate.shard_spatial_shape == (2, 4)
    assert estimate.resident_grid_bytes == 8 * (366 * (tails * 4 + 4) + 64 * (tails * 4 + 2 + 13))
    opts["return_event_category_ts"] = opts.pop("return_event_category")
    with mx.detect(data, **opts) as result:
        assert sum(v.nbytes for v in result.to_dataset().data_vars.values()) == estimate.resident_grid_bytes
    assert estimate.estimated_peak_rss_bytes >= estimate.resident_grid_bytes + estimate.working_buffer_bytes
    assert estimate.estimated_events_bytes_range is None and estimate.events_estimate_reason
    assert "I/O strategy" in estimate.summary()
    json.dumps(estimate.to_dict())


def test_read_only_cli(inputs, tmp_path, monkeypatch, capsys):
    import xarray.backends.netCDF4_ as backend

    dest = tmp_path / "missing"
    cfg = dict(data=list(map(str, inputs[2])), var="sst", cache_dir=str(dest / "cache"),
               out=str(dest / "events.parquet"), clim_out=str(dest / "clim.nc"),
               mask={"valid_range": [6, 19], "scope": "pixel"}, region={"lat": [1, 2]})
    path = tmp_path / "config.json"
    path.write_text(json.dumps(cfg))
    before = list(streaming._PROBE_CACHE)
    original = backend.NetCDF4ArrayWrapper.__getitem__

    def guarded(self, key):
        assert self.variable_name != "sst"
        return original(self, key)

    def fail(*args, **kwargs):
        pytest.fail("unexpected field read, detection or output creation")

    monkeypatch.setattr(backend.NetCDF4ArrayWrapper, "__getitem__", guarded)
    monkeypatch.setattr(streaming, "_read_netcdf_slice", fail)
    monkeypatch.setattr(api, "run_tiles", fail)
    monkeypatch.setattr(config, "detect", fail)
    monkeypatch.setattr(api, "create_result_sink", fail)
    monkeypatch.setattr(spool, "ProcessPoolExecutor", fail)
    config.main([str(path), "--dry-run", "--json", "--shard", "0/2"])
    estimate = json.loads(capsys.readouterr().out)
    assert estimate["io_strategy"] == "transpose_spool"
    assert estimate["shard_spatial_shape"] == [1, 4]
    assert estimate["source_file_count"] == 2
    assert estimate["spool_disk_bytes"] > 0 and estimate["output_disk_bytes_est"] > 0
    config.main([str(path), "--dry-run"])
    assert "execution plan" in capsys.readouterr().out
    with pytest.raises(SystemExit, match="2"):
        config.main([str(path), "--dry-run", "--init-zarr", "--shards", "2"])
    assert list(tmp_path.iterdir()) == [path]
    assert before == list(streaming._PROBE_CACHE)


def test_quota_network_and_empty_shard(inputs, tmp_path, monkeypatch):
    host = runtime.probe_host_resources()
    host.update(hard_cap_bytes=512, auto_budget_bytes=409, avail_bytes=1024)
    monkeypatch.setattr(runtime, "probe_host_resources", lambda: host)
    monkeypatch.setattr(runtime, "is_network_filesystem", lambda path: (True, "nfs"))
    plan = mx.plan(inputs[1], io_strategy="transpose_spool", spool_dir=tmp_path / "missing")
    assert not plan.feasible and plan.tile_budget_bytes == 409
    assert all(any(keyword in msg for msg in plan.warnings) for keyword in ("R01", "network", "resident grids"))
    assert plan.recommendations and not list(tmp_path.iterdir())
    empty = mx.plan(inputs[2], shard="15/16")
    assert empty.io_reason == "empty shard" and empty.n_tiles == 0


def test_serial_fallback_and_worker_error(inputs, tmp_path, monkeypatch):
    monkeypatch.setenv("MX_SPOOL_WORKERS", "2")
    monkeypatch.setattr(runtime, "pool_cpu_count", lambda: 1)
    assert "unguarded" in mx.plan(inputs[2]).io_reason
    monkeypatch.setattr(runtime, "pool_cpu_count", lambda: 2)

    def unavailable(**kwargs):
        raise OSError("spawn unavailable")

    monkeypatch.setattr(spool, "ProcessPoolExecutor", unavailable)
    with mx.detect(inputs[2]) as result:
        assert result.metadata["io_workers"] == 1 and "spawn unavailable" in result.metadata["io_reason"]

    class BrokenReader:
        def __init__(self, **kwargs):
            pass

        def submit(self, fn, task):
            future = Future()
            future.set_exception(OSError("corrupt first slab"))
            return future

        def shutdown(self, **kwargs):
            pass

    monkeypatch.setattr(spool, "ProcessPoolExecutor", BrokenReader)
    for strategy in ("preread", "transpose_spool"):
        with pytest.raises(OSError, match="corrupt first slab"):
            mx.detect(inputs[2], io_strategy=strategy, spool_dir=tmp_path)
    assert not list(tmp_path.iterdir())


def test_invalid_time_or_science_and_cache_reuse(inputs, tmp_path):
    with pytest.raises(ValueError, match="duplicate|overlap"):
        mx.plan([inputs[1], inputs[1]])
    with pytest.raises(ValueError, match="missing calendar"):
        mx.plan(inputs[64][::2])
    with pytest.raises(ValueError, match="min_duration"):
        mx.plan(inputs[1], min_duration=0)
    with mx.open_spool(inputs[2], cache_dir=tmp_path) as handle:
        estimate = mx.plan(handle)
        assert estimate.spool_disk_bytes == 0 and estimate.source_file_count == 2
        assert "reusing" in estimate.io_reason and not handle.closed
    assert mx.plan(inputs[2], cache_dir=tmp_path).spool_disk_bytes == 0


def test_large_grid_plan_does_not_allocate_tiles_or_read_data(monkeypatch):
    host = runtime.probe_host_resources()
    host.update(hard_cap_bytes=2**30, avail_bytes=2**30)
    monkeypatch.setattr(runtime, "probe_host_resources", lambda: host)

    class HugeArray:
        shape = (30, 10_000, 10_000)
        dtype = np.dtype("float64")

        def __array__(self, *args, **kwargs):
            pytest.fail("planner attempted to materialize a field")

    estimate = mx.plan(HugeArray(), time=xr.date_range("2001", periods=30), memory_limit=512)
    assert estimate.n_tiles == 100_000_000
    assert not estimate.feasible and estimate.resident_grid_bytes > 2**30


def test_dynamic_mask_and_thread_caps(inputs, monkeypatch, tmp_path):
    monkeypatch.setattr(runtime, "pool_cpu_count", lambda: 2)
    monkeypatch.setenv("MX_SPOOL_WORKERS", "99")
    with streaming.open_path_dataset(inputs[2])[0] as ds:
        mask = mx.build_mask(data=ds.sst, valid_range=(7, 21))
        opts = dict(mask=mask, return_diagnostics=True, spool_dir=tmp_path, working_dtype="float32")
        with mx.detect(ds.sst, io_strategy="tile", **opts) as serial:
            for strategy in ["preread", "transpose_spool"]:
                with mx.detect(ds.sst, io_strategy=strategy, **opts) as parallel:
                    assert parallel.metadata["io_workers"] == 2
                    xr.testing.assert_equal(serial.to_dataset(), parallel.to_dataset())
                    pd.testing.assert_frame_equal(serial.events.to_pandas(), parallel.events.to_pandas(), check_exact=True)
    resources = runtime.probe_host_resources()
    resources["nofile_soft"] = 20
    monkeypatch.setattr(runtime, "probe_host_resources", lambda: resources)
    assert mx.plan(inputs[2]).io_workers == 1


def test_timeline_and_spool_threshold(inputs, monkeypatch):
    monkeypatch.setattr(runtime, "pool_cpu_count", lambda: 2)
    monkeypatch.setenv("MX_SPOOL_WORKERS", "2")
    opened = streaming.open_data_input(inputs[2])
    try:
        tiles = list(streaming.iter_spatial_tiles(opened.spatial_dims, opened.spatial_shape, 100))
        budget = 2 * 1024 * 1024 * 1024
        assert api.choose_io_strategy(opened, "auto", None, budget, int(budget * 0.60), tiles)[0] == "transpose_spool"
        direct = spool._plan_direct_multifile(opened, 12, np.dtype("f4"))
        direct["intersecting"].pop(0)
        with pytest.raises(ValueError, match="Gap or overlap"):
            list(spool._direct_tasks(direct, 1, 12, np.dtype("f4")))
    finally:
        opened.close()


def test_plan_moving_baseline_no_clim_matches_detect_tiles(tmp_path):
    from marine_extremes.execution import _count_shard_tiles

    t = xr.date_range("2000-01-01", periods=365 * 4, freq="D")
    da = xr.DataArray(
        np.ones((len(t), 8, 8), dtype="f4"),
        dims=("time", "lat", "lon"),
        coords={"time": t, "lat": np.arange(8.0), "lon": np.arange(8.0)},
        name="sst",
    )
    opts = dict(
        baseline=mx.MovingBaseline(window_years=3),
        return_clim=False,
        return_valid_count=False,
        return_intensity_ts=False,
        return_daily_category_ts=False,
        memory_limit="2MB",
    )
    est = mx.plan(da, **opts)
    with mx.detect(da, **opts) as res:
        assert est.n_tiles == res.metadata["timing_breakdown"]["n_tiles"]

    # Analytical O(ndim) flat-shard tile counter matches iter_shard_tiles exactly and scales to 100M tiles.
    for shape, cap, lo, hi in [
        ((5, 7), 4, 3, 31),
        ((3, 4, 5), 7, 5, 53),
        ((10, 10), 15, 0, 100),
    ]:
        tiles = list(streaming.iter_shard_tiles(("a", "b", "c")[: len(shape)], shape, cap, lo, hi))
        c, largest = _count_shard_tiles(shape, cap, lo, hi)
        assert c == len(tiles)
        assert largest == max(tile.n_pixels for tile in tiles)
    huge_count, huge_largest = _count_shard_tiles((10_000, 10_000), 1, 123, 99_999_876)
    assert huge_count == 99_999_876 - 123
    assert huge_largest == 1


@pytest.mark.parametrize("years", [0, 10])
def test_short_detection_external_reference_budget(monkeypatch, tmp_path, years):
    host = runtime.probe_host_resources()
    host.update(hard_cap_bytes=2**30, avail_bytes=2**30)
    monkeypatch.setattr(runtime, "probe_host_resources", lambda: host)
    data = xr.DataArray(np.broadcast_to(1., (5, 3600, 7200)), dims=("time", "y", "x"),
                        coords={"time": xr.date_range("2001", periods=5)})
    curve = xr.DataArray(np.ones(366), dims="doy")
    if years:
        curve = curve.expand_dims(year=np.arange(2000, 2000 + years))
    estimate = mx.plan(data, baseline=mx.ExternalClimatology(curve, curve, curve),
                       memory_limit="128MiB", out=tmp_path / "events.parquet")
    slots = 2 * years * 366 + 3 * 5 if years else 4 * 366
    assert estimate.n_tiles >= 3600 * 7200 * slots * 8 / 2**27
    assert estimate.baseline_and_mask_bytes >= 3600 * 7200 / estimate.n_tiles * slots * 8
    assert estimate.baseline_and_mask_bytes <= 2**27
    assert estimate.feasible and estimate.estimated_peak_rss_bytes <= 2**30


def test_climatology_tile_reserves_grid_and_masks(monkeypatch):
    from marine_extremes import baselines

    data = _grid().astype("f8")
    outputs = 12 * 366 * 3 * 8
    mask = xr.ones_like(data, dtype=bool)
    minimum = (2 * 64 * 8 + 16 + 366 * 3 * 8) * 3 // 2
    with pytest.raises(MemoryError, match="minimum tile"):
        mx.compute_climatology(data, mask=mask, memory_limit=outputs + mask.size + minimum - 1)

    sizes = []
    load = baselines.load_tile_as_pixels_x_time

    def record(opened, tile, *args, **kwargs):
        sizes.append(tile.n_pixels)
        return load(opened, tile, *args, **kwargs)

    monkeypatch.setattr(baselines, "load_tile_as_pixels_x_time", record)
    mx.compute_climatology(data, mask=mask, memory_limit=outputs + mask.size + minimum)
    assert sizes == [1] * 12


def test_plan_defers_lazy_scalar_ordering():
    da = pytest.importorskip("dask.array")
    from dask import delayed

    calls = []

    @delayed
    def high():
        calls.append(True)
        return np.array(1.)

    base = mx.FixedThreshold(xr.DataArray(da.from_delayed(high(), shape=(), dtype=float)), 2.)
    estimate = mx.plan(_grid(), event="both", baseline=base)
    assert not calls and any("scalar threshold" in warning for warning in estimate.warnings)
    with pytest.raises(ValueError, match="threshold_high"):
        mx.detect(_grid(), event="both", baseline=base)
    assert calls


def test_lazy_execution_layout_and_alignment(monkeypatch):
    from marine_extremes import execution

    da = pytest.importorskip("dask.array")
    data = xr.DataArray(da.zeros((5, 10000, 10000), chunks=(5, 10000, 10000)), dims=("time", "y", "x"),
                        coords={"time": xr.date_range("2001", periods=5)})
    data.encoding.update(original_shape=data.shape, preferred_chunks={"y": 1, "x": 1})
    opened = streaming.open_data_input(data)
    flat = execution._TileLayout(opened, 3, (9998, 10005))
    assert json.dumps([tile.flat_end for tile in flat]) == "[10000, 10003, 10005]"
    layout = execution._TileLayout(opened, 1, None)
    assert len(layout) == 100_000_000
    assert layout[0].flat_start == 0 and layout[-1].flat_end == len(layout)
    monkeypatch.setattr(execution, "direct_reader_limits", lambda *a, **kw: (1, 0, ""))
    monkeypatch.setattr(execution._TileLayout, "__iter__", lambda self: pytest.fail("enumerated tiles"))
    assert execution.choose_io_strategy(opened, "auto", None, 100, 1, layout)[0] == "tile"
    data.encoding["preferred_chunks"]["x"] = 2
    assert execution.choose_io_strategy(opened, "auto", None, 100, 1, layout)[0] == "preread"
