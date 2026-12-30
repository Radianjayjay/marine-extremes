from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest

import marine_extremes as mx
from marine_extremes.io import OutputSpec, open_file_writer
from tests.support.synthetic import make_grid_da


@pytest.mark.parametrize("ext", [".nc", ".mat", ".zarr"])
def test_b1_inplace_save_same_path_preserves_data(tmp_path: Path, ext: str):
    da = make_grid_da()
    p = tmp_path / f"inplace{ext}"
    r0 = mx.detect(da, baseline=("2000-01-01", "2002-12-31"), out=p)
    n_ev0 = len(r0.events)
    clim0 = r0.clim.values.copy()
    assert n_ev0 > 0
    r0.close()

    with mx.open(p) as r_lazy:
        r_lazy.save(p)

    with mx.open(p) as r_after:
        assert len(r_after.events) == n_ev0
        np.testing.assert_allclose(r_after.clim.values, clim0, equal_nan=True)
    # Zero leftover staging files
    leftovers = [f for f in tmp_path.iterdir() if ".tmp." in f.name]
    assert leftovers == []


def test_b1_failed_writer_preserves_existing_file(tmp_path: Path):
    da = make_grid_da()
    p = tmp_path / "existing.nc"
    r = mx.detect(da, baseline=("2000-01-01", "2002-12-31"), out=p)
    orig_size = p.stat().st_size
    r.close()

    spec = OutputSpec(
        spatial_dims=("lat", "lon"),
        spatial_shape=(2, 3),
        spatial_coords={"lat": np.array([10.0, 11.0]), "lon": np.array([120.0, 121.0, 122.0])},
        det_time=da.coords["time"].values,
        write_clim=True,
        write_events=True,
    )
    w = open_file_writer(p, "netcdf", spec)
    # Abort without finalize -> existing file untouched, temp file removed
    w.close()
    assert p.stat().st_size == orig_size
    assert [f for f in tmp_path.iterdir() if ".tmp." in f.name] == []


def test_b3_context_manager_and_no_fd_leak(tmp_path: Path):
    da = make_grid_da()
    nc_p = tmp_path / "fd_test.nc"
    mat_p = tmp_path / "fd_test.mat"
    with mx.detect(da, baseline=("2000-01-01", "2002-12-31"), out=nc_p) as r:
        r.save(mat_p)

    if os.path.isdir("/proc/self/fd"):
        before = len(os.listdir("/proc/self/fd"))
        for _ in range(20):
            with mx.open(nc_p, events_in_memory=True) as r1:
                assert len(r1.events) > 0
            with mx.open(mat_p, events_in_memory=True) as r2:
                assert len(r2.events) > 0
            cat = mx.EventCatalog.open(nc_p)
            assert len(cat) > 0
        after = len(os.listdir("/proc/self/fd"))
        assert after - before <= 2


def test_async_writer_overlap_order_exception_and_netcdf_guard(monkeypatch: pytest.MonkeyPatch) -> None:
    import threading
    import time as time_mod
    from types import SimpleNamespace

    from marine_extremes.execution import _can_overlap_writes, run_tiles
    from marine_extremes.streaming import iter_spatial_tiles

    class _Sink:
        fmt = "zarr"

        def __init__(self, fail_on: int | None = None):
            self.order: list[int] = []
            self.fail_on = fail_on
            self.first_write_started = threading.Event()
            self.second_compute_entered = threading.Event()
            self.overlap: list[bool] = []

        def record_tile(self, tile, active_local, cal_det, **kwargs):
            idx = len(self.order)
            if idx == 0:
                self.first_write_started.set()
                self.overlap.append(self.second_compute_entered.wait(timeout=2.0))
            if self.fail_on == idx:
                raise RuntimeError("sink boom")
            if idx == 0:
                time_mod.sleep(0.01)
            self.order.append(tile.flat_start)

    class _Prepared:
        def __init__(self, opened, sink: _Sink):
            self.ctx = SimpleNamespace(
                opened=opened, cal_det="cal", return_diagnostics=False
            )
            self.last_tile_io_sec = 0.01
            self.last_tile_prep_sec = 0.02
            self.last_tile_compute_sec = 0.03
            self._i = 0
            self._sink = sink

        def run_tile(self, tile):
            if self._i == 1:
                self._sink.first_write_started.wait(timeout=2.0)
                self._sink.second_compute_entered.set()
            self._i += 1
            return np.zeros(tile.n_pixels, dtype=np.int32), None

    opened = SimpleNamespace(spool=None, owns_spool=False)
    tiles = list(iter_spatial_tiles(("lat", "lon"), (4, 4), 4))
    assert len(tiles) == 4
    sink = _Sink()
    prepared = _Prepared(opened, sink)
    logs: list[str] = []
    io_s, prep_s, comp_s, write_s = run_tiles(
        prepared, tiles, sink, None, {}, time_mod.perf_counter(), logs.append
    )
    assert sink.order == [t.flat_start for t in tiles]
    assert sink.overlap == [True], f"expected overlapping async write, got {sink.overlap}"
    assert write_s >= 0.0 and io_s > 0.0 and prep_s > 0.0 and comp_s > 0.0
    assert logs and all("write=" in line for line in logs)
    assert not [t for t in threading.enumerate() if t.name.startswith("mx-writer")]

    # Writer exception must propagate cleanly and join the writer thread.
    bad_sink = _Sink(fail_on=1)
    bad_prepared = _Prepared(opened, bad_sink)
    with pytest.raises(RuntimeError, match="sink boom"):
        run_tiles(bad_prepared, tiles, bad_sink, None, {}, time_mod.perf_counter(), lambda _s: None)
    assert not [t for t in threading.enumerate() if t.name.startswith("mx-writer")]

    # NetCDF/MAT (HDF5-backed) writers are never overlapped because external baselines/masks may read HDF5.
    nc_sink = SimpleNamespace(fmt="netcdf")
    assert not _can_overlap_writes(nc_sink, None, opened)
    assert not _can_overlap_writes(nc_sink, None, SimpleNamespace(spool=object()))
    assert not _can_overlap_writes(SimpleNamespace(fmt="mat"), None, SimpleNamespace(spool=object()))
    assert _can_overlap_writes(SimpleNamespace(fmt="zarr"), None, opened)
    assert _can_overlap_writes(SimpleNamespace(fmt="parquet"), None, opened)
    # NetCDF clim side-writer is also never overlapped on a background thread.
    nc_clim = SimpleNamespace(_fmt="netcdf")
    assert not _can_overlap_writes(SimpleNamespace(fmt="parquet"), nc_clim, opened)
    assert not _can_overlap_writes(SimpleNamespace(fmt="parquet"), nc_clim, SimpleNamespace(spool=object()))
    monkeypatch.setenv("MX_ASYNC_WRITE", "0")
    assert not _can_overlap_writes(SimpleNamespace(fmt="zarr"), None, opened)


def test_completed_tile_arrays_released_before_next_compute():
    import time
    import weakref
    from types import SimpleNamespace

    from marine_extremes.execution import run_tiles
    from marine_extremes.streaming import iter_spatial_tiles

    refs = []

    def compute(tile):
        assert all(ref() is None for ref in refs)
        arrays = dict(events={}, anomalies=np.ones((2, 2)), diagnostic_bits=np.ones(2, "u1"), clim=np.ones(2))
        refs.extend(weakref.ref(a) for a in list(arrays.values())[1:])
        return np.arange(tile.n_pixels), arrays

    prepared = SimpleNamespace(
        ctx=SimpleNamespace(opened=SimpleNamespace(spool=None), cal_det=None, return_diagnostics=True),
        run_tile=compute, last_tile_io_sec=0, last_tile_prep_sec=0, last_tile_compute_sec=0,
    )
    sink = SimpleNamespace(fmt="netcdf", record_tile=lambda *args, **kwargs: None)
    run_tiles(prepared, list(iter_spatial_tiles(("x",), (2,), 1)), sink, None, {}, time.perf_counter(), print)
