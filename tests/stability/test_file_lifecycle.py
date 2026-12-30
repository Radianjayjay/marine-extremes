from __future__ import annotations

import gc
import os
from pathlib import Path

import numpy as np
import pytest

import marine_extremes as mx
from marine_extremes import streaming as streaming_mod
from tests.support.multifile import _write_mf_grid
from tests.support.synthetic import make_grid


@pytest.mark.skipif(not Path("/proc/self/fd").is_dir(), reason="requires Linux /proc/self/fd")
def test_multifile_end_to_end_lifecycle_and_failure_paths_leak_no_fds(tmp_path: Path) -> None:
    da = make_grid(n_years=2, n_lat=3, n_lon=4)
    d_dir = tmp_path / "lifecycle"
    d_dir.mkdir()
    nt = da.sizes["time"]
    boundaries = [0, nt // 3, 2 * nt // 3, nt]
    for i in range(3):
        da.isel(time=slice(boundaries[i], boundaries[i + 1])).to_dataset(name="sst").to_netcdf(
            d_dir / f"part_{i}.nc"
        )

    bad_dir = tmp_path / "bad_lifecycle"
    bad_dir.mkdir()
    _write_mf_grid(bad_dir / "a.nc", [0, 1], values=np.ones((2, 2, 2)))
    _write_mf_grid(bad_dir / "b.nc", [2, 1], values=np.ones((2, 2, 2)))

    def fd_count() -> int:
        return len(os.listdir("/proc/self/fd"))

    gc.collect()
    baseline_fds = fd_count()
    for _ in range(3):
        ds_life, _ = streaming_mod.open_path_dataset(str(d_dir / "*.nc"))
        try:
            window = ds_life["sst"].isel(time=slice(5, 10)).values
            assert window.shape == (5, 3, 4)
        finally:
            ds_life.close()
        gc.collect()
        assert fd_count() == baseline_fds

        with mx.detect(
            str(d_dir / "*.nc"),
            var="sst",
            event="high",
            baseline=mx.FixedBaseline("2001-01-01", "2002-12-31"),
            return_valid_count=True,
        ) as res:
            assert len(res.events) > 0
        gc.collect()
        assert fd_count() == baseline_fds

        with pytest.raises(KeyError):
            streaming_mod.open_data_input(str(d_dir / "*.nc"), var="does_not_exist")
        gc.collect()
        assert fd_count() == baseline_fds

        with pytest.raises(ValueError, match="Invalid time coordinate|strictly increasing"):
            streaming_mod.open_path_dataset(str(bad_dir / "*.nc"))
        gc.collect()
        assert fd_count() == baseline_fds


def test_pool_spawn_failure_falls_back_to_serial_probe(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    paths = [_write_mf_grid(tmp_path / f"s{i:02d}.nc", [i], values=np.full((1, 2, 2), float(i))) for i in range(65)]
    streaming_mod._PROBE_CACHE.clear()

    pool_calls = []
    monkeypatch.setenv("SLURM_CPUS_PER_TASK", "2")

    class _BrokenPool:
        def __init__(self, *args, **kwargs):
            pool_calls.append(kwargs["max_workers"])
            raise OSError("spawn failed")

    monkeypatch.setattr(streaming_mod.concurrent.futures, "ProcessPoolExecutor", _BrokenPool)
    ds, _ = streaming_mod.open_path_dataset(paths)
    try:
        assert ds.sizes["time"] == 65
        assert pool_calls == [2]
        np.testing.assert_array_equal(ds["sst"].isel(time=[0, 31]).values[:, 0, 0], [0.0, 31.0])
    finally:
        ds.close()


def test_native_read_holds_xarray_lock_and_fallback_releases_it(tmp_path, monkeypatch):
    from xarray.backends.locks import HDF5_LOCK

    path = _write_mf_grid(tmp_path / "a.nc", [0])
    locked = []

    class FailingReader:
        @staticmethod
        def Dataset(*args):
            locked.append(HDF5_LOCK.locked())
            raise RuntimeError("use fallback")

    with streaming_mod.open_path_dataset([path])[0] as ds:
        monkeypatch.setattr(streaming_mod, "_netCDF4", FailingReader)
        np.testing.assert_array_equal(ds.sst.values, np.ones((1, 2, 2)))
    assert locked == [True]


def test_unguarded_script_runs_once(tmp_path):
    import subprocess
    import sys

    for i in range(65):
        _write_mf_grid(tmp_path / f"{i}.nc", [i])
    script = tmp_path / "caller.py"
    script.write_text("""
from pathlib import Path
import marine_extremes as mx
from marine_extremes.streaming import open_path_dataset
with open("runs", "a") as f:
    f.write("x")
paths = sorted(Path(".").glob("*.nc"))
with open_path_dataset(paths)[0] as ds, mx.open_spool(ds.sst) as handle:
    assert ds.sizes["time"] == 65
""")
    proc = subprocess.run([sys.executable, "-Wdefault", script], cwd=tmp_path, timeout=90, check=True,
                          env=dict(os.environ, MX_SPOOL_WORKERS="2", SLURM_CPUS_PER_TASK="2"),
                          capture_output=True, text=True)
    assert "fork()" not in proc.stderr
    assert (tmp_path / "runs").read_text() == "x"
