"""Tests for M3: HPC scheduler/hardware awareness, spatial sharding, lossless merge, and Zarr region writes."""

from __future__ import annotations

import json
import multiprocessing as mp
import shutil
from concurrent.futures import Future, ProcessPoolExecutor
from pathlib import Path

import netCDF4
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pytest
import xarray as xr
import yaml
import zarr

import marine_extremes as mx
import marine_extremes.api as api
from marine_extremes import _core, runtime, spool
from marine_extremes import runtime as runtime_mod
from marine_extremes.config import main as run_cli_main
from marine_extremes.io import common
from marine_extremes.io import zarr as zarr_mod
from marine_extremes.io.common import (
    _output_lock,
    publish_staged_outputs,
)
from marine_extremes.io.zarr import inspect_zarr_shards, region_plan, shard_marker_path, verified_marker
from marine_extremes.io.zarr import inspect_zarr_shards as _rc3auditfixes_inspect_zarr_shards
from marine_extremes.io.zarr import shard_marker_path as _r1ioshardingfixes_shard_marker_path
from marine_extremes.io.zarr import shard_marker_path as _r2ioshardingparityfixes_shard_marker_path
from marine_extremes.sharding import (
    ShardSpec,
    compute_shard_spatial_bounds,
    init_zarr_output,
    main_merge,
    merge,
    merge_shards,
    parse_shard,
    shard_output_path,
)
from marine_extremes.sharding import catalog as shard_catalog
from synthetic_data import _daily_sst, make_grid_da


def _make_test_grid(
    *,
    start: str = "2000-01-01",
    end: str = "2004-12-31",
    n_lat: int = 10,
    n_lon: int = 6,
    seed: int = 314,
) -> xr.DataArray:
    times = pd.date_range(start, end, freq="D")
    nt = len(times)
    doy = times.dayofyear.to_numpy(dtype=np.float64)
    seasonal = 18.0 + 4.0 * np.sin(2.0 * np.pi * doy / 365.25)
    rng = np.random.default_rng(seed)
    vals = (
        seasonal[:, None, None]
        + rng.normal(0.0, 0.9, size=(nt, n_lat, n_lon))
        + np.linspace(0.0, 0.9, nt)[:, None, None]
    ).astype(np.float32)
    # Inject clear MHW & MCS events distributed across all latitude shards
    for lat_i in range(n_lat):
        lon_i = lat_i % n_lon
        vals[100 + lat_i * 3 : 115 + lat_i * 3, lat_i, lon_i] += 6.0
        vals[450 + lat_i * 3 : 465 + lat_i * 3, lat_i, (lon_i + 1) % n_lon] -= 6.0
    # Leave row 0 pure land (all NaN) to exercise empty tiles & CATEGORY_MISSING fill
    vals[:, 0, :] = np.nan
    return xr.DataArray(
        vals,
        dims=("time", "lat", "lon"),
        coords={
            "time": times,
            "lat": np.linspace(-30.0, 30.0, n_lat, dtype=np.float64),
            "lon": np.linspace(120.0, 170.0, n_lon, dtype=np.float64),
        },
        name="sst",
        attrs={"units": "degC"},
    )


def _clear_hpc_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for var in (
        "SLURM_TMPDIR",
        "PBS_JOBFS",
        "JOBFS",
        "LOCAL_SCRATCH",
        "LSCRATCH",
        "SLURM_MEM_PER_NODE",
        "SLURM_MEM_PER_CPU",
        "SLURM_CPUS_PER_TASK",
        "SLURM_CPUS_ON_NODE",
        "SLURM_NTASKS_PER_NODE",
        "SLURM_TASKS_PER_NODE",
        "SLURM_NODEID",
        "SLURM_STEP_NUM_TASKS",
        "SLURM_PROCID",
        "SLURM_NTASKS",
        "PBS_RESC_MEM",
        "PBS_NP",
        "NCPUS",
        "RAYON_NUM_THREADS",
        "SLURM_ARRAY_TASK_ID",
        "SLURM_ARRAY_TASK_MIN",
        "SLURM_ARRAY_TASK_MAX",
        "SLURM_ARRAY_TASK_COUNT",
        "SLURM_ARRAY_TASK_STEP",
        "PBS_ARRAY_INDEX",
        "PBS_ARRAYID",
        "PBS_ARRAY_MIN",
        "PBS_ARRAY_RANGE",
        "MX_SHARD_COUNT",
        "OMPI_COMM_WORLD_RANK",
        "OMPI_COMM_WORLD_SIZE",
        "OMPI_COMM_WORLD_LOCAL_SIZE",
        "PMI_RANK",
        "PMI_SIZE",
        "PMI_LOCAL_SIZE",
    ):
        monkeypatch.delenv(var, raising=False)


# ============================================================================
# M3.1: Scheduler scratch, memory, and CPU thread awareness
# ============================================================================


def test_runtime_scheduler_scratch_priority_and_fallbacks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _clear_hpc_env(monkeypatch)
    slurm_dir = tmp_path / "slurm_tmp"
    pbs_dir = tmp_path / "pbs_jobfs"
    local_scratch = tmp_path / "local_scratch"
    fallback_tmp = tmp_path / "fallback_tmp"
    out_dir = tmp_path / "out_dir"
    for d in (slurm_dir, pbs_dir, local_scratch, fallback_tmp, out_dir):
        d.mkdir()

    monkeypatch.setattr(runtime_mod.tempfile, "gettempdir", lambda: str(fallback_tmp))
    monkeypatch.setattr(runtime_mod, "is_network_filesystem", lambda p: (False, "ext4"))
    monkeypatch.setattr(runtime_mod, "check_spool_disk_space", lambda p, n: (True, n, n * 10))

    # 1. SLURM_TMPDIR beats PBS_JOBFS, LOCAL_SCRATCH, and tempfile.gettempdir
    monkeypatch.setenv("SLURM_TMPDIR", str(slurm_dir))
    monkeypatch.setenv("PBS_JOBFS", str(pbs_dir))
    monkeypatch.setenv("LOCAL_SCRATCH", str(local_scratch))
    root, is_net, fs = runtime_mod.resolve_spool_root(None, out_dir / "ev.parquet", 1024)
    assert root == slurm_dir and is_net is False and fs == "ext4"

    # 2. If SLURM_TMPDIR is on NFS, skip to PBS_JOBFS
    monkeypatch.setattr(
        runtime_mod,
        "is_network_filesystem",
        lambda p: (True, "nfs4") if str(p).startswith(str(slurm_dir)) else (False, "xfs"),
    )
    root2, is_net2, fs2 = runtime_mod.resolve_spool_root(None, out_dir / "ev.parquet", 1024)
    assert root2 == pbs_dir and is_net2 is False and fs2 == "xfs"

    # 3. If PBS_JOBFS lacks space, skip to LOCAL_SCRATCH
    monkeypatch.setattr(
        runtime_mod,
        "check_spool_disk_space",
        lambda p, n: (False, n, 0) if str(p).startswith(str(pbs_dir)) else (True, n, n * 10),
    )
    root3, is_net3, _ = runtime_mod.resolve_spool_root(None, out_dir / "ev.parquet", 1024)
    assert root3 == local_scratch and is_net3 is False

    # 4. Nonexistent scheduler dirs fall back cleanly to tempfile.gettempdir()
    monkeypatch.setenv("SLURM_TMPDIR", str(tmp_path / "does_not_exist"))
    monkeypatch.delenv("PBS_JOBFS")
    monkeypatch.delenv("LOCAL_SCRATCH")
    root4, _, _ = runtime_mod.resolve_spool_root(None, out_dir / "ev.parquet", 1024)
    assert root4 == fallback_tmp


def test_runtime_scheduler_memory_budget(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import builtins

    _clear_hpc_env(monkeypatch)
    meminfo = tmp_path / "meminfo"
    # 64 GiB MemAvailable so scheduler limits become the binding minimum
    meminfo.write_text("MemTotal:       67108864 kB\nMemAvailable:   67108864 kB\n", encoding="ascii")
    real_open = builtins.open

    def fake_open(file, *args, **kwargs):
        if str(file) == "/proc/meminfo":
            return real_open(meminfo, *args, **kwargs)
        return real_open(file, *args, **kwargs)

    monkeypatch.setattr(builtins, "open", fake_open)
    monkeypatch.setattr(runtime_mod.Path, "read_text", lambda self, **kw: (_ for _ in ()).throw(OSError()))

    # 1. SLURM_MEM_PER_NODE (default MiB)
    monkeypatch.setenv("SLURM_MEM_PER_NODE", "4096")
    assert runtime_mod._scheduler_memory_bytes() == 4096 * 1024**2
    assert runtime_mod.parse_memory_limit("auto") == int(4096 * 1024**2 * 0.8)

    # 2. SLURM_MEM_PER_NODE with explicit suffix
    monkeypatch.setenv("SLURM_MEM_PER_NODE", "8G")
    assert runtime_mod._scheduler_memory_bytes() == 8 * 1024**3

    # 3. SLURM_MEM_PER_CPU * SLURM_CPUS_PER_TASK (when SLURM_MEM_PER_NODE unset)
    monkeypatch.delenv("SLURM_MEM_PER_NODE")
    monkeypatch.setenv("SLURM_MEM_PER_CPU", "2048")
    monkeypatch.setenv("SLURM_CPUS_PER_TASK", "4")
    assert runtime_mod._scheduler_memory_bytes() == 4 * 2048 * 1024**2
    assert runtime_mod.parse_memory_limit("auto") == int(4 * 2048 * 1024**2 * 0.8)

    # 4. PBS_RESC_MEM (bytes or suffixed)
    monkeypatch.delenv("SLURM_MEM_PER_CPU")
    monkeypatch.delenv("SLURM_CPUS_PER_TASK")
    monkeypatch.setenv("PBS_RESC_MEM", str(2 * 1024**3))
    assert runtime_mod._scheduler_memory_bytes() == 2 * 1024**3
    assert runtime_mod.parse_memory_limit("auto") == int(2 * 1024**3 * 0.8)

    monkeypatch.setenv("PBS_RESC_MEM", "3gb")
    assert runtime_mod._scheduler_memory_bytes() == 3 * 1000**3

    # 5. Tiny scheduler cap is strictly honored (R01: hard cap precedes 512 MiB floor)
    monkeypatch.setenv("PBS_RESC_MEM", "256m")
    assert runtime_mod.parse_memory_limit("auto") == int(256 * 1024**2 * 0.8)


def test_runtime_resolve_thread_count_and_configure_threads(monkeypatch: pytest.MonkeyPatch) -> None:
    _clear_hpc_env(monkeypatch)
    monkeypatch.setattr(runtime_mod.os, "cpu_count", lambda: 64)
    if hasattr(runtime_mod.os, "sched_getaffinity"):
        monkeypatch.setattr(runtime_mod.os, "sched_getaffinity", lambda pid: set(range(64)))

    # Explicit RAYON_NUM_THREADS always defers to Rayon (returns None)
    monkeypatch.setenv("RAYON_NUM_THREADS", "6")
    monkeypatch.setenv("SLURM_CPUS_PER_TASK", "12")
    assert runtime_mod.resolve_thread_count() is None

    # SLURM_CPUS_PER_TASK takes precedence over PBS_NP / NCPUS
    monkeypatch.delenv("RAYON_NUM_THREADS")
    monkeypatch.setenv("PBS_NP", "8")
    assert runtime_mod.resolve_thread_count() == 12

    monkeypatch.delenv("SLURM_CPUS_PER_TASK")
    assert runtime_mod.resolve_thread_count() == 8

    monkeypatch.delenv("PBS_NP")
    monkeypatch.setenv("NCPUS", "4")
    assert runtime_mod.resolve_thread_count() == 4

    # Affinity smaller than os.cpu_count() is detected when no scheduler vars set
    monkeypatch.delenv("NCPUS")
    if hasattr(runtime_mod.os, "sched_getaffinity"):
        monkeypatch.setattr(runtime_mod.os, "cpu_count", lambda: 16)
        monkeypatch.setattr(runtime_mod.os, "sched_getaffinity", lambda pid: {0, 1, 2})
        assert runtime_mod.resolve_thread_count() == 3
        monkeypatch.setattr(runtime_mod.os, "sched_getaffinity", lambda pid: set(range(16)))
        assert runtime_mod.resolve_thread_count() is None

    # Rust configure_threads is safe, idempotent, and rejects 0
    with pytest.raises(ValueError, match=">= 1"):
        _core.configure_threads(0)
    res = _core.configure_threads(2)
    assert isinstance(res, bool)


# ============================================================================
# M3.2: parse_shard & scheduler array auto-detection
# ============================================================================


def test_parse_shard_formats_schedulers_and_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    _clear_hpc_env(monkeypatch)

    assert parse_shard(None) is None
    assert parse_shard((0, 4)) == ShardSpec(0, 4)
    assert parse_shard([2, 4]) == ShardSpec(2, 4)
    assert parse_shard("1/4") == ShardSpec(1, 4)
    assert parse_shard(ShardSpec(3, 4)) == ShardSpec(3, 4)

    # Slurm (default min=0)
    monkeypatch.setenv("SLURM_ARRAY_TASK_ID", "3")
    monkeypatch.setenv("SLURM_ARRAY_TASK_COUNT", "8")
    assert parse_shard("auto") == ShardSpec(3, 8)

    # Slurm (1-based via SLURM_ARRAY_TASK_MIN + SLURM_ARRAY_TASK_MAX)
    _clear_hpc_env(monkeypatch)
    monkeypatch.setenv("SLURM_ARRAY_TASK_ID", "2")
    monkeypatch.setenv("SLURM_ARRAY_TASK_MIN", "1")
    monkeypatch.setenv("SLURM_ARRAY_TASK_MAX", "4")
    assert parse_shard("auto") == ShardSpec(1, 4)

    # PBS (1-based PBS_ARRAY_INDEX -> 0-based)
    _clear_hpc_env(monkeypatch)
    monkeypatch.setenv("PBS_ARRAY_INDEX", "3")
    monkeypatch.setenv("MX_SHARD_COUNT", "4")
    assert parse_shard("auto") == ShardSpec(2, 4)

    # PBS with PBS_ARRAYID + custom PBS_ARRAY_MIN=0
    _clear_hpc_env(monkeypatch)
    monkeypatch.setenv("PBS_ARRAYID", "0")
    monkeypatch.setenv("PBS_ARRAY_MIN", "0")
    monkeypatch.setenv("MX_SHARD_COUNT", "4")
    assert parse_shard("auto") == ShardSpec(0, 4)

    # MPI (OpenMPI and PMI)
    _clear_hpc_env(monkeypatch)
    monkeypatch.setenv("OMPI_COMM_WORLD_RANK", "1")
    monkeypatch.setenv("OMPI_COMM_WORLD_SIZE", "4")
    assert parse_shard("auto") == ShardSpec(1, 4)

    _clear_hpc_env(monkeypatch)
    monkeypatch.setenv("PMI_RANK", "2")
    monkeypatch.setenv("PMI_SIZE", "6")
    assert parse_shard("auto") == ShardSpec(2, 6)

    # Error cases
    _clear_hpc_env(monkeypatch)
    with pytest.raises(ValueError, match="could not detect"):
        parse_shard("auto")
    with pytest.raises(ValueError, match="0 <= index < count"):
        parse_shard("4/4")
    with pytest.raises(ValueError, match="count must be >= 1"):
        parse_shard((0, 0))
    with pytest.raises(ValueError, match="Invalid shard"):
        parse_shard("bad_spec")
    monkeypatch.setenv("PBS_ARRAY_INDEX", "1")
    with pytest.raises(ValueError, match="MX_SHARD_COUNT"):
        parse_shard("auto")


# ============================================================================
# M3.2 & M3.3: Golden bit-exact parity tests (single-process vs 4 shards + merge)
# ============================================================================


@pytest.mark.parametrize("baseline_kind", ["fixed", "moving"])
def test_sharded_parquet_and_clim_out_bit_exact_parity(tmp_path: Path, baseline_kind: str) -> None:
    da = _make_test_grid(n_lat=10, n_lon=6, seed=101 if baseline_kind == "fixed" else 202)
    nc_in = tmp_path / f"input_{baseline_kind}.nc"
    xr.Dataset({"sst": da}).to_netcdf(nc_in, encoding={"sst": {"zlib": True, "complevel": 1}})

    if baseline_kind == "fixed":
        base: mx.FixedBaseline | mx.MovingBaseline = mx.FixedBaseline(start="2000-01-01", end="2003-12-31")
    else:
        base = mx.MovingBaseline(window_years=3, center=True, boundary="clamp")

    ref_pq = tmp_path / f"ref_{baseline_kind}.parquet"
    ref_clim = tmp_path / f"ref_{baseline_kind}_clim.nc"
    with mx.detect(
        nc_in,
        var="sst",
        event="both",
        baseline=base,
        return_valid_count=True,
        out=ref_pq,
        clim_out=ref_clim,
        working_dtype="float32",
    ) as ref:
        ref_df = ref.events.to_pandas()
        ref_offsets = ref.events.grid_offsets.copy()
        ref_summary = ref.events.summary()
        ref_sel_0 = ref.events.sel(lat=float(da.lat[2]), lon=float(da.lon[2]))
        ref_sel_1 = ref.events.sel(lat=float(da.lat[8]), lon=float(da.lon[2]))

    shard_base_pq = tmp_path / f"sharded_{baseline_kind}.parquet"
    shard_base_clim = tmp_path / f"sharded_{baseline_kind}_clim.nc"
    for i in range(4):
        with mx.detect(
            nc_in,
            var="sst",
            event="both",
            baseline=base,
            return_valid_count=True,
            out=shard_base_pq,
            clim_out=shard_base_clim,
            working_dtype="float32",
            io_strategy="transpose_spool" if i % 2 == 0 else "tile",
            spool_dir=tmp_path / f"spool_{baseline_kind}_{i}",
            shard=f"{i}/4",
        ) as sres:
            assert sres.metadata["shard_index"] == i
            assert sres.metadata["shard_count"] == 4
            assert sres.out_path == shard_output_path(shard_base_pq, ShardSpec(i, 4))

    merged_pq = tmp_path / f"merged_{baseline_kind}.parquet"
    merged_clim = tmp_path / f"merged_{baseline_kind}_clim.nc"
    glob_pat = str(tmp_path / f"sharded_{baseline_kind}.shard_*_of_0004.parquet")
    direct = mx.open_shards(sorted(tmp_path.glob("*.shard_*.parquet"), reverse=True))
    assert not merged_pq.exists() and direct.is_disk_backed
    np.testing.assert_array_equal(direct.grid_offsets, ref_offsets)
    pd.testing.assert_frame_equal(direct.to_pandas(), ref_df, check_exact=True)
    assert direct.summary() == ref_summary
    pd.testing.assert_frame_equal(direct.isel(lat=2, lon=2), ref_sel_0, check_exact=True)
    pd.testing.assert_frame_equal(direct.sel(lat=float(da.lat[8]), lon=float(da.lon[2])), ref_sel_1, check_exact=True)
    np.testing.assert_array_equal(direct.count_map().values.ravel(), np.diff(ref_offsets))
    assert sum(len(t) for t in direct.iter_chunks(17)) == len(ref_df)
    out_p = merge_shards(glob_pat, merged_pq, clim_out=merged_clim)
    assert out_p == merged_pq
    assert merged_clim.exists()

    with mx.open(merged_pq) as got:
        assert "shard_index" not in got.metadata
        pd.testing.assert_frame_equal(got.events.to_pandas(), ref_df, check_exact=True)
        np.testing.assert_array_equal(got.events.grid_offsets, ref_offsets)
        assert got.events.summary() == ref_summary
        pd.testing.assert_frame_equal(
            got.events.sel(lat=float(da.lat[2]), lon=float(da.lon[2])), ref_sel_0, check_exact=True
        )
        pd.testing.assert_frame_equal(
            got.events.sel(lat=float(da.lat[8]), lon=float(da.lon[2])), ref_sel_1, check_exact=True
        )

    with xr.open_dataset(ref_clim) as ds_ref, xr.open_dataset(merged_clim) as ds_got:
        assert set(ds_got.data_vars) == set(ds_ref.data_vars)
        for v in ds_ref.data_vars:
            a, b = ds_ref[v].values, ds_got[v].values
            assert a.dtype == b.dtype and a.shape == b.shape
            if np.issubdtype(a.dtype, np.floating):
                mask_fin = np.isfinite(a) | np.isfinite(b)
                if np.any(mask_fin):
                    assert float(np.max(np.abs(a[mask_fin] - b[mask_fin]))) == 0.0
                np.testing.assert_array_equal(np.isnan(a), np.isnan(b))
            else:
                np.testing.assert_array_equal(a, b)


def test_sharded_netcdf_full_grids_and_events_bit_exact_parity(tmp_path: Path) -> None:
    da = _make_test_grid(n_lat=10, n_lon=5, seed=404)
    base = mx.DetrendedBaseline(method="linear", start="2000-01-01", end="2003-12-31")

    ref_nc = tmp_path / "ref_full.nc"
    with mx.detect(
        da,
        event="both",
        baseline=base,
        return_clim=True,
        return_valid_count=True,
        return_intensity_ts=True,
        return_daily_category_ts=True,
        return_event_category_ts=True,
        out=ref_nc,
    ) as ref:
        ref_df = ref.events.to_pandas()
        ref_offsets = ref.events.grid_offsets.copy()

    shard_nc = tmp_path / "sharded_full.nc"
    for i in range(4):
        with mx.detect(
            da,
            event="both",
            baseline=base,
            return_clim=True,
            return_valid_count=True,
            return_intensity_ts=True,
            return_daily_category_ts=True,
            return_event_category_ts=True,
            out=shard_nc,
            shard=(i, 4),
        ):
            pass

    merged_nc = tmp_path / "merged_full.nc"
    merge_shards(str(tmp_path / "sharded_full.shard_*_of_0004.nc"), merged_nc)

    with mx.open(ref_nc) as r_ref, mx.open(merged_nc) as r_got:
        pd.testing.assert_frame_equal(r_got.events.to_pandas(), ref_df, check_exact=True)
        np.testing.assert_array_equal(r_got.events.grid_offsets, ref_offsets)
        for attr in (
            "clim",
            "thresh_high",
            "thresh_low",
            "n_valid",
            "intensity_ts",
            "intensity_high_ts",
            "intensity_low_ts",
            "daily_category_ts",
            "event_category_ts",
        ):
            va = getattr(r_ref, attr).values
            vb = getattr(r_got, attr).values
            assert va.dtype == vb.dtype and va.shape == vb.shape
            np.testing.assert_array_equal(va, vb)
        assert r_ref.trend is not None and r_got.trend is not None
        for tv in r_ref.trend.data_vars:
            np.testing.assert_array_equal(r_ref.trend[tv].values, r_got.trend[tv].values)


def test_sharded_feather_csv_flat_split_and_delete_shards(tmp_path: Path) -> None:
    # Small outer dim (n_lat=2 < 4 shards) exercises flat-split fallback!
    da = _make_test_grid(n_lat=2, n_lon=8, seed=505)
    b0 = compute_shard_spatial_bounds(da.shape[1:], ShardSpec(0, 4))
    assert not b0.is_outer_aligned and (b0.flat_start, b0.flat_end) == (0, 4)

    with mx.detect(da, event="both", baseline=("2000-01-01", "2003-12-31")) as ref:
        ref_df = ref.events.to_pandas()
        ref_offsets = ref.events.grid_offsets.copy()

    for ext in (".parquet", ".feather", ".csv", ".nc"):
        base_out = tmp_path / f"flat{ext}"
        shard_paths = []
        for i in range(4):
            with mx.detect(
                da,
                event="both",
                baseline=("2000-01-01", "2003-12-31"),
                out=base_out,
                shard=f"{i}/4",
            ) as sres:
                assert sres.out_path is not None
                shard_paths.append(sres.out_path)
        merged = tmp_path / f"flat_merged{ext}"
        merge_shards(shard_paths, merged, delete_shards=True)
        for sp in shard_paths:
            assert not sp.exists()
        with mx.open(merged) as got:
            if ext == ".csv":
                ref_csv = tmp_path / "flat_ref.csv"
                with mx.detect(da, event="both", baseline=("2000-01-01", "2003-12-31"), out=ref_csv):
                    pass
                assert merged.read_bytes() == ref_csv.read_bytes()
                pd.testing.assert_frame_equal(
                    got.events.to_pandas(), ref_df, check_dtype=False, check_exact=False, rtol=1e-12, atol=1e-12
                )
            else:
                pd.testing.assert_frame_equal(got.events.to_pandas(), ref_df, check_exact=True)
                if ext in (".parquet", ".nc"):
                    np.testing.assert_array_equal(got.events.grid_offsets, ref_offsets)


def test_sharded_open_spool_and_compute_climatology_parity(tmp_path: Path) -> None:
    da = _make_test_grid(n_lat=8, n_lon=4, seed=606)
    base = mx.FixedBaseline("2000-01-01", "2003-12-31")
    ref_clim = mx.compute_climatology(da, baseline=base, return_valid_count=True)
    with mx.detect(da, event="high", baseline=base, working_dtype="float32") as ref_det:
        ref_df = ref_det.events.to_pandas()

    clim_parts = []
    pq_base = tmp_path / "spool_sharded.parquet"
    for i in range(4):
        c_i = mx.compute_climatology(da, baseline=base, return_valid_count=True, shard=f"{i}/4")
        assert c_i.attrs["shard_index"] == i and c_i.attrs["shard_count"] == 4
        clim_parts.append(c_i)
        with mx.open_spool(da, working_dtype="float32", spool_dir=tmp_path / f"sp_{i}", shard=f"{i}/4") as sp:
            assert sp.spatial_shape == (2, 4)
            with mx.detect(sp, event="high", baseline=base, working_dtype="float32", out=pq_base):
                pass

    clim_cat = xr.concat(clim_parts, dim="lat")
    np.testing.assert_array_equal(clim_cat["seas"].values, ref_clim["seas"].values)
    np.testing.assert_array_equal(clim_cat["n_valid"].values, ref_clim["n_valid"].values)

    merged = merge_shards(str(tmp_path / "spool_sharded.shard_*_of_0004.parquet"), tmp_path / "spool_merged.parquet")
    with mx.open(merged) as got:
        pd.testing.assert_frame_equal(got.events.to_pandas(), ref_df, check_exact=True)


# ============================================================================
# M3.4: Zarr zero-merge concurrent region writes
# ============================================================================


def _run_zarr_region_shard_worker(args: tuple[str, str, int, int]) -> str:
    nc_in_str, conc_zarr_str, idx, count = args
    base = mx.FixedBaseline("2000-01-01", "2003-12-31")
    with mx.detect(
        nc_in_str,
        var="sst",
        event="both",
        baseline=base,
        return_clim=True,
        return_valid_count=True,
        return_intensity_ts=True,
        return_daily_category_ts=True,
        return_event_category_ts=True,
        out=conc_zarr_str,
        shard=f"{idx}/{count}",
        zarr_region=True,
    ) as sres:
        return str(sres.metadata["zarr_region_events_path"])


@pytest.mark.parametrize("n_lat", [12, 10])
def test_zarr_init_and_concurrent_region_writes_bit_exact(tmp_path: Path, n_lat: int) -> None:
    da = _make_test_grid(n_lat=n_lat, n_lon=6, seed=707 + n_lat)
    nc_in = tmp_path / f"zarr_in_{n_lat}.nc"
    xr.Dataset({"sst": da}).to_netcdf(nc_in)

    base = mx.FixedBaseline("2000-01-01", "2003-12-31")
    ref_zarr = tmp_path / f"ref_{n_lat}.zarr"
    with mx.detect(
        nc_in,
        var="sst",
        event="both",
        baseline=base,
        return_clim=True,
        return_valid_count=True,
        return_intensity_ts=True,
        return_daily_category_ts=True,
        return_event_category_ts=True,
        out=ref_zarr,
    ) as ref:
        ref_df = ref.events.to_pandas()

    conc_zarr = tmp_path / f"conc_{n_lat}.zarr"
    init_zarr_output(
        nc_in,
        conc_zarr,
        shard_count=4,
        var="sst",
        event="both",
        baseline=base,
        return_clim=True,
        return_valid_count=True,
        return_intensity_ts=True,
        return_daily_category_ts=True,
        return_event_category_ts=True,
    )

    # Execute all 4 shards in separate spawned processes concurrently against the single pre-initialized Zarr store
    # (matches real HPC job arrays and avoids non-thread-safe in-process libhdf5/netCDF4 calls).
    ctx = mp.get_context("spawn")
    worker_args = [(str(nc_in), str(conc_zarr), idx, 4) for idx in range(4)]
    with ProcessPoolExecutor(max_workers=4, mp_context=ctx) as pool:
        ev_shard_paths = [Path(p) for p in pool.map(_run_zarr_region_shard_worker, worker_args)]

    with xr.open_zarr(ref_zarr, consolidated=False) as ds_ref, xr.open_zarr(conc_zarr, consolidated=False) as ds_got:
        assert set(ds_got.data_vars) == set(ds_ref.data_vars)
        for v in ds_ref.data_vars:
            a, b = ds_ref[v].values, ds_got[v].values
            assert a.dtype == b.dtype and a.shape == b.shape
            if np.issubdtype(a.dtype, np.floating):
                mask_fin = np.isfinite(a) | np.isfinite(b)
                if np.any(mask_fin):
                    assert float(np.max(np.abs(a[mask_fin] - b[mask_fin]))) == 0.0
                np.testing.assert_array_equal(np.isnan(a), np.isnan(b))
            else:
                np.testing.assert_array_equal(a, b)

    # Companion per-shard events Parquets merge bit-exact with single-process run
    merged_ev = merge_shards(ev_shard_paths, tmp_path / f"conc_events_{n_lat}.parquet")
    with mx.open(merged_ev) as got_ev:
        pd.testing.assert_frame_equal(got_ev.events.to_pandas(), ref_df, check_exact=True)


# ============================================================================
# M3.3: merge_shards validation errors
# ============================================================================


@pytest.mark.parametrize(
    "offsets",
    [
        np.array([1, 0, 1]),
        np.array([0, 1, 0]),
        np.array([0, -1, 1]),
        np.array([0.0, 1.0, 1.0]),
        np.array([0, 1]),
        np.array([0, 0, 1, 0, 1]),
    ],
)
def test_shard_csr_validation_rejects_invalid_offsets(offsets):
    from types import SimpleNamespace

    from marine_extremes.sharding.validation import _extract_shard_csr_slice

    shard = SimpleNamespace(flat_start=1, flat_end=3, path=Path("corrupt.parquet"))
    with pytest.raises(ValueError, match="CSR"):
        _extract_shard_csr_slice(offsets, shard, total_pixels=4, expected_rows=1, fmt_label="Parquet")


def test_merge_shards_validation_errors(tmp_path: Path) -> None:
    da = _make_test_grid(n_lat=8, n_lon=4, seed=808)
    base_a = mx.FixedBaseline("2000-01-01", "2003-12-31")
    base_b = mx.FixedBaseline("2001-01-01", "2004-12-31")

    pq_a = tmp_path / "a.parquet"
    pq_b = tmp_path / "b.parquet"
    shards_a = []
    for i in range(4):
        with mx.detect(da, event="high", baseline=base_a, out=pq_a, shard=f"{i}/4") as r:
            shards_a.append(r.out_path)
    with mx.detect(da, event="high", baseline=base_b, out=pq_b, shard="3/4") as r_bad:
        shard_bad_hash = r_bad.out_path

    with pytest.raises(ValueError, match="Missing shard"):
        mx.open_shards(shards_a[:3])
    with pytest.raises(ValueError, match="Duplicate shard"):
        mx.open_shards([*shards_a, shards_a[0]])
    with pytest.raises(ValueError, match="config hash mismatch"):
        mx.open_shards([*shards_a[:3], shard_bad_hash])

    # 1. Missing shard
    with pytest.raises(ValueError, match="Missing shard"):
        merge_shards(shards_a[:3], tmp_path / "m_missing.parquet")

    # 2. Duplicate shard
    with pytest.raises(ValueError, match="Duplicate shard"):
        merge_shards([shards_a[0], shards_a[0], shards_a[1], shards_a[2]], tmp_path / "m_dup.parquet")

    # 3. Mismatched baseline / config hash
    with pytest.raises(ValueError, match="config hash mismatch"):
        merge_shards([shards_a[0], shards_a[1], shards_a[2], shard_bad_hash], tmp_path / "m_hash.parquet")


# ============================================================================
# CLI end-to-end: marine-extremes-run --shard / --init-zarr + marine-extremes-merge
# ============================================================================


def test_cli_shard_merge_and_zarr_region_end_to_end(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _clear_hpc_env(monkeypatch)
    da = _make_test_grid(n_lat=8, n_lon=4, seed=909)
    nc_in = tmp_path / "cli_in.nc"
    xr.Dataset({"sst": da}).to_netcdf(nc_in)

    # 1. Parquet + clim_out via marine-extremes-run --shard + marine-extremes-merge
    out_pq = tmp_path / "cli_ev.parquet"
    out_clim = tmp_path / "cli_clim.nc"
    cfg_pq = tmp_path / "cfg_pq.yaml"
    cfg_pq.write_text(
        yaml.dump(
            {
                "data": str(nc_in),
                "var": "sst",
                "out": str(out_pq),
                "clim_out": str(out_clim),
                "event": "both",
                "baseline": {"kind": "fixed", "start": "2000-01-01", "end": "2003-12-31"},
            }
        ),
        encoding="utf-8",
    )

    for i in range(2):
        run_cli_main([str(cfg_pq), "--shard", f"{i}/2"])

    merged_pq = tmp_path / "cli_merged.parquet"
    merged_clim = tmp_path / "cli_merged_clim.nc"
    main_merge(
        [
            str(tmp_path / "cli_ev.shard_*_of_0002.parquet"),
            "-o",
            str(merged_pq),
            "--clim-out",
            str(merged_clim),
            "--delete-shards",
        ]
    )
    assert merged_pq.exists() and merged_clim.exists()
    assert list(tmp_path.glob("cli_ev.shard_*")) == []
    assert list(tmp_path.glob("cli_clim.shard_*")) == []

    with mx.detect(da, event="both", baseline=("2000-01-01", "2003-12-31")) as ref:
        ref_df = ref.events.to_pandas()
    with mx.open(merged_pq) as got:
        pd.testing.assert_frame_equal(got.events.to_pandas(), ref_df, check_exact=True)

    # 2. Zarr --init-zarr --shards 2 + --shard auto --zarr-region (simulated Slurm array)
    out_zarr = tmp_path / "cli_region.zarr"
    cfg_zarr = tmp_path / "cfg_zarr.yaml"
    cfg_zarr.write_text(
        yaml.dump(
            {
                "data": str(nc_in),
                "var": "sst",
                "out": str(out_zarr),
                "event": "high",
                "baseline": {"kind": "fixed", "start": "2000-01-01", "end": "2003-12-31"},
            }
        ),
        encoding="utf-8",
    )
    run_cli_main([str(cfg_zarr), "--init-zarr", "--shards", "2"])
    assert out_zarr.is_dir()

    monkeypatch.setenv("SLURM_ARRAY_TASK_COUNT", "2")
    monkeypatch.setenv("SLURM_ARRAY_TASK_MIN", "0")
    for i in range(2):
        monkeypatch.setenv("SLURM_ARRAY_TASK_ID", str(i))
        run_cli_main([str(cfg_zarr), "--shard", "auto", "--zarr-region"])

    with mx.detect(da, event="high", baseline=("2000-01-01", "2003-12-31")) as ref_hi:
        with xr.open_zarr(out_zarr, consolidated=False) as ds_z:
            np.testing.assert_array_equal(ds_z["clim"].values, ref_hi.clim.values)
            np.testing.assert_array_equal(ds_z["daily_category_ts"].values, ref_hi.daily_category_ts.values)


# ============================================================================
# M3 Review Hardening Regressions (CRITICAL #1-#3, HIGH #4-#8, MEDIUM #9-#14, LOW #15-#18)
# ============================================================================


def test_unsharded_spool_with_shard_falls_back_to_flat_split_and_rejects_zarr_region(tmp_path: Path) -> None:
    da = _make_test_grid(n_lat=8, n_lon=4, seed=1001)
    base = mx.FixedBaseline("2000-01-01", "2003-12-31")
    with mx.detect(da, event="both", baseline=base, working_dtype="float32") as ref:
        ref_df = ref.events.to_pandas()
        ref_clim = ref.clim.values.copy()

    with mx.open_spool(da, working_dtype="float32", spool_dir=tmp_path / "full_sp") as sp:
        assert sp.shard_bounds is None
        # Sharding an unsharded SpoolHandle must emit flat-split metadata and merge bit-exact in NetCDF & Parquet
        nc_base = tmp_path / "unsharded_sp.nc"
        pq_base = tmp_path / "unsharded_sp.parquet"
        for i in range(4):
            with mx.detect(sp, event="both", baseline=base, working_dtype="float32", out=nc_base, shard=f"{i}/4") as r:
                assert r.metadata["shard_outer_start"] is None
                assert r.metadata["shard_outer_end"] is None
            with mx.detect(sp, event="both", baseline=base, working_dtype="float32", out=pq_base, shard=f"{i}/4"):
                pass

        # zarr_region=True must reject an unsharded SpoolHandle cleanly
        z_out = tmp_path / "bad_region.zarr"
        init_zarr_output(da, z_out, shard_count=4, event="high", baseline=base)
        with pytest.raises(ValueError, match="outer-dimension aligned"):
            mx.detect(sp, event="high", baseline=base, working_dtype="float32", out=z_out, shard="0/4", zarr_region=True)

        # compute_climatology on flat-split shard must omit None attrs so to_netcdf() succeeds
        c0 = mx.compute_climatology(sp, baseline=base, working_dtype="float32", shard="0/4")
        assert "shard_outer_start" not in c0.attrs
        c0.to_netcdf(tmp_path / "clim_flat.nc")

    merged_nc = merge_shards(str(tmp_path / "unsharded_sp.shard_*_of_0004.nc"), tmp_path / "merged_sp.nc")
    with mx.open(merged_nc) as got_nc:
        pd.testing.assert_frame_equal(got_nc.events.to_pandas(), ref_df, check_exact=True)
        np.testing.assert_array_equal(got_nc.clim.values, ref_clim)

    merged_pq = merge_shards(str(tmp_path / "unsharded_sp.shard_*_of_0004.parquet"), tmp_path / "merged_sp.parquet")
    with mx.open(merged_pq) as got_pq:
        pd.testing.assert_frame_equal(got_pq.events.to_pandas(), ref_df, check_exact=True)


def test_sharded_external_arrays_and_masks_validate_full_outer_size_and_time_last_mask(tmp_path: Path) -> None:
    da = _make_test_grid(n_lat=10, n_lon=4, seed=1002)
    # 1. Full-grid ExternalClimatology (10 lats) + region (5 lats) + shard="0/2" must reject, NOT silently slice [0:3]!
    full_clim = mx.compute_climatology(da, baseline=("2000-01-01", "2003-12-31"))
    ext = mx.ExternalClimatology.from_dataset(full_clim)
    reg = {"lat": [0.0, 30.0]}  # selects 5 of 10 latitudes
    with pytest.raises(ValueError, match="length 10, expected 5"):
        mx.detect(da, event="high", baseline=ext, region=reg, shard="0/2")

    # 2. Mismatched FixedThreshold (including list array-like) rejected; matching list array-like succeeds
    bad_th = np.full((10, 4), 25.0)
    with pytest.raises(ValueError, match="expected 5"):
        mx.detect(da, event="high", baseline=mx.FixedThreshold(threshold_high=bad_th, climatology=20.0), region=reg, shard="0/2")

    good_list = np.full((10, 4), 23.0).tolist()
    with mx.detect(da, event="high", baseline=mx.FixedThreshold(threshold_high=good_list, climatology=20.0), shard="0/2") as r_list:
        assert r_list.events is not None

    # 3. Mismatched clim_data SpoolHandle shard rejected
    with (
        mx.open_spool(da, spool_dir=tmp_path / "cd_s0", shard="0/2") as sp0,
        mx.open_spool(da, spool_dir=tmp_path / "cd_s1", shard="1/2") as sp1,
    ):
        with pytest.raises(ValueError, match="clim_data SpoolHandle shard"):
            mx.detect(sp1, event="high", baseline=mx.FixedBaseline("2000-01-01", "2003-12-31", clim_data=sp0))

    # 4. Time-last NumPy boolean mask (lat, lon, time) works bit-exact under outer-aligned sharding
    mask_tlast = np.ones((da.sizes["lat"], da.sizes["lon"], da.sizes["time"]), dtype=bool)
    mask_tlast[2, 1, :] = False
    base = mx.FixedBaseline("2000-01-01", "2003-12-31")
    with mx.detect(da, event="high", baseline=base, mask=mask_tlast) as ref_m:
        ref_df = ref_m.events.to_pandas()
    out_pq = tmp_path / "tlast.parquet"
    for i in range(2):
        with mx.detect(da, event="high", baseline=base, mask=mask_tlast, out=out_pq, shard=f"{i}/2"):
            pass
    merged = merge_shards(str(tmp_path / "tlast.shard_*_of_0002.parquet"), tmp_path / "tlast_merged.parquet")
    with mx.open(merged) as got_m:
        pd.testing.assert_frame_equal(got_m.events.to_pandas(), ref_df, check_exact=True)


def test_merge_shards_overlap_format_string_nc_events_only_zarr_and_csv_entries(tmp_path: Path) -> None:
    da = _make_test_grid(n_lat=6, n_lon=4, seed=1003)
    base = mx.FixedBaseline("2000-01-01", "2003-12-31")

    # 1. Upfront overlap/format guards in merge_shards never overwrite out or delete shards
    pq_out = tmp_path / "guard.parquet"
    clim_out = tmp_path / "guard_clim.nc"
    shards = []
    for i in range(2):
        with mx.detect(da, event="high", baseline=base, out=pq_out, clim_out=clim_out, shard=f"{i}/2") as r:
            shards.append(r.out_path)

    with pytest.raises(ValueError, match="does not match shard format"):
        merge_shards(shards, tmp_path / "wrong_ext.nc")
    with pytest.raises(ValueError, match="must not overlap out"):
        merge_shards(shards, tmp_path / "same.parquet", clim_out=tmp_path / "same.parquet", delete_shards=True)
    assert all(p.exists() for p in shards)
    assert not (tmp_path / "same.parquet").exists()

    # 2. String spatial coords in NetCDF shard merge
    da_str = xr.DataArray(
        da.values[:, :4, 0],
        dims=("time", "station"),
        coords={"time": da.coords["time"].values, "station": ["S1", "Station_Two", "S3", "Station_Four"]},
        name="sst",
    )
    with mx.detect(da_str, event="both", baseline=base) as ref_str:
        ref_str_df = ref_str.events.to_pandas()
    nc_str_base = tmp_path / "str_nc.nc"
    for i in range(2):
        with mx.detect(da_str, event="both", baseline=base, out=nc_str_base, shard=f"{i}/2"):
            pass
    merged_str_nc = merge_shards(str(tmp_path / "str_nc.shard_*_of_0002.nc"), tmp_path / "str_nc_merged.nc")
    with mx.open(merged_str_nc) as got_str:
        pd.testing.assert_frame_equal(got_str.events.to_pandas(), ref_str_df, check_exact=True)

    # 3. Events-only Zarr shard merge + 1D DetrendedBaseline 0D trend Zarr shard merge
    z_ev_base = tmp_path / "ev_only.zarr"
    with mx.detect(da, event="high", baseline=base, return_clim=False, return_intensity_ts=False, return_daily_category_ts=False) as ref_evz:
        ref_evz_df = ref_evz.events.to_pandas()
    for i in range(2):
        with mx.detect(
            da, event="high", baseline=base, return_clim=False, return_intensity_ts=False, return_daily_category_ts=False,
            out=z_ev_base, shard=f"{i}/2",
        ):
            pass
    merged_evz = merge_shards(str(tmp_path / "ev_only.shard_*_of_0002.zarr"), tmp_path / "ev_only_merged.zarr")
    with mx.open(merged_evz) as got_evz:
        pd.testing.assert_frame_equal(got_evz.events.to_pandas(), ref_evz_df, check_exact=True)

    da_1d = da.isel(lat=1, lon=0)
    det_base = mx.DetrendedBaseline("linear", start="2000-01-01", end="2003-12-31")
    with mx.detect(da_1d, event="high", baseline=det_base) as ref_1d:
        ref_slope = float(ref_1d.trend["slope_per_step"].values)
    with mx.detect(da_1d, event="high", baseline=det_base, out=tmp_path / "det1d_s.zarr", shard="0/1"):
        pass
    merged_1d = merge_shards(str(tmp_path / "det1d_s.shard_*_of_0001.zarr"), tmp_path / "det1d_merged.zarr")
    with mx.open(merged_1d) as got_1d:
        assert got_1d.trend is not None and "slope_per_step" in got_1d.trend
        assert float(got_1d.trend["slope_per_step"].values) == ref_slope

    # 4. csv_entries sharded merge preserves chronological parity + rejects clim_out
    ref_ce = tmp_path / "ref_entries.csv"
    with mx.detect(da, event="both", baseline=base, out=ref_ce, out_format="csv_entries"):
        pass
    ce_base = tmp_path / "sh_entries.csv"
    ce_shards = []
    for i in range(2):
        with mx.detect(da, event="both", baseline=base, out=ce_base, out_format="csv_entries", shard=f"{i}/2") as r_ce:
            ce_shards.append(r_ce.out_path)
    with pytest.raises(ValueError, match="not supported for CSV"):
        merge_shards(ce_shards, tmp_path / "ce_bad.csv", clim_out=tmp_path / "ce_clim.nc")
    merged_ce = merge_shards(ce_shards, tmp_path / "merged_entries.csv")
    assert merged_ce.read_bytes() == ref_ce.read_bytes()


def test_zarr_region_validates_dtype_and_shape_and_config_out_format(tmp_path: Path) -> None:
    from marine_extremes.config import init_zarr_from_config

    da = _make_test_grid(n_lat=8, n_lon=4, seed=1004)
    nc_in = tmp_path / "zr_val.nc"
    xr.Dataset({"sst": da}).to_netcdf(nc_in)
    base = mx.FixedBaseline("2000-01-01", "2003-12-31")

    # init_zarr_from_config honors out_format: zarr suffix alignment
    cfg_p = tmp_path / "zr_cfg.yaml"
    cfg_p.write_text(
        yaml.dump(
            {
                "data": str(nc_in),
                "var": "sst",
                "out": str(tmp_path / "aligned_store.nc"),
                "out_format": "zarr",
                "event": "high",
                "baseline": {"kind": "fixed", "start": "2000-01-01", "end": "2003-12-31"},
                "clim_dtype": "float64",
            }
        ),
        encoding="utf-8",
    )
    z_aligned = init_zarr_from_config(cfg_p, shard_count=2)
    assert z_aligned == tmp_path / "aligned_store.zarr" and z_aligned.is_dir()

    # Mismatched clim_dtype rejected before writing chunks
    with pytest.raises(ValueError, match="dtype"):
        mx.detect(
            nc_in, var="sst", event="high", baseline=base, clim_dtype="float32",
            out=z_aligned, shard="0/2", zarr_region=True,
        )
    # Mismatched detect_period shape rejected before writing chunks
    with pytest.raises(ValueError, match="shape"):
        mx.detect(
            nc_in, var="sst", event="high", baseline=base, detect_period=("2001-01-01", "2002-12-31"),
            out=z_aligned, shard="0/2", zarr_region=True,
        )


def test_scheduler_quota_edge_cases_and_custom_compat_hash(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _clear_hpc_env(monkeypatch)
    monkeypatch.setattr(runtime_mod.os, "cpu_count", lambda: 64)
    if hasattr(runtime_mod.os, "sched_getaffinity"):
        monkeypatch.setattr(runtime_mod.os, "sched_getaffinity", lambda pid: set(range(64)))
    # NCPUS takes precedence over multi-node total PBS_NP
    monkeypatch.setenv("PBS_NP", "64")
    monkeypatch.setenv("NCPUS", "4")
    assert runtime_mod.resolve_thread_count() == 4

    # SLURM_MEM_PER_NODE=0 ("all memory") does not fall back to SLURM_MEM_PER_CPU
    _clear_hpc_env(monkeypatch)
    monkeypatch.setenv("SLURM_MEM_PER_NODE", "0")
    monkeypatch.setenv("SLURM_MEM_PER_CPU", "1024")
    assert runtime_mod._scheduler_memory_bytes() is None

    # Multi-task-per-node SLURM_MEM_PER_CPU without SLURM_CPUS_PER_TASK does not multiply by SLURM_CPUS_ON_NODE
    _clear_hpc_env(monkeypatch)
    monkeypatch.setenv("SLURM_MEM_PER_CPU", "2048")
    monkeypatch.setenv("SLURM_CPUS_ON_NODE", "16")
    monkeypatch.setenv("SLURM_NTASKS_PER_NODE", "16")
    assert runtime_mod._scheduler_memory_bytes() == 2048 * 1024**2

    # srun SLURM_PROCID / SLURM_NTASKS auto-sharding
    _clear_hpc_env(monkeypatch)
    monkeypatch.setenv("SLURM_PROCID", "2")
    monkeypatch.setenv("SLURM_NTASKS", "8")
    assert parse_shard("auto") == ShardSpec(2, 8)

    # Custom CompatProfile differences produce distinct config hashes
    da = _make_test_grid(n_lat=4, n_lon=4, seed=1005)
    c1 = mx.CompatProfile(name="custom", strict_inequality=True)
    c2 = mx.CompatProfile(name="custom", strict_inequality=False)
    with mx.detect(da, event="high", compat=c1, out=tmp_path / "cp1.parquet", shard="0/2") as r1:
        p1 = r1.out_path
    with mx.detect(da, event="high", compat=c2, out=tmp_path / "cp2.parquet", shard="1/2") as r2:
        p2 = r2.out_path
    with pytest.raises(ValueError, match="config hash mismatch"):
        merge_shards([p1, p2], tmp_path / "cp_merged.parquet")


def test_merge_shards_shard0_empty_and_all_zero_events_across_formats(tmp_path: Path) -> None:
    """Shard-0 empty (all-NaN) and all-zero-event merges preserve exact parity across all formats."""
    base = mx.FixedBaseline("2000-01-01", "2003-12-31")
    da_s0_empty = _make_test_grid(n_lat=6, n_lon=4, seed=1101).copy()
    da_s0_empty.values[:, :3, :] = np.nan  # Shard 0 of 2 has 0 events; shard 1 has events
    da_all_empty = xr.full_like(da_s0_empty, np.nan)

    for label, da in (("s0_empty", da_s0_empty), ("all_empty", da_all_empty)):
        with mx.detect(da, event="both", baseline=base) as ref:
            ref_df = ref.events.to_pandas()
            ref_clim = ref.clim.values.copy()

        for ext, out_fmt in (
            ("parquet", None),
            ("nc", None),
            ("feather", None),
            ("zarr", None),
            ("csv", None),
            ("entries.csv", "csv_entries"),
        ):
            sub = tmp_path / f"{label}_{ext.replace('.', '_')}"
            sub.mkdir()
            base_out = sub / f"out.{ext}"
            shard_paths = []
            for i in range(2):
                with mx.detect(da, event="both", baseline=base, out=base_out, out_format=out_fmt, shard=f"{i}/2") as r:
                    shard_paths.append(r.out_path)
            merged = merge_shards(shard_paths, sub / f"merged.{ext}")
            if out_fmt == "csv_entries":
                ref_ce = sub / "ref_entries.csv"
                with mx.detect(da, event="both", baseline=base, out=ref_ce, out_format="csv_entries"):
                    pass
                assert merged.read_bytes() == ref_ce.read_bytes()
            elif ext == "csv":
                ref_csv = sub / "ref.csv"
                with mx.detect(da, event="both", baseline=base, out=ref_csv):
                    pass
                assert merged.read_bytes() == ref_csv.read_bytes()
            else:
                with mx.open(merged) as got:
                    assert got.events is not None
                    got_df = got.events.to_pandas()
                    if len(ref_df) == 0:
                        assert len(got_df) == 0 and list(got_df.columns) == list(ref_df.columns)
                        assert int(got.events.grid_offsets[-1]) == 0
                    else:
                        pd.testing.assert_frame_equal(got_df, ref_df, check_exact=True)
                    if ext in ("nc", "zarr"):
                        np.testing.assert_array_equal(got.clim.values, ref_clim)


def test_merge_shards_zarr_clim_out_relative_cwd_and_atomic_corrupt_clim_guard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Zarr clim_out merges bit-exact, relative clim_out resolves across cwds, and corrupt clim_out preserves out."""
    da = _make_test_grid(n_lat=6, n_lon=4, seed=1102)
    base = mx.FixedBaseline("2000-01-01", "2003-12-31")
    with mx.detect(da, event="both", baseline=base, return_valid_count=True) as ref:
        ref_df = ref.events.to_pandas()
        ref_clim = ref.clim.values.copy()

    # 1. Run with relative paths from work_a, then merge from a different cwd work_b
    work_a = tmp_path / "work_a"
    work_b = tmp_path / "work_b"
    work_a.mkdir()
    work_b.mkdir()
    monkeypatch.chdir(work_a)
    for i in range(2):
        with mx.detect(
            da,
            event="both",
            baseline=base,
            return_valid_count=True,
            out=Path("sub/ev.parquet"),
            clim_out=Path("sub/clim.zarr"),
            shard=f"{i}/2",
        ):
            pass

    monkeypatch.chdir(work_b)
    shard_pqs = sorted((work_a / "sub").glob("ev.shard_*_of_0002.parquet"))
    merged_pq = work_b / "merged.parquet"
    merged_clim_z = work_b / "merged_clim.zarr"
    merge_shards(shard_pqs, merged_pq, clim_out=merged_clim_z)
    with mx.open(merged_pq) as got_pq:
        pd.testing.assert_frame_equal(got_pq.events.to_pandas(), ref_df, check_exact=True)
    with xr.open_zarr(merged_clim_z, consolidated=False) as ds_cz:
        np.testing.assert_array_equal(ds_cz["seas"].values, ref_clim)

    # 2. Corrupt companion clim_out shard must fail WITHOUT clobbering pre-existing out_path
    sentinel = b"EXISTING_OUTPUT_SENTINEL"
    protected_out = tmp_path / "protected.parquet"
    protected_out.write_bytes(sentinel)
    corrupt_clim_dir = work_a / "sub" / "clim.shard_0001_of_0002.zarr"
    (corrupt_clim_dir / "zarr.json").write_text("{not valid json", encoding="utf-8")
    with pytest.raises((ValueError, OSError)):
        merge_shards(shard_pqs, protected_out, clim_out=tmp_path / "should_not_exist.zarr")
    assert protected_out.read_bytes() == sentinel
    assert not (tmp_path / "should_not_exist.zarr").exists()


def test_zarr_region_baselines_metadata_and_coord_period_guards(tmp_path: Path) -> None:
    """Verify zarr_region with Moving/Detrended/FixedThreshold/region/float32, Parquet metadata, and strict guards."""
    da = _make_test_grid(n_lat=8, n_lon=4, seed=1103)
    reg = {"lat": [-20.0, 20.0]}

    # 1. Gridless init_zarr_output rejected
    with pytest.raises(ValueError, match="at least one grid output variable"):
        init_zarr_output(
            da,
            tmp_path / "gridless.zarr",
            shard_count=2,
            return_clim=False,
            return_intensity_ts=False,
            return_daily_category_ts=False,
            return_event_category_ts=False,
        )

    # 2. MovingBaseline + region + float32 + companion Parquet metadata + <var>/c pre-creation
    mov = mx.MovingBaseline(window_years=3, center=True, boundary="clamp")
    z_mov = init_zarr_output(
        da,
        tmp_path / "mov_reg.zarr",
        shard_count=2,
        event="both",
        baseline=mov,
        region=reg,
        clim_dtype="float32",
        intensity_dtype="float32",
        detect_period=("2001-01-01", "2002-12-31"),
    )
    assert (z_mov / "clim" / "c").is_dir()

    # Equal-length (730 days) shifted detect_period rejected by moving_years / det_time value check
    with pytest.raises(ValueError, match="detect_period|year"):
        mx.detect(
            da,
            event="both",
            baseline=mov,
            region=reg,
            clim_dtype="float32",
            intensity_dtype="float32",
            detect_period=("2002-01-01", "2003-12-31"),
            out=z_mov,
            shard="0/2",
            zarr_region=True,
        )
    # Shifted spatial region with same grid shape (4 lats) rejected
    with pytest.raises(ValueError, match="coordinate 'lat'"):
        mx.detect(
            da,
            event="both",
            baseline=mov,
            region={"lat": [-30.0, 0.0]},
            clim_dtype="float32",
            intensity_dtype="float32",
            detect_period=("2001-01-01", "2002-12-31"),
            out=z_mov,
            shard="0/2",
            zarr_region=True,
        )

    ev_shards = []
    for i in range(2):
        with mx.detect(
            da,
            event="both",
            baseline=mov,
            region=reg,
            clim_dtype="float32",
            intensity_dtype="float32",
            detect_period=("2001-01-01", "2002-12-31"),
            out=z_mov,
            shard=f"{i}/2",
            zarr_region=True,
        ) as r:
            ev_p = Path(r.metadata["zarr_region_events_path"])
            ev_shards.append(ev_p)
    # Companion Parquet must record out_format="parquet", and merged Parquet must strip zarr_region_events_path
    with mx.open(ev_shards[0]) as r_s0:
        assert r_s0.metadata["out_format"] == "parquet"
    merged_mov_ev = merge_shards(ev_shards, tmp_path / "mov_ev_merged.parquet")
    with mx.open(merged_mov_ev) as r_mev:
        assert "zarr_region_events_path" not in r_mev.metadata
    with mx.detect(
        da,
        event="both",
        baseline=mov,
        region=reg,
        clim_dtype="float32",
        intensity_dtype="float32",
        detect_period=("2001-01-01", "2002-12-31"),
    ) as ref_mov:
        with mx.open(z_mov) as got_mov:
            np.testing.assert_array_equal(got_mov.clim.values, ref_mov.clim.values)
            np.testing.assert_array_equal(got_mov.intensity_ts.values, ref_mov.intensity_ts.values)
        with mx.open(merged_mov_ev) as got_ev:
            pd.testing.assert_frame_equal(got_ev.events.to_pandas(), ref_mov.events.to_pandas(), check_exact=True)

    # 3. DetrendedBaseline and FixedThreshold zarr_region round-trip
    for tag, bl in (
        ("det", mx.DetrendedBaseline("linear", start="2000-01-01", end="2003-12-31")),
        ("fth", mx.FixedThreshold(threshold_high=24.0, climatology=18.0)),
    ):
        zp = init_zarr_output(da, tmp_path / f"zr_{tag}.zarr", shard_count=2, event="high", baseline=bl)
        for i in range(2):
            with mx.detect(da, event="high", baseline=bl, out=zp, shard=f"{i}/2", zarr_region=True):
                pass
        with mx.detect(da, event="high", baseline=bl) as ref_b, mx.open(zp) as got_b:
            np.testing.assert_array_equal(got_b.daily_category_ts.values, ref_b.daily_category_ts.values)
            if ref_b.trend is not None:
                np.testing.assert_array_equal(
                    got_b.trend["slope_per_step"].values, ref_b.trend["slope_per_step"].values
                )


def test_flat_split_netcdf_zarr_full_grid_parity_and_4d_open_spool_bounds(tmp_path: Path) -> None:
    """Flat-split NetCDF/Zarr merges preserve all grids bit-exact and 4D open_spool spools only shard pixels."""
    da = _make_test_grid(n_lat=3, n_lon=4, seed=1104)
    base = mx.FixedBaseline("2000-01-01", "2003-12-31")
    with mx.detect(da, event="both", baseline=base, return_valid_count=True) as ref:
        ref_df = ref.events.to_pandas()
        ref_clim = ref.clim.values.copy()
        ref_int = ref.intensity_ts.values.copy()
        ref_cat = ref.daily_category_ts.values.copy()

    # n_lat=3 < 5 shards forces flat-split across both NetCDF and Zarr
    for ext in ("nc", "zarr"):
        out_base = tmp_path / f"flat5.{ext}"
        shards = []
        for i in range(5):
            with mx.detect(da, event="both", baseline=base, return_valid_count=True, out=out_base, shard=f"{i}/5") as r:
                assert r.metadata["shard_outer_start"] is None
                shards.append(r.out_path)
        merged = merge_shards(shards, tmp_path / f"flat5_merged.{ext}")
        with mx.open(merged) as got:
            pd.testing.assert_frame_equal(got.events.to_pandas(), ref_df, check_exact=True)
            np.testing.assert_array_equal(got.clim.values, ref_clim)
            np.testing.assert_array_equal(got.intensity_ts.values, ref_int)
            np.testing.assert_array_equal(got.daily_category_ts.values, ref_cat)

    # 4D (time, depth=2, lat=3, lon=4) with shard="1/4" (flat-split: 6 of 24 pixels)
    da_4d = xr.concat([da, da + 0.5], dim=xr.DataArray([0.0, 10.0], dims="depth", name="depth")).transpose(
        "time", "depth", "lat", "lon"
    )
    with mx.open_spool(da_4d, working_dtype="float32", spool_dir=tmp_path / "sp4d", shard="1/4") as sp:
        assert sp.shard_bounds is not None and not sp.shard_bounds.is_outer_aligned
        spooled_px = sum(hi - lo for lo, hi, _ in sp.spool._strips)
        assert spooled_px == sp.shard_bounds.n_pixels == 6
        with mx.detect(sp, event="both", baseline=base, working_dtype="float32") as r4:
            assert r4.events is not None


def test_zarr_string_coords_reversed_lat_mask_and_cli_slurm_guards(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify Zarr string coords, _coords_equal mixed str dtypes, reversed-lat sharded mask, sparse Slurm, CLI guards."""
    from marine_extremes.sharding.validation import _coords_equal

    # 1. _coords_equal mixed string dtypes (object vs <U)
    assert _coords_equal(np.array(["A", "B"], dtype=object), np.array(["A", "B"], dtype="<U4"))

    # 2. Zarr string spatial coords shard merge
    da = _make_test_grid(n_lat=6, n_lon=4, seed=1105)
    base = mx.FixedBaseline("2000-01-01", "2003-12-31")
    da_str = xr.DataArray(
        da.values[:, :4, 0],
        dims=("time", "station"),
        coords={"time": da.coords["time"].values, "station": ["S1", "Station_Two", "S3", "Station_Four"]},
        name="sst",
    )
    with mx.detect(da_str, event="both", baseline=base) as ref_str:
        ref_str_df = ref_str.events.to_pandas()
        ref_str_clim = ref_str.clim.values.copy()
    z_str_base = tmp_path / "str_z.zarr"
    for i in range(2):
        with mx.detect(da_str, event="both", baseline=base, out=z_str_base, shard=f"{i}/2"):
            pass
    merged_z_str = merge_shards(str(tmp_path / "str_z.shard_*_of_0002.zarr"), tmp_path / "str_z_merged.zarr")
    with mx.open(merged_z_str) as got_z_str:
        pd.testing.assert_frame_equal(got_z_str.events.to_pandas(), ref_str_df, check_exact=True)
        np.testing.assert_array_equal(got_z_str.clim.values, ref_str_clim)

    # 3. Reversed-latitude mask (in-memory DataArray AND file-backed LazyMask) + permuted station mask
    mask_vals = np.ones((da.sizes["lat"], da.sizes["lon"]), dtype=bool)
    mask_vals[1, :] = False  # ascending lat index 1 masked
    mask_rev_da = xr.DataArray(
        mask_vals[::-1, :],
        dims=("lat", "lon"),
        coords={"lat": da.coords["lat"].values[::-1], "lon": da.coords["lon"].values},
        name="m",
    )
    mask_rev_nc = tmp_path / "mask_rev.nc"
    mask_rev_da.to_dataset(name="m").to_netcdf(mask_rev_nc)
    with xr.open_dataset(mask_rev_nc) as ds_mrev:
        lazy_rev = mx.build_mask(mask=ds_mrev["m"])
        assert isinstance(lazy_rev, mx.LazyMask)
        for m_label, m_obj in (("da", mask_rev_da), ("lazy", lazy_rev)):
            with mx.detect(da, event="both", baseline=base, mask=m_obj) as ref_m:
                ref_m_df = ref_m.events.to_pandas()
                ref_m_clim = ref_m.clim.values.copy()
            nc_m = tmp_path / f"rev_{m_label}.nc"
            shards_m = []
            for i in range(2):
                with mx.detect(da, event="both", baseline=base, mask=m_obj, out=nc_m, shard=f"{i}/2") as r_m:
                    shards_m.append(r_m.out_path)
            merged_m = merge_shards(shards_m, tmp_path / f"rev_{m_label}_merged.nc")
            with mx.open(merged_m) as got_m:
                pd.testing.assert_frame_equal(got_m.events.to_pandas(), ref_m_df, check_exact=True)
                np.testing.assert_array_equal(got_m.clim.values, ref_m_clim)

    # Non-reversed permuted station mask matches unsharded detect bit-exact
    perm_mask = xr.DataArray(
        np.array([True, False, True, True], dtype=bool),
        dims=("station",),
        coords={"station": ["S3", "S1", "Station_Four", "Station_Two"]},
    )
    with mx.detect(da_str, event="both", baseline=base, mask=perm_mask) as ref_pm:
        ref_pm_df = ref_pm.events.to_pandas()
    pm_base = tmp_path / "perm_st.parquet"
    pm_shards = []
    for i in range(2):
        with mx.detect(da_str, event="both", baseline=base, mask=perm_mask, out=pm_base, shard=f"{i}/2") as r_pm:
            pm_shards.append(r_pm.out_path)
    merged_pm = merge_shards(pm_shards, tmp_path / "perm_st_merged.parquet")
    with mx.open(merged_pm) as got_pm:
        pd.testing.assert_frame_equal(got_pm.events.to_pandas(), ref_pm_df, check_exact=True)

    # 4. Sparse Slurm job array rejected explicitly
    _clear_hpc_env(monkeypatch)
    monkeypatch.setenv("SLURM_ARRAY_TASK_ID", "2")
    monkeypatch.setenv("SLURM_ARRAY_TASK_MIN", "0")
    monkeypatch.setenv("SLURM_ARRAY_TASK_MAX", "5")
    monkeypatch.setenv("SLURM_ARRAY_TASK_STEP", "1")
    monkeypatch.setenv("SLURM_ARRAY_TASK_COUNT", "3")
    with pytest.raises(ValueError, match="Non-contiguous/sparse Slurm"):
        parse_shard("auto")

    # 5. CLI guards: --shards without --init-zarr, and --init-zarr combined with --shard/--zarr-region
    dummy_cfg = tmp_path / "dummy.yaml"
    dummy_cfg.write_text("data: x.nc\n", encoding="utf-8")
    with pytest.raises(SystemExit) as exc1:
        run_cli_main([str(dummy_cfg), "--shards", "4"])
    assert exc1.value.code == 2
    with pytest.raises(SystemExit) as exc2:
        run_cli_main([str(dummy_cfg), "--init-zarr", "--shards", "4", "--shard", "0/4"])
    assert exc2.value.code == 2


def test_round2_review_regressions_clim_hijack_cftime_zarr_region_parquet_meta_and_csv_fanin(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify round-2 review fixes: companion Parquet metadata refresh, cross-dir clim_out safety,
    cftime/datetime.date zarr_region, strict zarr_region init/var-set guards, bounded 4D outer copy,
    and bounded-fanin multi-pass csv_entries merge."""
    import cftime

    from marine_extremes.sharding import merge as sharding_mod

    da = _make_test_grid(n_lat=4, n_lon=4, seed=1201)

    # 1. _ZarrRegionWriter preserves post-loop crossed_threshold_steps & timing_breakdown in companion Parquet
    ext_cross = mx.ExternalClimatology(
        seas=xr.DataArray(np.full((4, 4, 366), 18.0), dims=("lat", "lon", "doy"), coords={"lat": da.lat, "lon": da.lon, "doy": np.arange(1, 367)}),
        thresh_high=xr.DataArray(np.full((4, 4, 366), 17.0), dims=("lat", "lon", "doy"), coords={"lat": da.lat, "lon": da.lon, "doy": np.arange(1, 367)}),
        thresh_low=xr.DataArray(np.full((4, 4, 366), 19.0), dims=("lat", "lon", "doy"), coords={"lat": da.lat, "lon": da.lon, "doy": np.arange(1, 367)}),
    )
    z_cross = init_zarr_output(da, tmp_path / "z_cross.zarr", shard_count=2, event="both", baseline=ext_cross)
    ev_cross_paths = []
    for i in range(2):
        with pytest.warns(UserWarning, match="thresh_high < thresh_low"):
            with mx.detect(da, event="both", baseline=ext_cross, out=z_cross, shard=f"{i}/2", zarr_region=True) as rc:
                ev_cross_paths.append(Path(rc.metadata["zarr_region_events_path"]))
                expected_c = rc.metadata["crossed_threshold_steps"]
        with mx.open(ev_cross_paths[-1]) as r_disk:
            assert r_disk.metadata["crossed_threshold_steps"] == expected_c > 0
            assert "timing_breakdown" in r_disk.metadata
    merged_cross = merge_shards(ev_cross_paths, tmp_path / "z_cross_ev.parquet")
    with mx.open(merged_cross) as r_mc:
        assert r_mc.metadata["crossed_threshold_steps"] > 0

    # 2. Cross-directory relative clim_out resolves shard's own dir first & rejects mismatched clim hash
    exp1 = tmp_path / "exp1"
    exp2 = tmp_path / "exp2"
    exp1.mkdir()
    exp2.mkdir()
    b1 = mx.FixedBaseline("2000-01-01", "2002-12-31")
    b2 = mx.FixedBaseline("2001-01-01", "2004-12-31")
    monkeypatch.chdir(exp1)
    for i in range(2):
        with mx.detect(da, event="high", baseline=b1, out=Path("ev.parquet"), clim_out=Path("clim.nc"), shard=f"{i}/2"):
            pass
    monkeypatch.chdir(exp2)
    for i in range(2):
        with mx.detect(da, event="high", baseline=b2, out=Path("ev.parquet"), clim_out=Path("clim.nc"), shard=f"{i}/2"):
            pass
    with mx.detect(da, event="high", baseline=b1) as ref_b1:
        ref_b1_clim = ref_b1.clim.values.copy()
    # Merge exp1 from cwd=exp2 with delete_shards=True: must merge exp1's clim and NEVER touch exp2's clim shards
    merge_shards(
        str(exp1 / "ev.shard_*_of_0002.parquet"),
        exp1 / "merged.parquet",
        clim_out=exp1 / "merged_clim.nc",
        delete_shards=True,
    )
    assert len(list(exp2.glob("clim.shard_*_of_0002.nc"))) == 2
    with xr.open_dataset(exp1 / "merged_clim.nc") as ds_c1:
        np.testing.assert_array_equal(ds_c1["seas"].values, ref_b1_clim)

    # Mismatched clim_out hash (if sibling missing and CWD has unrelated experiment's clim) must be rejected
    exp3 = tmp_path / "exp3"
    exp3.mkdir()
    monkeypatch.chdir(exp3)
    for i in range(2):
        with mx.detect(da, event="high", baseline=b1, out=Path("ev.parquet"), clim_out=Path("clim.nc"), shard=f"{i}/2"):
            pass
    for cp in exp3.glob("clim.shard_*_of_0002.nc"):
        cp.unlink()
    monkeypatch.chdir(exp2)
    with pytest.raises(ValueError, match="Companion clim_out shards do not match primary shards"):
        merge_shards(
            str(exp3 / "ev.shard_*_of_0002.parquet"),
            exp3 / "bad_merged.parquet",
            clim_out=exp3 / "bad_clim.nc",
            delete_shards=True,
        )
    assert len(list(exp2.glob("clim.shard_*_of_0002.nc"))) == 2

    # 3. CMIP6 cftime DatetimeGregorian zarr_region roundtrip + strict init/var-set guards
    cf_times = np.array(
        [cftime.DatetimeGregorian(t.year, t.month, t.day) for t in pd.date_range("2000-01-01", "2002-12-31", freq="D")],
        dtype=object,
    )
    da_cf = xr.DataArray(
        da.values[: len(cf_times)],
        dims=("time", "lat", "lon"),
        coords={"time": cf_times, "lat": da.lat.values, "lon": da.lon.values},
        name="sst",
    )
    b_cf = mx.FixedBaseline("2000-01-01", "2001-12-31")
    z_cf = init_zarr_output(da_cf, tmp_path / "z_cftime.zarr", shard_count=2, event="both", baseline=b_cf)
    # Extra-variable guard: store initialized for event="both" rejects shard with event="high"
    with pytest.raises(ValueError, match="grid variable"):
        mx.detect(da_cf, event="high", baseline=b_cf, out=z_cf, shard="0/2", zarr_region=True)
    for i in range(2):
        with mx.detect(da_cf, event="both", baseline=b_cf, out=z_cf, shard=f"{i}/2", zarr_region=True):
            pass
    with mx.detect(da_cf, event="both", baseline=b_cf) as ref_cf, mx.open(z_cf) as got_cf:
        np.testing.assert_array_equal(got_cf.clim.values, ref_cf.clim.values)
        np.testing.assert_array_equal(got_cf.daily_category_ts.values, ref_cf.daily_category_ts.values)

    # Non-initialized single-process Zarr store must be rejected by zarr_region=True
    z_single = tmp_path / "single.zarr"
    with mx.detect(da, event="high", baseline=b1, out=z_single):
        pass
    with pytest.raises(ValueError, match="not initialized for zarr_region"):
        mx.detect(da, event="high", baseline=b1, out=z_single, shard="0/2", zarr_region=True)

    # 4. Bounded outer-aligned 4D copy (_MERGE_SLAB_BYTES tiny forces inner spatial sub-tiling)
    da_4d = xr.concat([da, da + 0.5], dim=xr.DataArray([0.0, 10.0], dims="depth", name="depth")).transpose(
        "time", "depth", "lat", "lon"
    )
    with mx.detect(da_4d, event="high", baseline=b1) as ref_4d:
        ref_4d_clim = ref_4d.clim.values.copy()
        ref_4d_int = ref_4d.intensity_ts.values.copy()
    nc4_base = tmp_path / "m4d.nc"
    shards_4d = []
    for i in range(2):
        with mx.detect(da_4d, event="high", baseline=b1, out=nc4_base, shard=f"{i}/2") as r4:
            shards_4d.append(r4.out_path)
    monkeypatch.setattr(sharding_mod, "_MERGE_SLAB_BYTES", 16 * 1024)
    merged_4d = merge_shards(shards_4d, tmp_path / "m4d_merged.nc")
    with mx.open(merged_4d) as got_4d:
        np.testing.assert_array_equal(got_4d.clim.values, ref_4d_clim)
        np.testing.assert_array_equal(got_4d.intensity_ts.values, ref_4d_int)

    # 5. Multi-pass bounded-fanin csv_entries merge (5 shards with fanin=2) matches single-process byte-exact
    da5 = _make_test_grid(n_lat=5, n_lon=4, seed=1205)
    ref_ce5 = tmp_path / "ref_ce5.csv"
    with mx.detect(da5, event="both", baseline=b1, out=ref_ce5, out_format="csv_entries"):
        pass
    ce5_base = tmp_path / "sh_ce5.csv"
    ce5_shards = []
    for i in range(5):
        with mx.detect(da5, event="both", baseline=b1, out=ce5_base, out_format="csv_entries", shard=f"{i}/5") as r_ce:
            ce5_shards.append(r_ce.out_path)
    monkeypatch.setattr(sharding_mod, "_CSV_MERGE_MAX_FANIN", 2)
    merged_ce5 = merge_shards(ce5_shards, tmp_path / "merged_ce5.csv")
    assert merged_ce5.read_bytes() == ref_ce5.read_bytes()


def test_direct_shard_empty_middle_and_cross_boundary(tmp_path: Path) -> None:
    da = _make_test_grid(n_lat=6, n_lon=4)
    da.values[:, 2:4, :] = np.nan
    for i in range(3):
        with mx.detect(da, event="both", shard=(i, 3), out=tmp_path / "out.parquet"):
            pass
    cat = mx.open_shards(tmp_path)
    assert cat.isel(lat=2, lon=1).empty
    pos = int(cat.grid_offsets[8])
    assert 0 < pos < len(cat)
    pd.testing.assert_frame_equal(
        cat._slice_rows(pos - 1, pos + 1), cat.to_pandas().iloc[pos - 1:pos + 1].reset_index(drop=True)
    )


def test_persistent_full_spool_rebased_for_zarr_shards(tmp_path: Path) -> None:
    da = _make_test_grid(n_lat=8, n_lon=5, seed=972)
    options = dict(event="both", return_valid_count=True, return_intensity_ts=False, return_daily_category_ts=False)
    path = init_zarr_output(da, tmp_path / "shared.zarr", shard_count=2, **options)
    with mx.detect(da, **options) as ref, mx.open_spool(da, cache_dir=tmp_path / "cache") as handle:
        assert len(handle.spool._strips) == 1  # both shards share this strip
        for i in (1, 0):
            with mx.detect(handle, shard=(i, 2), out=path, zarr_region=True, **options):
                pass
        with xr.open_zarr(path, consolidated=False) as got:
            for name in ("clim", "thresh_high", "thresh_low", "n_valid"):
                np.testing.assert_array_equal(got[name].values, getattr(ref, name).values)
        cat = mx.open_shards(str(tmp_path / "shared.shard_*.parquet"))
        pd.testing.assert_frame_equal(cat.to_pandas(), ref.events.to_pandas(), check_exact=True)
        with mx.detect(handle, **options) as again:
            np.testing.assert_array_equal(again.events.grid_offsets, ref.events.grid_offsets)


def test_direct_shards_without_footer_indexes_and_bad_coordinates(tmp_path):
    import json

    import pyarrow.parquet as pq

    da = _make_test_grid(n_lat=6, n_lon=4)
    paths = []
    for i in range(2):
        with mx.detect(da, shard=(i, 2), out=tmp_path / "out.parquet") as result:
            path = result.out_path
        paths.append(path)
        table = pq.read_table(path)
        raw = pq.read_metadata(path).metadata[b"marine_extremes_meta"]
        pq.write_table(table.replace_schema_metadata({b"marine_extremes_meta": raw}), path, row_group_size=7)

    with mx.detect(da) as ref:
        direct = mx.open_shards(paths[::-1])
        assert direct.summary(chunk_rows=9) == ref.events.summary()
        np.testing.assert_array_equal(direct.grid_offsets, ref.events.grid_offsets)
    meta = json.loads(raw)
    meta["spatial_shape"][1] += 1
    pq.write_table(table.replace_schema_metadata({b"marine_extremes_meta": json.dumps(meta).encode()}), path)
    with pytest.raises(ValueError, match="coordinate shape"):
        mx.open_shards(paths)
    with pytest.raises(ValueError, match="coordinate shape"):
        mx.merge_shards(paths, tmp_path / "merged.parquet")


def test_full_cache_external_baseline_and_climatology_shard(tmp_path):
    da = _make_test_grid(n_lat=6, n_lon=4)
    climate = da + 0.25
    with mx.open_spool(climate, cache_dir=tmp_path / "cache") as handle:
        for source in (climate, handle):
            base = mx.FixedBaseline("2000-01-01", "2003-12-31", clim_data=source)
            with mx.detect(da, baseline=base, shard="1/2") as res:
                if source is climate:
                    expected = res.events.to_pandas()
                    curves = res.clim.values.copy()
                else:
                    pd.testing.assert_frame_equal(res.events.to_pandas(), expected, check_exact=True)
                    np.testing.assert_array_equal(res.clim.values, curves)
            ds = mx.compute_climatology(da, baseline=base, shard="1/2")
            np.testing.assert_array_equal(ds.seas.values, curves)
            np.testing.assert_array_equal(ds.lat.values, da.lat.values[3:])


def test_zarr_init_rejects_baseline_and_mask_path_collisions(tmp_path: Path) -> None:
    from marine_extremes.config import init_zarr_from_config

    da = _make_test_grid(n_lat=4, n_lon=2)
    collision = tmp_path / "baseline.zarr"
    da.to_dataset().to_zarr(collision)
    with pytest.raises((ValueError, FileExistsError)):
        init_zarr_output(
            da, collision, shard_count=2,
            baseline=mx.FixedBaseline("2000-01-01", "2003-12-31", clim_data=collision),
        )
    with xr.open_zarr(collision) as existing:
        assert "sst" in existing

    mask_store = tmp_path / "mask.zarr"
    da.isel(time=0, drop=True).rename("valid").to_dataset().to_zarr(mask_store)
    input_path = tmp_path / "input.nc"
    da.to_dataset().to_netcdf(input_path)
    cfg = tmp_path / "config.yaml"
    cfg.write_text(yaml.safe_dump({
        "data": str(input_path), "var": "sst", "out": str(mask_store),
        "event": "high", "baseline": {"kind": "fixed", "start": "2000-01-01", "end": "2003-12-31"},
        "mask": {"file": str(mask_store), "var": "valid"},
    }), encoding="utf-8")
    with pytest.raises((ValueError, FileExistsError)):
        init_zarr_from_config(cfg, shard_count=2)
    with xr.open_zarr(mask_store) as existing:
        assert "valid" in existing


def test_zarr_outputs_refuse_overwriting_threshold_source(tmp_path: Path) -> None:
    da = _make_test_grid(n_lat=4, n_lon=2)
    source = tmp_path / "threshold.zarr"
    (da.isel(time=0, drop=True) - 1).rename("limit").to_dataset().to_zarr(source)
    with xr.open_zarr(source) as ds:
        original = ds["limit"].values.copy()
        baseline = mx.FixedThreshold(threshold_high=ds["limit"], climatology=18.0)
        with pytest.raises((ValueError, FileExistsError)):
            with mx.detect(da, baseline=baseline, out=source):
                pass
    with xr.open_zarr(source) as ds:
        assert list(ds.data_vars) == ["limit"]
        np.testing.assert_array_equal(ds["limit"].values, original)


def test_bracketed_shard_directory_is_literal_with_plain_sibling(tmp_path: Path) -> None:
    da = _make_test_grid(n_lat=4, n_lon=2)
    base = mx.FixedThreshold(threshold_high=24.0, climatology=18.0)
    literal = tmp_path / "[A]"
    plain = tmp_path / "A"
    literal.mkdir()
    plain.mkdir()
    paths = []
    for i in range(2):
        with mx.detect(da, baseline=base, out=literal / "events.parquet", shard=f"{i}/2") as result:
            paths.append(result.out_path)
        mx.detect(da, baseline=mx.FixedThreshold(threshold_high=30.0, climatology=18.0),
                  out=plain / "events.parquet", shard=f"{i}/2")
    by_path = mx.open_shards(paths)
    by_directory = mx.open_shards(literal)
    assert len(by_path) > 0
    assert by_directory.summary() == by_path.summary()


def test_zarr_reinit_rejects_stale_companion_shards(tmp_path: Path) -> None:
    da = _make_test_grid(n_lat=4, n_lon=2)
    base = mx.FixedBaseline("2000-01-01", "2003-12-31")
    zarr_path = init_zarr_output(da, tmp_path / "stale.zarr", shard_count=2, baseline=base)
    for i in range(2):
        with mx.detect(da, baseline=base, out=zarr_path, shard=f"{i}/2", zarr_region=True):
            pass
    with pytest.raises((ValueError, FileExistsError)):
        init_zarr_output(da, zarr_path, shard_count=2, baseline=base)


def test_zarr_region_rejects_different_baseline_and_shifted_time(tmp_path: Path) -> None:
    da = _make_test_grid(n_lat=4, n_lon=2)
    base = mx.FixedThreshold(threshold_high=24.0, climatology=18.0)
    zarr_path = init_zarr_output(da, tmp_path / "guards.zarr", shard_count=2, baseline=base)
    with pytest.raises(ValueError):
        mx.detect(da, baseline=mx.FixedThreshold(threshold_high=30.0, climatology=18.0),
                  out=zarr_path, shard="0/2", zarr_region=True)
    shifted = da.rename(time="valid_time").assign_coords(valid_time=pd.date_range("2010-01-01", periods=da.sizes["time"], freq="D"))
    with pytest.raises(ValueError):
        mx.detect(shifted, time_dim="valid_time", baseline=base, out=zarr_path, shard="0/2", zarr_region=True)


def test_zarr_init_and_workers_share_science_settings(tmp_path):
    from marine_extremes.config import init_zarr_from_config

    da = _make_test_grid(n_lat=4, n_lon=2)
    da.to_netcdf(tmp_path / "data.nc")
    (da.isel(time=0, drop=True) > 0).rename("keep").to_netcdf(tmp_path / "mask.nc")
    path = tmp_path / "config.yaml"
    cfg = {
        "data": str(tmp_path / "data.nc"), "out": str(tmp_path / "region.zarr"),
        "mask": {"file": str(tmp_path / "mask.nc"), "var": "keep"},
        "pctile_high": 95, "min_duration": 7, "working_dtype": "float32", "zarr_region": True,
    }
    path.write_text(yaml.safe_dump(cfg))
    init_zarr_from_config(path, shard_count=2)
    with mx.run_from_config(path, shard="0/2") as result:
        assert result.metadata["pctile_high"] == 0.95
    for change in ({"min_duration": 5}, {"pctile_high": 90}, {"mask": None}):
        path.write_text(yaml.safe_dump(cfg | change))
        with pytest.raises(ValueError, match="experiment mismatch"):
            mx.run_from_config(path, shard="1/2")
    assert not (tmp_path / "region.shard_0001_of_0002.parquet").exists()


def test_spool_rounding_changes_experiment_identity(tmp_path):
    data = xr.DataArray(
        np.full((12, 2), 1.0 + 1e-9), dims=("time", "cell"),
        coords={"time": pd.date_range("2001-01-01", periods=12)},
    )
    base = mx.FixedThreshold(threshold_high=1)
    paths = []
    for rank, dtype in enumerate(("float32", "float64")):
        with mx.open_spool(data, working_dtype=dtype, cache_dir=tmp_path / "cache") as spool:
            with mx.detect(
                spool, working_dtype="float64", shard=(rank, 2), out=tmp_path / "mixed.parquet", baseline=base,
            ) as part:
                assert len(part.events) == rank
                paths.append(part.out_path)
    with pytest.raises(ValueError, match="config hash mismatch"):
        mx.open_shards(paths)


def test_zarr_worker_precision_checked_before_writing(tmp_path):
    data = _make_test_grid(n_lat=4, n_lon=2).astype(np.float32)
    options = dict(working_dtype="float64", baseline=mx.FixedThreshold(threshold_high=24))
    out = init_zarr_output(data, tmp_path / "dtype.zarr", shard_count=2, events_dtype="float64", **options)
    with mx.open_spool(data, working_dtype="float32", cache_dir=tmp_path / "cache") as spool:
        with pytest.raises(ValueError, match="events_dtype"):
            mx.detect(spool, out=out, shard=(0, 2), zarr_region=True, events_dtype="float32", **options)
        assert not list(tmp_path.glob("*.parquet"))
        for rank in range(2):
            mx.detect(spool, out=out, shard=(rank, 2), zarr_region=True, **options).close()
    with mx.detect(data, **options) as expected, mx.open(out) as actual:
        xr.testing.assert_equal(actual.intensity_ts, expected.intensity_ts)


def test_zarr_workers_share_output_config_even_without_climatology(tmp_path):
    data = _make_test_grid(n_lat=4, n_lon=2)
    opts = dict(baseline=mx.FixedThreshold(threshold_high=24), zarr_region=True)
    out = init_zarr_output(data, tmp_path / "shared.zarr", shard_count=2, baseline=opts["baseline"])
    with pytest.raises(ValueError, match="clim_dtype"):
        mx.detect(data, **opts, out=out, shard=(0, 2), clim_dtype="float32")
    assert not list(tmp_path.glob("*.parquet"))
    for rank in range(2):
        mx.detect(data, **opts, out=out, shard=(rank, 2), return_clim=bool(rank)).close()
    with mx.detect(data, baseline=opts["baseline"]) as full:
        xr.testing.assert_equal(mx.open_shards(tmp_path).count_map(), full.events.count_map())


def test_extract_shard_csr_rejects_corrupt_global_offsets_before_rebasing(tmp_path):
    from marine_extremes.sharding.validation import _extract_shard_csr_slice, _ShardInfo

    inf = _ShardInfo(
        path=tmp_path / "s.parquet",
        index=1,
        count=2,
        flat_start=1,
        flat_end=3,
        total_pixels=4,
        outer_start=None,
        outer_end=None,
        spatial_dims=("lat", "lon"),
        full_spatial_shape=(2, 2),
        shard_spatial_shape=(1, 2),
        spatial_coords={},
        config_hash="abc",
        metadata={},
    )
    corrupt_global = np.array([0, -1, -1, 0, 0], dtype=np.int64)
    with pytest.raises(ValueError, match="before rebasing"):
        _extract_shard_csr_slice(corrupt_global, inf, total_pixels=4, expected_rows=1, fmt_label="Parquet")


class _RecordingVarProxy:
    """Delegating proxy around a netCDF4/zarr variable recording reads/writes."""

    def __init__(self, var, reads: list, writes: list):
        self._var = var
        self._reads = reads
        self._writes = writes

    def __getattr__(self, name):
        return getattr(self._var, name)

    def __getitem__(self, key):
        self._reads.append(key)
        return self._var[key]

    def __setitem__(self, key, value):
        self._writes.append((key, np.array(value, copy=True)))
        self._var[key] = value


@pytest.mark.parametrize("backend", ["netcdf", "zarr"])
def test_me13_copy_grid_var_shard_aligns_to_c0_c1_chunks_with_subtiles(tmp_path: Path, monkeypatch, backend: str) -> None:
    """ME-13: when c0*bytes_per_row > slab budget, keep outer step=c0 and sub-tile along c1."""
    from marine_extremes.sharding import merge as merge_mod
    from marine_extremes.sharding.validation import _ShardInfo

    src = tmp_path / f"src.{backend}"
    dst = tmp_path / f"dst.{backend}"
    shape = (12, 24, 5)
    src_shape = (3, 24, 5)
    chunks = (4, 4, 5)
    src_chunks = (3, 4, 5)
    rng = np.random.default_rng(1313)
    vals = rng.normal(size=shape).astype(np.float32)
    vals[7, 9, 2] = np.nan
    shard_vals = vals[5:8]

    if backend == "netcdf":
        import netCDF4

        with netCDF4.Dataset(src, "w") as ds:
            ds.createDimension("lat", src_shape[0])
            ds.createDimension("lon", src_shape[1])
            ds.createDimension("doy", src_shape[2])
            v = ds.createVariable("v", "f4", ("lat", "lon", "doy"), chunksizes=src_chunks, zlib=True, complevel=1)
            v[:] = shard_vals
        ds_dst = netCDF4.Dataset(dst, "w")
        ds_dst.createDimension("lat", shape[0])
        ds_dst.createDimension("lon", shape[1])
        ds_dst.createDimension("doy", shape[2])
        dv = ds_dst.createVariable("v", "f4", ("lat", "lon", "doy"), chunksizes=chunks, zlib=True, complevel=1)
        dv[:] = 0
        sv = netCDF4.Dataset(src, "r")["v"]
        reads: list = []
        writes: list = []
        pv = _RecordingVarProxy(dv, reads, writes)
        sv_proxy = _RecordingVarProxy(sv, reads, writes)
        src_handle = sv
    else:
        import zarr

        zg = zarr.open_group(src, mode="w")
        zg.create_array("v", shape=src_shape, chunks=src_chunks, dtype="f4")
        zg["v"][...] = shard_vals
        zd = zarr.open_group(dst, mode="w")
        zd.create_array("v", shape=shape, chunks=chunks, dtype="f4")
        zd["v"][...] = 0
        sv = zarr.open_group(src, mode="r")["v"]
        dv = zarr.open_group(dst, mode="r+")["v"]
        reads = []
        writes = []
        pv = _RecordingVarProxy(dv, reads, writes)
        sv_proxy = _RecordingVarProxy(sv, reads, writes)
        src_handle = sv

    # One float32 row across lon*doy = 120 elems = 480 bytes; c0=4 rows = 1920 bytes.
    # slab_budget=1000 < c0*row_bytes=1920 triggers the essential sub-tiling branch.
    monkeypatch.setattr(merge_mod, "_MERGE_SLAB_BYTES", 1000)

    try:
        inf = _ShardInfo(
            path=src,
            index=0,
            count=3,
            flat_start=0,
            flat_end=5 * 24,
            total_pixels=shape[0] * shape[1],
            outer_start=5,
            outer_end=8,
            spatial_dims=("lat", "lon"),
            full_spatial_shape=(shape[0], shape[1]),
            shard_spatial_shape=(3, shape[1]),
            spatial_coords={},
            config_hash="h",
            metadata={},
        )
        merge_mod._copy_grid_var_shard(
            sv_proxy,
            pv,
            inf,
            ("lat", "lon"),
            (shape[0], shape[1]),
            is_outer=True,
        )
    finally:
        if backend == "netcdf":
            del src_handle
            ds_dst.close()
            sv_ds = netCDF4.Dataset(src, "r")
            sv_ds.close()

    assert writes, "expected at least one write"
    # Every column slice must be aligned to c1=4 and sub-tiled at 12 columns (24 / 2).
    for key, block in writes:
        assert isinstance(key, tuple) and len(key) == 3
        rs, cs, ts = key
        assert ts == slice(None)
        assert isinstance(rs, slice) and isinstance(cs, slice)
        assert cs.start % 4 == 0 and cs.stop % 4 == 0
        assert (cs.stop - cs.start) == 12
        assert block.shape == (rs.stop - rs.start, cs.stop - cs.start, shape[2])
    # Shard [5, 8) starts unaligned: one short leading alignment strip (5 -> 8),
    # never a shrink of the outer stride below c0=4 for the aligned remainder.
    row_slices = [(k[0].start, k[0].stop) for k, _ in writes]
    unaligned = {(a, b) for a, b in row_slices if a % 4 != 0}
    assert unaligned == {(5, 8)}
    # Total rows written equals shard rows * subtiles.
    assert sum(b - a for a, b in row_slices) == 3 * 2

    # Bit-exact assembled result.
    if backend == "netcdf":
        with netCDF4.Dataset(dst, "r") as ds:
            got = np.asarray(ds["v"][:])
    else:
        got = np.asarray(zarr.open_group(dst, mode="r")["v"][...])
    np.testing.assert_array_equal(got[5:8], shard_vals)
    np.testing.assert_array_equal(got[:5], 0)
    np.testing.assert_array_equal(got[8:], 0)


def test_me13_chunk_aligned_netcdf_merge_matches_single_node(tmp_path: Path, monkeypatch) -> None:
    """Chunk-aligned NetCDF4 shard copy (even with forced small slabs) is bit-exact vs full run."""
    from marine_extremes.sharding import merge as merge_mod

    # Force chunk-subtiling/alignment code paths even for the small test grid.
    monkeypatch.setattr(merge_mod, "_MERGE_SLAB_BYTES", 512)
    monkeypatch.setenv("MX_MERGE_LOCAL_STAGE", "0")

    da = _make_test_grid(start="2000-01-01", end="2002-12-31", n_lat=9, n_lon=7, seed=707)
    base = mx.DetrendedBaseline(method="linear", start="2000-01-01", end="2001-12-31")
    ref_nc = tmp_path / "ref.nc"
    with mx.detect(
        da,
        event="both",
        baseline=base,
        return_clim=True,
        return_valid_count=True,
        return_intensity_ts=True,
        out=ref_nc,
    ) as ref:
        ref_df = ref.events.to_pandas()
        ref_offsets = ref.events.grid_offsets.copy()

    shard_nc = tmp_path / "sharded.nc"
    shard_count = 3
    for rank in range(shard_count):
        with mx.detect(
            da,
            event="both",
            baseline=base,
            return_clim=True,
            return_valid_count=True,
            return_intensity_ts=True,
            out=shard_nc,
            shard=(rank, shard_count),
        ):
            pass

    merged_nc = tmp_path / "merged.nc"
    merge_shards(str(tmp_path / "sharded.shard_*_of_0003.nc"), merged_nc)
    assert len(list(tmp_path.glob(".*merge*.tmp*"))) == 0
    assert not any(".tmp." in p.name for p in tmp_path.iterdir())

    with mx.open(ref_nc) as r_ref, mx.open(merged_nc) as r_got:
        pd.testing.assert_frame_equal(r_got.events.to_pandas(), ref_df, check_exact=True)
        np.testing.assert_array_equal(r_got.events.grid_offsets, ref_offsets)
        for attr in ("clim", "thresh_high", "thresh_low", "n_valid", "intensity_ts"):
            va = getattr(r_ref, attr).values
            vb = getattr(r_got, attr).values
            assert va.dtype == vb.dtype and va.shape == vb.shape
            np.testing.assert_array_equal(va, vb)


def test_codex_m2b_staging_inside_tmpdir_4d_slab_budget_and_hdf5_async_guard(tmp_path, monkeypatch):
    import types

    from marine_extremes.execution import _writer_hdf5_safe
    from marine_extremes.sharding import merge as merge_mod
    from marine_extremes.sharding.validation import _ShardInfo

    # P0 #1: mat / mat_detectc / netcdf sinks and netcdf clim_writer must never run async.
    for fmt in ("mat", "mat_detectc", "netcdf"):
        assert not _writer_hdf5_safe(types.SimpleNamespace(fmt=fmt), None, types.SimpleNamespace(spool=object()))
    assert not _writer_hdf5_safe(
        types.SimpleNamespace(fmt="parquet"),
        types.SimpleNamespace(_fmt="netcdf"),
        types.SimpleNamespace(spool=object()),
    )
    assert _writer_hdf5_safe(
        types.SimpleNamespace(fmt="parquet"),
        types.SimpleNamespace(_fmt="zarr"),
        types.SimpleNamespace(spool=None),
    )

    # P1 #2: local staging path must live strictly inside tmpdir (never a sibling like /.tmp.tmp...).
    fake_tmp = tmp_path / "local_tmp"
    fake_out_dir = tmp_path / "nfs_out"
    fake_tmp.mkdir()
    fake_out_dir.mkdir()
    p_in = fake_out_dir / "s0.nc"
    p_in.write_bytes(b"x" * 16)
    monkeypatch.setenv("MX_MERGE_LOCAL_STAGE", "1")
    monkeypatch.setattr(merge_mod.tempfile, "gettempdir", lambda: str(fake_tmp))
    orig_stat = merge_mod.os.stat

    def _fake_stat(p, *args, **kwargs):
        st = orig_stat(p, *args, **kwargs)
        if Path(p) not in (fake_tmp, fake_out_dir):
            return st
        dev = 111 if Path(p) == fake_tmp else 222
        return types.SimpleNamespace(st_dev=dev, st_size=st.st_size, st_mode=st.st_mode, st_mtime=st.st_mtime)

    monkeypatch.setattr(merge_mod.os, "stat", _fake_stat)
    staged = merge_mod._select_netcdf_staging_path(fake_out_dir / "merged.nc", [p_in])
    assert staged.parent == fake_tmp

    # P1 #3: 4D merge slab stays strictly <= _MERGE_SLAB_BYTES (64 MiB) for (8, 3600, 7200, 366) chunks=(1, 16, 64, 366).
    max_bytes = 0

    class _Fake4D:
        shape = (8, 3600, 7200, 366)
        dtype = np.dtype(np.float64)
        ndim = 4

        def chunking(self):
            return (1, 16, 64, 366)

        def __getitem__(self, idx):
            nonlocal max_bytes
            n_elems = 1
            for s, sz in zip(idx, self.shape, strict=True):
                n_elems *= sz if s == slice(None) else (s.stop - s.start)
            max_bytes = max(max_bytes, n_elems * 8)
            return np.zeros((1,), dtype=np.float64)

        def __setitem__(self, idx, val):
            pass

    inf = _ShardInfo(
        path=p_in,
        index=0,
        count=1,
        flat_start=0,
        flat_end=8 * 3600 * 7200,
        total_pixels=8 * 3600 * 7200,
        outer_start=0,
        outer_end=1,
        spatial_dims=("depth", "lat", "lon"),
        full_spatial_shape=(8, 3600, 7200),
        shard_spatial_shape=(1, 3600, 7200),
        spatial_coords={},
        config_hash="h",
        metadata={},
    )
    fake = _Fake4D()
    merge_mod._copy_grid_var_shard(fake, fake, inf, ("depth", "lat", "lon"), (8, 3600, 7200), True)
    assert 0 < max_bytes <= merge_mod._MERGE_SLAB_BYTES


@pytest.mark.parametrize("ext", ["nc", "zarr", "npz", "mat"])
def test_float_csr_rejected_on_open_and_merge(tmp_path, ext):
    data = xr.DataArray(np.ones((10, 2)), dims=("time", "x"), coords={"time": pd.date_range("2001", periods=10)})
    mergeable = ext in ("nc", "zarr")
    with mx.detect(data, baseline=mx.FixedThreshold(0.5), out=tmp_path / f"data.{ext}",
                   shard=(0, 1) if mergeable else None) as result:
        path = result.out_path
        assert len(result.events) == 2
    offsets = np.array([0.0, 0.9, 2.0])
    if ext == "zarr":
        import zarr

        zarr.open_group(path, mode="r+")["events"].create_array("grid_offsets", data=offsets, overwrite=True)
    elif ext == "npz":
        with np.load(path) as f:
            payload = dict(f)
        payload["grid_offsets"] = offsets
        np.savez(path, **payload)
    elif ext == "mat":
        import h5py

        with h5py.File(path, "r+") as f:
            del f["grid_offsets"]
            f["grid_offsets"] = offsets[None, :]
    else:
        import netCDF4

        with netCDF4.Dataset(path, "r+") as ds:
            group = ds.groups["events"]
            group.renameVariable("grid_offsets", "old_offsets")
            group.createVariable("grid_offsets", "f8", ("grid_offsets",))[:] = offsets
        import h5py

        with h5py.File(path, "r+") as f:
            del f["events/old_offsets"]
    with pytest.raises(ValueError, match="grid_offsets"):
        mx.open(path)
    if mergeable:
        with pytest.raises(ValueError, match="grid_offsets"):
            mx.merge_shards([path], tmp_path / f"merged.{ext}")


@pytest.mark.parametrize("all_columns", [False, True])
def test_zarr_merge_rejects_truncated_event_column_before_append(tmp_path, monkeypatch, all_columns):
    import zarr

    data = _make_test_grid(n_lat=4, n_lon=2)
    paths = []
    for rank in range(2):
        with mx.detect(data, out=tmp_path / "data.zarr", shard=(rank, 2)) as result:
            paths.append(result.out_path)
    events = zarr.open_group(paths[1], mode="r+")["events"]
    for name in events.attrs["event_columns"] if all_columns else ["duration"]:
        column = events[name]
        column.resize((column.shape[0] - 1,))
    monkeypatch.setattr(zarr.Array, "append", lambda *a, **kw: pytest.fail("appended before validation"))
    with pytest.raises(ValueError, match="event|grid_offsets"):
        mx.merge_shards(paths, tmp_path / "merged.zarr")


@pytest.mark.parametrize("failure", ["copy", "replace", "companion"])
def test_merge_pair_stages_before_publication_and_rolls_back(tmp_path, monkeypatch, failure):
    import errno

    from marine_extremes.sharding import merge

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


def test_zarr_merge_requires_shard_metadata(tmp_path):
    path = tmp_path / "events.zarr"
    with mx.detect(_make_test_grid(n_lat=2, n_lon=2), out=path):
        pass
    with pytest.raises(ValueError, match="missing shard metadata"):
        mx.merge_shards([path], tmp_path / "merged.zarr")


@pytest.mark.parametrize("variable", ["intensity_ts", "events/duration", "lat"])
def test_zarr_inventory_protects_open_merge_and_delete(tmp_path, variable):
    data = _make_test_grid(n_lat=4, n_lon=2, end="2000-01-20")
    paths = []
    for rank in range(2):
        with mx.detect(data, baseline=mx.FixedThreshold(0), out=tmp_path / "s.zarr", shard=(rank, 2)) as result:
            paths.append(result.out_path)
    merged = tmp_path / "merged.zarr"
    mx.merge_shards(paths, merged)
    for store in (merged, paths[1]):
        chunk = next(p for p in (store / variable / "c").rglob("*") if p.is_file())
        chunk.unlink()
        with pytest.raises(ValueError, match="chunk"):
            mx.open(store)
    target = tmp_path / "bad.zarr"
    with pytest.raises(ValueError, match="chunk"):
        mx.merge_shards(paths, target, delete_shards=True)
    assert not target.exists() and all(p.exists() for p in paths)

def _grid() -> xr.DataArray:
    rng = np.random.default_rng(42)
    values = rng.normal(20.0, 2.0, size=(40, 2, 4)).astype(np.float32)
    return xr.DataArray(
        values,
        dims=("time", "lat", "lon"),
        coords={
            "time": np.arange("2001-01-01", "2001-02-10", dtype="datetime64[D]"),
            "lat": np.array([-10.0, 10.0]),
            "lon": np.array([100.0, 110.0, 120.0, 130.0]),
        },
        name="sst",
    )

def _options(**overrides: object) -> dict[str, object]:
    options: dict[str, object] = {
        "baseline": mx.FixedThreshold(threshold_high=19.0),
        "event": "high",
        "min_duration": 1,
        "max_gap": 0,
        "return_clim": False,
        "return_intensity_ts": True,
        "return_daily_category_ts": False,
    }
    options.update(overrides)
    return options

# From test_v1_m1_safety_provenance_resume.py
@pytest.mark.parametrize("filename", ["events.parquet", "events.nc"])
def test_resume_file_shard_skips_only_verified_matching_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, filename: str
) -> None:
    da = _grid()
    out = tmp_path / filename
    with mx.detect(da, out=out, shard=(0, 2), **_options()) as first:
        shard_path = Path(first.out_path)
        assert shard_path.exists()
        assert first.metadata["experiment_hash"]
        assert not first.metadata.get("resumed", False)

    def unexpected(*args: object, **kwargs: object) -> None:
        raise AssertionError("verified shard was recomputed")

    monkeypatch.setattr(api, "run_tiles", unexpected)
    with mx.detect(da, out=out, shard=(0, 2), resume=True, **_options()) as resumed:
        assert resumed.metadata["resumed"] is True
        assert resumed.metadata["experiment_hash"] == first.metadata["experiment_hash"]
    monkeypatch.undo()

    # Corruption is never mistaken for a successful resume.
    shard_path.write_bytes(b"corrupt parquet")
    with mx.detect(da, out=out, shard=(0, 2), resume=True, **_options()) as recomputed:
        assert not recomputed.metadata.get("resumed", False)
        assert recomputed.metadata["experiment_hash"] == first.metadata["experiment_hash"]
    assert shard_path.stat().st_size > len(b"corrupt parquet")

# From test_v1_m1_safety_provenance_resume.py
def test_resume_zarr_marker_verification_and_partial_open(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    da = _grid()
    store = tmp_path / "grid.zarr"
    options = _options()
    mx.init_zarr_output(da, store, shard_count=2, **options)
    with mx.detect(da, out=store, shard=(0, 2), zarr_region=True, **options) as first:
        run_id = first.metadata["run_id"]
        assert not first.metadata.get("resumed", False)
    marker = shard_marker_path(store, 0, 2)
    payload = json.loads(marker.read_text())
    assert payload["status"] == "complete"
    assert payload["run_id"] == run_id
    assert payload["companion_size"] > 0
    assert len(payload["companion_sha256"]) == 64

    with pytest.raises(ValueError, match="missing shards"):
        mx.open(store)
    with mx.open(store, allow_incomplete=True) as partial:
        assert partial.metadata["missing_shards"] == [1]
        assert partial.metadata["shard_completion"]["coverage_mask"] == [True, False]

    def unexpected(*args: object, **kwargs: object) -> None:
        raise AssertionError("verified zarr shard was recomputed")

    monkeypatch.setattr(api, "run_tiles", unexpected)
    with mx.detect(da, out=store, shard=(0, 2), zarr_region=True, resume=True, **options) as resumed:
        assert resumed.metadata["resumed"] is True
    monkeypatch.undo()

    marker.unlink()
    with mx.detect(da, out=store, shard=(0, 2), zarr_region=True, resume=True, **options) as recomputed:
        assert not recomputed.metadata.get("resumed", False)
    assert marker.exists()

    # Only the coordinator can rotate a run.
    changed = _options(min_duration=2)
    with pytest.raises(ValueError, match="experiment mismatch"):
        mx.detect(da, out=store, shard=(0, 2), zarr_region=True, resume=True, **changed)
    assert marker.exists()
    mx.init_zarr_output(da, store, shard_count=2, resume=True, **changed)
    assert not marker.exists()
    assert not Path(payload["companion_parquet"]).exists()
    with mx.detect(da, out=store, shard=(0, 2), zarr_region=True, resume=True, **changed) as result:
        assert result.metadata["run_id"] != run_id
        assert not result.metadata.get("resumed", False)

# From test_v1_m1_safety_provenance_resume.py
def test_empty_zarr_shard_writes_verifiable_completion_marker(tmp_path: Path) -> None:
    da = _grid()
    mask = xr.DataArray(
        np.zeros((2, 4), dtype=bool), dims=("lat", "lon"), coords={"lat": da.lat, "lon": da.lon}
    )
    store = tmp_path / "empty.zarr"
    options = _options(mask=mask)
    mx.init_zarr_output(da, store, shard_count=2, **options)
    with mx.detect(da, out=store, shard=(0, 2), zarr_region=True, **options) as result:
        assert len(result.events) == 0
    marker = json.loads(shard_marker_path(store, 0, 2).read_text())
    assert marker["status"] == "complete"
    assert marker["n_events"] == 0
    with mx.open(store, allow_incomplete=True) as partial:
        assert partial.metadata["shard_completion"]["coverage_mask"] == [True, False]

# From test_v1_m1_safety_provenance_resume.py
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

# From test_v1_m1_safety_provenance_resume.py
def test_init_zarr_resume_validates_shard_count_and_companion_integrity(tmp_path: Path) -> None:
    da = _grid()
    store = tmp_path / "grid.zarr"
    options = _options()
    mx.init_zarr_output(da, store, shard_count=2, **options)
    with pytest.raises(ValueError, match="shard_count"):
        mx.init_zarr_output(da, store, shard_count=3, resume=True, **options)
    with pytest.raises(ValueError, match="event"):
        mx.init_zarr_output(da, store, shard_count=2, resume=True, **_options(event="low"))

    with mx.detect(da, out=store, shard=(0, 2), zarr_region=True, **options):
        pass
    marker = json.loads(shard_marker_path(store, 0, 2).read_text())
    companion = Path(marker["companion_parquet"])
    assert companion.is_file()
    # Corrupt companion size: inspect_zarr_shards must flag shard 0 as mismatched.
    companion.write_bytes(b"short")
    with pytest.raises(ValueError, match="mismatched shards=\\[0\\]"):
        mx.open(store)

# From test_v1_m1_safety_provenance_resume.py
def test_sharded_minimal_provenance_reason_is_accurate(tmp_path: Path) -> None:
    da = _grid()
    out = tmp_path / "events.parquet"
    with mx.detect(da, out=out, shard=(0, 2), **_options(provenance="minimal")) as res:
        reason = res.metadata.get("hash_skipped_reason") or ""
        assert "minimal" in reason

# From test_v1_m1_safety_provenance_resume.py
def test_publish_staged_outputs_rejects_dangling_symlink(tmp_path: Path) -> None:
    from marine_extremes.io.common import publish_staged_outputs

    dangling = tmp_path / "dangling.parquet"
    dangling.symlink_to(tmp_path / "nonexistent_target.parquet")
    staged = tmp_path / ".staged.parquet"
    staged.write_bytes(b"payload")
    with pytest.raises(ValueError, match="symlink"):
        publish_staged_outputs([(staged, dangling)])
    assert dangling.is_symlink() and staged.read_bytes() == b"payload"

# From test_v1_m1_safety_provenance_resume.py
@pytest.mark.parametrize("region", [False, True])
@pytest.mark.parametrize("suffix", [".nc", ".zarr"])
def test_resume_checks_clim_root_metadata_and_output_schema(tmp_path, region, suffix):
    da = _grid()
    out = tmp_path / ("regions.zarr" if region else "result.nc")
    options = _options(baseline=mx.FixedBaseline())
    if region:
        mx.init_zarr_output(da, out, shard_count=2, **options)
    kwargs = dict(out=out, shard=(1, 2), zarr_region=region, clim_out=tmp_path / ("side" + suffix), **options)
    with mx.detect(da, **kwargs) as result:
        side = Path(result.metadata["clim_out"])
    with mx.detect(da, resume=True, **kwargs) as result:
        assert result.metadata["resumed"] and result.metadata["shard_index"] == 1
    if suffix == ".nc":
        import netCDF4

        with netCDF4.Dataset(side, "r+") as nc:
            nc.setncattr("shard_config_hash", "wrong")
    else:
        side.rename(tmp_path / "moved.zarr")
    with mx.detect(da, resume=True, **kwargs) as result:
        assert not result.metadata.get("resumed")
    kwargs.update(return_daily_category_ts=True, events_dtype="float32")
    if region:
        with pytest.raises(ValueError, match="daily_category_ts"):
            mx.detect(da, resume=True, **kwargs)
    else:
        with mx.detect(da, resume=True, **kwargs) as result:
            assert not result.metadata.get("resumed") and result.daily_category_ts is not None
        kwargs.update(events_dtype="float64")
        with mx.detect(da, resume=True, **kwargs) as result:
            assert not result.metadata.get("resumed")

# From test_v1_m1_safety_provenance_resume.py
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

# From test_v1_m1_safety_provenance_resume.py
def test_foreign_ordinary_and_legacy_region_protection(tmp_path):
    import zarr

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

# From test_v1_m1_safety_provenance_resume.py
def test_marker_integrity_and_standalone_copy(tmp_path):
    import zarr

    da = _grid()
    options = _options(baseline=mx.FixedBaseline(clim_data=da.astype("f8")))
    path = mx.init_zarr_output(da, tmp_path / "x.zarr", shard_count=1, **options)
    with mx.detect(da, out=path, shard=(0, 1), zarr_region=True, **options):
        pass
    with mx.open(path) as result:
        assert result.metadata["working_dtype"] == "float64"
        copy = result.save(tmp_path / "copy.zarr")
    with mx.open(copy) as result:
        assert "run_id" not in result.metadata
        assert result.metadata["shard_completion"]["status"] == "not_sharded"
    marker = shard_marker_path(path, 0, 1)
    payload = json.loads(marker.read_text())
    for bad in ("[", "[]", json.dumps({**payload, "companion_parquet": None}),
                json.dumps({**payload, "companion_parquet": str(copy)}),
                json.dumps({**payload, "shard_bounds": {}})):
        marker.write_text(bad)
        with pytest.raises(ValueError, match="mismatched shards"):
            mx.open(path)
    marker.write_text(json.dumps(payload))
    companion = Path(payload["companion_parquet"])
    companion.write_bytes(b"x" * companion.stat().st_size)
    with pytest.raises(ValueError, match="mismatched shards"):
        mx.open(path)
    with mx.detect(da, out=path, shard=(0, 1), zarr_region=True, resume=True, **options) as result:
        assert not result.metadata.get("resumed")
    zarr.open_group(path, mode="r+").attrs["zarr_shard_bounds"] = []
    with pytest.raises(ValueError, match="shard plan"):
        mx.open(path)

# From test_v1_m1_safety_provenance_resume.py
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

# From test_v1_m1_safety_provenance_resume.py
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

# From test_v1_m1_safety_provenance_resume.py
def test_run_change_before_marker_rolls_back_both_companions(tmp_path, monkeypatch):
    import zarr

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

# From test_v1_m1_safety_provenance_resume.py
def test_coordinator_publishes_complete_plan_and_reuses_matching_run(tmp_path, monkeypatch):
    import zarr

    from marine_extremes.sharding import zarr_init

    publish = zarr_init.publish_staged_outputs
    runs = []

    def inspect(pairs):
        stage, target = pairs[0]
        assert stage != target
        root = zarr.open_group(stage, mode="r")
        assert len(zarr_init.region_plan(root)) == 2
        runs.append(root.attrs["run_id"])
        publish(pairs)

    monkeypatch.setattr(zarr_init, "publish_staged_outputs", inspect)
    da = _grid()
    path = mx.init_zarr_output(da, tmp_path / "x.zarr", shard_count=2, **_options())
    mx.init_zarr_output(da, path, shard_count=2, resume=True, **_options())
    mx.init_zarr_output(da, path, shard_count=2, resume=True, **_options(min_duration=2))
    assert len(set(runs)) == len(runs) == 2

def _m2science_grid():
    return xr.DataArray(np.full((10, 2, 2), 2.0), dims=('time', 'j', 'i'), name='sst', coords={'time': xr.date_range('2001', periods=10), 'j': [0, 1], 'i': [1, 2], 'nav_lat': (('j', 'i'), [[13.0, 13.0], [14.0, 14.0]]), 'nav_lon': (('j', 'i'), [[-170.0, 120.0], [-170.0, 120.0]])})

# From test_v1_m2_science.py
def test_region_workers_use_common_precision(tmp_path):
    x = _m2science_grid().astype('f4')
    ref = xr.full_like(x, 2.0 - 1e-08, dtype='f8')
    base = mx.FixedBaseline(clim_data=ref)
    out = mx.init_zarr_output(x, tmp_path / 'promoted.zarr', shard_count=2, baseline=base)
    with pytest.raises(ValueError, match='experiment mismatch'):
        mx.detect(x, out=out, shard=(0, 2), zarr_region=True, baseline=base, working_dtype='float32')
    for i in range(2):
        with mx.detect(x, out=out, shard=(i, 2), zarr_region=True, baseline=base) as result:
            assert result.metadata['working_dtype'] == 'float64'
            assert len(result.events) == 2

def _m4perfplan_grid():
    values = (np.arange(64 * 3 * 4) % 60).astype('i2').reshape(64, 3, 4)
    values[11:22] = 78
    values[25:27] = -1
    values[42:46] = -2
    return xr.DataArray(values, dims=('time', 'lat', 'lon'), name='sst', coords={'time': xr.date_range('2001', periods=64), 'lat': [1, 2, 3], 'lon': [101, 102, 103, 104]}, attrs={'valid_range': np.array([1, 80], 'i2'), '_Unsigned': 'true', '_FillValue': np.int16(-1), 'scale_factor': np.float32(0.25), 'add_offset': np.float32(5)})

@pytest.fixture(scope='module')
def inputs(tmp_path_factory):
    root = tmp_path_factory.mktemp('packed')
    result = {}
    for n in (1, 2, 64):
        paths = [root / f'set{n}-{n - i:02}.nc' for i in range(n)]
        for i, path in enumerate(paths):
            _m4perfplan_grid()[i * 64 // n:(i + 1) * 64 // n].to_netcdf(path, encoding={'sst': {'zlib': True, 'chunksizes': (1, 3, 4)}})
        result[n] = paths[0] if n == 1 else paths[::-1]
    return result

# From test_v1_m4_perf_plan.py
def test_serial_fallback_and_worker_error(inputs, tmp_path, monkeypatch):
    monkeypatch.setenv('MX_SPOOL_WORKERS', '2')
    monkeypatch.setattr(runtime, 'pool_cpu_count', lambda: 1)
    assert 'unguarded' in mx.plan(inputs[2]).io_reason
    monkeypatch.setattr(runtime, 'pool_cpu_count', lambda: 2)

    def unavailable(**kwargs):
        raise OSError('spawn unavailable')
    monkeypatch.setattr(spool, 'ProcessPoolExecutor', unavailable)
    with mx.detect(inputs[2]) as result:
        assert result.metadata['io_workers'] == 1 and 'spawn unavailable' in result.metadata['io_reason']

    class BrokenReader:

        def __init__(self, **kwargs):
            pass

        def submit(self, fn, task):
            future = Future()
            future.set_exception(OSError('corrupt first slab'))
            return future

        def shutdown(self, **kwargs):
            pass
    monkeypatch.setattr(spool, 'ProcessPoolExecutor', BrokenReader)
    for strategy in ('preread', 'transpose_spool'):
        with pytest.raises(OSError, match='corrupt first slab'):
            mx.detect(inputs[2], io_strategy=strategy, spool_dir=tmp_path)
    assert not list(tmp_path.iterdir())

OPTIONS = dict(
    baseline=mx.FixedThreshold(0), return_clim=False, return_intensity_ts=True, return_daily_category_ts=False
)

# From test_v1_r1_io_sharding_fixes.py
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

@pytest.fixture
def grid():
    return make_grid_da(shape=(4, 3)).isel(time=slice(12)).assign_coords(lat=np.arange(4))

# From test_v1_r1_io_sharding_fixes.py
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

# From test_v1_r1_io_sharding_fixes.py
def test_clim_writer_respects_output_lock(tmp_path):
    target = tmp_path / "clim.nc"
    with common._output_lock(target), pytest.raises(ValueError, match="locked"):
        mx.detect(make_grid_da(), baseline=mx.FixedBaseline(), clim_out=target)
    assert not target.exists()

# From test_v1_r1_io_sharding_fixes.py
def test_post_verify_replacement_retains_backup_and_rolls_back_pair(tmp_path):
    a, b, x, y, other = [tmp_path / name for name in ("a", "b", "x", "y", "other")]
    for path in (a, b, x, y, other):
        path.write_text(path.name)
    with pytest.raises(OSError, match="destination changed"):
        common.publish_staged_outputs([(x, a), (y, b)], verify=lambda: other.replace(a))
    assert a.read_text() == "other" and b.read_text() == "b"
    assert next(tmp_path.glob(".a.old.*")).read_text() == "a"

# From test_v1_r1_io_sharding_fixes.py
def test_foreign_directory_appears_after_preflight(tmp_path):
    stage, target = tmp_path / "stage.zarr", tmp_path / "out.zarr"
    common.validate_save_target(target)
    stage.mkdir()
    target.mkdir()
    (target / "unrelated").write_text("keep")
    with pytest.raises(FileExistsError, match="foreign"):
        common.publish_staged_outputs([(stage, target)])
    assert (target / "unrelated").read_text() == "keep"

# From test_v1_r1_io_sharding_fixes.py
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

# From test_v1_r1_io_sharding_fixes.py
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
    marker = json.loads(_r1ioshardingfixes_shard_marker_path(store, 1, 2).read_text())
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

# From test_v1_r1_io_sharding_fixes.py
@pytest.mark.parametrize('change_shape', [True, False])
def test_save_rejects_mismatched_grids(tmp_path, grid, change_shape):
    with mx.detect(grid, **OPTIONS) as result:
        arr = result.intensity_ts
        result.intensity_ts = arr.isel(lat=slice(1)) if change_shape else arr.assign_coords(lat=arr.lat + 1)
        with pytest.raises(ValueError, match='spatial shape or coordinates'):
            result.save(tmp_path / 'mismatch.nc')

# From test_v1_r1_io_sharding_fixes.py
def test_region_init_resolves_squeeze_alias(tmp_path, grid):
    da = grid.rename(lat='latitude', lon='longitude')
    options = dict(region={'lat': [0, 0]}, squeeze_singleton='lat', **OPTIONS)
    path = mx.init_zarr_output(da, tmp_path / 'region.zarr', shard_count=2, **options)
    with mx.detect(da, out=path, zarr_region=True, shard=(0, 2), **options) as result:
        assert result.intensity_ts.dims == ('longitude', 'time')

# From test_v1_r1_io_sharding_fixes.py
def test_merged_trend_sample_count_preserves_int64(tmp_path):
    da = make_grid_da()
    out, clim = (tmp_path / 'merged.nc', tmp_path / 'clim.nc')
    shards = []
    for i in range(2):
        with mx.detect(da, baseline=mx.DetrendedBaseline(), out=out, clim_out=clim, shard=(i, 2)) as result:
            shards.append(result.out_path)
    mx.merge_shards(shards, out, clim_out=clim)
    with netCDF4.Dataset(clim) as ds:
        assert ds['trend_n_fit'].dtype == np.dtype('int64')
        np.testing.assert_array_equal(ds['trend_n_fit'][:], da.sizes['time'])

def _write_shards(tmp_path, grid):
    shards, clims = [], []
    for i in range(2):
        with mx.detect(grid, out=tmp_path / f"s{i}.parquet", clim_out=tmp_path / f"c{i}.nc", shard=(i, 2),
                       baseline=mx.FixedBaseline(), **{k: v for k, v in OPTIONS.items() if k != "baseline"}) as result:
            shards.append(Path(result.out_path))
            clims.append(Path(result.metadata["clim_out"]))
    return shards, clims

# From test_v1_r2_io_sharding_parity_fixes.py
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

# From test_v1_r2_io_sharding_parity_fixes.py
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

def _chunk_file(var_dir: Path) -> Path:
    files = [p for p in (var_dir / "c").iterdir() if p.is_file()]  # chunk payloads only, never zarr.json
    assert files, f"no chunks under {var_dir}"
    return sorted(files)[0]

# From test_v1_r2_io_sharding_parity_fixes.py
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

# From test_v1_r2_io_sharding_parity_fixes.py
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
    marker_path = _r2ioshardingparityfixes_shard_marker_path(store, 0, 2)
    marker = json.loads(marker_path.read_text())
    marker_path.write_text(json.dumps({**marker, 'shard_config_hash': '0' * 64}))
    report = inspect()
    assert report['status'] == 'incomplete' and report['mismatched_shards'] == [0, 1], 'inconsistent shard_config_hash accepted'
    marker_path.write_text(json.dumps(marker))
    assert inspect()['status'] == 'complete'
    table = pq.read_table(companions[1])
    pq.write_table(table.slice(0, table.num_rows - 1), companions[1])
    marker_path = _r2ioshardingparityfixes_shard_marker_path(store, 1, 2)
    marker = json.loads(marker_path.read_text())
    marker_path.write_text(json.dumps({**marker, 'companion_size': companions[1].stat().st_size, 'companion_sha256': zarr_mod.file_sha256(companions[1])}))
    report = inspect()
    assert report['status'] == 'incomplete' and report['mismatched_shards'] == [1], 'tampered companion row count accepted'

# From test_v1_r2_io_sharding_parity_fixes.py
@pytest.mark.parametrize('name', ['lat+', 'a['])
def test_zarr_resume_literal_dimension(tmp_path, grid, name):
    data = grid.rename(lat=name)
    for repeat in (False, True):
        with mx.detect(data, out=tmp_path / 's.zarr', resume=True, shard=(0, 1), **OPTIONS) as result:
            assert bool(result.metadata.get('resumed')) == repeat

# From test_v1_r2_io_sharding_parity_fixes.py
@pytest.mark.parametrize('coord', ['lat', 'lon', 'time'])
def test_shared_zarr_missing_coordinate(tmp_path, grid, coord):
    store = mx.init_zarr_output(grid, tmp_path / 's.zarr', shard_count=2, **OPTIONS)
    for i in range(2):
        with mx.detect(grid, out=store, shard=(i, 2), zarr_region=True, **OPTIONS):
            pass
    _chunk_file(store / coord).unlink()
    with pytest.raises(ValueError, match='coordinate'):
        mx.open(store)

# From test_v1_rc3_audit_fixes.py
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

# From test_v1_rc3_audit_fixes.py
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

# From test_v1_rc3_audit_fixes.py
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

# From test_v1_rc3_audit_fixes.py
def test_f05_damaged_modern_zarr_manifest_rejected(tmp_path: Path) -> None:
    da = _daily_sst()
    base = mx.FixedBaseline('2000', '2002')
    store = tmp_path / 'damaged.zarr'
    mx.init_zarr_output(da, store, shard_count=2, baseline=base, return_clim=True)
    root = zarr.open_group(str(store), mode='r+')
    del root.attrs['run_id']
    with pytest.raises(ValueError, match='not initialized|invalid run_id|manifest'):
        _rc3auditfixes_inspect_zarr_shards(zarr.open_group(str(store), mode='r'), store)
    with pytest.raises(ValueError):
        mx.open(store)

# From test_v1_rc3_audit_fixes.py
def test_f08_zarr_worker_hashes_only_own_shard(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import marine_extremes.io.zarr as zarr_mod
    da = _daily_sst(n_lat=6, n_lon=2)
    base = mx.FixedBaseline('2000', '2002')
    store = tmp_path / 'sharded.zarr'
    mx.init_zarr_output(da, store, shard_count=3, baseline=base, return_clim=True)
    for idx in range(2):
        r = mx.detect(da, baseline=base, shard=f'{idx}/3', out=store, zarr_region=True, return_clim=True)
        r.close()
    hashed: list[Path] = []
    real_sha = zarr_mod.file_sha256

    def spy_sha(path: Path) -> str:
        hashed.append(Path(path))
        return real_sha(path)
    monkeypatch.setattr(zarr_mod, 'file_sha256', spy_sha)
    r2 = mx.detect(da, baseline=base, shard='2/3', out=store, zarr_region=True, return_clim=True)
    r2.close()
    assert hashed and all('shard_0002_of_0003' in p.name for p in hashed)
    hashed.clear()
    r1 = mx.detect(da, baseline=base, shard='1/3', out=store, zarr_region=True, return_clim=True, resume=True)
    assert r1.metadata.get('resumed') is True
    r1.close()
    assert len(hashed) == 1 and 'shard_0001_of_0003' in hashed[0].name

# From test_v1_rc3_audit_fixes.py
def test_f09_init_zarr_output_matches_detrended_replay_working_dtype(tmp_path: Path) -> None:
    da = _daily_sst(dtype=np.float32, trend=0.005)
    clim_path = tmp_path / 'detrended_clim.nc'
    ds_clim = mx.compute_climatology(da, baseline=mx.DetrendedBaseline(method='linear', start='2000', end='2002'), working_dtype='auto')
    assert ds_clim['seas'].dtype == np.float64
    assert ds_clim.attrs['trend_input_dtype'] == 'float32'
    ds_clim.to_netcdf(clim_path)
    ext = mx.ExternalClimatology(seas=clim_path, thresh_high=clim_path)
    store = tmp_path / 'replay.zarr'
    mx.init_zarr_output(da, store, shard_count=2, baseline=ext, return_intensity_ts=True, working_dtype='auto')
    root = zarr.open_group(str(store), mode='r')
    assert root.attrs['working_dtype'] == 'float32'
    r0 = mx.detect(da, baseline=ext, shard='0/2', out=store, zarr_region=True, return_intensity_ts=True, working_dtype='auto')
    r0.close()
    root_rw = zarr.open_group(str(store), mode='r+')
    root_rw.attrs['working_dtype'] = 'float64'
    meta = json.loads(root_rw.attrs['marine_extremes_metadata_json'])
    meta['working_dtype'] = 'float64'
    root_rw.attrs['marine_extremes_metadata_json'] = json.dumps(meta)
    with pytest.raises(ValueError, match='working_dtype'):
        mx.detect(da, baseline=ext, shard='1/2', out=store, zarr_region=True, return_intensity_ts=True, working_dtype='auto')


def test_shard_output_path_is_idempotent_and_rejects_conflicts():
    spec = ShardSpec(0, 2)
    for name in ("result.parquet", "result"):
        path = shard_output_path(Path(name), spec)
        assert shard_output_path(path, spec) == path
        with pytest.raises(ValueError, match="conflicts"):
            shard_output_path(path, ShardSpec(1, 2))
