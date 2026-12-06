"""Tests for M3: HPC scheduler/hardware awareness, spatial sharding, lossless merge, and Zarr region writes."""

from __future__ import annotations

import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import xarray as xr
import yaml

import marine_extremes as mx
from marine_extremes import _core
from marine_extremes import runtime as runtime_mod
from marine_extremes.config import main as run_cli_main
from marine_extremes.sharding import (
    ShardSpec,
    compute_shard_spatial_bounds,
    init_zarr_output,
    main_merge,
    merge_shards,
    parse_shard,
    shard_output_path,
)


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

    # 5. Tiny scheduler cap still respects 512 MiB floor
    monkeypatch.setenv("PBS_RESC_MEM", "256m")
    assert runtime_mod.parse_memory_limit("auto") == 512 * 1024**2


def test_runtime_resolve_thread_count_and_configure_threads(monkeypatch: pytest.MonkeyPatch) -> None:
    _clear_hpc_env(monkeypatch)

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
