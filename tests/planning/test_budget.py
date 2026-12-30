from __future__ import annotations

import builtins
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import marine_extremes as mx
from marine_extremes import runtime, streaming
from marine_extremes import runtime as runtime_mod
from marine_extremes.streaming import estimate_max_tile_pixels
from tests.support.synthetic import make_spool_grid

_SCHEDULER_ENV_VARS = (
    "SLURM_MEM_PER_NODE",
    "SLURM_MEM_PER_CPU",
    "SLURM_CPUS_PER_TASK",
    "SLURM_CPUS_ON_NODE",
    "SLURM_NTASKS_PER_NODE",
    "SLURM_TASKS_PER_NODE",
    "SLURM_NODEID",
    "SLURM_STEP_NUM_TASKS",
    "PBS_RESC_MEM",
    "PBS_NP",
    "NCPUS",
    "OMPI_COMM_WORLD_LOCAL_SIZE",
    "PMI_LOCAL_SIZE",
)


def _clear_scheduler_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for var in _SCHEDULER_ENV_VARS:
        monkeypatch.delenv(var, raising=False)


def _forbid_cgroup_reads(monkeypatch: pytest.MonkeyPatch) -> None:

    def raise_oserror(self: Path, **kwargs: Any) -> str:
        raise OSError('no cgroup fixture')
    monkeypatch.setattr(runtime.Path, 'read_text', raise_oserror)


def _patch_meminfo(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, meminfo_kb: int) -> None:
    meminfo = tmp_path / 'meminfo'
    meminfo.write_text(f'MemTotal: {meminfo_kb} kB\nMemAvailable: {meminfo_kb} kB\n', encoding='ascii')
    real_open = builtins.open

    def fake_open(file: Any, *args: Any, **kwargs: Any) -> Any:
        if str(file) == '/proc/meminfo':
            return real_open(meminfo, *args, **kwargs)
        return real_open(file, *args, **kwargs)
    monkeypatch.setattr(builtins, 'open', fake_open)


@pytest.mark.l1
def test_memory_limit_auto(monkeypatch):
    from marine_extremes.runtime import parse_memory_limit

    assert parse_memory_limit("auto") > 0
    # Compare spellings against one fixed budget, independent of other processes.
    monkeypatch.setattr(runtime_mod, "_memory_limits", lambda: (2**30, None, None, None))
    assert parse_memory_limit("AUTO") == parse_memory_limit("auto") == int(0.8 * 2**30)
    assert parse_memory_limit("4GB") == 4 * 1000**3
    with pytest.raises(ValueError):
        parse_memory_limit("automatic")


def test_memory_limit_auto_meminfo_and_floor(monkeypatch, tmp_path):
    import builtins


    meminfo = tmp_path / "meminfo"
    meminfo.write_text("MemTotal:       32000000 kB\nMemAvailable:   10000000 kB\n", encoding="ascii")
    real_open = builtins.open

    def fake_open(file, *args, **kwargs):
        if str(file) == "/proc/meminfo":
            return real_open(meminfo, *args, **kwargs)
        return real_open(file, *args, **kwargs)

    monkeypatch.setattr(builtins, "open", fake_open)
    monkeypatch.setattr(runtime.Path, "read_text", lambda self, **kw: (_ for _ in ()).throw(OSError()))
    assert runtime.parse_memory_limit("auto") == int(10_000_000 * 1024 * 0.8)

    meminfo.write_text("MemAvailable:   1000 kB\n", encoding="ascii")
    assert runtime.parse_memory_limit("auto") == 512 * 1024**2


def test_slurm_mem_per_node_local_tasks_and_pbs_np_cpu_cap(monkeypatch: pytest.MonkeyPatch) -> None:
    """SLURM_MEM_PER_NODE divides by per-node local tasks (not job-wide), and PBS_NP caps at os.cpu_count()."""
    for v in (
        "SLURM_MEM_PER_NODE",
        "SLURM_MEM_PER_CPU",
        "SLURM_CPUS_PER_TASK",
        "SLURM_CPUS_ON_NODE",
        "SLURM_NTASKS_PER_NODE",
        "SLURM_TASKS_PER_NODE",
        "SLURM_NODEID",
        "SLURM_STEP_NUM_TASKS",
        "OMPI_COMM_WORLD_LOCAL_SIZE",
        "PMI_LOCAL_SIZE",
        "PBS_RESC_MEM",
        "RAYON_NUM_THREADS",
        "NCPUS",
        "PBS_NP",
    ):
        monkeypatch.delenv(v, raising=False)

    monkeypatch.setenv("SLURM_MEM_PER_NODE", "32768")  # 32 GiB
    monkeypatch.setenv("SLURM_STEP_NUM_TASKS", "64")  # job-wide: must NOT divide per-node RAM
    assert runtime_mod._scheduler_memory_bytes() == 32768 * 1024**2

    monkeypatch.setenv("SLURM_TASKS_PER_NODE", "4(x2)")
    assert runtime_mod._scheduler_memory_bytes() == (32768 * 1024**2) // 4

    # Heterogeneous SLURM_TASKS_PER_NODE respects SLURM_NODEID and falls back to max when unset
    monkeypatch.setenv("SLURM_TASKS_PER_NODE", "1(x2),4")
    assert runtime_mod._scheduler_memory_bytes() == (32768 * 1024**2) // 4
    monkeypatch.setenv("SLURM_NODEID", "1")
    assert runtime_mod._scheduler_memory_bytes() == 32768 * 1024**2
    monkeypatch.setenv("SLURM_NODEID", "2")
    assert runtime_mod._scheduler_memory_bytes() == (32768 * 1024**2) // 4
    monkeypatch.delenv("SLURM_NODEID")

    monkeypatch.setenv("OMPI_COMM_WORLD_LOCAL_SIZE", "8")
    assert runtime_mod._scheduler_memory_bytes() == (32768 * 1024**2) // 8

    # PBS_RESC_MEM also divides by per-node local MPI rank count
    monkeypatch.delenv("SLURM_MEM_PER_NODE")
    monkeypatch.delenv("SLURM_TASKS_PER_NODE")
    monkeypatch.setenv("PBS_RESC_MEM", "16G")
    assert runtime_mod._scheduler_memory_bytes() == (16 * 1024**3) // 8

    # PBS_NP capped by os.cpu_count() when sched_getaffinity is unavailable
    monkeypatch.delattr(runtime_mod.os, "sched_getaffinity", raising=False)
    monkeypatch.setattr(runtime_mod.os, "cpu_count", lambda: 16)
    monkeypatch.setenv("PBS_NP", "128")
    assert runtime_mod.resolve_thread_count() == 16


def test_r01_pbs_resc_mem_cap_smaller_than_floor_is_hard_ceiling(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _clear_scheduler_env(monkeypatch)
    _patch_meminfo(monkeypatch, tmp_path, 64 * 1024 * 1024)
    _forbid_cgroup_reads(monkeypatch)
    monkeypatch.setenv('PBS_RESC_MEM', '256mb')
    allowed = runtime.parse_memory_limit('auto')
    assert 0 < allowed <= 256 * 1024 ** 2
    assert allowed == int(256 * 1000 ** 2 * 0.8)
    probe = runtime.probe_host_resources()
    assert set(probe) == {'avail_bytes', 'hard_cap_bytes', 'scheduler_cap_bytes', 'cgroup_cap_bytes', 'auto_budget_bytes', 'cpu_quota', 'nofile_soft', 'nofile_hard'}
    assert probe['avail_bytes'] == 64 * 1024 ** 3
    assert probe['scheduler_cap_bytes'] == 256 * 1000 ** 2
    assert probe['cgroup_cap_bytes'] is None
    assert probe['hard_cap_bytes'] == 256 * 1000 ** 2
    assert probe['auto_budget_bytes'] == allowed


def test_r01_cgroup_cap_precedence_and_kernel_sentinels(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _clear_scheduler_env(monkeypatch)
    _patch_meminfo(monkeypatch, tmp_path, 64 * 1024 * 1024)
    monkeypatch.setenv('SLURM_MEM_PER_NODE', '1024')
    cgroup_values = {'/sys/fs/cgroup/memory.max': 'max\n', '/sys/fs/cgroup/memory/memory.limit_in_bytes': '9223372036854771712\n'}

    def fake_read_text(self: Path, **kwargs: Any) -> str:
        key = str(self)
        if key in cgroup_values:
            return cgroup_values[key]
        raise OSError(key)
    monkeypatch.setattr(runtime.Path, 'read_text', fake_read_text)
    probe = runtime.probe_host_resources()
    assert probe['cgroup_cap_bytes'] is None
    assert probe['scheduler_cap_bytes'] == 1024 * 1024 ** 2
    assert probe['hard_cap_bytes'] == 1024 * 1024 ** 2
    assert probe['auto_budget_bytes'] == int(1024 * 1024 ** 2 * 0.8)
    cgroup_values['/sys/fs/cgroup/memory.max'] = '536870912\n'
    probe = runtime.probe_host_resources()
    assert probe['cgroup_cap_bytes'] == 512 * 1024 ** 2
    assert probe['hard_cap_bytes'] == 512 * 1024 ** 2
    assert probe['auto_budget_bytes'] == int(512 * 1024 ** 2 * 0.8)
    assert probe['auto_budget_bytes'] <= probe['hard_cap_bytes']


def test_r01_hard_cap_never_exceeded_when_available_memory_is_tiny(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _clear_scheduler_env(monkeypatch)
    _patch_meminfo(monkeypatch, tmp_path, 1000)
    _forbid_cgroup_reads(monkeypatch)
    monkeypatch.setenv('SLURM_MEM_PER_NODE', '4096')
    allowed = runtime.parse_memory_limit('auto')
    assert 0 < allowed <= 1000 * 1024
    assert allowed == int(1000 * 1024 * 0.8)


@pytest.mark.parametrize('value', [True, False, 0, -1, float('nan'), float('inf'), float('-inf'), 'nan', 'inf', '1' * 400 + 'GB', '-1GB', '0', 'automatic', None, object()])
def test_r01_parse_memory_limit_rejects_invalid_values(value: Any) -> None:
    with pytest.raises(ValueError):
        runtime.parse_memory_limit(value)


def test_r01_nested_cgroup_usage_and_multitask_quotas(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _clear_scheduler_env(monkeypatch)
    _patch_meminfo(monkeypatch, tmp_path, 64 * 1024 * 1024)
    gib = 1024 ** 3
    cgroup_files = {'/proc/self/cgroup': '0::/kubepods.slice/pod123\n', '/sys/fs/cgroup/memory.max': 'max\n', '/sys/fs/cgroup/kubepods.slice/memory.max': str(10 * gib) + '\n', '/sys/fs/cgroup/kubepods.slice/memory.current': str(9 * gib) + '\n', '/sys/fs/cgroup/kubepods.slice/pod123/memory.max': 'max\n'}

    def fake_read_text(self: Path, **kwargs: Any) -> str:
        key = str(self)
        if key in cgroup_files:
            return cgroup_files[key]
        raise OSError(key)
    monkeypatch.setattr(runtime.Path, 'read_text', fake_read_text)
    probe = runtime.probe_host_resources()
    assert probe['cgroup_cap_bytes'] == 10 * gib
    assert probe['avail_bytes'] == 1 * gib
    assert probe['auto_budget_bytes'] == runtime._auto_memory_bytes() == int(1 * gib * 0.8)
    monkeypatch.setenv('SLURM_MEM_PER_NODE', '0MB')
    monkeypatch.setenv('SLURM_MEM_PER_CPU', '512')
    assert runtime._scheduler_memory_bytes() is None
    _clear_scheduler_env(monkeypatch)
    monkeypatch.setattr(runtime.os, 'cpu_count', lambda: 64)
    if hasattr(runtime.os, 'sched_getaffinity'):
        monkeypatch.setattr(runtime.os, 'sched_getaffinity', lambda pid: set(range(32)))
    monkeypatch.setenv('SLURM_NTASKS_PER_NODE', '4')
    monkeypatch.setenv('SLURM_CPUS_ON_NODE', '32')
    assert runtime._cpu_quota() == 8
    _clear_scheduler_env(monkeypatch)
    monkeypatch.setenv('PBS_NP', '56')
    monkeypatch.setenv('PBS_NUM_NODES', '2')
    assert runtime._cpu_quota() == 28


def test_r01_unconstrained_auto_budget_unchanged(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _clear_scheduler_env(monkeypatch)
    _forbid_cgroup_reads(monkeypatch)
    _patch_meminfo(monkeypatch, tmp_path, 64 * 1024 * 1024)
    assert runtime.parse_memory_limit('auto') == int(64 * 1024 ** 3 * 0.8)


@pytest.mark.parametrize('variable', ['SLURM_CPUS_ON_NODE', 'PBS_NP', 'NCPUS'])
def test_node_quota_before_rank_affinity(monkeypatch, variable):
    _clear_scheduler_env(monkeypatch)
    monkeypatch.setenv('PBS_NUM_NODES', '1')
    monkeypatch.setenv('OMPI_COMM_WORLD_LOCAL_SIZE', '4')
    monkeypatch.setenv(variable, '32')
    for pinned in (8, 32, 4):
        monkeypatch.setattr(runtime.os, 'sched_getaffinity', lambda pid, n=pinned: set(range(n)), raising=False)
        assert runtime._cpu_quota() == min(8, pinned)


def test_r1_m03_cgroup_auto_budget_ignores_reclaimable_page_cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cg = tmp_path / 'cg'
    cg.mkdir()
    gib = 1024 ** 3
    (cg / 'memory.max').write_text(str(64 * gib), encoding='ascii')
    (cg / 'memory.current').write_text(str(63 * gib), encoding='ascii')
    (cg / 'memory.stat').write_text(f'anon {3 * gib}\nfile {60 * gib}\n', encoding='ascii')
    monkeypatch.setattr(runtime, '_cgroup_memory_dirs', lambda: [(cg, 'memory.max', 'memory.current')])
    cap, avail = runtime._cgroup_memory_limits()
    assert cap == 64 * gib
    assert avail == 61 * gib
    budget = runtime._compute_auto_memory_budget(avail, cap)
    assert budget == int(61 * gib * 0.8)


def test_r1_m12_tile_sizing_accounts_for_high_frequency_events() -> None:
    cap_normal = estimate_max_tile_pixels(1024 ** 3, 0, 1000, return_clim=False, return_intensity_ts=False, return_daily_category_ts=False, return_event_category_ts=False, extra_curves_count=3, n_input_time=1000, min_duration=5, n_event_dirs=1)
    cap_dense = estimate_max_tile_pixels(1024 ** 3, 0, 1000, return_clim=False, return_intensity_ts=False, return_daily_category_ts=False, return_event_category_ts=False, extra_curves_count=3, n_input_time=1000, min_duration=1, n_event_dirs=2)
    assert cap_dense < 10000
    assert cap_dense < cap_normal


def test_r2_05_cgroup_v2_counts_shmem_and_nonreclaimable_file(tmp_path: Path, monkeypatch) -> None:
    gib = 1024 ** 3
    (tmp_path / 'memory.max').write_text(str(8 * gib))
    (tmp_path / 'memory.current').write_text(str(7 * gib))
    (tmp_path / 'memory.stat').write_text(f'anon {gib}\nshmem {6 * gib}\nfile {6 * gib}\ninactive_file 0\nactive_file 0\n')
    monkeypatch.setattr(runtime, '_cgroup_memory_dirs', lambda: [(tmp_path, 'memory.max', 'memory.current')])
    cap, available = runtime._cgroup_memory_limits()
    assert cap == 8 * gib
    assert available is not None and available <= gib


def test_r2_07_event_budget_allows_zero_directions_and_bounds_dense_events() -> None:
    common = dict(n_clim_time=400, n_det_time=400, return_clim=True, return_intensity_ts=True, return_daily_category_ts=True, return_event_category_ts=True, input_itemsize=8)
    dense = streaming.estimate_max_tile_pixels(8 * 1024 ** 2, n_event_dirs=2, **common)
    no_events = streaming.estimate_max_tile_pixels(8 * 1024 ** 2, n_event_dirs=0, **common)
    assert dense >= 1
    assert no_events > dense


@pytest.mark.parametrize('fraction', [0.75, 0.8, 0.85])
def test_r2_07_explicit_preread_never_plans_over_budget(fraction: float, monkeypatch) -> None:
    data = make_spool_grid(n_time=120, n_lat=32, n_lon=16)
    array_bytes = data.size * np.dtype(np.float64).itemsize
    budget = int(array_bytes / fraction)
    budgets = []
    estimate = streaming.estimate_max_tile_pixels

    def record_budget(memory_limit_bytes, *args, **kwargs):
        budgets.append(memory_limit_bytes)
        return estimate(memory_limit_bytes, *args, **kwargs)
    monkeypatch.setattr(streaming, 'estimate_max_tile_pixels', record_budget)
    plan = mx.plan(data, baseline=mx.FixedThreshold(20.0), io_strategy='preread', working_dtype='float64', memory_limit=budget, return_clim=False, return_intensity=False, return_daily_category=False, return_event_category=False)
    assert plan.feasible
    assert budgets[-1] == budget - array_bytes
    assert plan.estimated_peak_rss_bytes <= budget


def test_r2_07_flat_shard_preread_plan_is_feasible() -> None:
    plan = mx.plan(make_spool_grid(n_lat=2, n_lon=6), baseline=mx.FixedThreshold(20.0), io_strategy='preread', shard='3/4', memory_limit='8MiB')
    assert plan.feasible


def test_r2_11_large_heatwaver_moving_plan_is_bounded() -> None:
    data = make_spool_grid(n_time=45 * 365, n_lat=2, n_lon=2, dtype=np.float32)
    plan = mx.plan(data, baseline=mx.MovingBaseline(window_years=1), compat='heatwaveR', window_half_width=16500, memory_limit='64MiB', return_clim=False, return_intensity_ts=False)
    assert plan.feasible


def test_moving_schedule_accounts_for_all_strategies_and_calendars() -> None:
    import pandas as pd
    import xarray as xr

    from marine_extremes.calendar import encode_time_axis

    time_50y = pd.date_range("2000-01-01", "2049-12-31")
    cal = encode_time_axis(time_50y)

    # All feb29_mode policies must enforce tight budgets and report positive schedule_bytes when feasible.
    for policy in ("interp_59_61", "window_direct", "oliver_matrix", "heatwaver_series"):
        with pytest.raises(MemoryError):
            mx._core.MovingPlan(
                cal.years,
                cal.doys,
                cal.years,
                366,
                31,
                True,
                "shrink",
                0.9,
                0.1,
                5,
                31,
                0.0,
                "type7",
                policy,
                "omit",
                det_doys=cal.doys,
                memory_limit=1 << 20,
            )
        pl = mx._core.MovingPlan(
            cal.years,
            cal.doys,
            cal.years,
            366,
            31,
            True,
            "shrink",
            0.9,
            0.1,
            5,
            31,
            0.0,
            "type7",
            policy,
            "omit",
            det_doys=cal.doys,
            memory_limit=64 << 20,
        )
        assert pl.schedule_bytes > (1 << 20)

    # mx.plan must reflect the moving schedule bytes under standard compat too.
    with pytest.raises(MemoryError):
        mx.plan(
            np.zeros(len(time_50y), dtype=np.float32),
            time=time_50y,
            baseline=mx.MovingBaseline(window_years=31, boundary="shrink"),
            out="estimate.parquet",
            memory_limit=1 << 20,
        )
    ok_plan = mx.plan(
        np.zeros(len(time_50y), dtype=np.float32),
        time=time_50y,
        baseline=mx.MovingBaseline(window_years=31, boundary="shrink"),
        out="estimate.parquet",
        memory_limit="64MiB",
    )
    assert ok_plan.feasible
    assert ok_plan.baseline_and_mask_bytes > (1 << 20)

    # 500-year noleap calendar under heatwaveR must not report 0 schedule bytes or silently exceed 16 MiB.
    t_noleap = xr.date_range("1501-01-01", periods=500 * 365, calendar="noleap", use_cftime=True)
    da_noleap = xr.DataArray(np.ones(len(t_noleap), dtype=np.float32), dims=("time",), coords={"time": t_noleap})
    with pytest.raises(MemoryError):
        mx.plan(da_noleap, baseline=mx.MovingBaseline(window_years=31), compat="heatwaveR", memory_limit="16MiB")

    t_noleap_50 = xr.date_range("1501-01-01", periods=50 * 365, calendar="noleap", use_cftime=True)
    da_noleap_50 = xr.DataArray(np.ones(len(t_noleap_50), dtype=np.float32), dims=("time",), coords={"time": t_noleap_50})
    noleap_ok = mx.plan(
        da_noleap_50, baseline=mx.MovingBaseline(window_years=31), compat="heatwaveR", memory_limit="64MiB"
    )
    assert noleap_ok.feasible
    assert noleap_ok.baseline_and_mask_bytes > (1 << 20)
