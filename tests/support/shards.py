from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import xarray as xr

import marine_extremes as mx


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


OPTIONS = dict(
    baseline=mx.FixedThreshold(0), return_clim=False, return_intensity_ts=True, return_daily_category_ts=False
)
