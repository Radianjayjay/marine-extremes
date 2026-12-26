# marine-extremes benchmarks

All benchmark scripts live at their stable top-level paths for backward
compatibility, with shared array generation and measurement helpers under
`benchmarks/common/`:

- `common/synth.py` — deterministic synthetic ocean AR(1) + seasonal SST grids.
- `common/runner.py` — walltime (`perf_counter`), peak RSS (`/proc/self/status`
  VmHWM with `ru_maxrss` fallback), and JSON capture helpers.

## Methodology

- **Hardware**: record CPU model, physical/logical core count, RAM, storage
  (NVMe/network), and OS kernel. For HPC runs, fix the node count, task/rank
  layout, and thread placement (`RAYON_NUM_THREADS`, `OMP_NUM_THREADS`).
- **Environment**: always pin the git commit, `marine-extremes` version,
  Python version, Rust toolchain, and key package versions (`numpy`, `xarray`,
  `pyarrow`, `zarr`, `netCDF4`/`h5py`).
- **Measurement**: run each workload in a fresh process; report wall time,
  `compute_sec` where available, peak RSS (VmHWM), and event counts. Discard
  warm-up iterations and use medians for repeated runs (`bench_moving.py` does
  this automatically and checks Arrow event-table digests).
- **Reproducibility**: keep the full host/thread settings in the JSON output
  and compare release candidates with identical settings on the same host.

## Running

```bash
# Synthetic 100x100x40yr grid: Fixed, Detrended, Moving baselines
PYTHONPATH="$PWD/python" python benchmarks/bench_global_scale.py --json benchmarks/results/global_scale.json

# Moving-baseline timing + event-table digest regression check
RAYON_NUM_THREADS=4 PYTHONPATH="$PWD/python" python benchmarks/bench_moving.py > benchmarks/results/baseline.json
RAYON_NUM_THREADS=4 PYTHONPATH="$PWD/python" python benchmarks/bench_moving.py --compare benchmarks/results/baseline.json

# Full-global OISST workloads (one subprocess per workload)
PYTHONPATH="$PWD/python" python benchmarks/bench_oisst_global.py /path/to/OISST_1982_2025_r360x180.nc

# Full OISST single vs two-shard parity (see script docstring for mode sequence)
PYTHONPATH="$PWD/python" python benchmarks/bench_oisst_shards.py single data.nc work/ --reference work/
```

`benchmarks/results/`, `data/`, and `outputs/` are gitignored.

## Group HPC cluster results (M4: v0.2.5 vs v0.2.4, Wave 0–3)

> Placeholder table — populate after M4 cluster verification on the shared
> hardware/environment described above. Do not mix hosts or thread counts
> between columns.

| Wave | Workload | Dataset / Grid | Nodes × Tasks | Threads | v0.2.4 wall (s) | v0.2.5 wall (s) | Speedup | v0.2.4 peak RSS | v0.2.5 peak RSS | Events (parity) | Notes |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | _baseline smoke_ | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD |
| 1 | _fixed baseline global_ | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD |
| 2 | _moving 31-yr global_ | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD |
| 3 | _sharded / Zarr regional_ | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD |

**Host / environment record**

- Cluster / partition: TBD
- CPU model / cores: TBD
- RAM / node: TBD
- Storage: TBD
- OS / kernel: TBD
- Python / Rust: TBD
- Commit / version: v0.2.4 `<sha>` vs v0.2.5 `<sha>`
- Thread env: `RAYON_NUM_THREADS=TBD`, `OMP_NUM_THREADS=TBD`
