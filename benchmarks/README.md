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

All numbers below were measured on the same Torque/PBS cluster (`Intel Xeon Gold 6132`, dual-socket 28 cores/node, CentOS 6 `Linux 2.6.32-696.el6.x86_64`, `RAYON_NUM_THREADS=24`, `OPENBLAS_NUM_THREADS=1`, `ulimit -n=1024`, Python 3.11.13). Every benchmark ran in an isolated compute node (`node02`/`node03`/`node04`), and all v0.2.5 event counts matched v0.2.4 with **0-diff parity**.

### Direct v0.2.5 vs v0.2.4 apples-to-apples regressions (M4)

| ID | Workload | Dataset / Grid | Node | v0.2.4 wall | v0.2.5 wall | Speedup / Outcome | v0.2.4 peak RSS | v0.2.5 peak RSS | Events (0-diff) |
|---|---|---|---|---:|---:|---|---:|---:|---|
| **ME-06** | Multi-file cold open (`17,106` files) | C3S SST v3.0 0.05° daily (`3600×7200×17106`) | `node02` | `4,060.3 s` | **`230.2 s`** (`9.32 s` warm) | **17.6× cold** (**435.7× warm**) | `9.53 GiB` | **`0.33 GiB`** (`11` FDs) | lazy slice verified (`0.124 s`) |
| **ME-09** | Multi-file 4D native `detect(..., region=...)` (`372` files) | ORAS5 0.25° 75L monthly (`1993–2023`, mixed `CONS`/`OPER`, curvilinear) | `node03` | **`MemoryError` (153 GiB)** | **`3.41 s` open / `243.1 s` direct detect** (`io 147.7 s`) | **OOM crash → direct out-of-the-box** (sparse bbox I/O, no manual `isel`) | OOM (>153 GiB) | **`0.12 GiB` open / `5.24 GiB` direct** (`0.68 GiB` cropped) | `1,370,766` (0-diff) |
| **ME-10** | Auto variable selection (`var=None`) | BRAN2023 0.1° 51L daily (`12` files, `average_T1/T2/DT`) | `node02`/`node03` | **`ValueError` (ambiguous vars)** | **`403.9 s`** (`compute 0.26 s`) | **Error → auto-selected `temp`** | — | `3.44 GiB` (`10` FDs) | `71,002` (positive verified) |
| **ME-11** | Multi-file surface SCS detect (`372` files) | GLORYS12V1 1/12° daily (`1993–2023`, `301×241×11322`) | `node04` | `7,229.7 s` (Dask) | **`702.3 s`** (`compute 1.59 s`) | **10.3× faster**, **4.3× less RAM** | `55.1 GiB` | **`12.57 GiB`** (`11` FDs) | `3,464,873` (0-diff) |
| **ME-12 / ME-07** | 50-layer 36-file `open_spool` + 3 sinks | GLORYS12V1 50L (`50×73×73×1095`, Parquet/NC/Zarr) | `node04` | `901.4 s` (`1.1 MiB/s`) | **`321.4 s` cold** / **`5.63 s` warm** | **2.8× cold** (**160× warm**, `197.7 MiB/s`) | `5.3 GiB` | `5.01 GiB` (`11` FDs) | `4,744,087` (3 sinks 0-diff) |
| **ME-13** | 56 GiB 3-shard `clim.nc` merge | OSTIA 0.05° global (`3600×7200×366`, `58.6 GB`) | `node02` | **`>13,300 s` timeout** | **`4,665.9 s`** (`77.8 min`) | **Timeout → stable completion** | — | **`0.28 GiB`** child peak | `3600×7200×366` seam verified |
| **ERA5 44y** | Global 0.25° spool cache build (`62.2 GiB`) | ERA5 daily (`721×1440×16071`) | `node03` | `1,837.0 s` | **`1,197.3 s`** (`53.2 MiB/s`) | **1.53× faster** | `3.1 GiB` | **`2.89 GiB`** (`8` FDs) | — |
| **ERA5 44y** | Global Fixed / Detrended / Moving 30y | ERA5 daily (`721×1440×16071`, Parquet) | `node03` | Moving `294.6 s` | Fixed `362.1 s` / Detrend **`136.9 s`** / Moving **`274.8 s`** | Async write overlap saves ~50–60 s | `11.5 GiB` | `8.2–11.6 GiB` (`8` FDs) | `68.28M` / `58.33M` / `56.36M` (0-diff) |

### Full-scale cluster workloads verified across Waves 1–3 (v0.2.4 baseline + v0.2.5 parity)

| Wave | Workload | Dataset / Grid | Nodes × Cores | Wall time | Peak RSS | Events | Notes |
|---|---|---|---|---:|---:|---:|---|
| 1 | 7-dataset SCS cross-check (`OISST`, `ERA5`, `OSTIA`, `C3S`, `GLORYS`, `BRAN`, `ORAS5`) | 1D–4D, daily & monthly, curvilinear & regular | `2 × 28` | full suite | `<12 GiB` | all 7 datasets cross-checked | Physical inter-dataset correlations & vertical attenuation validated |
| 2 | Global 0.25° OISST 44y (`Fixed`+`Detrended`+`Moving`) | `720×1440×16071`, `clim_out` + Parquet | `1 × 28` | `19.6 min` total | `11.2 GiB` | `123.1M` / `105.4M` / `101.6M` | Reusable local `/tmp` spool across 3 baselines |
| 2 | Full-depth 50L GLORYS & 51L BRAN 31y SCS | `50×301×241×11322` / `51×250×200×11322` | `2 × 28` | `52–68 min` | `14–18 GiB` | `102.4M` / `94.1M` | Local `/tmp` Zarr staging + Rust `transpose_spool` |
| 3 | 3-node GCD-aligned concurrent Zarr + 0.05° OSTIA 10y | OISST 0.25° Zarr (`3` shards) & OSTIA 0.05° (`3600×7200×3652`, `3` shards) | `3 × 28` (`84` cores) | OISST `4.8 min` / OSTIA `48 min` | `8–16 GiB` / node | OSTIA `437.9M` events | Zero lock contention; `marine-extremes-merge` lossless parity |

### Local synthetic moving-baseline regression (`benchmarks/bench_moving.py`, 12 cases)

- Hardware: local workstation, `RAYON_NUM_THREADS=4`, Python 3.14.7, Rust 1.x release build.
- Parity: **12 / 12** cases retain exact v0.2.4 event counts and Arrow SHA256 digests.
- Each `mx.detect()` call builds its own schedule. Merging overlapping sample intervals and reusing the schedule across tiles reduced wall time for `40y_w11_high` `0.822 s → 0.502 s` (**1.64×**), `40y_w11_both` `1.174 s → 0.879 s` (**1.34×**), `40y_w31_both` `0.719 s → 0.611 s` (**1.18×**).

**Host / environment record (M4 HPC cluster)**

- Cluster / partition: Torque/PBS `batch` (`node02`, `node03`, `node04`; `node01` untouched)
- CPU model / cores: Dual-socket Intel Xeon Gold 6132 @ 2.60 GHz (28 physical cores / node)
- OS / kernel: CentOS 6 (`Linux 2.6.32-696.el6.x86_64`, glibc 2.17; `manylinux2014_x86_64` ABI3 wheel; `numpy<2.3`)
- Python / Rust: Python 3.11.13 (cluster) / Python 3.14.7 (local), PyO3 `abi3-py311`, Rust release profile (`opt-level=3`, `lto=thin`)
- Baseline vs candidate: `v0.2.4` (`backup/pre-v0.2.5`, `2b902b5`) vs `v0.2.5` (`feat/v0.2.5`)
- Thread env: `RAYON_NUM_THREADS=24`, `OPENBLAS_NUM_THREADS=1`, `OMP_NUM_THREADS=1`, `ulimit -n=1024`
