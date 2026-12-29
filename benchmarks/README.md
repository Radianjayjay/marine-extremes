# marine-extremes benchmarks

The [global OISST benchmark](oisst-8core/README.md) compares single and double precision using eight physical cores. Timings for other tools come from separate eight-core runs on cluster nodes. Historical benchmarks below document their own hardware and workloads.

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

## Parity verification with `benchmarks/verify_parity.py`

`benchmarks/verify_parity.py` is a streaming validator for comparing reference and candidate outputs (event Parquet/CSV or paired outputs) without loading full tables into memory. It offers four evidence levels:

```bash
# Row/count totals only (fastest sanity gate)
python benchmarks/verify_parity.py REF CAND --level count
# Deterministic sampled-row spot checks (--seed, --max-spots, --max-spot-rows)
python benchmarks/verify_parity.py REF CAND --level spot --json
# Event-key matching across tables
python benchmarks/verify_parity.py REF CAND --level event
# Full grid / daily-series comparison within numeric tolerances
python benchmarks/verify_parity.py REF CAND --level grid --atol 1e-9 --rtol 1e-9
```

Common options: `--level {count,spot,event,grid}`, `--atol` / `--rtol` (default `1e-9`), `--chunk-rows` (default `50000`), `--max-spots` (default `32`), `--max-spot-rows` (default `2048`), `--seed` (default `0`), `--json`, and `--quiet`. Use `count`/`spot` for quick migration smoke tests and `event`/`grid` for scientific sign-off.

## Local 1.0.0rc1 sanity benchmark

Measured locally with `bench_global_scale.py` on a synthetic `100×100` grid (40 yr daily; **7,500 active ocean cells**), `RAYON_NUM_THREADS=4`, Python 3.14.7, using the `1.0.0rc1` `manylinux2014` wheel (local sanity only; not a cluster benchmark):

| Workload | Wall time | Events | Peak RSS |
|---|---:|---:|---:|
| Fixed baseline | **4.749 s** | 1,112,103 | 1.733 GiB |
| Detrended baseline | **4.708 s** | 1,094,408 | 1.728 GiB |
| Moving 31-yr baseline | **16.348 s** | 1,095,589 | 1.583 GiB |

These numbers are for `1.0.0rc1` only and are not comparable with the historical `0.1.7` / `0.2.3` / `0.2.5` figures below. No cluster M6 benchmarks were run for `1.0.0rc1`; remote/group HPC M6 validation remains deferred pending user-scheduled execution.

## Upstream Competitor Version Audit (2026-12-27)

Exact verified upstream versions/commits at the time of the `1.0.0rc1` documentation audit:

| Tool / repository | Verified version | Verified commit | Notes |
|---|---|---|---|
| `heatwave3` (Python) | `1.6.4` | `4c79c2b8e7` | Released 2026-12-10; upgraded from the historical benchmark version `1.5.0`. Re-run comparison is pending. |
| `heatwaveR` (R) | `0.5.5` | `e0ae30dc48` | Upstream audit only for `1.0.0rc1`; no new local re-run recorded. |
| `xmhw` | `1.0.0` | `1006312ae6` | Upstream audit only for `1.0.0rc1`. |
| `mhw-detect` | `0.2.3` | — (PyPI version) | Upstream audit only for `1.0.0rc1`. |
| `ecjoliver/marineHeatWaves` (MATLAB) | — | `d7292bf08a` | Repository commit verified; no new MATLAB re-run recorded for `1.0.0rc1`. |
| `ZijieZhaoMMHW/m_mhw1.0` (MATLAB) | — | `370884a2d8` | Repository commit verified; no new MATLAB re-run recorded for `1.0.0rc1`. |

Competitor parity re-runs and Group HPC M6 benchmarks are explicitly **deferred/pending** for `1.0.0rc1`; the historical numbers in the next section were obtained on their labeled earlier versions and dates.

## Group HPC cluster results (M4: v0.2.5 vs v0.2.4, Wave 0–3)

All numbers below were measured on the same Torque/PBS cluster (dual-socket 28 cores/node, CentOS 6 `Linux 2.6.32-696.el6.x86_64`, `RAYON_NUM_THREADS=24`, `OPENBLAS_NUM_THREADS=1`, `ulimit -n=1024`, Python 3.11.13). Every benchmark ran in an isolated compute node (`node02`/`node03`/`node04`), and all v0.2.5 event counts matched v0.2.4 with **0-diff parity**.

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

### Full-scale 4-node cluster suite verified across Waves 1–3 (`full_suite_025`, v0.2.5 0-diff vs v0.2.4)

| Wave | Workload | Dataset / Grid | Nodes × Cores | Wall time | Peak RSS | Events (0-diff vs v0.2.4) | Notes |
|---|---|---|---|---:|---:|---:|---|
| 1 | 7-dataset SCS cross-check (`OISST`, `ERA5`, `OSTIA`, `C3S`, `GLORYS`, `BRAN`, `ORAS5`) | 11 surface + 100 m series (1D–4D, daily & monthly, curvilinear & regular) | `4 × 28` (`112` cores) | full suite (xcheck `20.5 s`) | `0.3–12.6 GiB` | all 11 series exact `0-diff` | Surface inter-dataset Pearson `r = 0.885–0.990`; C3S `17,106`-file streaming detect (`transpose_spool`) completed in **`5.3 min`** (`68.1 MiB/s`, `fd=9`, `304 MB` open RSS) |
| 2 | Global 0.25° ERA5 44y (`cache_build` + `Fixed`/`Detrended`/`Moving 30y`) | `721×1440×16071` (`62.2 GiB` cache) | `1 × 28` | `27.3 m` cache + `7.5 m` / **`2.2 m`** / **`4.5 m`** | `10.4 GiB` | `68.28M` / `58.33M` / `56.36M` (`0-diff`) | `cache_reopen` `0.08 s`; Detrended `1.29×` faster (`134.8 s` vs `174.0 s`), Moving `1.08×` faster (`271.7 s` vs `294.6 s`) |
| 2 | Global 0.25° OISST 44y (`cache_build` + `Fixed`/`Detrended`/`Moving 30y`) | `720×1440×16071` (`62.1 GiB` cache) | `1 × 28` | `22.8 m` cache + `5.0 m` / `2.5 m` / `4.4 m` | `10.9 GiB` | `71.44M` (`0-diff`) / `59.56M` / `58.31M` | `cache_reopen` `0.12 s`; reusable local `/tmp` spool across all 3 baselines |
| 2 | Full-depth 50L GLORYS & 51L BRAN 31y SCS | `50×301×241×11322` (`153 GiB`) / `51×250×200×11322` (`108 GiB`) | `2 × 28` | `mx.detect`: `59.6 m` (`compute 235.3 s`) / `34.7 m` | **`5.28 GiB`** / **`6.80 GiB`** | **`96,548,547`** / **`69,941,682`** (`0-diff`) | Local `/tmp` Zarr staging + Rust `transpose_spool`; GLORYS compute `-13.0%` vs v0.2.4 (`270.6 s → 235.3 s`); 4D `mx.open()` verified |
| 3B | 4-shard GCD-aligned concurrent OISST 0.25° Zarr | `720×1440×16071` (`4` shards + `marine-extremes-merge`) | `3 × 28` (`84` cores) | `4 s` init + `3.3–14.1 m`/shard + `3.7 m` merge | `7.8–10.3 GiB` / node | **`71,435,537`** (`0-diff` vs Wave 2 & v0.2.4) | Zero lock contention; `count_map_equals_shards=True`, `diff=0`; all 6 Zarr seams verified |
| 3A | 4-node OSTIA 0.05° global 10y + single-command native `marine-extremes-merge` | `3600×7200×3652` (`4` shards → `22.75 GiB` Parquet + `54.61 GiB` `clim.nc`) | `4 × 28` (`112` cores) | `59.7–76.6 m`/shard + **`94.2 m`** native merge | `12.9 GiB` / shard; **`0.97 GiB`** merge child | **`324,024,484`** (`0-diff` vs v0.2.4) | Single-command native `marine-extremes-merge` (`MX_MERGE_LOCAL_STAGE=1`) merged both `22.75 GiB` events & `54.61 GiB` `clim.nc`; `count_map_equals_shards=True` |

### Local synthetic moving-baseline regression (`benchmarks/bench_moving.py`, 12 cases)

- Hardware: local workstation, `RAYON_NUM_THREADS=4`, Python 3.14.7, Rust 1.x release build.
- Parity: **12 / 12** cases retain exact v0.2.4 event counts and Arrow SHA256 digests.
- Each `mx.detect()` call builds its own schedule. Merging overlapping sample intervals and reusing the schedule across tiles reduced wall time for `40y_w11_high` `0.822 s → 0.502 s` (**1.64×**), `40y_w11_both` `1.174 s → 0.879 s` (**1.34×**), `40y_w31_both` `0.719 s → 0.611 s` (**1.18×**).

**Host / environment record (M4 & `full_suite_025` HPC cluster)**

- Cluster / partition: Torque/PBS `batch` (M4 spot regressions: `node02–node04`; `full_suite_025` Waves 1–3: all 4 nodes `node01–node04`, `112` physical cores)
- CPU cores: 28 physical cores per node
- OS / kernel: CentOS 6 (`Linux 2.6.32-696.el6.x86_64`, glibc 2.17; `manylinux2014_x86_64` ABI3 wheel; `numpy<2.3`)
- Python / Rust: Python 3.11.13 (cluster) / Python 3.14.7 (local), PyO3 `abi3-py311`, Rust release profile (`opt-level=3`, `lto=thin`)
- Baseline vs candidate: `v0.2.4` (`backup/pre-v0.2.5`, `2b902b5`) vs `v0.2.5` (`feat/v0.2.5`)
- Thread env: `RAYON_NUM_THREADS=24`, `OPENBLAS_NUM_THREADS=1`, `OMP_NUM_THREADS=1`, `ulimit -n=1024`
