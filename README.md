# marine-extremes

[![CI](https://github.com/Radianjayjay/marine-extremes/actions/workflows/ci.yml/badge.svg)](https://github.com/Radianjayjay/marine-extremes/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/marine-extremes.svg)](https://pypi.org/project/marine-extremes/)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24579203.svg)](https://doi.org/10.5281/zenodo.24579203)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](https://github.com/Radianjayjay/marine-extremes/blob/main/LICENSE)
[![Python >= 3.11](https://img.shields.io/badge/Python-%3E%3D3.11-3776AB.svg)](https://github.com/Radianjayjay/marine-extremes/blob/main/pyproject.toml)
[![Rust Core](https://img.shields.io/badge/Core-Rust%20%2B%20Rayon-DEA584.svg)](https://github.com/Radianjayjay/marine-extremes/blob/main/Cargo.toml)
[![Live Site](https://img.shields.io/badge/Live_Site-Overview_%26_Benchmarks-0071e3?style=flat)](https://radianjayjay.github.io/marine-extremes/docs/marine_extremes_overview.html)
[![Web Tool](https://img.shields.io/badge/Web_Tool-Config_Builder-1d8348?style=flat)](https://radianjayjay.github.io/marine-extremes/docs/config-builder.html)

**English** | [简体中文](https://github.com/Radianjayjay/marine-extremes/blob/main/README.zh-CN.md)

`marine-extremes` is a Rust-accelerated Python package for detecting upper-tail (`"high"`) and lower-tail (`"low"`) extremes across 1D to 4D ocean records. For temperature, those are marine heatwaves (MHWs, `"mhw"`) and marine cold spells (MCSs, `"mcs"`). The same engine also runs on salinity, acidity (pH), dissolved oxygen (hypoxia and deoxygenation), `pCO2` / `CO2`, and chlorophyll across station time series, surface grids (NOAA OISST, OSTIA), depth-resolved reanalyses (GLORYS, ORAS5, Argo), and multi-calendar CMIP6 models.

| Web pages | Contents |
| --- | --- |
| **[Overview & Full Benchmarks](https://radianjayjay.github.io/marine-extremes/docs/marine_extremes_overview.html)** | 1D-4D workflow diagrams, full NOAA OISST v2.1 benchmark tables, and baseline, format, and compatibility summaries (English default with a 中文 toggle; download `docs/marine_extremes_overview.html` for offline use, since GitHub's repo viewer displays raw HTML). |
| **[Visual Config Builder](https://radianjayjay.github.io/marine-extremes/docs/config-builder.html)** | Switch between daily and monthly time scales, pick dataset options from dropdowns, open the built-in parameter reference modal while previewing `config.yaml`, download one file, and run `marine-extremes-run config.yaml` (English / 中文 toggle; `docs/config-builder.html` also works offline). |

## What it does

- **Rust parallel core (Rayon):** Releases the Python GIL (`py.detach()`), indexes active ocean rows in Rust without compaction copies, skips all-NaN land pixels automatically, applies Rayon single-pass in-place masking (`apply_mask_inplace`), accumulates tile summaries inline inside Rust, and defaults to compact `float32` input tiles (`working_dtype="auto"`) with internal `f64` accumulation, roughly halving memory use without losing precision. Under HPC schedulers or containers, the Rayon thread pool automatically caps to `$SLURM_CPUS_PER_TASK`, `$PBS_NP`, `$NCPUS`, or Linux CPU affinity unless `RAYON_NUM_THREADS` is set.
- **High and low events in one pass:** With `event="both"`, climatology is computed once and both tails are scanned together across temperature (MHW / MCS), salinity, `pCO2`, pH, and dissolved oxygen.
- **Bounded-memory streaming, local-first Rust transpose spool, and regional slicing:** Multi-file NetCDF or Zarr globs (such as `sst.day.mean.*.nc`) run tile by tile under `memory_limit` (`"auto"` respects Slurm `$SLURM_MEM_PER_NODE`/`$SLURM_MEM_PER_CPU`, PBS `$PBS_RESC_MEM`, cgroups, and `MemAvailable`), switch to a single-pass time-batched RAM pre-read when the array fits inside 50% of that budget (including with time-varying masks), or auto-spool compressed full-frame NetCDF files (`io_strategy="transpose_spool"`). With `spool_dir=None`, spooling automatically prefers local node scratch (`$SLURM_TMPDIR`, `$PBS_JOBFS`, `$JOBFS`, `$LOCAL_SCRATCH`, `$LSCRATCH`) before `$TMPDIR`/`/tmp`, using a Rust background double-buffered writer with Linux `posix_fadvise(DONTNEED)` page-cache eviction and fused streaming read+transpose (`read_spool_strip_into`) to avoid repeated serial decompression. For multi-baseline runs on the same dataset (e.g. `FixedBaseline` + `MovingBaseline`), `with mx.open_spool(..., progress=True) as sp:` spools once (up to `1 GiB` strips) and serves every `mx.detect()` / `mx.compute_climatology()` call. `region` crops 1D spatial boxes before reading tiles, matching `lat`/`latitude`, `lon`/`longitude`, and `depth`/`lev` aliases, converting `0-360°` and `-180-180°` longitudes, wrapping across `180°` or `0°`, and pre-slicing matching masks.
- **Standalone & HPC dual-mode spatial sharding:** Scale large grids across cluster nodes with zero-communication spatial sharding (`shard="auto" | "i/N" | (i, N)`, 0-based) across `mx.detect()`, `mx.compute_climatology()`, `mx.open_spool()`, `mx.run_from_config()`, and `marine-extremes-run config.yaml --shard auto` (auto-detecting Slurm arrays, PBS arrays, and MPI rank/size; outputs auto-suffix as `stem.shard_0000_of_0016.ext`). Reassemble shards losslessly with `mx.merge_shards(...)` or `marine-extremes-merge "events.shard_*_of_0016.parquet" -o events.parquet [--clim-out clim.nc] [--delete-shards]` (O(1)-RAM Parquet row-group streaming + CSR + O(1) summary merge; also supports NetCDF, Zarr, Feather, and CSV with completeness, config-hash, and spatial-continuity checks). For Zarr grids with zero merge step, pre-initialize once via `mx.init_zarr_output(..., shard_count=N)` or `marine-extremes-run config.yaml --init-zarr --shards N` (strictly aligning chunk boundaries to the shard GCD) and run concurrent `--shard auto --zarr-region` tasks with zero chunk lock contention (events write to companion per-shard Parquet files).
- **Single-file output, `clim_out`, compact Parquet, and O(1) summaries:** Passing `out=...` writes one target in `.nc`, `.mat` (HDF5 v7.3 without the 2 GB cap, either struct or `detectc` cell layout), `.zarr`, `.npz`, `.parquet` (`zstd` + `BYTE_STREAM_SPLIT` on float metrics, `262,144`-row coalesced row groups, optional `events_dtype="float32"`, plus cached footer summary metadata for instant `res.summary()`), `.feather`, or `.csv` (plus `out_format="csv_entries"` / `res.events.to_entries()` for chronological `YYYYMMDD-YYYYMMDD` and `5°N, 170°W` rows). Pass `clim_out="clim.nc"` (or `.zarr`) with optional `return_valid_count=True` to stream lightweight climatology + `n_valid` in the same pass alongside tabular outputs, and `progress=True` for stderr tile ETA (structured `result.metadata["timing_breakdown"]` including `prep_sec` is always recorded).
- **Fast point lookup and summary stats:** `.nc`, `.mat`, `.zarr`, `.npz`, and `.parquet` outputs store events sorted by grid cell alongside `int64` CSR `grid_offsets`, so `res.events.sel(...)` and `isel(...)` read one cell from disk in O(1) and `count_map()` needs no table scan.
- **Five baseline models:** `FixedBaseline` (including external `clim_data`), `DetrendedBaseline` (linear or quadratic OLS detrending, jointly deseasonalized by default via `deseasonalize=True`), `MovingBaseline` (sliding multi-year window with `clamp` or `shrink` edges and incremental quantile merging across consecutive years), `FixedThreshold`, and `ExternalClimatology`.
- **Percentile or standard-deviation thresholds across daily and monthly data:** Supports Gregorian and CMIP6 `cftime` calendars (`standard`, `proleptic_gregorian`, `noleap`/`365_day`, `360_day`, `all_leap`/`366_day`), `freq="monthly"` mode (Jacox et al., 2020), and `threshold_method="std"` (`mean ± k * std` via `std_high` / `std_low`) alongside `threshold_method="percentile"`.
- **Cross-tool compatibility presets:** Pass `compat="standard"`, `"m_mhw"`, `"m_mhw_python"`, `"oliver"`, or `"heatwaveR"` to match the quantile interpolation rule, threshold inequality, Feb 29 alignment, and variance `ddof` of your reference toolbox.
- **Missing-data and physical-bound safeguards:** Supports detection-only `max_pad_length` interpolation, `min_valid_fraction` / `min_valid_count` sample filtering (without NaN bleed during circular smoothing), `event="both"` threshold-overlap guards, `truncated_start`/`truncated_end` flags, and `lower_bound` handling (`flag`, `mask`, or `floor` with zero-division guards). All-NaN land pixels are skipped in `0 ms`, and sea-ice or QC masking stays opt-in via `mx.build_mask(...)`.
- **Lazy masking helper:** `mx.build_mask(...)` builds zero-copy `LazyMask` (for plain file-backed NetCDF/Zarr without Dask) or Dask/NumPy `step`/`pixel` masks from boolean arrays, sea-ice/QC variables (`aux_min`/`aux_max`, `aux_inclusive`, no-data `aux_na_value`, forced-exclude `aux_exclude_value`), or value/range rules (`valid_range`/`exclude_value` applied in-memory on loaded tiles without reading primary data twice). Pass `align_time="date"` when SST and auxiliary masks differ in time dim name (`valid_time` vs `time`), time-of-day (`12:00` vs `00:00`), or `float32`/`float64` coordinate precision.
- **CF-aware variable matching:** Built-in CF metadata resolution (with optional `cf-xarray` support) infers non-`time` axes (`valid_time`, `time_counter`, `ocean_time`), skips `*_bnds`/`grid_mapping`/`ancillary_variables`, matches `standard_name` and marine aliases, and warns if units look Kelvin while `lower_bound` looks Celsius.
- **AI agent skill and MCP server:** Ships with an Agent Skill ([skills/marine-extremes/SKILL.md](https://github.com/Radianjayjay/marine-extremes/blob/main/skills/marine-extremes/SKILL.md)) and an optional local stdio MCP server (`marine-extremes-mcp`) providing `inspect_dataset`, `run_config`, `detect_extremes`, `query_events`, and `summarize_result`.

## Benchmarks and verification

![marine-extremes pure full-global 7-tool speed, peak memory, and scalability](https://raw.githubusercontent.com/Radianjayjay/marine-extremes/main/docs/figures/benchmark_perf_en.png)

![marine-extremes cross-tool numerical accuracy and event parity](https://raw.githubusercontent.com/Radianjayjay/marine-extremes/main/docs/figures/benchmark_accuracy_en.png)

All timings ran in isolated subprocesses on full, uncropped global NOAA OISST v2.1 SST (`1982-2025`, Dual Xeon Gold 6132, 28 cores, 220 GiB RAM). On the `1°` grid (`16,071 x 181 x 360`, `42,602` ocean cells plus `22,558` all-NaN land cells skipped in `0 ms`), a single-pass MHW+MCS run finishes in `28.94 s` (`3.66 GiB` in-RAM) or `46.99 s` (`1.44 GiB` `.parquet` streaming), compared with `227.86 s` (`16.18 GiB`) for two-pass `heatwave3` and `889.55 s` (`40.23 GiB`) for MATLAB `m_mhw1.0`. On the native `0.25°` global grid (`16,071 x 720 x 1440`, `691,150` ocean cells, `123,147,189` events), bounded streaming finishes in `18.0 min` at `5.13 GiB` PSS (`.parquet`) or `17.1 min` detect at `15.00 GiB` PSS (`.nc`), whereas `heatwave3` (`~267 GiB` reorder) and `m_mhw1.0` (`>620 GiB`) ask for more memory than the 220 GiB compute node has.

Across 635 Tasman Sea ocean cells with `compat` presets enabled, `marine-extremes` reproduces `100%` of events to within `~1e-14 °C` against MATLAB `m_mhw1.0`, `marineHeatWaves.py`, and `mhw-detect`. Against `heatwave3` and `xmhw`, climatologies match to `0.0 °C` on 290-300 days of the year, with `<= 0.008 °C` differences limited to the `±15`-day smoothing boundary around Jan 1 and Feb 29. Detailed workload breakdowns, feature tables, and methods sit on the [overview page benchmark section](https://radianjayjay.github.io/marine-extremes/docs/marine_extremes_overview.html#bench); run `python benchmarks/bench_oisst_global.py <your_oisst_file.nc>` to time your own hardware.

## Installation

Install prebuilt wheels from PyPI (no Rust toolchain required on Linux, macOS, or Windows):

```bash
# Core package (NumPy, Pandas, PyArrow, Xarray)
pip install marine-extremes

# Recommended: include all I/O backends (NetCDF4, HDF5/MAT, Zarr, cftime, Dask, cf-xarray)
pip install "marine-extremes[io]"
```

On older HPC Linux hosts (`glibc < 2.28`, such as CentOS 7), `pyarrow>=21` has no `manylinux2014` wheel and falls back to a slow Arrow C++ source build. Pin `pyarrow<21` with binary wheels only:

```bash
pip install --only-binary=:all: "pyarrow<21" "marine-extremes[io]"
```

Optional dependency groups in [pyproject.toml](https://github.com/Radianjayjay/marine-extremes/blob/main/pyproject.toml):

- `marine-extremes[netcdf]`: `netCDF4`, `h5netcdf`, `cftime`, `dask`
- `marine-extremes[mat]`: `h5py` (MATLAB v7.3 `.mat`)
- `marine-extremes[zarr]`: `zarr>=3.0`, `cftime`, `dask`
- `marine-extremes[cf]`: `cf-xarray` (optional CF accessor and custom criteria support)
- `marine-extremes[mcp]`: `mcp` (optional stdio MCP server `marine-extremes-mcp` for AI clients)
- `marine-extremes[io]`: all I/O backends (`netcdf`, `mat`, `zarr`, `cf`; excludes `mcp`)
- `marine-extremes[dev]`: `pytest`, `maturin`

To build from source instead (requires a Rust toolchain):

```bash
git clone https://github.com/Radianjayjay/marine-extremes.git
cd marine-extremes
pip install maturin
maturin develop --release --extras io,mcp   # omit ,mcp if you do not need the MCP server
```

## Quick start

```python
import marine_extremes as mx

res = mx.detect(
    "data/OISST_1982_2025_r360x180.nc",
    var="sst",
    squeeze_singleton="zlev",        # drop singleton depth dims (e.g., OISST zlev=1)
    event="both",                    # "high" | "low" | "both" (aliases: "mhw" | "mcs")
    baseline=mx.MovingBaseline(window_years=31, center=True, boundary="clamp"),
    lower_bound=-1.8,
    bound_policy="flag",
    working_dtype="auto",            # auto-uses compact float32 tiles for float32/int16 NetCDF
    clim_dtype="float32",            # halves 4D MovingBaseline clim/thresh RAM, disk size & write time
    intensity_dtype="float32",       # halves intensity_ts / intensity_high_ts / intensity_low_ts RAM and disk size
    events_dtype="float32",          # cuts Parquet event metrics by ~40-50% (default "float64")
    memory_limit="8GB",              # >= 2x raw array size triggers single-pass RAM pre-read; else auto tile/spool
    progress=True,                   # per-tile progress & ETA on stderr (also in res.metadata["timing_breakdown"])
    out="outputs/oisst_mhw.nc",      # .nc | .mat | .zarr | .npz | .parquet | .feather | .csv (add clim_out="clim.nc" for tabular + clim)
)

# Separate high/low intensity grids sit in res.intensity_high_ts and res.intensity_low_ts
# O(1) single-grid lookup (lazy disk-backed on .nc / .mat v7.3 / .zarr / .parquet)
df_point = res.events.sel(lat=-42.5, lon=148.0)

# Spatial event count map from CSR offsets (no table scan)
counts = res.events.count_map()

# Bounded-chunk run summary (safe on multi-million-row catalogs)
stats = res.summary()

# Full columnar DataFrame (small/medium catalogs)
df_all = res.events.to_pandas()

# Reopen any saved output directly
res2 = mx.open("outputs/oisst_mhw.nc")

# Export to standalone MATLAB v7.3 .mat (struct or detectc cell) or Zarr
res.to_mat("outputs/oisst_detectc.mat", layout="detectc")
res.to_mat("outputs/oisst_v73.mat", layout="v73")
res.save("outputs/oisst_mhw.zarr")
```

To run the standalone demo without external data:

```bash
python examples/quickstart.py
```

## Use with AI agents (Skill and MCP)

### Agent Skill (recommended for coding agents)

For coding agents that can run local Python (Claude Code, Codex, Cursor, Antigravity, Windsurf, OpenCode), install `marine-extremes[io]` and put [skills/marine-extremes/SKILL.md](https://github.com/Radianjayjay/marine-extremes/blob/main/skills/marine-extremes/SKILL.md) into your agent's skills directory:

```bash
# From a local clone (keep whichever path matches your agent)
mkdir -p ~/.claude/skills/marine-extremes ~/.codex/skills/marine-extremes
cp skills/marine-extremes/SKILL.md ~/.claude/skills/marine-extremes/SKILL.md
cp skills/marine-extremes/SKILL.md ~/.codex/skills/marine-extremes/SKILL.md

# Or download directly if you installed from PyPI without cloning
curl -fsSL https://raw.githubusercontent.com/Radianjayjay/marine-extremes/main/skills/marine-extremes/SKILL.md \
  -o ~/.claude/skills/marine-extremes/SKILL.md
```

Whether you installed `SKILL.md` or not, send your agent the same short prompt (swap SST / MHW+MCS for salinity, `pCO2`, pH, dissolved oxygen, or another scalar variable and its path):

> "Use the Python package `marine-extremes` (`import marine_extremes as mx`, project page https://github.com/Radianjayjay/marine-extremes) to detect MHWs and MCSs on `data/sst_*.nc` and save the result to `outputs/`. Ask me first how and where the job runs, then give me the config-builder page (https://radianjayjay.github.io/marine-extremes/docs/config-builder.html, or local `docs/config-builder.html`) right away with my path filled in as typed; I will pick the variable, dates, and other settings there and return one `config.yaml`. Do not open, inspect, or search for my data file because `mx.detect` validates it at run time. Consult the project docs only if a specific question comes up. Ask settings as popups only if I cannot open a web page."

The agent asks once how and where the job should run (this machine, an SSH node, or PBS/Slurm), opens the [config builder](https://radianjayjay.github.io/marine-extremes/docs/config-builder.html) for you, and runs `marine-extremes-run config.yaml` once you hand back the downloaded file. Installing `SKILL.md` also gives the agent built-in habits for terminal popups when you have no browser, generating upload scripts for remote servers, and setting up progress checks on long global runs. If you already typed every choice in chat or want defaults, it runs straight away.

### Optional stdio MCP server (for desktop/chat AI clients)

If your AI client cannot run local Python scripts directly (for example Claude Desktop or Cherry Studio), install the optional MCP extra (compatible with MCP Python SDK v1 and v2):

```bash
pip install "marine-extremes[io,mcp]"
```

Add the local stdio server to your MCP client config:

```json
{
  "mcpServers": {
    "marine-extremes": {
      "command": "marine-extremes-mcp"
    }
  }
}
```

If a desktop client does not inherit your Conda/virtualenv `PATH`, point directly to that environment's Python interpreter instead:

```json
{
  "mcpServers": {
    "marine-extremes": {
      "command": "/path/to/your/env/bin/python",
      "args": ["-m", "marine_extremes.mcp_server"]
    }
  }
}
```

| MCP tool | Purpose |
| --- | --- |
| `inspect_dataset` | Inspect variables, dims, 1D coordinate ranges (flagging curvilinear grids), CF calendar, singleton dims, and Kelvin vs. Celsius notes before running detection. |
| `run_config` | Run detection from one `config.yaml` (every `detect()` setting in a single file, same as the `marine-extremes-run` CLI). Returns metadata, warnings, and sample rows. |
| `detect_extremes` | Run streamed detection across fixed, detrended, moving, or fixed-threshold baselines (supporting `percentile` or `std` thresholds, `region` slicing with longitude wraparound, `clim_dtype`, `events_dtype`, `clim_out`, `return_valid_count`, `io_strategy`, `spool_dir`, split `intensity_high_ts` / `intensity_low_ts`, and `out_format="csv_entries"`) into one `out` file. Returns metadata, warnings, and up to 50 sample rows while refusing to overwrite inputs or non-Zarr dirs. |
| `query_events` | Look up one grid cell in O(1) via CSR `coords` or `indices`, or filter in chunks (type, duration, category, `YYYY` / `YYYY-MM` / `YYYY-MM-DD` dates) with top-k sorting (up to 500 rows) or `limit=0` counts. |
| `summarize_result` | Aggregate pixel coverage, counts by type, category, and start year, duration stats, and peak absolute intensity in bounded chunks without loading the full table. |

`detect_extremes` saves gridded arrays straight to `out` and hands back only compact metadata and sample rows, so large arrays never flood the model's context window. For multi-decade high-resolution global runs such as 0.25° OISST or OSTIA, run a Python script in the background instead of invoking detection inside an MCP request so the client does not time out.

### Remote servers (SSH terminal + SFTP client only)

If your data lives on a server you reach only through an SSH terminal and SFTP, you do not need an AI agent on that host or any `~/.ssh/config` setup. Only the Python package belongs on the server.

Tell your local agent:

> "My data is on a server I only reach through an SSH terminal and a file-transfer tool, so you cannot see the files; do not look for them locally. Use `marine-extremes` (https://github.com/Radianjayjay/marine-extremes): give me the config-builder page to pick my settings, then prepare the setup script and config.yaml; I'll upload them and paste the commands."

The agent writes two files for you:

- `setup_marine_extremes.sh`, a one-time setup script that locates or creates a Python environment and installs `marine-extremes[io]` (pinning `pyarrow<21` on older HPC hosts to avoid source builds).
- `config.yaml`, containing the dataset path, baseline, mask, and output settings you chose on the page.

From there, your workflow has four steps:

1. Upload both files to the server over SFTP.
2. Run `bash setup_marine_extremes.sh` once in your SSH session.
3. Run `marine-extremes-run config.yaml` (or `python -m marine_extremes.config config.yaml`), or put long jobs in the background with `nohup marine-extremes-run config.yaml > run.log 2>&1 &`.
4. When `run.log` shows completion, download the output file and `run.log` for local analysis.

Want to tweak parameters later? Edit `config.yaml` and run the same command again instead of changing Python scripts. If anything breaks, paste the error tail from `run.log` back to your agent and let it tell you the next command.

## Inputs, parameters, and outputs

`mx.detect()`, `mx.compute_climatology()`, and `mx.open_spool()` accept NetCDF files, multi-file globs, Zarr stores, `xarray` objects, `pandas.Series`, and `numpy.ndarray` across Gregorian and CMIP6 `cftime` calendars. They support five baseline models (`FixedBaseline`, `DetrendedBaseline`, `MovingBaseline`, `FixedThreshold`, `ExternalClimatology`), percentile or standard-deviation thresholds (`threshold_method="percentile" | "std"`), 1D `region` cropping with alias matching and longitude wraparound, five cross-tool `compat` presets, opt-in lazy masking via `mx.build_mask(...)` (with optional `align_time="date"`), single-pass `clim_out` + `return_valid_count`, `events_dtype`, single-target output across `.nc`, `.mat` (v7.3 / `detectc`), `.zarr`, `.npz`, `.parquet`, `.feather`, `.csv`, and `csv_entries`, plus native HPC spatial sharding (`marine-extremes-run --shard auto`, `marine-extremes-merge`, and Zarr `--init-zarr --shards N` / `--zarr-region`).

Full tables and schema definitions live in [docs/reference.md](https://github.com/Radianjayjay/marine-extremes/blob/main/docs/reference.md):

- [Supported inputs and time coordinates](https://github.com/Radianjayjay/marine-extremes/blob/main/docs/reference.md#supported-inputs)
- [Detection parameters and `mx.build_mask`](https://github.com/Radianjayjay/marine-extremes/blob/main/docs/reference.md#detection-parameters)
- [Baselines](https://github.com/Radianjayjay/marine-extremes/blob/main/docs/reference.md#baselines) and [cross-tool compatibility profiles](https://github.com/Radianjayjay/marine-extremes/blob/main/docs/reference.md#cross-tool-compatibility-profiles)
- [Output formats, gridded variables, and event catalog columns](https://github.com/Radianjayjay/marine-extremes/blob/main/docs/reference.md#output-formats)
- [Standalone and HPC cluster sharding](https://github.com/Radianjayjay/marine-extremes/blob/main/docs/reference.md#standalone-and-hpc-cluster-sharding) (Slurm, PBS, `marine-extremes-merge`, and Zarr concurrent region writes)

You can also open those exact tables inside the [config builder](https://radianjayjay.github.io/marine-extremes/docs/config-builder.html?ref=params) reference modal (with section tabs, full-text search, and field jump links) or edit the commented [config.yaml](https://github.com/Radianjayjay/marine-extremes/blob/main/config.yaml) template.

## Project structure

```text
marine-extremes/
├── Cargo.toml                        # Rust crate config (PyO3 0.30, rust-numpy 0.30, Rayon 1.12)
├── pyproject.toml                    # Python packaging & maturin build config
├── config.yaml                       # Single user config file (bilingual comments, all detect() settings)
├── LICENSE                           # MIT License
├── CITATION.cff                      # Citation metadata (GitHub & Zenodo)
├── README.md                         # English documentation (default)
├── README.zh-CN.md                   # Simplified Chinese documentation
├── src/                              # Rust parallel core
│   ├── lib.rs                        # PyO3 module entry point & Rayon thread configuration
│   ├── py_plans.rs                   # Compiled stateful PyO3 plans (FixedPlan, MovingPlan, CurvesPlan) & inline tile summaries
│   ├── array_ops.rs                  # Zero-copy active-row scanning, cache-blocked transpose & Rayon apply_mask_inplace
│   ├── spool_io.rs                   # Background double-buffered SpoolWriter (posix_fadvise) & fused read_spool_strip_into
│   ├── baseline/                     # OLS detrending, WindowPlan, MovingSchedule & circular smoothing modules
│   ├── compat.rs                     # Compatibility enums & kernel options
│   ├── quantile.rs                   # Type-7 & Type-5 (Hazen) quantiles
│   └── detect.rs                     # Padding, threshold scan, transitive gap merge, metrics & categories
├── python/marine_extremes/           # Python orchestration & persistence modules
│   ├── __init__.py                   # Public exports (detect, compute_climatology, open_spool, merge_shards, init_zarr_output, build_mask, open, baselines)
│   ├── api.py                        # Public entry points (detect, compute_climatology, open_spool)
│   ├── baselines.py                  # Baseline specifications & PreparedBaseline adapters
│   ├── calendar.py                   # Unified Gregorian/cftime encoding, period slicing & date/CF-time codecs
│   ├── catalog.py                    # Canonical EventSchema, EventStore seam & CSR grid-indexed EventCatalog
│   ├── cf.py                         # Built-in lightweight CF resolver & optional cf-xarray support
│   ├── compat.py                     # Cross-tool compatibility presets
│   ├── config.py                     # YAML/JSON config loader & marine-extremes-run CLI (--shard, --init-zarr, --zarr-region)
│   ├── io/                           # Single-file persistence subpackage (OutputSpec, ResultSink, ClimSideWriter & format adapters)
│   ├── masking.py                    # Explicit lazy boolean mask builder (build_mask, align_time="date") & input mask normalization
│   ├── mcp_server.py                 # Optional stdio MCP server (5 tools for AI clients)
│   ├── result.py                     # DetectResult container (save, to_mat, open, to_dataset)
│   ├── runtime.py                    # Scheduler/cgroup memory budget, Rayon CPU quota capping, mount probing & local scratch selection
│   ├── sharding.py                   # Zero-communication spatial sharding, marine-extremes-merge CLI & Zarr concurrent region init
│   ├── spool.py                      # Temporary per-tile binary spool (TileSpoolStore) & reusable SpoolHandle
│   └── streaming.py                  # Multi-file glob reader, singleton squeeze, region slicing & memory tiling
├── skills/marine-extremes/SKILL.md   # Agent Skill guide for Claude Code / Codex / Cursor / etc.
├── tests/                            # Domain-organized test suite (detect, baselines, calendars, masking, I/O, sharding, spool, CF, MCP, stress)
├── examples/
│   └── quickstart.py                 # Standalone runnable quickstart
├── benchmarks/
│   ├── bench_oisst_global.py         # Reproduces the marine-extremes full-global OISST benchmark rows
│   └── bench_global_scale.py         # Synthetic global-scale throughput benchmark
├── docs/
│   ├── figures/                      # Bilingual README speed & accuracy figures
│   ├── marine_extremes_overview.html # Self-contained illustrated overview with live benchmarks (offline)
│   ├── config-builder.html           # Static bilingual config.yaml generator (offline)
│   ├── reference.md                  # Full input, parameter, baseline, compat & output reference (EN)
│   └── reference.zh-CN.md            # Full input, parameter, baseline, compat & output reference (ZH)
└── .github/workflows/                # Multi-Python CI & cross-platform PyPI release workflows
```

## Scope

`marine-extremes` runs point-wise 1D-4D extreme event detection and writes single-target files. All-NaN land pixels are skipped automatically, and finite ocean cells stay untouched unless you build a sea-ice, QC, or region mask with `mx.build_mask(...)` and pass it via `mask=`. Spatial connected-component tracking across 3D/4D volumes, vertical ocean heat content integration, and vertical subtype classification are outside what this package does.

## Development and testing

```bash
# Rust unit tests
cargo test --lib

# Build release extension and install optional dependencies
maturin develop --release --extras io,mcp,dev

# Full Python test suite (includes MATLAB R2025b checks when installed)
pytest -v

# Synthetic scale benchmark
python benchmarks/bench_global_scale.py

# Reproduce the full-global OISST benchmark rows (needs the ~8 GB OISST file)
python benchmarks/bench_oisst_global.py OISST_1982_2025_r360x180.nc
```

## Issues

Different extreme-event tools disagree in tiny ways because they pick slightly different defaults: Hazen Type-5 vs. Type-7 quantiles, `>=` vs. `>` threshold checks, Feb 29 leap-day placement, `ddof=0` vs. `1` variance, and year-boundary window wrapping. That covers MATLAB `m_mhw1.0`, Python `marineHeatWaves` / `xmhw`, R `heatwaveR`, and C++ `heatwave3`. Pass `compat="m_mhw"`, `"oliver"`, `"heatwaveR"`, or `"standard"` to match the implementation your project expects (see [Cross-tool compatibility profiles](https://github.com/Radianjayjay/marine-extremes/blob/main/docs/reference.md#cross-tool-compatibility-profiles) and [Benchmarks and verification](#benchmarks-and-verification)).

Hit a bug, a weird calendar edge case, or an I/O snag? Open an issue on [GitHub Issues](https://github.com/Radianjayjay/marine-extremes/issues) with your `marine-extremes` version, Python and OS versions, and a minimal reproducer.

## Contributing

Send pull requests for bug fixes, calendar or I/O adapters, parity tests, or doc fixes:

1. Fork the repository and branch from `main`.
2. Run both the Rust and Python tests locally before opening a pull request:
   ```bash
   cargo test --lib
   maturin develop --release --extras io,mcp,dev
   pytest -v
   ```
3. Add unit or regression tests under `tests/` for behavioral changes or bug fixes.
4. Open a pull request or start a discussion on [GitHub Issues](https://github.com/Radianjayjay/marine-extremes/issues).

## Citation

If you use `marine-extremes` in research or operational work, cite the package alongside the underlying methodology papers (for example Hobday et al., 2016; Hobday et al., 2018; Schlegel et al., 2021):

> Ren, J. (2026). *marine-extremes: Rust-accelerated detection of marine heatwaves, marine cold spells, and marine extremes* (Version 0.1.18) [Computer software]. Zenodo. https://doi.org/10.5281/zenodo.24579203

```bibtex
@software{marine_extremes,
  author    = {Ren, Jie},
  title     = {marine-extremes: Rust-accelerated detection of marine heatwaves, marine cold spells, and marine extremes},
  version   = {0.1.18},
  year      = {2026},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.24579203},
  url       = {https://github.com/Radianjayjay/marine-extremes}
}
```

## References

- Hobday, A. J., Alexander, L. V., Perkins, S. E., Smale, D. A., Straub, S. C., Oliver, E. C. J., Benthuysen, J. A., Burrows, M. T., Donat, M. G., Feng, M., Holbrook, N. J., Moore, P. J., Scannell, H. A., Sen Gupta, A., & Wernberg, T. (2016). A hierarchical approach to defining marine heatwaves. *Progress in Oceanography*, 141, 227-238.
- Schlegel, R. W., Oliver, E. C. J., Wernberg, T., & Smit, A. J. (2017). Nearshore and offshore co-occurrences of marine heatwaves and cold-spells. *Progress in Oceanography*, 151, 189-205.
- Hobday, A. J., Oliver, E. C. J., Sen Gupta, A., Benthuysen, J. A., Burrows, M. T., Donat, M. G., Holbrook, N. J., Moore, P. J., Thomsen, M. S., Wernberg, T., & Smale, D. A. (2018). Categorizing and naming marine heatwaves. *Oceanography*, 31(2), 162-173.
- Schlegel, R. W., & Smit, A. J. (2018). heatwaveR: A central algorithm for the detection of heatwaves and cold-spells. *Journal of Open Source Software*, 3(27), 821.
- Oliver, E. C. J., Lago, V., Hobday, A. J., Holbrook, N. J., Ling, S. D., & Mundy, C. N. (2018). Marine heatwaves off eastern Tasmania: Trends, interannual variability, and predictability. *Progress in Oceanography*, 161, 116-130.
- Zhao, Z., & Marin, M. (2019). A MATLAB toolbox to detect and analyze marine heatwaves. *Journal of Open Source Software*, 4(33), 1124.
- Jacox, M. G., Alexander, M. A., Bograd, S. J., & Scott, J. D. (2020). Thermal displacement by marine heatwaves. *Nature*, 584, 82-86.
- Schlegel, R. W., Darmaraki, S., Benthuysen, J. A., Filbee-Dexter, K., & Oliver, E. C. J. (2021). Marine cold-spells. *Progress in Oceanography*, 198, 102684.
- Reynolds, R. W., Smith, T. M., Liu, C., Chelton, D. B., Casey, K. S., & Schlax, M. G. (2007). Daily high-resolution-blended analyses for sea surface temperature. *Journal of Climate*, 20(22), 5473-5496.

## Author

Jie Ren, South China Sea Institute of Oceanology, Chinese Academy of Sciences / University of Chinese Academy of Sciences.

- Email: `renjie22@mails.ucas.ac.cn`
- ORCID: [0009-0000-2806-6771](https://orcid.org/0009-0000-2806-6771)
- ResearchGate: [Jie Ren](https://www.researchgate.net/profile/Jie-Ren-126)

## License

MIT License. See [LICENSE](https://github.com/Radianjayjay/marine-extremes/blob/main/LICENSE).
