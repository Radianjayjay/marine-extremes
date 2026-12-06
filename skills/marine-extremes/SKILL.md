---
name: marine-extremes
description: >
  Detect and analyze upper-tail ("high") and lower-tail ("low") marine
  extremes across 1D station time series, 3D surface grids (NOAA OISST, OSTIA,
  ERA5), 4D depth reanalyses (GLORYS, ORAS5, ARMOR3D, Argo), and CMIP6
  multi-calendar NetCDF/Zarr datasets using the `marine-extremes` Python
  package. Covers seawater temperature (MHWs/MCSs) as well as salinity, ocean
  acidity (pH), dissolved oxygen (hypoxia), CO2/pCO2, and chlorophyll. Asks one
  execution-mode question first and immediately hands the static config-builder web page to
  users who can open local files so they pick scientific options and download
  one config.yaml (popups only when the page cannot be opened), launches
  gridded jobs non-blocking, and stops to offer periodic check-ins.
---

# `marine-extremes` Usage Guide for AI Agents

Use `marine_extremes` (Rust + Rayon shared-memory core with Python/Xarray orchestration, plus native zero-communication spatial sharding for multi-node HPC clusters) instead of slow Python loops or calling `marineHeatWaves` / `xmhw` / `m_mhw1.0`.

## Installation

```bash
pip install "marine-extremes[io]"        # full NetCDF4, HDF5/MAT, Zarr, cftime, Dask, cf-xarray
# Optional extras: "marine-extremes[cf]" (cf-xarray), "marine-extremes[mcp]" (MCP server)
```

- **Older HPC Linux (`glibc < 2.28`, e.g., CentOS 7)**: check `ldd --version`. `pyarrow>=21` has no `manylinux2014` wheel and triggers a multi-minute Arrow C++ source build. Always pre-pin `pyarrow<21` with binary wheels only:
  ```bash
  pip install --only-binary=:all: "pyarrow<21" "marine-extremes[io]"
  ```

## Parameter Wizard (Default Workflow)

When asked to run detection without explicit parameters, ask the execution-mode question and hand over the static config-builder web page immediately (one form instead of a popup chain), get one `config.yaml`, and run it. Do not inspect the dataset first; the user fills path, variable, and dates on the page, and `mx.detect` validates them at run time. Full input, parameter, and output reference: https://github.com/Radianjayjay/marine-extremes/blob/main/docs/reference.md (Chinese: docs/reference.zh-CN.md)

### Step 0: Fast path
- Skip interactive questioning when the user already specified key settings (`event`, `baseline`, `out`, who runs the job, execution node/scheduler) or explicitly asked to run with defaults.
- Still clarify if the prompt names no `var` and the variable is not obvious from context, or an HPC scheduler/node choice is needed for a large gridded run. Kelvin/Celsius `lower_bound` mismatches are warned by `mx.detect` at run time; relay the warning with no pre-check.

### Step 1: No dataset probe (ask and deliver the page immediately)
- **Do not open, search for, or inspect the data file before asking.** No `find`/`rg --files`, no `ncdump`, no `xarray.open_dataset`, no `inspect_dataset`. The user types the path, variable, and dates on the config-builder page; `mx.detect` validates them at run time: an unresolvable variable raises with the available-variable list, a detection span or baseline period that selects zero time steps raises, and Kelvin/Celsius `lower_bound` mismatches warn. A baseline period that only partially overlaps the data is legal (it uses the overlapping years). Use the path exactly as the user wrote it.
- **Read reference docs lazily**: the workflow in this skill is enough to start; consult `docs/reference.md` or the project README only for a specific question that comes up later.
- **Optional 5-second host check, only when the agent itself will run the job**: `command -v sbatch qsub` (to offer the right scheduler option) and `ldd --version | head -n1` (`glibc < 2.28` -> `pyarrow<21` install pin). Skip it entirely for GUI-only users; their setup script detects the environment on the server.
- **Hard rule**: **Do NOT run trial detections, single-cell smoke tests, or timing benchmarks before asking the user.** Do not ask the user for values already given in the prompt.

### Step 2: Collect settings (one execution-mode question, then the config-builder page)

**First, one popup (or one short chat question): execution mode.** Never infer this from the data location; ask even when the user gave a one-line prompt:
1. **Who runs the job?**
   - Agent runs it here (local machine or SSH access already configured) `(Recommended when the agent can reach the data)`
   - Generate config.yaml + setup script; I upload and paste commands myself (GUI-only server: SSH terminal + file-transfer client) -> follow **Remote Servers (GUI-Only Users)** below
2. **Where does it run?** *(ask whenever `command -v sbatch qsub` finds a scheduler, the machine has multiple nodes, or the data sits on a remote/HPC machine; do not skip)*
   - Current / service node, background `nohup` `(Recommended on standalone machines)`
   - SSH to a compute node (ask hostname)
   - PBS (`qsub`): single-node Rayon job `(Recommended on PBS clusters)`
   - Slurm (`sbatch`): single-node Rayon job `(Recommended on Slurm clusters)`
   - PBS/Slurm multi-node spatial-shard job array (large grids; native `--shard auto` + `marine-extremes-merge` or Zarr `--init-zarr --shards N` / `--zarr-region`)
   If only one scheduler is present, offer that one (plus service node); if none, offer service node vs SSH compute node. Never silently default to the service node on a machine that has a scheduler.

**Then hand over the config-builder page. Whenever the user can open a local HTML file, this is the only way to collect science settings: do not ask them (event, span, baseline, compat, output, ...) as popups or chat questions, and do not write config.yaml from chat answers. Popups are for the execution-mode question above and for the headless fallback below.**

0. Confirm the user can open a local HTML file. A graphical chat client does not prove it: the agent itself may run on a headless or remote host. If the session is headless or the user says they cannot open local files, use the popup fallback below; otherwise proceed.
1. Hand the user the hosted page https://radianjayjay.github.io/marine-extremes/docs/config-builder.html, which opens in any browser with nothing to install. If they prefer a local file (or are offline), copy `docs/config-builder.html` from the repo (or download https://raw.githubusercontent.com/Radianjayjay/marine-extremes/main/docs/config-builder.html) into their working directory and tell them to double-click it. Either way it is fully static, with a top daily/monthly time-scale switch (selecting `monthly` hides daily-only controls and `baseline.kind`, keeping climatology start/end dates and defaulting to `threshold_method="std"`), live YAML preview, and a download button. It opens in English; for Chinese-speaking users tell them the 中文 toggle is at the top right (or flip the initial `setLang("en")` call to `setLang("zh")` in a local copy).
2. Pre-fill only what the user already said in the prompt. With a local copy, edit its `value=` defaults for `data` (their path string, verbatim), `var` and `out` if given; with the hosted page, tell the user in one chat line what to type into those fields. Leave everything else at defaults so the user picks variable, dates, and the rest on the page.
3. Ask the user to pick the remaining settings on the page, click **Download**, and give the resulting `config.yaml` back (upload to chat, or save it into the working directory).
4. Sanity-check the returned config text before running (out does not overlap data, dates well-formed). The baseline period is independent of the event span and need not sit inside it. Variable names, units, and date coverage are validated by `mx.detect` at run time; if it errors, relay the message and fix the config with the user rather than pre-opening the file to check.

Fallback, only when the user cannot open a web page (headless terminal, no GUI) or declines it: use the host's structured multiple-choice tool (`AskUserQuestion` in Claude Code, `ask_question` in Antigravity / T3 Code, `request_user_input` in Codex), one popup per setting group below; if unavailable, send one compact numbered choice list in chat and wait. Put the recommended option first, skip items already known. Every answer maps to a key in `config.yaml` (bilingual template: https://github.com/Radianjayjay/marine-extremes/blob/main/config.yaml). Do not generate a Python run script for config-expressible settings.

**Fallback group A: data and detection** (skip items already known):
1. `freq` and `var`: confirm whether the input is `daily` or `monthly`, and ask for the variable name (e.g. `sst`/`thetao` for temperature, `so` for salinity, `spco2` for `pCO2`, `ph` for pH, `o2` for oxygen); if the user is unsure, run once and let the error's available-variable list guide the choice.
2. `detect_period` (event span): ask:
   - Full record `(Recommended)`: omit `detect_period`.
   - Sub-span: ask start/end dates. Independent of the climatology period (e.g. 1982-2011 climatology but only 2010-2011 events).
   For large gridded files also ask `region`: full grid `(Recommended for global studies)` or a lat/lon (or depth) box, e.g. `region: {lat: [-35, -25], lon: [145, 160]}`. Slicing runs before tiling (auto-matching `lat`/`latitude`, `lon`/`longitude`, `depth`/`lev`, converting `0-360°`/`-180-180°`, wrapping across `180°`/`0°`, and pre-slicing matching masks), so a regional run is much faster.
3. `event`: Uses variable-neutral names `"high"` / `"low"` because `marine-extremes` supports temperature, salinity, pH/acidity, dissolved oxygen, CO2/pCO2, and chlorophyll:
   - `"both"` `(Recommended)`: high + low extremes in one pass (MHW + MCS for temperature).
   - `"high"` (`"mhw"` alias): upper-tail events (MHWs, high salinity, high pCO2).
   - `"low"` (`"mcs"` alias): lower-tail events (MCSs, low salinity, low-pH acidification, low-O2 hypoxia).
4. `baseline` and `threshold_method`:
   - For `monthly`: ask climatology `start`/`end` dates (`kind: fixed`) and `threshold_method`: `"std"` (`mean ± k * std`, default `std_high=1.0`, `std_low=1.0`) or `"percentile"` (Jacox 2020, `0.90`/`0.10`).
   - For `daily` (adapt the fixed-period dates to the coverage the user states):
     - 30-year fixed climatology `(Recommended)`: `kind: fixed`, `start: "1982-01-01"`, `end: "2011-12-31"` (or the dataset's first 30 years if `1982-2011` is not covered; classic Hobday 2016)
     - 11-year centered moving climatology: `kind: moving`, `window_years: 11`, `center: true`, `boundary: clamp` (symmetric `±5` yr)
     - 30/31-year centered moving climatology: `kind: moving`, `window_years: 31` (symmetric `±15` yr; use `window_years: 30` if strict 30-year width is preferred)
     - Detrended climatology: `kind: detrended`, `method: linear` (or `quadratic`)
     - Fixed threshold or precomputed climatology: `kind: threshold` / `kind: external`
   *(Ask a quick follow-up for `boundary` `"clamp"` vs `"shrink"`, custom `(start, end)`, or `"linear"` vs `"quadratic"` only when unresolved.)*

**Fallback group B: conventions and output** (skip items already given):
1. `compat` (daily only): `"standard"` (Hobday 2016/2018, Recommended), `"m_mhw"` (MATLAB `m_mhw1.0`), `"m_mhw_python"` (Python port of `m_mhw1.0`), `"oliver"` (`marineHeatWaves.py`), or `"heatwaveR"` (R `heatwaveR` / C++ `heatwave3`).
2. `out`, `out_format`, and `mat_layout`: `.nc` single file `(Recommended)`, `.mat` (`mat_layout: v73`), `.mat` (`mat_layout: detectc`, daily MATLAB v7.3 cell for m_mhw detectc scripts), `.zarr` (fastest for 4D `moving` + daily writes), `.npz`. Event-table-only formats: `.parquet`, `.feather`, `.csv`, and `out_format: csv_entries` (chronological `YYYYMMDD-YYYYMMDD` and `5°N, 170°W` rows).
   Scheduler resource details for the execution-mode choice:
   - Single-node Rayon: `#PBS -l select=1:ncpus=<N>:mem=<M>` (or `#PBS -l nodes=1:ppn=<N>`) or `#SBATCH --nodes=1 --cpus-per-task=<N> --mem=<M>`. Rayon automatically caps its thread pool to `$SLURM_CPUS_PER_TASK` / `$PBS_NP` / `$NCPUS` / CPU affinity (only set `RAYON_NUM_THREADS=<N>` to override), `memory_limit="auto"` respects Slurm (`$SLURM_MEM_PER_NODE`, `$SLURM_MEM_PER_CPU`) and PBS (`$PBS_RESC_MEM`) alongside cgroups and `MemAvailable`, and `spool_dir=None` prefers local node scratch (`$SLURM_TMPDIR`, `$PBS_JOBFS`, `$JOBFS`, `$LOCAL_SCRATCH`, `$LSCRATCH`) before `$TMPDIR`/`/tmp`.
   - Multi-node job arrays: always use native zero-communication spatial sharding instead of ad-hoc manual latitude slicing scripts — launch `marine-extremes-run config.yaml --shard auto` under `sbatch --array=0-15` or `qsub -J 1-16` (on PBS also `export MX_SHARD_COUNT=16`), writing `stem.shard_0000_of_0016.ext`, then reassemble losslessly with `marine-extremes-merge "out.shard_*_of_0016.parquet" -o out.parquet [--clim-out clim.nc] [--delete-shards]` (supports Parquet, NetCDF, Zarr, Feather, CSV). For `.zarr` grids with zero grid merge, pre-initialize once via `marine-extremes-run config.yaml --init-zarr --shards 16` (or `mx.init_zarr_output(..., shard_count=16)`) and run concurrent array tasks with `marine-extremes-run config.yaml --shard auto --zarr-region` (events write to companion per-shard Parquet files).
   - Never claim `mx.detect(...)` uses MPI collective communication across nodes: each process runs Rayon shared-memory threading, and multi-node scaling uses zero-communication spatial sharding (`--shard auto` can also read MPI rank/size vars purely as independent shard indices).

**Advanced settings** are sections 3-5 on the config-builder page (mask, precision, memory, calendars), collapsed by default, so no extra question is needed in the web flow. In the popup fallback, ask one final popup "Do you need advanced settings?" (No, use defaults `(Recommended)` / Yes) and mention that every option is documented in the bilingual config.yaml. Defaults: `memory_limit: auto` (80% of available RAM, Slurm/PBS & cgroup aware), no mask (all-NaN land skipped), no `lower_bound`, float64 storage, daily/monthly clim/intensity/category grids on, event-category grid off. Only if Yes, ask the needed items as follow-up popups:
1. `lower_bound` and `bound_policy` *(adapt for the units and variable type the user states)*:
   - Celsius SST: `lower_bound: -1.8, bound_policy: flag` `(Recommended)`, `mask` / `floor`, or omit.
   - Kelvin SST (OSTIA/ERA5): `lower_bound: 271.35, bound_policy: flag`, or omit.
   - Non-temperature scalars: `lower_bound: 0` for non-negative fields (salinity, `pCO2`, dissolved oxygen, chlorophyll), or omit for pH unless a domain cutoff applies.
2. `mask`: sea-ice/QC aux variable (`aux`, `aux_max`, `aux_inclusive`, `aux_na_value`, `aux_exclude_value`, `aux_nan_as_valid`, `scope`), value rules (`exclude_value`, `exclude_range`, `valid_range`), or an external mask file. See config.yaml section 4.
3. `working_dtype`, `clim_dtype`, `intensity_dtype`, `events_dtype`, and return fields:
   - Fast & compact: `clim_dtype: float32, intensity_dtype: float32, events_dtype: float32`. For `moving` + `return_clim: true`, float32 halves the 4D `(..., year, doy)` cube size and write time; `events_dtype: float32` cuts Parquet size by ~40–50%.
   - Events + lightweight climatology in one pass: `out: events.parquet` + `clim_out: clim.nc` (with optional `return_valid_count: true`).
   - Multi-baseline on one compressed dataset (e.g. `raw` + `moving`): wrap once with `with mx.open_spool(data, mask=..., align_time="date", progress=True) as sp:` (also accepts `shard=...`; Rust background double-buffered spool with `posix_fadvise(DONTNEED)`, up to `1 GiB` strips, fused read+transpose, and local node scratch `$SLURM_TMPDIR`/`$PBS_JOBFS` -> `$TMPDIR`/`/tmp` default, warning on NFS/Lustre) and pass `sp` to multiple `mx.detect()` / `mx.compute_climatology()` calls.
   - Time-of-day / `valid_time` vs `time` / float32 coord mismatches between SST and aux masks: pass `align_time="date"` to `mx.build_mask` / `mx.detect`.
   - Events + intensity only: add `return_clim: false` (or omit daily grids too with `return_intensity_ts: false, return_daily_category_ts: false`).
4. `memory_limit`, `io_strategy`, `spool_dir`, and `shard`/`zarr_region`: keep `memory_limit: auto` and `io_strategy: auto` `(Recommended)`. `memory_limit="auto"` respects Slurm (`$SLURM_MEM_PER_NODE`, `$SLURM_MEM_PER_CPU`) and PBS (`$PBS_RESC_MEM`) alongside cgroups and `MemAvailable`, and Rayon threads auto-cap to `$SLURM_CPUS_PER_TASK` / `$PBS_NP` / `$NCPUS` / CPU affinity (unless `RAYON_NUM_THREADS` is set). `io_strategy="auto"` uses single-pass time-batched RAM pre-read when the array fits inside 50% of `memory_limit` (including with time-varying masks), and auto-spools compressed full-frame NetCDF files (`io_strategy: transpose_spool`) onto local node scratch (`$SLURM_TMPDIR`, `$PBS_JOBFS`, `$JOBFS`, `$LOCAL_SCRATCH`, `$LSCRATCH`, then `$TMPDIR`/`/tmp`) via a Rust background double-buffered writer with Linux `posix_fadvise(DONTNEED)` and fused streaming read+transpose (`read_spool_strip_into`). Active-row indexing, single-pass in-place masking (`apply_mask_inplace`), and tile summary accumulation all run inside Rust; pass `progress: true` for stderr tile ETA; timing breakdown is always recorded in `result.metadata["timing_breakdown"]`, and `res.summary()` is O(1) cached (also persisted in Parquet footers). For multi-node arrays, use `--shard auto` + `marine-extremes-merge` or Zarr `--init-zarr --shards N` + `--zarr-region`.
5. `detect_period` is already covered in group A; revisit here only if the user wants to change it.
6. Percentiles, duration/gap, windows, `calendar`, custom `compat` profile: config.yaml sections 2 and 6.

## Remote Servers (GUI-Only Users)

The remote machine only needs the Python package, not an AI agent. When the user connects through a terminal emulator and an SFTP client and does not configure SSH keys or `~/.ssh/config`, do not ask them to set up MCP over SSH or Remote-SSH; produce files and paste-ready commands instead.

### Round 1: one-time environment bootstrap

Write `setup_marine_extremes.sh` into the local output directory and ask the user to upload it with the SFTP client, then paste `bash setup_marine_extremes.sh` into the SSH terminal. The script must be idempotent and safe to re-run:

- Detect `conda`/`mamba`/`module` or an existing virtualenv; if none, prefer `python3 -m venv ~/venvs/marine` (HPC clusters usually provide `module load python/3.x`).
- Install `marine-extremes[io]` with the interpreter the script selected; on `glibc < 2.28`, pre-pin `pyarrow<21` with `--only-binary=:all:` before installing.
- Print a verification line (`python -c "import marine_extremes as mx; print(mx.__version__)"`) and the absolute interpreter path so later commands can reuse it.
- Never `pip install` into the system Python or run as root.

### Round 2: generate config.yaml and paste-ready commands

Take the `config.yaml` the user generated on the config-builder page (or write it from the wizard answers), sanity-check the text (out vs data, date format), and tell the user to run `marine-extremes-run config.yaml` (or `python -m marine_extremes.config config.yaml`). The CLI reads the config, resolves baseline/mask, and calls `mx.detect(...)`, which validates variable/units/dates against the file. Do NOT ask users to edit Python code; all parameters belong in the config file.

Return a short numbered instruction card the user can follow without editing anything:

1. Upload `config.yaml` with the SFTP client to `<server_work_dir>/`.
2. Paste `cd <server_work_dir> && nohup marine-extremes-run config.yaml > run.log 2>&1 < /dev/null &` into the SSH terminal (or `qsub run_detect.pbs` / `sbatch run_detect.slurm` when a scheduler was chosen; for job arrays generate the `.slurm`/`.pbs` script using `marine-extremes-run config.yaml --shard auto` plus a merge command with `marine-extremes-merge`, or `--init-zarr --shards N` + `--shard auto --zarr-region` for Zarr).
3. Paste `tail -f run.log` to watch progress and press `Ctrl+C` to stop watching (this does not stop the job).
4. When the log reports completion, download `run.log` and the output file with the SFTP client and give them back to the agent.

### Resume on error

If the user pastes back an error, classify it before suggesting anything new: missing package, wrong interpreter, Kelvin/Celsius mismatch, scheduler walltime, or memory. Re-issue only the smallest corrected command or script; never tell the user to debug by hand.

### Notes

- Prefer one bootstrap + one run script over many small commands; every extra paste is a failure point for this user.
- If the user already works in a remote desktop (VS Code/Cursor on a VNC session), use the local workflow instead.

### Step 3: Write config.yaml, launch non-blocking, verify startup, and stop
- Write the chosen settings into one `config.yaml` (start from the bilingual template at https://github.com/Radianjayjay/marine-extremes/blob/main/config.yaml; uncomment only what differs from defaults). This is the only file the user edits later.
- If a small 1D/local call finishes in a few seconds, run it directly and report event counts and output paths.
- For gridded or multi-minute jobs:
  1. Use `marine-extremes-run config.yaml` as the run command, plus a `.pbs` / `.slurm` job script when using a scheduler (for multi-node job arrays, use native `marine-extremes-run config.yaml --shard auto` + `marine-extremes-merge`, or `--init-zarr --shards N` + `--shard auto --zarr-region` for Zarr — never write ad-hoc manual latitude-slicing scripts). Only write a standalone Python script when the task needs custom logic a config cannot express (multi-baseline `open_spool` loops, custom post-processing).
  2. Launch **non-blocking** (never wait synchronously for `mx.detect(...)` to finish):
     - Local/service node: `nohup marine-extremes-run config.yaml > run.log 2>&1 < /dev/null & echo $!`
     - SSH node: `ssh <node> 'cd <dir> && nohup marine-extremes-run config.yaml > run.log 2>&1 < /dev/null & echo $!'`
     - Scheduler: `qsub run_detect.pbs` or `sbatch run_detect.slurm`
  3. Wait ~2-5 s to confirm startup: check `ps -p <pid>` (or via `ssh`) / `qstat` / `squeue`, and read the first lines of `run.log` to ensure no immediate import, path, or argument error.
  4. **Stop the agent turn cleanly**: tell the user the job is now running, report the target node, `PID` or `Job ID`, config path, log path, and expected output path, and explicitly ask whether to set up periodic scheduled check-ins (using `/schedule`, `cron`, or host timer tools when supported).

## Core Workflow

```python
import marine_extremes as mx

res = mx.detect(
    "data/OISST_1982_2025_r360x180.nc",  # file, glob, Zarr dir, xr.DataArray/Dataset, ndarray, Series
    var="sst",                          # exact name, standard_name, or alias; omit if sole science var
    time_dim="auto",                    # auto-infers "time", "valid_time", "time_counter", "ocean_time", etc.
    squeeze_singleton="zlev",           # drop singleton vertical dim (e.g. OISST zlev=1) or pass True
    event="both",                       # "high" | "mhw" | "low" | "mcs" | "both"
    baseline=mx.MovingBaseline(window_years=31, center=True, boundary="clamp"),
    compat="standard",                  # "standard" | "m_mhw" | "m_mhw_python" | "oliver" | "heatwaveR"
    lower_bound=-1.8,                   # physical lower bound (degC); use 271.35 for raw Kelvin SST
    bound_policy="flag",                # "flag" | "mask" | "floor"
    working_dtype="auto",               # compact float32 tiles for float32/int16 NetCDF with f64 accumulation
    clim_dtype="float32",               # halves 4D MovingBaseline clim/thresh RAM, disk size & write time
    intensity_dtype="float32",          # halves intensity_ts / intensity_high_ts / intensity_low_ts size
    events_dtype="float32",             # cuts Parquet event metrics by ~40-50% (default "float64")
    memory_limit="8GB",
    progress=True,                      # per-tile ETA on stderr (timing always in res.metadata["timing_breakdown"])
    out="outputs/oisst_mhw.nc",         # .nc | .mat | .zarr | .npz | .parquet | .feather | .csv (add clim_out="clim.nc" for tabular + clim)
)
```

### Fast Result Queries & Persistence

- **Bounded-memory run summary** (safe on millions of events, never calls `.to_pandas()`):
  `stats = res.summary()` (or `res.events.summary()`); separate intensity series sit in `res.intensity_high_ts`, `res.intensity_low_ts`, and combined `res.intensity_ts`.
- **O(1) single-cell lookup** (lazy disk-backed on `.nc`, `.mat` v7.3, `.zarr`, `.parquet`):
  `df_pt = res.events.sel(lat=-42.5, lon=148.0)` or `res.events.isel(lat=10, lon=20)`
- **Instant spatial event count map** (from CSR `grid_offsets`, no table scan):
  `counts = res.events.count_map()`
- **Reopen saved output**: `res = mx.open("outputs/oisst_mhw.nc")` (use `with mx.open(...) as res:` or call `res.close()` when done)
- **Date columns rule**: `date_start`/`date_peak`/`date_end` normalize to midnight `datetime64[ns]` (`1678..2261` Gregorian; extract years via `.dt.year`, never `.str[:4]`), `datetime64[s]` out of range, or ISO strings for non-Gregorian `cftime`.
- **Filter small/medium tables**: `res.events.filter(event_type="high", min_duration=5, min_category=2)` (use `event_type="low"` for lower-tail extremes; `"mhw"`/`"mcs"` remain supported as temperature aliases)
- **Chronological human-readable event entries**: `res.events.to_entries()` or `out_format="csv_entries"` exports events sorted by start date with `YYYYMMDD-YYYYMMDD` and `5°N, 170°W` columns.
- **Climatology only**: `clim_ds = mx.compute_climatology(data, var=..., baseline=..., mask=...)`
- **Explicit optional masking (sea ice, QC, ROI)**: `mask=None` leaves ocean observations unaltered. When sea-ice removal or value/QC filtering is needed, build a lazy boolean mask with `mx.build_mask(...)` (returns zero-copy `mx.LazyMask` for plain file-backed NetCDF/Zarr without needing Dask, applies primary-data `valid_range`/`exclude_value` in memory without double disk reads, and keeps single-file unscaled `uint8` `aux_file` compact in `config.yaml`; examples: `aux=ds["ice"], aux_max=0.15, aux_inclusive=False, aux_nan_as_valid=True` for scaled `0..1` sea-ice concentration; `aux_max=15, aux_inclusive="left", aux_na_value=255, aux_nan_as_valid=True` for raw `uint8` `0..100` files where `255` means no data; `aux_exclude_value=...` to always exclude bad QC flags; also `exclude_value=...`, `exclude_range=...`, `valid_range=...`, or a direct boolean array), then pass it to `mx.detect(..., mask=...)`. Pass `align_time="date"` when SST and auxiliary masks differ in time dim name (`valid_time` vs `time`), time-of-day (`12:00` vs `00:00`), or `float32`/`float64` coordinate precision. Avoid wrapping file-backed NetCDF inputs in manual Dask `chunks=` or `.where(...)` before calling `mx.build_mask`/`mx.detect` (`.where()` strips NetCDF `encoding`, disabling automatic `transpose_spool`, and mismatched Dask chunks amplify disk reads). When combined with `region`, matching masks are pre-sliced before evaluation.

## Baselines & Compatibility Presets

| Need | Argument |
| --- | --- |
| Classic Hobday (2016) fixed period | `baseline=mx.FixedBaseline("1982-01-01", "2011-12-31")` |
| Cross-scenario (e.g. historical -> SSP) | `baseline=mx.FixedBaseline("1982-01-01", "2014-12-31", clim_data=hist_nc)` |
| Detrended baseline (linear / quadratic OLS) | `baseline=mx.DetrendedBaseline("linear")` (jointly deseasonalized by default via `deseasonalize=True`; coefficients in `res.trend`) |
| 11-yr or 30/31-yr centered moving baseline | `baseline=mx.MovingBaseline(window_years=11, center=True, boundary="clamp")` (or `window_years=31` / `30`) |
| Physical/ecological threshold | `baseline=mx.FixedThreshold(threshold_high=29.0, climatology=27.0)` (scalar or static spatial-only `DataArray`, e.g. coral bleaching temperature, salinity, pH, `pCO2`, or hypoxia thresholds; use `ExternalClimatology` for seasonal clim) |
| Precomputed climatology | `baseline=mx.ExternalClimatology.from_dataset(clim_ds)` |
| Monthly mode (percentile or std) | `freq="monthly"` (defaults: `window_half_width=0, smooth_width=1, min_duration=1, max_gap=0`); pair with `threshold_method="percentile"` (Jacox 2020) or `threshold_method="std"` (`std_high=1.0, std_low=1.0`) |
| Standard-deviation threshold (daily or monthly) | `threshold_method="std", std_high=1.0, std_low=1.0` (`mean ± k * std`, using `compat` `var_ddof`) |
| Match reference tool conventions | `compat="standard"` \| `"m_mhw"` \| `"m_mhw_python"` \| `"oliver"` \| `"heatwaveR"` |

## Critical Ocean-Data Safeguards

1. **Multi-variable files never auto-guess `var`**:
   - **NOAA OISST** contains `sst`, `anom`, `err`, `ice` plus `zlev=1`. Always pass `var="sst", squeeze_singleton="zlev"`.
   - **ARMOR3D / multi-var models** require explicit `var="thetao"` / `"ugo"` / `"so"` / `"ph"` / `"spco2"` / `"o2"` or `standard_name`.
   - Single-science-variable files with CF bounds/ancillary vars (CMIP6 `tos`, OSTIA, ERA5 SST) work cleanly with `var=None` and `time_dim="auto"`.
2. **Kelvin vs. Celsius (`lower_bound` safety)**:
   - **OSTIA** (`units="kelvin"`) and **ERA5** (`units="K"`) store Kelvin! Passing `lower_bound=-1.8` on Kelvin triggers a `UserWarning`. Either convert `da = da - 273.15` (and update `da.attrs["units"] = "degC"`) or pass `lower_bound=271.35`.
   - All-NaN land pixels are skipped automatically; with `mask=None`, valid ocean data remain unaltered (see `mx.build_mask(...)` above when sea-ice, QC, or value filtering is needed). Generic controls `min_valid_fraction`, `min_valid_count`, `max_pad_length`, and `lower_bound` (`bound_policy="flag" | "mask" | "floor"`) also apply.
3. **Large grids & multi-agency timestamps**:
   - Pass `out=...`; `memory_limit="auto"` (default) budgets 80% of available RAM (cgroup-, Slurm-, and PBS-aware via `$SLURM_MEM_PER_NODE`, `$SLURM_MEM_PER_CPU`, and `$PBS_RESC_MEM`), Rayon threads auto-cap to `$SLURM_CPUS_PER_TASK` / `$PBS_NP` / `$NCPUS` / CPU affinity (unless `RAYON_NUM_THREADS` is set), and `spool_dir=None` prefers local node scratch (`$SLURM_TMPDIR`, `$PBS_JOBFS`, `$JOBFS`, `$LOCAL_SCRATCH`, `$LSCRATCH`) before `$TMPDIR`/`/tmp`. Use `"4GB"`/`"8GB"` when the run must leave RAM for other jobs, or `>= 2x` raw uncompressed array size (e.g. `"10GB"` on ~4 GB inputs) for single-pass RAM pre-read. Compressed full-frame NetCDF files auto-spool (`io_strategy="transpose_spool"`) when free disk space allows; for multi-baseline runs on the same file (e.g. `FixedBaseline` + `MovingBaseline`), wrap once with `with mx.open_spool(...) as sp:` and pass `sp` to each `mx.detect()` / `mx.compute_climatology()` call. Pair tabular `.parquet` (`events_dtype="float32"`) with `clim_out="clim.nc"` and `return_valid_count=True` to avoid a second scan. For multi-node scaling on huge global grids, launch zero-communication spatial shards via `marine-extremes-run config.yaml --shard auto` and combine them with `marine-extremes-merge` (or pre-initialize `.zarr` with `--init-zarr --shards N` and write concurrently via `--shard auto --zarr-region`). Buffered formats (`mat_detectc`, `npz`, `csv_entries`) raise `MemoryError` when grids or events exceed `memory_limit`.
   - Never call `res.events.to_pandas()` on huge global catalogs just to compute totals or check one point; use `res.summary()`, `res.events.sel(...)`, `res.events.count_map()`, or `res.events.iter_chunks()`.
   - `freq="daily"` and `freq="monthly"` reject duplicate or skipped calendar steps (resample sub-daily inputs or reindex gappy series with NaN fill first); tz-aware UTC, undecoded CF numeric coords, `YYYYMMDD` integers, and ISO strings all normalize cleanly.
4. **Low-event sign convention (`"low"` / `"mcs"`, low pH, low O2, low salinity)**:
   - `int_max`, `int_mean`, `int_cum`, `int_*_rel_thresh`, gridded `intensity_ts` / `intensity_low_ts`, and gridded `daily_category_ts` / `event_category_ts` (`-1` to `-4`, with `CATEGORY_MISSING = -128` via `missing_value_code`) are **negative** for `"low"` events (`intensity_high_ts` holds `>= 0` high events).
   - `int_std`, `int_var`, `rate_onset`, `rate_decline`, and event-table `category_max` (`1` to `4`) remain **non-negative magnitudes**; sort ascending when ranking the strongest low events.
5. **Scope**:
   - `marine-extremes` performs point-wise 1D-4D extreme detection and single-file CSR persistence, skipping all-NaN land pixels automatically. It applies no implicit sea-ice masking when `mask=None` (use `mx.build_mask(...)` with dataset-specific sea-ice variables or explicit values before `mx.detect(..., mask=...)`), and does not include 3D/4D spatial connected-component object tracking or vertical ocean heat content integration.
