<h1 align="center">marine-extremes</h1>

<p align="center">Detect marine heatwaves and cold spells in station records and global grids.</p>

<p align="center">
  <a href="https://radianjayjay.github.io/marine-extremes/docs/marine_extremes_overview.html"><img src="https://raw.githubusercontent.com/Radianjayjay/marine-extremes/main/docs/figures/overview-en.svg" alt="Overview" width="136" height="40"></a>
  &nbsp;
  <a href="https://radianjayjay.github.io/marine-extremes/docs/config-builder.html"><img src="https://raw.githubusercontent.com/Radianjayjay/marine-extremes/main/docs/figures/builder-en.svg" alt="Config builder" width="136" height="40"></a>
</p>

<p align="center">
  <a href="https://pypi.org/project/marine-extremes/"><img src="https://img.shields.io/pypi/v/marine-extremes.svg" alt="PyPI"></a>
  <a href="https://github.com/Radianjayjay/marine-extremes/actions/workflows/ci.yml"><img src="https://github.com/Radianjayjay/marine-extremes/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <a href="https://doi.org/10.5281/zenodo.24579203"><img src="https://zenodo.org/badge/DOI/10.5281/zenodo.24579203.svg" alt="DOI"></a>
</p>

<p align="center"><a href="https://github.com/Radianjayjay/marine-extremes/blob/main/README.zh-CN.md">简体中文</a></p>

<a id="prompts"></a>

## Run your first detection with an AI assistant

**Have a temperature file but unsure what to enter?** Replace `/data/sst.nc` with the path to one file and send the prompt below to your assistant. If you have no data yet, try the [self-contained example](#demo).

```text
I want to find marine heatwaves and cold spells with marine-extremes in /data/sst.nc.
I'm new to Python and don't know the variable name. Please inspect only this file's metadata and coordinates.
Tell me which variable holds temperature, its units, the dates covered and whether the data are daily or monthly.
Suggest which years to use as a reference for normal conditions and when to look for events. Explain why in plain language.
Flag anything you cannot tell. Don't run detection or change the file yet.
If you can't access it, give me one command I can run on the computer that holds the data.
```

**Once you agree with the settings**, follow up with this prompt. A small trial lets you check the results before running a whole grid.

```text
I agree with the settings above. Create a config.yaml for marine-extremes.
Confirm who runs the job and where. For gridded data, ask me to pick an ocean location and test only a small area around it.
Save the trial to a new file under outputs/ and keep existing files intact.
Report the actual area, the count for each event type and one example of each with dates, duration and intensity.
Tell me if you find no events or see any warnings. Don't run the whole grid yet.
```

An assistant needs access to the machine holding your data to run the job. With a chat-only assistant, run its commands there and paste back the output. Keep passwords and keys private.

[Choose settings in a browser](#builder) · [SSH and file transfer only](#remote) · [Analyze existing results](#results) · [Set up Skill or MCP](#agent-setup) · [Use Python](#demo)

> **0.2.2** — [Install or upgrade](#install) for persistent caching, spatial sharding, per-step diagnostics and compound event analysis. See the [changelog](CHANGELOG.md).

For offline use, download the [overview HTML](https://github.com/Radianjayjay/marine-extremes/blob/main/docs/marine_extremes_overview.html) or [builder HTML](https://github.com/Radianjayjay/marine-extremes/blob/main/docs/config-builder.html) and open it in a browser.

<a id="demo"></a>

## Quick start

**No Python setup or files yet?** Ask your assistant to walk you through a simulation.

```text
Help me try marine-extremes (https://github.com/Radianjayjay/marine-extremes).
I have no temperature file. Check for a working environment or show me how to set up an isolated one.
Use 13 days of simulated temperatures to show one heatwave and one cold spell. Explain each output column.
Don't download real data. If you can't execute commands, give me step-by-step instructions.
```

[Install the package](#install), then try 13 days of synthetic temperature data with no file I/O. For easy checking, this demo assumes a normal temperature of 20 °C and uses illustrative thresholds above 23 °C and below 17 °C.

```python
import pandas as pd
import marine_extremes as mx

sst = pd.Series(
    [20.0] + [24.0] * 5 + [20.0] + [16.0] * 5 + [20.0],
    index=pd.date_range("2001-01-01", periods=13),
)
rule = mx.FixedThreshold(threshold_high=23, threshold_low=17, climatology=20)
with mx.detect(sst, event="both", baseline=rule) as result:
    print(result.events.to_pandas()[["event_type", "date_start", "date_end", "duration"]])
```

Expect two rows. The heatwave (`high`) runs January 2–6 and the cold spell (`low`) January 8–12. Each lasts five days.

With the `io` extra installed, run `python examples/quickstart.py` from the checkout to detect, save and query events on a synthetic grid.

<details>
<summary>Advanced example · Use a 31-year moving baseline on your own OISST grid</summary>

Use daily SST in °C with at least 31 years of data and a singleton `zlev` dimension. Adjust the paths and choose a fresh output name. A global grid can require substantial disk space.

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
    memory_limit="8GB",              # auto also checks source chunk alignment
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

res.close()

# Reopen the saved result and read one cell
with mx.open("outputs/oisst_mhw.nc") as saved:
    print(saved.events.sel(lat=-42.5, lon=148.0).head())
```

</details>

<a id="install"></a>

## Installation

Use a Python 3.11+ virtual environment. To install or upgrade to 0.2.2 with NetCDF, Zarr and MATLAB support, run the following command.

```bash
python -m pip install --upgrade "marine-extremes[io]==0.2.2"
```

For the core package, omit `[io]`. To include the MCP server and plotting, replace `[io]` with `[io,mcp,plot]`.

<details>
<summary>Optional dependencies and older Linux hosts</summary>

On older HPC Linux hosts (`glibc < 2.28`, such as CentOS 7), `pyarrow>=21` has no `manylinux2014` wheel and falls back to a slow Arrow C++ source build. Pin `pyarrow<21` with binary wheels only:

```bash
pip install --only-binary=:all: "pyarrow<21" "marine-extremes[io]"
```

Optional dependency groups in [pyproject.toml](pyproject.toml):

- `marine-extremes[netcdf]`: `netCDF4`, `h5netcdf`, `cftime`, `dask`
- `marine-extremes[mat]`: `h5py` (MATLAB v7.3 `.mat`)
- `marine-extremes[zarr]`: `zarr>=3.0`, `cftime`, `dask`
- `marine-extremes[cf]`: `cf-xarray` (optional CF accessor and custom criteria support)
- `marine-extremes[mcp]`: `mcp` (optional stdio MCP server `marine-extremes-mcp` for AI clients)
- `marine-extremes[io]`: all I/O backends (`netcdf`, `mat`, `zarr`, `cf`; excludes `mcp`)
- `marine-extremes[plot]` includes Matplotlib for `mx.plot_diagnostics()`.
- `marine-extremes[dev]`: `pytest`, `maturin`, `ruff`

</details>

## Use with AI agents (Skill and MCP)

<a id="builder"></a>

### Choose the settings yourself in a browser

Explore examples and benchmarks in the [project overview](https://radianjayjay.github.io/marine-extremes/docs/marine_extremes_overview.html) or download `config.yaml` from the [config builder](https://radianjayjay.github.io/marine-extremes/docs/config-builder.html). Both pages follow your browser language and let you switch between English and Chinese.

```text
Help me find marine heatwaves and cold spells in data/sst_*.nc with marine-extremes.
Ask who will run the job and on which machine, then send me the matching config builder and the paths to paste.
I'll pick the settings and send back the downloaded config.yaml. Don't search for, open or test my data yet.
If I can't open the page, walk me through the missing settings with multiple-choice questions.
```

For offline use, open [docs/config-builder.html](docs/config-builder.html) from your checkout in a browser. Alternatively, use the [hosted builder](https://radianjayjay.github.io/marine-extremes/docs/config-builder.html). Paste the input path. Use `*` to match multiple files. The page creates a configuration. The computer running the command performs detection.

| What do I choose? | Example |
| --- | --- |
| Which years define normal conditions? | The baseline period determines seasonal averages and thresholds. For data covering 1991–2025, one possible fixed baseline is 1991–2020. |
| When should I look for events? | The detection period could be just 2021–2025. Include the baseline years in the input or provide separate reference data. |
| What should I save? | Choose `.parquet` for the event table. To investigate why a particular day qualified, use `.nc` or `.zarr` with `return_diagnostics` enabled. |

**After downloading**, attach the file and send this prompt. For a review only, omit the last sentence.

```text
Read the attached config.yaml. Summarize the variable, region, baseline years, detection period and output path.
Flag missing settings, input/output conflicts or files that could be overwritten before proceeding.
If everything looks good, run it as agreed and tell me where to check progress and find the results.
```

<a id="remote"></a>

### I only have an SSH terminal and a file transfer client

```text
My temperature data are on a server at /work/sst/*.nc. I log in and upload files myself.
Prepare a marine-extremes config.yaml and commands I can paste. Don't run anything locally.
First confirm the working directory, Python environment and job submission method. Include setup only if needed.
Tell me what to upload, where to paste each command, how to check logs and what to download when it finishes.
```

Only the matching Python package needs to be on the server. Relative paths start in the **process working directory**. If the config and virtual environment are in `/work/project`, the following runs on an authorized compute node. On managed clusters put the command in a PBS or Slurm job script.

```bash
cd /work/project && .venv/bin/marine-extremes-run config.yaml > run.log 2>&1
```

<a id="results"></a>

### I have results. Which events were strongest?

```text
Use marine-extremes to analyze outputs/events.parquet directly without rerunning detection.
Count heatwaves and cold spells separately by start year.
List the five strongest cold spells by peak intensity, with location, dates, duration and intensity.
Explain the sign of the intensity and give the unit of duration. If there are fewer than five, show them all.
```

One anomaly affecting ten grid cells can contribute ten event records. Duration is in days for daily input and months for monthly input. Cold spells have a signed peak anomaly (`int_max`). More negative values indicate stronger cold spells. For overlaps between heat and low oxygen, see the [compound analysis example](examples/analysis_workflow.py).

<a id="agent-setup"></a>

### Do I need the Skill or MCP?

You can use the prompts above with a chat assistant that writes commands. The optional **Skill** guides coding assistants through the workflow. **MCP** gives compatible clients five tools running in your Python environment.

- **Skill** — Copy [SKILL.md](skills/marine-extremes/SKILL.md) from this checkout to your assistant’s skills directory, for example `~/.codex/skills/marine-extremes/SKILL.md` or `~/.claude/skills/marine-extremes/SKILL.md`. Reload skills and ask the assistant to explain a marine-extremes configuration.
- **MCP** — Run `python -m pip install "marine-extremes[io,mcp]==0.2.2"`. If your client uses `mcpServers`, add this server entry to its existing configuration. Replace the example path with the output of `python -c "import sys; print(sys.executable)"` in your environment.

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
If the client can find `marine-extremes-mcp` on its path, use that as `command` and omit `args`. Use absolute paths accessible **on the MCP server**.

| Tool | When to use it |
| --- | --- |
| `inspect_dataset` | Check variables, units, dates and coordinates on request. If `recommended_freq` is `null`, read `notes` and confirm the sampling frequency. |
| `run_config` | Execute a YAML or JSON job. For review only, read the text directly. |
| `detect_extremes` | Run a short job with explicit arguments, including `event` and a new output path. `sample_limit` only limits returned examples. |
| `summarize_result` | Get totals or group by `year`, `season` or `all` using `by` and an optional `region`. |
| `query_events` | Filter by location or start date and rank by intensity. Use `limit=0` for the matched count alone. |

For example, pass these arguments to `query_events` for the five strongest cold spells across a complete set of Parquet shards. Keep all shards in place and match just one run.

```json
{"result_path": "outputs/events.shard_*_of_0002.parquet", "event_type": "low", "sort_by": "int_max", "descending": false, "limit": 5}
```

For long jobs run `marine-extremes-run config.yaml` in the background or through a scheduler to avoid MCP timeouts. See [sharding and cluster usage](docs/reference.md#standalone-and-hpc-cluster-sharding).

## What it does

`marine-extremes` finds **marine heatwaves and cold spells** in ocean temperature records using Python and Rust. Find out when a station warmed up, how long it stayed warm, or how often events occurred in each grid cell. The same detector works with salinity, pH, dissolved oxygen, pCO₂ and chlorophyll.

- **Rust parallel core (Rayon):** Releases the Python GIL (`py.detach()`), indexes active ocean rows in Rust without compaction copies, skips all-NaN land pixels automatically, applies Rayon single-pass in-place masking (`apply_mask_inplace`), accumulates tile summaries inline inside Rust, and defaults to compact `float32` input tiles (`working_dtype="auto"`) with internal `f64` accumulation, roughly halving memory use without losing precision. Under HPC schedulers or containers, the Rayon thread pool automatically caps to `$SLURM_CPUS_PER_TASK`, `$PBS_NP`, `$NCPUS`, or Linux CPU affinity unless `RAYON_NUM_THREADS` is set.
- **High and low events in one pass:** With `event="both"`, climatology is computed once and both tails are scanned together across temperature (MHW / MCS), salinity, `pCO2`, pH, and dissolved oxygen.
- **Regional detection.** `region` crops 1D axes and supports depth and longitude wraparound. Paired auxiliary latitude and longitude mask out-of-region cells while preserving the grid. `io_strategy="auto"` reads aligned chunks directly and can choose RAM pre-reading or temporary strips based on memory and disk space. Set `cache_dir` to retain decompressed input for repeated analyses.
- **Spatial sharding.** Run `marine-extremes-run config.yaml --shard auto` in each Slurm, PBS or MPI task, or specify a zero-based index such as `--shard 0/2`. Query a complete Parquet set with `mx.open_shards()`. Use `marine-extremes-merge` for single-file delivery or pre-initialize Zarr for concurrent region writes.
- **Single-file output, `clim_out`, compact Parquet, and O(1) summaries:** Passing `out=...` writes one target in `.nc`, `.mat` (HDF5 v7.3 without the 2 GB cap, either struct or `detectc` cell layout), `.zarr`, `.npz`, `.parquet` (`zstd` + `BYTE_STREAM_SPLIT` on float metrics, `262,144`-row coalesced row groups, optional `events_dtype="float32"`, plus cached footer summary metadata for instant `res.summary()`), `.feather`, or `.csv` (plus `out_format="csv_entries"` / `res.events.to_entries()` for chronological `YYYYMMDD-YYYYMMDD` and `5°N, 170°W` rows). Pass `clim_out="clim.nc"` (or `.zarr`) with optional `return_valid_count=True` to stream lightweight climatology + `n_valid` in the same pass alongside tabular outputs, and `progress=True` for stderr tile ETA (structured `result.metadata["timing_breakdown"]` including `prep_sec` is always recorded).
- **Fast point lookup and summary stats:** `.nc`, `.mat`, `.zarr`, `.npz`, and `.parquet` outputs store events sorted by grid cell alongside `int64` CSR `grid_offsets`, so `res.events.sel(...)` and `isel(...)` read one cell from disk in O(1) and `count_map()` needs no table scan.
- **Five baseline models:** `FixedBaseline` (including external `clim_data`), `DetrendedBaseline` (linear or quadratic OLS detrending, jointly deseasonalized by default via `deseasonalize=True`), `MovingBaseline` (sliding multi-year window with `clamp` or `shrink` edges, computing each distinct window once per pixel), `FixedThreshold`, and `ExternalClimatology`.
- **Percentile or standard-deviation thresholds across daily and monthly data:** Supports Gregorian and CMIP6 `cftime` calendars (`standard`, `proleptic_gregorian`, `noleap`/`365_day`, `360_day`, `all_leap`/`366_day`), `freq="monthly"` mode (Jacox et al., 2020), and `threshold_method="std"` (`mean ± k * std` via `std_high` / `std_low`) alongside `threshold_method="percentile"`.
- **Cross-tool compatibility presets:** Pass `compat="standard"`, `"m_mhw"`, `"m_mhw_python"`, `"oliver"`, or `"heatwaveR"` to match the quantile interpolation rule, threshold inequality, Feb 29 alignment, and variance `ddof` of your reference toolbox.
- **Missing-data and physical-bound safeguards:** Supports detection-only `max_pad_length` interpolation, `min_valid_fraction` / `min_valid_count` sample filtering (without NaN bleed during circular smoothing), `event="both"` threshold-overlap guards, `truncated_start`/`truncated_end` flags, and `lower_bound` handling (`flag`, `mask`, or `floor` with zero-division guards). All-NaN land pixels are skipped, and sea-ice or QC masking stays opt-in via `mx.build_mask(...)`.
- **Lazy masking helper:** `mx.build_mask(...)` builds zero-copy `LazyMask` (for plain file-backed NetCDF/Zarr without Dask) or Dask/NumPy `step`/`pixel` masks from boolean arrays, sea-ice/QC variables (`aux_min`/`aux_max`, `aux_inclusive`, no-data `aux_na_value`, forced-exclude `aux_exclude_value`), or value/range rules (`valid_range`/`exclude_value` applied in-memory on loaded tiles without reading primary data twice). Pass `align_time="date"` when SST and auxiliary masks differ in time dim name (`valid_time` vs `time`), time-of-day (`12:00` vs `00:00`), or `float32`/`float64` coordinate precision.
- **CF-aware variable matching:** Built-in CF metadata resolution (with optional `cf-xarray` support) infers non-`time` axes (`valid_time`, `time_counter`, `ocean_time`), skips `*_bnds`/`grid_mapping`/`ancillary_variables`, matches `standard_name` and marine aliases, and warns if units look Kelvin while `lower_bound` looks Celsius.
- **AI agent skill and MCP server:** Ships with an Agent Skill ([skills/marine-extremes/SKILL.md](skills/marine-extremes/SKILL.md)) and an optional local stdio MCP server (`marine-extremes-mcp`) providing `inspect_dataset`, `run_config`, `detect_extremes`, `query_events`, and `summarize_result`.

### From temperature anomalies to compound events

`return_diagnostics=True` keeps anomalies, standardized anomalies and validity flags at each step. It distinguishes threshold crossings from events that pass duration and gap rules. For large grids, write diagnostics to NetCDF or Zarr.

This example uses sea temperature `sst` and dissolved oxygen `oxygen` on identical grids and dates. A positive lag of two pairs a high-temperature event today with a low-oxygen event two steps later.

```python
import marine_extremes as mx

fit = mx.fit_seasonal(sst, period=("1991-01-01", "2020-12-31"))
hot = mx.detect(sst, baseline=mx.ExternalClimatology.from_dataset(fit),
                event="high", return_diagnostics=True)
low = mx.detect(oxygen, baseline=("1991-01-01", "2020-12-31"),
                event="low", return_diagnostics=True)
joint = mx.compound_events(hot, low, lag=2)
print(joint[["n_overlap", "n_joint_valid"]])
```

`hot.events.sel(lat=-42.5, lon=148.0)` supports spherical nearest-cell lookup on unstructured and curvilinear grids. For layered data include the depth coordinate, for example `depth=10`. With the plot extra, use `mx.plot_diagnostics(hot, y=10, x=20)` with dimension names and integer indices. See the [runnable example](examples/analysis_workflow.py) and [reference](docs/reference.md).

## Benchmarks and verification

![marine-extremes pure full-global 7-tool speed, peak memory, and scalability](https://raw.githubusercontent.com/Radianjayjay/marine-extremes/main/docs/figures/benchmark_perf_en.png)

![marine-extremes cross-tool numerical accuracy and event parity](https://raw.githubusercontent.com/Radianjayjay/marine-extremes/main/docs/figures/benchmark_accuracy_en.png)

These historical benchmarks used `marine-extremes 0.1.7`. All tools ran in isolated subprocesses on full, uncropped global NOAA OISST v2.1 SST (`1982-2025`, Dual Xeon Gold 6132, 28 cores, 220 GiB RAM). On the `1°` grid (`16,071 x 181 x 360`, `42,602` ocean cells plus `22,558` all-NaN land cells skipped in `0 ms`), a single-pass MHW+MCS run finishes in `28.94 s` (`3.66 GiB` in-RAM) or `46.99 s` (`1.44 GiB` `.parquet` streaming), compared with `227.86 s` (`16.18 GiB`) for two-pass `heatwave3` and `889.55 s` (`40.23 GiB`) for MATLAB `m_mhw1.0`. On the native `0.25°` global grid (`16,071 x 720 x 1440`, `691,150` ocean cells, `123,147,189` events), bounded streaming finishes in `18.0 min` at `5.13 GiB` PSS (`.parquet`) or `17.1 min` detect at `15.00 GiB` PSS (`.nc`), whereas `heatwave3` (`~267 GiB` reorder) and `m_mhw1.0` (`>620 GiB`) ask for more memory than the 220 GiB compute node has.

Across 635 Tasman Sea ocean cells with `compat` presets enabled, `marine-extremes` reproduces `100%` of events to within `~1e-14 °C` against MATLAB `m_mhw1.0`, `marineHeatWaves.py`, and `mhw-detect`. Against `heatwave3` and `xmhw`, climatologies match to `0.0 °C` on 290-300 days of the year, with `<= 0.008 °C` differences limited to the `±15`-day smoothing boundary around Jan 1 and Feb 29. Detailed workload breakdowns, feature tables, and methods sit on the [overview page benchmark section](https://radianjayjay.github.io/marine-extremes/docs/marine_extremes_overview.html#bench); run `python benchmarks/bench_oisst_global.py <your_oisst_file.nc>` to time your own hardware.

**0.2.0 pre-release check.** All 7,554,464 events, grid indexes and climatology on global 1° OISST matched 0.1.18. With eight threads, a 4 GB budget, input and strips on tmpfs and output on local disk, temporary runs averaged 26.76 s for 0.1.18 and 25.68 s for the development build (two runs each). Building a persistent cache took 25.25 s end to end. A second process reused it in 20.05 s (one run each). Shared storage performance depends on load.

At 0.25°, direct reads of two existing Parquet shards matched all 123,147,177 events from 0.1.18 column by column. Rounding during threshold smoothing changed borderline days, accounting for the net difference of 12 events from 0.1.7 above.

A separate 0.25° detection check covered seven cells (four ocean, three all missing) over all 16,071 days. All 29 columns of the 687 events and both thresholds matched 0.1.18. This rerun covered the seven sampled cells only.

## Inputs, parameters, and outputs

`mx.detect()`, `mx.compute_climatology()`, and `mx.open_spool()` accept NetCDF files, multi-file globs, Zarr stores, `xarray` objects, `pandas.Series`, and `numpy.ndarray` across Gregorian and CMIP6 `cftime` calendars. They support five baseline models (`FixedBaseline`, `DetrendedBaseline`, `MovingBaseline`, `FixedThreshold`, `ExternalClimatology`), percentile or standard-deviation thresholds (`threshold_method="percentile" | "std"`), 1D `region` cropping with alias matching and longitude wraparound, five cross-tool `compat` presets, opt-in lazy masking via `mx.build_mask(...)` (with optional `align_time="date"`), single-pass `clim_out` + `return_valid_count`, `events_dtype`, single-target output across `.nc`, `.mat` (v7.3 / `detectc`), `.zarr`, `.npz`, `.parquet`, `.feather`, `.csv`, and `csv_entries`, plus native HPC spatial sharding (`marine-extremes-run --shard auto`, `marine-extremes-merge`, and Zarr `--init-zarr --shards N` / `--zarr-region`).

Full tables and schema definitions live in [docs/reference.md](docs/reference.md):

- [Supported inputs and time coordinates](docs/reference.md#supported-inputs)
- [Detection parameters and `mx.build_mask`](docs/reference.md#detection-parameters)
- [Baselines](docs/reference.md#baselines) and [cross-tool compatibility profiles](docs/reference.md#cross-tool-compatibility-profiles)
- [Output formats, gridded variables, and event catalog columns](docs/reference.md#output-formats)
- [Standalone and HPC cluster sharding](docs/reference.md#standalone-and-hpc-cluster-sharding) (Slurm, PBS, `marine-extremes-merge`, and Zarr concurrent region writes)

You can also open those exact tables inside the [config builder](https://radianjayjay.github.io/marine-extremes/docs/config-builder.html?ref=params) reference modal (with section tabs, full-text search, and field jump links) or edit the commented [config.yaml](config.yaml) template.

### Reuse input and query shards directly

Assume `sst.nc` has a variable `sst` with dimensions `time, lat, lon`. Use one full-grid cache for two spatial shards. Subsequent runs can reuse that cache.

```python
import marine_extremes as mx

with mx.open_spool("sst.nc", var="sst", cache_dir="cache") as sp:
    print(sp.cache_hit)
    for i in range(2):
        with mx.detect(sp, event="both", shard=(i, 2), out="events.parquet") as result:
            print(result.metadata["io_reason"])

events = mx.open_shards("events.shard_*_of_0002.parquet")
print(events.summary())
print(events.aggregate("year", min_duration=7))
print(events.isel(lat=0, lon=0))
```

YAML and MCP runs with `cache_dir` cache each shard separately. Select `auto` or `transpose_spool` and omit `spool_dir`. Check `io_reason` in the detection metadata and `cache_hit` when using persistent storage. Only clear caches after all readers finish. Keep source shards for direct queries.

Use `events.iter_filtered(min_duration=7)` to stream matches. `events.aggregate("season")` groups events by start season and separates high and low extremes. For Zarr region writes, choose a fresh output stem and use the same configuration for initialization and every worker. New shards validate inputs, masks and science settings. Rebuild older caches.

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
│   ├── py_plans.rs                   # PyO3 bindings for fixed, moving and curve plans
│   ├── py_plans/                     # Shared parallel executor and event packing
│   ├── array_ops.rs                  # Active-row indexing and blocked transpose
│   ├── mask.rs                       # In-place masks and auxiliary checks
│   ├── spool_io.rs                   # Background double-buffered SpoolWriter (posix_fadvise) & fused read_spool_strip_into
│   ├── baseline/                     # OLS detrending, WindowPlan, MovingSchedule & circular smoothing modules
│   ├── compat.rs                     # Compatibility enums & kernel options
│   ├── quantile.rs                   # Type-7 & Type-5 (Hazen) quantiles
│   └── detect.rs                     # Padding, threshold scan, transitive gap merge, metrics & categories
├── python/marine_extremes/           # Python orchestration & persistence modules
│   ├── __init__.py                   # Public exports (detect, compute_climatology, open_spool, open_shards, merge_shards, init_zarr_output, build_mask, open, baselines)
│   ├── analysis.py                  # Harmonic baselines, compound events and diagnostic plots
│   ├── api.py                        # Public entry points (detect, compute_climatology, open_spool)
│   ├── execution.py                  # I/O strategy, output setup and tile loop
│   ├── baselines.py                  # Baseline specifications & PreparedBaseline adapters
│   ├── calendar.py                   # Unified Gregorian/cftime encoding, period slicing & date/CF-time codecs
│   ├── catalog.py                    # Canonical EventSchema, EventStore seam & CSR grid-indexed EventCatalog
│   ├── cf.py                         # Built-in lightweight CF resolver & optional cf-xarray support
│   ├── compat.py                     # Cross-tool compatibility presets
│   ├── config.py                     # YAML/JSON config loader & marine-extremes-run CLI (--shard, --init-zarr, --zarr-region)
│   ├── geography.py                 # Paired geographic coordinates and spherical queries
│   ├── io/                           # Single-file persistence subpackage (OutputSpec, ResultSink, ClimSideWriter & format adapters)
│   ├── masking.py                    # Explicit lazy boolean mask builder (build_mask, align_time="date") & input mask normalization
│   ├── mcp_server.py                 # Optional stdio MCP server (5 tools for AI clients)
│   ├── parameters.py                 # Effective science parameters and experiment metadata
│   ├── result.py                     # DetectResult container (save, to_mat, open, to_dataset)
│   ├── runtime.py                    # Scheduler/cgroup memory budget, Rayon CPU quota capping, mount probing & local scratch selection
│   ├── sharding/                     # Partitioning, validation, direct catalogs, merge CLI and Zarr regions
│   ├── spool.py                      # Temporary and persistent strips, reusable SpoolHandle
│   ├── spool_cache.py                # Input fingerprints and cache manifest validation
│   └── streaming.py                  # Multi-file glob reader, singleton squeeze, region slicing & memory tiling
├── skills/marine-extremes/SKILL.md   # Agent Skill guide for Claude Code / Codex / Cursor / etc.
├── tests/                            # Domain-organized test suite (detect, baselines, calendars, masking, I/O, sharding, spool, CF, MCP, stress)
├── examples/
│   ├── analysis_workflow.py         # Temperature and dissolved oxygen example
│   └── quickstart.py                 # Standalone runnable quickstart
├── benchmarks/
│   ├── bench_moving.py               # Single- and double-tail timing and event checks across window sizes
│   ├── bench_oisst_shards.py         # OISST single-run, two-shard and cross-version parity
│   ├── bench_oisst_global.py         # Reproduces the marine-extremes full-global OISST benchmark rows
│   └── bench_global_scale.py         # Synthetic global-scale throughput benchmark
├── docs/
│   ├── figures/                      # Bilingual README speed & accuracy figures
│   ├── marine_extremes_overview.html # Self-contained illustrated overview with recorded benchmarks (offline)
│   ├── config-builder.html           # Static bilingual config.yaml generator (offline)
│   ├── reference.md                  # Full input, parameter, baseline, compat & output reference (EN)
│   └── reference.zh-CN.md            # Full input, parameter, baseline, compat & output reference (ZH)
└── .github/workflows/                # Multi-Python CI & cross-platform PyPI release workflows
```

## Scope

`marine-extremes` runs point-wise 1D-4D extreme event detection and writes individual files or spatial shards. All-NaN land pixels are skipped automatically, and finite ocean cells stay untouched unless you build a sea-ice, QC, or region mask with `mx.build_mask(...)` and pass it via `mask=`. Spatial connected-component tracking across 3D/4D volumes, vertical ocean heat content integration, and vertical subtype classification are outside what this package does.

## Development and testing

Run `pytest -q tests/test_stability.py` for the cross-path checks. Five baselines run on daily Gregorian, no-leap and 360-day data and on monthly Gregorian data. Each case compares masked tile reads with preloading, a saved grid and two Parquet shards from a fresh and a reused cache. A separate interval algorithm checks strict and inclusive thresholds, event dates, durations and gaps on reproducible random inputs.

For release verification, run the full suite and the OISST comparison below against an isolated reference build. Check every event column, grid offset and climatology field. Investigate any difference before accepting a changed reference. Record the build hash, source grid, time span and whether each run used the full grid or a sample.

```bash
# Rust unit tests
cargo test --lib

# Build release extension and install optional dependencies
maturin develop --release --extras io,mcp,dev

# Full Python test suite (includes MATLAB R2025b checks when installed)
pytest -v

# Synthetic scale benchmark
python benchmarks/bench_global_scale.py

# Save a reference with the old build, then switch builds on the same host.
# A changed event digest or a median slowdown over 5% fails the comparison.
RAYON_NUM_THREADS=4 python benchmarks/bench_moving.py > baseline.json
RAYON_NUM_THREADS=4 python benchmarks/bench_moving.py --compare baseline.json

# Use a fresh directory. Optionally pass --reference OLD_RUN_DIR to verify for a cross-version check.
for mode in single part0 part1 direct verify zinit z0 z1 zverify; do
    python benchmarks/bench_oisst_shards.py "$mode" OISST_1982_2025_r360x180.nc oisst-check --cache-dir oisst-cache || break
done

# Reproduce the full-global OISST benchmark rows (needs the ~8 GB OISST file)
python benchmarks/bench_oisst_global.py OISST_1982_2025_r360x180.nc
```

## Issues

Different extreme-event tools disagree in tiny ways because they pick slightly different defaults: Hazen Type-5 vs. Type-7 quantiles, `>=` vs. `>` threshold checks, Feb 29 leap-day placement, `ddof=0` vs. `1` variance, and year-boundary window wrapping. That covers MATLAB `m_mhw1.0`, Python `marineHeatWaves` / `xmhw`, R `heatwaveR`, and C++ `heatwave3`. Pass `compat="m_mhw"`, `"oliver"`, `"heatwaveR"`, or `"standard"` to match the implementation your project expects (see [Cross-tool compatibility profiles](docs/reference.md#cross-tool-compatibility-profiles) and [Benchmarks and verification](#benchmarks-and-verification)).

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

> Ren, J. (2026). *marine-extremes: Rust-accelerated detection of marine heatwaves, marine cold spells, and marine extremes* (Version 0.2.2) [Computer software]. Zenodo. https://doi.org/10.5281/zenodo.24579203

```bibtex
@software{marine_extremes,
  author    = {Ren, Jie},
  title     = {marine-extremes: Rust-accelerated detection of marine heatwaves, marine cold spells, and marine extremes},
  version   = {0.2.2},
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
