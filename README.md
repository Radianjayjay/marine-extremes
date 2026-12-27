<h1 align="center">
  <img src="https://raw.githubusercontent.com/Radianjayjay/marine-extremes/main/docs/figures/marine-extremes.png" width="96" height="96" alt=""><br>
  marine-extremes
</h1>

<p align="center">Detect marine heatwaves and cold spells in one Python call, from stations to global grids.</p>

<p align="center">
  <a href="https://radianjayjay.github.io/marine-extremes/"><img src="https://raw.githubusercontent.com/Radianjayjay/marine-extremes/main/docs/figures/overview-en.svg" alt="Portal & Interactive Demo" width="136" height="40"></a>
  &nbsp;
  <a href="https://radianjayjay.github.io/marine-extremes/docs/config-builder.html"><img src="https://raw.githubusercontent.com/Radianjayjay/marine-extremes/main/docs/figures/builder-en.svg" alt="Config Builder" width="136" height="40"></a>
</p>

<p align="center">
  <a href="https://pypi.org/project/marine-extremes/"><img src="https://img.shields.io/pypi/v/marine-extremes.svg" alt="PyPI"></a>
  <a href="https://github.com/Radianjayjay/marine-extremes/actions/workflows/ci.yml"><img src="https://github.com/Radianjayjay/marine-extremes/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <a href="https://doi.org/10.5281/zenodo.24579203"><img src="https://zenodo.org/badge/DOI/10.5281/zenodo.24579203.svg" alt="DOI"></a>
</p>

<p align="center">
  <a href="https://radianjayjay.github.io/marine-extremes/#workbench">Live demo</a> ·
  <a href="https://github.com/Radianjayjay/marine-extremes/blob/main/docs/reference.md">API docs</a> ·
  <a href="#quick-start">Quick start</a> ·
  <a href="https://github.com/Radianjayjay/marine-extremes/blob/main/README.zh-CN.md">简体中文</a>
</p>

<p align="center">
  <a href="https://radianjayjay.github.io/marine-extremes/#workbench">
    <img src="https://raw.githubusercontent.com/Radianjayjay/marine-extremes/main/docs/figures/hero-overview-en.png" alt="marine-extremes: single-cell detection curve and global 1-degree OISST 2024 heatwave map" width="100%">
  </a>
</p>

<a id="benchmarks-and-verification"></a>

## Global OISST benchmarks

**44 years of daily ocean temperatures in 44.97 seconds, with 1.74 GiB peak memory.** Using 8 threads, version 0.2.3 detected **7,554,464** heatwaves and cold spells across the 1° global grid. Time is the median of three runs including input, detection and output.

On the **0.25° global grid**, version 0.1.7 streamed **123,147,189** events to Parquet in **18.0 minutes** with **5.13 GiB** peak memory.

![On the same server, marine-extremes 0.1.7, heatwave3 and MATLAB m_mhw took 46.99, 227.86 and 889.55 seconds, with peak PSS of 1.44, 16.18 and 40.23 GiB respectively](https://raw.githubusercontent.com/Radianjayjay/marine-extremes/main/docs/figures/performance-en.svg)

The chart compares three workflows on the same server. `marine-extremes` detected both tails in one pass and wrote Parquet. The other tools ran high and low detection separately. Output formats and event definitions vary by tool.

<details>
<summary>All three runs, seven-tool comparison, accuracy checks and reproduction command</summary>

**Local runs with 0.2.3** · Intel Core i9-10920X, 8 Rayon threads, `memory_limit="4GB"`. The input was NOAA OISST v2.1 for 1982–2025 with a fixed 1982–2011 baseline. Each run built temporary input strips and wrote Parquet events plus NetCDF climatology with valid counts. Daily intensity and category grids were disabled.

| Run | Elapsed time | Input preparation | Peak RSS |
|---|---:|---:|---:|
| 1 | 66.25 s | 46.79 s | 1.74 GiB |
| 2 | 33.43 s | 13.56 s | 1.72 GiB |
| 3 | 44.97 s | 25.45 s | 1.72 GiB |

Each run returned 7,554,464 events. Event columns, grid offsets, climatology and thresholds matched the archived 0.2.1 output. The OS file cache was left intact between runs. Storage speed and cache state affect elapsed time.

From the repository root, supply a 1° file with `sst` and a singleton `zlev` axis. Use a fresh output directory for each run.

```bash
RAYON_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1 python benchmarks/bench_oisst_shards.py single OISST_1982_2025_r360x180.nc results-1deg --memory 4GB
```

**Historical comparison** · Version 0.1.7, dual Intel Xeon Gold 6132, 28 physical cores, 220 GiB RAM. Each tool ran in an isolated process. Peak proportional set size (PSS) divides shared memory among processes. The 0.25° Parquet run used the same server with a 16 GB tiling budget.

![Seven tools compared on runtime, memory and scaling](https://raw.githubusercontent.com/Radianjayjay/marine-extremes/main/docs/figures/benchmark_perf_en.png)

**Accuracy check** · With `compat="m_mhw"`, all 70,852 events across 619 Tasman Sea ocean cells matched MATLAB `detectc.m`. The largest climatology difference was 2.1 × 10⁻¹⁴ °C.

![Climatology differences and event agreement across tools](https://raw.githubusercontent.com/Radianjayjay/marine-extremes/main/docs/figures/benchmark_accuracy_en.png)

[Single-run result for 0.2.1 and historical comparisons](https://radianjayjay.github.io/marine-extremes/#bench)

</details>

<a id="demo"></a>

## Quick start

| I want to… | Start here |
|---|---|
| Explore real sea temperatures without installing anything | [Compare sites, baselines and thresholds](https://radianjayjay.github.io/marine-extremes/#workbench) |
| Analyze my file with minimal code | [Build a config](https://radianjayjay.github.io/marine-extremes/docs/config-builder.html) · [Run YAML](#run-yaml) |
| Check my Python installation | [Try 13 days of simulated SST](#python-example) |
| Get help from an AI assistant | [Copy a prompt](#ai-assistants) |
| Process a global grid or submit cluster jobs | [Moving baselines, compound events and Slurm](#advanced-examples) |

**Recent changes** · `1.0.0rc1` hardens scientific behavior (cyclic longitude, Feb 29 calendars, unit/validation checks, detrend replay), adds data-safety and verified resume (`.mx_shards/` markers, atomic paired rollback, provenance), `mx.plan()` / `--dry-run [--json]`, and reproducible `--locked` builds. Read the [Migration Guide](docs/reference.md#v02x--v100-migration--compatibility-guide) and [Changelog](https://github.com/Radianjayjay/marine-extremes/blob/main/CHANGELOG.md) before upgrading from v0.2.x. [Benchmarks](benchmarks/README.md)

<a id="install"></a>

### Python example

Install once for both the Python examples and the YAML command line. Requires Python 3.11 or later.

```bash
python -m pip install -U "marine-extremes[io]"
```

This installs the latest published release once `1.0.0` is available on PyPI. For the `1.0.0rc1` release candidate (not yet published on PyPI), install the local wheel or editable source instead:

```bash
# Local wheel (built for this checkout/release candidate)
python -m pip install "dist/marine_extremes-1.0.0rc1-"*.whl
# Or editable source (Rust toolchain + maturin required)
maturin develop --release --extras io
```

No data download needed. These fixed thresholds are illustrative values for this simulated record.

```python
import pandas as pd
import marine_extremes as mx

sst = pd.Series(
    [20.0] + [24.0] * 5 + [20.0] + [16.0] * 5 + [20.0],
    index=pd.date_range("2001-01-01", periods=13),
)
rule = mx.FixedThreshold(threshold_high=23, threshold_low=17, climatology=20)
with mx.detect(sst, event="both", baseline=rule) as res:
    print(res.events.to_pandas()[["event_type", "date_start", "date_end", "duration"]])
```

Expected output. The heatwave (`high`) and cold spell (`low`) each last five days, counting both endpoints.

```text
  event_type date_start   date_end  duration
0       high 2001-01-02 2001-01-06         5
1        low 2001-01-08 2001-01-12         5
```

### Run YAML

In the [config builder](https://radianjayjay.github.io/marine-extremes/docs/config-builder.html), choose a dataset preset. Check the variable, units, frequency and baseline period. Enter the input path and a fresh output path, then download `config.yaml`. On a machine with the package installed and access to the data, run

```bash
marine-extremes-run config.yaml
```

Relative paths start from the directory where you run the command. The builder works locally in your browser. The CLI runs the detection. [Commented YAML template](https://github.com/Radianjayjay/marine-extremes/blob/main/config.yaml)

<a id="prompts"></a>
<a id="use-with-ai-agents-skill-and-mcp"></a>

### AI assistants

Copy one prompt into Claude Code, Codex or Cursor. Replace `/data/sst.nc` with your file path when using real data.

**Try it without data**

```text
Help me install marine-extremes. Simulate 13 days of temperatures with one
heatwave and one cold spell. Plot the temperatures and thresholds, then explain
the dates, durations and intensities. Skip real data downloads.
```

**Inspect a NetCDF file**

```text
Help me analyze /data/sst.nc with marine-extremes. First read only the metadata.
Check variables, units, calendar, date range and grid dimensions. Suggest a
baseline and wait for my approval. Then test a small ocean region, write a new
file and show me how to check the events. Ask before running the full grid.
```

**Plan a server run**

```text
Plan a global marine-extremes run for /data/sst.nc. Check available CPU, RAM,
storage and the scheduler. Estimate resource needs, suggest caching and sharding
options, and draft config.yaml. Explain how to test and verify the shards.
Wait for approval before submitting jobs.
```

<a id="agent-setup"></a>

<details>
<summary>Optional setup · Agent Skill, SSH workflow and local MCP server</summary>

With Node.js installed, add the global Skill to give your assistant the data and configuration guide.

```bash
npx skills add Radianjayjay/marine-extremes --skill marine-extremes --global
```

For MCP, install the server in the same Python environment and add the entry below to your client configuration.

```bash
python -m pip install "marine-extremes[io,mcp]"
```

```json
{ "mcpServers": { "marine-extremes": { "command": "marine-extremes-mcp" } } }
```

[Skill and SSH guide](https://github.com/Radianjayjay/marine-extremes/blob/main/skills/marine-extremes/SKILL.md) · [MCP reference](https://github.com/Radianjayjay/marine-extremes/blob/main/docs/reference.md#mcp-inspection-and-execution)

</details>

## Choosing a baseline

How many heatwave days occurred at 20°N, 115°E in the South China Sea in 2024? At P90 the answer is **161 days** with the 1982–2011 fixed baseline, **56** with a 31-year moving baseline and **12** after detrending. [Compare these baselines in the demo](https://radianjayjay.github.io/marine-extremes/#workbench)

| Research question | Suggested baseline |
|---|---|
| How have extremes changed relative to one historical period? | `FixedBaseline` |
| Which events stand out relative to the climate of their time? | `MovingBaseline` |
| Which anomalies remain after removing a long-term trend? | `DetrendedBaseline` |
| When does temperature or oxygen cross an ecological limit? | `FixedThreshold` |
| How do I reuse existing climatology and threshold files? | `ExternalClimatology` |

[Baseline parameters](https://github.com/Radianjayjay/marine-extremes/blob/main/docs/reference.md#baselines) · [Compatibility profiles](https://github.com/Radianjayjay/marine-extremes/blob/main/docs/reference.md#cross-tool-compatibility-profiles)

## Advanced examples

<details>
<summary>Global OISST · 31-year moving baseline and single-cell lookup</summary>

Supply the 1° OISST file at the path below. Check that `sst` is in °C, `zlev` has length one, and the output directory is writable with both filenames available.

```python
from pathlib import Path
import marine_extremes as mx

Path("outputs").mkdir(exist_ok=True)

with mx.detect(
    "data/OISST_1982_2025_r360x180.nc",
    var="sst",
    squeeze_singleton="zlev",
    event="both",
    baseline=mx.MovingBaseline(window_years=31, center=True, boundary="clamp"),
    lower_bound=-1.8,
    bound_policy="flag",
    working_dtype="auto",
    clim_dtype="float32",
    events_dtype="float32",
    memory_limit="8GB",
    progress=True,
    out="outputs/oisst_mhw.parquet",
    clim_out="outputs/oisst_clim.nc",
) as res:
    print(res.summary())
    print(res.events.sel(lat=-42.0, lon=150.0).head())
    print(res.events.count_map().shape)
```

</details>

<details>
<summary>Compound events · Do heat and low oxygen coincide? No files needed</summary>

Both daily series share a time axis. Temperature exceeds 29 °C on January 4–8 and dissolved oxygen drops below 2 mg/L on January 6–10. For real data, time and spatial coordinates must match exactly.

```python
import marine_extremes as mx
import pandas as pd
import xarray as xr

time = pd.date_range("2001-01-01", periods=15)
sst = xr.DataArray([26] * 3 + [31] * 5 + [26] * 7, coords={"time": time})
oxygen = xr.DataArray([6] * 5 + [1] * 5 + [6] * 5, coords={"time": time})

hot = mx.FixedThreshold(threshold_high=29, climatology=26)
hypoxic = mx.FixedThreshold(threshold_low=2, climatology=6)
with (
    mx.detect(sst, event="high", baseline=hot, return_diagnostics=True) as heat,
    mx.detect(oxygen, event="low", baseline=hypoxic, return_diagnostics=True) as low,
):
    for lag in (0, 2):
        joint = mx.compound_events(heat, low, lag=lag)
        print(lag, joint.n_overlap.item())
```

The output is `0 3` and `2 5`. Three days overlap on the same date. Pair each temperature observation with oxygen two days later and all five days match.

</details>

<details>
<summary>Slurm · Submit 16 spatial shards and merge the results</summary>

Set `out: outputs/oisst.parquet` in `config.yaml`, then submit the array.

```bash
sbatch --array=0-15 --wrap="marine-extremes-run config.yaml --shard auto"
```

After all 16 tasks succeed, run the merge once.

```bash
marine-extremes-merge "outputs/oisst.shard_*_of_0016.parquet" -o outputs/oisst.parquet
```

</details>

## Core capabilities

`marine-extremes` uses Rust and Rayon to process scalar records such as SST, salinity, pCO₂, pH and dissolved oxygen. With `event="both"`, high and low detection share a single climatology.

- **Time and thresholds** · Daily or monthly data, percentiles or mean ± k·σ, including `360_day` and `noleap` calendars.
- **Masks and compound events** · Apply sea ice and QC masks with `mx.build_mask`. Enable `return_diagnostics=True` to study overlap and lags.
- **Compatibility** · `standard`, `m_mhw`, `m_mhw_python`, `oliver` and `heatwaveR` profiles control quantiles, comparisons and leap days.
- **Storage and queries** · NetCDF, Zarr, MAT, NPZ, Parquet, Feather and CSV. Query Parquet shards directly with `mx.open_shards()` before merging.

**Documentation**: [Official Portal](https://radianjayjay.github.io/marine-extremes/) · [Config Builder](https://radianjayjay.github.io/marine-extremes/docs/config-builder.html) · [Full Reference](https://github.com/Radianjayjay/marine-extremes/blob/main/docs/reference.md) · [Example YAML](https://github.com/Radianjayjay/marine-extremes/blob/main/config.yaml) · [Changelog](https://github.com/Radianjayjay/marine-extremes/blob/main/CHANGELOG.md) · [Issues](https://github.com/Radianjayjay/marine-extremes/issues) · [Contributing](https://github.com/Radianjayjay/marine-extremes/blob/main/CONTRIBUTING.md)

---

## Citation

If you use `marine-extremes` in research or operational workflows, please cite it alongside the underlying methodology papers (e.g., Hobday et al., 2016, 2018; Jacox et al., 2020; Schlegel et al., 2021):

> Ren, J. (2026). *marine-extremes: Rust-accelerated detection of marine heatwaves, marine cold spells, and marine extremes* (Version 1.0.0rc1) [Computer software]. [Zenodo](https://doi.org/10.5281/zenodo.24579203)

```bibtex
@software{marine_extremes,
  author    = {Ren, Jie},
  title     = {marine-extremes: Rust-accelerated detection of marine heatwaves, marine cold spells, and marine extremes},
  version   = {1.0.0rc1},
  year      = {2026},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.24579203},
  url       = {https://github.com/Radianjayjay/marine-extremes}
}
```

<details>
<summary>Key methodology references &amp; author</summary>

- Hobday et al. (2016), *Prog. Oceanogr.*, 141, 227–238 · Hobday et al. (2018), *Oceanography*, 31(2), 162–173.
- Schlegel et al. (2017), *Prog. Oceanogr.*, 151, 189–205 · Schlegel & Smit (2018), *JOSS*, 3(27), 821 · Schlegel et al. (2021), *Prog. Oceanogr.*, 198, 102684.
- Oliver et al. (2018), *Prog. Oceanogr.*, 161, 116–130 · Zhao & Marin (2019), *JOSS*, 4(33), 1124 · Jacox et al. (2020), *Nature*, 584, 82–86 · Reynolds et al. (2007), *J. Clim.*, 20(22), 5473–5496.
- **Author**: Jie Ren, South China Sea Institute of Oceanology, CAS / UCAS (`renjie22@mails.ucas.ac.cn` · [ORCID](https://orcid.org/0009-0000-2806-6771) · [ResearchGate](https://www.researchgate.net/profile/Jie-Ren-126)).

</details>

<p align="center">
  <a href="https://github.com/Radianjayjay/marine-extremes">
    <img src="https://raw.githubusercontent.com/Radianjayjay/marine-extremes/main/docs/figures/star-wave-en.svg" width="560" alt="Star marine-extremes on GitHub">
  </a>
</p>

## License

This source tree uses the [MIT + NO CLAUDE License (MITNC-1.0)](https://github.com/Radianjayjay/marine-extremes/blob/main/LICENSE). Section 2 excludes Anthropic and related parties. Independent users may choose their own tools for their own non-Anthropic purposes.

Release [v0.2.3](https://github.com/Radianjayjay/marine-extremes/blob/v0.2.3/LICENSE) remains available under MIT.

<details>
<summary>Agent Guide · Compact operational contract for coding &amp; research agents</summary>

1. **Inspect before detecting**: Read NetCDF/Zarr metadata first (variable name, units, calendar, date coverage, singleton dims such as `zlev=1`) before choosing a baseline or writing output.
2. **Prevent silent errors**: Warn if Kelvin data is paired with Celsius `lower_bound=-1.8`; pass `align_time="date"` if auxiliary masks have time-of-day offsets; keep `min_duration=5` for daily and `min_duration=1` for `freq="monthly"`.
3. **Trial first on large grids**: Test a small `region` box under `outputs/` before running global grids; use `working_dtype="auto"`, `out="*.parquet"` (with optional `clim_out="*.nc"`), `cache_dir` for repeated baselines, and `--shard auto` on Slurm/PBS.
4. **Canonical full skill**: Read [`skills/marine-extremes/SKILL.md`](https://raw.githubusercontent.com/Radianjayjay/marine-extremes/main/skills/marine-extremes/SKILL.md) for the complete parameter, MCP, and HPC workflow.

</details>
