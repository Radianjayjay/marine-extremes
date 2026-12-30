<h1 align="center">
  <img src="https://raw.githubusercontent.com/Radianjayjay/marine-extremes/main/docs/figures/marine-extremes.png" width="96" height="96" alt=""><br>
  marine-extremes
</h1>

<p align="center">Detect high and low extremes in ocean temperature, salinity, dissolved oxygen, pH, pCO₂ and chlorophyll. Analyze a time series at a single point or data on a global grid.</p>

<p align="center">
  <a href="https://radianjayjay.github.io/marine-extremes/"><img src="https://raw.githubusercontent.com/Radianjayjay/marine-extremes/main/docs/figures/overview-en.svg" alt="Project overview" width="136" height="40"></a>
  &nbsp;
  <a href="https://radianjayjay.github.io/marine-extremes/docs/config-builder.html"><img src="https://raw.githubusercontent.com/Radianjayjay/marine-extremes/main/docs/figures/builder-en.svg" alt="Config Builder" width="136" height="40"></a>
</p>

<p align="center">
  <a href="https://pypi.org/project/marine-extremes/"><img src="https://img.shields.io/badge/PyPI-marine--extremes-3775A9" alt="PyPI"></a>
  <a href="https://github.com/Radianjayjay/marine-extremes/actions/workflows/ci.yml"><img src="https://github.com/Radianjayjay/marine-extremes/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <a href="https://doi.org/10.5281/zenodo.24579203"><img src="https://zenodo.org/badge/DOI/10.5281/zenodo.24579203.svg" alt="DOI"></a>
</p>

<p align="center">
  <a href="https://github.com/Radianjayjay/marine-extremes/blob/main/docs/reference.md">API docs</a> ·
  <a href="https://github.com/Radianjayjay/marine-extremes/blob/main/docs/data-types.md">Data types</a> ·
  <a href="#quick-start">Quick start</a> ·
  <a href="#prompts">AI prompts</a> ·
  <a href="https://github.com/Radianjayjay/marine-extremes/blob/main/README.zh-CN.md">简体中文</a>
</p>

<a id="benchmarks-and-verification"></a>

## Global OISST benchmarks

Running on eight physical cores with single-precision input buffers (the default, `working_dtype="float32"`), marine-extremes detected **4,344,043 heatwaves in 13.49 seconds** using **5.07 GiB** peak PSS. With optional double precision (`working_dtype="float64"`), it detected **4,344,899 heatwaves in 14.93 seconds** (8.88 GiB peak PSS). Both runs used `compat="m_mhw"`, preloaded 44 years of daily global 1° OISST data and kept the results in memory.

The global float64 count matched MATLAB `m_mhw detectc_cpu`. Of the 4,344,899 events, 4,344,897 matched by grid cell and both dates. One start date and one end date differed by a day. In a separate 500-cell sample with predecoded float32 data, 100% of events matched.

<picture>
  <source media="(max-width: 680px)" srcset="https://raw.githubusercontent.com/Radianjayjay/marine-extremes/main/docs/figures/oisst-en-mobile.svg">
  <img src="https://raw.githubusercontent.com/Radianjayjay/marine-extremes/main/docs/figures/oisst-en.svg" alt="marine-extremes, single (default) vs double precision. Wall time 13.49 vs 14.93 s, peak PSS 5.07 vs 8.88 GiB, heatwaves 4,344,043 vs 4,344,899." width="100%">
</picture>

[Methods, 6 precision runs and 48 archived runs](https://github.com/Radianjayjay/marine-extremes/blob/main/benchmarks/oisst-8core/README.md)

## Core capabilities

`marine-extremes` uses Rust and Rayon to process scalar records such as SST, salinity, pCO₂, pH and dissolved oxygen. With `event="both"`, the detector uses the same climatology for high and low events.

- **Time and thresholds** · Use percentiles or the mean ± k·σ as thresholds for daily or monthly data. Supported calendars include `360_day` and `noleap`.
- **Masks and compound events** · Apply sea ice and QC masks with `mx.build_mask`. Enable `return_diagnostics=True` to study overlap and lags.
- **Compatibility** · `standard`, `m_mhw`, `m_mhw_python`, `oliver` and `heatwaveR` profiles control quantiles, comparisons and leap days.
- **Storage and queries** · NetCDF, Zarr, MAT, NPZ, Parquet, Feather and CSV. Query Parquet shards directly with `mx.open_shards()` without merging them first.

<a id="demo"></a>

## Quick start

<table width="100%" align="center">
  <thead>
    <tr><th width="500" align="center">Task</th><th width="500" align="center">Start here</th></tr>
  </thead>
  <tbody>
    <tr><td align="center">Analyze my own data</td><td align="center"><a href="https://radianjayjay.github.io/marine-extremes/docs/config-builder.html">Create a configuration</a> → <a href="#run-yaml">Run detection</a></td></tr>
    <tr><td align="center">Get help from an AI assistant</td><td align="center"><a href="#ai-assistants">Copy a prompt</a></td></tr>
    <tr><td align="center">Try Python with sample data</td><td align="center"><a href="#python-example">Try 13 days of simulated SST</a></td></tr>
    <tr><td align="center">Process a global grid or submit cluster jobs</td><td align="center"><a href="#advanced-examples">Moving baselines, compound events and Slurm</a></td></tr>
  </tbody>
</table>

[Choose a baseline](#choosing-a-baseline) · [Citation](#citation)

<a id="prompts"></a>
<a id="use-with-ai-agents-skill-and-mcp"></a>

### AI assistants

**For your first run**, send the prompt below to your AI assistant. It will send you a link to the Config Builder and guide you through the form. If you already have a configuration, send the generated prompt or `config.yaml` instead.

```text
marine-extremes · https://github.com/Radianjayjay/marine-extremes
Python package: marine-extremes
Install if needed: python -m pip install "marine-extremes[io]"
Python import: import marine_extremes as mx
CLI: marine-extremes-run

Help me analyze ocean extremes with marine-extremes.

Send a clickable link to docs/config-builder.html if a local checkout is available.
Otherwise, send this link to the Config Builder
https://radianjayjay.github.io/marine-extremes/docs/config-builder.html

Guide me through the input path, variable, output path and baseline period.
Ask whether to detect high events, low events or both.
Ask me to click “Copy AI Prompt” and paste it here or send you config.yaml.

Run marine-extremes-run config.yaml --dry-run and report the estimated memory,
scope and output path. Wait for my approval before running detection.
If I request a trial, save it separately and ask again before the full run.
Explain the results.
```

For a small trial, enable "Small-scale AI trial" and send the **copied prompt**. The trial setting applies only to the prompt and is not saved in `config.yaml`. Review file paths before sharing.

**Other tasks** · Expand a prompt to copy it. Replace `/data/sst.nc` with your own path.

<details>
<summary>Try 13 days of simulated data</summary>

```text
marine-extremes · https://github.com/Radianjayjay/marine-extremes
Python package: marine-extremes
Install if needed: python -m pip install "marine-extremes[io]"
Python import: import marine_extremes as mx
CLI: marine-extremes-run

Ask me to choose an ocean variable. Simulate 13 daily values without downloading data.
Use FixedThreshold in the correct units to show one high event and one low event.
Plot the series and thresholds. Explain each event’s dates, duration and intensity.
```

</details>

<details>
<summary>Inspect a NetCDF file</summary>

```text
marine-extremes · https://github.com/Radianjayjay/marine-extremes
Python package: marine-extremes
Install if needed: python -m pip install "marine-extremes[io]"
Python import: import marine_extremes as mx
CLI: marine-extremes-run

Read only the metadata of /data/sst.nc first. Check the variables, units, calendar,
date range and grid dimensions. Suggest a baseline period and prepare config.yaml.
Run marine-extremes-run config.yaml --dry-run. Report memory, scope and output path.
Wait for my approval before detection. Run a trial only if I ask for one.
Write a new file and show me how to verify the events.
```

</details>

<details>
<summary>Plan a cluster run without submitting it</summary>

```text
marine-extremes · https://github.com/Radianjayjay/marine-extremes
Python package: marine-extremes
Install if needed: python -m pip install "marine-extremes[io]"
Python import: import marine_extremes as mx
CLI: marine-extremes-run

Plan a global marine-extremes run for /data/sst.nc. Check available CPU, RAM,
storage and the scheduler. Estimate resource needs, suggest caching and sharding
options, and draft config.yaml. Explain how to test and verify the shards.
Wait for approval before submitting jobs.
```

</details>

<a id="agent-setup"></a>

<details>
<summary>Optional setup · Install the Skill or connect an MCP server</summary>

With Node.js installed, add the global Skill to give your assistant the data and configuration guide.

```bash
npx skills add Radianjayjay/marine-extremes --skill marine-extremes --global
```

For MCP, run the install command from the source checkout. If your client uses `mcpServers`, merge the entry below into its settings. Otherwise register `marine-extremes-mcp` as a stdio command.

```bash
python -m pip install -e ".[io,mcp]"
```

```json
{ "mcpServers": { "marine-extremes": { "command": "marine-extremes-mcp" } } }
```

To limit MCP access to specific directories, see [`--allow-root` and `MX_MCP_ALLOWED_ROOTS`](docs/reference.md#mcp-inspection-and-execution).

[Skill and SSH guide](https://github.com/Radianjayjay/marine-extremes/blob/main/skills/marine-extremes/SKILL.md) · [MCP reference](https://github.com/Radianjayjay/marine-extremes/blob/main/docs/reference.md#mcp-inspection-and-execution)

</details>

<details>
<summary>Instructions for AI assistants</summary>

Use the [marine-extremes](https://github.com/Radianjayjay/marine-extremes) Python package. Import it with `import marine_extremes as mx` or run configurations with `marine-extremes-run`.

1. **Guide the first run.** Start with a [Config Builder link](https://radianjayjay.github.io/marine-extremes/docs/config-builder.html). Help the user choose the variable, event direction and baseline. Check units, calendar, date coverage and singleton dimensions such as `zlev` against the specified file’s metadata. Ask for the generated AI prompt or `config.yaml`.
2. **Check units and timestamps.** Warn the user if the data are in kelvin and `lower_bound=-1.8` is in degrees Celsius. Use `align_time="date"` if the data and mask share the same dates but differ in time of day. The defaults are `min_duration=5` for daily data and `min_duration=1` for `freq="monthly"`.
3. **Respect the approved scope.** Trials are optional. For a requested trial use a separate configuration and new output path, then ask before running the original configuration. Keep the default `working_dtype="float32"` for half the buffer/spool footprint (or pass `working_dtype="float64"` when you need to preserve decoded double-precision input values), and use `out="*.parquet"` (with optional `clim_out="*.nc"`), `cache_dir` for repeated baselines, and `--shard auto` on Slurm/PBS.
4. **Project Skill.** Read [`skills/marine-extremes/SKILL.md`](https://raw.githubusercontent.com/Radianjayjay/marine-extremes/main/skills/marine-extremes/SKILL.md) for the complete parameter, MCP, and HPC workflow.

</details>

<a id="install"></a>

### Python example

Use Python 3.11 or later. This command installs both the Python package and the command-line tools.

```bash
python -m pip install -U "marine-extremes[io]"
```

<details>
<summary>Install from a local checkout</summary>

The command above installs the published release. To use this checkout, install Rust and maturin and run the following from the repository root.

```bash
maturin develop --release --extras io
```

</details>

<details>
<summary>Upgrading an existing installation</summary>

Use `mx.plan()` or `--dry-run [--json]` to check a run before starting. Recent changes include lazy `float64` CF unpacking with default `float32` input buffers (and optional `working_dtype="float64"`), leap-day handling across calendars, longitude ranges that cross the dateline, unit and parameter validation, detrended replay checks, `.mx_shards/` shard verification, atomic rollback for paired outputs, and `--locked` builds. Read the [Migration Guide](https://github.com/Radianjayjay/marine-extremes/blob/main/docs/reference.md#v02x--v100-migration--compatibility-guide) and [Changelog](https://github.com/Radianjayjay/marine-extremes/blob/main/CHANGELOG.md) before upgrading. [Benchmarks](https://github.com/Radianjayjay/marine-extremes/blob/main/benchmarks/README.md)

</details>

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

The heatwave (`high`) and cold spell (`low`) each last five days, counting both endpoints.

```text
  event_type date_start   date_end  duration
0       high 2001-01-02 2001-01-06         5
1        low 2001-01-08 2001-01-12         5
```

### Run YAML

1. Open the [Config Builder](https://radianjayjay.github.io/marine-extremes/docs/config-builder.html). Choose a variable, event direction and time step. Check units and the baseline period, enter the input and new output paths, and download `config.yaml`.
2. [Install the package](#install) on a machine that can read your data. Open a terminal in the configuration directory and run the preflight command below. Relative paths start from your working directory.

```bash
marine-extremes-run config.yaml --dry-run
```

Check the memory estimate, scope and output path. When ready, run `marine-extremes-run config.yaml`.

NetCDF defaults to a single file. Set `output_layout` to `input`, `yearly`, `monthly` or `latitude` to split the result after detection. [File naming and event dates](https://github.com/Radianjayjay/marine-extremes/blob/main/docs/reference.md#output-formats) · [YAML template](https://github.com/Radianjayjay/marine-extremes/blob/main/config.yaml)

## Choosing a baseline

How many heatwave days occurred at 20°N, 115°E in the South China Sea in 2024? At P90 the answer is **161 days** with the 1982–2011 fixed baseline, **56** with a 31-year moving baseline and **12** after detrending. [Compare these baselines in the demo](https://radianjayjay.github.io/marine-extremes/#workbench)

<table width="100%" align="center">
  <thead>
    <tr><th width="500" align="center">Research question</th><th width="500" align="center">Suggested baseline</th></tr>
  </thead>
  <tbody>
    <tr><td align="center">How have extremes changed relative to one historical period?</td><td align="center"><code>FixedBaseline</code></td></tr>
    <tr><td align="center">Which events stand out relative to the climate of their time?</td><td align="center"><code>MovingBaseline</code></td></tr>
    <tr><td align="center">Which anomalies remain after removing a long-term trend?</td><td align="center"><code>DetrendedBaseline</code></td></tr>
    <tr><td align="center">When does temperature or oxygen cross an ecological limit?</td><td align="center"><code>FixedThreshold</code></td></tr>
    <tr><td align="center">How do I reuse existing climatology and threshold files?</td><td align="center"><code>ExternalClimatology</code></td></tr>
  </tbody>
</table>

[Baseline parameters](https://github.com/Radianjayjay/marine-extremes/blob/main/docs/reference.md#baselines) · [Compatibility profiles](https://github.com/Radianjayjay/marine-extremes/blob/main/docs/reference.md#cross-tool-compatibility-profiles)

## Advanced examples

<details>
<summary>Global OISST · Use a 31-year moving baseline and query one grid cell</summary>

Place the 1° OISST file at the path below. Check that `sst` is in °C and the `zlev` dimension has length 1. Make sure you can write to the output directory and neither output file already exists.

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
    working_dtype="float32",  # default; pass "float64" for lossless double-precision buffers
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

The output is `0 3` and `2 5`. High temperature and low oxygen coincide on three days. When you compare each temperature reading with the oxygen level two days later, all five hot days match low-oxygen days.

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

**Documentation**: [Official Portal](https://radianjayjay.github.io/marine-extremes/) · [Config Builder](https://radianjayjay.github.io/marine-extremes/docs/config-builder.html) · [Full Reference](https://github.com/Radianjayjay/marine-extremes/blob/main/docs/reference.md) · [Data Types &amp; Missing Values](https://github.com/Radianjayjay/marine-extremes/blob/main/docs/data-types.md) · [Example YAML](https://github.com/Radianjayjay/marine-extremes/blob/main/config.yaml) · [Changelog](https://github.com/Radianjayjay/marine-extremes/blob/main/CHANGELOG.md) · [Issues](https://github.com/Radianjayjay/marine-extremes/issues) · [Contributing](https://github.com/Radianjayjay/marine-extremes/blob/main/CONTRIBUTING.md)

---

## Citation

If you use `marine-extremes` in research or operational workflows, please cite it alongside the underlying methodology papers (e.g., Hobday et al., 2016, 2018; Jacox et al., 2020; Schlegel et al., 2021):

> Ren, J. (2026). *marine-extremes: Rust-accelerated detection of marine heatwaves, marine cold spells, and marine extremes* [Computer software]. [Zenodo](https://doi.org/10.5281/zenodo.24579203)

```bibtex
@software{marine_extremes,
  author    = {Ren, Jie},
  title     = {marine-extremes: Rust-accelerated detection of marine heatwaves, marine cold spells, and marine extremes},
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

The [earlier release](https://github.com/Radianjayjay/marine-extremes/blob/v0.2.3/LICENSE) remains available under MIT.
