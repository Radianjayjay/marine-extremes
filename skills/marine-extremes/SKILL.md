---
name: marine-extremes
description: >
  Use marine-extremes for high and low extremes in scalar ocean variables such as
  salinity, oxygen, pH, pCO2, chlorophyll and temperature. Temperature examples
  include marine heatwaves (MHW, 海洋热浪) and marine cold spells (MCS, 海洋冷事件). Inspect daily or monthly station, NetCDF and Zarr
  data, prepare or run config.yaml locally or on HPC, query saved events and
  Parquet shards, and analyze anomalies, thresholds and compound events.
---

# Marine extremes

Use the [marine-extremes](https://github.com/Radianjayjay/marine-extremes) Python package. Import it with `import marine_extremes as mx` or run configurations with `marine-extremes-run`.

Respond in the user's language. Start with the requested outcome. Explain a baseline as the period defining normal conditions, and a detection period as the dates searched for events. Distinguish advice, prepared commands, submitted jobs and verified results.

## Choose the shortest applicable workflow

| Request | Action |
| --- | --- |
| Existing output, counts, ranking or plots | Query the result directly. Skip configuration and detection. |
| “What is in my file?” or “不知道变量名，请先检查” | Inspect the specified input only. Report findings and stop if the user requested inspection only. |
| “Review this config” or “write commands for me” | Read or prepare the text. `run_config` and the CLI both **execute** the job. |
| An authorized run with a config, explicit settings or accepted defaults | Reuse the settings. Resolve only consequential gaps and conflicts before running. |
| New detection without settings | Start with a clickable link to the Config Builder (see below). Guide the user through paths, variable, high/low/both and baseline. Use metadata and coordinates from the specified input to help fill the form. Ask for the copied AI prompt or downloaded `config.yaml`. Do not assume SST or start a trial without approval. |
| No data, wants a demonstration | Ask which ocean variable to simulate. Use 13 daily values and thresholds in its units. For temperature in °C, use (`[20] + [24]*5 + [20] + [16]*5 + [20]`) with `event="both"` and `mx.FixedThreshold(threshold_high=23, threshold_low=17, climatology=20)` or `python examples/quickstart.py` from the matching checkout. Label simulation and illustrative thresholds clearly. |

Respect the requested scope. An inspection does not authorize a trial. A trial does not authorize processing the full dataset. Never ask for passwords or private keys.

## Inspect a specified input

Use MCP `inspect_dataset(path=...)` or the same function from Python. For a user running commands on the data host, substitute the real path and quote it for their shell. This example uses a POSIX shell.

```bash
python -c 'import sys; from marine_extremes.mcp_server import inspect_dataset; print(inspect_dataset(sys.argv[1]))' '/data/sst.nc'
```

- Read metadata and coordinates. A glob may open many files. If examining one representative file, state that its date range covers that file alone.
- Report `data_vars` candidates with units, `recommended_var`, `time_dim`, `time_range`, `recommended_freq`, singleton dimensions and relevant `notes`. Distinguish missing metadata from observed values. A null recommendation needs review. Sampling alone cannot establish whether a value is an average.
- For multiple plausible variables, explain the options and ask for the intended quantity. OISST often needs `var="sst"` and `squeeze_singleton="zlev"` if `zlev` has length one. Retain real depth layers.
- Propose reference dates within available coverage or request separate reference data. Flag a short record or a sample file that cannot establish a climatology. Never apply the template's 1982–2011 dates blindly.

## Prepare one configuration

Default to one output. For NetCDF splits set `output_layout` to `input`, `yearly`, `monthly` or `latitude` (optional `lat_chunk_size`, default 20 rows). Leave `shard` unset. Confirm scratch space for the full result and use fresh filenames. Events stay in their start period. Read actual paths from `metadata.output_paths`.

Ask about missing execution details together. Options include running here, on an authorized compute node, through PBS/Slurm, or preparing files for the user to upload. On a cluster, clarify the scheduler or compute node before launching a large job.

Use `docs/config-builder.html` from the same checkout for development builds. If the local page is unavailable or the user is using a release, link to the [hosted builder](https://radianjayjay.github.io/marine-extremes/docs/config-builder.html). Guide beginners to open the HTML locally (or via the hosted link), switch language, pick a dataset preset, fill in their paths, and either download `config.yaml` or click **Copy AI Prompt** beside the preview and send it back to you. Keep private paths out of URLs. The page generates YAML and commands; it cannot inspect the server or launch the job. If the user pastes YAML, save it to a fresh file. Check paths relative to the execution directory and run `marine-extremes-run config.yaml --dry-run` with the actual filename. Report the memory estimate. For a guided first run, report scope and output paths and wait for approval to run the configuration directly. A trial is optional. Only if requested, propose a small trial, wait for approval, and use a separate configuration and fresh output paths. Explain trial results and ask before running the original configuration. The trial preference is in the prompt, never a YAML field.

### MCP tools quick map (local stdio server `marine-extremes-mcp`)

When the server uses `--allow-root` or `MX_MCP_ALLOWED_ROOTS`, keep inputs, configurations, outputs and explicit cache or spool paths within those roots.

- `inspect_dataset(path)` — read-only metadata, variable candidates, units, calendar and coverage.
- `detect_extremes(...)` — direct detection with explicit arguments (supports `return_diagnostics`).
- `run_config(config_path)` — execute a reviewed `config.yaml` (prefer `--dry-run` / `mx.plan` first for large grids).
- `query_events(result_path, ...)` — filter or rank saved events (single file or complete Parquet shard set).
- `summarize_result(result_path, ...)` — annual, seasonal or overall event counts without recomputing.

If the user prefers chat or cannot open the page, ask short multiple-choice questions about unresolved choices. Use the matching `config.yaml` template and consult `docs/reference.md` or `docs/reference.zh-CN.md` for details. Keep settings already provided.

1. Confirm variable, units, daily or monthly sampling, detection period, spatial extent and direction. Set `event` explicitly across interfaces. For temperature, `high` means MHW, `low` means MCS, and `both` detects both in one pass.
2. Match the scientific question to a baseline and threshold. For a fixed baseline, explain the chosen years. The baseline can precede or overlap the event period. Include the required dates in the input or use `clim_data`.
3. Choose output by purpose. Use `.parquet` for event tables, `.nc` or `.zarr` for grids and diagnostics. For a table plus climatology use `clim_out` and optionally `return_valid_count=True`. Buffered `npz`, `mat_detectc` and `csv_entries` can be expensive for global grids.
4. Review the config before execution. Check units, date ordering and calendar, the actual working directory, and conflicts among inputs, masks, caches and outputs. Prefer absolute paths on remote hosts. Avoid overwriting existing files. For a trial choose a new output and a small `region` around an agreed ocean location. Confirm the box includes cells and preserve the reference years. `sample_limit` changes only the response size.

### Scientific checks

- Daily data require one timestamp per calendar day. Monthly data require one per month. Keep native CMIP calendars. Ask how to aggregate sub-daily observations or resolve duplicates. For gaps, reindex to a regular calendar with missing observations explicitly marked as NaN when appropriate.
- State duration and gap settings in days or months. Monthly defaults are `min_duration=1`, `max_gap=0`, `window_half_width=0` and `smooth_width=1`. Avoid transferring daily conventions to monthly studies.
- Use physical thresholds and bounds in the input unit. For example, −1.8 °C corresponds to 271.35 K. A warning does not convert a Kelvin series. All-missing land cells are skipped. Sea ice, quality flags and other exclusions need an explicit mask such as `mx.build_mask(...)`.
- `region` crops one-dimensional axes and handles wrapped longitude. On paired auxiliary latitude/longitude grids it masks outside cells in place. Check grid size and memory before treating such a region as a cheap trial.
- Use `compat` for a requested reference implementation. Record precision choices, thresholds, masks and period. Input buffers default to `working_dtype="float32"` (halving buffer and spool size while kernel math and outputs stay `float64`); pass `working_dtype="float64"` when lossless double-precision threshold parity is required. See `docs/data-types.md` / `docs/data-types.zh-CN.md` for missing-value codes (`NaN`, `-128`, `0`) and cross-format encodings.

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

## Run and verify

For Python 3.11+, install `python -m pip install "marine-extremes[io]"` if needed. For a source build, activate a virtual environment with Rust available, install `maturin`, and run `maturin develop --release --extras io,mcp` from the matching checkout. Include `mcp` for the stdio server or `plot` for Matplotlib. Check the actual interpreter and available API on the target host. During development the package version alone may not identify the build.

- **Short jobs.** Run `marine-extremes-run config.yaml`, `python -m marine_extremes.config config.yaml` or MCP `run_config`. For direct arguments use `mx.detect(...)` or `detect_extremes`. Prefer YAML for masks and external climatology. Use `with mx.detect(...) as result:` or close the result after use.
- **SSH terminal and file transfer only.** Prepare the config, scheduler script if needed and copyable upload, run, watch and download steps. Reuse an existing environment. If missing, provide an idempotent setup script using a user-owned environment and matching package. Print and reuse its absolute interpreter path. Activation inside a setup script ends when it exits. On older Linux hosts check wheel availability before attempting an Arrow source build.
- **Long jobs.** Use the CLI outside an MCP request. Submit with `sbatch` or `qsub` when required. On an authorized standalone host, from the agreed working directory with a fresh log, use `nohup marine-extremes-run config.yaml > run.log 2>&1 < /dev/null & echo $!`. Verify the PID or scheduler state and early log lines. Report host, ID, config, log and output paths. Offer follow-up checks if supported. Wait through completion when requested.
- **Job arrays.** Each process uses Rayon within its allocation. Use `marine-extremes-run config.yaml --shard auto` for native spatial shards or a zero-based override such as `--shard 0/16`. For Zarr region writes initialize once with `--init-zarr --shards N` and run each worker with `--shard auto --zarr-region`. Keep the configuration identical. Avoid large computations on login nodes.
- **Completion.** Verify exit status and the actual output. Report scope, counts per direction, units, warnings and requested examples. Distinguish zero events from missing data or a failed job. For errors use the log to fix the specific path, environment, time axis, resource limit or configuration issue.
- **Plan before running.** Preview input strategy, tiles, memory/thread quota (R01 cgroup/PBS/Slurm hard-cap precedence), cache reuse and warnings without touching data via `mx.plan(...)` (`ExecutionPlan`) or `marine-extremes-run config.yaml --dry-run [--json]`. Check `plan.summary()` before submitting large jobs.
- **Resume, provenance, and completion markers.** Use `--resume` / `resume=True` with a sharded output and `provenance="full"` or `"minimal"`. Resume verifies each standalone Parquet, NetCDF or Zarr shard against the requested run. Only shared Zarr region stores use `.mx_shards/` completion markers. `mx.open()` rejects incomplete region stores unless `allow_incomplete=True` is explicitly requested. Legacy unverified sharded Zarr stores open read-only with a warning and are never auto-deleted or mutated.
- **v1.0 scientific checks.** Results may change for cyclic longitude/antimeridian (`G01`), Feb 29 cross-calendar (`S05`), mixed dtypes (`S06`), temperature unit conflicts (`S08`), `valid_range` (`S02`), external shrink windows (`S01`), curvilinear masks (`S03`), singleton depth (`S04`), and detrended replay (`S09`; legacy detrended climatologies are rejected; recompute them). Inspect `coord_<dim>` when input names collide with reserved event columns (`G02`). Spool caches are bumped to `format > 3` / `decode_policy="cf-packed-float64-v2"` and never reused from v0.2.x. See the Migration Guide in `docs/reference.md` and compare old/new with `benchmarks/verify_parity.py --level count|spot|event|grid`.
- **Paired outputs and config safety.** `out`/`clim_out` publish atomically with rollback on failure (`I02`); foreign directories are protected (`I01`). Duplicate YAML/JSON keys are rejected (`I05`); CSV string station coordinates preserve fidelity on direct read and reopen (`G04`), but prefer Parquet/Zarr/NetCDF for lossless round-trips.

## Query without recomputing

Use `summarize_result(result_path=...)` for an overview. With `by="year"`, `"season"` or `"all"` and optional `region`, whole events count in their start period, separately by direction. Grid-cell events can describe the same physical episode. This package detects pointwise extremes, without spatial object tracking or vertical heat-content integration.

- Use `query_events` with either `coords` or zero-based `indices`. Include all remaining dimensions, such as depth. Date limits apply to `date_start` inclusively. Use `limit=0` for counts. For the strongest cold spells set `event_type="low", sort_by="int_max", descending=False`. Use descending order for heatwaves.
- Signed intensity is relative to climatology. Columns ending in `_rel_thresh` measure departure from the threshold. Use `event_type` to identify direction: `int_mean` and `int_cum` include finite observations inside merged gaps and can reverse sign, while categorized low-event grid cells are negative. Event-table `category_max`, variability and rates are non-negative magnitudes. Respect missing-value codes.
- In Python use `with mx.open(path) as result:`, `result.summary()`, `result.events.sel(...)`, `isel(...)` or `count_map()`. Stream matches with `iter_filtered(...)` on large catalogs. Use `annual_count_trend(years, event_type="high")` only for complete observed years. Years supplied without matches count as zero. Non-Gregorian dates can be strings.
- For MCP shard queries pass one complete Parquet set (directory, glob or list) to `result_path`. Include Zarr companion event files as a complete set. Keep the files available during queries.

### Diagnostics and compound events

- Set `return_diagnostics=True` on `mx.detect()` to include observed anomalies, standardized anomalies, validity, threshold exceedances and merged event membership. Standardized anomalies use finite observations from the detection period and `ddof=0`, before detection padding and physical-bound handling. A padded step can exceed the threshold while `valid_ts` is zero. Event masks also apply `min_duration` and `max_gap`. This option requires in-memory or gridded output.
- For seasonal harmonic thresholds, call `clim_ds = mx.fit_seasonal(data, period=...)`, then reuse the returned dataset with `mx.ExternalClimatology.from_dataset(clim_ds)` as the detection baseline.
- Pair two aligned diagnostic results with `mx.compound_events(left, right, left_event="high", right_event="low", basis="event", lag=0)`. Choose `basis="exceedance"` to compare threshold crossings. Positive `lag` means the right series follows the left. Report both `n_overlap` and `n_joint_valid`. For large NetCDF or Zarr inputs compute only those fields while the files are open.
- `EventCatalog.sel(lat=..., lon=..., method="nearest")` uses paired auxiliary latitude/longitude coordinates on `ncells` and curvilinear `(y, x)` grids with spherical nearest-point distance. Include each remaining dimension, such as `depth=10`, when selecting a single cell. Check that external climatology dates follow the input or detection period in order.
- Install `pip install 'marine-extremes[plot]'` for `mx.plot_diagnostics(result, **indices)`. Pass integer grid indices as keyword arguments named for the spatial dimensions; it returns a Matplotlib `Axes`. The MCP `detect_extremes` tool accepts `return_diagnostics`; fitting, compound analysis and plotting are Python helpers. See `examples/analysis_workflow.py`.

### Repeat runs and complete shard sets

- Leave `cache_dir` unset for one-off jobs. To reuse decompressed input between runs, choose a dedicated directory outside the input dataset, omit `spool_dir` and use `auto` or `transpose_spool`. Allow space for the uncompressed data. Source, region, mask, precision or shard changes can create another cache. Cache identity has changed, so strips from earlier versions are not reused. Do not remove caches in use.
- YAML, `run_config` and `detect_extremes` cache each shard separately. To share one full cache across workers, first build it with `mx.open_spool(path, var=var, cache_dir=shared_dir)`, then reopen the same full handle on each worker and pass `shard` to `mx.detect(sp, ...)`. Check `sp.cache_hit` or the detection response's `metadata.cache_hit` when present. A hit avoids rebuilding strips. Network reads can still dominate.
- For completed Parquet events, including Zarr companion files, select exactly one compatible shard set. A missing or duplicate shard is an error. Keep the files available while querying. Merge only for a single-file handoff, e.g. `marine-extremes-merge "events.shard_*_of_0002.parquet" -o events.parquet`. Preserve inputs unless deletion was requested.
- Metadata-bearing shard scientific hashes include source and mask identity. File identity uses paths and file stats. Verify CSV and legacy shard provenance independently.
- Zarr region output requires a fresh stem with no existing Zarr store or companion Parquet files. Initialize and run workers with identical input, detection settings, region, mask, and baseline. Use the same YAML file for `--init-zarr` and `--zarr-region`.

```python
import marine_extremes as mx

events = mx.open_shards("events.shard_*_of_0002.parquet")
print(events.summary())
print(events.aggregate("year", min_duration=7))
print(events.isel(lat=0, lon=0))  # use the actual dimension names
```
