# marine-extremes Reference: Inputs, Parameters, and Outputs

**English** | [简体中文](reference.zh-CN.md) | [Back to README](../README.md)

Reference for `mx.detect()`, `mx.compute_climatology()`, `mx.open_spool()`, `mx.open_shards()`, `mx.build_mask()`, `mx.merge_shards()`, `mx.init_zarr_output()`, baseline classes, cross-tool `compat` presets, and single-target output schemas. If you would rather click through options than write Python or YAML by hand, use the [Config Builder](https://radianjayjay.github.io/marine-extremes/docs/config-builder.html?ref=params) (it includes these tables in a searchable reference modal while you build `config.yaml`) or edit the commented [config.yaml](../config.yaml) template.

Each detection targets one scalar variable. For example, use `var="so", event="both"` for high and low salinity or `var="o2", event="low"` for low dissolved oxygen. Check the actual variable names and units in your file. A low percentile is relative to the baseline. For a specific hypoxia criterion, use `FixedThreshold` with a lower limit in the same units as the observations.

**1.0.0** — Use the [builder](config-builder.html) and [Skill](../skills/marine-extremes/SKILL.md) from this repository. See the README for [assistant prompts](../README.md#prompts) and [MCP setup](../README.md#agent-setup).

- [Supported inputs](#supported-inputs)
- [Detection parameters](#detection-parameters)
- [Baselines](#baselines)
- [Cross-tool compatibility profiles](#cross-tool-compatibility-profiles)
- [Output formats](#output-formats)
- [Standalone and HPC cluster sharding](#standalone-and-hpc-cluster-sharding)
- [MCP inspection and execution](#mcp-inspection-and-execution)
- [MCP shard queries](#mcp-shard-queries)
- [v1.0 API additions](#v10-api-additions)
- [v0.2.x → v1.0.0 Migration & Compatibility Guide](#v02x--v100-migration--compatibility-guide)

## Supported inputs

`mx.detect(data, ...)` and `mx.compute_climatology(data, ...)` accept seven input forms and normalize them into a labeled array with one time axis and zero or more spatial or depth axes:

| Input form | Example | How it is opened |
| --- | --- | --- |
| Single NetCDF file (`.nc`, `.nc4`, `.cdf`) | `"data/OISST_1982_2025.nc"` | Opened lazily with `xr.open_dataset`; reads CF metadata, packed `int16`/`float32` scaling, and `cftime` calendars without loading all tiles into memory. |
| Multi-file glob or sequence of paths | `"data/sst.*.nc"` or `["2020.nc", "2021.nc"]` | The streaming reader opens files lazily in time order on one grid. A single-tile job may read files in parallel. |
| Zarr store or Zarr glob/list | `"data/oisst.zarr"` | Opened lazily with `xr.open_zarr(..., consolidated=False)` (or `open_mfdataset` with `engine="zarr"`). |
| `xarray.DataArray` | `ds["sst"]` | Uses the array directly (in-memory NumPy or Dask-backed chunks) with existing dimension names and attributes. |
| `xarray.Dataset` | `xr.open_dataset(...)` | Picks `var`, or selects the single remaining science variable after excluding CF auxiliary variables (`bounds`, `climatology`, `ancillary_variables`, `coordinates`, `grid_mapping`, `cell_measures`). |
| `pandas.Series` | `pd.Series(sst, index=dates)` | A time series at a single point. By default, `series.index` supplies the time axis. Use `time=...` to override it. |
| `numpy.ndarray` (1D to N-D) | `arr` with `time=dates` | Requires explicit 1D `time=...`. Multi-dimensional arrays auto-match `len(time)` to axis `0` (Python/CF order) or axis `-1` (MATLAB `m_mhw` order). |

Time coordinates accept `numpy.datetime64` (`[D]`, `[s]`, `[ms]`, `[us]`, `[ns]`), timezone-aware `pandas.DatetimeIndex` or `datetime` objects (normalized to naive UTC), `xarray.CFTimeIndex`, `cftime.datetime`, undecoded numeric CF coordinates with `<unit> since ...` metadata, 8-digit `YYYYMMDD` integers, ISO date strings, and Python `datetime.date` or `datetime.datetime`. Timestamps must be strictly increasing with no duplicates or `NaT`, and `freq="daily"` rejects multiple timestamps falling on the same calendar day (resample sub-daily inputs to daily first).

**NetCDF and Zarr globs and path lists join files only along time.** Each file must cover the same spatial grid and depth levels, even for different dates. Assemble spatial or depth tiles before passing them in. You can supply the assembled data as a single file, an `xarray.Dataset` or an `xarray.DataArray`. The reader sorts files by time. If time ranges overlap, the error identifies both files and the start of the overlap. Remove the duplicate period or select one data version before retrying.

For small rounding differences in floating-point grid coordinates, the reader warns and uses the earliest available coordinates. The absolute tolerance is `1e-4`, capped at one tenth of the smallest nonzero spacing for 1D axes. This also covers 2D ORAS5 coordinates.

Repeated static fields such as masks and bathymetry must have the same values and missing cells. Reconcile differences before loading. A cell missing in both copies stays missing. Optional time metadata such as time bounds may be absent from a file. `mx.plan()` can defer static field checks until execution.

### Operational notes

- **Older Linux clusters.** Check `ldd --version` on a compute node. The CentOS 6 benchmark environment used glibc 2.17, a `manylinux2014_x86_64` ABI3 wheel and `numpy<2.3`. If the system glibc predates 2.17, use a compatible runtime or container.
- **Daily baselines.** When pre-slicing input or supplying separate `clim_data`, retain five days on either side of the baseline period and keep the original baseline dates. For a custom `window_half_width`, retain that many days on each side so the first and last windows have all their samples.
- **Monthly output.** With `freq="monthly"`, `doy` runs from 1 (January) through 12 (December). The `seas` variable in `mx.compute_climatology()` and `clim_out` holds the climatological mean for each calendar month, exposed as `res.clim` in detection results.

## Detection parameters

`mx.detect(data, **kwargs)` accepts the arguments below. `mx.compute_climatology(...)` accepts the subset covering input selection, `baseline`, threshold rules (`threshold_method`, percentiles, or `std_high`/`std_low`), smoothing, `mask`, `compat`, `calendar`, `working_dtype`, `memory_limit`, and `shard`, and returns an `xr.Dataset` without detecting events (`mx.open_spool(...)` also accepts `shard`).

### Input, time, and dimension options

| Parameter | Default | Options and meaning |
| --- | --- | --- |
| `data` | Required | Input path, glob pattern, path sequence, `xarray.DataArray`, `xarray.Dataset`, `pandas.Series`, or `numpy.ndarray`. |
| `var` | `None` | Exact variable name in the file (for example `sst`, `thetao`, `so`, `ph`, `o2`, `spco2`), CF `standard_name`, or built-in marine alias (`"sst"`, `"temp"`, `"salinity"`, `"chlorophyll"`, `"oxygen"`, `"ph"`, `"pco2"` / `"co2"`). Optional when only one science variable exists; required for multi-variable datasets such as NOAA OISST (`sst`, `anom`, `err`, `ice`). |
| `time` | `None` | 1D coordinate array of timestamps. Required for raw `numpy.ndarray` inputs and optional override for `pandas.Series`. |
| `time_dim` | `"auto"` | Name of the time dimension. `"auto"` checks CF `axis="T"`, `cartesian_axis="T"`, `standard_name="time"`, CF time units, datetime dtypes, and common names (`time`, `valid_time`, `time_counter`, `ocean_time`, `t`, `date`, `dates`). |
| `squeeze_singleton` | `False` | `False` keeps all dimensions. After `region` selection, `True` drops singleton non-time dimensions but preserves horizontal axes narrowed to one row or column. A name (such as `"depth"`) or list explicitly drops those axes and raises `ValueError` if any selected length differs from `1`. |
| `calendar` | `None` | Override time calendar (`"standard"`, `"gregorian"`, `"proleptic_gregorian"`, `"noleap"`, `"365_day"`, `"360_day"`, `"all_leap"`, `"366_day"`, `"julian"`). `None` reads the `cftime` calendar or assumes Gregorian for `datetime64`. |
| `freq` | `"daily"` | Time step resolution. `"daily"` sets Hobday (2016) defaults (`window_half_width=5`, `smooth_width=31`, `min_duration=5`, `max_gap=2`); `"monthly"` sets Jacox (2020) defaults (`window_half_width=0`, `smooth_width=1`, `min_duration=1`, `max_gap=0`). |
| `detect_period` | `None` | Tuple `(start, end)` (date strings, integer years, or `None` for open end) limiting the contiguous period over which events and gridded time series are computed, independent of the climatology period. `None` detects over the full input span. A bound beyond the input range at the requested date precision raises a warning and uses the overlap. An empty overlap raises an error. |

### Event, baseline, and algorithm options

| Parameter | Default | Options and meaning |
| --- | --- | --- |
| `event` | `"high"` | `"high"` (alias `"mhw"`) detects upper extremes and `"low"` (alias `"mcs"`) detects lower extremes. `"both"` checks both directions for one variable using a shared climatology. Python `mx.detect()` defaults to `"high"`. The initial builder settings, example YAML and MCP `detect_extremes` use `"both"`. |
| `baseline` | `None` | Climatology specification: `None` uses the full input span as `FixedBaseline()`; a 2-tuple `(start, end)` is shorthand for `FixedBaseline(start, end)`; or pass `FixedBaseline`, `DetrendedBaseline`, `MovingBaseline`, `FixedThreshold`, or `ExternalClimatology`. |
| `threshold_method` | `"percentile"` | Threshold rule for climatology baselines: `"percentile"` (Hobday 2016 / Jacox 2020 quantiles) or `"std"` (`mean + std_high * std` / `mean - std_low * std`, using `compat.var_ddof`, default `1`). |
| `pctile_high` | `0.90` | Upper percentile threshold when `threshold_method="percentile"` and `event` is `"high"` or `"both"`. Accepts `[0, 1]` (for example `0.90`) or `(1, 100]` (for example `90`). If you set `event="high"` with `pctile_high <= 0.10`, pass `pctile_low=None` because non-`None` pairs are validated against `pctile_low < pctile_high`. |
| `pctile_low` | `0.10` | Lower percentile threshold when `threshold_method="percentile"` and `event` is `"low"` or `"both"`. Accepts `[0, 1]` or `(1, 100]`. Must satisfy `pctile_low < pctile_high` whenever both percentiles are provided; pass `pctile_high=None` when setting `event="low"` with `pctile_low >= 0.90`. |
| `std_high` | `1.0` | Positive upper standard-deviation multiplier (`mean + std_high * std`) used when `threshold_method="std"` and `event` is `"high"` or `"both"`. |
| `std_low` | `1.0` | Positive lower standard-deviation multiplier (`mean - std_low * std`) used when `threshold_method="std"` and `event` is `"low"` or `"both"`. |
| `window_half_width` | `None` | Pooling half-width around each calendar step (`+/- w`) when sampling values for climatology and thresholds. `None` resolves to `5` (11-day window) for `"daily"` and `0` for `"monthly"`; must be `>= 0`. |
| `smooth_width` | `None` | Circular moving-average window width across days of year for smoothing climatology and thresholds. `None` resolves to `31` for `"daily"` and `1` (no smoothing) for `"monthly"`; must be `>= 1`. |
| `min_duration` | `None` | Minimum consecutive exceeding steps required to form an event. `None` resolves to `5` for `"daily"` and `1` for `"monthly"`; must be `>= 1`. |
| `max_gap` | `None` | Maximum non-exceeding gap (in steps) merged transitively between consecutive qualifying runs. `None` resolves to `2` for `"daily"` and `0` (no merging) for `"monthly"`; must be `>= 0`. |
| `compat` | `"standard"` | Reference convention preset (`"standard"`, `"m_mhw"`, `"m_mhw_python"`, `"oliver"`, `"heatwaveR"`) or a custom `mx.CompatProfile(...)` instance. |

Use `event_type` to identify high and low events. `int_mean` and `int_cum` include finite anomalies in merged gaps, which can reverse the sign of either metric. A low event has negative grid categories on categorized days, while `int_std`, `int_var`, `rate_onset`, `rate_decline`, and `category_max` are non-negative magnitudes.

### Missing-data and physical-bound safeguards

| Parameter | Default | Options and meaning |
| --- | --- | --- |
| `max_pad_length` | `0` | Maximum internal `NaN` gap (in steps) to linearly interpolate during event detection. Leaves climatology estimation, leading or trailing `NaN`s, and longer runs untouched; `0` turns interpolation off. |
| `min_valid_fraction` | `0.0` | Minimum finite sample fraction (`0.0` to `1.0`) required in a DOY pool to compute climatology and thresholds (for example `0.5` near seasonal sea ice). Sparse DOYs become `NaN` without leaking into neighbors during circular smoothing. |
| `min_valid_count` | `0` | Minimum finite sample count per DOY pool (integer `>= 0`; `0` disables), enforced alongside `min_valid_fraction`. Pass `return_valid_count=True` to `detect(...)` or `compute_climatology(...)` to inspect pre-filter `n_valid` counts for QC. |
| `lower_bound` | `None` | Physical lower limit in the units of `data` (such as `-1.8` for Celsius seawater freezing point, `271.35` for Kelvin SST, or `0.0` for non-negative salinity, `pCO2`, dissolved oxygen, or chlorophyll). Warns if units look Kelvin while `lower_bound` looks Celsius. |
| `bound_policy` | `"flag"` | With `lower_bound` set, `"flag"` runs normal detection and flags only low events near the bound (see `near_lower_bound`). `"mask"` skips steps where the low-tail climatology or threshold is at or below `lb + tol`. For float64, `tol = 1e-9`. For float32, `tol = max(1e-9, 4 * eps32 * abs(lb))`; `"floor"` clamps observations, `clim`, and thresholds up to `lower_bound`. |
| `mask` | `None` | Optional boolean mask (`numpy.ndarray`, `xr.DataArray`, or `mx.LazyMask`, `True=keep`, `False=exclude`), also accepted by `compute_climatology(...)`. Default `None` applies no extra masking (only all-`NaN` land pixels are skipped automatically); static spatial masks drop `False` pixels in `0 ms`, and time-varying `LazyMask` or Dask masks evaluate lazily within `memory_limit`. |
| `region` | `None` | Optional spatial subset mapping dim -> `[min, max]` (`lon` uses `[west, east]`, e.g. `{"lat": [-35, -25], "lon": [145, 160]}`); auto-matches `lat`/`latitude`, `lon`/`longitude`, and `depth`/`lev`, converts `0-360°`/`-180-180°`, and wraps across `180°`/`0°` (e.g. `lon: [170, -170]`). One-dimensional axes and matching masks are cropped before tiling. On unstructured and curvilinear grids with paired auxiliary latitude and longitude, detection preserves the grid shape and masks invalid and out-of-region cells. Catalog filters apply the same bounds. If dimension indexes are named `lat` or `lon`, the physical coordinates take precedence in geographic queries and appear as `aux_lat` or `aux_lon` on output to preserve the indexes. |

### Optional explicit masking (`mx.build_mask`)

Without `data`, a labeled `mask` and `aux` broadcast over the union of their named dimensions. For example, a `(lat, lon)` mask and a `(time,)` quality flag produce one mask per date and grid cell. Shared coordinates must align. File-backed inputs stay lazy.

With `mask=None`, `marine-extremes` leaves finite ocean observations untouched and skips only all-`NaN` land cells. To mask out sea ice, quality flags, or a region of interest, build a lazy boolean mask with `mx.build_mask(...)` before calling `mx.detect(..., mask=...)`. Plain file-backed NetCDF/Zarr inputs (without `chunks=`/Dask) return a zero-copy `mx.LazyMask` evaluated tile-by-tile (call `.to_dataarray()` / `.compute()` if you need an explicit `DataArray`); value/range rules on the primary input reuse the already-loaded tile in RAM instead of reading disk twice, and single-file unscaled integer `aux_file` inputs in `config.yaml` stay compact integer while auto-registering CF `_FillValue` as `aux_na_value`:

```python
import xarray as xr
import marine_extremes as mx

with xr.open_dataset("OISST_1982_2025.nc", chunks={"time": 2000}) as ds:
    sst = ds["sst"].isel(zlev=0)
    # 1. Auxiliary sea-ice concentration (OISST stores ice=NaN over ice-free ocean, so aux_nan_as_valid=True;
    #    set aux_inclusive=False for strict SIC < 0.15; use aux_na_value=255 for raw uint8 no-data codes treated
    #    like NaN, or aux_exclude_value=... for bad QC flags that must always be excluded)
    ice_mask = mx.build_mask(aux=ds["ice"].isel(zlev=0), aux_max=0.15, aux_inclusive=False, aux_nan_as_valid=True)
    # 2. Or exclude custom SST values/ranges across whole grid cells (e.g., frozen -1.8 degC steps)
    val_mask = mx.build_mask(sst, exclude_value=-1.8, scope="pixel", max_excluded_fraction=0.05)
    # 3. Or pass mask= directly (including any inverted boolean exclusion flag) and run detect(..., mask=...)
    res = mx.detect(sst, event="both", mask=ice_mask, out="oisst_ice_free.nc")
```

### Returned grids, precision, memory, and output options

| Parameter | Default | Options and meaning |
| --- | --- | --- |
| `return_clim` | `True` | Include `clim`, `thresh_high`, and `thresh_low` in returned/written grids (when produced by the baseline and supported by the output format). |
| `return_valid_count` | `False` | Include per-DOY finite sample count `n_valid` (`int32`, `0` on land/inactive cells) in returned/written grids and in `clim_out`. Requires a climatology-producing baseline. |
| `return_intensity_ts` | `True` | Include step-by-step Hobday intensity arrays (`value - clim` inside active events, `0.0` on non-event ocean steps, `NaN` on land/missing): combined `intensity_ts` plus separate `intensity_high_ts` (when `event` is `"high"` or `"both"`) and `intensity_low_ts` (when `event` is `"low"` or `"both"`). Set `False` to save memory and disk space. |
| `return_daily_category_ts` | `True` | Include signed `int8` Hobday (2018) category grid `daily_category_ts` (`+1` to `+4` for high, `-1` to `-4` for low, `0` outside events or on uncategorized gap days, `-128` land/missing). |
| `return_event_category_ts` | `False` | Include signed `int8` grid `event_category_ts` filling every step of each event with that event's peak category. |
| `return_diagnostics` | `False` | Include observed anomaly, standardized anomaly, validity, exceedance, and merged event arrays. Standardized anomalies use finite observations in the detection period and population standard deviation (`ddof=0`), computed before padding and physical-bound handling. Requires in-memory or gridded output (`.nc`, `.zarr`, `.npz`, or MATLAB v7.3); tabular and MATLAB `detectc` output are unsupported. |
| `working_dtype` | `"float32"` | Input buffers default to single precision, halving buffer and `transpose_spool` size. CF scaling and kernel arithmetic use `float64`. Pass `"float64"` to retain double precision after decoding or `"auto"` to choose based on the array and its storage encoding. Widening a rounded `float32` array cannot recover the original values. |
| `clim_dtype` | `"float64"` | Storage dtype for `clim`, `thresh_high`, and `thresh_low`: `"float64"` or `"float32"` (`"float32"` halves climatology disk size and write time, useful for 4D `MovingBaseline` cubes). |
| `intensity_dtype` | `"float64"` | Storage dtype for `intensity_ts`, `intensity_high_ts`, and `intensity_low_ts`: `"float64"` or `"float32"` (halves intensity array RAM and file size). |
| `events_dtype` | `"float64"` | Storage dtype for floating-point event metric columns (`int_max`, `int_mean`, `int_cum`, rates, `p_*`): `"float64"` or `"float32"` (~40–50% smaller Parquet and faster downstream scans). |
| `align_time` | `"exact"` | Mask/auxiliary coordinate alignment mode: `"exact"` (default, strict) or `"date"` (auto-aligns `time`-like dim names such as `valid_time` vs `time`, matches 12:00 vs 00:00 by calendar date, and tolerates `float32`/`float64` spatial coordinate rounding while still rejecting calendar date shifts). |
| `memory_limit` | `"auto"` | Memory budget for spatial tile sizing: `"auto"` (80% of available RAM), integer bytes, or a string such as `"512MB"`, `"4GB"`, `"8GiB"`. Hard cgroup/PBS/Slurm limits take precedence over the 80% heuristic and 512 MiB floor (`R01`). Rayon's thread pool also auto-caps to `$SLURM_CPUS_PER_TASK` / `$PBS_NP` / `$NCPUS` / CPU affinity unless `RAYON_NUM_THREADS` is set. |
| `io_strategy` | `"auto"` | `"auto"` reads aligned spatial chunks directly. Otherwise it picks single-pass time-batched RAM pre-read when `<= 50%` of `memory_limit` (including with time-varying masks), falls back to `"transpose_spool"` for compressed full-frame NetCDF files (`>= 4` tiles) when free disk space is `>= 1.15x` uncompressed size, or `"tile"` otherwise. Pass `"tile"`, `"preread"`, or `"transpose_spool"` to force a strategy. |
| `spool_dir` | `None` | Directory for temporary uncompressed spool strips under `io_strategy="transpose_spool"` (or `"auto"` fallback). Uses a Rust background double-buffered writer with local preallocation and fused streaming read+transpose (`read_spool_strip_into`) and sequential strip caching. On supported local Linux filesystems the writer requests page-cache eviction only when the spool exceeds two thirds of the automatically detected memory budget. When `None`, prefers local node scratch (`$SLURM_TMPDIR`, `$PBS_JOBFS`, `$JOBFS`, `$LOCAL_SCRATCH`, `$LSCRATCH`) if local and having `>= 1.15x` free space, then local `$TMPDIR`/`/tmp`, falling back to `out`'s parent directory (with a warning if on a network mount such as NFS/Lustre/GPFS); cleaned up automatically on completion or error. For multi-baseline runs on the same dataset (e.g. `FixedBaseline` + `MovingBaseline`), wrap the input once with `with mx.open_spool(data, mask=..., spool_dir=..., progress=True) as sp:` and pass `sp` to multiple `mx.detect()` / `mx.compute_climatology()` calls. |
| `cache_dir` | `None` | Persist uncompressed strips across processes. Use raw input with `auto` or `transpose_spool` and omit `spool_dir`. |
| `out` | `None` | Destination path for single-target output (`.nc`, `.mat`, `.zarr`, `.npz`, `.parquet`, `.feather`, `.csv`). `None` keeps results in memory as a `DetectResult`. |
| `output_layout` | `"single"` | For unsharded NetCDF, split output by `"input"`, `"yearly"`, `"monthly"`, or `"latitude"`. |
| `lat_chunk_size` | `None` | Positive number of rows per file for `output_layout="latitude"` (20 when omitted). |
| `provenance` | `"full"` | Record full metadata, `"minimal"` identity fields, or `"off"` to omit optional provenance. Sharding and resume require `"full"` or `"minimal"`. |
| `resume` | `False` | Reuse verified output shards and recompute missing or invalid ones. Requires `shard` and `out`. |
| `out_format` | `None` | Overrides the `out` extension (if `out` ends in a conflicting known extension, the filename is rewritten to match): `"netcdf"` (`"nc"`, `"nc4"`, `"netcdf4"`), `"mat"` (`"mat73"`, `"matlab"`), `"mat_detectc"` (`"mat_cell"`, `"detectc"`), `"zarr"`, `"npz"` (`"numpy"`), `"parquet"` (`"pq"`), `"feather"` (`"ipc"`, `"arrow"`), `"csv"`, or `"csv_entries"` (`"entries"`). |
| `mat_layout` | `"v73"` | Layout for `.mat` files; both write v7.3 HDF5 with no 2 GB limit. `"v73"` streams grids alongside an `events` struct and CSR `grid_offsets` for O(1) lazy slicing; `"detectc"` buffers an `m_mhw1.0`-style `MHW` cell layout. |
| `clim_out` | `None` | Optional lightweight `.nc`/`.zarr` climatology side output (`seas`, `thresh_high`, `thresh_low`, optional `n_valid`, optional `trend_*`) streamed in the same pass even when `out` is tabular (`.parquet`/`.csv`/`.feather`) or in-memory. Schema matches `mx.compute_climatology()` and `ExternalClimatology.from_dataset()`. |
| `shard` | `None` | Zero-based spatial shard specification (`"auto"`, `"i/N"`, `(i, N)`, or `mx.ShardSpec(i, N)` with `0 <= i < N`), also accepted by `compute_climatology()`, `open_spool()`, `run_from_config()`, and `marine-extremes-run --shard`. `"auto"` detects Slurm job arrays (`SLURM_ARRAY_TASK_ID`), PBS arrays (`PBS_ARRAY_INDEX`/`PBS_ARRAYID` + `PBS_ARRAY_RANGE` or `MX_SHARD_COUNT`), and MPI rank/size (`OMPI_COMM_WORLD_RANK`/`SIZE`, `PMI_RANK`/`SIZE`). Auto-suffixes `out` (and `clim_out`) as `stem.shard_0000_of_0016.ext` unless `zarr_region=True`. An existing shard tag must match the requested index and count; a matching tag is reused. Use the same output dtypes on every worker and at Zarr initialization; widening a rounded float32 cache cannot restore float64 precision. |
| `zarr_region` | `False` | Concurrent zero-merge Zarr region writes. Requires `shard=...` and a `.zarr` store pre-initialized via `mx.init_zarr_output(..., shard_count=N)` or `marine-extremes-run config.yaml --init-zarr --shards N` (aligning chunk boundaries to the shard GCD so shards never share chunks). Gridded variables write directly into exclusive regions; events write to companion per-shard Parquet `stem.shard_0000_of_0016.parquet`. |
| `progress` | `False` | Print throttled per-tile progress and ETA to `stderr` (also logged to `logging.getLogger("marine_extremes")`). Structured timing (`io_strategy`, `n_tiles`, `preread_sec`, `io_sec`, `prep_sec`, `compute_sec`, `write_sec`, `total_sec`) is always stored in the returned `result.metadata["timing_breakdown"]` (on-disk metadata reflects pre-finalize tile timing; `.feather` records it in memory only). |

## Baselines

| Baseline class | Arguments and behavior |
| --- | --- |
| `FixedBaseline(start=None, end=None, clim_data=None, clim_time=None, clim_var=None)` | Fixed climatology period (classic Hobday et al., 2016). `start` and `end` default to the full series. Pass `clim_data` (with optional `clim_time` and `clim_var`) to derive climatology and thresholds from an external dataset (such as a CMIP6 historical run applied to SSP projections). |
| `DetrendedBaseline(method="linear", start=None, end=None, fit_period=None, deseasonalize=True)` | Fits per-pixel linear or quadratic OLS trends over `fit_period` (defaults to the full series, ignoring `NaN`s). With `deseasonalize=True`, the trend is fitted jointly with per-DOY seasonal means so partial years and seasonal sea-ice masks do not bias the slope. Subtracts the centered trend while preserving the mean level, then computes fixed climatology on `(start, end)` and stores coefficients in `res.trend`. |
| `MovingBaseline(window_years=31, center=True, boundary="clamp", clim_data=None, clim_time=None, clim_var=None)` | Sliding multi-year climatology window (for example 11-year or 31-year) computed once per distinct year range at each pixel. Each window uses the fixed-baseline calculation. Rust selects percentile ranks directly, except when both tails are requested with at most 33 valid samples. In that case one short sort supplies both thresholds. `center=True` centers the window symmetrically on each year (`center=False` uses trailing windows). `boundary="clamp"` keeps constant `window_years` width near series edges; `"shrink"` shortens edge windows to available years. Optionally accepts external `clim_data`, `clim_time`, and `clim_var`. |
| `FixedThreshold(threshold_high=None, threshold_low=None, climatology=0.0)` | Explicit constant or spatial thresholds (`float`, `numpy.ndarray`, or `xr.DataArray`) paired with a reference `climatology` (scalar or spatial array), suited to coral bleaching temperature, salinity, pH, `pCO2`, or hypoxia thresholds. |
| `ExternalClimatology(seas, thresh_high=None, thresh_low=None)` | Reuses precomputed `seas`, `thresh_high`, and `thresh_low` arrays or NetCDF/Zarr file paths laid out by `doy`, `(year, doy)`, or `time`. Supply a threshold for each selected direction (both thresholds can point to the same file). Call `ExternalClimatology.from_dataset(clim_ds)` to build directly from `mx.compute_climatology(...)`. Labeled time axes must match the full input or detection dates in order. A labeled `doy` axis runs consecutively from 1 or 0. Year labels must be unique integers. |

## Cross-tool compatibility profiles

Pass a preset name below to `compat=...`, or construct a custom `mx.CompatProfile(quantile_method=..., strict_inequality=..., feb29_mode=..., smooth_nan_policy=..., var_ddof=...)`:

| Profile | Quantile | Exceedance | Feb 29 mode | Variance `ddof` | Reference tool |
| --- | --- | --- | --- | --- | --- |
| `"standard"` (default) | Type-7 | `>` / `<` | `interp_59_61` | `1` | Hobday (2016/2018) with sample std |
| `"m_mhw"` | Type-5 (Hazen) | `>=` / `<=` | `interp_59_61` | `1` | MATLAB `m_mhw1.0` (`detect.m` / `detectc.m`) |
| `"m_mhw_python"` | Type-7 | `>=` / `<=` | `interp_59_61` | `1` | Python port of `m_mhw` |
| `"oliver"` | Type-7 | `>` / `<` | `interp_59_61` | `0` | `ecjoliver/marineHeatWaves.py` |
| `"heatwaveR"` | Type-7 | `>` / `<` | `heatwaver_series` | `1` | R `heatwaveR` / C++ `heatwave3` |

> **Note (`min_valid_count` / `min_valid_fraction` vs. circular smoothing)**: `marine-extremes` masks DOYs that fail `min_valid_count` or `min_valid_fraction` *before* applying the 31-day circular moving average (and re-masks those DOYs afterward so neighboring days cannot bleed across sea-ice gaps). Custom MATLAB `m_mhw` scripts that apply circular smoothing first and mask low-count DOYs afterward can show small differences on DOYs right next to seasonal sea-ice boundaries.

## Output formats

When a batch is publishing files in the same directory, a writer with different targets retries for up to 30 seconds. A confirmed conflict on the same target fails immediately.

The default is `output_layout: single`. For NetCDF without `shard`, choose a layout in the builder, YAML, `mx.detect()` or `mx.plan()`. With `out: events.nc`, dry-run reports the count and first and last names. Existing part files block the run.

| Value | Example | File boundaries |
| --- | --- | --- |
| `input` | `events_input_001.nc` | Chronological input spans clipped to the detection period, skipping empty spans |
| `yearly` | `events_2000.nc` | Calendar years |
| `monthly` | `events_2000_02.nc` | Calendar months |
| `latitude` | `events_lat_001.nc` | Original latitude order, up to `lat_chunk_size` rows per file (default 20) |

Detection runs once over the full period. Time partitions slice the grids and keep each complete event in its start period. Event start, peak and end indices refer to the full detection period. Each time partition retains the requested climatology. A separate `clim_out` remains a single file. Latitude partitions use local spatial indices.

Allow disk space for the full temporary result alongside the parts. Use `with mx.detect(...) as result:` to access the full result until close. For split runs `result.out_path` is `None`. Open individual paths from `result.metadata["output_paths"]` with `mx.open(path)`.

By default, setting `out="path"` (or calling `res.save("path")`, `res.to_mat("path")`, or `res.events.save("path")`) infers the format from the suffix (unless `out_format=...` is given) and writes one self-contained target with no sidecar files:

| Extension / `out_format` | What it stores and when to use it | Streaming / lazy lookup | External readers |
| --- | --- | --- | --- |
| `out=None` (in-memory) | `DetectResult` holding gridded `xr.DataArray` fields and an in-memory `EventCatalog`; suited to 1D series or small grids. | In-memory | Python (`res.events.to_pandas()`, `res.to_dataset()`) |
| `.nc` / `.nc4` / `.cdf` (`"netcdf"`) | Recommended default for gridded runs: root group holds grids, coordinates, and run attributes; `/events` group holds the event catalog and CSR `grid_offsets`. | Streaming write + O(1) lazy `sel()`/`isel()` | `xarray.open_dataset`, MATLAB `ncread`, CDO, Panoply |
| `.mat` (`"mat"`, `mat_layout="v73"`) | HDF5-backed MATLAB v7.3 file storing grids, `events` struct (`Nx1` column vectors), `grid_offsets`, and coordinates without the 2 GB file limit. | Streaming write + O(1) lazy `sel()`/`isel()` | MATLAB `load()` / `matfile()`, `h5py` |
| `.mat` (`"mat_detectc"`, `mat_layout="detectc"`) | MATLAB v7.3 HDF5 file in the `m_mhw1.0` layout: `MHW{i,j}` cell arrays plus `mclim`, `m90`, `m10`, `mhw_ts`, and `category_ts`, no 2 GB cap. | Buffered (checked against `memory_limit`) | MATLAB `load()` with `m_mhw1.0` scripts, `h5py` |
| `.zarr` (`"zarr"`) | Single Zarr v3 directory store with zstd-compressed gridded arrays at root, `/events` subgroup, and CSR `grid_offsets`. | Streaming write + O(1) lazy `sel()`/`isel()` | `xarray.open_zarr(..., consolidated=False)`, `zarr` |
| `.npz` (`"npz"`) | Compressed NumPy archive containing gridded arrays, event columns, `grid_offsets`, and JSON metadata. | Buffered (checked against `memory_limit`) | `numpy.load()` |
| `.parquet` / `.pq` (`"parquet"`) | Event catalog only (no gridded time series); embeds CSR `grid_offsets` and spatial coordinates in Parquet schema metadata. | Streaming write + O(1) lazy `sel()`/`isel()` | Pandas, Polars, DuckDB, PyArrow, R Arrow |
| `.feather` / `.ipc` (`"feather"`) | Event catalog only in Apache Arrow IPC format with embedded spatial schema metadata; zero-copy load into Arrow/Polars. | Streaming write | PyArrow, Polars, R Arrow |
| `.csv` (`"csv"`) | Plain RFC-4180 CSV event table without gridded arrays or CSR `grid_offsets`; useful for spreadsheets and quick tabular inspection. | Streaming write | Excel, R, Pandas, Polars |
| `.csv` (`"csv_entries"` / `"entries"`) | Chronologically sorted human-readable event entries with `period` (`YYYYMMDD-YYYYMMDD`) and `location` (`5°N, 170°W`) columns; also available in Python via `res.events.to_entries()`. | Buffered (checked against `memory_limit`) | Excel, R, Pandas, Polars |

Use signed ISO strings such as `"-0050-01-02"` for negative dates in `detect_period`. If an event includes a negative year, `to_entries()` and `csv_entries` use `/` between dates, e.g. `-00500101/-00500114`. See [date encoding](data-types.md#4-event-catalog-cross-format-encoding) for numeric storage.

### Gridded variables and `DetectResult` fields

For the full precision pipeline, missing-value semantics (`NaN` / `-128` / `0`), unfinished sharded Zarr caveats, cross-format event encodings and Python/MATLAB reading examples, see [Data Types, Missing Values and Storage Conventions](data-types.md).

Grid-capable outputs (`.nc`, `.mat`, `.zarr`, `.npz`) write the enabled variables below under the root group with CF `long_name`, `units`, and `description` attributes, matching `res = mx.detect(...)`, `mx.open(...)`, and `res.summary()` / `res.events.summary()`. On a 3D surface input `(time, lat, lon)`, `clim`, `thresh_high`, and `thresh_low` are 3D `(lat, lon, doy)` under `FixedBaseline` or `DetrendedBaseline`, and 4D `(lat, lon, year, doy)` under `MovingBaseline` because each year gets its own window; step-by-step grids stay 3D `(lat, lon, time)` (1D for a time series at a single point, 4D for grids with a depth dimension).

| Variable / field | Dimensions | Dtype | Meaning |
| --- | --- | --- | --- |
| `clim` | `(*spatial, doy)` or `(*spatial, year, doy)` | `float64` or `float32` | Seasonal climatology per DOY (`1..366`/`365`/`360` or `1..12`), with a `year` axis when `MovingBaseline` is used (precision controlled by `clim_dtype`). |
| `thresh_high` | Same as `clim` | `float64` or `float32` | Upper threshold (percentile, std, or fixed physical cutoff; written when `event` is `"high"` or `"both"`). |
| `thresh_low` | Same as `clim` | `float64` or `float32` | Lower threshold (percentile, std, or fixed physical cutoff; written when `event` is `"low"` or `"both"`). |
| `n_valid` | Same as `clim` | `int32` | Finite observation count contributing to each DOY window (`0` on land/inactive pixels; enabled via `return_valid_count=True`, written to gridded outputs and `clim_out`). |
| `intensity_ts` | `(*spatial, time)` | `float64` or `float32` | Combined Hobday intensity (`value - clim`) inside active high or low events, `0.0` on non-event active steps, and `NaN` on land or missing steps (active exceedance overrides opposite-tail gaps; high wins on gap ties; threshold-relative exceedance is stored in event columns `int_*_rel_thresh`). |
| `intensity_high_ts` | `(*spatial, time)` | `float64` or `float32` | `value - clim` in high events including merged gaps, `0.0` outside high events, and `NaN` on land/missing (written when `event` is `"high"` or `"both"`). |
| `intensity_low_ts` | `(*spatial, time)` | `float64` or `float32` | `value - clim` in low events including merged gaps, `0.0` outside low events, and `NaN` on land/missing/masked steps (written when `event` is `"low"` or `"both"`). |
| `daily_category_ts` | `(*spatial, time)` | `int8` | Hobday (2018) step severity: `+1..+4` high, `-1..-4` low, `0` outside events or on uncategorized gap days, `-128` (`mx.CATEGORY_MISSING`) land/missing via `missing_value_code` attribute (NetCDF `_FillValue` is omitted so `xarray` keeps compact `int8` instead of upcasting to float). |
| `event_category_ts` | `(*spatial, time)` | `int8` | Same severity codes assigned across all steps of an event using its peak signed category (enabled via `return_event_category_ts=True`). |
| `trend_intercept`, `trend_slope_per_step`, `trend_quadratic_per_step2` | `(*spatial)` | `float64` | OLS regression coefficients saved by `DetrendedBaseline` (`res.trend` dataset exposes `intercept`, `slope_per_step`, `quadratic_per_step2`). |
| `grid_offsets` | `(n_pixels + 1,)` | `int64` | Internal CSR row offsets written into `.nc`, `.mat` v7.3, `.zarr`, `.npz`, and `.parquet` for O(1) `res.events.isel(...)` and zero-scan `count_map()`. |

### Per-step diagnostics and compound events

With `return_diagnostics=True`, each array below has shape `(*spatial, time)`. For large grids, write directly to NetCDF or Zarr.

- `anomaly_ts` is the detection input minus its seasonal baseline. A detrended baseline uses detrended input. `standardized_anomaly_ts` centers finite anomalies on their cell mean and divides by the population standard deviation over the detection period. Constant series give NaN. Both precede gap padding and physical bounds.
- `valid_ts` marks observed finite anomalies. `exceedance_high_ts` and `exceedance_low_ts` mark crossings after padding and bounds. `event_high_ts` and `event_low_ts` mark membership after duration filtering and gap merging. All five flags are 0 or 1. A missing day may exceed after padding or fall within a merged event while `valid_ts` remains 0.
- On a valid merged-gap day below category 1, `daily_category_ts` is `0` and the corresponding `event_high_ts` or `event_low_ts` is `1`.
- `mx.fit_seasonal(data, period=..., harmonics=2, pool_radius=0)` fits an intercept and annual and semiannual harmonics per cell. By default it adds the linearly interpolated 10th and 90th percentiles of year-round residuals to the fitted curve. A positive radius pools residuals in a square of grid indices, clipped at the edges without wrapping. `n_samples` counts pooled samples. Cells with a rank-deficient fit or fewer than `min_valid_count` local samples retain NaN curves. Chunk Dask arrays spatially with one chunk along time. Reuse the dataset via `mx.ExternalClimatology.from_dataset(fit)`. Shared spatial labels and paired geographic coordinates must match in value and order. Unlabeled axes use positional indexing.
- `mx.compound_events(left, right, lag=2)` requires diagnostics on identical grids, dates and calendars. It pairs a high event at left step t with a low event at right step t+2. Set `left_event` and `right_event` to change directions or `basis="exceedance"` to compare threshold crossings. Only jointly observed pairs count. Each cell reports `n_overlap` and `n_joint_valid`. During overlap, `left_id`, `right_id` and `compound_id` identify the respective runs and contiguous overlap from 1. All IDs are zero outside overlap. NetCDF and Zarr diagnostics use lazy blocks. For large grids, compute `joint[["n_overlap", "n_joint_valid"]].compute()` while the input files are open to skip materializing time series and IDs.
- `events.sel(lat=..., lon=...)` scans paired auxiliary coordinates on unstructured or curvilinear grids for the nearest point on the sphere, ignoring invalid coordinates. If the horizontal grid spans multiple depths, supply the remaining coordinate as well, for example `events.sel(lat=35, lon=145, depth=10)`. A regional filter applies the same horizontal bounds at each selected depth. The CSR index then supplies the event rows. Reopen via `mx.open()` to recover these coordinates. CSV omits the full grid.
- Install `pip install 'marine-extremes[plot]'` for `mx.plot_diagnostics(result, y=1, x=2)`. Use dimension names and integer indices. It returns a Matplotlib Axes. MCP supports `return_diagnostics` in `detect_extremes` and coordinate lookup in `query_events`. See the [Python example](../examples/analysis_workflow.py) for fitting, pairing and plotting.

### Event catalog columns

The table shows the logical schema of `res.events` with default dtypes. One-dimensional inputs omit spatial columns. See [physical encodings by format](data-types.md#4-event-catalog-cross-format-encoding) for storage details.

| Column | Dtype | Meaning |
| --- | --- | --- |
| `pixel_idx` | `int64` | 0-based flattened index in `spatial_shape` (row-major order). |
| `event_type` | `dictionary<high, low>` | `"high"` or `"low"` indicates the direction of the event, for example high or low salinity. |
| `<dim>_idx`, `<dim>` | `int32`, coord dtype | Integer index and coordinate value along each spatial/depth dimension in `spatial_dims`. |
| `date_start`, `date_peak`, `date_end` | Date / string | In memory, dates use midnight timestamps: `datetime64[ns]` for Gregorian years `1678` to `2261` (extract years with `.dt.year`, not `.str[:4]`), `datetime64[s]` for other Gregorian years, and `"YYYY-MM-DD"` ISO strings for non-Gregorian `cftime` calendars. |
| `index_start`, `index_peak`, `index_end` | `int32` | 0-based time-step indices inside `detect_period`. |
| `duration` | `int32` | Number of time steps spanned by the event (`index_end - index_start + 1`). |
| `int_max`, `int_mean`, `int_cum` | `float64` | Peak `value - clim` (maximum for high events, minimum for low events), mean and sum over finite steps, including merged gaps. |
| `int_std`, `int_var` | `float64` | Non-negative standard deviation and variance of `value - clim` over finite steps in the event (using `compat` `var_ddof`). |
| `int_max_rel_thresh`, `int_mean_rel_thresh`, `int_cum_rel_thresh` | `float64` | Corresponding peak, mean and sum of `value - thresh`, including finite observations in merged gaps. |
| `rate_onset`, `rate_decline` | `float64` | Non-negative magnitude of intensity change rate (units per step) from onset to peak (`rate_onset`) and from peak to end (`rate_decline`) for both `"high"` and `"low"` events, using half-step neighbor interpolation when open steps exist outside the event. |
| `category_max` | `int8` | Unsigned peak Hobday (2018) severity category (`1` Moderate, `2` Strong, `3` Severe, `4` Extreme) for both `"high"` and `"low"` events (gridded `daily_category_ts` and `event_category_ts` store `+1` to `+4` for `"high"` and `-1` to `-4` for `"low"`). |
| `p_moderate`, `p_strong`, `p_severe`, `p_extreme` | `float64` | Fraction (`0.0` to `1.0`) of event steps falling in each severity category. |
| `truncated_start`, `truncated_end` | `bool` | `True` when the event reaches step `0` or the final step of `detect_period`. |
| `near_lower_bound` | `bool` | Only low events with `lower_bound` set can be flagged. `True` if any step has a value or threshold at or below `lower_bound + 0.05`, or `abs(thresh - clim) <= 1e-6`. |

## Standalone and HPC cluster sharding

Each `marine-extremes` process parallelizes across cores on one node with Rayon shared-memory threading, while multi-node cluster scaling uses native **zero-communication spatial sharding** (no MPI collective communication).

### Reuse input strips and query shards directly

Temporary strips are deleted on close. With `cache_dir`, reopening checks file identity, size and timestamps, variable, coordinates, region, mask and auxiliary inputs, shard, precision and strip sizes. Changing the baseline or threshold can reuse the same input. File checks do not scan every byte. For local Zarr inputs, cache checks and full provenance read file metadata for every chunk. On shared storage this can increase startup time. With `provenance="minimal"`, shard fingerprints check only Zarr metadata and array directories. They miss in-place chunk edits. Use the same setting for initialization and all shards. Use a trusted, dedicated directory and remove caches only after all readers finish. Pass the original path if a lazy source cannot be identified. Missing or truncated strips raise an error. Move the damaged directory aside to rebuild. The cache identity has changed; strips made by earlier versions are not reused.

```python
import marine_extremes as mx

with mx.open_spool("sst.nc", var="sst", cache_dir="cache") as sp:
    print(sp.cache_hit, sp.cache_path)
    for i in range(2):
        with mx.detect(sp, event="both", shard=(i, 2), out="events.parquet") as result:
            print(result.metadata["io_reason"])

events = mx.open_shards("events.shard_*_of_0002.parquet")
print(events.summary())
print(events.isel(lat=0, lon=0))
```

For multiple nodes, build the full cache once, then reopen it on each worker and process one shard. Calling `detect(path, cache_dir=..., shard=...)` directly caches each shard separately. Shared disk performance depends on bandwidth and contention.

`open_shards` accepts a directory, glob or unordered paths for one complete, compatible set. Point queries read the relevant row groups. Missing legacy indexes or summaries are reconstructed in batches. Keep all inputs unchanged while querying. Use `merge_shards` to deliver a single file.

`mx.open_shards()` returns an event-only `EventCatalog`. Call `.summary()`, `.sel()`, `.isel()` or `.count_map()` directly. For a single file use `mx.open()` to get a `DetectResult`. Zarr region writes store events in companion Parquet shards.

`EventCatalog.iter_filtered(min_duration=..., chunk_rows=...)` yields matching pandas DataFrames in source order. `filter(...)` collects only matching rows into one DataFrame. Neither requires `to_pandas()` on the complete catalog.

```python
events = mx.open_shards("events.shard_*_of_0002.parquet")
print(events.aggregate("year", min_duration=7))
print(events.aggregate("season", region={"lon": [170, -170]}))
counts = events.count_map(event_type="low", min_category=2)
slope = events.annual_count_trend(range(1991, 2021), event_type="high")
```

Groups use the start date. A cross-year event counts once and contributes its entire duration to its start year. Seasons are DJF, MAM, JJA and SON. High and low events are separate. Each grid-cell event has equal weight. Durations use input time steps. Use `by="all"` to pool periods. Only groups with events appear. Region bounds follow `detect`. Filtered count maps keep the original grid and count zero outside the selection.

`annual_count_trend` fits a least-squares slope in events per year. Supply at least two fully observed years. Years in the list without matches count as zero. Omit missing years. MCP `summarize_result` accepts optional `by` and `region` for the same grouped statistics.

Detection files with metadata record normalized percentiles or standard-deviation multipliers, detection dates, software version, `input_hash`, `baseline_hash` and `experiment_hash`. Input identity uses paths and file stats for files and content for in-memory arrays. Rebuild the set after changing mount paths or rewriting sources.

Setting `cache_dir` selects persistent strips even in `auto` mode. Pass it to `detect()` or `open_spool()`. For climatology, open the cache first and call `mx.compute_climatology(sp)`. Inspect `result.metadata["io_reason"]` and `result.metadata.get("cache_hit")` at run time. The latter is absent without a persistent cache. Automatic temporary spooling warns and falls back if space runs out during planning. Explicit caches require enough free space.

### MCP inspection and execution

Use the [marine-extremes](https://github.com/Radianjayjay/marine-extremes) Python package. Import it with `import marine_extremes as mx` or run configurations with `marine-extremes-run`. For MCP, install `marine-extremes[io,mcp]` and register `marine-extremes-mcp` as a stdio command.

To restrict file access, repeat `--allow-root /data` or set `MX_MCP_ALLOWED_ROOTS` using the OS path separator. The server combines both lists and checks paths inside configurations and glob matches. With neither set, normal account permissions apply.

When busy, the server starts and reuses one process for read-only requests, handling them one at a time. Query completed outputs only. Concurrent reads require extra memory for that process.

On request, `inspect_dataset` reads metadata and coordinates from the specified input. A glob can open many files. Review units and dimensions in `data_vars` alongside `recommended_var`, `time_range` and `notes`. With at least three timestamps, `recommended_freq` suggests `daily` or `monthly` if the coordinate passes the corresponding calendar checks. Otherwise it returns `null`. Sampling alone cannot establish whether values are averages or whether observations are missing within a variable.

Use `marine-extremes-run config.yaml --dry-run` to check the plan and estimate memory. `run_config` executes the YAML or JSON configuration and writes any configured outputs. Relative paths start in the MCP server's working directory. `detect_extremes` takes explicit arguments and defaults to `event="both"`. For both tools `sample_limit` caps returned examples at 50 rows. To reduce the trial area, set `region`.

### MCP shard queries

Both `query_events` and `summarize_result` accept a single file, a Zarr store, a directory of Parquet shards, a glob or a path list as `result_path`. Shard summaries report `metadata.source` as `parquet_shards`. For counts alone, pass `limit=0` to `query_events`. Without sorting or filters, queries use the index and return a bounded slice; the total matched count comes from the index. Here is a point query.

```json
{"result_path": "events.shard_*_of_0002.parquet", "indices": {"lat": 0, "lon": 0}, "limit": 10}
```

### Automatic host and scheduler awareness

With defaults (`memory_limit="auto"`, `spool_dir=None`), `marine-extremes` adapts automatically to standalone workstations, containers, and HPC batch nodes:

- **Memory budget (`memory_limit="auto"`):** Uses 80% of available RAM (floored at 512 MiB), taking the minimum of `/proc/meminfo` `MemAvailable`, Linux cgroup limits, Slurm (`$SLURM_MEM_PER_NODE`, `$SLURM_MEM_PER_CPU * cpus`), and PBS (`$PBS_RESC_MEM`).
- **Daily `heatwaveR` moving baseline:** On a leap-aligned calendar, `plan()` includes the shared calendar and window indexes once in `baseline_and_mask_bytes`. The remaining budget determines tile size. If the schedule alone exhausts `memory_limit`, planning and execution raise `MemoryError`.
- **Node-local spool scratch (`spool_dir=None`):** Prefers local node scratch (`$SLURM_TMPDIR`, `$PBS_JOBFS`, `$JOBFS`, `$LOCAL_SCRATCH`, `$LSCRATCH`) when on a local filesystem with `>= 1.15x` free space, then `$TMPDIR`/`/tmp`, and finally `out`'s parent directory (warning if it sits on NFS/Lustre/GPFS).
- **Rayon CPU quota capping:** Automatically caps the global Rayon thread pool to `$SLURM_CPUS_PER_TASK`, `$PBS_NP`, `$NCPUS`, or Linux CPU affinity (`sched_getaffinity`) so tasks never oversubscribe shared nodes; set `RAYON_NUM_THREADS=<N>` to override explicitly.

### Workflow A: Sharded outputs + lossless merge (`marine-extremes-merge`)

Run the same `config.yaml` across an array of independent shards with `--shard auto` (or explicit 0-based `--shard 0/16`):

```bash
# Run one shard (auto-detects Slurm arrays, PBS arrays, or MPI rank/size)
marine-extremes-run config.yaml --shard auto

# Losslessly merge all completed shards into one output file (supports Parquet, NetCDF, Zarr, Feather, CSV)
marine-extremes-merge "outputs/events.shard_*_of_0016.parquet" \
  -o outputs/events.parquet \
  --clim-out outputs/clim.nc
```

Equivalent Python API:

```python
import marine_extremes as mx

# Inside each worker (also works on mx.compute_climatology, mx.open_spool, mx.run_from_config)
mx.detect("data/oisst.nc", var="sst", event="both", shard="auto", out="outputs/events.parquet", clim_out="outputs/clim.nc")

# After all shards finish
mx.merge_shards(
    "outputs/events.shard_*_of_0016.parquet",
    "outputs/events.parquet",
    clim_out="outputs/clim.nc",
)
```

`merge_shards` / `marine-extremes-merge` validates shard completeness (no missing or duplicate indices), matching `shard_config_hash`, grid coordinates, and contiguous spatial coverage before atomically writing the merged target (and optionally deleting shard files only after atomic replacement). For metadata-bearing shards, the scientific hash includes source and mask identity. File identity uses paths and file stats, not content hashing; unverified CSV or legacy shards cannot guarantee provenance. For `.parquet`, event rows stream in batches. The CSR index scales with the number of grid cells, and cached summaries are combined across shards.

For standalone Zarr results, `mx.open()` checks recorded chunk paths and sizes when an inventory is present. Legacy stores without one remain readable but cannot be verified for merge or resume. Merging checks every input inventory before publication and records a new one for the merged store. Size checks cannot detect same-size content changes.

### Workflow B: Zarr zero-merge concurrent region writes

When `out` is a `.zarr` store, pre-initialize the full grid once so chunk boundaries along the outer spatial axis align strictly to the GCD of all shard widths (guaranteeing zero chunk sharing and zero lock contention across concurrent nodes). Use a fresh output stem: no existing Zarr store or companion Parquet files may be present. Initialize and run every worker with the same input, detection settings, region, mask, and baseline; use the same YAML file with `--init-zarr` and `--zarr-region`:

```bash
# 1. Pre-initialize once on login/head node (or mx.init_zarr_output(..., shard_count=16))
marine-extremes-run config.yaml --init-zarr --shards 16

# 2. Launch concurrent shards writing directly into their exclusive Zarr regions
marine-extremes-run config.yaml --shard auto --zarr-region

# 3. Optional: merge the companion per-shard event Parquet files (stem.shard_0000_of_0016.parquet)
marine-extremes-merge "outputs/oisst.shard_*_of_0016.parquet" -o outputs/oisst_events.parquet
```

### Copy-ready Slurm and PBS job scripts

**Slurm (`sbatch --array=0-15`)**

```bash
#!/bin/bash
#SBATCH --job-name=mx-detect
#SBATCH --array=0-15
#SBATCH --nodes=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=logs/mx_%A_%a.log

set -euo pipefail
# Rayon threads, memory_limit="auto", and $SLURM_TMPDIR spool are detected automatically.
marine-extremes-run config.yaml --shard auto
# For Zarr zero-merge (after running --init-zarr --shards 16 once):
# marine-extremes-run config.yaml --shard auto --zarr-region
```

After submission (`JOBID=$(sbatch --parsable run_slurm.sh)`), chain the lossless merge:

```bash
sbatch --dependency=afterok:${JOBID} --cpus-per-task=4 --mem=8G --time=00:30:00 \
  --wrap='marine-extremes-merge "outputs/events.shard_*_of_0016.parquet" -o outputs/events.parquet --clim-out outputs/clim.nc'
```

**PBS (`qsub -J 1-16`)**

```bash
#!/bin/bash
#PBS -N mx-detect
#PBS -J 1-16
#PBS -l select=1:ncpus=16:mem=32gb:jobfs=40gb
#PBS -l walltime=02:00:00
#PBS -j oe

set -euo pipefail
cd "$PBS_O_WORKDIR"
# PBS array indices are 1-based; --shard auto converts them to 0-based.
# Export MX_SHARD_COUNT so auto-detection works even if PBS_ARRAY_RANGE is not exported.
export MX_SHARD_COUNT=16
marine-extremes-run config.yaml --shard auto
```

*(Running under `mpirun` / `srun` with `OMPI_COMM_WORLD_RANK`/`SIZE` or `PMI_RANK`/`SIZE` also works with `--shard auto`, mapping each rank to an independent zero-communication spatial shard.)*

## v1.0 API additions

### Execution planning: `mx.plan()` / `ExecutionPlan`

`mx.plan(...)` accepts the same input and detection arguments as `mx.detect(...)` and returns an `ExecutionPlan` preview: resolved input strategy, tile count and memory estimate, effective R01 memory/thread quota, cache reuse decision, parallel-read strategy, and warnings (for example resident grids, network spool, or configured quota conflicts). Planning reads metadata only and does not allocate tiles or create outputs.

```python
plan = mx.plan("data/sst.nc", var="sst", event="both", memory_limit="auto")
print(plan)
print(plan.summary())
```

The CLI exposes the same preview:

```bash
marine-extremes-run config.yaml --dry-run
marine-extremes-run config.yaml --dry-run --json
```

### Resume, provenance, and Zarr completion markers

- **Verified shard resume**: `marine-extremes-run config.yaml --shard auto --resume` or Python `resume=True` verifies each standalone Parquet, NetCDF or Zarr shard against the requested run and checks its contents. Shared Zarr regions use `.mx_shards/` completion markers and companion event files. Missing or unverified shards are recomputed.
- **Provenance verbosity**: `provenance="full"` (default rich metadata), `"minimal"` (compact identity fields), or `"off"` (omit optional provenance). Detect-time metadata is consistent across direct, sharded, and reopen paths (`I04`).
- **Zarr `.mx_shards/` markers**: Zarr region writes maintain completion markers under `.mx_shards/` inside the store. Opening a region store also checks the shared coordinate chunk inventory. For earlier release candidates with markers but no coordinate inventory, keep the original store and initialize a new output path. `allow_incomplete=True` cannot restore missing coordinates. `mx.open(...)` rejects incomplete sharded stores by default; pass `allow_incomplete=True` only when you deliberately want to inspect a partial store. Legacy sharded Zarr stores without markers open read-only with a warning and are never mutated or auto-deleted.

### `EventCatalog` query pushdown and `query_stats`

`mx.open_shards()` / `mx.open()` event catalogs now use CSR offsets, column projection, and single-row-group reads for narrow selections and aggregations. Inspect execution counters with `query_stats`:

```python
events = mx.open_shards("events.shard_*_of_0002.parquet")
_ = events.sel(lat=0, lon=0)
print(events.query_stats)
```

### Reserved event columns and coordinate disambiguation

If a spatial dimension or auxiliary coordinate collides with a reserved event-table column (such as `pixel_idx`, `event_type`, or `duration`), the event table preserves the canonical event column and stores the colliding spatial column under `coord_<dim>` / `coord_<dim>_idx` (for example `coord_event_type`, `coord_duration`, or `coord_pixel_idx`) (`G02`). Normal spatial coordinates such as `lat`, `lon`, and `depth` keep their original column names.

### CSV string coordinates and lossless reopen

CSV outputs preserve station coordinate strings on direct read and reopen (`G04`); optional dtype and `keep_default_na` handling prevent accidental conversion of station IDs or coordinates. CSV is for human-readable event entries. For lossless round-trips of coordinates, climatology, and metadata, prefer Parquet/Zarr/NetCDF (or the paired companion files).

### Reproducible builds (`Cargo.lock`, `--locked`)

`Cargo.lock` is tracked and CI builds/tests with `--locked`. Source builds should run `cargo test --locked` / `cargo build --locked` (or pass `--locked` to `maturin` where supported). Release workflows enforce the lockfile and build `manylinux2014` (`GLIBC_2.17`) wheels.

## v0.2.x → v1.0.0 Migration & Compatibility Guide

### Who needs to re-run?

Re-run detection/computation into fresh output paths if any of these apply:

- You reuse a `cache_dir` from v0.2.x: spool cache identity is bumped to `format > 3` and `decode_policy="cf-packed-float64-v2"`; old strips are never reused and new runs build a fresh cache.
- You used legacy detrended climatologies: applying a legacy/incomplete detrended climatology to raw data (or invalid `trend_time_origin`/`trend_scale`) now raises an error. Recompute with `1.0.0` (`S09` replay metadata is versioned).
- Your inputs hit any fixed bug below (cyclic longitude/antimeridian, curvilinear masks, singleton depth, Feb 29, mixed dtype, temperature units, `valid_range`, shrink windows, validation, reserved columns, CSV string coords, Zarr markers, paired outputs, memory caps).
- You wrote shared Zarr region stores with v0.2.x: they are treated as legacy/unverified and open with a warning. Initialize a fresh stem with `--init-zarr` and re-run workers to obtain `.mx_shards/` completion markers and resume support.

Inspect legacy files read-only first. Legacy paired NetCDF/Zarr outputs and legacy sharded Zarr stores are never auto-deleted or mutated: use `xr.open_dataset(...)` / `xr.open_zarr(..., consolidated=False)` for inspection, keep originals intact, and write new results to a new output stem. `mx.open()` with default settings refuses incomplete sharded Zarr stores; `allow_incomplete=True` is an explicit read-only escape hatch.

### Comparing old vs new results

Use the streaming parity validator to compare event outputs side-by-side without loading everything into memory:

```bash
python benchmarks/verify_parity.py old/events.parquet new/events.parquet --level count
python benchmarks/verify_parity.py old/events.parquet new/events.parquet --level spot --json
python benchmarks/verify_parity.py old/events.parquet new/events.parquet --level event
python benchmarks/verify_parity.py old/events.parquet new/events.parquet --level grid --atol 1e-9 --rtol 1e-9
```

Evidence levels: `count` (row/count totals), `spot` (deterministic sampled rows with `--seed`, `--max-spots`), `event` (event-key matching), and `grid` (full grid/daily series comparison within tolerances). See `benchmarks/README.md` for details.

### Fixed-item migration table

| ID | Trigger symptom in v0.2.x | Behavioral change in 1.0.0 | Recommended check / action |
| --- | --- | --- | --- |
| `S01` | `MovingBaseline(..., boundary="shrink", clim_data=...)` dropped reference years when a detection year fell outside the reference span. | Shrink window selects exact `R ∩ [y - floor((w-1)/2), y + floor(w/2)]` using saturating `i64` arithmetic. | Re-run external-reference `MovingBaseline(..., boundary="shrink")` jobs where detection years extend outside the reference span; compare with `verify_parity.py`. |
| `S02` | Packed NetCDF/Zarr valid values differ from `valid_range` or cache order changes validity. | `valid_range` masking and cache ordering are consistent (`cf-packed-float64-v2`). | Clear old spool cache; verify masked counts/events on packed inputs. |
| `S03` | Curvilinear `(y, x)` grids with 2D masks silently mis-mask or skip validation. | Curvilinear 2D masks are shape/coordinate validated. | Re-run curvilinear masked jobs; fix mask dimension/order errors reported. |
| `S04` | Singleton depth dimension is lost or reordered across `squeeze_singleton=True`. | Singleton depth identity is preserved. | Check output dimension names/coords when `squeeze_singleton=True`. |
| `S05` | Cross-calendar references (e.g. `all_leap` vs Gregorian) disagreed on Feb 29 between direct and precomputed reuse, or mixed incompatible calendars. | `all_leap` → Gregorian preserves Feb 29 consistently; incompatible calendar pairs (e.g. `360_day` vs Gregorian) are rejected up front. | Re-run cross-calendar inputs; check leap-day climatology/events. |
| `S06` | Mixing float32/float64 or integer dtypes truncates or errors. | Source dtypes promote to a common type. Working buffers default to `float32`. `"auto"` can select `float32` from compact storage encoding even after decoding to `float64`. | Set `working_dtype="float64"` to retain double precision and check the metadata. |
| `S07` | Unsupported calendar silently coerced or accepted. | Only explicitly supported calendars are accepted; others fail clearly. | Set `calendar=...` to a supported calendar or normalize input calendar. |
| `S08` | Variables/auxiliary inputs mix `K`, `°C`, and `°F` silently. | Conflicting temperature units raise a clear error. | Standardize input/threshold/climatology units; inspect metadata units. |
| `S09` | Detrended climatology from older versions replayed with different centering. | Detrend replay is versioned; legacy/incomplete models are rejected. | Recompute detrended climatology with 1.0.0; do not reuse v0.2.x detrended files. |
| `S10` | Booleans/floats/non-finite values accepted for integer parameters or percentiles. | Strict pre-coercion validation rejects invalid types/ranges/pairs. | Fix YAML/Python parameter types; use real booleans and valid percentile pairs. |
| `S11` | Constant-value windows could differ by rounding through `sum / n`. | Constant-value windows now return the exact sample value (≤1 ULP vs v0.2.x) with exact `sd = 0.0`. | Expect at most a 1 ULP change in constant-series climatologies. |
| `G01` | Longitude subsets crossing 180°, cyclic endpoints, `method="nearest"`, or refilter treat longitude linearly. | Cyclic longitude uses circular distance/monotonicity with periodic endpoints. | Re-run antimeridian/global cyclic selections; compare with `grid` parity. |
| `G02` | Input coordinate/field named like an event column overwrites or drops event fields. | Reserved event columns are disambiguated as `coord_<dim>`. | Update downstream column references to `coord_<dim>` when collisions occur. |
| `G03` | A single Parquet file located in a Hive-like directory (e.g. `model=.../event_type=...`) is mis-read as partitioned. | Single-file reads bypass Hive directory-name parsing. | Re-open the single file directly with `mx.open()`; no workaround directory move needed. |
| `G04` | Writing or reopening a CSV converts station coordinates stored as strings to numbers or NaN. | Reading or reopening the CSV preserves the original station coordinate strings. | Regenerate the station CSV files. Use Parquet or Zarr for lossless round trips. |
| `I01` | Failed `detect()` can leave partial files or touch a foreign output directory. | Foreign output directories are protected and failed writes roll back safely. | Re-run failed jobs into a fresh/dedicated output path; inspect rollback warnings. |
| `I02` | Failure writing `out` or `clim_out` leaves mismatched paired files. | Paired `out`/`clim_out` publication is atomic with rollback. | Re-run paired outputs; verify both exist and match metadata/experiment hash. |
| `I03` | A shared Zarr region store looks complete after a worker crashes. | Region writes record completion in `.mx_shards/`. Opening an incomplete store requires `allow_incomplete=True`. | Initialize a new store with `--init-zarr` and use `--zarr-region`. `--resume` skips verified regions. |
| `I04` | Provenance metadata differs between direct `out=` and in-memory `detect()` + `.save()` workflows. | Detect-time `provenance` (`"full"`/`"minimal"`/`"off"`) attaches consistent `input_hash`, `baseline_hash`, `experiment_hash`, and `provenance_mode`. | Compare `metadata["experiment_hash"]` and `metadata["provenance_mode"]` across outputs; choose provenance mode explicitly. |
| `I05` | Duplicate YAML/JSON keys silently use the last value. | Duplicate keys (including nested) are rejected. | Remove duplicate keys from config files; validate with `marine-extremes-run --dry-run`. |
| `R01` | `memory_limit="auto"` ignores or is overridden by hard cgroup/PBS/Slurm caps. | Hard memory cap precedence is enforced before the 80% heuristic/512 MiB floor. | Re-run on constrained nodes; confirm planned quota via `mx.plan()` / `--dry-run --json`. |
