# marine-extremes Reference: Inputs, Parameters, and Outputs

**English** | [简体中文](reference.zh-CN.md) | [Back to README](../README.md)

Reference for `mx.detect()`, `mx.compute_climatology()`, `mx.open_spool()`, `mx.build_mask()`, `mx.merge_shards()`, `mx.init_zarr_output()`, baseline classes, cross-tool `compat` presets, and single-target output schemas. If you would rather click through options than write Python or YAML by hand, use the [Config Builder](https://radianjayjay.github.io/marine-extremes/docs/config-builder.html?ref=params) (it includes these tables in a searchable reference modal while you build `config.yaml`) or edit the commented [config.yaml](../config.yaml) template.

- [Supported inputs](#supported-inputs)
- [Detection parameters](#detection-parameters)
- [Baselines](#baselines)
- [Cross-tool compatibility profiles](#cross-tool-compatibility-profiles)
- [Output formats](#output-formats)
- [Standalone and HPC cluster sharding](#standalone-and-hpc-cluster-sharding)

## Supported inputs

`mx.detect(data, ...)` and `mx.compute_climatology(data, ...)` accept seven input forms and normalize them into a labeled array with one time axis and zero or more spatial or depth axes:

| Input form | Example | How it is opened |
| --- | --- | --- |
| Single NetCDF file (`.nc`, `.nc4`, `.cdf`) | `"data/OISST_1982_2025.nc"` | Opened lazily with `xr.open_dataset`; reads CF metadata, packed `int16`/`float32` scaling, and `cftime` calendars without loading all tiles into memory. |
| Multi-file glob or sequence of paths | `"data/sst.*.nc"` or `["2020.nc", "2021.nc"]` | Opened lazily along coordinates via `xr.open_mfdataset(..., combine="by_coords")`. |
| Zarr store or Zarr glob/list | `"data/oisst.zarr"` | Opened lazily with `xr.open_zarr(..., consolidated=False)` (or `open_mfdataset` with `engine="zarr"`). |
| `xarray.DataArray` | `ds["sst"]` | Uses the array directly (in-memory NumPy or Dask-backed chunks) with existing dimension names and attributes. |
| `xarray.Dataset` | `xr.open_dataset(...)` | Picks `var`, or selects the single remaining science variable after excluding CF auxiliary variables (`bounds`, `climatology`, `ancillary_variables`, `coordinates`, `grid_mapping`, `cell_measures`). |
| `pandas.Series` | `pd.Series(sst, index=dates)` | Treated as a 1D station record; uses `series.index` by default or `time=...` if supplied. |
| `numpy.ndarray` (1D to N-D) | `arr` with `time=dates` | Requires explicit 1D `time=...`. Multi-dimensional arrays auto-match `len(time)` to axis `0` (Python/CF order) or axis `-1` (MATLAB `m_mhw` order). |

Time coordinates accept `numpy.datetime64` (`[D]`, `[s]`, `[ms]`, `[us]`, `[ns]`), timezone-aware `pandas.DatetimeIndex` or `datetime` objects (normalized to naive UTC), `xarray.CFTimeIndex`, `cftime.datetime`, undecoded numeric CF coordinates with `<unit> since ...` metadata, 8-digit `YYYYMMDD` integers, ISO date strings, and Python `datetime.date` or `datetime.datetime`. Timestamps must be strictly increasing with no duplicates or `NaT`, and `freq="daily"` rejects multiple timestamps falling on the same calendar day (resample sub-daily inputs to daily first).

## Detection parameters

`mx.detect(data, **kwargs)` accepts the arguments below. `mx.compute_climatology(...)` accepts the subset covering input selection, `baseline`, threshold rules (`threshold_method`, percentiles, or `std_high`/`std_low`), smoothing, `mask`, `compat`, `calendar`, `working_dtype`, `memory_limit`, and `shard`, and returns an `xr.Dataset` without detecting events (`mx.open_spool(...)` also accepts `shard`).

### Input, time, and dimension options

| Parameter | Default | Options and meaning |
| --- | --- | --- |
| `data` | Required | Input path, glob pattern, path sequence, `xarray.DataArray`, `xarray.Dataset`, `pandas.Series`, or `numpy.ndarray`. |
| `var` | `None` | Exact variable name in the file (for example `sst`, `thetao`, `so`, `ph`, `o2`, `spco2`), CF `standard_name`, or built-in marine alias (`"sst"`, `"temp"`, `"salinity"`, `"chlorophyll"`, `"oxygen"`, `"ph"`, `"pco2"` / `"co2"`). Optional when only one science variable exists; required for multi-variable datasets such as NOAA OISST (`sst`, `anom`, `err`, `ice`). |
| `time` | `None` | 1D coordinate array of timestamps. Required for raw `numpy.ndarray` inputs and optional override for `pandas.Series`. |
| `time_dim` | `"auto"` | Name of the time dimension. `"auto"` checks CF `axis="T"`, `cartesian_axis="T"`, `standard_name="time"`, CF time units, datetime dtypes, and common names (`time`, `valid_time`, `time_counter`, `ocean_time`, `t`, `date`, `dates`). |
| `squeeze_singleton` | `False` | Drop length-1 non-time dimensions before detection: `False` keeps all dims; `True` drops every length-1 non-time dim; a name (such as `"zlev"`) or list of names drops those specific dims and raises `ValueError` if their length is not `1`. |
| `calendar` | `None` | Override time calendar (`"standard"`, `"gregorian"`, `"proleptic_gregorian"`, `"noleap"`, `"365_day"`, `"360_day"`, `"all_leap"`, `"366_day"`, `"julian"`). `None` reads the `cftime` calendar or assumes Gregorian for `datetime64`. |
| `freq` | `"daily"` | Time step resolution. `"daily"` sets Hobday (2016) defaults (`window_half_width=5`, `smooth_width=31`, `min_duration=5`, `max_gap=2`); `"monthly"` sets Jacox (2020) defaults (`window_half_width=0`, `smooth_width=1`, `min_duration=1`, `max_gap=0`). |
| `detect_period` | `None` | Tuple `(start, end)` (date strings, integer years, or `None` for open end) limiting the contiguous period over which events and gridded time series are computed, independent of the climatology period. `None` detects over the full input span. |

### Event, baseline, and algorithm options

| Parameter | Default | Options and meaning |
| --- | --- | --- |
| `event` | `"high"` | Detection direction (`"high"`, `"low"`, or `"both"`). Uses variable-neutral names because the same interface covers temperature, salinity, ocean acidity (pH), dissolved oxygen, `pCO2`/`CO2`, and chlorophyll: `"high"` (alias `"mhw"`) finds upper-tail spikes such as MHWs, high salinity, or high `pCO2`; `"low"` (alias `"mcs"`) finds lower-tail drops such as MCSs, low salinity, low-pH acidification, or low-oxygen hypoxia; `"both"` computes the climatology once and catches both ends in one pass. |
| `baseline` | `None` | Climatology specification: `None` uses the full input span as `FixedBaseline()`; a 2-tuple `(start, end)` is shorthand for `FixedBaseline(start, end)`; or pass `FixedBaseline`, `DetrendedBaseline`, `MovingBaseline`, `FixedThreshold`, or `ExternalClimatology`. |
| `threshold_method` | `"percentile"` | Threshold rule for climatology baselines: `"percentile"` (Hobday 2016 / Jacox 2020 quantiles) or `"std"` (`mean + std_high * std` / `mean - std_low * std`, using `compat.var_ddof`, default `1`). |
| `pctile_high` | `0.90` | Upper percentile threshold when `threshold_method="percentile"` and `event` is `"high"` or `"both"`. Accepts `[0, 1]` (for example `0.90`) or `(1, 100]` (for example `90`). Ignored when `event="low"`. |
| `pctile_low` | `0.10` | Lower percentile threshold when `threshold_method="percentile"` and `event` is `"low"` or `"both"`. Accepts `[0, 1]` or `(1, 100]`. Must satisfy `pctile_low < pctile_high` when `event="both"`. |
| `std_high` | `1.0` | Positive upper standard-deviation multiplier (`mean + std_high * std`) used when `threshold_method="std"` and `event` is `"high"` or `"both"`. |
| `std_low` | `1.0` | Positive lower standard-deviation multiplier (`mean - std_low * std`) used when `threshold_method="std"` and `event` is `"low"` or `"both"`. |
| `window_half_width` | `None` | Pooling half-width around each calendar step (`+/- w`) when sampling values for climatology and thresholds. `None` resolves to `5` (11-day window) for `"daily"` and `0` for `"monthly"`; must be `>= 0`. |
| `smooth_width` | `None` | Circular moving-average window width across days of year for smoothing climatology and thresholds. `None` resolves to `31` for `"daily"` and `1` (no smoothing) for `"monthly"`; must be `>= 1`. |
| `min_duration` | `None` | Minimum consecutive exceeding steps required to form an event. `None` resolves to `5` for `"daily"` and `1` for `"monthly"`; must be `>= 1`. |
| `max_gap` | `None` | Maximum non-exceeding gap (in steps) merged transitively between consecutive qualifying runs. `None` resolves to `2` for `"daily"` and `0` (no merging) for `"monthly"`; must be `>= 0`. |
| `compat` | `"standard"` | Reference convention preset (`"standard"`, `"m_mhw"`, `"m_mhw_python"`, `"oliver"`, `"heatwaveR"`) or a custom `mx.CompatProfile(...)` instance. |

For `"low"` (`"mcs"`, low pH, low oxygen, low salinity) events, intensity columns (`int_max`, `int_mean`, `int_cum`, `int_max_rel_thresh`, `int_mean_rel_thresh`, `int_cum_rel_thresh`), gridded `intensity_ts` and `intensity_low_ts`, and gridded category series (`daily_category_ts`, `event_category_ts`) are negative, while `int_std`, `int_var`, `rate_onset`, `rate_decline`, and `category_max` are non-negative magnitudes.

### Missing-data and physical-bound safeguards

| Parameter | Default | Options and meaning |
| --- | --- | --- |
| `max_pad_length` | `0` | Maximum internal `NaN` gap (in steps) to linearly interpolate during event detection. Leaves climatology estimation, leading or trailing `NaN`s, and longer runs untouched; `0` turns interpolation off. |
| `min_valid_fraction` | `0.0` | Minimum finite sample fraction (`0.0` to `1.0`) required in a DOY pool to compute climatology and thresholds (for example `0.5` near seasonal sea ice). Sparse DOYs become `NaN` without leaking into neighbors during circular smoothing. |
| `min_valid_count` | `0` | Minimum finite sample count per DOY pool (integer `>= 0`; `0` disables), enforced alongside `min_valid_fraction`. Pass `return_valid_count=True` to `detect(...)` or `compute_climatology(...)` to inspect pre-filter `n_valid` counts for QC. |
| `lower_bound` | `None` | Physical lower limit in the units of `data` (such as `-1.8` for Celsius seawater freezing point, `271.35` for Kelvin SST, or `0.0` for non-negative salinity, `pCO2`, dissolved oxygen, or chlorophyll). Warns if units look Kelvin while `lower_bound` looks Celsius. |
| `bound_policy` | `"flag"` | Rule when `lower_bound` is set: `"flag"` runs normal detection and marks events within `0.05` (or `abs(thresh - clim) <= 1e-6`) with `near_lower_bound=True`; `"mask"` skips steps where `clim <= lb + 1e-9` or `thresh <= lb + 1e-9`; `"floor"` clamps observations, `clim`, and thresholds up to `lower_bound`. |
| `mask` | `None` | Optional boolean mask (`numpy.ndarray`, `xr.DataArray`, or `mx.LazyMask`, `True=keep`, `False=exclude`), also accepted by `compute_climatology(...)`. Default `None` applies no extra masking (only all-`NaN` land pixels are skipped automatically); static spatial masks drop `False` pixels in `0 ms`, and time-varying `LazyMask` or Dask masks evaluate lazily within `memory_limit`. |
| `region` | `None` | Optional spatial subset mapping dim -> `[min, max]` (`lon` uses `[west, east]`, e.g. `{"lat": [-35, -25], "lon": [145, 160]}`); auto-matches `lat`/`latitude`, `lon`/`longitude`, and `depth`/`lev`, converts `0-360°`/`-180-180°`, and wraps across `180°`/`0°` (e.g. `lon: [170, -170]`). Slices before tiling, and pre-slices matching `DataArray` masks (including alias dim names and lazy `config.yaml` `mask.aux` inputs) the same way. |

### Optional explicit masking (`mx.build_mask`)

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
| `return_daily_category_ts` | `True` | Include signed `int8` Hobday (2018) category grid `daily_category_ts` (`+1` to `+4` for high, `-1` to `-4` for low, `0` non-event, `-128` land/missing). |
| `return_event_category_ts` | `False` | Include signed `int8` grid `event_category_ts` filling every step of each event with that event's peak category. |
| `working_dtype` | `"auto"` | Precision of input tile buffers passed to Rust (`"auto"`, `"float32"`, `"float64"`). `"auto"` uses `float32` buffers when input data or raw CF encoding is `float32`/`float16`/`int16`/`uint16` and accumulates internally in `f64`. |
| `clim_dtype` | `"float64"` | Storage dtype for `clim`, `thresh_high`, and `thresh_low`: `"float64"` or `"float32"` (`"float32"` halves climatology disk size and write time, useful for 4D `MovingBaseline` cubes). |
| `intensity_dtype` | `"float64"` | Storage dtype for `intensity_ts`, `intensity_high_ts`, and `intensity_low_ts`: `"float64"` or `"float32"` (halves intensity array RAM and file size). |
| `events_dtype` | `"float64"` | Storage dtype for floating-point event metric columns (`int_max`, `int_mean`, `int_cum`, rates, `p_*`): `"float64"` or `"float32"` (~40–50% smaller Parquet and faster downstream scans). |
| `align_time` | `"exact"` | Mask/auxiliary coordinate alignment mode: `"exact"` (default, strict) or `"date"` (auto-aligns `time`-like dim names such as `valid_time` vs `time`, matches 12:00 vs 00:00 by calendar date, and tolerates `float32`/`float64` spatial coordinate rounding while still rejecting calendar date shifts). |
| `memory_limit` | `"auto"` | Memory budget for spatial tile sizing: `"auto"` (80% of available RAM, floored at 512 MiB; respects Linux `MemAvailable`, cgroups, Slurm `$SLURM_MEM_PER_NODE` / `$SLURM_MEM_PER_CPU`, and PBS `$PBS_RESC_MEM`), integer bytes, or a string such as `"512MB"`, `"4GB"`, `"8GiB"`. Rayon's thread pool also auto-caps to `$SLURM_CPUS_PER_TASK` / `$PBS_NP` / `$NCPUS` / CPU affinity unless `RAYON_NUM_THREADS` is set. |
| `io_strategy` | `"auto"` | File-backed read strategy: `"auto"` picks single-pass time-batched RAM pre-read when `<= 50%` of `memory_limit` (including with time-varying masks), falls back to `"transpose_spool"` for compressed full-frame NetCDF files (`>= 4` tiles) when free disk space is `>= 1.15x` uncompressed size, or `"tile"` otherwise. Pass `"tile"`, `"preread"`, or `"transpose_spool"` to force a strategy. |
| `spool_dir` | `None` | Directory for temporary uncompressed spool strips under `io_strategy="transpose_spool"` (or `"auto"` fallback). Uses a Rust background double-buffered writer with local-FS `posix_fallocate` preallocation and Linux `posix_fadvise(DONTNEED)` page-cache eviction, plus fused streaming read+transpose (`read_spool_strip_into`) and sequential strip caching. When `None`, prefers local node scratch (`$SLURM_TMPDIR`, `$PBS_JOBFS`, `$JOBFS`, `$LOCAL_SCRATCH`, `$LSCRATCH`) if local and having `>= 1.15x` free space, then local `$TMPDIR`/`/tmp`, falling back to `out`'s parent directory (with a warning if on a network mount such as NFS/Lustre/GPFS); cleaned up automatically on completion or error. For multi-baseline runs on the same dataset (e.g. `FixedBaseline` + `MovingBaseline`), wrap the input once with `with mx.open_spool(data, mask=..., spool_dir=..., progress=True) as sp:` and pass `sp` to multiple `mx.detect()` / `mx.compute_climatology()` calls. |
| `out` | `None` | Destination path for single-target output (`.nc`, `.mat`, `.zarr`, `.npz`, `.parquet`, `.feather`, `.csv`). `None` keeps results in memory as a `DetectResult`. |
| `out_format` | `None` | Overrides the `out` extension (if `out` ends in a conflicting known extension, the filename is rewritten to match): `"netcdf"` (`"nc"`, `"nc4"`, `"netcdf4"`), `"mat"` (`"mat73"`, `"matlab"`), `"mat_detectc"` (`"mat_cell"`, `"detectc"`), `"zarr"`, `"npz"` (`"numpy"`), `"parquet"` (`"pq"`), `"feather"` (`"ipc"`, `"arrow"`), `"csv"`, or `"csv_entries"` (`"entries"`). |
| `mat_layout` | `"v73"` | Layout for `.mat` files; both write v7.3 HDF5 with no 2 GB limit. `"v73"` streams grids alongside an `events` struct and CSR `grid_offsets` for O(1) lazy slicing; `"detectc"` buffers an `m_mhw1.0`-style `MHW` cell layout. |
| `clim_out` | `None` | Optional lightweight `.nc`/`.zarr` climatology side output (`seas`, `thresh_high`, `thresh_low`, optional `n_valid`, optional `trend_*`) streamed in the same pass even when `out` is tabular (`.parquet`/`.csv`/`.feather`) or in-memory. Schema matches `mx.compute_climatology()` and `ExternalClimatology.from_dataset()`. |
| `shard` | `None` | Zero-based spatial shard specification (`"auto"`, `"i/N"`, `(i, N)`, or `mx.ShardSpec(i, N)` with `0 <= i < N`), also accepted by `compute_climatology()`, `open_spool()`, `run_from_config()`, and `marine-extremes-run --shard`. `"auto"` detects Slurm job arrays (`SLURM_ARRAY_TASK_ID`), PBS arrays (`PBS_ARRAY_INDEX`/`PBS_ARRAYID` + `PBS_ARRAY_RANGE` or `MX_SHARD_COUNT`), and MPI rank/size (`OMPI_COMM_WORLD_RANK`/`SIZE`, `PMI_RANK`/`SIZE`). Auto-suffixes `out` (and `clim_out`) as `stem.shard_0000_of_0016.ext` unless `zarr_region=True`. |
| `zarr_region` | `False` | Concurrent zero-merge Zarr region writes. Requires `shard=...` and a `.zarr` store pre-initialized via `mx.init_zarr_output(..., shard_count=N)` or `marine-extremes-run config.yaml --init-zarr --shards N` (aligning chunk boundaries to the shard GCD so shards never share chunks). Gridded variables write directly into exclusive regions; events write to companion per-shard Parquet `stem.shard_0000_of_0016.parquet`. |
| `progress` | `False` | Print throttled per-tile progress and ETA to `stderr` (also logged to `logging.getLogger("marine_extremes")`). Structured timing (`io_strategy`, `n_tiles`, `preread_sec`, `io_sec`, `prep_sec`, `compute_sec`, `write_sec`, `total_sec`) is always stored in the returned `result.metadata["timing_breakdown"]` (on-disk metadata reflects pre-finalize tile timing; `.feather` records it in memory only). |

## Baselines

| Baseline class | Arguments and behavior |
| --- | --- |
| `FixedBaseline(start=None, end=None, clim_data=None, clim_time=None, clim_var=None)` | Fixed climatology period (classic Hobday et al., 2016). `start` and `end` default to the full series. Pass `clim_data` (with optional `clim_time` and `clim_var`) to derive climatology and thresholds from an external dataset (such as a CMIP6 historical run applied to SSP projections). |
| `DetrendedBaseline(method="linear", start=None, end=None, fit_period=None, deseasonalize=True)` | Fits per-pixel linear or quadratic OLS trends over `fit_period` (defaults to the full series, ignoring `NaN`s). With `deseasonalize=True`, the trend is fitted jointly with per-DOY seasonal means so partial years and seasonal sea-ice masks do not bias the slope. Subtracts the centered trend while preserving the mean level, then computes fixed climatology on `(start, end)` and stores coefficients in `res.trend`. |
| `MovingBaseline(window_years=31, center=True, boundary="clamp", clim_data=None, clim_time=None, clim_var=None)` | Sliding multi-year climatology window (for example 11-year or 31-year) with bit-exact incremental quantile merging across consecutive years in Rust. `center=True` centers the window symmetrically on each year (`center=False` uses trailing windows). `boundary="clamp"` keeps constant `window_years` width near series edges; `"shrink"` shortens edge windows to available years. Optionally accepts external `clim_data`, `clim_time`, and `clim_var`. |
| `FixedThreshold(threshold_high=None, threshold_low=None, climatology=0.0)` | Explicit constant or spatial thresholds (`float`, `numpy.ndarray`, or `xr.DataArray`) paired with a reference `climatology` (scalar or spatial array), suited to coral bleaching temperature, salinity, pH, `pCO2`, or hypoxia thresholds. |
| `ExternalClimatology(seas, thresh_high=None, thresh_low=None)` | Reuses precomputed `seas`, `thresh_high`, and `thresh_low` arrays or NetCDF/Zarr file paths laid out by `doy`, `(year, doy)`, or `time`. Call `ExternalClimatology.from_dataset(clim_ds)` to build directly from `mx.compute_climatology(...)`. |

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

Setting `out="path"` (or calling `res.save("path")`, `res.to_mat("path")`, or `res.events.save("path")`) infers the format from the suffix (unless `out_format=...` is given) and writes one self-contained target with no sidecar files:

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

### Gridded variables and `DetectResult` fields

Grid-capable outputs (`.nc`, `.mat`, `.zarr`, `.npz`) write the enabled variables below under the root group with CF `long_name`, `units`, and `description` attributes, matching `res = mx.detect(...)`, `mx.open(...)`, and `res.summary()` / `res.events.summary()`. On a 3D surface input `(time, lat, lon)`, `clim`, `thresh_high`, and `thresh_low` are 3D `(lat, lon, doy)` under `FixedBaseline` or `DetrendedBaseline`, and 4D `(lat, lon, year, doy)` under `MovingBaseline` because each year gets its own window; step-by-step grids stay 3D `(lat, lon, time)` (1D for station series, 4D when depth is present).

| Variable / field | Dimensions | Dtype | Meaning |
| --- | --- | --- | --- |
| `clim` | `(*spatial, doy)` or `(*spatial, year, doy)` | `float64` or `float32` | Seasonal climatology per DOY (`1..366`/`365`/`360` or `1..12`), with a `year` axis when `MovingBaseline` is used (precision controlled by `clim_dtype`). |
| `thresh_high` | Same as `clim` | `float64` or `float32` | Upper threshold (percentile, std, or fixed physical cutoff; written when `event` is `"high"` or `"both"`). |
| `thresh_low` | Same as `clim` | `float64` or `float32` | Lower threshold (percentile, std, or fixed physical cutoff; written when `event` is `"low"` or `"both"`). |
| `n_valid` | Same as `clim` | `int32` | Finite observation count contributing to each DOY window (`0` on land/inactive pixels; enabled via `return_valid_count=True`, written to gridded outputs and `clim_out`). |
| `intensity_ts` | `(*spatial, time)` | `float64` or `float32` | Combined Hobday intensity (`value - clim`) inside active high or low events, `0.0` on non-event active steps, and `NaN` on land or missing steps (active exceedance overrides opposite-tail gaps; high wins on gap ties; threshold-relative exceedance is stored in event columns `int_*_rel_thresh`). |
| `intensity_high_ts` | `(*spatial, time)` | `float64` or `float32` | High-tail Hobday intensity (`value - clim`, positive; e.g., MHWs, high salinity, high `pCO2`) inside active high events, `0.0` on non-event steps, and `NaN` on land/missing (written when `event` is `"high"` or `"both"`). |
| `intensity_low_ts` | `(*spatial, time)` | `float64` or `float32` | Low-tail Hobday intensity (`value - clim`, negative; e.g., MCSs, low pH, low oxygen) inside active low events, `0.0` on non-event steps, and `NaN` on land/missing/masked steps (written when `event` is `"low"` or `"both"`). |
| `daily_category_ts` | `(*spatial, time)` | `int8` | Hobday (2018) step severity: `+1..+4` high, `-1..-4` low, `0` non-event, `-128` (`mx.CATEGORY_MISSING`) land/missing via `missing_value_code` attribute (NetCDF `_FillValue` is omitted so `xarray` keeps compact `int8` instead of upcasting to float). |
| `event_category_ts` | `(*spatial, time)` | `int8` | Same severity codes assigned across all steps of an event using its peak signed category (enabled via `return_event_category_ts=True`). |
| `trend_intercept`, `trend_slope_per_step`, `trend_quadratic_per_step2` | `(*spatial)` | `float64` | OLS regression coefficients saved by `DetrendedBaseline` (`res.trend` dataset exposes `intercept`, `slope_per_step`, `quadratic_per_step2`). |
| `grid_offsets` | `(n_pixels + 1,)` | `int64` | Internal CSR row offsets written into `.nc`, `.mat` v7.3, `.zarr`, `.npz`, and `.parquet` for O(1) `res.events.sel(...)` and zero-scan `count_map()`. |

### Event catalog columns

Every format writes `res.events` with the same schema (on-disk spatial columns are omitted for 1D inputs):

| Column | Dtype | Meaning |
| --- | --- | --- |
| `pixel_idx` | `int64` | 0-based flattened index in `spatial_shape` (row-major order). |
| `event_type` | `dictionary<high, low>` | `"high"` for upper-tail extremes (such as MHWs, high salinity, or high `pCO2`/`CO2`) or `"low"` for lower-tail extremes (such as MCSs, low salinity, low-pH acidification, or low-oxygen hypoxia). |
| `<dim>_idx`, `<dim>` | `int32`, coord dtype | Integer index and coordinate value along each spatial/depth dimension in `spatial_dims`. |
| `date_start`, `date_peak`, `date_end` | Date / string | Date-only midnight timestamp (`YYYY-MM-DD 00:00:00`) stored uniformly across in-memory results and saved files: `datetime64[ns]` for Gregorian years `1678` to `2261` (extract years with `.dt.year`, not `.str[:4]`), `datetime64[s]` for Gregorian years outside `1678..2261`, and `"YYYY-MM-DD"` ISO string for non-Gregorian `cftime` calendars. |
| `index_start`, `index_peak`, `index_end` | `int32` | 0-based time-step indices inside `detect_period`. |
| `duration` | `int32` | Number of time steps spanned by the event (`index_end - index_start + 1`). |
| `int_max`, `int_mean`, `int_cum` | `float64` | Peak anomaly (`value - clim` with largest magnitude), mean anomaly, and cumulative anomaly over finite steps in the event; positive for `"high"` events and negative for `"low"` events. |
| `int_std`, `int_var` | `float64` | Non-negative standard deviation and variance of `value - clim` over finite steps in the event (using `compat` `var_ddof`). |
| `int_max_rel_thresh`, `int_mean_rel_thresh`, `int_cum_rel_thresh` | `float64` | Peak, mean, and cumulative anomaly relative to the exceedance threshold (`value - thresh`); positive for `"high"` events and negative for `"low"` events. |
| `rate_onset`, `rate_decline` | `float64` | Positive magnitude of intensity change rate (units per step) from onset to peak (`rate_onset`) and from peak to end (`rate_decline`) for both `"high"` and `"low"` events, using half-step neighbor interpolation when open steps exist outside the event. |
| `category_max` | `int8` | Unsigned peak Hobday (2018) severity category (`1` Moderate, `2` Strong, `3` Severe, `4` Extreme) for both `"high"` and `"low"` events (gridded `daily_category_ts` and `event_category_ts` store `+1` to `+4` for `"high"` and `-1` to `-4` for `"low"`). |
| `p_moderate`, `p_strong`, `p_severe`, `p_extreme` | `float64` | Fraction (`0.0` to `1.0`) of event steps falling in each severity category. |
| `truncated_start`, `truncated_end` | `bool` | `True` when the event reaches step `0` or the final step of `detect_period`. |
| `near_lower_bound` | `bool` | `True` when `lower_bound` is set and any event step has value or threshold within `0.05` of `lower_bound`, or `abs(thresh - clim) <= 1e-6`. |

## Standalone and HPC cluster sharding

Each `marine-extremes` process parallelizes across cores on one node with Rayon shared-memory threading, while multi-node cluster scaling uses native **zero-communication spatial sharding** (no MPI collective communication).

### Automatic host and scheduler awareness

With defaults (`memory_limit="auto"`, `spool_dir=None`), `marine-extremes` adapts automatically to standalone workstations, containers, and HPC batch nodes:

- **Memory budget (`memory_limit="auto"`):** Uses 80% of available RAM (floored at 512 MiB), taking the minimum of `/proc/meminfo` `MemAvailable`, Linux cgroup limits, Slurm (`$SLURM_MEM_PER_NODE`, `$SLURM_MEM_PER_CPU * cpus`), and PBS (`$PBS_RESC_MEM`).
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
  --clim-out outputs/clim.nc \
  --delete-shards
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
    delete_shards=True,
)
```

`merge_shards` / `marine-extremes-merge` validates shard completeness (no missing or duplicate indices), matching `shard_config_hash`, grid coordinates, and contiguous spatial coverage before atomically writing the merged target (and optionally deleting shard files only after atomic replacement). For `.parquet`, merging streams row groups in O(1) RAM, stitches CSR `grid_offsets`, and merges cached footer summaries in O(1).

### Workflow B: Zarr zero-merge concurrent region writes

When `out` is a `.zarr` store, pre-initialize the full grid once so chunk boundaries along the outer spatial axis align strictly to the GCD of all shard widths (guaranteeing zero chunk sharing and zero lock contention across concurrent nodes):

```bash
# 1. Pre-initialize once on login/head node (or mx.init_zarr_output(..., shard_count=16))
marine-extremes-run config.yaml --init-zarr --shards 16

# 2. Launch concurrent shards writing directly into their exclusive Zarr regions
marine-extremes-run config.yaml --shard auto --zarr-region

# 3. Optional: merge the companion per-shard event Parquet files (stem.shard_0000_of_0016.parquet)
marine-extremes-merge "outputs/oisst.shard_*_of_0016.parquet" -o outputs/oisst_events.parquet --delete-shards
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
  --wrap='marine-extremes-merge "outputs/events.shard_*_of_0016.parquet" -o outputs/events.parquet --clim-out outputs/clim.nc --delete-shards'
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
