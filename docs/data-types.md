# Data Types, Missing Values and Storage Conventions

[中文版](data-types.zh-CN.md) · [API Reference](reference.md) · [README](../README.md)

This document records the exact numeric types, missing-value codes and cross-format storage rules used by `marine-extremes`. All saved outputs keep these encodings stable so NetCDF, Zarr, Parquet, Feather, MAT, NPZ and CSV files can be read directly by `mx.open()`, `xarray`, `pyarrow` and MATLAB without hidden type casts.

---

## 1. Input, compute and output precision pipeline

Every detection run separates input decoding, working buffers, kernel arithmetic and on-disk storage into four stages. `mx.plan()` reports `decoded_dtype` and `working_dtype`. Detection records all four dtypes in `result.metadata`.

| Stage | Metadata / parameter | Default | Options | Role |
| --- | --- | --- | --- | --- |
| CF decoding | `decoded_dtype`, `decode_policy` (`"cf-packed-float64-v2"`) | `float64` (packed) / native dtype (unpacked) | Internal policy | Applies NetCDF/Zarr `valid_range`, `_FillValue`, `scale_factor` and `add_offset` in `float64` before any downcast. |
| Input working buffer | `working_dtype` | `"float32"` | `"float32"`, `"float64"`, `"auto"` | Controls tile buffers, RAM pre-reads and `transpose_spool` strips. `"float32"` halves buffer and spool size. `"float64"` preserves double precision after decoding. `"auto"` uses `float32` if the array or its storage encoding is `int16`, `uint16`, `float16` or `float32`, and `float64` otherwise. |
| Detection kernel | `compute_dtype` | `"float64"` | Always `float64` | Quantiles, smoothing, OLS detrending, Hobday intensities, variances and onset/decline rates always accumulate in 64-bit floating point inside Rust. |
| Output storage | `clim_dtype`, `intensity_dtype`, `events_dtype` | `"float64"` | `"float64"`, `"float32"` | Controls on-disk precision of climatology/threshold grids, intensity grids and floating-point event columns. Setting `"float32"` halves storage size after `float64` computation completes. |

Rounding an already rounded `float32` array back up to `float64` cannot recover lost threshold ties. If you need exact `float64` threshold parity on packed NetCDF/Zarr files, pass `working_dtype="float64"` directly on the raw files (or when creating a reusable `open_spool` / `cache_dir`).

In the [global OISST check](../benchmarks/oisst-8core/README.md), `float64` with `compat="m_mhw"` and MATLAB `m_mhw detectc_cpu` each found 4,344,899 heatwaves. Grid cells and both dates matched for 4,344,897 events. One start and one end differed by a day. The separate 500-cell check used predecoded `float32` data and matched 100% of events.

---

## 2. Gridded variable dictionary

Grid-capable outputs (`.nc`, `.zarr`, `.mat` v7.3, `.npz`) and `clim_out` write the variables below. Spatial dimensions follow the input order (`*spatial`).

| Variable | Where written | Dimensions | Dtype | Missing / inactive value | Meaning |
| --- | --- | --- | --- | --- | --- |
| `clim` | Primary gridded output | `(*spatial, doy)` or `(*spatial, year, doy)` | `clim_dtype` (`float64` default) | `NaN` | Seasonal climatology (`doy` = `1..366`/`365`/`360` daily or `1..12` monthly; `year` added for `MovingBaseline`). |
| `seas` | `clim_out`, `compute_climatology()` | Same as `clim` | `clim_out`: `clim_dtype` (default `float64`) | `NaN` | Seasonal climatology. `compute_climatology()` always returns `float64` and takes no `clim_dtype` argument. |
| `thresh_high`, `thresh_low` | Primary grid & `clim_out` | Same as `clim` | `clim_dtype` (`float64` default) | `NaN` | Upper and lower threshold curves for enabled directions. |
| `n_valid` | Primary grid & `clim_out` (`return_valid_count=True`) | Same as `clim` | `int32` | `0` | Finite sample count contributing to each DOY window (`0` on land or masked cells). |
| `intensity_ts` | Primary grid (`return_intensity_ts=True`) | `(*spatial, time)` | `intensity_dtype` (`float64` default) | `NaN` (land/missing), `0.0` (non-event active step) | Combined Hobday intensity (`value - clim`) inside active high or low events. |
| `intensity_high_ts`, `intensity_low_ts` | Primary grid (`return_intensity_ts=True`) | `(*spatial, time)` | `intensity_dtype` (`float64` default) | `NaN` (land/missing), `0.0` (non-event active step) | `value - clim` for each direction, including finite observations in merged gaps. |
| `daily_category_ts` | Primary grid (`return_daily_category_ts=True`) | `(*spatial, time)` | `int8` | `-128` (`mx.CATEGORY_MISSING`) | Hobday (2018) step category: `+1..+4` high, `-1..-4` low, `0` outside events or on uncategorized gap days, `-128` land/missing. |
| `event_category_ts` | Primary grid (`return_event_category_ts=True`) | `(*spatial, time)` | `int8` | `-128` (`mx.CATEGORY_MISSING`) | Peak signed category repeated across all steps of each event (`0` non-event, `-128` land/missing). |
| `anomaly_ts`, `standardized_anomaly_ts` | Primary grid (`return_diagnostics=True`) | `(*spatial, time)` | `intensity_dtype` (`float64` default) | `NaN` | Observed anomaly and standardized anomaly (`ddof=0`) prior to gap padding and lower-bound handling. |
| `valid_ts`, `exceedance_high_ts`, `exceedance_low_ts`, `event_high_ts`, `event_low_ts` | Primary grid (`return_diagnostics=True`) | `(*spatial, time)` | `int8` | `0` | Binary step flags (`0` or `1`) for validity, threshold exceedance and merged event membership. |
| `trend_intercept`, `trend_slope_per_step`, `trend_quadratic_per_step2` | Primary grid & `clim_out` (`DetrendedBaseline`) | `(*spatial)` | `float64` | `NaN` | Per-pixel OLS trend coefficients (`clim_out` also writes internal `trend_*` replay columns). |
| `grid_offsets` | `.nc` (`/events`), `.zarr` (`events/`), `.mat` v7.3, `.npz`, `.parquet` metadata | `(n_pixels + 1,)` | `int64` | None (monotone offsets) | CSR row pointers mapping flattened `pixel_idx` to contiguous event slices. |

---

## 3. Missing values (`NaN`, `-128`, `0`) and incomplete sharded Zarr stores

Three distinct missing/inactive encodings are used intentionally across gridded variables:

1. **`NaN` (floating-point grids)**: Used for land, masked steps and insufficient climatology pools in `clim`/`seas`, `thresh_*`, `intensity_*`, `anomaly_*` and `trend_*`. Active non-event steps in `intensity_*` are `0.0`, not `NaN`.
2. **`-128` (`mx.CATEGORY_MISSING`, `int8` category grids)**: Both `daily_category_ts` and `event_category_ts` use `-128` for land and missing steps and carry the attribute `missing_value_code = -128`. On a valid merged-gap day below category 1, `daily_category_ts` is `0`, the corresponding `event_high_ts` or `event_low_ts` is `1`, and `event_category_ts` retains the signed peak category.
   - **NetCDF4**: `_FillValue` is intentionally omitted on `int8` and `int32` variables so `xarray.open_dataset()` preserves compact `int8`/`int32` arrays instead of auto-upcasting them to `float32`/`float64` on read.
   - **Zarr**: `int8` category arrays keep `fill_value = 0` for the same `xarray.open_zarr()` dtype preservation, and empty/land tiles explicitly write `-128` during detection.
3. **`0` (`int32` counts and `int8` diagnostic flags)**: Used for inactive/land cells in `n_valid` and for false/inactive steps in `valid_ts`, `exceedance_*_ts` and `event_*_ts`.

### Unfinished sharded Zarr stores

Pre-initialized Zarr region stores (`--init-zarr` / `init_zarr_output`) record shard completion markers under `.mx_shards/`. Until a shard completes, its uninitialized chunks retain Zarr's array `fill_value` (`NaN` for floats, `0` for `int8`/`int32` — **not** `-128` for unwritten category chunks).

- `mx.open(store)` checks `.mx_shards/` and raises an error if any shard is missing or unverified.
- Opening an incomplete store directly with `mx.open(store, allow_incomplete=True)` or `xr.open_zarr(store)` exposes unwritten chunks as `0` in `daily_category_ts` / `event_category_ts`. Check `.mx_shards/` or finish all shards before scientific aggregation.

---

## 4. Event catalog cross-format encoding

`int_mean` and `int_cum` include finite anomalies in merged gaps. These can reverse the sign of the mean or sum. Use `event_type` to identify high and low events.

For negative years the sign applies to the entire `YYYYMMDD` value: `-0050-01-02` is stored as `-500102`. To sort chronologically, use the decoded dates from `mx.open()`; numeric order reverses days within a negative year. The reader also recognizes older files that used `year * 10000 + month * 100 + day` (e.g. `-499898` for the same date). Nonnegative dates keep their existing encoding.

Every format represents the same logical schema (`res.events`), with format-native physical encodings transparently decoded by `mx.open()` and `mx.open_shards()`:

The `detectc` cell matrices use `float64` throughout. NPZ prefixes each event column with `event__`, for example `event__duration`.

| Field group | In-memory / Parquet / Feather | NetCDF4 (`/events`) | Zarr (`events/`) | MATLAB v7.3 (`.mat`) | MATLAB `detectc` (`.mat`) | NPZ (`.npz`) | CSV (`.csv`) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `pixel_idx` | `int64` | `int64` | `int64` | `int64` | Omitted (cell grid position) | `int64` | Decimal integer |
| `event_type` | Arrow dictionary in memory and Parquet, UTF-8 `string` in Feather | `int8` (`+1` high, `-1` low) | `int8` (`+1` high, `-1` low) | `int8` (`+1` high, `-1` low) | Last column of each `MHW` cell, `+1` high or `-1` low | `int8` (`+1` / `-1`) | `"high"` / `"low"` |
| `date_start`, `date_peak`, `date_end` | `timestamp[ns]` (1678–2261), `timestamp[s]` (other Gregorian), UTF-8 `"YYYY-MM-DD"` (`cftime`) | `int32` `YYYYMMDD` | `int32` `YYYYMMDD` | `int32` `YYYYMMDD` | Only `mhw_onset` and `mhw_end` as `YYYYMMDD` | `int32` `YYYYMMDD` | `"YYYY-MM-DD"` |
| `index_*`, `duration`, `<dim>_idx` | `int32` | `int32` | `int32` | `int32` | `mhw_dur` and 1-based `<dim>_loc` | `int32` | Decimal integer |
| Floating-point metrics (`int_*`, `rate_*`, `p_*`) | `events_dtype` (`float64` default, optional `float32`) | `events_dtype` | `events_dtype` | `events_dtype` | `int_max`, `int_mean`, `int_std`, `int_cum` | `events_dtype` | Decimal float |
| `category_max` | `int8` (`1..4`, unsigned) | `int8` (`1..4`) | `int8` (`1..4`) | `int8` (`1..4`) | Peak category | `int8` (`1..4`) | `1`–`4` |
| `truncated_*`, `near_lower_bound` | `bool` | `int8` (`0`/`1`) | `bool` | `uint8` (`0`/`1`) | Omitted | `bool` | `True` / `False` |
| String spatial coords (e.g. station ID) | UTF-8 string | Fixed-width `S1` char array (`utf-8`) | UTF-8 string array | Skipped in `/events` (warning) | Omitted | Unicode array | Plain string |
| `grid_offsets` CSR index | Parquet file metadata (zlib-compressed counts) / omitted in Feather | `/events/grid_offsets` (`int64`) | `events/grid_offsets` (`int64`) | `/grid_offsets` (`int64`) | `/grid_offsets` (`int64`) | `grid_offsets` (`int64`) | Omitted |

---

## 5. Minimal reading examples (Python & MATLAB)

### Python: recommended `mx.open()` and direct `xarray` / `pyarrow`

```python
import numpy as np
import xarray as xr
import pyarrow.parquet as pq
import marine_extremes as mx

# 1. Recommended: uniform decoding of grids, events, CSR index and metadata
with mx.open("outputs/oisst_mhw.nc") as res:
    df = res.events.sel(lat=-42.0, lon=150.0)
    cat = res.daily_category_ts  # int8, -128 marks land/missing

# 2. Direct xarray read: mask -128 explicitly when computing category statistics
with xr.open_dataset("outputs/oisst_mhw.nc") as ds:
    cat = ds["daily_category_ts"]
    ocean_cat = cat.where(cat != mx.CATEGORY_MISSING)  # keeps 0 and +-1..+-4
    # Categorized heatwave days (>= Moderate); merged gap days have daily_category_ts == 0.
    # For full merged event membership (including gap days), enable return_diagnostics=True and sum ds["event_high_ts"].
    n_cat_mhw_days = (cat > 0).sum("time").where(ocean_cat.notnull().any("time"))

# 3. Direct Parquet read (event catalog only)
table = pq.read_table("outputs/oisst_mhw.parquet", columns=["event_type", "date_start", "duration", "int_max"])
```

### MATLAB: NetCDF4 and `.mat` v7.3 / `detectc`

```matlab
% 1. Read gridded fields from NetCDF4 (dimensions are reversed relative to Python)
clim = ncread('outputs/oisst_mhw.nc', 'clim');
cat  = ncread('outputs/oisst_mhw.nc', 'daily_category_ts');  % int8
valid_ocean = (cat ~= int8(-128));
% Categorized heatwave days (>= Moderate); for full merged event days including gaps,
% write with return_diagnostics=True and sum ncread(..., 'event_high_ts') instead.
cat_mhw_days = sum(cat > 0, 1);  % time is the first dimension in MATLAB
cat_mhw_days(~any(valid_ocean, 1)) = NaN;

% 2. Read event columns from NetCDF4 /events group
ev_type = ncread('outputs/oisst_mhw.nc', '/events/event_type'); % +1 high, -1 low
d_start = ncread('outputs/oisst_mhw.nc', '/events/date_start'); % int32 YYYYMMDD
int_max = ncread('outputs/oisst_mhw.nc', '/events/int_max');

% 3. Read MATLAB v7.3 output (mat_layout="v73") via h5read
% The v7.3 writer pre-transposes grids. h5read returns time last, ncread returns it first.
int_ts = h5read('outputs/oisst_mhw.mat', '/intensity_ts');
ev_dur = h5read('outputs/oisst_mhw.mat', '/events/duration');

% 4. Read m_mhw-compatible output (mat_layout="detectc")
S = load('outputs/oisst_detectc.mat');  % contains MHW cell array
```
