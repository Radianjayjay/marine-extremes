# Changelog

All notable changes to `marine-extremes` are documented in this file.

## [1.0.0] - 2026-12-30

Stable `1.0.0` release consolidating all scientific hardening, data-safety, sharding/resumability, execution planning, and documentation improvements from `1.0.0rc1`–`1.0.0rc3`, plus final pre-release hardening:

- **Time-only multi-file concatenation and static-field checks**: NetCDF and Zarr globs and path lists concatenate only non-overlapping time ranges on a single grid (assemble spatial/depth tiles first). Small coordinate rounding differences trigger a warning and use the earliest available coordinates through a shared eligibility predicate across fast and fallback readers; static coordinate units are checked before loading and conflicting repeated static fields fail clearly instead of filling missing cells across files.
- **Parquet chunk-invariant digest v3, bounded-memory verification & safe merge**: Upgraded Parquet content digest to v3 (chunk-boundary independent, separating seconds and fractional nanoseconds), switched CSR verification to bounded-memory streaming monotonic-run checking (verified on 25.92M-pixel global OSTIA shards at ~290 MiB PSS), required digests on modern shards (`provenance_schema=3`), enforced streaming integrity verification and merged-file digest emission in `merge_shards()` prior to publication or `delete_shards=True`, scoped exclusive output lock ownership to `(pid, tid, target)`, and recorded relative shard companion `clim_out` paths relative to the shard parent directory.
- **Masking, precision, subsecond timestamps & Rust safety**: Fixed `np.ma.MaskedArray` boolean inversion and numeric pixel-fraction denominators in `build_mask()`, aligned custom time-dimension inference between `align_time="exact"` and `"date"`, preserved signed-year and microsecond `cftime` timestamps across multi-file inputs and all five output formats, switched Rust standard-deviation climatology to shifted-origin accumulation (verified to `2.19e-16` relative error on `1.14e11 J/m2` ORAS5 OHC), added empty-plan rejection and checked fallible allocations in Rust baseline plans, added configurable read-worker timeouts (`MX_MCP_READ_TIMEOUT`) and pool recovery in the MCP server, and fixed `docs/config-builder.html` validation and bilingual documentation.

## [1.0.0rc3] - 2026-12-29

- Preserved observations across heterogeneous NetCDF and Zarr files, checked units on explicitly named time axes and bounded coordinate reads for time-series mosaics.
- Aligned list and array thresholds on wrapped longitude grids and made regional shard validation consistent for external climatologies.
- Reused the publication cleanup pass for split outputs and refreshed target lists when reusing a directory lock.
- Updated the spool cache format to version 5. Rebuild older caches. Full directory fingerprints now reject nested directory symlinks to avoid stale cache hits.
- Fixed lower-bound masking for single-precision inputs and retained crossed and tied threshold checks in both directions.
- Added optional MCP path restrictions (`--allow-root`, `MX_MCP_ALLOWED_ROOTS`) and reuse of one read-only worker. Minimal shard provenance skips Zarr chunk scans. Full provenance and persistent cache validation still check chunks.

- Kept lazy `float64` CF unpacking (`cf-packed-float64-v2`) while defaulting `working_dtype` to `"float32"` across detection, climatology, planning, spooling, sharding and MCP to halve buffer and spool footprint (`clim_dtype`, `intensity_dtype`, `events_dtype` and kernel `compute_dtype` remain `float64`). Explicit `"float64"` provides lossless double-precision input buffers and `"auto"` retains input-dependent precision.
- Added tolerance-based merging (`1e-4`, bounded by `0.1 * min_step` on 1D axes) for multi-file floating-point coordinate rounding drift (e.g. ORAS5 curvilinear grids across 1974), keeping static `data_vars` strict and verifying global timestamp ordering.
- Prevented silent fallback from `transpose_spool` to slow `tile` mode on severe spool disk shortages (raising `OSError` and reporting `feasible=False` with `spool_root` details in `mx.plan()`), and aligned `planning._scratch_path` with `runtime.resolve_spool_root`.
- Added NetCDF output layouts by input time span, year, month or latitude rows with bounded-batch single-pass event fan-out (`K <= 16`), preserving cross-period events and previewing counts, filenames and staging footprint in dry-run.
- Added bounded 1 MiB sequential read buffering (`buffer_size=1 << 20`, `pre_buffer=False`) for streaming Parquet event reads.
- Added bilingual data-type, missing-value and cross-format storage guides (`docs/data-types.md`, `docs/data-types.zh-CN.md`).

## [1.0.0rc2] - 2026-12-27

Second release candidate of `marine-extremes 1.0.0`, closing all 28 Must-Fix, 17 Should-Fix, and 4 Nice-to-Have findings from the full-codebase audit of `1.0.0rc1`.

### Hardened & Fixed
- **Zarr sharding, resume & atomic publication safety (`api.py`, `io/common.py`, `io/zarr.py`, `sharding/`)**: Removed wildcard companion deletion on Zarr reinitialization; required explicit coordinator-level `init_zarr_output(..., resume=True)` for config rotation (staging all manifests before atomic publish and rejecting ordinary/legacy Zarr overwrites); invalidated stale shard completion markers and acquired exclusive shard locks before rewriting; verified full `shard_config_hash`, output dtypes/arrays, and per-shard `clim_out` root metadata on both file and Zarr resume; shared strict marker+SHA-256 verification between `mx.open()` and resume; tightened Zarr ownership checks against foreign stores; serialized overlapping paired publishes before rollback; stripped region-only shard keys when exporting standalone copies via `DetectResult.save()`; aligned `init_zarr_output()` root `working_dtype` with promoted external-reference precision.
- **Science, detrend replay, calendars, masks & memory planning (`baselines.py`, `calendar.py`, `masking.py`, `parameters.py`, `planning.py`, `runtime.py`, `config.py`, `execution.py`, `src/py_plans/`)**: Included decoded epochs and coordinate attrs in in-memory reference hashes; preserved original fitting `working_dtype` during automatic detrend replay and rejected mismatched detrend models or corrupted active-row replay parameters; reused shared CF lat/lon role checks for curvilinear masks (`TLAT`/`TLONG`); cross-checked `datetime64` and `cftime` calendar metadata consistently; sized seasonal/moving `ExternalClimatology` buffers and deducted resident `compute_climatology()` outputs before tile sizing; shared lazy `_TileLayout` between `mx.plan()` and `mx.detect()`; honored target calendars in external moving `compute_climatology()`; fixed `run_from_config()` honoring YAML `resume: true`, scheduler CPU affinity division, and Rust optional detrend replay export.
- **Geography, catalog pushdown, CSV & Zarr packed decoding (`geography.py`, `catalog.py`, `streaming.py`, `spool.py`, `io/{netcdf,sinks,tabular}.py`, `result.py`)**: Deleted process-global `_COORD_ROLE_REGISTRY` and persisted CF roles across all metadata-bearing formats; recognized units-only CF longitude (`degrees_east`) without `axis="X"`; split contiguous CSR runs by `chunk_rows` and pushed column projection through `EventStore` / `_ShardStore`; fixed CSV reserved-column dtype mapping, numeric-looking station IDs (plus public `mx.open(..., dtype=..., keep_default_na=...)`), and bounded-memory chunked CSV reading; moved Zarr `valid_range` masking to the packed domain; reserved backend storage names (`grid_offsets`, `events`) and supported mapped `sel(coord_<dim>=...)` selectors; unified parallel-reader memory budgeting across parent + workers + IPC buffers.
- **Parity validator, builder & release CI (`benchmarks/verify_parity.py`, `docs/config-builder.html`, `.github/workflows/release.yml`)**: Added multi-axis grid tiling, auxiliary coordinate and decoded time-epoch checks, non-empty grid evidence enforcement, input-overlap protection for `--json`, nonzero-shard CSR rebasing, unbiased Algorithm R reservoir sampling for `p95_abs_diff`, full-interval seam-preserving `--level spot`, and streaming CSV comparison; fixed one-sided percentile `null` emission and provenance descriptions in `config-builder.html`; fixed macOS runner architecture matching and added unpacked `sdist --locked` rebuild verification in `release.yml`.

## [1.0.0rc1] - 2026-12-27

First release candidate of `marine-extremes 1.0.0`. This release focuses on scientific hardening, data-safety and resumability, execution planning, and reproducible builds. No cluster benchmark numbers for `1.0.0rc1` are claimed here; historical `0.1.7` / `0.2.3` / `0.2.5` figures remain in `benchmarks/README.md` with their original versions and dates.

### Breaking / Behavioral Changes & Migration
- **Cache identity bumped (`format > 3`) and pinned decode policy (`decode_policy="cf-packed-validity-v1"`)**: Spool manifests from v0.2.x are rejected and never reused. Existing `cache_dir` entries must be rebuilt.
- **Legacy detrended climatologies rejected**: Applying a legacy or incomplete detrended climatology to raw data, or using invalid `trend_time_origin` / `trend_scale`, now raises a clear error instead of silently producing shifted anomalies. Recompute detrended climatologies with `1.0.0rc1` (versioned detrend replay, `S09`).
- **Legacy unverified sharded Zarr warning**: Existing Zarr stores without `.mx_shards/` completion markers are treated as legacy/unverified; new multi-shard Zarr region writes require and maintain completion markers (`I03`).
- **Stricter input validation**: Inputs now enforce `S07` explicit supported calendars, `S08` temperature unit conflict detection, `S10` strict integer/percentile pre-coercion validation, `I05` duplicate YAML/JSON key rejection, `G02` reserved event-column disambiguation, and `S05` cross-calendar Feb 29 handling.
- See the dedicated `v0.2.x → v1.0.0 Migration & Compatibility Guide` in `docs/reference.md` / `docs/reference.zh-CN.md` for the full trigger/impact/action table.

### Fixed
- **`S01`** External shrink window is now applied correctly.
- **`S02`** NetCDF/Zarr `valid_range` is handled consistently and in the correct cache order.
- **`S03`** Curvilinear 2D masks are validated correctly.
- **`S04`** Singleton depth identity is preserved across `squeeze_singleton=True`.
- **`S05`** Cross-calendar February 29 dates no longer misalign or fail.
- **`S06`** Mixed-dtype inputs are promoted automatically instead of losing precision.
- **`S07`** Only explicitly supported calendars are accepted; unsupported calendars fail clearly.
- **`S08`** Conflicting temperature units (`K` vs `°C`/`°F`) are detected and rejected.
- **`S09`** Detrended replay carries versioned model metadata so old and new results cannot be silently mixed.
- **`S10`** Strict pre-coercion validation for integer parameters and percentiles (booleans, floats, non-finite values and invalid pairs are rejected).
- **`G01`** Cyclic longitude fixes: antimeridian wrap, periodic endpoints, nearest-point selection and refiltering use circular distance.
- **`G02`** Reserved event-column name collisions are disambiguated with `coord_<dim>`.
- **`G03`** A single Parquet file in a Hive-like directory is read directly and is not mis-parsed as a partitioned dataset.
- **`G04`** CSV station string coordinates retain fidelity on direct read and reopen.
- **`I01`** Foreign output directories are protected and failed writes roll back safely.
- **`I02`** Paired `out` / `clim_out` writes are atomic with rollback on failure.
- **`I03`** Zarr sharded writes maintain `.mx_shards/` completion markers; incomplete stores raise unless `allow_incomplete=True`.
- **`I04`** Detect-time `provenance` metadata is consistent across outputs and shard/reopen paths.
- **`I05`** Duplicate keys in YAML/JSON configuration files are rejected (including nested mapping duplicates).
- **`R01`** Hard memory cap precedence now respects cgroup/PBS/Slurm quotas before the 80% / 512 MiB fallback floor.
- Constant-value climatology windows now return the exact sample value (≤1 ULP vs the v0.2.x `sum / n`) with exact `sd = 0.0`.

### Added
- **`mx.plan()` / `ExecutionPlan`** and CLI `--dry-run [--json]` to preview reading, tiling, memory quotas (R01), cache reuse, and parallel-read strategy without touching data or creating outputs.
- **Multi-file single-tile parallel reader** in the streaming/spool path.
- **Verified shard resume**: CLI `--resume` and Python `resume=True` skip only shards whose completion markers and provenance verify.
- **`provenance="full" | "minimal" | "off"`** to control metadata verbosity.
- **`allow_incomplete=True`** on `mx.open()` to read explicitly marked incomplete sharded Zarr stores when desired.
- **`EventCatalog` query pushdown**: CSR/column projection/single-read-row-group execution plus `query_stats` diagnostics for `.sel()`, `.isel()`, `iter_filtered()` and aggregate queries.
- **`benchmarks/verify_parity.py`**: streaming validator with `count`, `spot`, `event`, and `grid` evidence levels.
- **Reproducible builds**: tracked `Cargo.lock`, `--locked` CI checks, and `manylinux2014` wheel/release workflow guards.

### Verification Note
- Local verification on `1.0.0rc1` covered 883+ Python tests (including property-based tests, an independent scientific oracle, and read-only v0.2.4/v0.2.5 legacy samples), 50 Rust tests with `--locked`, and a `manylinux2014` (`GLIBC_2.17`) wheel plus `sdist --locked` rebuild.
- Remote cluster M6 validation and cross-platform CI runs are pending user-scheduled execution and are not claimed as completed for this RC.

## [0.2.5] - 2026-12-26

Major reliability, multi-file I/O throughput, shard-merge, formal-invariant, and codebase-quality release validated across 7 ocean datasets on a multi-node HPC cluster with 0-diff event parity against `v0.2.4`.

### Performance
- **Single-pass lazy multi-file opening (`streaming.py`)**: Replaced eager `xr.open_mfdataset(combine="by_coords")` with a direct `netCDF4.Dataset` header + bounded-memory static-hash probe (with thread-safe `spawn` parallelism for large file collections and automatic `xarray` fallback for non-standard encodings) backed by `_LazyMultiFileArray(BackendArray)`. On 17,106 daily 0.05° C3S SST files, cold open dropped from `4,060.3 s` (`9.53 GiB` RSS) to **`230.2 s` (`0.33 GiB` RSS, 17.6× faster, 28.9× lower RAM, 11 open FDs)**, and warm re-open runs in **`9.32 s` (435.7× faster)**.
- **Multi-process direct NetCDF4 spooling & Dask chunk alignment (`spool.py`)**: Added a multi-process direct NetCDF4 → Rust `SpoolWriter` fast path for multi-file spools and budget-capped Dask time-batch alignment. On 372 monthly-split daily GLORYS12V1 files (31 yr South China Sea surface), end-to-end detection dropped from `7,229.7 s` (`55.1 GiB` RSS) to **`702.3 s` (`12.57 GiB` RSS, 10.3× faster, 4.3× lower RAM)**; 50-layer GLORYS `open_spool` improved from `901.4 s` to `321.4 s` cold (`2.8×`) and `5.63 s` warm (`197.7 MiB/s`).
- **Chunk-aligned N-D shard merging (`sharding/merge.py`)**: Sub-tiles large gridded shard merges along target `(c0, c1, ...)` NetCDF4/Zarr chunk boundaries within a bounded slab budget (`<= 64 MiB`) with automatic local `$TMPDIR` staging and atomic publish. Merging three 56 GiB global 0.05° OSTIA climatology shards (`3600 × 7200 × 366`) moved from `>3.7 h` timeout failure in `v0.2.4` to reliable completion in **`4,665.9 s` (`77.8 min`)** at **`283 MB` peak child RSS**.
- **Async non-HDF5 writer pipeline (`execution.py`, `io/sinks.py`)**: Overlaps bounded tile writes for Parquet/Feather/CSV/Zarr/NPZ outputs with Rust compute (strictly keeping HDF5-backed NetCDF4/MATLAB sinks synchronous to guarantee libhdf5 thread safety), saving ~50–60 s on global 0.25° ERA5 44-year detrended and moving-baseline runs while preserving 0-diff event counts.
- **Zero-breakage sparse curvilinear & static-mask I/O pruning (`streaming.py`, `execution.py`, `spool.py`)**: Skips completely masked/all-False tiles with zero disk reads and restricts partially active tile/spool reads to the tight active spatial bounding box across `tile`, `preread`, and `transpose_spool` while preserving full curvilinear output grid shapes and CSR indexing. Direct `mx.detect(oras5_372_files, region={"lat":[12,18],"lon":[112,118]})` across 38 tiles completes end-to-end in **`243.1 s`** (`io 147.7 s`, `1,370,766` events 0-diff) with no manual bounding-box pre-cropping.
- **Rust moving-window plans** merge overlapping sample intervals and reuse the deduplicated schedule across tiles within each `mx.detect()` call (`1.18×–1.71×` wall-time speedup on `benchmarks/bench_moving.py` with bit-exact SHA256 event parity).

### Fixed
- **Post-region `squeeze_singleton` ordering (`api.py`, `streaming.py`, `baselines.py`, `masking.py`, `config.py`, `sharding/region.py`)**: Defers singleton dimension squeezing until after `region` axis slicing across `detect()`, `open_spool()`, `compute_climatology()`, `run_from_config()`, `init_zarr_output()`, and MCP so calls like `region={"depth": [0.0, 1.0]}, squeeze_singleton="depth"` work directly on multi-layer 4D datasets while validating selected singleton coordinates (including across dimension aliases) and preserving CF horizontal axes.
- **Thread-safe `spawn` multiprocessing in `spool.py`**: Replaced default Linux `fork()` in direct NetCDF4 multi-process spooling with `multiprocessing.get_context("spawn")` (retaining serial fallback), eliminating post-Rayon fork-deadlock risks and Python 3.14 `DeprecationWarning`.
- **Multi-file 4D OOM & optional CF time-bounds tolerance (`streaming.py`)**: Eliminated `open_mfdataset(combine="by_coords")` 153 GiB `MemoryError` on 372-file 75-layer ORAS5 collections (opening all 372 mixed `CONS`/`OPER` files in **`3.41 s` / `125 MB` RSS** and completing 75-layer SCS detection in **`235.3 s` / `0.68 GiB` peak RSS**, `1,370,766` events 0-diff). Optional 1-D MOM time-averaging (`average_T1/T2/DT`) and 2-D CF time-bounds (`time_bnds`, `time_counter_bnds`) that vary across operational/consolidated files now stay on the lazy multi-file fast path while stripping dangling `bounds` metadata, and heterogeneous fallbacks pass `chunks={}` when Dask is available.
- **CF time-auxiliary variable selection (`cf.py`)**: `select_dataset_var(..., var=None)` and `inspect_dataset` now consistently classify MOM/GFDL/CF time-auxiliary variables (`average_T1`, `average_T2`, `average_DT`, `Time_bounds`, `time_bnds`) as auxiliary so datasets like BRAN2023 auto-select `temp` cleanly without raising `Multiple data variables found`.
- **CSR trust-boundary enforcement (`catalog.py`, `sharding/validation.py`)**: Enforced full CSR axioms (`offsets[0] == 0`, monotonic non-decreasing, integer `dtype.kind in ("i", "u")`, `<= INT64_MAX`, exact terminal row match) with O(1) Parquet metadata row counts and pre-rebase validation of global shard offsets before subtraction.
- **Overflow-safe quantile interpolation (`src/quantile.rs`)**: Added `lerp_finite` across sorted and unsorted Type 5/Type 7 quantile paths with explicit `frac == 0.0` / `frac == 1.0` guards so opposite-sign extreme finite inputs never overflow `b - a` to `±inf` or `NaN`.
- **Multi-file spool cache identity (`spool_cache.py`)**: Included backend variable name and indexing keys in multi-file cache fingerprints so renamed variables or sliced selections never collide in persistent spool caches.

### Added
- **Formal invariants & property-based test suite (`docs/invariants.md`, `src/proptests.rs`, `tests/property/`)**: Documented numerical, detection, CSR, sharding, calendar, and I/O invariants plus explicit counterexamples (`F1`–`F4`), backed by Rust `proptest` (47 Rust library tests) and Python `hypothesis` (33 parameterized property tests under `@pytest.mark.property`, 548 total Python tests), plus full 4-node (`112`-core) HPC Wave 1–3 regression parity across all 7 ocean datasets (including `96,548,547` GLORYS 50L, `69,941,682` BRAN 51L, `71,435,537` OISST 4-shard Zarr, and `324,024,484` OSTIA 0.05° 4-shard + native `54.61 GiB` `clim.nc` merge, all `0-diff` vs `v0.2.4`).
- **Benchmark, CI & operational reference docs (`benchmarks/common/`, `.github/workflows/ci.yml`, `pyproject.toml`, `docs/reference*.md`)**: Added shared `benchmarks/common/{synth,runner}.py`, registered `pytest` `--strict-markers` (`unit`, `integration`, `property`, `slow`, `hpc`), added `cargo fmt --check` and Python 3.14 to CI, populated `benchmarks/README.md` with full multi-dataset HPC cluster comparisons, and documented older glibc 2.17 (`numpy<2.3`), `±5`-day baseline buffering, and monthly `doy`/`seas` conventions in `docs/reference.md` and `docs/reference.zh-CN.md`.

### Changed
- **Modularization & slimming**: Split monolithic `src/py_plans.rs` into `src/py_plans/{mod,parsing,events,execution}.rs` and `src/py_plans/plans/{mod,fixed,moving,curves}.rs`, deduplicated `MaskFloat`/`SpoolFloat` macros, and removed ~625 net redundant LOC across `python/marine_extremes/` with zero public API changes.

## [0.2.4] - 2026-12-21

- The project now uses the MIT + NO CLAUDE License (MITNC-1.0). Section 2 excludes Anthropic and related parties and applies to redistributions. Independent users may choose their own tools for their own non-Anthropic purposes. Previously released v0.2.3 remains under MIT.
- The bilingual READMEs, homepage and configuration builder use new project icons.
- Detection algorithms, public APIs and configuration formats are unchanged.

## [0.2.3] - 2026-12-17

- The bilingual homepage compares three OISST sites across three baselines and two percentile pairs. Existing overview links redirect to the homepage.
- The offline builder distinguishes example paths from confirmed inputs and tracks required fields before export.
- Both READMEs link to the interactive examples and separate Slurm submission from the final merge. Detection algorithms are unchanged.

## [0.2.2] - 2026-12-15

- Both READMEs now have dedicated overview and config builder buttons.
- The bilingual overview now shows daily OISST results, a local 0.2.1 benchmark, a no-file demo and examples for annual statistics, compound events and cluster workflows.
- The offline config builder adds beginner and expert views, temperature presets, local YAML import, consistency checks, size estimates, Python readback examples and an assistant prompt. Detection algorithms are unchanged.
- The builder blocks incomplete mask and bound settings and preserves small numbers in YAML read by Python.

## [0.2.1] - 2026-12-14

- Both READMEs now link directly to the live overview and config builder immediately below the project title.
- The two standalone pages follow the browser's preferred supported language. Manual choices carry over between hosted pages when browser storage is available.
- Fixed the config builder overwriting a saved language with English during startup. Detection algorithms and output formats are unchanged.

## [0.2.0] - 2026-12-14

This release adds reusable input caches, spatial sharding, diagnostics and compound event analysis. Global 1° OISST events, grid indexes and climatology matched `v0.1.18`. Direct queries of two existing 0.25° shards matched all 123,147,177 reference events.

### Added
- MCP `inspect_dataset` reports `recommended_freq` for compatible daily or monthly coordinates. Short, missing or irregular time axes return `null` with guidance in `notes`.
- Optional per-step diagnostics via `return_diagnostics=True`, seasonal harmonic fitting with `mx.fit_seasonal`, paired analyses with `mx.compound_events`, coordinate-based nearest selection for auxiliary-coordinate grids, and optional diagnostic plotting (`marine-extremes[plot]`).
- `EventCatalog.iter_filtered()` streams matches. Use `aggregate()` for yearly, seasonal and regional summaries, `count_map()` for filtered maps and `annual_count_trend()` for slopes over observed years. MCP `summarize_result` supports grouped statistics.
- Saved experiment metadata includes normalized thresholds, detection period, package version and source fingerprints. Shards and initialized Zarr stores validate the same science settings.
- MCP `query_events` and `summarize_result` accept complete Parquet shard sets as a glob, directory or list via `result_path`. Unfiltered count-only queries use the index.
- The bilingual config builder generates run and query instructions for the selected shard and Zarr mode. It flags conflicting cache and shard options before export.
- `mx.open_spool(..., cache_dir=...)` and `mx.detect(..., cache_dir=...)` retain validated uncompressed strips for reuse across runs. A full cached handle can also feed aligned Zarr region writes.
- `mx.open_shards(...)` queries complete Parquet shard sets through the existing event catalog without writing a merged file.
- **HPC scheduler & host auto-awareness (`runtime.py`, `src/lib.rs`)**: `resolve_spool_root` prioritizes node-local high-speed scratch (`$SLURM_TMPDIR`, `$PBS_JOBFS`, `$JOBFS`, `$LOCAL_SCRATCH`, `$LSCRATCH`, then `$TMPDIR`/`/tmp`); `memory_limit="auto"` respects Slurm (`$SLURM_MEM_PER_NODE`, `$SLURM_MEM_PER_CPU`) and PBS (`$PBS_RESC_MEM`) quotas alongside cgroups and `MemAvailable`; `configure_runtime_threads` / `_core.configure_threads` caps Rayon threads to `$SLURM_CPUS_PER_TASK` / `$PBS_NP` / `$NCPUS` / CPU affinity unless `RAYON_NUM_THREADS` is set.
- **Zero-communication spatial sharding (`sharding/`, `api.py`, `config.py`, `baselines.py`)**: Added 0-based `shard` (`"auto"`, `"i/N"`, `(i, N)`, `ShardSpec`) across `detect()`, `compute_climatology()`, `open_spool()`, `run_from_config()`, `mcp_server`, and `marine-extremes-run config.yaml --shard auto` (auto-detecting Slurm job arrays, PBS job arrays, and MPI ranks). Outputs are auto-tagged `stem.shard_XXXX_of_YYYY.ext` with embedded `shard_config_hash` and pixel bounds.
- **Lossless shard merging (`mx.merge_shards`, `marine-extremes-merge`)**: Streaming merge for Parquet (batched event reads, grid-sized CSR index and combined footer summaries), NetCDF (full grids, `/events`, and companion `clim_out`), Zarr, Feather, and CSV with strict completeness, config-hash, schema, and coordinate validation plus optional `delete_shards=True`.
- **Zarr zero-merge concurrent region writes (`mx.init_zarr_output`, `--init-zarr --shards N`, `--zarr-region`)**: Pre-initializes a full-grid `.zarr` store whose outer chunk size divides every shard width (GCD-aligned) so concurrent HPC array jobs write disjoint chunks without lock contention, paired with lightweight per-shard Parquet event outputs.
- **Rust spool & in-place masking kernels (`src/spool_io.rs`, `src/mask.rs`, `src/py_plans/`)**: Added background double-buffered Rust `SpoolWriter` with Linux `posix_fadvise(POSIX_FADV_DONTNEED)` cache eviction, fused streaming `read_spool_strip_into`, Rayon single-pass in-place `apply_mask_inplace` / `aux_any_valid`, and inline Rust tile summary accumulation inside `pack_events`.
- **Engineering guardrails**: Added `ruff` linting config, `cargo clippy --lib -- -D warnings` CI gate, `CONTRIBUTING.md`, `.pre-commit-config.yaml`, and domain-organized test suite (`tests/test_hpc_sharding.py`, `tests/test_runtime_spool.py`, `tests/test_io_grid.py`, `tests/test_io_matlab.py`, `tests/test_io_tabular.py`).

### Changed
- Shared I/O selection and tile execution live in `execution.py`. The `sharding` package shares validation and indexing across direct reads and merges. Rust event packing, parallel execution and masks have separate modules. Progress and `metadata["io_reason"]` explain the selected I/O strategy.
- **Modular codebase layout**: Split monolithic `io_formats.py` into `python/marine_extremes/io/` (`common.py`, `sinks.py`, `netcdf.py`, `zarr.py`, `matlab.py`, `tabular.py`, `npz.py`), split `streaming.py` into `runtime.py` + `spool.py` + `streaming.py`, split Rust `src/lib.rs` and `src/baseline.rs` into `src/array_ops.rs`, `src/py_plans.rs`, `src/spool_io.rs`, and `src/baseline/{mod,window,fixed,detrend,moving,smooth}.rs`, removed unused `docs/assets/`, and moved benchmarks into `benchmarks/`.
- **Feather `event_type` canonical parity (`io/tabular.py`)**: `_FeatherAdapter.open` now restores flattened string `event_type` columns back into the canonical `Categorical(['low', 'high'])` dictionary array matching Parquet, CSV, NetCDF, Zarr, MAT, NPZ, and in-memory catalogs.

### Fixed
- Apply geographic and spatial masks to external reference data when either input uses a spool. Keep paired coordinates even when their names conflict with dimension indexes.
- Decode external time labels using the same calendar rules as the input. Saving a partial diagnostic result now preserves exactly the supplied diagnostic fields.
- Validate external dates, day-of-year ordering and unique year labels before replay. Preserve horizontal coordinates across depth levels and shard boundaries. Reject incompatible Zarr output precisions before writes and prevent integer overflow in seasonal fit options.
- Reject misaligned baseline coordinates, mixed shard precision after lossy cache conversion, and Zarr workers with a different event table dtype. Loaded arrays remain usable when their source files move.
- Use paired latitude and longitude for regional detection and catalog filters on curvilinear and unstructured grids. Preserve those coordinates through climatology shard merges and allow repeat writes to package-owned Zarr climatologies.
- Keep NetCDF compound analysis lazy, compute overlap counts independently of run IDs, and handle unsigned NumPy lags correctly.
- Protect external data, mask and threshold stores during output initialization. Reject existing Zarr region targets and leftover companion shards. Resolve literal bracketed paths before expanding shard globs.
- Distinguish renamed variables in the persistent cache. Older cache entries are ignored. Plain MCP previews use the row index and avoid scanning the full catalog.
- **Moving baseline performance**: Reuse the fixed-baseline calculation for each distinct moving window. Use rank selection for single-tail detection and larger samples. For two tails with up to 33 valid samples, sort once to get both percentiles. The new `benchmarks/bench_moving.py` compares median timings and event-table digests across 12 cases.
- **Spool readback**: Keep small spools eligible for page-cache reuse on Linux. Request eviction only above two thirds of the automatically detected memory budget.

## [0.1.18] - 2026-12-05

Major throughput release targeting large high-resolution grids and moving baselines: eliminates tile-prep copies and double spool transposes, adds local preallocation and sequential strip caching, and accelerates consecutive `MovingBaseline` windows with L1-resident incremental quantile merging.

### Changed
- **Zero-copy active-row execution (`src/lib.rs`, `baselines.py`)**: Added Rayon-parallel `find_active_rows` (with first-element short-circuit and 64-element SIMD chunk scan) and `indexed_rows=True` on `FixedPlan.run_tile`, `FixedPlan.run_detrended_tile`, and `MovingPlan.run_tile` (plus shared-slice `det_data=None` support in `MovingPlan.run_tile`), eliminating Python fancy-index tile compaction copies and shrinking `prep_sec` to near-zero.
- **Time-first spooling, Rust transpose, and sequential strip cache (`src/lib.rs`, `streaming.py`, `masking.py`, `api.py`)**: `TileSpoolStore` now writes time-major batches directly without double transposing, preallocates strip files with `os.posix_fallocate` on native local filesystems (`ext4`, `xfs`, `btrfs`, `tmpfs`, `f2fs` — skipping NFS/FUSE to avoid glibc zero-fill overhead), transposes strips into tile buffers using Rayon-parallel 32x32 cache-blocked `_core.transpose_into`, raises the `open_spool` strip cap to `1 GiB` (`min(1 GiB, max(64 MiB, memory_limit // 12))`), and caches one partially consumed strip cursor so sequential sub-tile reads achieve 1.00x disk I/O without read amplification.
- **Incremental `MovingBaseline` quantile engine (`src/baseline.rs`, `src/quantile.rs`)**: Added compact `MovingDeltas`, lazy-allocated `MovingScratch`, `cmp_finite` NaN-free float comparisons, and L1-resident incremental sorted-multiset merging across consecutive `DirectRuns` + `Percentile` moving windows, preserving 0-ULP bit-exact `raw_seas` and quantile parity (including `clamp`/`shrink`, `Type7`/`Type5`, `WindowDirect`, and `PropagateNan`).

### Fixed
- Guarded `_core.transpose_into` against `usize` overflow on `dst_row_offset + n_copy` via `checked_add`, guarded `push_compressed_runs` against `u16`/`u32` truncation with a safe non-incremental fallback, and validated missing `det_doys` when `MovingPlan.run_tile` uses shared `det_data=None`.

## [0.1.17] - 2026-12-05

Hardening patch for `v0.1.16`: read-only/missing temp-dir resilience in `resolve_spool_root` and `io_strategy="auto"`, stricter Parquet summary footer validation, and minor Rust/logging cleanups.

### Fixed
- Guarded `resolve_spool_root` against read-only temp directories (`os.access(..., os.W_OK)`) and `tempfile.gettempdir()` `OSError`, and moved `resolve_spool_root` inside the `io_strategy="auto"` `try/except OSError` fallback so `detect()` degrades cleanly to `"tile"` with a `UserWarning`.
- Tightened Parquet `marine_extremes_summary` footer validation in `_ParquetAdapter.open` to check `by_event_type`/`by_category_max`/`by_start_year` dicts, required `spatial_counts`/`duration` subkeys, and non-bool numeric/None `max_abs_intensity`.
- Validated `chunk_rows >= 1` upfront in `EventCatalog.summary()` even on cache hits.

### Changed
- Avoided unused per-thread `cbuf` allocation in `FixedPlan::run_tile` when running in shared-slice mode (`clim_data=None`).
- Fixed base-2 throughput label (`MiB/s`) in `TileSpoolStore` progress logs and `$TMPDIR or /tmp` wording in `mcp_server.py`.

## [0.1.16] - 2026-12-04

Faster Rust climatology and moving-baseline engine (bit-exact O(n) quantile selection, compact `DirectRuns` window plans, zero-alloc scratch buffers), local-disk-first spool routing with 3x lower read peak RAM, online and Parquet-cached `summary()`, and `open_spool(..., progress=True)`.

### Added
- `open_spool(..., progress=True)` throttled progress logging (written GiB, throughput MB/s, ETA) matching `detect(..., progress=True)`.
- Online `EventSummaryAccumulator` and Parquet footer metadata (`marine_extremes_summary`) written by `detect(..., out="*.parquet")` and `EventCatalog.save()` / `DetectResult.save()`, making `res.summary()` and `DetectResult.open(...).summary()` O(1) zero-I/O, with a 5-column PyArrow projection fallback for older Parquet files.
- `prep_sec` in `result.metadata["timing_breakdown"]` and `progress=True` stderr logs covering active-pixel mask filtering and tile array staging.
- Linux `/proc/mounts` network-filesystem detection (`filesystem_type_for_path`, `is_network_filesystem`, `resolve_spool_root`) handling stacked/overmounted entries (e.g. `autofs` + `nfs4`) and warning when a spool lands on NFS/Lustre/GPFS.

### Changed
- Rust climatology engine (`src/quantile.rs`, `src/baseline.rs`, `src/lib.rs`): switched percentile calculation to bit-exact O(n) `select_nth_unstable_by`, compacted direct-index `WindowPlan`s to contiguous `(start, len)` runs (~16x smaller L2/L3 cache footprint for multi-window `MovingBaseline`), reused thread-local `ClimatologyScratch` buffers to eliminate per-pixel heap allocations, pre-padded `circular_smooth_into` to remove inner-loop modulo divisions, and sliced shared `det_data` in place inside `FixedPlan::run_tile` when `clim_slice` is contained within `det_slice`.
- Spool I/O (`streaming.py`, `api.py`): `spool_dir=None` now prefers local system temp (`$TMPDIR`/`/tmp`) when free space is `>= 1.15x` and falls back to `out.parent`; raised `TileSpoolStore` batch budget cap to `min(2 GiB, 25% memory_limit)` with adaptive write buffering and `512 MiB` strip cap; rewrote multi-strip `TileSpoolStore.read_tile` to preallocate once and transpose strips directly into place (cutting peak read RAM from 3x tile to 1x tile + 1 strip).
- Documented `min_valid_count` mask-before-smooth vs. smooth-before-mask ordering under `compat="m_mhw"` in `docs/reference.md` and `docs/reference.zh-CN.md`.

### Fixed
- Guarded `resolve_spool_root` and `io_strategy="auto"` against `OSError` from inaccessible temp or parent directories (falling back cleanly to `io_strategy="tile"` with a `UserWarning`).
- Validated Parquet `marine_extremes_summary` footer schema, types, and spatial dimensions before trusting cached stats, and raised `ValueError` for `chunk_rows < 1` on column-projected Parquet scans and ambiguous `clim_data` + `clim_slice_*` arguments in `FixedPlan::run_tile`.

## [0.1.15] - 2026-12-04

Zero-copy `LazyMask` for file-backed NetCDF/Zarr without Dask, single-pass `clim_out` + `return_valid_count`, automatic `transpose_spool` and reusable `mx.open_spool(...)`, `align_time="date"`, compact Parquet with `BYTE_STREAM_SPLIT` + `events_dtype`, and progress/timing observability.

### Added
- Zero-copy `mx.LazyMask` in `masking.py`: `mx.build_mask(...)` on plain file-backed NetCDF/Zarr inputs never eagerly materializes full 3D/4D boolean arrays, evaluates masks per tile, and applies primary-data `valid_range`/`exclude_value`/`exclude_range` rules in memory without reading primary data twice.
- Single-pass climatology side output (`clim_out="clim.nc"` or `.zarr`) and `return_valid_count=True` (`n_valid` `int32` in Rust `FixedPlan`/`MovingPlan`, gridded outputs, and `clim_out`), eliminating the second full-dataset scan when writing tabular outputs (`.parquet`/`.csv`/`.feather`).
- File-backed I/O strategies (`io_strategy="auto" | "tile" | "preread" | "transpose_spool"`, `spool_dir=...`): `"auto"` uses single-pass time-batched RAM pre-read when `<= 50%` of `memory_limit` (including with time-varying masks) and auto-spools compressed full-frame NetCDF files (`>= 4` tiles) when free disk space is `>= 1.15x`.
- Reusable `mx.open_spool(...)` / `SpoolHandle` context manager (256 MiB bounded strips, GC finalizer cleanup, input overwrite protection): decompresses and masks once for multi-baseline runs (such as `FixedBaseline` + `MovingBaseline`) across `mx.detect()` and `mx.compute_climatology()`.
- `align_time="exact" | "date"` across `mx.build_mask()`, `mx.detect()`, `mx.compute_climatology()`, `mx.open_spool()`, and `config.yaml`: aligns time-like dim names (`valid_time` vs `time`), matches `12:00` vs `00:00` timestamps by calendar day, and tolerates `float32`/`float64` spatial coordinate rounding while still rejecting real calendar date shifts.
- `events_dtype="float64" | "float32"` across `mx.detect()`, `config.yaml`, `mcp_server.detect_extremes()`, and `docs/config-builder.html`, plus Parquet `BYTE_STREAM_SPLIT` on float metric columns and `262,144`-row coalesced row groups.
- `progress=True` stderr tile ETA logging and structured `result.metadata["timing_breakdown"]` (`io_strategy`, `n_tiles`, `preread_sec`, `io_sec`, `compute_sec`, `write_sec`, `total_sec`).

### Changed
- Union-aware memory budgeting in `estimate_max_tile_pixels()` (`n_input_time`, `1.5x` safety factor) reduces tile fragmentation on tabular runs when climatology and detection share the input slice.
- Polished `docs/marine_extremes_overview.html` and `docs/config-builder.html` accessibility, contrast (`>= 4.58:1`), reduced-motion/high-contrast support, and bilingual documentation across `README*.md`, `docs/reference*.md`, `config.yaml`, `mcp_server.py`, and `skills/marine-extremes/SKILL.md`.

### Fixed
- `_NetCDFWriter` and `_ZarrWriter` serialize dict root attributes (such as `timing_breakdown`) as valid JSON on init and `finalize()`.
- Overwrite guards block `out` and `clim_out` from overlapping input datasets, `mask.file`, `mask.aux_file`, `clim_data`, `ExternalClimatology` sources, and `SpoolHandle` source paths.
- `config.py:_parse_mask` forwards `squeeze_singleton`, `time_dim`, and `align_time` to `aux_file` and `mask.file` inputs.

## [0.1.14] - 2026-12-03

Separate no-data sentinel handling (`aux_na_value`) from forced bad-value exclusion (`aux_exclude_value`) in `mx.build_mask`, exact integer-dtype sentinel matching, config-builder validation, and MCP `MemoryError` forwarding.

### Added
- `aux_na_value` parameter across `mx.build_mask(...)`, `config.py`, `config.yaml`, `docs/config-builder.html`, `docs/reference*.md`, and `skills/marine-extremes/SKILL.md`: treats auxiliary no-data sentinel codes (such as `255` in raw `uint8` `0..100` sea-ice concentration files without `_FillValue`) identically to `NaN` under `aux_nan_as_valid`, keeping them distinct from forced-exclusion bad values (`aux_exclude_value`).
- Exact integer-dtype sentinel matching in `masking.py`: preserves Python `int` precision for `int64`/`uint64` fill codes (such as `NC_FILL_UINT64`), avoids `float64` temporary expansion on `uint8` arrays, accepts 0D/1D `numpy.ndarray` sentinel lists (e.g., CF `flag_values`/`missing_value` attributes), and clamps float bounds against `np.finfo` to avoid `float16`/`float32` overflow `RuntimeWarning`s.
- Overlap (`<= 2 * atol`) and no-op (`aux_na_value` alone with `aux_nan_as_valid=True`) validation in both `mx.build_mask(...)` and `docs/config-builder.html`.

### Fixed
- `aux_exclude_value` is now enforced after `(is_aux_na | valid_aux)` as defense-in-depth so bad-value codes can never be overridden by `is_aux_na` even at `float32` rounding boundaries.
- `mcp_server._wrap_tool()` now converts `MemoryError` from buffered-writer `memory_limit` guardrails into clean MCP `ToolError` responses.
- Synced `README.md`, `README.zh-CN.md`, `skills/marine-extremes/SKILL.md`, `docs/marine_extremes_overview.html`, and `docs/config-builder.html` documentation for `aux_na_value`, `aux_exclude_value`, `deseasonalize=True`, and `min_valid_count`.

## [0.1.13] - 2026-12-03

High-latitude scientific boundary guards, contiguous calendar validation, deseasonalized detrending, fine-grained sample/mask controls, and buffered-writer OOM protection.

### Added
- `min_valid_count: int = 0` parameter across `detect()`, `compute_climatology()`, `config.yaml`, `mcp_server.py`, and `docs/config-builder.html` (enforced strictly alongside `min_valid_fraction`), plus `compute_climatology(..., return_valid_count=True)` returning pre-filter `n_valid` counts per DOY (and per `(year, doy)` for `MovingBaseline`).
- `aux_inclusive` (`True` / `"both"`, `False` / `"neither"`, `"left"`, `"right"`) and `aux_exclude_value` in `mx.build_mask(...)`, `config.py`, `config.yaml`, and `docs/config-builder.html` to support strict cutoffs such as `SIC < 0.15` and exclude sentinel fill values (e.g., `255`).
- `DetrendedBaseline(..., deseasonalize=True)` (plus `detrend_deseasonalize` in `mcp_server.detect_extremes` and `b-deseas` in `docs/config-builder.html`): uses Frisch-Waugh-Lovell within-DOY demeaning for exact joint OLS against per-DOY seasonal means, preventing seasonal-cycle leakage on partial years and seasonally sea-ice-masked records. Set `deseasonalize=False` to reproduce raw-series OLS.
- Pre-flight and runtime `memory_limit` guardrails (`MemoryError`) for RAM-buffered writers (`mat_detectc`, `npz`, `csv_entries`) across `detect()`, `DetectResult.save()`, and `EventCatalog.save()`, guiding large grids to streaming `.nc`, `.zarr`, `.parquet`, or `mat_layout="v73"`.

### Fixed
- `event="both"` threshold overlap guard in `src/detect.rs`: suppresses exceedance when `thresh_high < thresh_low` (recording `crossed_threshold_steps` and issuing a `UserWarning`), falls back to strict `>` / `<` when thresholds tie under non-strict `compat` modes such as `m_mhw` (recording `degenerate_threshold_steps`, keeping flat `-1.8 °C` sea-ice steps silent while still detecting melt-year warm events), applies `BoundPolicy::Floor` symmetrically to both thresholds, and rejects crossed scalar `FixedThreshold` pairs eagerly.
- Centered accumulation in `circular_smooth()` (`src/baseline.rs`) eliminates 1-ULP floating-point drift on constant-value windows (such as `-1.8 °C` across 31 days).
- Calendar continuity checks in `encode_time_axis()` (`calendar.py`) now reject missing calendar days (`freq="daily"`) and missing calendar months (`freq="monthly"`) across Gregorian, `360_day`, `noleap`, `all_leap`, and `cftime` calendars (including the 1582 Julian-to-Gregorian transition), while `mcp_server.inspect_dataset()` handles monthly and gappy daily datasets cleanly.
- Streaming writers (`_NetCDFWriter`, `_MatV73Writer`, `_ZarrWriter`, and Parquet `_TabularWriter`) now flush post-run diagnostic metadata (`crossed_threshold_steps`, `degenerate_threshold_steps`) on `finalize()` so `mx.open()` round-trips them faithfully.

## [0.1.12] - 2026-12-03

Standard-deviation thresholds (`mean ± k·σ`), wraparound `region` subsetting with alias matching and mask pre-slicing, chronological `csv_entries` export, and a streamlined monthly-scale config builder.

### Added
- Standard-deviation threshold mode (`threshold_method="std"`, `std_high=1.0`, `std_low=1.0`) implemented in the Rust core (`src/baseline.rs`, `src/compat.rs`, `src/lib.rs`) and exposed across `detect()`, `compute_climatology()`, `config.yaml`, `mcp_server.py`, and `docs/config-builder.html`. Computes per-step `mean + std_high * std` and `mean - std_low * std` using `compat.var_ddof` (default `1`).
- Chronological human-readable event export via `EventCatalog.to_entries(sort_by="time")` and `out_format="csv_entries"` (alias `"entries"`), formatting dates as `YYYYMMDD-YYYYMMDD` and numeric coordinates as `5°N, 170°W`.
- Top-of-page daily/monthly time-scale switcher (`freq`) in `docs/config-builder.html`: switching to `monthly` hides `baseline.kind` (showing climatology start/end dates only), defaults `threshold_method="std"` and `min_duration=1`, and hides daily-only controls (`max_gap`, `compat`, `calendar`, `window_half_width`, `smooth_width`, `max_pad_length`, `mat_detectc`/`detectc`).

### Changed
- Enhanced `region` spatial subsetting in `streaming.py`, `api.py`, and `config.py`: auto-matches dimension aliases (`lat`/`latitude`/`nav_lat`, `lon`/`longitude`/`nav_lon`, `depth`/`lev`), converts `0-360°` and `-180-180°` longitudes automatically, supports antimeridian (`180°`) and prime-meridian (`0°`) wraparound (`lon: [west, east]`), and slices matching `DataArray` masks (renaming alias dims as needed).
- Updated and refined prose across `README.md`, `README.zh-CN.md`, `skills/marine-extremes/SKILL.md`, `python/marine_extremes/mcp_server.py`, `docs/marine_extremes_overview.html`, `docs/config-builder.html`, `docs/reference.md`, and `docs/reference.zh-CN.md`.

### Fixed
- `run_from_config()` now pre-slices lazy `mask.aux`, `mask.file`, and value-rule `DataArray` inputs by `region` before `build_mask()` evaluates them, avoiding full-global auxiliary reads on regional runs (reducing warm regional OISST `ice`-masked runs from ~3.9 GB RSS to ~673 MB) while skipping redundant re-slicing in `detect()` when wrapped coordinates are already aligned.
- `EventCatalog.to_entries()` now uses `pd.api.types.is_numeric_dtype` (safe on pandas 3.0 `StringDtype` and projected `x`/`y` coordinates), and `parse_csv_date_series()` decodes pre-1000 CMIP integer `YYYYMMDD` dates reliably.

## [0.1.11] - 2026-12-01

Documentation and web UX release: dedicated bilingual reference docs, side-by-side interactive Reference drawer in the config builder, cleaner bilingual benchmark figures, unified agent prompt, and naturalized EN/ZH copy. Also supersedes the PyPI build for v0.1.10 whose macOS arm64 runner was cancelled in CI.

### Added
- Complete bilingual reference manuals `docs/reference.md` and `docs/reference.zh-CN.md` covering all 7 input forms, detection parameters, `mx.build_mask(...)`, all 5 baselines, cross-tool `compat` profiles, and all 7 single-target output schemas.
- Embedded bilingual side-by-side Reference panel in `docs/config-builder.html` with `?ref=<section>` deep links, live search across sections, GitHub `.md` anchor links, and click-to-locate field focus buttons (`data-focus-field`).

### Changed
- Promoted the live GitHub Pages links (`marine_extremes_overview.html` and `config-builder.html`) to the top of `README.md` and `README.zh-CN.md`, condensed the README Benchmarks section around the figures, and linked directly to `docs/reference*.md` and `config-builder.html?ref=params`.
- Re-rendered all four benchmark figures (`docs/figures/benchmark_{perf,accuracy}_{en,zh}.png`) with cleaner English/Chinese phrasing and layout.
- Unified the AI agent quick-start prompt across skill and non-skill users in `README.md`, `README.zh-CN.md`, and `skills/marine-extremes/SKILL.md`.
- Refined EN/ZH prose across `docs/marine_extremes_overview.html`, `docs/config-builder.html`, `README.md`, `README.zh-CN.md`, `docs/reference.md`, and `docs/reference.zh-CN.md`.

### Fixed
- Guarded `REF_GH_ANCHORS` lookups in `docs/config-builder.html` with `Object.prototype.hasOwnProperty.call(...)` so `?ref=` query strings cannot hit `Object.prototype` properties, and kept `.ref-group-h` headings visible when a reference search matches a `.ref-note`.

## [0.1.10] - 2026-12-01

Multi-variable ocean extremes clarity, standalone Apple-aesthetic web pages, CF aliases for `ph` and `pco2`/`co2`, and MCP workflow/link fixes.

### Added
- Built-in CF variable aliases in `marine_extremes.cf` for ocean acidity (`"ph"`, `"acidity"`, `"sea_water_ph"` -> `ph`, `ph_total`, `phos`, and CF total/free/seawater scale `standard_name`s) and carbon dioxide partial pressure (`"pco2"`, `"co2"`, `"spco2"` -> `spco2`, `pco2`, `fco2`, and CF partial-pressure/fugacity `standard_name`s), with regression tests in `tests/test_cf_resolution.py`.

### Changed
- Redesigned `docs/marine_extremes_overview.html` and `docs/config-builder.html` into a unified, self-contained, zero-network design (`marine_extremes_overview.html` no longer depends on `docs/assets/`), with refined EN/ZH copy, line breaks, and explicit multi-variable positioning across temperature (MHW/MCS), salinity, `pCO2`, pH, dissolved oxygen, and any scalar ocean field while keeping NOAA OISST v2.1 benchmark numbers attributed to the global SST run.
- Updated `config.yaml` comments, `skills/marine-extremes/SKILL.md`, `README.md`, and `README.zh-CN.md` to use variable-neutral high/low extreme wording (noting negative intensities/categories for low events), document the new `ph` and `pco2`/`co2` CF aliases, and remove the stale `docs/assets/` dependency note for the overview page.

### Fixed
- Resolved contradictory instructions in `marine_extremes.mcp_server` (`"Inspect unknown datasets first"` vs. the default no-probe config-builder workflow), replaced the GitHub `/blob/main/docs/config-builder.html` source link with the hosted GitHub Pages URL (`https://radianjayjay.github.io/marine-extremes/docs/config-builder.html`) plus raw download fallback, and aligned MCP tool descriptions with multi-variable usage.

## [0.1.9] - 2026-11-30

Docs & web release: the agent workflow starts with no dataset probe, the overview page is redesigned and bilingual, and the config builder shares its palette. No detection or I/O behavior changes.

### Changed
- Agent workflow starts immediately with no dataset probe: the execution-mode question and the config-builder page come first, the user's path is filled in verbatim, and variable/dates are picked on the page. Agents must not open, inspect, or search for the data beforehand; `mx.detect` validates variable names, units, and date coverage at run time. A 5-second scheduler/glibc host check remains only when the agent itself runs the job. README prompts (EN/ZH), SKILL.md, and MCP instructions updated to match.
- `docs/marine_extremes_overview.html` rebuilt on the shared design kit (`docs/assets/`): current v0.1.8 benchmark numbers, terminal run demos, detection-rule sketch and data-flow diagram. The page is now bilingual with an English/中文 toggle in the nav (English default): every heading, terminal line, chart label, diagram and the animated statement switch together, and the choice persists in `localStorage` across both pages.
- `docs/config-builder.html` now uses the overview's exact palette (grey cards on the cool-grey ground, white inputs, cobalt actions) and remembers the language choice shared with the overview page.
- Both READMEs point to the overview as a download-and-open page (it loads `docs/assets/` beside it); the repo tree lists the new assets folder.

### Removed
- Placeholder brand marks: the four-dot logo in both page headers and the matching favicon are gone until a real project logo exists.

## [0.1.8] - 2026-11-30

MATLAB v7.3-only release: every `.mat` output (struct and `detectc` cell) is v7.3 HDF5 with no size cap, legacy v5 support is removed, and the full-global benchmarks are re-measured on a 28-core / 220 GiB compute node.

### Changed
- All `.mat` output is now MATLAB v7.3 HDF5. `mat_detectc` (`mat_layout="detectc"`) keeps the `m_mhw1.0` layout (`MHW{i,j}` cell arrays, `MHW_columns`, `mclim`/`m90`/`m10`/`mhw_ts`/`category_ts`) but stores it in a v7.3 container with no 2 GB cap; the old v5 size warning is gone. MATLAB `load()` reads the cell exactly as before (verified on R2025b).
- Legacy MATLAB v5 files are no longer readable: `mx.open()` on a v5 `.mat` raises instead of loading. The `"v5"` / `"mat5"` aliases were removed; use `"detectc"` / `"mat_detectc"`.
- `scipy` dropped from the `mat` and `io` extras; `.mat` reading and writing now use `h5py` only.
- An explicit `out_format` now rewrites a conflicting `out` extension (`out="run.nc", out_format="mat"` writes `run.mat`), in `detect()`, `save()`, and the config builder page, so the file name always matches its content.
- Benchmarks re-measured on a 28-core / 220 GiB Linux compute node: full-global 7-tool 1° comparison plus native 0.25° runs. `heatwaveR` joins the comparison, MATLAB `detectc.m` now runs to completion (`463.93 s` MHW / `40.22 GiB`), and `marine-extremes` detects the full 0.25° grid (`123,147,189` events) in `18.0 min` under a `16GB` stream. Both READMEs, the benchmark figures, `examples/bench_oisst_global.py` reference values, and the overview page carry the new numbers; the Benchmarks section now sits right after the feature list.

### Fixed
- `mat_detectc` reading now honors MATLAB's typed-empty convention (`MATLAB_empty=1` with a dims payload, as written by `d.MHW{i,j}=[]; save(...,'-v7.3')`): cleared cells and emptied grids reopen with the correct dtype instead of crashing. The detectc reader also closes its HDF5 handle on every error path, and the char codec handles empty strings and non-BMP text (UTF-16 surrogate pairs) in both directions.
- Streaming tile reads no longer go through a lazy xarray transpose: the tile is read in native dim order and re-ordered with `np.moveaxis`. On older xarray (e.g. 2024.1.1) the lazy transpose could materialize the entire dataset per tile (global runs ballooned to ~395 s / 36 GiB instead of ~30 s / 3 GiB).
- `pyarrow` floor raised to `>=17.0`: the Parquet writer metadata API used since 0.1.x needs it; 14–16 raised `AttributeError` on `.parquet` output.

## [0.1.7] - 2026-11-29

Run-workflow release: a static config-builder web page replaces the popup chain, the agent asks one execution-mode question, and all run settings live in one `config.yaml`.

### Added
- `region` parameter on `detect()` (and a commented `region` key in `config.yaml`): spatial subset `dim -> [min, max]` on 1D numeric coordinates, sliced before tiling so regional runs read and compute only the selected grid. DataArray masks are sliced with the region; the MCP `detect_extremes` tool now forwards `region` to the same shared implementation.
- `docs/config-builder.html`: a fully static, offline bilingual (EN/ZH) web form that generates `config.yaml` from dropdowns with live YAML preview, copy/download buttons, and inline warnings (e.g. `out` overlapping `data`). No backend, no dependencies; tests guard its field names against `detect()` parameters and its language toggle against mixed-language option text. The page follows the taste-skill design system (cool-grey ground, cobalt accent, Albert Sans + DM Mono, sharp radii) and is titled "marine-extremes配置生成器"; English is the default display language and switching languages swaps every label, dropdown option, and warning.

### Changed
- Agent wizard (SKILL.md, both READMEs, MCP instructions) now asks a single execution-mode question, then hands over the config-builder page with probed values pre-filled instead of a chain of science popups; the user downloads one `config.yaml` and returns it. Popup rounds remain as the fallback for headless terminals.
- The output-path safety guard (refuse `out` overlapping the input, existing plain directories, and non-Zarr `.zarr` directories) now lives in `detect()` itself and runs for every input form, including in-memory arrays and file-backed `xarray` objects (`encoding["source"]`). The duplicate guards in the config CLI and MCP server were removed.
- `benchmarks/bench_global_scale.py` moved to `examples/bench_global_scale.py`; the synthetic benchmark no longer prints extrapolated global-OISST timings (superseded by the measured full-global rows).

## [0.1.6] - 2026-11-29

### Changed
- Skill wizard now asks the execution mode first, before any science question: who runs the job (agent directly vs. GUI-only users uploading `config.yaml` and pasting commands) and where (service node, SSH compute node, PBS `qsub`, Slurm `sbatch`, or spatial-shard job array). A detected scheduler is always offered; the wizard never silently defaults to the service node on a scheduler machine. README (EN/ZH) and MCP server instructions describe the same flow.
- Wizard popup order refined: the event span (`detect_period`, full record vs. sub-period) moved from the advanced follow-ups into the main data-and-detection round; the climatology popup lists the 11-year centered moving baseline before the 30/31-year one; the output popup order is `.nc`, `.mat` (v73), `.mat` (detectc), `.zarr`, `.npz`. The final advanced-settings popup points users to the fully commented bilingual `config.yaml` for complete manual control.
- MATLAB v5 `detectc` output no longer refuses large results: the ~1.8 GB estimated-size errors are removed and files of any size are written. A `UserWarning` is issued above MATLAB's 2 GB v5 loading limit (scipy is unaffected). `.mat` output defaults to v7.3 everywhere (`detect()`, `to_mat()`, MCP, config), unchanged.

## [0.1.5] - 2026-11-29

Identical to the intended 0.1.4 plus pre-release review hardening (shared output-overlap guard for CLI/MCP config runs, `compat: "custom"` metadata, spatial-mask + time-varying-aux fix, corrected config comments, macOS RSS units). 0.1.4 wheels were published to PyPI from an intermediate commit before the review fixes landed and PyPI filenames are immutable, so the complete release ships as 0.1.5. Use 0.1.5.

## [0.1.4] - 2026-11-29 (superseded by 0.1.5)

### Added
- `memory_limit="auto"` (now the default for `detect()`, `compute_climatology()`, MCP, and `config.yaml`): budgets 80% of currently available RAM, cgroup-aware on Linux, floored at 512 MiB. Fixed values like `"4GB"` still work.
- MCP tool `run_config`: run detection from one `config.yaml` (same settings as the `marine-extremes-run` CLI) and return metadata, warnings, and sample rows. Server instructions now direct clients to ask settings as popup multiple-choice rounds ending with an advanced-settings question, then write and run a single config file.
- `examples/bench_oisst_global.py`: reproduces the marine-extremes rows of the full-global OISST benchmark table (five workloads: events-only MHW / both, full daily both, detrended, 31-yr moving), printing wall time, event counts, and peak RSS next to the README reference values.
- Remote-server workflow for users who only have an SSH terminal and an SFTP client (for example Xshell + FileZilla): the agent generates a one-time `setup_marine_extremes.sh` bootstrap and a `config.yaml` config file, and the user runs `marine-extremes-run config.yaml` (or `python -m marine_extremes.config config.yaml`) without editing Python code. Documented in both READMEs and `skills/marine-extremes/SKILL.md`.
- YAML/JSON config loader (`marine_extremes.config`) and CLI entry point (`marine-extremes-run`) for users who only edit config files. Supports all `detect()` parameters including baseline (fixed/detrended/moving/threshold/external), mask (aux/exclude_value/exclude_range/valid_range), output formats, precision, and memory limits.
- Single root `config.yaml` with bilingual comments on separate lines (English line, then Chinese line above each setting), ordered by necessity: data & output (required), detection (common), baseline alternatives, mask, memory/precision/output content, advanced. Every `detect()` parameter is expressible in this one file; a test guards against drift.

### Changed
- Skill wizard now asks settings as popup multiple-choice questions (one per setting group), ends with a single "advanced settings?" popup, writes one `config.yaml`, and runs `marine-extremes-run config.yaml` instead of generating a Python run script. README prompts in both languages include the GitHub project URL so agents read the full README before guiding users.
- `run_from_config` and MCP `run_config` reject an `out` path that overlaps the input dataset (shared `streaming.validate_output_path`), preventing a config typo from overwriting input data. Custom `compat` dicts from config are recorded as `compat: "custom"` in result metadata. `build_mask` now accepts a spatial mask combined with a time-varying aux variable without `data=`.

## [0.1.3] - 2026-11-29

### Added
- `mx.build_mask(...)`, an explicit masking helper that returns a lazy boolean mask (`True` = keep). It accepts a direct boolean array (with `invert_mask`), an auxiliary variable such as sea-ice concentration (`aux` with `aux_max`/`aux_min` and an explicit `aux_nan_as_valid`), and value or range rules (`exclude_value`, `atol`, `exclude_range`, `valid_range`). `scope="step"` masks single time steps and `scope="pixel"` masks whole pixels, with `max_excluded_fraction` as the tolerance.
- `mask=` argument on `mx.detect()` and `mx.compute_climatology()`. The default `None` keeps valid ocean data untouched and skips only all-NaN land pixels. Static spatial masks skip `False` pixels in `0 ms`; time-varying or Dask-backed masks evaluate lazily tile by tile within `memory_limit`.
- Unit, streaming, Dask, alignment, and OISST Arctic-box regression tests in `tests/test_masking.py`, plus a full-global OISST v2.1 check (`16,071 x 181 x 360`) covering unmasked runs, pixel-level sea-ice masking, 4 GB step-level streaming, `compat="m_mhw"`, and combined ROI + value-range masking.

### Changed
- Replaced the Tasman Sea subset timings with a pure full-global six-tool benchmark on NOAA OISST v2.1 (`marine-extremes`, `heatwave3`, `mhw-detect`, `marineHeatWaves.py`, `xmhw`, MATLAB R2025b `m_mhw1.0`) and refreshed the bilingual benchmark figures, `README.md`, `README.zh-CN.md`, and `skills/marine-extremes/SKILL.md`.

## [0.1.2] - 2026-11-28

### Added
- Direction-specific Hobday intensity grids (`intensity_high_ts` and `intensity_low_ts`) alongside `intensity_ts`, plus CF metadata attributes (`long_name`, `units`, `description`, and `missing_value_code`) across in-memory results and saved `.nc`, `.zarr`, `.mat`, and `.npz` files.
- `clim_dtype` (`"float64"` or `"float32"`) option on `detect()` and MCP `detect_extremes` to halve disk and RAM usage for 4D `MovingBaseline` climatology and threshold arrays.
- Bounded-chunk `DetectResult.summary()` and `EventCatalog.summary()` methods, reused by `mcp_server.summarize_result`.
- Multi-agency timestamp normalization (`datetime64[D|s|ms|us|ns]`, timezone-aware datetimes and 4-/5-digit ISO strings converted to naive UTC, undecoded CF numeric axes, `YYYYMMDD` ints), uniform midnight event dates across formats, Zarr encoding for out-of-range years (`< 1` or `> 9999`), and strict duplicate-day rejection under `freq="daily"`.

### Changed
- Added single-pass pre-read for file-backed inputs (NetCDF/Zarr) when the raw array fits inside 45% of `memory_limit` (17-18% faster global 1° OISST runs under `memory_limit="10GB"`), 16-row HDF5 chunk alignment, faster zlib/gzip level 1 compression, and cleaned up NetCDF `events/grid_offsets` dimension naming.
- Updated bilingual READMEs with `v0.1.2` global OISST benchmarks and figures, `SKILL.md` with HPC `glibc < 2.28` `pyarrow<21`, pre-read `memory_limit`, scheduler/SSH node choices, and non-blocking execution rules, and `mcp_server.py` schema descriptions and sub-daily `inspect_dataset` reporting.

### Fixed
- Preserved CF time `units`/`calendar` attrs when passing an `xr.DataArray` as `time=` alongside a NumPy array.
- Enforced bounded `chunk_rows` slicing in `MemoryEventStore.iter_chunks()` and `chunk_rows >= 1` validation across memory and disk event stores.

## [0.1.1] - 2026-11-28

### Added
- Built-in lightweight CF metadata resolver (`marine_extremes.cf`) with optional `cf-xarray` (`[cf]`) enhancement: automatic non-`time` dimension inference (`valid_time`, `time_counter`, `ocean_time`), CF auxiliary variable filtering (`*_bnds`, `grid_mapping`, `ancillary_variables`, `cell_measures`), `standard_name` / marine alias variable selection, and Kelvin vs. Celsius `lower_bound` mismatch warnings.
- Universal AI Agent Skill ([skills/marine-extremes/SKILL.md](https://github.com/Radianjayjay/marine-extremes/blob/main/skills/marine-extremes/SKILL.md)) for coding agents (Claude Code, Codex, Cursor, Antigravity, Windsurf, OpenCode), including an auto-inspect interactive parameter wizard to assemble `mx.detect(...)` settings.
- Optional local stdio MCP server (`marine-extremes-mcp` / `[mcp]` extra, supporting MCP SDK v2 and v1) exposing `inspect_dataset`, `detect_extremes`, `query_events`, and `summarize_result` with path-overlap protection, `ToolError` diagnostics, and real stdio end-to-end tests.

## [0.1.0] - 2026-11-27

### Added
- Rust + Rayon parallel detection core (`marine_extremes._core`) compiled with PyO3 `abi3-py311`, releasing the Python GIL (`py.detach()`), skipping land pixels, and running a compact `float32` tile fast path (`working_dtype="auto"`) with internal `f64` accumulation.
- Single-pass MHW and MCS detection (`event="both"`), plus general upper/lower scalar extreme detection across 1D-4D gridded and station datasets.
- Baseline definitions: `FixedBaseline` (with optional external `clim_data`), `DetrendedBaseline` (`linear` and `quadratic` OLS detrending), `MovingBaseline` (sliding multi-year window with `clamp`/`shrink` boundaries), `FixedThreshold`, and `ExternalClimatology`.
- Native Gregorian and CMIP6 `cftime` calendars (`standard`, `proleptic_gregorian`, `noleap`/`365_day`, `360_day`, `all_leap`/`366_day`) and `freq="monthly"` detection.
- Explicit cross-tool compatibility profiles (`"standard"`, `"m_mhw"`, `"m_mhw_python"`, `"oliver"`, `"heatwaveR"`), verified against MATLAB R2025b `m_mhw1.0`, `ecjoliver/marineHeatWaves.py`, `mhw-detect`, `heatwave3`, and `xmhw` on real NOAA OISST v2.1 data.
- Memory-bounded out-of-core streaming (`memory_limit`) across multi-file NetCDF/Zarr globs and seven standalone single-target output formats (`.nc`, `.mat` v7.3 HDF5 and v5 `detectc` cell, `.zarr`, `.npz`, `.parquet`, `.feather`, `.csv`) with CSR `grid_offsets` for O(1) lazy grid lookup.
