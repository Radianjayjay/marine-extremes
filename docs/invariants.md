# Formal invariants and counterexamples

This document is the engineering contract for the v1.0 numerical and I/O paths (including the v0.2.5 baseline invariants below). **PROVEN** means that the property follows from the stated algorithm and is checked against an independent oracle or by algebraic assertions over generated inputs; it does not mean that floating-point arithmetic is exact real arithmetic. **CONDITIONAL** means that an assumption must hold at an API boundary. A **COUNTEREXAMPLE** records behavior that is intentionally not an invariant.

Property tests use bounded random generators and Hypothesis/proptest shrinking. A minimized failure is a reproducible counterexample, not merely a failed regression example.

## 1. Quantiles and climatology

### INV-Q01 — Sorting does not change a quantile (PROVEN)

For a finite sample `x`, a permutation `π`, a probability `q ∈ [0,1]`, and method `m ∈ {Type5, Type7}`,

```text
Q_m(x, q) == Q_m(π(x), q) == Q_m(sort(x), q).
```

Both implementations select the same order statistics. Type 5 uses centered interpolation positions; Type 7 uses `h = (n-1)q + 1`. Numerical equality is the invariant. Bitwise comparisons are made after canonicalizing `-0.0` and `+0.0`, because signed zero is not a scientific distinction here.

*References:* `src/quantile.rs::{quantile_sorted, quantiles_unsorted, lerp_finite}`; `src/proptests.rs::quantile_sorted_unsorted_permutation_and_monotonic`.

### INV-Q02 — Quantiles are monotone in probability (PROVEN)

For `0 ≤ q_low ≤ q_high ≤ 1`, `Q(q_low) ≤ Q(q_high)` for Type 5 and Type 7. The interpolation coordinate is nondecreasing in `q`, adjacent order statistics are ordered, and interpolation weights are nonnegative.

*Reference:* `src/proptests.rs::quantile_sorted_unsorted_permutation_and_monotonic`.

### INV-Q03 — Finite inputs produce finite interpolated quantiles (PROVEN)

For finite samples, including opposite-sign values close to `f64::MAX`, every Type 5/Type 7 result is finite. `lerp_finite(a,b,frac)` explicitly returns `a` at `frac == 0.0` and `b` at `frac == 1.0`. Otherwise it computes `diff = b - a` and uses `a + frac * diff` only when both `diff` and that result are finite; otherwise it uses `(1.0 - frac) * a + frac * b`.

The fallback avoids overflow in `b-a`. For example, `a = -f64::MAX`, `b = f64::MAX`, `frac = 0.5` gives `b-a = +inf` although the answer is zero. The randomized regression uses arrays of length at least 34 (exceeding `quantiles_unsorted`'s `<= 33` small-input sorting shortcut) and explicitly probes the opposite-sign crossing rank where `b - a` overflows `f64::MAX`.

*Reference:* `src/proptests.rs::quantile_extreme_opposite_sign_is_finite`; unit coverage in `src/quantile.rs`.

### INV-C01 — Smoothing preserves threshold order, with policy-specific NaN support (PROVEN)

Where both thresholds are finite,

```text
thresh_low[d] ≤ thresh_high[d]  for q_low ≤ q_high.
```

Percentiles do **not** generally enclose the mean. Counterexample: `[0]*10 + [100]` has mean `100/11 ≈ 9.09`, while Type-7 `P90 = 0`; therefore `thresh_low ≤ seas ≤ thresh_high` is false for percentile mode. That enclosure is valid for `std` mode with `mult ≥ 0`, before and after the same linear smoothing operation.

`PropagateNan` can enlarge NaN support: a finite raw DOY becomes NaN when its smoothing window contains any NaN. `IgnoreNan` averages finite window members and, together with the final raw-support mask, preserves the raw NaN support exactly. Both policies restore intentionally masked raw NaN DOYs after smoothing.

*References:* `src/baseline/{fixed.rs,smooth.rs}`; `src/proptests.rs::{fixed_climatology_preserves_order_and_nan_support, feb29_interpolation_preserves_order}`.

### INV-C02 — Moving windows equal independent year masks (PROVEN)

Let `R` be the set of reference years, `y` a detection year and `w ≥ 1` the requested integer width. All intervals below include both endpoints. Define

```text
I(y,w) = [y - floor((w-1)/2), y + floor(w/2)]   centered
       = [y - w + 1, y]                          trailing.
```

The extra year of an even centered window falls on the later side. **Shrink** selects exactly `R ∩ I(y,w)`, even for detection years outside the reference period. **Clamp** uses `k = min(w, max(R) - min(R) + 1)` and translates `I(y,k)` by the smallest shift that places both endpoints inside the reference span, then intersects with `R`. Gaps remain gaps. An empty selection gives zero valid samples and NaN curves. Identical clipped intervals share one plan, including disjoint requests with empty intervals.

The scheduler uses saturating `i64` arithmetic. Even half of `i64::MAX` exceeds the distance between any two `i32` years, so saturation preserves membership. A cap based on reference span would fail for 2015 with the centered 31-year interval [2000, 2030], which includes all ten years from 2005 through 2014.

**Verification boundary.** The property test enumerates actual reference years using signed distances in `i128`. It checks direct sample indices at zero day half-width, detection assignments and bitwise curve agreement against the resulting mask. Generated cases include gapped years, both directions and boundaries, odd and even widths through `usize::MAX`, repeated detections and both `i32` extremes. The curve comparison shares the climatology kernel. Separate tests check the union of overlapping day windows and monthly percentile and standard-deviation results. Year selection applies to nominal window centers, so a nonzero day half-width can still include neighboring buffer samples.

*References:* `src/baseline/moving.rs::build_moving_schedule`, `src/proptests.rs::{moving_schedule_matches_naive_year_masks, merged_window_runs_match_boolean_inclusion, long_window_run_splits_without_losing_samples}`, `tests/baselines/test_moving_baseline.py`.

### INV-C03 — Centered linear detrending matches naive OLS (PROVEN)

Linear detrending leaves NaNs at exactly the input NaN positions. Its output matches an independent ordinary-least-squares fit using the naive slope `Σ(t-mean_t)(y-mean_y)/Σ(t-mean_t)²` and intercept/mean centering, within floating-point summation tolerance. No interpolation or NaN filling occurs.

*References:* `src/baseline/detrend.rs::detrend_pixel_into`; `src/proptests.rs::linear_detrend_preserves_nans_and_fit_mean`.

### INV-C04 — Per-pixel trend replay preserves fit centering (CONDITIONAL)

Use zero-based steps `t` on the original full input axis, retaining the original origin and cadence for later subsets. For each pixel, `F` contains steps with a nonzero fit mask and a finite value after masking. The fit exports `trend_n_fit = |F|`, `trend_t_mean = mean_F(t)` and `trend_fit_mean = mean_F(value)`. With fewer than two points, the fit and corrected series are undefined and replay must yield NaNs. Quadratic fits can fall back to linear.

The unchanged `trend` columns are the intercept, slope per step and quadratic coefficient per squared step. In real arithmetic the correction subtracted from a finite value is `intercept + slope*dt + quadratic*dt² - trend_fit_mean`, with `dt = t - trend_t_mean`. For the same floating-point evaluation order as Rust, use the normalized coefficients directly. The following expressions omit the `trend_` prefix on replay keys.

```text
u = (t - t_mean) / scale
if raw_quadratic:
    removed = (intercept + a1*u + a2*u*u) - fit_mean
else:
    removed = a1*u + a2*(u*u - u2_mean)
corrected = value - removed
```

For quadratic fits, `scale = max(1, (max(F) - min(F))/2)` and `u2_mean = mean_F(u²)`. Ordinary quadratic OLS uses the first branch, including after seasonal adjustment falls back to ordinary OLS. Seasonally adjusted quadratic fits use the second branch. Linear fits use the second branch with `scale = 1`, `a1 = slope` and `a2 = u2_mean = 0`. Nonfinite inputs remain missing. Apply the correction once to raw data.

`FixedPlan.run_detrended_tile` returns these arrays in active-row order. `FixedPlan.compute_detrended_climatology(..., replay_out=d)` populates dictionary `d` in input-row order and preserves the five-item return tuple. The Rust and binding tests cover missing samples, partial fit masks, later steps, seasonal adjustment and fallbacks. They check the per-step polynomial within `1e-12` on the test series and exact replay with normalized coefficients. File metadata and calendar alignment are caller responsibilities.

*References:* `src/baseline/detrend.rs::tests`, `tests/baselines/test_external_replay.py::test_replay_masked_subset_on_later_steps`.

## 2. Event state machine

### INV-D01 — Production equals the independent scanner (PROVEN)

For random finite/NaN series, `min_duration=1..5`, `max_gap=0..3`, strict and non-strict comparison, and high/low/both modes, production and the naive scanner agree on event count, start/peak/end, duration, intensities, rates, maximum category, and category proportions (within documented float tolerance).

*References:* `src/detect.rs::detect_pixel_with_curves`; `src/proptests.rs::detection_matches_naive_oracle_and_invariants`.

### INV-D02 — NaN qualification, padding, and gap merging are distinct operations (PROVEN)

A NaN day never qualifies as an exceedance or contributes a sample, peak, or category. With `max_pad_length == 0`, NaN breaks a candidate run. With positive `max_pad_length`, an internal NaN (missing-value) gap of length at most `max_pad_length` bordered by finite neighbors is linearly interpolated before scanning; finite non-exceedances are never padded. Separately, `max_gap` is a run-interval operation: after two independently valid runs pass `min_duration`, it may join their bounding intervals across non-exceedance days, including NaNs. Every retained run has `duration ≥ min_duration`, but a merged bounding interval need not be NaN-free.

*Reference:* `src/proptests.rs::detection_matches_naive_oracle_and_invariants`.

### INV-D03 — Intensity and category bounds (PROVEN)

For signed event direction `s ∈ {-1,+1}`, `s*int_max ≥ s*int_mean`; `0 ≤ category_max ≤ 4`; and the four category proportions sum to at most `1 + 1e-12`.

*Reference:* `src/proptests.rs::detection_matches_naive_oracle_and_invariants`.

### INV-D04 — High/low negation symmetry (PROVEN)

With `lower_bound = None` (no lower bound),

```text
high(x, seas, high, low) ≡ low(-x, -seas, -low, -high).
```

Event geometry, duration, category, and onset/decline rates are identical; signed intensities are numeric negations up to `-0.0`/`+0.0` canonicalization. When a `lower_bound` is active (e.g., sea-ice freezing point), `Floor` and `Mask` policies operate asymmetrically on the low tail and threshold clamping and do **not** preserve negation symmetry.

*Reference:* `src/proptests.rs::detection_high_low_negation_symmetry`.

### F1 — Onset/decline rates are not sign-constrained (COUNTEREXAMPLE)

With time-varying thresholds, a non-event neighbor can have a larger anomaly than an event endpoint. The adjacent-anomaly formulas may therefore produce a negative onset or negative decline rate; clamping either to zero is incorrect.

For onset, with valid previous sample:

```text
a_start = (a[index_start] + a[index_start-1]) / 2
rate_onset = sign * (a_peak - a_start) / (index_peak-index_start+0.5).
```

Decline is the analogous right-boundary formula. `src/proptests.rs::negative_onset_and_decline_rates_follow_adjacent_anomaly_formula` verifies exact values `-1.0` and `-4/3` in deliberately crossed trend regimes.

### F3 — Crossed thresholds suppress both directions (PROVEN)

If `thresh_high[t] < thresh_low[t] - 1e-12`, `event="both"` suppresses exceedance in both directions on that day. The diagnostic `crossed_threshold_steps` counts these days. Daily high and low exceedance flags are mutually exclusive. Gap merging can still put the same day in both event spans. For values `[2, -2, 2]`, thresholds `±1`, `min_duration=1`, and `max_gap=1`, the middle day exceeds only the low threshold and belongs to both the one-day low event and the three-day high event.

*References:* `src/detect.rs`; `src/proptests.rs::crossed_thresholds_suppress_both_directions`; `tests/detection/test_threshold_properties.py::test_f3_crossed_external_curves_suppress_both_on_every_day`.

## 3. CSR, partition, and storage invariants

### INV-CSR01 — CSR offsets are a trusted structural boundary (CONDITIONAL; F2)

A catalog of `n_pixels` pixels and `n_events` events requires an integer offset vector of length `n_pixels+1` satisfying

```text
offsets[0] = 0
offsets[i] ≤ offsets[i+1]
offsets[-1] = n_events.
```

Every untrusted in-memory or persisted input must pass validation before indexing. Nonzero starts, negative/decreasing entries, terminal mismatches, float/bool/timedelta dtypes, and `uint64` values outside signed indexing range raise `ValueError`. The validator is intentionally a trust boundary, not a repair operation. Randomized valid local/global arrays receive single-point corruptions, including pre-rebasing corruption inside and outside a requested slice; both `EventCatalog` and `_extract_shard_csr_slice` reject every case.

*References:* `python/marine_extremes/catalog.py::{EventCatalog, _validate_csr_offsets_structure}`; `python/marine_extremes/sharding/validation.py::_extract_shard_csr_slice`; `tests/output/test_csr_properties.py::{test_f2_every_malformed_csr_is_rejected_at_both_boundaries, test_f2_parquet_csr_validation_uses_o1_metadata_without_reading_rows}`, `tests/sharding/test_partition_properties.py::test_f2_global_shard_offsets_reject_corruption_masked_by_rebasing`; `src/proptests.rs::csr_event_packing_matches_naive_events_bit_for_bit`.

### INV-P01 — `divmod` shards are disjoint and exhaustive (PROVEN)

For `q,r = divmod(n_pixels,n_shards)`, shard `i` owns

```text
[start_i, stop_i) = [i*q + min(i,r), i*q + min(i,r) + q + (i<r)).
```

Adjacent endpoints coincide, intervals are pairwise disjoint, and their union is exactly `[0,n_pixels)`. This remains true when `n_shards > n_pixels`, producing empty shards without overlap.

*Reference:* `tests/sharding/test_partition_properties.py::test_divmod_partitions_are_disjoint_exact_and_allow_empty_shards`.

### INV-Z01 — Zarr shards share no outer chunk (PROVEN)

The selected outer chunk width divides the GCD of all shard widths. Consequently every shard touches a set of outer chunks disjoint from every other shard's set.

*References:* `python/marine_extremes/sharding/region.py::_shard_aligned_zarr_chunks`; `tests/sharding/test_partition_properties.py::test_zarr_outer_chunks_divide_every_shard_width`.

### INV-T01 — Calendar ordinals and buffered masks round-trip (PROVEN)

For `standard`, `noleap`, `360_day`, and monthly calendars, CF-day encoding/decoding preserves the canonical `(year,month,day)` keys. For a selected half-open period `[first,last)`, the `±5` buffer slice is clipped to the series and its mask is one exactly on the selected period and zero elsewhere.

*References:* `python/marine_extremes/calendar.py::{encode_time_axis, time_to_cf_days, cf_days_to_time, CalendarInfo.slice_with_window_buffer}`; `tests/calendars/test_ordinal_properties.py::{test_daily_calendar_ordinals_and_five_day_buffer_round_trip, test_monthly_calendar_ordinal_and_buffer_round_trip}`.

### INV-S01 — Spool transpose round-trip is bit exact (PROVEN)

For `float32` and `float64`, randomized time×pixel batches, strip boundaries, and batch sizes preserve every IEEE bit pattern, including NaNs. Scientific spool/direct comparisons cast the direct array to the same working dtype first.

*References:* `src/spool_io.rs`; `src/proptests.rs::spool_writer_reader_preserves_ieee_bits`; `tests/cache/test_spool_properties.py::{test_multiprocess_direct_spool_matches_fallback_raw_bits, test_spool_files_chunks_regions_and_masks_match_direct_bit_exactly}`.

### F4 — Cross-`working_dtype` bit equality is false (COUNTEREXAMPLE)

`float32` and `float64` are different numerical experiments. Strict high detection can therefore produce an event in f64 and none in f32 near a rounding boundary. The required invariant is parity with a direct array cast to the requested dtype, not parity between dtypes.

*Reference:* `tests/cache/test_spool_properties.py::test_f4_cross_dtype_rounding_boundary_is_explicit_not_assumed_equal`.

## 4. I/O equivalence invariants and v0.2.5 bug map

| Bug / invariant | Required property | Rust property | Python property |
|---|---|---|---|
| **ME-06 / ME-09** multifile ordering | Mixed CF epochs and packed data decode to chronological data independent of lexical filenames and input path order; duplicates/non-monotonic time are rejected; descriptors close. | — | `tests/inputs/test_multifile_properties.py::{test_mixed_epoch_packed_files_match_sorted_concat_oracle, test_path_permutation_is_invariant_for_shared_cf_units, test_repeated_multifile_open_close_has_zero_fd_growth, test_duplicate_same_grid_timestamps_are_rejected, test_intramember_nonmonotonic_timestamps_are_rejected}` |
| **ME-10** CF auxiliary selection | `average_T1/T2/DT` and `time_bnds` are auxiliary; automatic selection and inspection pick the same primary variable; multiple scientific time variables raise. | — | `tests/inputs/test_cf_properties.py::{test_random_cf_time_aux_never_becomes_primary, test_inspection_and_selection_agree_with_cf_auxiliary_metadata, test_multiple_scientific_time_variables_are_ambiguous}` |
| **ME-11 / ME-12** spool/chunk parity | Multi-process direct spool bypasses `_load_tile_2d` and matches the fallback bit-for-bit; Dask-aligned batches never exceed budget and match eager arrays; caches invalidate on member changes. | `spool_writer_reader_preserves_ieee_bits` | `tests/cache/test_spool_properties.py::{test_multiprocess_direct_spool_matches_fallback_raw_bits, test_dask_time_batches_respect_budget_and_match_eager, test_spool_files_chunks_regions_and_masks_match_direct_bit_exactly, test_cache_hits_and_member_change_invalidates}` |
| **ME-13** shard merge | Outer-aligned shuffled NetCDF4/Zarr/Parquet shards execute chunk-aligned slab subdivision and reproduce single-node event tables, CSR offsets, and grids independent of shard order. | — | `tests/sharding/test_merge_properties.py::test_shuffled_shards_merge_to_single_node_and_open_shards` |
| **ME-07** rank-preserving sinks | Multi-tile 3D/4D inputs with an all-time land pixel round-trip through memory, NetCDF4, Zarr, and Parquet without changing events, CSR, or grids. | — | `tests/output/test_grid_properties.py::test_every_rank_and_sink_preserves_events_csr_and_grids` |
| **F2** malformed CSR | Every malformed offset/dtype case raises at both catalog and extraction boundaries, pre-rebase global corruption is rejected before subtraction, and Parquet CSR validation uses O(1) metadata. | `csr_event_packing_matches_naive_events_bit_for_bit` | `tests/output/test_csr_properties.py::{test_f2_every_malformed_csr_is_rejected_at_both_boundaries, test_f2_parquet_csr_validation_uses_o1_metadata_without_reading_rows}`, `tests/sharding/test_partition_properties.py::test_f2_global_shard_offsets_reject_corruption_masked_by_rebasing` |
| **F1** adjacent rates | Negative rates follow the exact adjacent-anomaly equations under varying thresholds. | `negative_onset_and_decline_rates_follow_adjacent_anomaly_formula` | — |
| **F3** crossed external curves | Daily exceedances are disjoint. Merged event spans may overlap. | `crossed_thresholds_suppress_both_directions`, `gap_merged_membership_can_overlap` | `test_f3_crossed_external_curves_suppress_both_on_every_day` |
| **F4** working dtype | Spool matches its same-dtype direct cast; cross-dtype equality is explicitly rejected as an invariant. | `spool_writer_reader_preserves_ieee_bits` | `test_f4_cross_dtype_rounding_boundary_is_explicit_not_assumed_equal` |
| Extreme-value quantile overflow | Length-34-or-greater opposite-sign samples (forcing `select_nth_unstable_by`) remain finite across the explicit sign-crossing rank and sorted/unsorted results are bit-identical. | `quantile_extreme_opposite_sign_is_finite` | — |

## 5. Execution contract

Run in a virtual environment with the package and its compiled extension installed from this checkout.

```bash
python -m pip install ".[io,dev]"
cargo fmt --check
cargo clippy --lib -- -D warnings
cargo test --lib --locked
ruff check tests
python -m pytest tests -m property -v --strict-markers
```

Hypothesis properties use per-example temporary directories and explicitly close datasets/results. Each domain keeps its Hypothesis tests in modules marked with `pytest.mark.property`. Tests use small shapes and bounded example counts to keep the complete Python property suite below the 45-second target while preserving shrinking.

## 6. v1.0 guarantees

### INV-V1-ZARR — Zarr `.mx_shards/` completeness (PROVEN)

The coordinator publishes a fully initialized store with an immutable run ID, experiment hash, schema and shard plan. Workers reject mismatches. For changed science, the coordinator runs `init_zarr_output(..., resume=True)` before restarting workers. Ordinary and legacy stores cannot be rotated this way.

Each worker claims its shard and removes its previous completion marker before writing. A complete store has one verified marker per shard in `.mx_shards/`. Both open and resume check the run, experiment, bounds and the expected Parquet path, byte count and SHA-256 digest. Resume also checks the requested output configuration, arrays and any requested `clim_out`. Use `allow_incomplete=True` to inspect partial coverage.

### INV-V1-ROLLBACK — Output publication and recovery (PROVEN)

For single-file detection with `out` and `clim_out`, both outputs are staged and verified. Publication locks each destination, keeps backups and rolls back replacements on failure. Readers may see intermediate states between renames. A changed destination is preserved and any unrestored backup is reported.

Region workers write shared grid chunks in place. These chunks have no rollback. The worker stages and verifies its Parquet companion and optional per-shard `clim_out`, publishes them together and checks the root run ID before committing the marker. A failed write leaves the shard incomplete until a worker rewrites it.

Cache/spool manifests satisfy `format > 3` with `decode_policy="cf-packed-float64-v2"`, so pre-v1.0 strips are never reused.

### INV-V1-CYCLIC — Cyclic longitude circular semantics (PROVEN)

Longitude selection uses circular distance and periodic endpoints (`G01`). For a cyclic longitude coordinate, values equivalent modulo 360° map to the same grid cell; endpoints at ±180°/0°/360° are not duplicated or dropped; `method="nearest"` and refiltering minimize circular angular distance rather than linear absolute difference. Spatial selection is invariant under longitude representation shifts (e.g. `[0, 360)` vs `[-180, 180)`).

### INV-V1-COLUMNS — Reserved event columns disambiguated (PROVEN)

Reserved event-table column names are never overwritten by input coordinates or auxiliary fields. On collision, the input dimension is exposed as `coord_<dim>` (`G02`); selecting by that documented name is total and unambiguous.

### INV-V1-VALID-RANGE — NetCDF/Zarr `valid_range` parity (PROVEN)

Packed inputs decode with `decode_policy="cf-packed-float64-v2"`: values rejected by NetCDF/Zarr `valid_range`/`_FillValue`/scale-offset semantics are masked identically regardless of spool cache reuse, tile order, direct vs cached path, or backend. Cache manifests encode this policy so stale decoded values cannot leak across versions (`S02`).

### INV-V1-MEMORY — Hard memory cap precedence (PROVEN)

For `memory_limit="auto"`, the effective budget is capped by hard cgroup (v1/v2), PBS (`$PBS_RESC_MEM`), and Slurm (`$SLURM_MEM_PER_NODE`, `$SLURM_MEM_PER_CPU * cpus`) limits before applying the 80%-of-available heuristic and 512 MiB floor (`R01`). Planned budgets (`mx.plan()`, `--dry-run`) and executed tile allocation use the same precedence; explicit invalid limits raise rather than silently falling back.
