# Formal invariants and counterexamples

This document is the engineering contract for the v0.2.5 numerical and I/O paths. **PROVEN** means that the property follows from the stated algorithm and is checked against an independent oracle or by exhaustive algebraic assertions over generated inputs; it does not mean that floating-point arithmetic is exact real arithmetic. **CONDITIONAL** means that an assumption must hold at an API boundary. A **COUNTEREXAMPLE** records behavior that is intentionally not an invariant.

Property tests use bounded random generators and Hypothesis/proptest shrinking. A minimized failure is a reproducible counterexample, not merely a failed regression example.

## 1. Quantiles and climatology

### INV-Q01 — Sorting does not change a quantile (PROVEN)

For a finite sample `x`, a permutation `π`, a probability `q ∈ [0,1]`, and method `m ∈ {Type5, Type7}`,

```text
Q_m(x, q).to_bits() == Q_m(π(x), q).to_bits()
Q_m(sort(x), q).to_bits() == Q_m(x, q).to_bits()
```

*Proof sketch.* Both implementations select the same order statistics. Type 5 uses the centered interpolation positions; Type 7 uses `h = (n-1)q + 1`. Permutations do not change order statistics. Bit comparison also excludes accidental last-ULP differences between sorted and unsorted execution paths.

*References:* `src/quantile.rs::{quantile_sorted, quantiles_unsorted, lerp_finite}`; `src/proptests.rs::{quantile_permutation_invariance, quantile_sorted_unsorted_bit_exact}`.

### INV-Q02 — Quantiles are monotone in probability (PROVEN)

For `0 ≤ q_low ≤ q_high ≤ 1`, `Q(q_low) ≤ Q(q_high)` for Type 5 and Type 7.

*Proof sketch.* The interpolation coordinate is nondecreasing in `q`, adjacent order statistics are ordered, and interpolation weights are nonnegative.

*Reference:* `src/proptests.rs::quantile_monotonicity`.

### INV-Q03 — Finite inputs produce finite interpolated quantiles (PROVEN)

For finite samples, including opposite-sign values close to `f64::MAX`, every Type 5/Type 7 result is finite.

*Proof sketch.* `lerp_finite(a,b,w)` evaluates `(1-w)a + wb` instead of `a + w(b-a)`. The latter can overflow in `b-a` even when the exact interpolated value is representable. The implemented weighted sum remains within the convex hull of finite endpoints.

*Verified former counterexample.* `a = -f64::MAX`, `b = f64::MAX`, `w = 0.5`: `b-a` overflows although the answer is zero. The regression is covered by `src/proptests.rs::quantiles_remain_finite_at_extreme_opposite_signs` and the existing unit test in `src/quantile.rs`.

### INV-C01 — Circular smoothing preserves support and climatological ordering (PROVEN)

Where the raw seasonal curve is finite, finalization preserves the raw NaN support and

```text
thresh_low[d] ≤ seas[d] ≤ thresh_high[d].
```

*Proof sketch.* Percentile order gives the inequality before smoothing; the same circular linear moving average preserves it pointwise. Final NaN-bleed protection restores intentionally masked raw DOYs. For February 29 interpolation, `mean_pair_omitnan(Feb28, Mar1)` lies between its two finite endpoints and preserves the same ordering.

*References:* `src/baseline/{fixed.rs,smooth.rs}`; `src/proptests.rs::{fixed_climatology_preserves_order_and_nan_support, feb29_interpolation_preserves_order}`.

### INV-C02 — Moving windows equal independent year masks (PROVEN)

For `Clamp` and `Shrink`, every deduplicated `MovingSchedule` plan is bit-identical to independently constructing the naive inclusive year interval, slicing the same samples, and computing its climatology. Duplicate detection years share exactly one plan; every unique detection year maps to exactly one plan.

*References:* `src/baseline/moving.rs::build_moving_schedule`; `src/proptests.rs::moving_schedule_matches_naive_year_masks`.

### INV-C03 — Centered detrending preserves valid values and their fit mean (PROVEN)

Linear detrending leaves NaNs at exactly the input NaN positions. Over finite valid fit points, the mean of the centered residual equals the original mean within floating-point summation tolerance.

*Proof sketch.* The subtracted trend is `slope * (t - mean_t)`, whose sum over fit points is zero up to roundoff. No interpolation or NaN filling occurs.

*References:* `src/baseline/detrend.rs::detrend_linear_into`; `src/proptests.rs::linear_detrend_preserves_nans_and_fit_mean`.

## 2. Event state machine

### INV-D01 — Production equals the independent scanner (PROVEN)

For random finite/NaN series, `min_duration=1..5`, `max_gap=0..3`, strict and non-strict comparison, and high/low/both modes, production and the naive scanner agree on event count, start/peak/end, duration, intensities, rates, maximum category, and category proportions (within documented float tolerance).

*References:* `src/detect.rs::detect_pixel_with_curves`; `src/proptests.rs::detection_matches_naive_oracle_and_invariants`.

### INV-D02 — NaN never qualifies as an exceedance (PROVEN)

A NaN day never contributes a sample, peak, or category to an event. The implemented `max_gap` operation is a run-interval operation: after two independently valid runs pass `min_duration`, it may join their bounding intervals across non-exceedance days, including NaNs. Thus an event's peak is always finite and every retained run has `duration ≥ min_duration`, but a merged bounding interval need not be NaN-free. This distinction prevents the stronger, false invariant “NaN always breaks a merged event” from being assumed by callers.

*Reference:* `src/proptests.rs::detection_matches_naive_oracle_and_invariants`.

### INV-D03 — Intensity and category bounds (PROVEN)

For signed event direction `s ∈ {-1,+1}`, `s*int_max ≥ s*int_mean`; `0 ≤ category_max ≤ 4`; and the four category proportions sum to at most `1 + 1e-12`.

*Reference:* `src/proptests.rs::detection_matches_naive_oracle_and_invariants`.

### INV-D04 — High/low negation symmetry (PROVEN)

For every day and parameter choice,

```text
high(x, seas, high, low) ≡ low(-x, -seas, -low, -high).
```

Event geometry, duration, category, and onset/decline rates are identical; signed intensities are exact numeric negations (`-0.0` is normalized to `+0.0` where sign is not scientifically meaningful).

*Reference:* `src/proptests.rs::detection_high_low_negation_symmetry`.

### F1 — Onset/decline rates are not sign-constrained (COUNTEREXAMPLE)

With time-varying thresholds, a non-event neighbor can have a larger anomaly than an event endpoint. The adjacent-anomaly formulas may therefore produce a negative onset or negative decline rate; clamping either to zero is incorrect.

For onset, with valid previous sample:

```text
a_start = (a[index_start] + a[index_start-1]) / 2
rate_onset = sign * (a_peak - a_start) / (index_peak-index_start+0.5).
```

Decline is the analogous right-boundary formula. `src/proptests.rs::negative_onset_and_decline_rates_follow_adjacent_anomaly_formula` verifies exact values `-1.0` and `-4/3` in deliberately crossed trend regimes.

### F3 — Crossed thresholds never create dual-direction events (PROVEN)

If `thresh_high[t] < thresh_low[t]`, `event="both"` suppresses exceedance in both directions on that day; no day is marked both high and low. External crossed curves are diagnosed with `crossed_threshold_steps` rather than manufacturing overlapping events.

*References:* `src/detect.rs`; `src/proptests.rs::crossed_thresholds_suppress_both_directions`; `tests/property/test_prop_csr_and_invariants_f2.py::test_f3_crossed_external_curves_suppress_both_on_every_day`.

## 3. CSR, partition, and storage invariants

### INV-CSR01 — CSR offsets are a trusted structural boundary (CONDITIONAL; F2)

A catalog of `n_pixels` pixels and `n_events` events requires an integer offset vector of length `n_pixels+1` satisfying

```text
offsets[0] = 0
offsets[i] ≤ offsets[i+1]
offsets[-1] = n_events.
```

Every untrusted in-memory or persisted input must pass validation before indexing. Nonzero starts, negative/decreasing entries, terminal mismatches, float/bool/timedelta dtypes, and `uint64` values outside signed indexing range raise `ValueError`. The validator is intentionally a trust boundary, not a repair operation.

*References:* `python/marine_extremes/catalog.py::{EventCatalog, _validate_csr_offsets_structure}`; `tests/property/test_prop_csr_and_invariants_f2.py::test_f2_every_malformed_csr_is_rejected_at_both_boundaries`.

### INV-P01 — `divmod` shards are disjoint and exhaustive (PROVEN)

For `q,r = divmod(n_pixels,n_shards)`, shard `i` owns

```text
[start_i, stop_i) = [i*q + min(i,r), i*q + min(i,r) + q + (i<r)).
```

Adjacent endpoints coincide, intervals are pairwise disjoint, and their union is exactly `[0,n_pixels)`. This remains true when `n_shards > n_pixels`, producing empty shards without overlap.

*Reference:* `tests/property/test_prop_csr_and_invariants_f2.py::test_divmod_partitions_are_disjoint_exact_and_allow_empty_shards`.

### INV-Z01 — Zarr shards share no outer chunk (PROVEN)

The selected outer chunk width divides the GCD of all shard widths. Consequently every shard touches a set of outer chunks disjoint from every other shard's set.

*References:* `python/marine_extremes/sharding/region.py::_shard_aligned_zarr_chunks`; `tests/property/test_prop_csr_and_invariants_f2.py::test_zarr_outer_chunks_divide_every_shard_width`.

### INV-T01 — Calendar ordinals and buffered masks round-trip (PROVEN)

For `standard`, `noleap`, `360_day`, and monthly calendars, CF-day encoding/decoding preserves the canonical `(year,month,day)` keys. For a selected half-open period `[first,last)`, the `±5` buffer slice is clipped to the series and its mask is one exactly on the selected period and zero elsewhere.

*References:* `python/marine_extremes/calendar.py::{encode_time_axis, time_to_cf_days, cf_days_to_time, CalendarInfo.slice_with_window_buffer}`; calendar tests in `tests/property/test_prop_csr_and_invariants_f2.py`.

### INV-S01 — Spool transpose round-trip is bit exact (PROVEN)

For each working dtype, writing time×pixel strips and reading pixel×time tiles preserves every IEEE bit pattern, including NaNs, arbitrary strip boundaries, and batch boundaries. Spool/direct scientific comparisons cast the direct array to the *same* working dtype first.

*References:* `src/spool_io.rs` (existing `spool_writer_and_reader_f32_and_f64_roundtrip` unit test); `tests/property/test_prop_spool_me11_me12.py::test_spool_files_chunks_regions_and_masks_match_direct_bit_exactly`. The low-level writer/reader helpers are private Rust module internals; randomized end-to-end coverage therefore uses their public Python spool path.

### F4 — Cross-`working_dtype` bit equality is false (COUNTEREXAMPLE)

`float32` and `float64` are different numerical experiments. For example, `float64(float32(1)+epsilon)` can exceed `1.0` while its `float32` cast equals `1.0`; strict high detection produces an event in f64 and none in f32. The required invariant is parity with a direct array cast to the requested dtype, not parity between dtypes.

*Reference:* `tests/property/test_prop_spool_me11_me12.py::test_f4_cross_dtype_rounding_boundary_is_explicit_not_assumed_equal`.

## 4. I/O equivalence invariants and v0.2.5 bug map

| Bug / invariant | Required property | Rust `proptest` / existing Rust unit | Python `hypothesis` property |
|---|---|---|---|
| **ME-06 / ME-09** multifile ordering | Mixed CF epochs and packed data decode to chronological data independent of lexical filenames and input path order; duplicates/non-monotonic time are rejected; descriptors close. | — | `test_prop_multifile_me06_me09.py::{test_multifile_matches_chronological_concat_and_path_permutations, test_duplicate_and_nonmonotonic_timestamps_are_rejected_without_fd_leaks}` |
| **ME-10** CF auxiliary selection | `average_T1/T2/DT` and `time_bnds` are auxiliary; automatic selection and inspection pick the same primary variable; multiple scientific time variables raise. | — | `test_prop_cf_aux_me10.py` (three properties) |
| **ME-11 / ME-12** spool/chunk parity | Arbitrary file splits, chunks, regions, masks, and working dtypes match direct arrays bit-for-bit; caches hit and invalidate on member changes. | Existing `src/spool_io.rs` f32/f64 round-trip unit | `test_prop_spool_me11_me12.py` |
| **ME-13** shard merge | Shuffled, uneven, and empty NetCDF4/Zarr/Parquet shards reproduce single-node event tables, CSR offsets, and grids; `open_shards` equals merge. | — | `test_prop_merge_me13.py::test_shuffled_shards_merge_to_single_node_and_open_shards` |
| **ME-07** rank-preserving sinks | 2D/3D/4D, singleton depth, and all-NaN pixels round-trip through memory, NetCDF4, Zarr, and Parquet without changing events, CSR, or grids. | — | `test_prop_netcdf_4d_me07.py::test_every_rank_and_sink_preserves_events_csr_and_grids` |
| **F2** malformed CSR | Every malformed offset/dtype case raises at both catalog and extraction boundaries. | — | `test_prop_csr_and_invariants_f2.py::test_f2_every_malformed_csr_is_rejected_at_both_boundaries` |
| **F1** adjacent rates | Negative rates follow the exact adjacent-anomaly equations under varying thresholds. | `negative_onset_and_decline_rates_follow_adjacent_anomaly_formula` | — |
| **F3** crossed external curves | Same-day high/low overlap is impossible; crossed days are suppressed and diagnosed. | `crossed_thresholds_suppress_both_directions` | `test_f3_crossed_external_curves_suppress_both_on_every_day` |
| **F4** working dtype | Spool matches its same-dtype direct cast; cross-dtype equality is explicitly rejected as an invariant. | Existing spool dtype unit | `test_f4_cross_dtype_rounding_boundary_is_explicit_not_assumed_equal` |
| Extreme-value quantile overflow | Finite opposite-sign samples never overflow during interpolation. | `quantiles_remain_finite_at_extreme_opposite_signs` | — |

## 5. Execution contract

```bash
cargo fmt --check
cargo clippy --lib --tests -- -D warnings
cargo test --lib
ruff check tests/property
PYTHONPATH="$PWD/python" pytest tests/property -v
```

The default Hypothesis profile uses 25 examples with no per-example deadline for I/O tests; pure-array properties opt into 50 examples. Tests use small shapes to keep the complete Python property suite below the 60-second CI budget while preserving shrinking. No test requires `maturin develop` or modifies the shared conda environment.
