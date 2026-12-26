//! Property tests for numerical and state-machine invariants.
//!
//! The event oracle below intentionally uses simple vectors and independent control flow;
//! it shares no scanner or event-metric implementation with the production detector.

use crate::baseline::{
    build_moving_schedule, build_window_plan, compute_pixel_climatology_into, detrend_pixel_into,
    ClimatologyScratch, DetrendScratch,
};
use crate::compat::{
    BoundPolicy, CompatConfig, DetrendOrder, EventMode, Feb29Mode, MovingBoundary, ThresholdMethod,
};
use crate::detect::{detect_pixel_with_curves, DetectDiagnostics, DetectParams, EventRecord};
use crate::quantile::{quantile_sorted, quantiles_unsorted, QuantileMethod};
use proptest::prelude::*;

fn finite_values(max_len: usize) -> impl Strategy<Value = Vec<f64>> {
    prop::collection::vec(-1.0e6f64..1.0e6, 1..=max_len)
}

#[allow(clippy::too_many_arguments)]
fn detect(
    values: &[f64],
    seas: &[f64],
    high: &[f64],
    low: &[f64],
    mode: EventMode,
    min_duration: usize,
    max_gap: usize,
    strict: bool,
) -> (Vec<EventRecord>, DetectDiagnostics) {
    let compat = CompatConfig {
        strict_inequality: strict,
        ..CompatConfig::default()
    };
    let params = DetectParams {
        event_mode: mode,
        min_duration,
        max_gap,
        max_pad_length: 0,
        lower_bound: None,
        bound_policy: BoundPolicy::Flag,
        compat,
    };
    let mut pad = Vec::new();
    let mut diagnostics = DetectDiagnostics::default();
    let events = detect_pixel_with_curves(
        0,
        values,
        seas,
        high,
        low,
        &params,
        &mut pad,
        None,
        None,
        None,
        None,
        None,
        None,
        Some(&mut diagnostics),
    );
    (events, diagnostics)
}

#[derive(Debug)]
struct NaiveEvent {
    event_type: i8,
    start: usize,
    peak: usize,
    end: usize,
    int_max: f64,
    int_mean: f64,
    rate_onset: f64,
    rate_decline: f64,
    category_max: i8,
    proportions: [f64; 4],
}

#[allow(clippy::too_many_arguments)]
fn naive_direction(
    values: &[f64],
    seas: &[f64],
    threshold: &[f64],
    other: &[f64],
    is_high: bool,
    min_duration: usize,
    max_gap: usize,
    strict: bool,
) -> Vec<NaiveEvent> {
    fn exceeds(v: f64, th: f64, other: f64, high: bool, strict: bool) -> bool {
        if !(v.is_finite() && th.is_finite() && other.is_finite()) {
            return false;
        }
        if high {
            if th < other - 1e-12 {
                return false;
            }
            v > th || (!strict && v == th && other < th)
        } else {
            if th > other + 1e-12 {
                return false;
            }
            v < th || (!strict && v == th && other > th)
        }
    }

    let n = values.len();
    let mut exceed = vec![false; n];
    for t in 0..n {
        if values[t].is_finite() && seas[t].is_finite() && threshold[t].is_finite() {
            exceed[t] = exceeds(values[t], threshold[t], other[t], is_high, strict);
        }
    }

    let mut runs = Vec::new();
    let mut t = 0;
    while t < n {
        if !exceed[t] {
            t += 1;
            continue;
        }
        let start = t;
        while t + 1 < n && exceed[t + 1] {
            t += 1;
        }
        if t - start + 1 >= min_duration {
            runs.push((start, t));
        }
        t += 1;
    }
    let mut merged: Vec<(usize, usize)> = Vec::new();
    for (start, end) in runs {
        if let Some(last) = merged.last_mut() {
            if start - last.1 - 1 <= max_gap {
                last.1 = end;
                continue;
            }
        }
        merged.push((start, end));
    }

    let sign = if is_high { 1.0 } else { -1.0 };
    let mut result = Vec::new();
    for (start, end) in merged {
        let mut peak = start;
        let mut int_max = f64::NAN;
        let mut best = f64::NEG_INFINITY;
        let mut sum = 0.0;
        let mut valid_n = 0usize;
        let mut category_max = 1i8;
        let mut counts = [0usize; 4];
        for i in start..=end {
            if !(values[i].is_finite() && seas[i].is_finite() && threshold[i].is_finite()) {
                continue;
            }
            let anomaly = values[i] - seas[i];
            let magnitude = sign * anomaly;
            if magnitude > best {
                best = magnitude;
                peak = i;
                int_max = anomaly;
            }
            sum += anomaly;
            valid_n += 1;
            let delta = threshold[i] - seas[i];
            let ratio = if sign * delta > 1e-12 {
                anomaly / delta
            } else if exceed[i] || magnitude >= 0.0 {
                1.0
            } else {
                0.0
            };
            let category = (ratio.floor() as i32).clamp(0, 4);
            category_max = category_max.max(category as i8);
            if (1..=4).contains(&category) {
                counts[category as usize - 1] += 1;
            }
        }
        let int_mean = sum / valid_n as f64;
        let a_peak = values[peak] - seas[peak];
        let boundary_anomaly = |i: usize| values[i] - seas[i];
        let (a_start, dt_start) = if start > 0
            && values[start - 1].is_finite()
            && seas[start - 1].is_finite()
            && threshold[start - 1].is_finite()
        {
            (
                0.5 * (boundary_anomaly(start) + boundary_anomaly(start - 1)),
                (peak - start) as f64 + 0.5,
            )
        } else {
            (
                boundary_anomaly(start),
                if peak == start {
                    1.0
                } else {
                    (peak - start) as f64
                },
            )
        };
        let (a_end, dt_end) = if end + 1 < n
            && values[end + 1].is_finite()
            && seas[end + 1].is_finite()
            && threshold[end + 1].is_finite()
        {
            (
                0.5 * (boundary_anomaly(end) + boundary_anomaly(end + 1)),
                (end - peak) as f64 + 0.5,
            )
        } else {
            (
                boundary_anomaly(end),
                if peak == end {
                    1.0
                } else {
                    (end - peak) as f64
                },
            )
        };
        result.push(NaiveEvent {
            event_type: if is_high { 1 } else { -1 },
            start,
            peak,
            end,
            int_max,
            int_mean,
            rate_onset: sign * (a_peak - a_start) / dt_start,
            rate_decline: sign * (a_peak - a_end) / dt_end,
            category_max,
            proportions: counts.map(|c| c as f64 / (end - start + 1) as f64),
        });
    }
    result
}

fn assert_close(actual: f64, expected: f64) -> Result<(), TestCaseError> {
    if expected.is_nan() {
        prop_assert!(actual.is_nan());
    } else {
        let tolerance = 2e-11 * (1.0 + expected.abs());
        prop_assert!(
            (actual - expected).abs() <= tolerance,
            "{actual} != {expected}"
        );
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn compare_with_naive(
    values: &[f64],
    seas: &[f64],
    high: &[f64],
    low: &[f64],
    mode: EventMode,
    min_duration: usize,
    max_gap: usize,
    strict: bool,
) -> Result<(), TestCaseError> {
    let (events, _) = detect(values, seas, high, low, mode, min_duration, max_gap, strict);
    let mut expected = Vec::new();
    if mode != EventMode::Low {
        expected.extend(naive_direction(
            values,
            seas,
            high,
            low,
            true,
            min_duration,
            max_gap,
            strict,
        ));
    }
    if mode != EventMode::High {
        expected.extend(naive_direction(
            values,
            seas,
            low,
            high,
            false,
            min_duration,
            max_gap,
            strict,
        ));
    }
    if mode == EventMode::Both {
        expected.sort_unstable_by_key(|event| (event.start, -event.event_type));
    }
    prop_assert_eq!(events.len(), expected.len());
    for (actual, reference) in events.iter().zip(expected.iter()) {
        prop_assert_eq!(actual.event_type, reference.event_type);
        prop_assert_eq!(actual.index_start as usize, reference.start);
        prop_assert_eq!(actual.index_peak as usize, reference.peak);
        prop_assert_eq!(actual.index_end as usize, reference.end);
        prop_assert_eq!(
            actual.duration as usize,
            reference.end - reference.start + 1
        );
        assert_close(actual.int_max, reference.int_max)?;
        assert_close(actual.int_mean, reference.int_mean)?;
        assert_close(actual.rate_onset, reference.rate_onset)?;
        assert_close(actual.rate_decline, reference.rate_decline)?;
        prop_assert_eq!(actual.category_max, reference.category_max);
        let got_p = [
            actual.p_moderate,
            actual.p_strong,
            actual.p_severe,
            actual.p_extreme,
        ];
        for (a, b) in got_p.into_iter().zip(reference.proportions) {
            assert_close(a, b)?;
        }
    }
    for event in &events {
        prop_assert!(values[event.index_peak as usize].is_finite());
        prop_assert!(event.duration as usize >= min_duration);
        let sign = f64::from(event.event_type);
        prop_assert!(sign * event.int_max + 1e-12 >= sign * event.int_mean);
        prop_assert!((0..=4).contains(&event.category_max));
        prop_assert!(
            event.p_moderate + event.p_strong + event.p_severe + event.p_extreme <= 1.0 + 1e-12
        );
    }
    Ok(())
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(40))]

    #[test]
    fn quantile_sorted_unsorted_permutation_and_monotonic(
        mut values in finite_values(64),
        q1 in 0.0f64..=1.0,
        q2 in 0.0f64..=1.0,
        swaps in prop::collection::vec((any::<proptest::sample::Index>(), any::<proptest::sample::Index>()), 0..20),
        method in prop::sample::select(vec![QuantileMethod::Type5, QuantileMethod::Type7]),
    ) {
        let mut sorted = values.clone();
        sorted.sort_by(f64::total_cmp);
        let direct_low = quantile_sorted(&sorted, q1, method);
        let direct_high = quantile_sorted(&sorted, q2, method);
        let mut work = values.clone();
        let (unsorted_high, unsorted_low) = quantiles_unsorted(&mut work, Some(q2), Some(q1), method);
        prop_assert_eq!(direct_low.to_bits(), unsorted_low.to_bits());
        prop_assert_eq!(direct_high.to_bits(), unsorted_high.to_bits());
        if q1 <= q2 {
            prop_assert!(direct_low <= direct_high);
        } else {
            prop_assert!(direct_high <= direct_low);
        }
        let original = quantile_sorted(&sorted, q1, method);
        for (a, b) in swaps {
            let ai = a.index(values.len());
            let bi = b.index(values.len());
            values.swap(ai, bi);
        }
        values.sort_by(f64::total_cmp);
        prop_assert_eq!(original.to_bits(), quantile_sorted(&values, q1, method).to_bits());
        prop_assert!(original.is_finite());
    }

    #[test]
    fn quantile_extreme_opposite_sign_is_finite(
        q in 0.0f64..=1.0,
        method in prop::sample::select(vec![QuantileMethod::Type5, QuantileMethod::Type7]),
        extra in prop::collection::vec(-1.0e300f64..1.0e300, 0..8),
    ) {
        let scale = f64::MAX / 4.0;
        let mut values = vec![-scale, scale];
        values.extend(extra);
        let mut sorted = values.clone();
        sorted.sort_by(f64::total_cmp);
        let expected = quantile_sorted(&sorted, q, method);
        let got = quantiles_unsorted(&mut values, Some(q), Some(q), method);
        prop_assert!(expected.is_finite());
        prop_assert_eq!(expected.to_bits(), got.0.to_bits());
        prop_assert_eq!(expected.to_bits(), got.1.to_bits());
    }

    #[test]
    fn detection_matches_naive_oracle_and_invariants(
        values in prop::collection::vec(prop::option::weighted(0.18, -8.0f64..8.0), 1..70),
        seas in prop::collection::vec(-2.0f64..2.0, 1..70),
        high_offsets in prop::collection::vec(0.2f64..3.0, 1..70),
        low_offsets in prop::collection::vec(0.2f64..3.0, 1..70),
        min_duration in 1usize..=5,
        max_gap in 0usize..=3,
        strict in any::<bool>(),
        mode in prop::sample::select(vec![EventMode::High, EventMode::Low, EventMode::Both]),
    ) {
        let n = values.len().min(seas.len()).min(high_offsets.len()).min(low_offsets.len());
        let values: Vec<f64> = values[..n].iter().map(|v| v.unwrap_or(f64::NAN)).collect();
        let seas = &seas[..n];
        let high: Vec<f64> = seas.iter().zip(&high_offsets).map(|(s, d)| s + d).collect();
        let low: Vec<f64> = seas.iter().zip(&low_offsets).map(|(s, d)| s - d).collect();
        compare_with_naive(&values, seas, &high, &low, mode, min_duration, max_gap, strict)?;
    }

    #[test]
    fn detection_high_low_negation_symmetry(
        values in prop::collection::vec(prop::option::weighted(0.12, -8.0f64..8.0), 1..60),
        high_offsets in prop::collection::vec(0.2f64..3.0, 1..60),
        low_offsets in prop::collection::vec(0.2f64..3.0, 1..60),
        min_duration in 1usize..=5,
        max_gap in 0usize..=3,
        strict in any::<bool>(),
    ) {
        let n = values.len().min(high_offsets.len()).min(low_offsets.len());
        let values: Vec<f64> = values[..n].iter().map(|v| v.unwrap_or(f64::NAN)).collect();
        let seas = vec![0.25; n];
        let high: Vec<f64> = high_offsets[..n].to_vec();
        let low: Vec<f64> = low_offsets[..n].iter().map(|v| -v).collect();
        let (high_events, _) = detect(&values, &seas, &high, &low, EventMode::High, min_duration, max_gap, strict);
        let neg_values: Vec<f64> = values.iter().map(|v| -v).collect();
        let neg_seas: Vec<f64> = seas.iter().map(|v| -v).collect();
        let neg_high: Vec<f64> = low.iter().map(|v| -v).collect();
        let neg_low: Vec<f64> = high.iter().map(|v| -v).collect();
        let (low_events, _) = detect(&neg_values, &neg_seas, &neg_high, &neg_low, EventMode::Low, min_duration, max_gap, strict);
        prop_assert_eq!(high_events.len(), low_events.len());
        for (h, l) in high_events.iter().zip(&low_events) {
            prop_assert_eq!((h.index_start, h.index_peak, h.index_end, h.duration), (l.index_start, l.index_peak, l.index_end, l.duration));
            prop_assert_eq!(h.event_type, -l.event_type);
            prop_assert_eq!(h.category_max, l.category_max);
            prop_assert_eq!(h.int_max.to_bits(), (-l.int_max).to_bits());
            prop_assert_eq!(h.int_mean.to_bits(), (-l.int_mean).to_bits());
            prop_assert!(h.rate_onset == l.rate_onset || (h.rate_onset.is_nan() && l.rate_onset.is_nan()));
            prop_assert!(h.rate_decline == l.rate_decline || (h.rate_decline.is_nan() && l.rate_decline.is_nan()));
        }
    }

    #[test]
    fn crossed_thresholds_suppress_both_directions(
        values in finite_values(50),
        offsets in prop::collection::vec(0.01f64..4.0, 1..50),
        strict in any::<bool>(),
    ) {
        let n = values.len().min(offsets.len());
        let values = &values[..n];
        let seas = vec![0.0; n];
        let high: Vec<f64> = offsets[..n].iter().map(|d| -d).collect();
        let low: Vec<f64> = offsets[..n].to_vec();
        let (events, diagnostics) = detect(values, &seas, &high, &low, EventMode::Both, 1, 3, strict);
        prop_assert!(events.is_empty());
        prop_assert_eq!(diagnostics.crossed_threshold_steps, n as u64);
    }

    #[test]
    fn fixed_climatology_preserves_order_and_nan_support(
        values in prop::collection::vec(prop::option::weighted(0.2, -20.0f64..30.0), 24..=96),
        years_n in 2usize..=4,
        smooth_width in prop::sample::select(vec![1usize, 3, 5, 7]),
    ) {
        let year_len = 12usize;
        let n = years_n * year_len;
        prop_assume!(values.len() >= n);
        let values: Vec<f64> = values[..n].iter().map(|v| v.unwrap_or(f64::NAN)).collect();
        let years: Vec<i32> = (0..years_n).flat_map(|y| std::iter::repeat_n(2000 + y as i32, year_len)).collect();
        let doys: Vec<u16> = (0..years_n).flat_map(|_| 1..=year_len as u16).collect();
        let plan = build_window_plan(&years, &doys, &vec![1; n], year_len, 0, Feb29Mode::WindowDirect);
        let mut scratch = ClimatologyScratch::new(year_len);
        compute_pixel_climatology_into(&values, &plan, 0.9, 0.1, ThresholdMethod::Percentile, smooth_width, 0.0, 0, &CompatConfig::default(), &mut scratch);
        for d in 0..year_len {
            prop_assert_eq!(scratch.seas[d].is_nan(), scratch.raw_seas[d].is_nan());
            prop_assert_eq!(scratch.thresh_high[d].is_nan(), scratch.raw_high[d].is_nan());
            prop_assert_eq!(scratch.thresh_low[d].is_nan(), scratch.raw_low[d].is_nan());
            if scratch.seas[d].is_finite() {
                prop_assert!(scratch.thresh_low[d] <= scratch.seas[d]);
                prop_assert!(scratch.seas[d] <= scratch.thresh_high[d]);
            }
        }
    }

    #[test]
    fn feb29_interpolation_preserves_order(
        values in prop::collection::vec(-20.0f64..30.0, 732..=732),
    ) {
        let years: Vec<i32> = [2000, 2004].into_iter().flat_map(|y| std::iter::repeat_n(y, 366)).collect();
        let doys: Vec<u16> = (0..2).flat_map(|_| 1..=366).collect();
        let plan = build_window_plan(&years, &doys, &vec![1; 732], 366, 0, Feb29Mode::Interp5961);
        let mut scratch = ClimatologyScratch::new(366);
        compute_pixel_climatology_into(&values, &plan, 0.9, 0.1, ThresholdMethod::Percentile, 1, 0.0, 0, &CompatConfig::default(), &mut scratch);
        for curve in [&scratch.seas, &scratch.thresh_high, &scratch.thresh_low] {
            let mid = curve[59];
            prop_assert!(mid >= curve[58].min(curve[60]));
            prop_assert!(mid <= curve[58].max(curve[60]));
        }
        prop_assert!(scratch.thresh_low[59] <= scratch.seas[59]);
        prop_assert!(scratch.seas[59] <= scratch.thresh_high[59]);
    }

    #[test]
    fn moving_schedule_matches_naive_year_masks(
        years_n in 2usize..=9,
        det_years in prop::collection::vec(2000i32..2009, 1..20),
        window_years in 1usize..=12,
        center in any::<bool>(),
        boundary in prop::sample::select(vec![MovingBoundary::Clamp, MovingBoundary::Shrink]),
    ) {
        prop_assume!(det_years.iter().all(|y| (*y as usize) < 2000 + years_n));
        let year_len = 4usize;
        let clim_years: Vec<i32> = (0..years_n).flat_map(|y| std::iter::repeat_n(2000 + y as i32, year_len)).collect();
        let clim_doys: Vec<u16> = (0..years_n).flat_map(|_| 1..=year_len as u16).collect();
        let schedule = build_moving_schedule(&clim_years, &clim_doys, &det_years, year_len, window_years, center, boundary, 0, Feb29Mode::WindowDirect);
        let values: Vec<f64> = (0..clim_years.len()).map(|i| (i % 17) as f64 - 4.0).collect();
        let mut expected_sc = ClimatologyScratch::new(year_len);
        let mut actual_sc = ClimatologyScratch::new(year_len);
        let y_min = 2000;
        let y_max = 2000 + years_n as i32 - 1;
        for (yi, &year) in schedule.det_unique_years.iter().enumerate() {
            let eff = match boundary {
                MovingBoundary::Clamp => window_years.min(years_n),
                MovingBoundary::Shrink => window_years.min(2 * years_n),
            } as i32;
            let left = if center { (eff - 1) / 2 } else { eff - 1 };
            let right = if center { eff - 1 - left } else { 0 };
            let mut ws = year - left;
            let mut we = year + right;
            match boundary {
                MovingBoundary::Clamp => {
                    if ws < y_min { let shift = y_min - ws; ws = y_min; we = (we + shift).min(y_max); }
                    if we > y_max { let shift = we - y_max; we = y_max; ws = (ws - shift).max(y_min); }
                }
                MovingBoundary::Shrink => { ws = ws.max(y_min); we = we.min(y_max); }
            }
            let matching: Vec<usize> = schedule.window_output_years.iter().enumerate().filter_map(|(w, ys)| ys.contains(&yi).then_some(w)).collect();
            prop_assert_eq!(matching.len(), 1);
            let w = matching[0];
            let mask: Vec<u8> = clim_years.iter().map(|y| u8::from(*y >= ws && *y <= we)).collect();
            let plan = build_window_plan(&clim_years, &clim_doys, &mask, year_len, 0, Feb29Mode::WindowDirect);
            compute_pixel_climatology_into(&values, &plan, 0.9, 0.1, ThresholdMethod::Percentile, 3, 0.0, 0, &CompatConfig::default(), &mut expected_sc);
            compute_pixel_climatology_into(&values, &schedule.plans[w], 0.9, 0.1, ThresholdMethod::Percentile, 3, 0.0, 0, &CompatConfig::default(), &mut actual_sc);
            for d in 0..year_len {
                prop_assert_eq!(actual_sc.seas[d].to_bits(), expected_sc.seas[d].to_bits());
                prop_assert_eq!(actual_sc.thresh_high[d].to_bits(), expected_sc.thresh_high[d].to_bits());
                prop_assert_eq!(actual_sc.thresh_low[d].to_bits(), expected_sc.thresh_low[d].to_bits());
                prop_assert_eq!(actual_sc.n_valid[d], expected_sc.n_valid[d]);
            }
        }
    }

    #[test]
    fn linear_detrend_preserves_nans_and_fit_mean(
        values in prop::collection::vec(prop::option::weighted(0.15, -100.0f64..100.0), 3..80),
        fit in prop::collection::vec(any::<bool>(), 3..80),
    ) {
        let n = values.len().min(fit.len());
        let values: Vec<f64> = values[..n].iter().map(|v| v.unwrap_or(f64::NAN)).collect();
        let fit_mask: Vec<u8> = fit[..n].iter().map(|b| u8::from(*b)).collect();
        prop_assume!((0..n).filter(|i| fit_mask[*i] != 0 && values[*i].is_finite()).count() >= 3);
        let mut scratch = DetrendScratch::new(n, 0);
        detrend_pixel_into(&values, &fit_mask, DetrendOrder::Linear, None, 0, false, &mut scratch);
        let original_mean = (0..n).filter(|i| fit_mask[*i] != 0 && values[*i].is_finite()).map(|i| values[i]).sum::<f64>() / (0..n).filter(|i| fit_mask[*i] != 0 && values[*i].is_finite()).count() as f64;
        let residual_mean = (0..n).filter(|i| fit_mask[*i] != 0 && values[*i].is_finite()).map(|i| scratch.out[i]).sum::<f64>() / (0..n).filter(|i| fit_mask[*i] != 0 && values[*i].is_finite()).count() as f64;
        for i in 0..n {
            prop_assert_eq!(scratch.out[i].is_nan(), values[i].is_nan());
        }
        prop_assert!((residual_mean - original_mean).abs() <= 1e-9 * (1.0 + original_mean.abs()));
    }
}

#[test]
fn negative_onset_and_decline_rates_follow_adjacent_anomaly_formula() {
    let values = vec![6.0, 5.0, 4.0, 0.0, 5.0, 4.0, 10.0];
    let seas = vec![0.0; 7];
    let high = vec![7.0, 2.0, 2.0, 2.0, 2.0, 2.0, 20.0];
    let low = vec![-2.0; 7];
    let (events, _) = detect(&values, &seas, &high, &low, EventMode::High, 2, 0, true);
    assert_eq!(events.len(), 2);
    // Adjacent non-event anomalies are valid rate endpoints even when they exceed the peak.
    assert_eq!(events[0].rate_onset, -1.0);
    assert_eq!(events[0].rate_decline, 2.0);
    assert_eq!(events[1].rate_onset, 5.0);
    assert_eq!(events[1].rate_decline, -4.0 / 3.0);
}
