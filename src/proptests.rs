//! Property tests for numerical and state-machine invariants.
//!
//! The event oracle below intentionally uses simple vectors and independent control flow;
//! it shares no scanner or event-metric implementation with the production detector.

use crate::baseline::{
    build_moving_schedule, build_window_plan, compute_pixel_climatology_into, detrend_pixel_into,
    ClimatologyScratch, DetrendScratch,
};
use crate::compat::{
    BoundPolicy, CompatConfig, DetrendOrder, EventMode, Feb29Mode, MovingBoundary, SmoothNanPolicy,
    ThresholdMethod,
};
use crate::detect::{detect_pixel_with_curves, DetectDiagnostics, DetectParams, EventRecord};
use crate::quantile::{quantile_sorted, quantiles_unsorted, QuantileMethod};
use numpy::{PyArray2, PyArrayMethods, PyReadonlyArray1, ToPyArray};
use proptest::prelude::*;
use pyo3::types::{PyAnyMethods, PyModule};
use pyo3::{Bound, PyAny, Python};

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
        input_f32: false,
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
        prop_assert!(actual.is_nan(), "expected NaN, got {actual}");
    } else {
        let tolerance = 2e-11 * (1.0 + expected.abs());
        prop_assert!(
            (actual - expected).abs() <= tolerance,
            "{actual} != {expected}"
        );
    }
    Ok(())
}

fn naive_circular_smooth(raw: &[f64], width: usize, ignore_nan: bool) -> Vec<f64> {
    let n = raw.len();
    let h = width / 2;
    (0..n)
        .map(|d| {
            let mut sum = 0.0;
            let mut count = 0usize;
            let mut nan = false;
            for k in 0..width {
                let v = raw[(d + n + k - h) % n];
                if v.is_nan() {
                    nan = true;
                } else {
                    sum += v;
                    count += 1;
                }
            }
            if !raw[d].is_finite() || (!ignore_nan && nan) || count == 0 {
                f64::NAN
            } else {
                sum / count as f64
            }
        })
        .collect()
}

fn naive_linear_ols(values: &[f64], fit_mask: &[u8]) -> (Vec<f64>, [f64; 3]) {
    let valid: Vec<usize> = (0..values.len())
        .filter(|&i| fit_mask[i] != 0 && values[i].is_finite())
        .collect();
    let mean_t = valid.iter().map(|&i| i as f64).sum::<f64>() / valid.len() as f64;
    let mean_y = valid.iter().map(|&i| values[i]).sum::<f64>() / valid.len() as f64;
    let s_tt = valid
        .iter()
        .map(|&i| {
            let dt = i as f64 - mean_t;
            dt * dt
        })
        .sum::<f64>();
    let slope = if s_tt > 1.0e-18 {
        valid
            .iter()
            .map(|&i| (i as f64 - mean_t) * (values[i] - mean_y))
            .sum::<f64>()
            / s_tt
    } else {
        0.0
    };
    let out = values
        .iter()
        .enumerate()
        .map(|(i, &v)| {
            if v.is_nan() {
                f64::NAN
            } else if s_tt > 1.0e-18 {
                v - slope * (i as f64 - mean_t)
            } else {
                v
            }
        })
        .collect();
    (out, [mean_y, slope, 0.0])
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

fn py_array_vec<T: numpy::Element + Copy>(owner: &Bound<'_, PyAny>, key: &str) -> Vec<T> {
    owner
        .get_item(key)
        .unwrap()
        .extract::<PyReadonlyArray1<'_, T>>()
        .unwrap()
        .as_slice()
        .unwrap()
        .to_vec()
}

trait SpoolBits: numpy::Element + Copy {
    fn spool_bits(self) -> u64;
}

impl SpoolBits for f32 {
    fn spool_bits(self) -> u64 {
        u64::from(self.to_bits())
    }
}

impl SpoolBits for f64 {
    fn spool_bits(self) -> u64 {
        self.to_bits()
    }
}

pub(crate) fn initialize_python_with_numpy() {
    static INIT: std::sync::OnceLock<()> = std::sync::OnceLock::new();
    INIT.get_or_init(|| {
        let output = std::process::Command::new("python")
            .args(["-c", "import numpy; print(numpy.__path__[0])"])
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "NumPy is required for Python-bound Rust properties"
        );
        let numpy_path =
            std::path::PathBuf::from(std::str::from_utf8(&output.stdout).unwrap().trim());
        let site_packages = numpy_path.parent().unwrap().to_path_buf();
        Python::initialize();
        Python::attach(|py| {
            py.import("sys")
                .unwrap()
                .getattr("path")
                .unwrap()
                .call_method1("insert", (0, site_packages.to_string_lossy().to_string()))
                .unwrap();
            py.import("numpy").unwrap();
        });
    });
}

fn check_spool_roundtrip<T: SpoolBits>(
    values: &[T],
    n_time: usize,
    n_pixels: usize,
    batch: usize,
    split: usize,
) -> Result<(), TestCaseError> {
    use std::sync::atomic::{AtomicU64, Ordering};
    static NEXT_DIR: AtomicU64 = AtomicU64::new(0);

    struct TempDirGuard(std::path::PathBuf);
    impl Drop for TempDirGuard {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    let root = loop {
        let path = std::env::temp_dir().join(format!(
            "marine-extremes-spool-prop-{}-{}",
            std::process::id(),
            NEXT_DIR.fetch_add(1, Ordering::Relaxed)
        ));
        match std::fs::create_dir(&path) {
            Ok(()) => break path,
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(e) => panic!("cannot create temporary spool directory: {e}"),
        }
    };
    let _guard = TempDirGuard(root.clone());
    let paths = vec![
        root.join("left.spool").to_string_lossy().into_owned(),
        root.join("right.spool").to_string_lossy().into_owned(),
    ];
    let bounds = vec![(0, split), (split, n_pixels)];
    initialize_python_with_numpy();
    Python::attach(|py| {
        let module = PyModule::new(py, "_core").unwrap();
        crate::_core(&module).unwrap();
        let writer = module
            .getattr("SpoolWriter")
            .unwrap()
            .call1((
                paths.clone(),
                bounds.clone(),
                n_time,
                std::mem::size_of::<T>(),
            ))
            .unwrap();
        for start in (0..n_time).step_by(batch) {
            let stop = (start + batch).min(n_time);
            let rows = stop - start;
            let batch_values = values[start * n_pixels..stop * n_pixels].to_vec();
            let array = numpy::ndarray::Array2::from_shape_vec((rows, n_pixels), batch_values)
                .unwrap()
                .to_pyarray(py);
            writer.call_method1("submit_batch", (array,)).unwrap();
        }
        writer.call_method0("finish").unwrap();
        let dst = unsafe { PyArray2::<T>::new(py, [n_pixels, n_time], false) };
        let read = module.getattr("read_spool_strip_into").unwrap();
        for (path, &(c0, c1)) in paths.iter().zip(&bounds) {
            let width = c1 - c0;
            read.call1((path, n_time, width, &dst, c0, 0, width, 0, n_time))
                .unwrap();
        }
        let actual = dst.readonly();
        let actual = actual.as_slice().unwrap();
        for p in 0..n_pixels {
            for t in 0..n_time {
                prop_assert_eq!(
                    actual[p * n_time + t].spool_bits(),
                    values[t * n_pixels + p].spool_bits()
                );
            }
        }
        Ok(())
    })?;
    Ok(())
}

#[test]
fn gap_merged_membership_can_overlap() {
    let params = DetectParams {
        event_mode: EventMode::Both,
        min_duration: 1,
        max_gap: 1,
        max_pad_length: 0,
        lower_bound: None,
        input_f32: false,
        bound_policy: BoundPolicy::Flag,
        compat: CompatConfig::default(),
    };
    let mut flags = [0; 3];
    let events = detect_pixel_with_curves(
        0,
        &[2., -2., 2.],
        &[0.; 3],
        &[1.; 3],
        &[-1.; 3],
        &params,
        &mut Vec::new(),
        None,
        None,
        None,
        None,
        None,
        Some((&mut [0.; 6], &mut flags)),
        None,
    );
    assert_eq!(events.len(), 2);
    assert_eq!(flags.map(|f| f & (2 | 4)), [2, 4, 2]); // Daily exceedances.
    assert_eq!(flags.map(|f| f & (8 | 16)), [8, 8 | 16, 8]); // Event membership.
}

#[test]
fn long_window_run_splits_without_losing_samples() {
    let n = u16::MAX as usize + 2;
    let plan = build_window_plan(
        &vec![2000; n],
        &vec![1; n],
        &vec![1; n],
        1,
        1,
        Feb29Mode::WindowDirect,
    );
    let crate::baseline::WindowSamples::DirectRuns { runs, expected } = plan.samples else {
        panic!()
    };
    assert_eq!(runs[0], [(0, u16::MAX), (u16::MAX as u32, 2)]);
    assert_eq!(expected, [n]);
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(40))]

    #[test]
    fn padding_extreme_endpoints_stays_finite(gap in 1usize..=40, extra in 0usize..=10) {
        let mut values = vec![f64::NAN; gap + 2];
        values[0] = -1e308;
        values[gap + 1] = 1e308;
        let mut out = Vec::new();
        crate::detect::pad_short_gaps(&values, gap + extra, &mut out);
        prop_assert!(out.iter().all(|x| x.is_finite()));
        prop_assert!(out.is_sorted());
    }

    #[test]
    fn merged_window_runs_match_boolean_inclusion(
        samples in prop::collection::vec((1u16..=12, prop::bool::weighted(0.25)), 1..=128),
        half in 1usize..=24,
    ) {
        let n = samples.len();
        let (doys, mask): (Vec<_>, Vec<_>) = samples.iter().map(|&(d, keep)| (d, u8::from(keep))).unzip();
        let plan = build_window_plan(&vec![2000; n], &doys, &mask, 12, half, Feb29Mode::WindowDirect);
        let crate::baseline::WindowSamples::DirectRuns { runs, expected } = plan.samples else { panic!() };
        for (day, run) in runs.iter().enumerate() {
            let included: Vec<_> = (0..n).filter(|&i| samples.iter().enumerate().any(
                |(t, &(d, keep))| keep && d as usize == day + 1 && i.abs_diff(t) <= half
            )).collect();
            let actual: Vec<_> = run.iter().flat_map(|&(start, len)| start as usize..start as usize + len as usize).collect();
            prop_assert_eq!(expected[day], included.len());
            prop_assert_eq!(actual, included);
        }
    }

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
        frac in 0.05f64..=0.95,
        method in prop::sample::select(vec![QuantileMethod::Type5, QuantileMethod::Type7]),
        neg_extra in prop::collection::vec(-f64::MAX..=(-0.6 * f64::MAX), 16..=36),
        pos_extra in prop::collection::vec((0.6 * f64::MAX)..=f64::MAX, 16..=36),
    ) {
        // n = n_neg + n_pos >= 34 strictly exceeds the <= 33 small-array sort shortcut in
        // quantiles_unsorted, forcing the select_nth_unstable_by partition path.
        let n_neg = neg_extra.len() + 1;
        let mut values = Vec::with_capacity(n_neg + pos_extra.len() + 1);
        values.push(-f64::MAX);
        values.extend(neg_extra);
        values.push(f64::MAX);
        values.extend(pos_extra);
        let n = values.len();
        prop_assert!(n >= 34);
        let mut sorted = values.clone();
        sorted.sort_by(f64::total_cmp);

        // Explicitly construct a probability q_cross whose interpolation coordinate straddles
        // the exact opposite-sign boundary (n_neg - 1, n_neg) where b - a overflows f64::MAX.
        let q_cross = match method {
            QuantileMethod::Type7 => (((n_neg - 1) as f64) + frac) / ((n - 1) as f64),
            QuantileMethod::Type5 => (((n_neg - 1) as f64) + 0.5 + frac) / (n as f64),
        };
        prop_assert!(sorted[n_neg - 1] <= -0.6 * f64::MAX && sorted[n_neg] >= 0.6 * f64::MAX);
        prop_assert!((sorted[n_neg] - sorted[n_neg - 1]).is_infinite());

        for probe_q in [q, q_cross] {
            let expected = quantile_sorted(&sorted, probe_q, method);
            let mut work = values.clone();
            let got = quantiles_unsorted(&mut work, Some(probe_q), Some(probe_q), method);
            prop_assert!(expected.is_finite());
            prop_assert!(got.0.is_finite());
            prop_assert!(got.1.is_finite());
            prop_assert_eq!(expected.to_bits(), got.0.to_bits());
            prop_assert_eq!(expected.to_bits(), got.1.to_bits());
        }
    }

    #[test]
    fn detection_matches_naive_oracle_and_invariants(
        values in prop::collection::vec(prop::option::weighted(0.82, -8.0f64..8.0), 12..70),
        seas in prop::collection::vec(-2.0f64..2.0, 12..70),
        high_offsets in prop::collection::vec(0.2f64..3.0, 12..70),
        low_offsets in prop::collection::vec(0.2f64..3.0, 12..70),
        min_duration in 1usize..=5,
        max_gap in 0usize..=3,
        strict in any::<bool>(),
        mode in prop::sample::select(vec![EventMode::High, EventMode::Low, EventMode::Both]),
    ) {
        let n = values.len().min(seas.len()).min(high_offsets.len()).min(low_offsets.len());
        let mut values: Vec<f64> = values[..n].iter().map(|v| v.unwrap_or(f64::NAN)).collect();
        let seas = &seas[..n];
        let high: Vec<f64> = seas.iter().zip(&high_offsets).map(|(s, d)| s + d).collect();
        let low: Vec<f64> = seas.iter().zip(&low_offsets).map(|(s, d)| s - d).collect();
        // Ensure rich catalogs even after shrinking: qualifying hot/cold runs,
        // a bridgeable NaN gap, and a near-threshold tie accompany random data.
        let hot_len = min_duration;
        values[..hot_len].fill(8.0);
        if max_gap > 0 && 2 * hot_len + 1 < n / 2 {
            values[hot_len] = f64::NAN;
            values[hot_len + 1..=2 * hot_len].fill(8.0);
        }
        let cold_start = n / 2;
        let cold_end = (cold_start + min_duration.max(2)).min(n);
        values[cold_start..cold_end].fill(-8.0);
        values[n - 1] = high[n - 1] + 1.0e-12;
        compare_with_naive(&values, seas, &high, &low, mode, min_duration, max_gap, strict)?;
    }

    #[test]
    fn detection_high_low_negation_symmetry(
        values in prop::collection::vec(prop::option::weighted(0.82, -8.0f64..8.0), 12..60),
        high_offsets in prop::collection::vec(0.2f64..3.0, 12..60),
        low_offsets in prop::collection::vec(0.2f64..3.0, 12..60),
        min_duration in 1usize..=5,
        max_gap in 0usize..=3,
        strict in any::<bool>(),
    ) {
        let n = values.len().min(high_offsets.len()).min(low_offsets.len());
        let mut values: Vec<f64> = values[..n].iter().map(|v| v.unwrap_or(f64::NAN)).collect();
        values[..min_duration.max(2)].fill(8.0);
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
        for smooth_nan_policy in [SmoothNanPolicy::PropagateNan, SmoothNanPolicy::OmitNan] {
            let compat = CompatConfig { smooth_nan_policy, ..CompatConfig::default() };
            compute_pixel_climatology_into(&values, &plan, 0.9, 0.1, ThresholdMethod::Percentile, smooth_width, 0.0, 0, &compat, &mut scratch);
            let ignore_nan = smooth_nan_policy == SmoothNanPolicy::OmitNan;
            for (raw, smoothed) in [
                (&scratch.raw_seas, &scratch.seas),
                (&scratch.raw_high, &scratch.thresh_high),
                (&scratch.raw_low, &scratch.thresh_low),
            ] {
                let expected = naive_circular_smooth(raw, smooth_width, ignore_nan);
                for (d, (&actual, &reference)) in smoothed.iter().zip(&expected).enumerate() {
                    if reference.is_nan() {
                        prop_assert!(actual.is_nan(), "DOY {d}: raw={} actual={actual}", raw[d]);
                    } else {
                        assert_close(actual, reference)?;
                    }
                }
            }
            for d in 0..year_len {
                if scratch.thresh_low[d].is_finite() && scratch.thresh_high[d].is_finite() {
                    prop_assert!(scratch.thresh_low[d] <= scratch.thresh_high[d]);
                }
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
        for (curve, raw) in [
            (&scratch.seas, &scratch.raw_seas),
            (&scratch.thresh_high, &scratch.raw_high),
            (&scratch.thresh_low, &scratch.raw_low),
        ] {
            let expected = 0.5 * (raw[58] + raw[60]);
            prop_assert_eq!(curve[59].to_bits(), expected.to_bits());
            prop_assert!(curve[59] >= curve[58].min(curve[60]));
            prop_assert!(curve[59] <= curve[58].max(curve[60]));
        }
        prop_assert!(scratch.thresh_low[59] <= scratch.thresh_high[59]);
    }

    #[test]
    fn moving_schedule_matches_naive_year_masks(
        ref_years in prop::collection::btree_set(2000i32..2020, 2..=12),
        mut det_years in prop::collection::vec(1980i32..2040, 1..12),
        window_years in prop_oneof![
            3 => 1usize..=50,
            1 => prop::sample::select(vec![100_000, i32::MAX as usize, usize::MAX]),
        ],
        center in any::<bool>(),
        boundary in prop::sample::select(vec![MovingBoundary::Clamp, MovingBoundary::Shrink]),
    ) {
        let first = *ref_years.first().unwrap();
        let last = *ref_years.last().unwrap();
        det_years.extend([i32::MIN, first - 1, first, last, last + 1, last + 1, i32::MAX]);
        let year_len = 4usize;
        let clim_years: Vec<i32> = ref_years.iter().flat_map(|&y| std::iter::repeat_n(y, year_len)).collect();
        let clim_doys: Vec<u16> = ref_years.iter().flat_map(|_| 1..=year_len as u16).collect();
        let schedule = build_moving_schedule(&clim_years, &clim_doys, &det_years, year_len, window_years, center, boundary, 0, Feb29Mode::WindowDirect);
        let values: Vec<f64> = (0..clim_years.len()).map(|i| (i % 17) as f64 - 4.0).collect();
        let mut expected_sc = ClimatologyScratch::new(year_len);
        let mut actual_sc = ClimatologyScratch::new(year_len);
        let mut unique = det_years.clone();
        unique.sort_unstable();
        unique.dedup();
        prop_assert_eq!(&schedule.det_unique_years, &unique);
        for (yi, &year) in unique.iter().enumerate() {
            // Test membership by signed distance in i128, independent of the schedule's
            // endpoint arithmetic. Even centered windows include the later tie.
            let width = window_years as i128;
            let anchor = i128::from(year);
            let in_window = |y: i32| {
                let delta = i128::from(y) - anchor;
                match boundary {
                    MovingBoundary::Shrink if center => -width < 2 * delta && 2 * delta <= width,
                    MovingBoundary::Shrink => (0..width).contains(&-delta),
                    MovingBoundary::Clamp => {
                        let span = i128::from(last) - i128::from(first) + 1;
                        let len = width.min(span);
                        let end = (anchor + if center { len / 2 } else { 0 })
                            .clamp(i128::from(first) + len - 1, i128::from(last));
                        (0..len).contains(&(end - i128::from(y)))
                    }
                }
            };
            let matching: Vec<usize> = schedule.window_output_years.iter().enumerate().filter_map(|(w, ys)| ys.contains(&yi).then_some(w)).collect();
            prop_assert_eq!(matching.len(), 1);
            let w = matching[0];
            for (det_i, &det_year) in det_years.iter().enumerate() {
                if det_year == year {
                    prop_assert!(schedule.window_det_positions[w].contains(&det_i));
                }
            }
            let crate::baseline::WindowSamples::DirectRuns { runs, .. } = &schedule.plans[w].samples else { panic!() };
            let expected_years: Vec<_> = ref_years.iter().copied().filter(|&y| in_window(y)).collect();
            for run in runs {
                let actual_years: Vec<_> = run.iter()
                    .flat_map(|&(start, len)| &clim_years[start as usize..start as usize + len as usize])
                    .copied().collect();
                prop_assert_eq!(&actual_years, &expected_years);
            }
            let mask: Vec<u8> = clim_years.iter().map(|&y| u8::from(in_window(y))).collect();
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
        let (expected, [expected_intercept, expected_slope, _]) = naive_linear_ols(&values, &fit_mask);
        prop_assert!(expected_intercept.is_finite());
        prop_assert!(expected_slope.is_finite());
        for i in 0..n {
            prop_assert_eq!(scratch.out[i].is_nan(), values[i].is_nan());
            assert_close(scratch.out[i], expected[i])?;
        }
    }
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(24))]

    #[test]
    fn csr_event_packing_matches_naive_events_bit_for_bit(
        rows in prop::collection::vec(
            prop::collection::vec(prop::option::weighted(0.9, -4.0f64..4.0), 8..=32),
            1..=8,
        ),
        thresholds in prop::collection::vec(
            prop::collection::vec(0.5f64..2.0, 8..=32),
            1..=8,
        ),
        mut active in prop::collection::vec(any::<bool>(), 1..=8),
        min_duration in 1usize..=4,
        max_gap in 0usize..=2,
    ) {
        let n_pixels = rows.len().min(thresholds.len()).min(active.len());
        let n_time = (0..n_pixels)
            .map(|p| rows[p].len().min(thresholds[p].len()))
            .min()
            .unwrap();
        active.truncate(n_pixels);
        active[0] = true;
        let active_indices: Vec<i64> = (0..n_pixels)
            .filter(|&p| active[p])
            .map(|p| p as i64)
            .collect();
        let mut det_values = Vec::new();
        let mut seas_values = Vec::new();
        let mut high_values = Vec::new();
        let mut low_values = Vec::new();
        let mut expected = Vec::new();
        let mut expected_pixels = Vec::new();
        let mut expected_counts = Vec::new();
        for &global in &active_indices {
            let p = global as usize;
            let mut values: Vec<f64> = rows[p][..n_time]
                .iter()
                .map(|v| v.unwrap_or(f64::NAN))
                .collect();
            values[..min_duration.max(2)].fill(8.0);
            let seas = vec![0.0; n_time];
            let high = thresholds[p][..n_time].to_vec();
            let low: Vec<f64> = high.iter().map(|v| -v).collect();
            let pixel_events = naive_direction(
                &values, &seas, &high, &low, true, min_duration, max_gap, true,
            );
            prop_assert!(!pixel_events.is_empty());
            expected_counts.push(pixel_events.len());
            expected_pixels.extend(std::iter::repeat_n(global, pixel_events.len()));
            expected.extend(pixel_events);
            det_values.extend(values);
            seas_values.extend(seas);
            high_values.extend(high);
            low_values.extend(low);
        }
        let n_active = active_indices.len();
        initialize_python_with_numpy();
        Python::attach(|py| {
            let module = PyModule::new(py, "_core").unwrap();
            crate::_core(&module).unwrap();
            let plan = module
                .getattr("CurvesPlan")
                .unwrap()
                .call1(("high", min_duration, max_gap, 0, py.None(), "flag", true, 1))
                .unwrap();
            let det = numpy::ndarray::Array2::from_shape_vec((n_active, n_time), det_values)
                .unwrap()
                .to_pyarray(py);
            let seas = numpy::ndarray::Array2::from_shape_vec((n_active, n_time), seas_values)
                .unwrap()
                .to_pyarray(py);
            let to_array = |values: Vec<f64>| {
                numpy::ndarray::Array2::from_shape_vec((n_active, n_time), values)
                    .unwrap()
                    .to_pyarray(py)
            };
            let high = to_array(high_values);
            let low = to_array(low_values);
            let active_array = active_indices.to_pyarray(py);
            let output = plan
                .call_method1(
                    "run_curves",
                    (det, seas, high, low, active_array, n_pixels),
                )
                .unwrap();
            let events = output.get_item("events").unwrap();
            prop_assert_eq!(py_array_vec::<i64>(&events, "pixel_idx"), expected_pixels);
            prop_assert_eq!(py_array_vec::<i8>(&events, "event_type"), vec![1i8; expected.len()]);
            let starts = py_array_vec::<i32>(&events, "index_start");
            let peaks = py_array_vec::<i32>(&events, "index_peak");
            let ends = py_array_vec::<i32>(&events, "index_end");
            let durations = py_array_vec::<i32>(&events, "duration");
            let int_max = py_array_vec::<f64>(&events, "int_max");
            let int_mean = py_array_vec::<f64>(&events, "int_mean");
            let onset = py_array_vec::<f64>(&events, "rate_onset");
            let decline = py_array_vec::<f64>(&events, "rate_decline");
            let categories = py_array_vec::<i8>(&events, "category_max");
            for (i, reference) in expected.iter().enumerate() {
                prop_assert_eq!(starts[i] as usize, reference.start);
                prop_assert_eq!(peaks[i] as usize, reference.peak);
                prop_assert_eq!(ends[i] as usize, reference.end);
                prop_assert_eq!(durations[i] as usize, reference.end - reference.start + 1);
                prop_assert_eq!(int_max[i].to_bits(), reference.int_max.to_bits());
                prop_assert_eq!(int_mean[i].to_bits(), reference.int_mean.to_bits());
                prop_assert_eq!(onset[i].to_bits(), reference.rate_onset.to_bits());
                prop_assert_eq!(decline[i].to_bits(), reference.rate_decline.to_bits());
                prop_assert_eq!(categories[i], reference.category_max);
            }
            let offsets = py_array_vec::<i64>(&events, "grid_offsets");
            let mut expected_offsets = vec![0i64];
            let mut count = 0i64;
            let mut active_pos = 0usize;
            for g in 0..n_pixels {
                if active_pos < active_indices.len() && active_indices[active_pos] as usize == g {
                    count += expected_counts[active_pos] as i64;
                    active_pos += 1;
                }
                expected_offsets.push(count);
            }
            prop_assert_eq!(offsets, expected_offsets);
            Ok::<(), TestCaseError>(())
        })?;
    }

    #[test]
    fn spool_writer_reader_preserves_ieee_bits(
        n_time in 1usize..=20,
        n_pixels in 2usize..=12,
        batch in 1usize..=8,
        split_seed in any::<usize>(),
        bits64 in prop::collection::vec(any::<u64>(), 2..=240),
        bits32 in prop::collection::vec(any::<u32>(), 2..=240),
    ) {
        let len = n_time * n_pixels;
        prop_assume!(bits64.len() >= len && bits32.len() >= len);
        let values64: Vec<f64> = bits64[..len].iter().map(|&b| f64::from_bits(b)).collect();
        let values32: Vec<f32> = bits32[..len].iter().map(|&b| f32::from_bits(b)).collect();
        let split = 1 + split_seed % (n_pixels - 1);
        check_spool_roundtrip(&values64, n_time, n_pixels, batch, split)?;
        check_spool_roundtrip(&values32, n_time, n_pixels, batch, split)?;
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
