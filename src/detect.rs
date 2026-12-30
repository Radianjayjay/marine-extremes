//! Core per-pixel extreme event detection, gap merging, lower-bound handling, and metric computation.

use crate::compat::{BoundPolicy, CompatConfig, EventMode};

/// Sentinel value in int8 category arrays representing land or missing data.
pub const CATEGORY_MISSING: i8 = -128;

/// Single detected extreme event (high or low) for one pixel.
#[derive(Debug, Clone)]
pub struct EventRecord {
    /// Original flattened pixel index in the caller's batch/grid.
    pub pixel_idx: i64,
    /// +1 for high extreme (e.g., MHW / high salinity), -1 for low extreme (e.g., MCS / low salinity).
    pub event_type: i8,
    pub index_start: i32,
    pub index_peak: i32,
    pub index_end: i32,
    pub duration: i32,
    pub int_max: f64,
    pub int_mean: f64,
    pub int_std: f64,
    pub int_var: f64,
    pub int_cum: f64,
    pub int_max_rel_thresh: f64,
    pub int_mean_rel_thresh: f64,
    pub int_cum_rel_thresh: f64,
    pub rate_onset: f64,
    pub rate_decline: f64,
    pub category_max: i8,
    pub p_moderate: f64,
    pub p_strong: f64,
    pub p_severe: f64,
    pub p_extreme: f64,
    pub truncated_start: bool,
    pub truncated_end: bool,
    pub near_lower_bound: bool,
}

/// Detection parameters for one run.
#[derive(Debug, Clone, Copy)]
pub struct DetectParams {
    pub event_mode: EventMode,
    pub min_duration: usize,
    pub max_gap: usize,
    pub max_pad_length: usize,
    pub lower_bound: Option<f64>,
    pub input_f32: bool,
    pub bound_policy: BoundPolicy,
    pub compat: CompatConfig,
}

impl DetectParams {
    fn sample_bound(&self) -> Option<f64> {
        let lb = self.lower_bound?;
        if self.bound_policy != BoundPolicy::Mask {
            return Some(lb);
        }
        let tolerance = if self.input_f32 {
            1e-9_f64.max(4.0 * f32::EPSILON as f64 * lb.abs())
        } else {
            1e-9
        };
        Some(lb + tolerance)
    }
}

/// Diagnostic counters emitted during detection.
#[derive(Debug, Clone, Copy, Default)]
pub struct DetectDiagnostics {
    pub crossed_threshold_steps: u64,
    pub degenerate_threshold_steps: u64,
}

/// Linearly interpolate internal NaN gaps whose run length is `<= max_pad_length`.
/// Leading/trailing NaNs and gaps longer than `max_pad_length` remain NaN.
pub fn pad_short_gaps(values: &[f64], max_pad_length: usize, out: &mut Vec<f64>) {
    out.clear();
    out.extend_from_slice(values);
    if max_pad_length == 0 || values.len() < 3 {
        return;
    }
    let n = out.len();
    let mut i = 0usize;
    while i < n {
        if out[i].is_finite() {
            i += 1;
            continue;
        }
        let gap_start = i;
        while i < n && !out[i].is_finite() {
            i += 1;
        }
        let gap_end = i;
        let gap_len = gap_end - gap_start;
        if gap_len <= max_pad_length && gap_start > 0 && gap_end < n {
            let v_left = out[gap_start - 1];
            let v_right = out[gap_end];
            if v_left.is_finite() && v_right.is_finite() {
                let denom = (gap_len + 1) as f64;
                for k in 0..gap_len {
                    let frac = (k + 1) as f64 / denom;
                    out[gap_start + k] = crate::quantile::lerp_finite(v_left, v_right, frac);
                }
            }
        }
    }
}

/// Unified day-level sample resolution applying lower-bound Mask/Floor policies consistently
/// across exceedance scanning, first/second-pass event statistics, and category grids.
#[inline]
fn resolve_day_sample(
    mut v: f64,
    mut s: f64,
    mut th: f64,
    lb_opt: Option<f64>,
    bound_policy: BoundPolicy,
) -> Option<(f64, f64, f64)> {
    if !(v.is_finite() && s.is_finite() && th.is_finite()) {
        return None;
    }
    if let Some(lb) = lb_opt {
        match bound_policy {
            BoundPolicy::Mask => {
                if s <= lb || th <= lb {
                    return None;
                }
            }
            BoundPolicy::Floor => {
                if v < lb {
                    v = lb;
                }
                if s < lb {
                    s = lb;
                }
                if th < lb {
                    th = lb;
                }
            }
            BoundPolicy::Flag => {}
        }
    }
    Some((v, s, th))
}

/// Apply lower-bound floor clamping to a single value when `BoundPolicy::Floor` is active.
#[inline]
fn floor_val(v: f64, lb_opt: Option<f64>, bound_policy: BoundPolicy) -> f64 {
    if bound_policy == BoundPolicy::Floor {
        if let Some(lb) = lb_opt {
            if v.is_finite() && v < lb {
                return lb;
            }
        }
    }
    v
}

/// Check day-level exceedance while preventing high/low overlap under crossed or equal thresholds.
///
/// F3: crossed thresholds (`high < low - 1e-12`) suppress both directions, guaranteeing
/// mutually exclusive daily exceedances. `both` is intentionally not `union(high, low)` for crossed
/// external curves; within `1e-12`, ties trigger neither direction.
#[inline]
fn day_exceeds(v: f64, th: f64, is_high: bool, strict: bool, other_th: f64) -> bool {
    if other_th.is_finite() {
        let (hi, lo) = if is_high {
            (th, other_th)
        } else {
            (other_th, th)
        };
        if hi < lo - 1e-12 {
            return false;
        }
        if hi <= lo + 1e-12 {
            return if is_high {
                v > hi + 1e-12
            } else {
                v < lo - 1e-12
            };
        }
    }
    if is_high {
        if strict {
            v > th
        } else {
            v >= th
        }
    } else if strict {
        v < th
    } else {
        v <= th
    }
}

// Binary scaling leaves room to square even the largest finite input difference.
const UNIT: f64 = f64::from_bits((1023 + 600) << 52);

/// Observed anomalies exclude padded values. Exceedance and event bits follow the actual detector.
fn observed_anomalies(raw: &[f64], season: &[f64], fields: &mut [f64], bits: &mut [i8]) {
    let (anomaly, standardized) = fields.split_at_mut(raw.len());
    let mut count = 0usize;
    let mut origin = f64::NAN;
    let mut all_finite = true;
    for t in 0..raw.len() {
        if raw[t].is_finite() && season[t].is_finite() {
            bits[t] = 1;
            let value = raw[t] - season[t];
            anomaly[t] = value;
            if count == 0 {
                origin = value;
            }
            if !value.is_finite() || !(value - origin).is_finite() {
                all_finite = false;
            }
            count += 1;
        }
    }
    if count == 0 {
        return;
    }
    let n = count as f64;
    if all_finite {
        let d_mean = anomaly
            .iter()
            .zip(bits.iter())
            .filter(|&(_, &b)| b != 0)
            .map(|(&v, _)| v - origin)
            .sum::<f64>()
            / n;
        let m2: f64 = anomaly
            .iter()
            .zip(bits.iter())
            .filter(|&(_, &b)| b != 0)
            .map(|(&v, _)| ((v - origin) - d_mean).powi(2))
            .sum();
        if m2 == 0.0
            && anomaly
                .iter()
                .zip(bits.iter())
                .all(|(&v, &b)| b == 0 || (v - origin) == d_mean)
        {
            return;
        }
        if m2.is_finite() && m2 / n >= f64::MIN_POSITIVE {
            let std = (m2 / n).sqrt();
            for ((out, &value), &b) in standardized.iter_mut().zip(anomaly.iter()).zip(bits.iter())
            {
                if b != 0 {
                    *out = ((value - origin) - d_mean) / std;
                }
            }
            return;
        }
        let scale = anomaly
            .iter()
            .zip(bits.iter())
            .filter(|&(_, &b)| b != 0)
            .map(|(&v, _)| (v - origin).abs())
            .fold(0.0, f64::max);
        if scale > 0.0 && scale.is_finite() {
            let d_mean_s = anomaly
                .iter()
                .zip(bits.iter())
                .filter(|&(_, &b)| b != 0)
                .map(|(&v, _)| (v - origin) / scale)
                .sum::<f64>()
                / n;
            let m2_s: f64 = anomaly
                .iter()
                .zip(bits.iter())
                .filter(|&(_, &b)| b != 0)
                .map(|(&v, _)| ((v - origin) / scale - d_mean_s).powi(2))
                .sum();
            if m2_s > 0.0 {
                let std_s = (m2_s / n).sqrt();
                for ((out, &value), &b) in
                    standardized.iter_mut().zip(anomaly.iter()).zip(bits.iter())
                {
                    if b != 0 {
                        *out = ((value - origin) / scale - d_mean_s) / std_s;
                    }
                }
            }
            return;
        }
    }
    let scaled_val = |t: usize| raw[t] / UNIT - season[t] / UNIT;
    let first_t = bits.iter().position(|&b| b != 0).unwrap();
    let origin_s = scaled_val(first_t);
    let d_mean_s = (0..raw.len())
        .filter(|&t| bits[t] != 0)
        .map(|t| scaled_val(t) - origin_s)
        .sum::<f64>()
        / n;
    let m2_s: f64 = (0..raw.len())
        .filter(|&t| bits[t] != 0)
        .map(|t| ((scaled_val(t) - origin_s) - d_mean_s).powi(2))
        .sum();
    if m2_s > 0.0 {
        let std_s = (m2_s / n).sqrt();
        for t in 0..raw.len() {
            if bits[t] != 0 {
                standardized[t] = ((scaled_val(t) - origin_s) - d_mean_s) / std_s;
            }
        }
    }
}

/// Run detection on a single pixel, writing requested gridded outputs directly into caller slices.
#[allow(clippy::too_many_arguments)]
pub fn detect_pixel_with_curves(
    pixel_idx: i64,
    raw_values: &[f64],
    seas_t: &[f64],
    thresh_high_t: &[f64],
    thresh_low_t: &[f64],
    params: &DetectParams,
    pad_buf: &mut Vec<f64>,
    mut intensity_out: Option<&mut [f64]>,
    mut intensity_high_out: Option<&mut [f64]>,
    mut intensity_low_out: Option<&mut [f64]>,
    mut daily_cat_out: Option<&mut [i8]>,
    mut event_cat_out: Option<&mut [i8]>,
    fields: Option<(&mut [f64], &mut [i8])>,
    diag: Option<&mut DetectDiagnostics>,
) -> Vec<EventRecord> {
    let n = raw_values.len();
    pad_short_gaps(raw_values, params.max_pad_length, pad_buf);

    let bound = params.sample_bound();
    let low_is_masked = |t: usize| {
        params.bound_policy == BoundPolicy::Mask
            && bound.is_some_and(|lb| seas_t[t] <= lb || thresh_low_t[t] <= lb)
    };
    let day_is_active = |t: usize| -> bool {
        pad_buf[t].is_finite()
            && seas_t[t].is_finite()
            && !(params.event_mode == EventMode::Low && low_is_masked(t))
    };

    if params.event_mode == EventMode::Both {
        if let Some(d) = diag {
            for t in 0..n {
                if pad_buf[t].is_finite() && seas_t[t].is_finite() {
                    let hi = floor_val(thresh_high_t[t], params.lower_bound, params.bound_policy);
                    let lo = floor_val(thresh_low_t[t], params.lower_bound, params.bound_policy);
                    if hi.is_finite() && lo.is_finite() {
                        if hi < lo - 1e-12 {
                            d.crossed_threshold_steps += 1;
                        } else if !params.compat.strict_inequality && hi <= lo + 1e-12 {
                            d.degenerate_threshold_steps += 1;
                        }
                    }
                }
            }
        }
    }

    if let Some(ref mut v) = intensity_out {
        for t in 0..n {
            v[t] = if day_is_active(t) { 0.0 } else { f64::NAN };
        }
    }
    if let Some(ref mut v) = intensity_high_out {
        for t in 0..n {
            v[t] = if pad_buf[t].is_finite() && seas_t[t].is_finite() {
                0.0
            } else {
                f64::NAN
            };
        }
    }
    if let Some(ref mut v) = intensity_low_out {
        for t in 0..n {
            v[t] = if pad_buf[t].is_finite() && seas_t[t].is_finite() && !low_is_masked(t) {
                0.0
            } else {
                f64::NAN
            };
        }
    }
    if let Some(ref mut v) = daily_cat_out {
        for t in 0..n {
            v[t] = if day_is_active(t) {
                0
            } else {
                CATEGORY_MISSING
            };
        }
    }
    if let Some(ref mut v) = event_cat_out {
        for t in 0..n {
            v[t] = if day_is_active(t) {
                0
            } else {
                CATEGORY_MISSING
            };
        }
    }

    let mut bits = fields.map(|(anomalies, flags)| {
        observed_anomalies(raw_values, seas_t, anomalies, flags);
        flags
    });
    let mut events = Vec::new();
    let check_other = params.event_mode == EventMode::Both;

    if matches!(params.event_mode, EventMode::High | EventMode::Both) {
        detect_direction(
            pixel_idx,
            pad_buf,
            seas_t,
            thresh_high_t,
            if check_other {
                Some(thresh_low_t)
            } else {
                None
            },
            true,
            params,
            &mut events,
            intensity_out.as_deref_mut(),
            intensity_high_out,
            daily_cat_out.as_deref_mut(),
            event_cat_out.as_deref_mut(),
            bits.as_deref_mut(),
        );
    }

    if matches!(params.event_mode, EventMode::Low | EventMode::Both) {
        detect_direction(
            pixel_idx,
            pad_buf,
            seas_t,
            thresh_low_t,
            if check_other {
                Some(thresh_high_t)
            } else {
                None
            },
            false,
            params,
            &mut events,
            intensity_out,
            intensity_low_out,
            daily_cat_out,
            event_cat_out,
            bits,
        );
    }

    if params.event_mode == EventMode::Both && events.len() > 1 {
        events.sort_unstable_by_key(|e| (e.index_start, -e.event_type));
    }

    events
}

/// Detect events along one direction (`is_high=true` for MHW/high, `false` for MCS/low).
#[allow(clippy::too_many_arguments)]
fn detect_direction(
    pixel_idx: i64,
    values: &[f64],
    seas_t: &[f64],
    thresh_t: &[f64],
    other_thresh_t: Option<&[f64]>,
    is_high: bool,
    params: &DetectParams,
    out_events: &mut Vec<EventRecord>,
    mut intensity_ts: Option<&mut [f64]>,
    mut dir_intensity_ts: Option<&mut [f64]>,
    mut daily_cat_ts: Option<&mut [i8]>,
    mut event_cat_ts: Option<&mut [i8]>,
    mut bits: Option<&mut [i8]>,
) {
    let n = values.len();
    if n == 0 || params.min_duration == 0 {
        return;
    }

    let strict = params.compat.strict_inequality;
    let bound_policy = params.bound_policy;
    let lb_opt = if !is_high || bound_policy == BoundPolicy::Floor {
        params.sample_bound()
    } else {
        None
    };
    let other_at = |t: usize| -> f64 {
        let Some(ot) = other_thresh_t else {
            return f64::NAN;
        };
        floor_val(ot[t], params.lower_bound, bound_policy)
    };

    // 1. Scan exceedance runs and filter by min_duration.
    let mut runs: Vec<(usize, usize)> = Vec::new();
    let mut in_run = false;
    let mut run_start = 0usize;

    for t in 0..n {
        let exceed = if let Some((v, _, th)) =
            resolve_day_sample(values[t], seas_t[t], thresh_t[t], lb_opt, bound_policy)
        {
            day_exceeds(v, th, is_high, strict, other_at(t))
        } else {
            false
        };

        if exceed {
            if let Some(flags) = &mut bits {
                flags[t] |= if is_high { 2 } else { 4 };
            }
        }
        if exceed && !in_run {
            in_run = true;
            run_start = t;
        } else if !exceed && in_run {
            let run_end = t - 1;
            if run_end - run_start + 1 >= params.min_duration {
                runs.push((run_start, run_end));
            }
            in_run = false;
        }
    }
    if in_run {
        let run_end = n - 1;
        if run_end - run_start + 1 >= params.min_duration {
            runs.push((run_start, run_end));
        }
    }

    if runs.is_empty() {
        return;
    }

    // 2. Transitive gap merging in O(K).
    let mut merged: Vec<(usize, usize)> = Vec::with_capacity(runs.len());
    let mut cur = runs[0];
    for &(ns, ne) in runs.iter().skip(1) {
        let gap = ns - cur.1 - 1;
        if gap <= params.max_gap {
            cur.1 = ne;
        } else {
            merged.push(cur);
            cur = (ns, ne);
        }
    }
    merged.push(cur);

    // 3. Compute metrics per merged event.
    let sign = if is_high { 1.0f64 } else { -1.0f64 };
    let sign_i8: i8 = if is_high { 1 } else { -1 };
    let ddof = params.compat.var_ddof;

    for (ev_start, ev_end) in merged {
        if let Some(flags) = &mut bits {
            for flag in &mut flags[ev_start..=ev_end] {
                *flag |= if is_high { 8 } else { 16 };
            }
        }
        let dur = ev_end - ev_start + 1;

        let mut peak_idx = ev_start;
        let mut best_mag = f64::NEG_INFINITY;
        let mut int_max = f64::NAN;

        let mut best_rel_mag = f64::NEG_INFINITY;
        let mut int_max_rel = f64::NAN;

        let mut sum_anom = 0.0f64;
        let mut sum_rel = 0.0f64;
        let mut valid_n = 0usize;

        let mut cat_max: i8 = 1;
        let mut c_mod = 0usize;
        let mut c_str = 0usize;
        let mut c_sev = 0usize;
        let mut c_ext = 0usize;
        let mut near_lb = false;

        // First pass: accumulate sums, extremum, categories, and write daily grids.
        for t in ev_start..=ev_end {
            let raw_v = values[t];
            let raw_th = thresh_t[t];
            if !is_high {
                if let Some(lb) = params.lower_bound {
                    if (raw_v.is_finite() && raw_v <= lb + 0.05)
                        || (raw_th.is_finite() && raw_th <= lb + 0.05)
                    {
                        near_lb = true;
                    }
                }
            }
            let Some((v, s, th)) =
                resolve_day_sample(raw_v, seas_t[t], raw_th, lb_opt, bound_policy)
            else {
                continue;
            };

            let anom = v - s;
            let rel = v - th;
            let delta = th - s;

            if !is_high && delta.abs() <= 1e-6 && params.lower_bound.is_some() {
                near_lb = true;
            }

            let mag = sign * anom;
            // Compare overflowing ties before restoring the original units.
            if valid_n == 0
                || mag > best_mag
                || (mag.is_infinite() && mag == best_mag && {
                    let pv = floor_val(values[peak_idx], lb_opt, bound_policy);
                    let ps = floor_val(seas_t[peak_idx], lb_opt, bound_policy);
                    sign * (v / UNIT - s / UNIT) > sign * (pv / UNIT - ps / UNIT)
                })
            {
                best_mag = mag;
                peak_idx = t;
                int_max = anom;
            }

            let rel_mag = sign * rel;
            if valid_n == 0 || rel_mag > best_rel_mag {
                best_rel_mag = rel_mag;
                int_max_rel = rel;
            }

            sum_anom += anom;
            sum_rel += rel;
            valid_n += 1;

            let exceed_here = day_exceeds(v, th, is_high, strict, other_at(t));

            // Hobday (2018) category = floor((v - seas) / (thresh - seas)); guard zero/sign-flipped delta.
            let ratio = if sign * delta > 1e-12 {
                if anom.is_finite() && delta.is_finite() {
                    anom / delta
                } else {
                    (v / UNIT - s / UNIT) / (th / UNIT - s / UNIT)
                }
            } else if exceed_here || mag >= 0.0 {
                1.0
            } else {
                0.0
            };
            let cat_day = (ratio.floor() as i32).clamp(0, 4) as i8;
            if cat_day > cat_max {
                cat_max = cat_day;
            }
            match cat_day {
                1 => c_mod += 1,
                2 => c_str += 1,
                3 => c_sev += 1,
                4 => c_ext += 1,
                _ => {}
            }
            // Dedicated per-direction series never overwrites across high/low gaps; combined intensity_ts preserves legacy precedence.
            if let Some(ref mut dits) = dir_intensity_ts {
                dits[t] = anom;
            }
            if let Some(ref mut its) = intensity_ts {
                if is_high || exceed_here || its[t] == 0.0 {
                    its[t] = anom;
                }
            }
            if let Some(ref mut dts) = daily_cat_ts {
                if is_high || exceed_here || dts[t] == 0 {
                    dts[t] = sign_i8 * cat_day;
                }
            }
        }

        if let Some(ref mut ets) = event_cat_ts {
            let signed_peak_cat = sign_i8 * cat_max;
            for t in ev_start..=ev_end {
                if let Some((v, _, th)) =
                    resolve_day_sample(values[t], seas_t[t], thresh_t[t], lb_opt, bound_policy)
                {
                    let exceed_here = day_exceeds(v, th, is_high, strict, other_at(t));
                    if is_high || exceed_here || ets[t] == 0 {
                        ets[t] = signed_peak_cat;
                    }
                }
            }
        }

        let samples = || {
            (ev_start..=ev_end).filter_map(|t| {
                resolve_day_sample(values[t], seas_t[t], thresh_t[t], lb_opt, bound_policy)
            })
        };
        let total_mean = |sum: f64, relative: bool| {
            if sum.is_finite() {
                return (sum, sum / valid_n as f64);
            }
            let scaled: f64 = samples()
                .map(|(v, s, th)| v / UNIT - (if relative { th } else { s }) / UNIT)
                .sum();
            (scaled * UNIT, scaled / valid_n as f64 * UNIT)
        };
        let (sum_anom, int_mean) = total_mean(sum_anom, false);
        let (sum_rel, int_mean_rel) = total_mean(sum_rel, true);
        let (int_var, int_std) = if valid_n > ddof {
            let denom = (valid_n - ddof) as f64;
            let (first_v, first_s, _) = samples().next().unwrap();
            let origin = first_v - first_s;
            let all_diff_finite = origin.is_finite()
                && samples().all(|(v, s, _)| {
                    let a = v - s;
                    a.is_finite() && (a - origin).is_finite()
                });
            if all_diff_finite {
                let d_mean =
                    samples().map(|(v, s, _)| (v - s) - origin).sum::<f64>() / valid_n as f64;
                let ss: f64 = samples()
                    .map(|(v, s, _)| (((v - s) - origin) - d_mean).powi(2))
                    .sum();
                let var = ss / denom;
                if ss == 0.0 && samples().all(|(v, s, _)| (v - s) - origin == d_mean) {
                    (0.0, 0.0)
                } else if var.is_normal() {
                    (var, var.sqrt())
                } else {
                    let scale = samples()
                        .map(|(v, s, _)| ((v - s) - origin).abs())
                        .fold(0.0, f64::max);
                    if scale > 0.0 && scale.is_finite() {
                        let d_mean_s = samples()
                            .map(|(v, s, _)| ((v - s) - origin) / scale)
                            .sum::<f64>()
                            / valid_n as f64;
                        let ss_s: f64 = samples()
                            .map(|(v, s, _)| (((v - s) - origin) / scale - d_mean_s).powi(2))
                            .sum();
                        let std = (ss_s / denom).sqrt() * scale;
                        (std * std, std)
                    } else {
                        (0.0, 0.0)
                    }
                }
            } else {
                let origin_s = first_v / UNIT - first_s / UNIT;
                let d_mean_s = samples()
                    .map(|(v, s, _)| (v / UNIT - s / UNIT) - origin_s)
                    .sum::<f64>()
                    / valid_n as f64;
                let ss_s: f64 = samples()
                    .map(|(v, s, _)| (((v / UNIT - s / UNIT) - origin_s) - d_mean_s).powi(2))
                    .sum();
                let std = (ss_s / denom).sqrt() * UNIT;
                (std * std, std)
            }
        } else {
            (f64::NAN, f64::NAN)
        };

        // F1: onset and decline rates use adjacent raw anomalies (T - seas), positive
        // magnitudes in units/step, applying Mask/Floor policies consistently when enabled.
        // Abrupt time-varying thresholds can lower the anomaly while an event persists,
        // so negative rates are valid and must not be clamped or rejected.
        let rate = |edge: usize, neighbor: Option<usize>| {
            let adjacent = neighbor.and_then(|t| {
                resolve_day_sample(values[t], seas_t[t], thresh_t[t], lb_opt, bound_policy)
            });
            let delta = |scale| {
                let anomaly = |t: usize| {
                    floor_val(values[t], lb_opt, bound_policy) / scale
                        - floor_val(seas_t[t], lb_opt, bound_policy) / scale
                };
                let start: f64 = anomaly(edge);
                let distance = peak_idx.abs_diff(edge) as f64;
                let (base, dt) = match adjacent {
                    Some((v, s, _)) => (start.midpoint(v / scale - s / scale), distance + 0.5),
                    None => (start, distance.max(1.0)),
                };
                sign * (anomaly(peak_idx) - base) / dt
            };
            let raw: f64 = delta(1.0);
            if raw.is_finite() {
                raw
            } else {
                delta(UNIT) * UNIT
            }
        };
        let rate_onset = rate(ev_start, ev_start.checked_sub(1));
        let rate_decline = rate(ev_end, (ev_end + 1 < n).then_some(ev_end + 1));

        let dur_f = dur as f64;
        out_events.push(EventRecord {
            pixel_idx,
            event_type: sign_i8,
            index_start: ev_start as i32,
            index_peak: peak_idx as i32,
            index_end: ev_end as i32,
            duration: dur as i32,
            int_max,
            int_mean,
            int_std,
            int_var,
            int_cum: sum_anom,
            int_max_rel_thresh: int_max_rel,
            int_mean_rel_thresh: int_mean_rel,
            int_cum_rel_thresh: sum_rel,
            rate_onset,
            rate_decline,
            category_max: cat_max,
            p_moderate: c_mod as f64 / dur_f,
            p_strong: c_str as f64 / dur_f,
            p_severe: c_sev as f64 / dur_f,
            p_extreme: c_ext as f64 / dur_f,
            truncated_start: ev_start == 0,
            truncated_end: ev_end + 1 == n,
            near_lower_bound: near_lb,
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn standardized_anomalies_at_extreme_scales() {
        for amp in [1.4e308, 1e-200] {
            let mut fields = [f64::NAN; 4];
            observed_anomalies(&[-amp, amp], &[0.; 2], &mut fields, &mut [0; 2]);
            assert_eq!(fields, [-amp, amp, -1., 1.]);
        }
    }

    #[test]
    fn overflowing_anomaly_preserves_order_and_relative_metrics() {
        let params = DetectParams {
            event_mode: EventMode::High,
            min_duration: 5,
            max_gap: 2,
            max_pad_length: 0,
            lower_bound: None,
            input_f32: false,
            bound_policy: BoundPolicy::Flag,
            compat: CompatConfig::default(),
        };
        for (values, season) in [
            ([1.2e308, 1.4e308].repeat(3), -1e308),
            (vec![1e-200; 6], -1.4e308),
        ] {
            let mut fields = [f64::NAN; 12];
            let mut bits = [0; 6];
            let events = detect_pixel_with_curves(
                0,
                &values,
                &[season; 6],
                &[0.; 6],
                &[],
                &params,
                &mut Vec::new(),
                None,
                None,
                None,
                None,
                None,
                Some((&mut fields, &mut bits)),
                None,
            );
            let e = &events[0];
            assert!(bits.iter().all(|b| b & 1 == 1));
            if season == -1e308 {
                assert_eq!((e.index_peak, e.category_max), (1, 2));
                for (i, z) in fields[6..].iter().enumerate() {
                    assert!((z - [-1., 1.][i % 2]).abs() < 1e-12);
                }
                assert!((e.rate_onset / 2e307 - 1.).abs() < 1e-12);
            } else {
                assert!((e.int_mean_rel_thresh / 1e-200 - 1.).abs() < 1e-12);
                assert!((e.int_cum_rel_thresh / 6e-200 - 1.).abs() < 1e-12);
            }
        }
    }

    #[test]
    fn pad_extreme_finite_endpoints() {
        let mut out = Vec::new();
        pad_short_gaps(&[-1e308, f64::NAN, 1e308], 1, &mut out);
        assert_eq!(out, [-1e308, 0., 1e308]);
    }

    #[test]
    fn test_pad_short_gaps() {
        let v = vec![
            1.0,
            f64::NAN,
            f64::NAN,
            4.0,
            f64::NAN,
            f64::NAN,
            f64::NAN,
            8.0,
        ];
        let mut out = Vec::new();
        pad_short_gaps(&v, 2, &mut out);
        assert!((out[1] - 2.0).abs() < 1e-12);
        assert!((out[2] - 3.0).abs() < 1e-12);
        assert!(out[4].is_nan());
        assert!(out[5].is_nan());
        assert!(out[6].is_nan());
    }

    #[test]
    fn test_gap_merge_and_metrics() {
        // Two 5-day high events separated by a 2-day gap -> merged into one 12-day event.
        let mut vals = vec![20.0; 30];
        for t in 5..10 {
            vals[t] = 23.0;
        }
        // gap at 10, 11 = 20.5 (below thresh 22.0)
        vals[10] = 20.5;
        vals[11] = 20.5;
        for t in 12..17 {
            vals[t] = 24.0;
        }
        vals[14] = 26.0; // peak: anom = 6.0, delta = 2.0 -> Cat 3

        let seas = vec![20.0; 30];
        let th_h = vec![22.0; 30];
        let th_l = vec![18.0; 30];
        let params = DetectParams {
            event_mode: EventMode::High,
            min_duration: 5,
            max_gap: 2,
            max_pad_length: 0,
            lower_bound: None,
            input_f32: false,
            bound_policy: BoundPolicy::Flag,
            compat: CompatConfig::default(),
        };
        let mut buf = Vec::new();
        let mut its = vec![f64::NAN; 30];
        let mut dcat = vec![CATEGORY_MISSING; 30];
        let mut ecat = vec![CATEGORY_MISSING; 30];
        let evs = detect_pixel_with_curves(
            0,
            &vals,
            &seas,
            &th_h,
            &th_l,
            &params,
            &mut buf,
            Some(&mut its),
            None,
            None,
            Some(&mut dcat),
            Some(&mut ecat),
            None,
            None,
        );
        assert_eq!(evs.len(), 1);
        let e = &evs[0];
        assert_eq!(e.index_start, 5);
        assert_eq!(e.index_peak, 14);
        assert_eq!(e.index_end, 16);
        assert_eq!(e.duration, 12);
        assert!((e.int_max - 6.0).abs() < 1e-12);
        assert_eq!(e.category_max, 3);
        assert!(!e.truncated_start);
        assert!(!e.truncated_end);

        assert_eq!(its[0], 0.0); // non-event ocean day is 0.0, not NaN
        assert!((its[14] - 6.0).abs() < 1e-12);

        assert_eq!(dcat[0], 0);
        assert_eq!(dcat[10], 0); // gap day below threshold -> daily cat 0
        assert_eq!(dcat[14], 3); // peak day -> daily cat 3

        assert_eq!(ecat[5], 3); // event peak cat across entire event
        assert_eq!(ecat[10], 3);
    }

    #[test]
    fn test_mcs_freezing_div_zero_guard() {
        let mut vals = vec![-1.75; 20];
        for t in 5..12 {
            vals[t] = -1.80;
        }
        let seas = vec![-1.79; 20];
        let th_l = vec![-1.79; 20]; // delta == 0.0!
        let th_h = vec![-1.5; 20];
        let params = DetectParams {
            event_mode: EventMode::Low,
            min_duration: 5,
            max_gap: 2,
            max_pad_length: 0,
            lower_bound: Some(-1.8),
            input_f32: false,
            bound_policy: BoundPolicy::Flag,
            compat: CompatConfig::default(),
        };
        let mut buf = Vec::new();
        let evs = detect_pixel_with_curves(
            0, &vals, &seas, &th_h, &th_l, &params, &mut buf, None, None, None, None, None, None,
            None,
        );
        assert_eq!(evs.len(), 1);
        assert_eq!(evs[0].category_max, 1); // safely guarded, never Inf/NaN
        assert!(evs[0].near_lower_bound);
    }

    #[test]
    fn test_both_mode_nonstrict_degenerate_and_crossed_threshold_guard() {
        // Equal thresholds at -1.8 under strict_inequality=false: flat -1.8 triggers neither,
        // warm intrusion (-1.0) still triggers high only; crossed thresholds trigger neither.
        let mut vals = vec![-1.8; 30];
        for t in 10..16 {
            vals[t] = -1.0;
        }
        let seas = vec![-1.8; 30];
        let mut th_h = vec![-1.8; 30];
        let mut th_l = vec![-1.8; 30];
        for t in 20..28 {
            th_h[t] = -2.0;
            th_l[t] = -1.5;
            vals[t] = -1.7;
        }
        let mut compat = CompatConfig::default();
        compat.strict_inequality = false;
        let params = DetectParams {
            event_mode: EventMode::Both,
            min_duration: 5,
            max_gap: 2,
            max_pad_length: 0,
            lower_bound: None,
            input_f32: false,
            bound_policy: BoundPolicy::Flag,
            compat,
        };
        let mut buf = Vec::new();
        let mut diag = DetectDiagnostics::default();
        let evs = detect_pixel_with_curves(
            0,
            &vals,
            &seas,
            &th_h,
            &th_l,
            &params,
            &mut buf,
            None,
            None,
            None,
            None,
            None,
            None,
            Some(&mut diag),
        );
        assert_eq!(evs.len(), 1);
        assert_eq!(evs[0].event_type, 1);
        assert_eq!((evs[0].index_start, evs[0].index_end), (10, 15));
        assert_eq!(diag.degenerate_threshold_steps, 22);
        assert_eq!(diag.crossed_threshold_steps, 8);
    }

    #[test]
    fn mask_respects_input_precision() {
        let mut params = DetectParams {
            event_mode: EventMode::Low,
            min_duration: 5,
            max_gap: 0,
            max_pad_length: 0,
            lower_bound: Some(-1.8),
            input_f32: false,
            bound_policy: BoundPolicy::Mask,
            compat: CompatConfig::default(),
        };
        let rounded = -1.8_f32 as f64;
        assert!(params.sample_bound().unwrap() < rounded);
        params.input_f32 = true;
        assert!(params.sample_bound().unwrap() >= rounded);
        params.lower_bound = Some(0.0);
        assert_eq!(params.sample_bound(), Some(1e-9));
    }

    #[test]
    fn test_split_high_low_intensity_both_and_mask() {
        let mut vals = vec![0.0; 25];
        for t in 2..8 {
            vals[t] = 3.0; // high event
        }
        for t in 12..18 {
            vals[t] = -2.5; // low event
        }
        let seas = vec![0.0; 25];
        let mut th_h = vec![1.0; 25];
        let mut th_l = vec![-1.0; 25];
        // Mask step 20 on low bound (-1.8): low intensity should be NaN there, high keeps 0.0
        th_l[20] = -1.8;
        th_h[20] = 1.0;
        let params = DetectParams {
            event_mode: EventMode::Both,
            min_duration: 5,
            max_gap: 2,
            max_pad_length: 0,
            lower_bound: Some(-1.8),
            input_f32: false,
            bound_policy: BoundPolicy::Mask,
            compat: CompatConfig::default(),
        };
        let mut buf = Vec::new();
        let mut its = vec![f64::NAN; 25];
        let mut its_hi = vec![f64::NAN; 25];
        let mut its_lo = vec![f64::NAN; 25];
        let evs = detect_pixel_with_curves(
            0,
            &vals,
            &seas,
            &th_h,
            &th_l,
            &params,
            &mut buf,
            Some(&mut its),
            Some(&mut its_hi),
            Some(&mut its_lo),
            None,
            None,
            None,
            None,
        );
        assert_eq!(evs.len(), 2);
        assert!((its_hi[4] - 3.0).abs() < 1e-12);
        assert_eq!(its_hi[14], 0.0);
        assert_eq!(its_lo[4], 0.0);
        assert!((its_lo[14] + 2.5).abs() < 1e-12);
        assert_eq!(its_hi[20], 0.0);
        assert!(its_lo[20].is_nan());
    }

    #[test]
    fn test_high_offset_low_dispersion_precision() {
        let seas = vec![0.0; 8];
        let th_h = vec![0.01; 8];
        let th_l = vec![f64::NAN; 8];
        let params = DetectParams {
            event_mode: EventMode::High,
            min_duration: 5,
            max_gap: 2,
            max_pad_length: 0,
            lower_bound: None,
            input_f32: false,
            bound_policy: BoundPolicy::Flag,
            compat: CompatConfig::default(),
        };

        // High offset [1e16, 1e16 + 2] * 4
        let vals = [1e16, 1e16 + 2.0].repeat(4);
        let mut buf = Vec::new();
        let mut diag_f = vec![f64::NAN; 16];
        let mut diag_b = vec![0i8; 40];
        let evs = detect_pixel_with_curves(
            0,
            &vals,
            &seas,
            &th_h,
            &th_l,
            &params,
            &mut buf,
            None,
            None,
            None,
            None,
            None,
            Some((&mut diag_f, &mut diag_b)),
            None,
        );
        assert_eq!(evs.len(), 1);
        assert!((evs[0].int_std - (8.0_f64 / 7.0).sqrt()).abs() < 1e-12);
        for t in 0..8 {
            let expected = if t % 2 == 0 { -1.0 } else { 1.0 };
            assert!((diag_f[8 + t] - expected).abs() < 1e-12);
        }

        // Constant event at 1e15 + 0.25 must yield exact 0 std/var
        let const_vals = vec![1e15 + 0.25; 8];
        let mut diag_f2 = vec![f64::NAN; 16];
        let mut diag_b2 = vec![0i8; 40];
        let evs2 = detect_pixel_with_curves(
            0,
            &const_vals,
            &seas,
            &th_h,
            &th_l,
            &params,
            &mut buf,
            None,
            None,
            None,
            None,
            None,
            Some((&mut diag_f2, &mut diag_b2)),
            None,
        );
        assert_eq!(evs2.len(), 1);
        assert_eq!(evs2[0].int_var, 0.0);
        assert_eq!(evs2[0].int_std, 0.0);
    }
}
