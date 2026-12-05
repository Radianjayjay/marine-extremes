//! Deduplicated moving-baseline scheduling and incremental sorted-multiset climatology engine.

use std::collections::HashMap;

use crate::compat::{CompatConfig, Feb29Mode, MovingBoundary, ThresholdMethod};
use crate::quantile::{cmp_finite, quantile_sorted};

use super::fixed::{compute_pixel_climatology_into, finalize_climatology_from_raw};
use super::window::{build_window_plan, expand_runs, push_compressed_runs};
use super::{ClimatologyScratch, WindowPlan, WindowSamples};

/// Compact per-(doy, window) delta transition between consecutive `DirectRuns` moving windows.
#[derive(Debug, Clone, Copy)]
struct DeltaEntry {
    rem_off: u32,
    rem_len: u16,
    add_off: u32,
    add_len: u16,
    expected: u32,
    use_delta: bool,
}

/// Flattened delta schedule enabling L1-resident incremental quantile maintenance across moving windows.
#[derive(Debug, Clone)]
pub struct MovingDeltas {
    year_len: usize,
    interp_feb29_after: bool,
    entries: Vec<DeltaEntry>,
    runs_pool: Vec<(u32, u16)>,
}

/// Reusable scratch for incremental moving-window climatology (one per Rayon worker; lazy-allocated).
#[derive(Debug, Clone, Default)]
pub struct MovingScratch {
    raw_seas: Vec<f64>,
    raw_high: Vec<f64>,
    raw_low: Vec<f64>,
    n_valid: Vec<i32>,
    sorted: Vec<f64>,
    next: Vec<f64>,
    rem: Vec<f64>,
    add: Vec<f64>,
}

/// Schedule mapping each detection time step to one of several deduplicated moving climatology windows.
#[derive(Debug, Clone)]
pub struct MovingSchedule {
    /// Precomputed WindowPlan for each distinct window.
    pub plans: Vec<WindowPlan>,
    /// Optional incremental delta schedule when all windows are `DirectRuns` and `plans.len() >= 2`.
    pub deltas: Option<MovingDeltas>,
    /// Unique sorted detection years corresponding to `window_output_years`.
    pub det_unique_years: Vec<i32>,
    /// For each window `w`, detection step indices `t` mapped to window `w`.
    pub window_det_positions: Vec<Vec<usize>>,
    /// For each window `w`, unique-year indices `yi` mapped to window `w`.
    pub window_output_years: Vec<Vec<usize>>,
}

/// Build deduplicated moving-baseline schedule for customizable moving windows
/// (e.g., centered 11-year, centered 31-year, or trailing 30-year).
#[allow(clippy::too_many_arguments)]
pub fn build_moving_schedule(
    clim_years: &[i32],
    clim_doys: &[u16],
    det_years: &[i32],
    year_len: usize,
    window_years: usize,
    center: bool,
    boundary: MovingBoundary,
    window_half_width: usize,
    feb29_mode: Feb29Mode,
) -> MovingSchedule {
    let y_min = *clim_years.iter().min().unwrap_or(&0) as i64;
    let y_max = *clim_years.iter().max().unwrap_or(&0) as i64;
    let total_span = (y_max - y_min + 1).max(1);
    let max_shrink_win = total_span.saturating_mul(2).max(1);
    let eff_win: i64 = match boundary {
        MovingBoundary::Clamp => (window_years.max(1) as u128).min(total_span as u128) as i64,
        MovingBoundary::Shrink => (window_years.max(1) as u128).min(max_shrink_win as u128) as i64,
    };

    let half_left = if center {
        (eff_win - 1) / 2
    } else {
        eff_win - 1
    };
    let half_right = if center { eff_win - 1 - half_left } else { 0 };

    let mut det_unique_years: Vec<i32> = det_years.to_vec();
    det_unique_years.sort_unstable();
    det_unique_years.dedup();

    let mut win_to_idx: HashMap<(i32, i32), usize> = HashMap::new();
    let mut windows: Vec<(i32, i32)> = Vec::new();
    let mut year_to_win_idx: HashMap<i32, usize> = HashMap::new();
    let mut year_window_idx: Vec<usize> = Vec::with_capacity(det_unique_years.len());

    for &y in &det_unique_years {
        let y64 = y as i64;
        let mut ws = y64 - half_left;
        let mut we = y64 + half_right;
        match boundary {
            MovingBoundary::Clamp => {
                if ws < y_min {
                    let shift = y_min - ws;
                    ws = y_min;
                    we = (we + shift).min(y_max);
                }
                if we > y_max {
                    let shift = we - y_max;
                    we = y_max;
                    ws = (ws - shift).max(y_min);
                }
            }
            MovingBoundary::Shrink => {
                ws = ws.max(y_min);
                we = we.min(y_max);
            }
        }
        let (ws_i32, we_i32) = (ws as i32, we as i32);
        let idx = *win_to_idx.entry((ws_i32, we_i32)).or_insert_with(|| {
            let new_idx = windows.len();
            windows.push((ws_i32, we_i32));
            new_idx
        });
        year_to_win_idx.insert(y, idx);
        year_window_idx.push(idx);
    }

    let det_window_idx: Vec<usize> = det_years.iter().map(|y| year_to_win_idx[y]).collect();

    let mut in_period = vec![0u8; clim_years.len()];
    let mut plans = Vec::with_capacity(windows.len());
    for &(ws, we) in &windows {
        for (k, &cy) in clim_years.iter().enumerate() {
            in_period[k] = if cy >= ws && cy <= we { 1 } else { 0 };
        }
        plans.push(build_window_plan(
            clim_years,
            clim_doys,
            &in_period,
            year_len,
            window_half_width,
            feb29_mode,
        ));
    }

    let n_win = windows.len();
    let mut window_det_positions: Vec<Vec<usize>> = vec![Vec::new(); n_win];
    for (t, &wi) in det_window_idx.iter().enumerate() {
        window_det_positions[wi].push(t);
    }
    let mut window_output_years: Vec<Vec<usize>> = vec![Vec::new(); n_win];
    for (yi, &wi) in year_window_idx.iter().enumerate() {
        window_output_years[wi].push(yi);
    }

    let deltas = build_moving_deltas(&plans, year_len);

    MovingSchedule {
        plans,
        deltas,
        det_unique_years,
        window_det_positions,
        window_output_years,
    }
}

fn build_moving_deltas(plans: &[WindowPlan], year_len: usize) -> Option<MovingDeltas> {
    let n_win = plans.len();
    if n_win < 2 || year_len == 0 {
        return None;
    }
    let interp_feb29_after = plans[0].interp_feb29_after;
    for p in plans {
        if p.year_len != year_len || p.interp_feb29_after != interp_feb29_after {
            return None;
        }
        if !matches!(p.samples, WindowSamples::DirectRuns { .. }) {
            return None;
        }
    }

    let mut entries = Vec::with_capacity(year_len * n_win);
    let mut runs_pool: Vec<(u32, u16)> = Vec::new();
    let (mut prev_idx, mut cur_idx, mut rem_idx, mut add_idx) = (
        Vec::<u32>::new(),
        Vec::<u32>::new(),
        Vec::<u32>::new(),
        Vec::<u32>::new(),
    );

    for d in 0..year_len {
        for w in 0..n_win {
            let WindowSamples::DirectRuns { runs, expected } = &plans[w].samples else {
                unreachable!()
            };
            let exp = expected[d];
            if w == 0 || (interp_feb29_after && d == 59) {
                entries.push(DeltaEntry {
                    rem_off: 0,
                    rem_len: 0,
                    add_off: 0,
                    add_len: 0,
                    expected: exp as u32,
                    use_delta: false,
                });
                continue;
            }
            let WindowSamples::DirectRuns {
                runs: prev_runs, ..
            } = &plans[w - 1].samples
            else {
                unreachable!()
            };
            expand_runs(&prev_runs[d], &mut prev_idx);
            expand_runs(&runs[d], &mut cur_idx);
            rem_idx.clear();
            add_idx.clear();
            let (mut ip, mut ic) = (0usize, 0usize);
            while ip < prev_idx.len() && ic < cur_idx.len() {
                let vp = prev_idx[ip];
                let vc = cur_idx[ic];
                if vp == vc {
                    ip += 1;
                    ic += 1;
                } else if vp < vc {
                    rem_idx.push(vp);
                    ip += 1;
                } else {
                    add_idx.push(vc);
                    ic += 1;
                }
            }
            rem_idx.extend_from_slice(&prev_idx[ip..]);
            add_idx.extend_from_slice(&cur_idx[ic..]);

            let pool_mark = runs_pool.len();
            let delta_pair = if exp > 0 && (rem_idx.len() + add_idx.len()) * 2 <= exp {
                match push_compressed_runs(&rem_idx, &mut runs_pool) {
                    Some(rem) => {
                        push_compressed_runs(&add_idx, &mut runs_pool).map(|add| (rem, add))
                    }
                    None => None,
                }
            } else {
                None
            };
            if let Some(((rem_off, rem_len), (add_off, add_len))) = delta_pair {
                entries.push(DeltaEntry {
                    rem_off,
                    rem_len,
                    add_off,
                    add_len,
                    expected: exp as u32,
                    use_delta: true,
                });
            } else {
                runs_pool.truncate(pool_mark);
                entries.push(DeltaEntry {
                    rem_off: 0,
                    rem_len: 0,
                    add_off: 0,
                    add_len: 0,
                    expected: exp as u32,
                    use_delta: false,
                });
            }
        }
    }
    Some(MovingDeltas {
        year_len,
        interp_feb29_after,
        entries,
        runs_pool,
    })
}

/// Remove sorted multiset `rem` from `sorted` and merge sorted `add` into `out` in O(n).
#[inline]
fn merge_sorted_diff_add(sorted: &[f64], rem: &[f64], add: &[f64], out: &mut Vec<f64>) {
    out.clear();
    let (mut is, mut ir, mut ia) = (0usize, 0usize, 0usize);
    let (ns, nr, na) = (sorted.len(), rem.len(), add.len());
    while is < ns {
        let vs = sorted[is];
        if ir < nr && vs == rem[ir] {
            is += 1;
            ir += 1;
            continue;
        }
        while ia < na && add[ia] < vs {
            out.push(add[ia]);
            ia += 1;
        }
        out.push(vs);
        is += 1;
    }
    if ia < na {
        out.extend_from_slice(&add[ia..]);
    }
    debug_assert_eq!(ir, nr);
}

#[inline]
fn gather_sorted_runs(clim_values: &[f64], runs: &[(u32, u16)], out: &mut Vec<f64>) {
    out.clear();
    for &(start, len) in runs {
        let s = start as usize;
        for &val in &clim_values[s..s + len as usize] {
            if val.is_finite() {
                out.push(val);
            }
        }
    }
    out.sort_unstable_by(cmp_finite);
}

/// Compute all moving-baseline windows for one pixel, invoking `on_window(w, clim_sc)` per window.
///
/// Uses L1-resident incremental sorted multiset merging on `DirectRuns` + `Percentile` schedules
/// (bit-for-bit identical to running `compute_pixel_climatology_into` independently per window).
#[allow(clippy::too_many_arguments)]
pub fn compute_moving_pixel_climatologies<F>(
    clim_values: &[f64],
    sched: &MovingSchedule,
    param_high: f64,
    param_low: f64,
    threshold_method: ThresholdMethod,
    smooth_width: usize,
    min_valid_fraction: f64,
    min_valid_count: usize,
    compat: &CompatConfig,
    clim_sc: &mut ClimatologyScratch,
    mov_sc: &mut MovingScratch,
    mut on_window: F,
) where
    F: FnMut(usize, &ClimatologyScratch),
{
    let n_win = sched.plans.len();
    let need_high = param_high.is_finite();
    let need_low = param_low.is_finite();
    let Some(deltas) = sched
        .deltas
        .as_ref()
        .filter(|_| threshold_method == ThresholdMethod::Percentile && (need_high || need_low))
    else {
        for (w, plan) in sched.plans.iter().enumerate() {
            compute_pixel_climatology_into(
                clim_values,
                plan,
                param_high,
                param_low,
                threshold_method,
                smooth_width,
                min_valid_fraction,
                min_valid_count,
                compat,
                clim_sc,
            );
            on_window(w, clim_sc);
        }
        return;
    };

    let l = deltas.year_len;
    let total = n_win * l;
    mov_sc.raw_seas.resize(total, f64::NAN);
    mov_sc.raw_seas.fill(f64::NAN);
    if need_high {
        mov_sc.raw_high.resize(total, f64::NAN);
        mov_sc.raw_high.fill(f64::NAN);
    }
    if need_low {
        mov_sc.raw_low.resize(total, f64::NAN);
        mov_sc.raw_low.fill(f64::NAN);
    }
    mov_sc.n_valid.resize(total, 0);
    mov_sc.n_valid.fill(0);

    for d in 0..l {
        if deltas.interp_feb29_after && d == 59 {
            continue;
        }
        let base_e = d * n_win;
        for w in 0..n_win {
            let entry = deltas.entries[base_e + w];
            let exp = entry.expected as usize;
            let WindowSamples::DirectRuns { runs, .. } = &sched.plans[w].samples else {
                unreachable!()
            };
            if exp == 0 {
                mov_sc.sorted.clear();
                continue;
            }
            let mut sum = 0.0f64;
            if entry.use_delta {
                let r_slice = &deltas.runs_pool
                    [entry.rem_off as usize..entry.rem_off as usize + entry.rem_len as usize];
                let a_slice = &deltas.runs_pool
                    [entry.add_off as usize..entry.add_off as usize + entry.add_len as usize];
                gather_sorted_runs(clim_values, r_slice, &mut mov_sc.rem);
                gather_sorted_runs(clim_values, a_slice, &mut mov_sc.add);
                merge_sorted_diff_add(&mov_sc.sorted, &mov_sc.rem, &mov_sc.add, &mut mov_sc.next);
                std::mem::swap(&mut mov_sc.sorted, &mut mov_sc.next);
            } else {
                mov_sc.sorted.clear();
                for &(start, len) in &runs[d] {
                    let s = start as usize;
                    for &val in &clim_values[s..s + len as usize] {
                        if val.is_finite() {
                            mov_sc.sorted.push(val);
                            sum += val;
                        }
                    }
                }
                mov_sc.sorted.sort_unstable_by(cmp_finite);
            }

            let valid = mov_sc.sorted.len();
            let slot = w * l + d;
            mov_sc.n_valid[slot] = valid as i32;
            if valid == 0 || valid < min_valid_count {
                continue;
            }
            let frac = (valid as f64) / (exp as f64);
            if frac + 1e-12 < min_valid_fraction {
                continue;
            }
            if entry.use_delta {
                // Keep chronological summation order for bit-exact `raw_seas`; skipped on invalid/ice-masked DOYs.
                for &(start, len) in &runs[d] {
                    let s = start as usize;
                    for &val in &clim_values[s..s + len as usize] {
                        if val.is_finite() {
                            sum += val;
                        }
                    }
                }
            }
            mov_sc.raw_seas[slot] = sum / (valid as f64);
            if need_high {
                mov_sc.raw_high[slot] =
                    quantile_sorted(&mov_sc.sorted, param_high, compat.quantile_method);
            }
            if need_low {
                mov_sc.raw_low[slot] =
                    quantile_sorted(&mov_sc.sorted, param_low, compat.quantile_method);
            }
        }
    }

    clim_sc.raw_seas.resize(l, f64::NAN);
    if need_high {
        clim_sc.raw_high.resize(l, f64::NAN);
    }
    if need_low {
        clim_sc.raw_low.resize(l, f64::NAN);
    }
    clim_sc.n_valid.resize(l, 0);
    for w in 0..n_win {
        let sl = w * l..(w + 1) * l;
        clim_sc
            .raw_seas
            .copy_from_slice(&mov_sc.raw_seas[sl.clone()]);
        if need_high {
            clim_sc
                .raw_high
                .copy_from_slice(&mov_sc.raw_high[sl.clone()]);
        }
        if need_low {
            clim_sc.raw_low.copy_from_slice(&mov_sc.raw_low[sl.clone()]);
        }
        clim_sc.n_valid.copy_from_slice(&mov_sc.n_valid[sl]);
        finalize_climatology_from_raw(
            deltas.interp_feb29_after,
            need_high,
            need_low,
            smooth_width,
            compat,
            clim_sc,
        );
        on_window(w, clim_sc);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::compat::SmoothNanPolicy;
    use crate::quantile::QuantileMethod;

    #[test]
    fn test_moving_incremental_bit_exact_with_independent_windows() {
        // 15 years of 365-day calendar with ties, seasonal NaNs, and leap-aligned 366 year_len
        let mut years = Vec::new();
        let mut doys = Vec::new();
        for y in 2000..2015 {
            let is_leap = (y % 4 == 0 && y % 100 != 0) || (y % 400 == 0);
            for d in 1u16..=366 {
                if !is_leap && d == 60 {
                    continue;
                }
                years.push(y);
                doys.push(d);
            }
        }
        let n = years.len();
        let mut seed = 0x1234_5678_9abc_def0u64;
        let mut vals = Vec::with_capacity(n);
        for i in 0..n {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            if i % 13 == 0 || (years[i] < 2005 && doys[i] < 40) {
                vals.push(f64::NAN);
            } else if i % 11 == 0 {
                vals.push(-1.8);
            } else {
                vals.push(((seed >> 11) as f64) * (1.0 / ((1u64 << 53) as f64)) * 28.0 - 1.8);
            }
        }

        for boundary in [MovingBoundary::Clamp, MovingBoundary::Shrink] {
            for qm in [QuantileMethod::Type7, QuantileMethod::Type5] {
                let compat = CompatConfig {
                    quantile_method: qm,
                    strict_inequality: true,
                    feb29_mode: Feb29Mode::Interp5961,
                    smooth_nan_policy: SmoothNanPolicy::OmitNan,
                    var_ddof: 1,
                };
                let sched = build_moving_schedule(
                    &years,
                    &doys,
                    &years,
                    366,
                    5,
                    true,
                    boundary,
                    5,
                    compat.feb29_mode,
                );
                assert!(sched.deltas.is_some());
                let mut ref_sc = ClimatologyScratch::new(366);
                let mut inc_sc = ClimatologyScratch::new(366);
                let mut mov_sc = MovingScratch::default();

                compute_moving_pixel_climatologies(
                    &vals,
                    &sched,
                    0.90,
                    0.10,
                    ThresholdMethod::Percentile,
                    31,
                    0.1,
                    10,
                    &compat,
                    &mut inc_sc,
                    &mut mov_sc,
                    |w, got| {
                        compute_pixel_climatology_into(
                            &vals,
                            &sched.plans[w],
                            0.90,
                            0.10,
                            ThresholdMethod::Percentile,
                            31,
                            0.1,
                            10,
                            &compat,
                            &mut ref_sc,
                        );
                        for d in 0..366 {
                            assert_eq!(
                                got.seas[d].to_bits(),
                                ref_sc.seas[d].to_bits(),
                                "seas mismatch w={w} d={d}"
                            );
                            assert_eq!(
                                got.thresh_high[d].to_bits(),
                                ref_sc.thresh_high[d].to_bits(),
                                "hi mismatch w={w} d={d}"
                            );
                            assert_eq!(
                                got.thresh_low[d].to_bits(),
                                ref_sc.thresh_low[d].to_bits(),
                                "lo mismatch w={w} d={d}"
                            );
                            assert_eq!(got.n_valid[d], ref_sc.n_valid[d], "nv mismatch w={w} d={d}");
                        }
                    },
                );
            }
        }

        // Additional modes: WindowDirect, PropagateNan, single-sided high/low, gapped det_years (use_delta flip), +-Inf/-0.0, monthly year_len=12.
        vals[100] = f64::INFINITY;
        vals[200] = f64::NEG_INFINITY;
        vals[300] = -0.0;
        let gapped_det_years: Vec<i32> = years
            .iter()
            .copied()
            .filter(|&y| y <= 2003 || y >= 2011)
            .collect();
        for (f29, snp, p_hi, p_lo, sm) in [
            (
                Feb29Mode::WindowDirect,
                SmoothNanPolicy::PropagateNan,
                0.90,
                f64::NAN,
                11,
            ),
            (
                Feb29Mode::Interp5961,
                SmoothNanPolicy::OmitNan,
                f64::NAN,
                0.10,
                31,
            ),
        ] {
            let compat = CompatConfig {
                quantile_method: QuantileMethod::Type7,
                strict_inequality: true,
                feb29_mode: f29,
                smooth_nan_policy: snp,
                var_ddof: 1,
            };
            let sched = build_moving_schedule(
                &years,
                &doys,
                &gapped_det_years,
                366,
                3,
                true,
                MovingBoundary::Clamp,
                5,
                f29,
            );
            let mut ref_sc = ClimatologyScratch::new(366);
            let mut inc_sc = ClimatologyScratch::new(366);
            let mut mov_sc = MovingScratch::default();
            compute_moving_pixel_climatologies(
                &vals,
                &sched,
                p_hi,
                p_lo,
                ThresholdMethod::Percentile,
                sm,
                0.1,
                0,
                &compat,
                &mut inc_sc,
                &mut mov_sc,
                |w, got| {
                    compute_pixel_climatology_into(
                        &vals,
                        &sched.plans[w],
                        p_hi,
                        p_lo,
                        ThresholdMethod::Percentile,
                        sm,
                        0.1,
                        0,
                        &compat,
                        &mut ref_sc,
                    );
                    for d in 0..366 {
                        assert_eq!(got.seas[d].to_bits(), ref_sc.seas[d].to_bits());
                        assert_eq!(got.thresh_high[d].to_bits(), ref_sc.thresh_high[d].to_bits());
                        assert_eq!(got.thresh_low[d].to_bits(), ref_sc.thresh_low[d].to_bits());
                        assert_eq!(got.n_valid[d], ref_sc.n_valid[d]);
                    }
                },
            );
        }

        // Monthly year_len=12 with WindowDirect
        let m_years: Vec<i32> = (2000..2012)
            .flat_map(|y| std::iter::repeat_n(y, 12))
            .collect();
        let m_doys: Vec<u16> = (0..12).flat_map(|_| 1u16..=12).collect();
        let m_vals: Vec<f64> = (0..m_years.len())
            .map(|i| {
                if i % 9 == 0 {
                    f64::NAN
                } else {
                    10.0 + (i % 17) as f64
                }
            })
            .collect();
        let m_compat = CompatConfig {
            quantile_method: QuantileMethod::Type7,
            strict_inequality: true,
            feb29_mode: Feb29Mode::WindowDirect,
            smooth_nan_policy: SmoothNanPolicy::OmitNan,
            var_ddof: 1,
        };
        let m_sched = build_moving_schedule(
            &m_years,
            &m_doys,
            &m_years,
            12,
            5,
            true,
            MovingBoundary::Clamp,
            0,
            Feb29Mode::WindowDirect,
        );
        let mut ref_m = ClimatologyScratch::new(12);
        let mut inc_m = ClimatologyScratch::new(12);
        let mut mov_m = MovingScratch::default();
        compute_moving_pixel_climatologies(
            &m_vals,
            &m_sched,
            0.90,
            0.10,
            ThresholdMethod::Percentile,
            1,
            0.0,
            0,
            &m_compat,
            &mut inc_m,
            &mut mov_m,
            |w, got| {
                compute_pixel_climatology_into(
                    &m_vals,
                    &m_sched.plans[w],
                    0.90,
                    0.10,
                    ThresholdMethod::Percentile,
                    1,
                    0.0,
                    0,
                    &m_compat,
                    &mut ref_m,
                );
                for d in 0..12 {
                    assert_eq!(got.seas[d].to_bits(), ref_m.seas[d].to_bits());
                    assert_eq!(got.thresh_high[d].to_bits(), ref_m.thresh_high[d].to_bits());
                    assert_eq!(got.thresh_low[d].to_bits(), ref_m.thresh_low[d].to_bits());
                    assert_eq!(got.n_valid[d], ref_m.n_valid[d]);
                }
            },
        );
    }
}
