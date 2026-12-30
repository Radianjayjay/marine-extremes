//! Fixed-window pixel climatology computation and raw-DOY finalization.

use crate::compat::{CompatConfig, ThresholdMethod};
use crate::quantile::quantiles_unsorted;

use super::smooth::{circular_smooth_into, scaled_mean};
use super::{ClimatologyScratch, SampleRef, WindowPlan, WindowSamples};

#[inline]
fn eval_sample_ref(clim_values: &[f64], sref: SampleRef) -> f64 {
    match sref {
        SampleRef::Direct(i) => clim_values[i as usize],
        SampleRef::Avg(a, b) => {
            let va = clim_values[a as usize];
            let vb = clim_values[b as usize];
            if va.is_finite() && vb.is_finite() {
                va.midpoint(vb)
            } else if va.is_finite() {
                va
            } else if vb.is_finite() {
                vb
            } else {
                f64::NAN
            }
        }
    }
}

/// Compute climatology (`seas`, `thresh_high`, `thresh_low`, `n_valid`) for one pixel into reusable `ClimatologyScratch` buffers (zero heap allocations).
#[allow(clippy::too_many_arguments)]
pub fn compute_pixel_climatology_into(
    clim_values: &[f64],
    plan: &WindowPlan,
    param_high: f64,
    param_low: f64,
    threshold_method: ThresholdMethod,
    smooth_width: usize,
    min_valid_fraction: f64,
    min_valid_count: usize,
    compat: &CompatConfig,
    sc: &mut ClimatologyScratch,
) {
    let l = plan.year_len;
    sc.raw_seas.resize(l, f64::NAN);
    sc.raw_seas.fill(f64::NAN);
    sc.raw_high.resize(l, f64::NAN);
    sc.raw_high.fill(f64::NAN);
    sc.raw_low.resize(l, f64::NAN);
    sc.raw_low.fill(f64::NAN);
    sc.n_valid.resize(l, 0);
    sc.n_valid.fill(0);

    let need_high = param_high.is_finite();
    let need_low = param_low.is_finite();
    let q_hi_opt = if need_high { Some(param_high) } else { None };
    let q_lo_opt = if need_low { Some(param_low) } else { None };

    for d in 0..l {
        if plan.interp_feb29_after && d == 59 {
            continue;
        }
        sc.samples.clear();
        let mut sum = 0.0f64;
        let expected = match &plan.samples {
            WindowSamples::DirectRuns { runs, expected } => {
                let exp = expected[d];
                if exp == 0 {
                    continue;
                }
                for &(start, len) in &runs[d] {
                    let s = start as usize;
                    let e = s + (len as usize);
                    for &val in &clim_values[s..e] {
                        if val.is_finite() {
                            sc.samples.push(val);
                            sum += val;
                        }
                    }
                }
                exp
            }
            #[cfg(test)]
            WindowSamples::General(doy_samples) => {
                let refs = &doy_samples[d];
                let exp = refs.len();
                if exp == 0 {
                    continue;
                }
                for &sref in refs {
                    let val = eval_sample_ref(clim_values, sref);
                    if val.is_finite() {
                        sc.samples.push(val);
                        sum += val;
                    }
                }
                exp
            }
            WindowSamples::HeatwaveRSeries {
                refs,
                runs,
                expected,
            } => {
                let exp = expected[d];
                if exp == 0 {
                    continue;
                }
                for &(start, len) in &runs[d] {
                    let s = start as usize;
                    let e = s + len as usize;
                    for &sref in &refs[s..e] {
                        let val = eval_sample_ref(clim_values, sref);
                        if val.is_finite() {
                            sc.samples.push(val);
                            sum += val;
                        }
                    }
                }
                exp
            }
            WindowSamples::OliverMatrix {
                grid,
                n_years,
                window_half_width,
            } => {
                if *n_years == 0 {
                    continue;
                }
                let w = *window_half_width as isize;
                let mut exp = 0usize;
                for yi in 0..*n_years {
                    let row = &grid[yi * 366..(yi + 1) * 366];
                    for off in -w..=w {
                        let idx = (d as isize + off).rem_euclid(366) as usize;
                        if let Some(sref) = row[idx] {
                            exp += 1;
                            let val = eval_sample_ref(clim_values, sref);
                            if val.is_finite() {
                                sc.samples.push(val);
                                sum += val;
                            }
                        }
                    }
                }
                if exp == 0 {
                    continue;
                }
                exp
            }
        };
        let valid = sc.samples.len();
        sc.n_valid[d] = valid as i32;
        if valid == 0 || valid < min_valid_count {
            continue;
        }
        let frac = (valid as f64) / (expected as f64);
        if frac + 1e-12 < min_valid_fraction {
            continue;
        }

        let first = sc.samples[0];
        let all_equal = sc.samples.iter().all(|&v| v == first);
        // Keep the sub-ULP part of the mean until both std thresholds have been formed.
        let (origin, center) = if all_equal {
            (first, 0.0)
        } else if matches!(threshold_method, ThresholdMethod::Std) {
            let residual = sc.samples.iter().map(|&v| v - first).sum::<f64>() / valid as f64;
            (first, residual)
        } else {
            (0.0, sum / valid as f64)
        };
        let mean = origin + center;
        sc.raw_seas[d] = if mean.is_finite() {
            mean
        } else {
            scaled_mean(&sc.samples, valid)
        };
        if need_high || need_low {
            match threshold_method {
                ThresholdMethod::Percentile => {
                    let (qh, ql) = quantiles_unsorted(
                        &mut sc.samples,
                        q_hi_opt,
                        q_lo_opt,
                        compat.quantile_method,
                    );
                    if need_high {
                        sc.raw_high[d] = qh;
                    }
                    if need_low {
                        sc.raw_low[d] = ql;
                    }
                }
                ThresholdMethod::Std => {
                    if valid > compat.var_ddof {
                        let denom = (valid - compat.var_ddof) as f64;
                        let (origin, center, sd, scale) = if all_equal {
                            (origin, center, 0.0, 1.0)
                        } else {
                            let sum_sq: f64 = sc
                                .samples
                                .iter()
                                .map(|&v| ((v - origin) - center).powi(2))
                                .sum();
                            let var = sum_sq / denom;
                            if var.is_normal() {
                                (origin, center, var.sqrt(), 1.0)
                            } else {
                                // The threshold can fit even when the unscaled deviation cannot.
                                let scale = sc.samples.iter().map(|v| v.abs()).fold(0.0, f64::max);
                                let center = sc.samples.iter().map(|&v| v / scale).sum::<f64>()
                                    / valid as f64;
                                let ss: f64 = sc
                                    .samples
                                    .iter()
                                    .map(|&v| (v / scale - center).powi(2))
                                    .sum();
                                (0.0, center, (ss / denom).sqrt(), scale)
                            }
                        };
                        if need_high {
                            sc.raw_high[d] = origin + (center + param_high * sd) * scale;
                        }
                        if need_low {
                            sc.raw_low[d] = origin + (center - param_low * sd) * scale;
                        }
                    }
                }
            }
        }
    }

    finalize_climatology_from_raw(
        plan.interp_feb29_after,
        need_high,
        need_low,
        smooth_width,
        compat,
        sc,
    );
}

/// Run Feb 29 interpolation, circular smoothing, and NaN bleed protection on populated raw DOY arrays.
#[allow(clippy::too_many_arguments)]
fn finalize_climatology_from_raw(
    interp_feb29_after: bool,
    need_high: bool,
    need_low: bool,
    smooth_width: usize,
    compat: &CompatConfig,
    sc: &mut ClimatologyScratch,
) {
    let l = sc.raw_seas.len();
    if interp_feb29_after && l == 366 {
        sc.raw_seas[59] = mean_pair_omitnan(sc.raw_seas[58], sc.raw_seas[60]);
        if need_high {
            sc.raw_high[59] = mean_pair_omitnan(sc.raw_high[58], sc.raw_high[60]);
        }
        if need_low {
            sc.raw_low[59] = mean_pair_omitnan(sc.raw_low[58], sc.raw_low[60]);
        }
        sc.n_valid[59] = match (sc.raw_seas[58].is_finite(), sc.raw_seas[60].is_finite()) {
            (true, true) => sc.n_valid[58].min(sc.n_valid[60]),
            (true, false) => sc.n_valid[58],
            (false, true) => sc.n_valid[60],
            (false, false) => match (sc.n_valid[58] > 0, sc.n_valid[60] > 0) {
                (true, true) => sc.n_valid[58].min(sc.n_valid[60]),
                (true, false) => sc.n_valid[58],
                (false, true) => sc.n_valid[60],
                (false, false) => 0,
            },
        };
    }

    circular_smooth_into(
        &sc.raw_seas,
        smooth_width,
        compat.smooth_nan_policy,
        &mut sc.smooth_pad,
        &mut sc.seas,
    );
    if need_high {
        circular_smooth_into(
            &sc.raw_high,
            smooth_width,
            compat.smooth_nan_policy,
            &mut sc.smooth_pad,
            &mut sc.thresh_high,
        );
    } else {
        sc.thresh_high.resize(l, f64::NAN);
        sc.thresh_high.fill(f64::NAN);
    }
    if need_low {
        circular_smooth_into(
            &sc.raw_low,
            smooth_width,
            compat.smooth_nan_policy,
            &mut sc.smooth_pad,
            &mut sc.thresh_low,
        );
    } else {
        sc.thresh_low.resize(l, f64::NAN);
        sc.thresh_low.fill(f64::NAN);
    }

    // Do not let neighboring finite days bleed across circular smoothing into DOYs that
    // were intentionally masked out (e.g., sea-ice DOYs failing min_valid_fraction/min_valid_count).
    for d in 0..l {
        if !sc.raw_seas[d].is_finite() {
            sc.seas[d] = f64::NAN;
        }
        if need_high && !sc.raw_high[d].is_finite() {
            sc.thresh_high[d] = f64::NAN;
        }
        if need_low && !sc.raw_low[d].is_finite() {
            sc.thresh_low[d] = f64::NAN;
        }
    }
}

/// Mean of two optional finite values (omits a single NaN; matches MATLAB nanmean).
#[inline]
fn mean_pair_omitnan(a: f64, b: f64) -> f64 {
    match (a.is_finite(), b.is_finite()) {
        (true, true) => a.midpoint(b),
        (true, false) => a,
        (false, true) => b,
        (false, false) => f64::NAN,
    }
}

#[test]
fn std_threshold_rounds_only_after_restoring_origin() {
    use super::{build_moving_schedule, compute_moving_pixel_climatologies};
    use crate::compat::{Feb29Mode, MovingBoundary};

    let years = [2000, 2001, 2002, 2003, 2004, 2005, 2006, 2007];
    let schedule = build_moving_schedule(
        &years,
        &[1; 8],
        &years,
        1,
        8,
        true,
        MovingBoundary::Clamp,
        0,
        Feb29Mode::WindowDirect,
    );
    assert_eq!(schedule.plans.len(), 1);
    let mut sc = ClimatologyScratch::new(1);
    for v in [1e10_f64, 1e15, 1e16] {
        let ulp = v.next_up() - v;
        let mut samples = [v + 2.0 * ulp; 8];
        samples[7] += ulp;
        for var_ddof in [0, 1] {
            let compat = CompatConfig {
                var_ddof,
                ..Default::default()
            };
            // In ULPs relative to v, the mean is 17/8 and the squared deviations sum to 7/8.
            let sd = (0.875 / (8 - var_ddof) as f64).sqrt();
            for k in [1.0, 1.25] {
                compute_moving_pixel_climatologies(
                    &samples,
                    &schedule,
                    k,
                    k,
                    ThresholdMethod::Std,
                    1,
                    0.,
                    0,
                    &compat,
                    &mut sc,
                    |_, sc| {
                        assert_eq!(sc.seas[0], v + 2.125 * ulp);
                        assert_eq!(sc.thresh_high[0], v + (2.125 + k * sd) * ulp);
                        assert_eq!(sc.thresh_low[0], v + (2.125 - k * sd) * ulp);
                    },
                );
            }
        }
    }
}

#[test]
fn std_threshold_recovers_units_after_scaling() {
    let plan = WindowPlan {
        year_len: 1,
        samples: WindowSamples::DirectRuns {
            runs: vec![vec![(0, 2)]],
            expected: vec![2],
        },
        interp_feb29_after: false,
    };
    let mut sc = ClimatologyScratch::new(1);
    for (amp, k) in [(1.4e308, 0.5), (1e-200, 1.)] {
        compute_pixel_climatology_into(
            &[-amp, amp],
            &plan,
            k,
            k,
            ThresholdMethod::Std,
            1,
            0.,
            0,
            &CompatConfig::default(),
            &mut sc,
        );
        let expected = (k * 2f64.sqrt()) * amp;
        assert_eq!(sc.thresh_high[0], expected);
        assert_eq!(sc.thresh_low[0], -expected);
    }
}
