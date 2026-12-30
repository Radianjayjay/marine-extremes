//! Deduplicated moving-baseline scheduling and per-window climatology dispatch.

use std::collections::HashMap;

use crate::compat::{CompatConfig, Feb29Mode, MovingBoundary, ThresholdMethod};

use super::fixed::compute_pixel_climatology_into;
use super::window::{build_window_plan, heatwaver_axis, heatwaver_axis_len, heatwaver_window};
use super::{ClimatologyScratch, SampleRef, WindowPlan, WindowSamples};

/// Schedule mapping each detection time step to one of several deduplicated moving climatology windows.
#[derive(Debug, Clone)]
pub struct MovingSchedule {
    /// Precomputed WindowPlan for each distinct window.
    pub plans: Vec<WindowPlan>,
    /// Unique sorted detection years corresponding to `window_output_years`.
    pub det_unique_years: Vec<i32>,
    /// For each window `w`, detection step indices `t` mapped to window `w`.
    pub window_det_positions: Vec<Vec<usize>>,
    /// For each window `w`, unique-year indices `yi` mapped to window `w`.
    pub window_output_years: Vec<Vec<usize>>,
    /// Retained schedule payload across all window strategies, including shared axes once.
    pub schedule_bytes: usize,
}

fn window_plan_bytes(plan: &WindowPlan) -> Option<usize> {
    match &plan.samples {
        WindowSamples::DirectRuns { runs, expected } => {
            let mut bytes = runs
                .capacity()
                .checked_mul(size_of::<Vec<(u32, u16)>>())?
                .checked_add(expected.capacity().checked_mul(size_of::<usize>())?)?;
            for spans in runs {
                bytes =
                    bytes.checked_add(spans.capacity().checked_mul(size_of::<(u32, u16)>())?)?;
            }
            Some(bytes)
        }
        WindowSamples::OliverMatrix { grid, .. } => {
            grid.capacity().checked_mul(size_of::<Option<SampleRef>>())
        }
        WindowSamples::HeatwaveRSeries { runs, expected, .. } => {
            // Shared `axis: Arc<Vec<SampleRef>>` is accounted once at schedule level.
            let mut bytes = runs
                .capacity()
                .checked_mul(size_of::<Vec<(u32, u32)>>())?
                .checked_add(expected.capacity().checked_mul(size_of::<usize>())?)?;
            for spans in runs {
                bytes =
                    bytes.checked_add(spans.capacity().checked_mul(size_of::<(u32, u32)>())?)?;
            }
            Some(bytes)
        }
        #[cfg(test)]
        WindowSamples::General(buckets) => {
            let mut bytes = buckets
                .capacity()
                .checked_mul(size_of::<Vec<SampleRef>>())?;
            for bucket in buckets {
                bytes =
                    bytes.checked_add(bucket.capacity().checked_mul(size_of::<SampleRef>())?)?;
            }
            Some(bytes)
        }
    }
}

#[cfg(test)]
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
    try_build_moving_schedule(
        clim_years,
        clim_doys,
        det_years,
        year_len,
        window_years,
        center,
        boundary,
        window_half_width,
        feb29_mode,
        usize::MAX,
    )
    .unwrap()
}

/// Build deduplicated moving-baseline schedule for customizable moving windows
/// (e.g., centered 11-year, centered 31-year, or trailing 30-year).
#[allow(clippy::too_many_arguments)]
pub fn try_build_moving_schedule(
    clim_years: &[i32],
    clim_doys: &[u16],
    det_years: &[i32],
    year_len: usize,
    window_years: usize,
    center: bool,
    boundary: MovingBoundary,
    window_half_width: usize,
    feb29_mode: Feb29Mode,
    budget: usize,
) -> Option<MovingSchedule> {
    let y_min = *clim_years.iter().min().unwrap_or(&0) as i64;
    let y_max = *clim_years.iter().max().unwrap_or(&0) as i64;
    let total_span = (y_max - y_min + 1).max(1);
    // Even half of i64::MAX exceeds every possible distance between i32 years.
    // A reference-span cap, however, loses years for external detection periods.
    let requested = i64::try_from(window_years.max(1)).unwrap_or(i64::MAX);
    let eff_win = match boundary {
        MovingBoundary::Clamp => requested.min(total_span),
        MovingBoundary::Shrink => requested,
    };

    let half_left = if center {
        (eff_win - 1) / 2
    } else {
        eff_win - 1
    };
    let half_right = if center { eff_win - 1 - half_left } else { 0 };

    let heatwaver = year_len == 366 && feb29_mode == Feb29Mode::HeatwaveRSeries;
    // Reject even a single oversized calendar or axis before allocating per-window tables.
    let axis_bytes = if heatwaver {
        heatwaver_axis_len(clim_years, clim_doys).checked_mul(size_of::<SampleRef>())?
    } else {
        0
    };
    if axis_bytes.checked_add(det_years.len().checked_mul(size_of::<usize>())?)? >= budget {
        return None;
    }
    let mut det_unique_years: Vec<i32> = det_years.to_vec();
    det_unique_years.sort_unstable();
    det_unique_years.dedup();

    let mut win_to_idx: HashMap<(i32, i32), usize> = HashMap::new();
    let mut windows: Vec<(i32, i32)> = Vec::new();
    let mut year_to_win_idx: HashMap<i32, usize> = HashMap::new();
    let mut year_window_idx: Vec<usize> = Vec::with_capacity(det_unique_years.len());

    for &y in &det_unique_years {
        let y64 = y as i64;
        let mut ws = y64.saturating_sub(half_left);
        let mut we = y64.saturating_add(half_right);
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
                if ws > we {
                    // All disjoint requests share a single empty plan.
                    (ws, we) = (1, 0);
                }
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

    let n_win = windows.len();
    let fixed = size_of::<WindowPlan>() + 2 * size_of::<Vec<usize>>();
    let mut schedule_bytes = axis_bytes
        .checked_add(det_unique_years.capacity().checked_mul(size_of::<i32>())?)?
        .checked_add(n_win.checked_mul(fixed)?)?;
    if schedule_bytes >= budget {
        return None;
    }
    let mut window_det_positions: Vec<Vec<usize>> = vec![Vec::new(); n_win];
    for (t, &wi) in det_window_idx.iter().enumerate() {
        window_det_positions[wi].push(t);
    }
    let mut window_output_years: Vec<Vec<usize>> = vec![Vec::new(); n_win];
    for (yi, &wi) in year_window_idx.iter().enumerate() {
        window_output_years[wi].push(yi);
    }
    for positions in window_det_positions.iter().chain(&window_output_years) {
        schedule_bytes =
            schedule_bytes.checked_add(positions.capacity().checked_mul(size_of::<usize>())?)?;
    }
    if schedule_bytes >= budget {
        return None;
    }

    let axis = if heatwaver {
        let refs = heatwaver_axis(clim_years, clim_doys);
        let actual_axis_bytes = refs.capacity().checked_mul(size_of::<SampleRef>())?;
        if actual_axis_bytes > axis_bytes {
            schedule_bytes = schedule_bytes.checked_add(actual_axis_bytes - axis_bytes)?;
            if schedule_bytes >= budget {
                return None;
            }
        }
        Some(refs)
    } else {
        None
    };
    let mut in_period = vec![0u8; clim_years.len()];
    let mut plans = Vec::with_capacity(n_win);
    let oliver = year_len == 366 && feb29_mode == Feb29Mode::OliverMatrix;
    let direct_header_bytes =
        year_len.checked_mul(size_of::<Vec<(u32, u16)>>().checked_add(size_of::<usize>())?)?;
    for &(ws, we) in &windows {
        let mut distinct_years = if oliver {
            Some(std::collections::HashSet::<i32>::new())
        } else {
            None
        };
        for (k, &cy) in clim_years.iter().enumerate() {
            let inside = cy >= ws && cy <= we;
            in_period[k] = u8::from(inside);
            if inside {
                if let Some(ref mut set) = distinct_years {
                    set.insert(cy);
                }
            }
        }
        // Pre-check fixed/grid allocation size before constructing the window plan.
        if let Some(set) = distinct_years {
            let grid_bytes = set
                .len()
                .checked_mul(366)?
                .checked_mul(size_of::<Option<SampleRef>>())?;
            if schedule_bytes.checked_add(grid_bytes)? >= budget {
                return None;
            }
        } else if axis.is_none() && schedule_bytes.checked_add(direct_header_bytes)? >= budget {
            return None;
        }
        let plan = if let Some(refs) = &axis {
            heatwaver_window(refs, clim_doys, &in_period, window_half_width)
        } else {
            build_window_plan(
                clim_years,
                clim_doys,
                &in_period,
                year_len,
                window_half_width,
                feb29_mode,
            )
        };
        // Charge actual retained capacities for every strategy before keeping another window.
        schedule_bytes = schedule_bytes.checked_add(window_plan_bytes(&plan)?)?;
        if schedule_bytes >= budget {
            return None;
        }
        plans.push(plan);
    }

    Some(MovingSchedule {
        plans,
        schedule_bytes,
        det_unique_years,
        window_det_positions,
        window_output_years,
    })
}

/// Compute all moving-baseline windows for one pixel, invoking `on_window(w, clim_sc)` per window.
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
    mut on_window: F,
) where
    F: FnMut(usize, &ClimatologyScratch),
{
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
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::compat::SmoothNanPolicy;
    use crate::quantile::QuantileMethod;

    #[test]
    fn heatwaver_shares_the_expanded_axis() {
        let years = [1999, 1999, 2000, 2000, 2000];
        let schedule = build_moving_schedule(
            &years,
            &[59, 61, 59, 60, 61],
            &years,
            366,
            1,
            true,
            MovingBoundary::Clamp,
            1,
            Feb29Mode::HeatwaveRSeries,
        );
        let refs: Vec<_> = schedule
            .plans
            .iter()
            .map(|plan| {
                let super::super::WindowSamples::HeatwaveRSeries { refs, .. } = &plan.samples
                else {
                    panic!()
                };
                assert_eq!(refs.len(), 6);
                refs.as_ptr()
            })
            .collect();
        assert_eq!(refs[0], refs[1]);
    }

    #[test]
    fn shrink_external_2015_keeps_all_ten_reference_years() {
        let years: Vec<_> = (2005..=2014).collect();
        let schedule = build_moving_schedule(
            &years,
            &[1; 10],
            &[2015, 2016, 2015],
            1,
            31,
            true,
            MovingBoundary::Shrink,
            0,
            Feb29Mode::WindowDirect,
        );
        assert_eq!(schedule.plans.len(), 1);
        assert_eq!(schedule.window_det_positions[0], [0, 1, 2]);
        let values: Vec<_> = (0..10).map(f64::from).collect();
        let mut sc = ClimatologyScratch::new(1);
        compute_pixel_climatology_into(
            &values,
            &schedule.plans[0],
            0.9,
            0.1,
            ThresholdMethod::Percentile,
            1,
            0.0,
            0,
            &CompatConfig::default(),
            &mut sc,
        );
        assert_eq!(sc.n_valid, [10]);
        assert_eq!(sc.seas, [4.5]);
        assert!((sc.thresh_high[0] - 8.1).abs() < 1e-12);
    }

    #[test]
    fn test_moving_dispatch_matches_independent_windows() {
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
                let mut ref_sc = ClimatologyScratch::new(366);
                let mut moving_sc = ClimatologyScratch::new(366);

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
                    &mut moving_sc,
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
                            assert_eq!(
                                got.n_valid[d], ref_sc.n_valid[d],
                                "nv mismatch w={w} d={d}"
                            );
                        }
                    },
                );
            }
        }

        // Additional modes: WindowDirect, PropagateNan, single-sided high/low, gapped detection years, +-Inf/-0.0, monthly year_len=12.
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
            let mut moving_sc = ClimatologyScratch::new(366);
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
                &mut moving_sc,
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
                        assert_eq!(
                            got.thresh_high[d].to_bits(),
                            ref_sc.thresh_high[d].to_bits()
                        );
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
        let mut moving_m = ClimatologyScratch::new(12);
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
            &mut moving_m,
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

    #[test]
    fn test_moving_schedule_accounts_for_all_strategies_and_noleap() {
        let mut years = Vec::new();
        let mut doys = Vec::new();
        for y in 2000..2050 {
            let leap = (y % 4 == 0 && y % 100 != 0) || (y % 400 == 0);
            for d in 1u16..=366 {
                if !leap && d == 60 {
                    continue;
                }
                years.push(y);
                doys.push(d);
            }
        }
        for mode in [
            Feb29Mode::Interp5961,
            Feb29Mode::WindowDirect,
            Feb29Mode::OliverMatrix,
            Feb29Mode::HeatwaveRSeries,
        ] {
            assert!(try_build_moving_schedule(
                &years,
                &doys,
                &years,
                366,
                31,
                true,
                MovingBoundary::Shrink,
                5,
                mode,
                1 << 20,
            )
            .is_none());
            let sched = try_build_moving_schedule(
                &years,
                &doys,
                &years,
                366,
                31,
                true,
                MovingBoundary::Shrink,
                5,
                mode,
                64 << 20,
            )
            .expect("64 MiB budget should hold 50-year moving schedule");
            assert!(sched.schedule_bytes > (1 << 20));
        }
        // 500-year noleap calendar must also enforce memory budget.
        let nl_years: Vec<i32> = (1501..2001)
            .flat_map(|y| std::iter::repeat_n(y, 365))
            .collect();
        let nl_doys: Vec<u16> = (0..500).flat_map(|_| 1u16..=365).collect();
        assert!(try_build_moving_schedule(
            &nl_years,
            &nl_doys,
            &nl_years,
            365,
            31,
            true,
            MovingBoundary::Clamp,
            5,
            Feb29Mode::HeatwaveRSeries,
            16 << 20,
        )
        .is_none());
    }
}
