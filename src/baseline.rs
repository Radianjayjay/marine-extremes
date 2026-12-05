//! Climatology, detrending, and moving-baseline computation engines.

use std::collections::HashMap;

use crate::compat::{CompatConfig, DetrendOrder, Feb29Mode, MovingBoundary, SmoothNanPolicy, ThresholdMethod};
use crate::quantile::{cmp_finite, quantile_sorted, quantiles_unsorted};

/// A precomputed sample reference into a 1D pixel time series.
/// Using `u32` halves cache footprint for multi-decade / multi-century moving baselines.
#[derive(Debug, Clone, Copy)]
pub enum SampleRef {
    Direct(u32),
    /// Arithmetic mean of two indices (used for synthetic Feb 29 interpolation in non-leap years).
    Avg(u32, u32),
}

/// Storage for per-DOY sample indices inside a `WindowPlan`.
#[derive(Debug, Clone)]
pub enum WindowSamples {
    /// Compact contiguous `[start, start + len)` runs for pure direct-index plans (default & `m_mhw`).
    /// Shrinks multi-window `MovingSchedule` cache footprint by ~16x so plans stay L2/L3 resident.
    DirectRuns {
        runs: Vec<Vec<(u32, u16)>>,
        expected: Vec<usize>,
    },
    /// General per-sample refs supporting synthetic Feb 29 `Avg(a, b)` (OliverMatrix / HeatwaveRSeries).
    General(Vec<Vec<SampleRef>>),
}

/// Precomputed DOY sample index plan shared across all spatial/depth pixels.
#[derive(Debug, Clone)]
pub struct WindowPlan {
    pub year_len: usize,
    pub samples: WindowSamples,
    /// If true, DOY index 59 (1-based DOY 60, Feb 29) is interpolated from DOY 58 and 60 before smoothing.
    pub interp_feb29_after: bool,
}

/// Reusable per-worker scratch buffers eliminating heap allocations inside pixel climatology loops.
#[derive(Debug, Clone)]
pub struct ClimatologyScratch {
    pub samples: Vec<f64>,
    pub raw_seas: Vec<f64>,
    pub raw_high: Vec<f64>,
    pub raw_low: Vec<f64>,
    pub n_valid: Vec<i32>,
    pub seas: Vec<f64>,
    pub thresh_high: Vec<f64>,
    pub thresh_low: Vec<f64>,
    pub smooth_pad: Vec<f64>,
}

impl ClimatologyScratch {
    pub fn new(year_len: usize) -> Self {
        Self {
            samples: Vec::with_capacity(512),
            raw_seas: vec![f64::NAN; year_len],
            raw_high: vec![f64::NAN; year_len],
            raw_low: vec![f64::NAN; year_len],
            n_valid: vec![0i32; year_len],
            seas: vec![f64::NAN; year_len],
            thresh_high: vec![f64::NAN; year_len],
            thresh_low: vec![f64::NAN; year_len],
            smooth_pad: Vec::with_capacity(year_len + 64),
        }
    }
}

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

/// Detrend a single pixel's 1D time series using OLS (linear or quadratic), ignoring NaNs.
///
/// When `doys` is `Some` and `year_len > 0`, applies Frisch-Waugh-Lovell (FWL) within-DOY
/// demeaning so the secular trend is jointly orthogonalized against an arbitrary seasonal
/// cycle (eliminating partial-year and seasonal sea-ice sampling bias), falling back to raw
/// OLS when no DOY repeats in `fit_mask`.
///
/// The fitted trend is centered around its mean over valid `fit_mask` points so that
/// the physical level (e.g., SST in deg C for freezing-point checks) is preserved while
/// secular trend is completely removed.
///
/// Returns `(detrended_series, coeffs)` where `coeffs = [c0, c1_per_step, c2_per_step2]`
/// in centered-step units (`dt = t - t_ref`).
pub fn detrend_pixel(
    values: &[f64],
    fit_mask: &[u8],
    order: DetrendOrder,
    doys: Option<&[u16]>,
    year_len: usize,
) -> (Vec<f64>, [f64; 3]) {
    let n = values.len();
    let valid_doys = doys.filter(|d| {
        year_len > 0 && d.len() == n && d.iter().all(|&v| v >= 1 && (v as usize) <= year_len)
    });
    match order {
        DetrendOrder::None => (values.to_vec(), [0.0, 0.0, 0.0]),
        DetrendOrder::Linear => detrend_linear(values, fit_mask, n, valid_doys, year_len),
        DetrendOrder::Quadratic => detrend_quadratic(values, fit_mask, n, valid_doys, year_len),
    }
}

/// Fit linear OLS trend on valid `fit_mask` points (optionally FWL-deseasonalized) and subtract centered slope.
fn detrend_linear(
    values: &[f64],
    fit_mask: &[u8],
    n: usize,
    doys: Option<&[u16]>,
    year_len: usize,
) -> (Vec<f64>, [f64; 3]) {
    let mut count = 0usize;
    let mut sum_t = 0.0f64;
    let mut sum_y = 0.0f64;
    for t in 0..n {
        if fit_mask[t] != 0 && values[t].is_finite() {
            count += 1;
            sum_t += t as f64;
            sum_y += values[t];
        }
    }
    if count < 2 {
        return (vec![f64::NAN; n], [f64::NAN, f64::NAN, 0.0]);
    }
    let nf = count as f64;
    let mean_t = sum_t / nf;
    let mean_y = sum_y / nf;

    let mut s_tt = 0.0f64;
    let mut s_ty = 0.0f64;
    if let Some(d_arr) = doys.filter(|_| year_len > 0) {
        let mut d_cnt = vec![0usize; year_len];
        let mut d_mt = vec![0.0f64; year_len];
        let mut d_my = vec![0.0f64; year_len];
        for t in 0..n {
            if fit_mask[t] != 0 && values[t].is_finite() {
                let d = (d_arr[t] as usize) - 1;
                d_cnt[d] += 1;
                d_mt[d] += t as f64 - mean_t;
                d_my[d] += values[t] - mean_y;
            }
        }
        for d in 0..year_len {
            if d_cnt[d] > 0 {
                let inv = 1.0 / (d_cnt[d] as f64);
                d_mt[d] *= inv;
                d_my[d] *= inv;
            }
        }
        for t in 0..n {
            if fit_mask[t] != 0 && values[t].is_finite() {
                let d = (d_arr[t] as usize) - 1;
                let rt = (t as f64 - mean_t) - d_mt[d];
                let ry = (values[t] - mean_y) - d_my[d];
                s_tt += rt * rt;
                s_ty += rt * ry;
            }
        }
        if s_tt <= 1e-18 {
            return detrend_linear(values, fit_mask, n, None, 0);
        }
    } else {
        for t in 0..n {
            if fit_mask[t] != 0 && values[t].is_finite() {
                let dt = t as f64 - mean_t;
                let dy = values[t] - mean_y;
                s_tt += dt * dt;
                s_ty += dt * dy;
            }
        }
        if s_tt <= 1e-18 {
            return (values.to_vec(), [mean_y, 0.0, 0.0]);
        }
    }

    let slope = s_ty / s_tt;
    let mut out = vec![f64::NAN; n];
    for t in 0..n {
        let v = values[t];
        if v.is_finite() {
            // Subtract slope * (t - mean_t) so mean over fit_mask stays equal to mean_y.
            out[t] = v - slope * (t as f64 - mean_t);
        }
    }
    (out, [mean_y, slope, 0.0])
}

/// Fit quadratic OLS trend in normalized coordinates (optionally FWL-deseasonalized, falling back to linear if rank-deficient).
fn detrend_quadratic(
    values: &[f64],
    fit_mask: &[u8],
    n: usize,
    doys: Option<&[u16]>,
    year_len: usize,
) -> (Vec<f64>, [f64; 3]) {
    let mut count = 0usize;
    let mut sum_t = 0.0f64;
    let mut sum_y = 0.0f64;
    let mut t_min = f64::INFINITY;
    let mut t_max = f64::NEG_INFINITY;
    for t in 0..n {
        if fit_mask[t] != 0 && values[t].is_finite() {
            let tf = t as f64;
            count += 1;
            sum_t += tf;
            sum_y += values[t];
            if tf < t_min {
                t_min = tf;
            }
            if tf > t_max {
                t_max = tf;
            }
        }
    }
    if count < 3 {
        return detrend_linear(values, fit_mask, n, doys, year_len);
    }
    let nf = count as f64;
    let mean_t = sum_t / nf;
    let mean_y = sum_y / nf;
    let scale = ((t_max - t_min) * 0.5).max(1.0);

    if let Some(d_arr) = doys.filter(|_| year_len > 0) {
        let mut d_cnt = vec![0usize; year_len];
        let mut d_mu = vec![0.0f64; year_len];
        let mut d_mw = vec![0.0f64; year_len];
        let mut d_my = vec![0.0f64; year_len];
        let mut sum_u2 = 0.0f64;
        for t in 0..n {
            if fit_mask[t] != 0 && values[t].is_finite() {
                let d = (d_arr[t] as usize) - 1;
                let u = (t as f64 - mean_t) / scale;
                let w = u * u;
                d_cnt[d] += 1;
                d_mu[d] += u;
                d_mw[d] += w;
                d_my[d] += values[t] - mean_y;
                sum_u2 += w;
            }
        }
        for d in 0..year_len {
            if d_cnt[d] > 0 {
                let inv = 1.0 / (d_cnt[d] as f64);
                d_mu[d] *= inv;
                d_mw[d] *= inv;
                d_my[d] *= inv;
            }
        }
        let (mut suu, mut suw, mut sww, mut suy, mut swy) = (0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64);
        for t in 0..n {
            if fit_mask[t] != 0 && values[t].is_finite() {
                let d = (d_arr[t] as usize) - 1;
                let u = (t as f64 - mean_t) / scale;
                let ru = u - d_mu[d];
                let rw = u * u - d_mw[d];
                let ry = (values[t] - mean_y) - d_my[d];
                suu += ru * ru;
                suw += ru * rw;
                sww += rw * rw;
                suy += ru * ry;
                swy += rw * ry;
            }
        }
        if suu <= 1e-18 {
            return detrend_quadratic(values, fit_mask, n, None, 0);
        }
        let denom = suu * sww;
        let det = denom - suw * suw;
        if !det.is_finite() || denom <= 1e-18 || det <= 1e-12 * denom {
            return detrend_linear(values, fit_mask, n, doys, year_len);
        }
        let a1 = (sww * suy - suw * swy) / det;
        let a2 = (suu * swy - suw * suy) / det;
        if !(a1.is_finite() && a2.is_finite()) {
            return detrend_linear(values, fit_mask, n, doys, year_len);
        }
        let mean_u2 = sum_u2 / nf;
        let a0 = mean_y - a2 * mean_u2;
        let mut out = vec![f64::NAN; n];
        for t in 0..n {
            let v = values[t];
            if v.is_finite() {
                let u = (t as f64 - mean_t) / scale;
                out[t] = v - (a1 * u + a2 * (u * u - mean_u2));
            }
        }
        return (out, [a0, a1 / scale, a2 / (scale * scale)]);
    }

    // Build normalized 3x3 normal equations for u = (t - mean_t) / scale:
    // y ~ a0 + a1*u + a2*u^2
    let mut s0 = 0.0f64;
    let mut s1 = 0.0f64;
    let mut s2 = 0.0f64;
    let mut s3 = 0.0f64;
    let mut s4 = 0.0f64;
    let mut sy0 = 0.0f64;
    let mut sy1 = 0.0f64;
    let mut sy2 = 0.0f64;

    for t in 0..n {
        if fit_mask[t] != 0 && values[t].is_finite() {
            let u = (t as f64 - mean_t) / scale;
            let u2 = u * u;
            let y = values[t];
            s0 += 1.0;
            s1 += u;
            s2 += u2;
            s3 += u2 * u;
            s4 += u2 * u2;
            sy0 += y;
            sy1 += u * y;
            sy2 += u2 * y;
        }
    }

    let Some([a0, a1, a2]) = solve_3x3(
        [[s0, s1, s2], [s1, s2, s3], [s2, s3, s4]],
        [sy0, sy1, sy2],
    ) else {
        return detrend_linear(values, fit_mask, n, None, 0);
    };

    // Mean of fitted polynomial over valid fit_mask equals sy0 / s0 by OLS normal equations.
    let trend_ref = sy0 / s0;

    let mut out = vec![f64::NAN; n];
    for t in 0..n {
        let v = values[t];
        if v.is_finite() {
            let u = (t as f64 - mean_t) / scale;
            let trend_val = a0 + a1 * u + a2 * u * u;
            out[t] = v - (trend_val - trend_ref);
        }
    }
    (out, [a0, a1 / scale, a2 / (scale * scale)])
}

/// Solve 3x3 linear system A x = b with partial pivoting.
fn solve_3x3(mut a: [[f64; 3]; 3], mut b: [f64; 3]) -> Option<[f64; 3]> {
    for col in 0..3 {
        let mut pivot_row = col;
        let mut max_val = a[col][col].abs();
        for row in (col + 1)..3 {
            let v = a[row][col].abs();
            if v > max_val {
                max_val = v;
                pivot_row = row;
            }
        }
        if max_val < 1e-18 || !max_val.is_finite() {
            return None;
        }
        if pivot_row != col {
            a.swap(col, pivot_row);
            b.swap(col, pivot_row);
        }
        let piv = a[col][col];
        for row in (col + 1)..3 {
            let factor = a[row][col] / piv;
            for k in col..3 {
                a[row][k] -= factor * a[col][k];
            }
            b[row] -= factor * b[col];
        }
    }
    let mut x = [0.0f64; 3];
    for i in (0..3).rev() {
        let mut sum = b[i];
        for j in (i + 1)..3 {
            sum -= a[i][j] * x[j];
        }
        x[i] = sum / a[i][i];
        if !x[i].is_finite() {
            return None;
        }
    }
    Some(x)
}

/// Build a reusable `WindowPlan` once from calendar arrays before parallel pixel processing.
///
/// - `clim_years`: year integer for each climatology time step
/// - `clim_doys`: 1-based DOY (`1..=year_len`). In 366-day leap-aligned Gregorian calendars,
///   non-leap years skip DOY 60 (Feb 28 = 59, Mar 1 = 61) and leap years have Feb 29 = 60.
/// - `clim_in_period`: 1 if step belongs to the nominal climatology period, 0 if buffer-only.
pub fn build_window_plan(
    clim_years: &[i32],
    clim_doys: &[u16],
    clim_in_period: &[u8],
    year_len: usize,
    window_half_width: usize,
    feb29_mode: Feb29Mode,
) -> WindowPlan {
    let n = clim_doys.len();
    let effective_mode = if year_len != 366 {
        Feb29Mode::WindowDirect
    } else {
        feb29_mode
    };

    match effective_mode {
        Feb29Mode::Interp5961 | Feb29Mode::WindowDirect => {
            let interp_feb29_after = effective_mode == Feb29Mode::Interp5961;
            let mut runs = vec![Vec::new(); year_len];
            let mut expected = vec![0usize; year_len];
            let mut included = vec![false; n];

            for d_zero in 0..year_len {
                let d_one = (d_zero + 1) as u16;
                if interp_feb29_after && d_one == 60 {
                    continue;
                }
                included.fill(false);
                let mut any_match = false;
                for t in 0..n {
                    if clim_in_period[t] != 0 && clim_doys[t] == d_one {
                        any_match = true;
                        let lo = t.saturating_sub(window_half_width);
                        let hi = t.saturating_add(window_half_width).min(n.saturating_sub(1));
                        for k in lo..=hi {
                            included[k] = true;
                        }
                    }
                }
                if any_match {
                    let mut list: Vec<(u32, u16)> = Vec::new();
                    let mut total = 0usize;
                    let mut k = 0usize;
                    while k < n {
                        if included[k] {
                            let start = k;
                            while k < n && included[k] {
                                k += 1;
                            }
                            let mut cur = start;
                            let mut rem = k - start;
                            total += rem;
                            while rem > 0 {
                                let chunk = rem.min(u16::MAX as usize);
                                list.push((cur as u32, chunk as u16));
                                cur += chunk;
                                rem -= chunk;
                            }
                        } else {
                            k += 1;
                        }
                    }
                    runs[d_zero] = list;
                    expected[d_zero] = total;
                }
            }
            WindowPlan {
                year_len,
                samples: WindowSamples::DirectRuns { runs, expected },
                interp_feb29_after,
            }
        }
        Feb29Mode::OliverMatrix => {
            // Replicates ecjoliver/marineHeatWaves:
            // Build (n_years, 366) grid over clim_in_period years, fill non-leap Feb 29 as
            // 0.5*(Feb 28 + Mar 1), wrap +/- W circularly over 0..366 per year, and interpolate
            // DOY 60 from DOY 59 & 61 after computing raw clim/thresh.
            let mut year_map: HashMap<i32, usize> = HashMap::new();
            let mut years_order: Vec<i32> = Vec::new();
            for t in 0..n {
                if clim_in_period[t] != 0 {
                    let y = clim_years[t];
                    if !year_map.contains_key(&y) {
                        year_map.insert(y, years_order.len());
                        years_order.push(y);
                    }
                }
            }
            let ny = years_order.len();
            let mut grid: Vec<Vec<Option<SampleRef>>> = vec![vec![None; 366]; ny];
            for t in 0..n {
                if clim_in_period[t] != 0 {
                    let yi = year_map[&clim_years[t]];
                    let d_zero = (clim_doys[t] as usize).saturating_sub(1);
                    if d_zero < 366 {
                        grid[yi][d_zero] = Some(SampleRef::Direct(t as u32));
                    }
                }
            }
            // Fill non-leap Feb 29 (index 59) as average of Feb 28 (58) and Mar 1 (60)
            for row in grid.iter_mut() {
                if row[59].is_none() {
                    if let (Some(SampleRef::Direct(a)), Some(SampleRef::Direct(b))) =
                        (row[58], row[60])
                    {
                        row[59] = Some(SampleRef::Avg(a, b));
                    }
                }
            }
            let mut doy_samples = vec![Vec::new(); 366];
            let w = window_half_width as isize;
            for d_zero in 0..366 {
                if d_zero == 59 {
                    continue;
                }
                let mut list = Vec::with_capacity(ny * (2 * window_half_width + 1));
                for yi in 0..ny {
                    for off in -w..=w {
                        let idx = (d_zero as isize + off).rem_euclid(366) as usize;
                        if let Some(sref) = grid[yi][idx] {
                            list.push(sref);
                        }
                    }
                }
                doy_samples[d_zero] = list;
            }
            WindowPlan {
                year_len: 366,
                samples: WindowSamples::General(doy_samples),
                interp_feb29_after: true,
            }
        }
        Feb29Mode::HeatwaveRSeries => {
            // Replicates heatwaveR::ts2clm:
            // Expand continuous time series so non-leap years have synthetic Feb 29 = 0.5*(Feb28+Mar1),
            // then slide a non-wrapping +/- W window along the expanded series (clamped at ends),
            // and interpolate DOY 60 from 59 & 61.
            let mut expanded_refs: Vec<SampleRef> = Vec::with_capacity(n + n / 365 + 2);
            let mut expanded_doys: Vec<u16> = Vec::with_capacity(n + n / 365 + 2);
            let mut expanded_in_period: Vec<u8> = Vec::with_capacity(n + n / 365 + 2);

            for t in 0..n {
                expanded_refs.push(SampleRef::Direct(t as u32));
                expanded_doys.push(clim_doys[t]);
                expanded_in_period.push(clim_in_period[t]);

                // If this step is Feb 28 (DOY 59) and the next step is Mar 1 (DOY 61) of the SAME year,
                // insert synthetic Feb 29 (DOY 60).
                if clim_doys[t] == 59
                    && t + 1 < n
                    && clim_doys[t + 1] == 61
                    && clim_years[t] == clim_years[t + 1]
                {
                    expanded_refs.push(SampleRef::Avg(t as u32, (t + 1) as u32));
                    expanded_doys.push(60);
                    expanded_in_period.push(clim_in_period[t] & clim_in_period[t + 1]);
                }
            }

            let m = expanded_refs.len();
            let mut doy_samples = vec![Vec::new(); 366];
            let mut included = vec![false; m];

            for d_zero in 0..366 {
                let d_one = (d_zero + 1) as u16;
                if d_one == 60 {
                    continue;
                }
                included.fill(false);
                let mut any_match = false;
                for pos in 0..m {
                    if expanded_in_period[pos] != 0 && expanded_doys[pos] == d_one {
                        any_match = true;
                        let lo = pos.saturating_sub(window_half_width);
                        let hi = pos.saturating_add(window_half_width).min(m.saturating_sub(1));
                        for idx in lo..=hi {
                            included[idx] = true;
                        }
                    }
                }
                if any_match {
                    let mut list = Vec::new();
                    for (k, &inc) in included.iter().enumerate() {
                        if inc {
                            list.push(expanded_refs[k]);
                        }
                    }
                    doy_samples[d_zero] = list;
                }
            }
            WindowPlan {
                year_len: 366,
                samples: WindowSamples::General(doy_samples),
                interp_feb29_after: true,
            }
        }
    }
}

/// Build deduplicated moving-baseline schedule for customizable moving windows
/// (e.g., centered 11-year, centered 31-year, or trailing 30-year).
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

    let half_left = if center { (eff_win - 1) / 2 } else { eff_win - 1 };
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

fn expand_runs(runs: &[(u32, u16)], out: &mut Vec<u32>) {
    out.clear();
    for &(start, len) in runs {
        let s = start;
        let e = s + len as u32;
        out.extend(s..e);
    }
}

fn push_compressed_runs(indices: &[u32], pool: &mut Vec<(u32, u16)>) -> Option<(u32, u16)> {
    let start_len = pool.len();
    let off = u32::try_from(start_len).ok()?;
    let mut i = 0usize;
    let n = indices.len();
    while i < n {
        let start = indices[i];
        let mut cur = start;
        i += 1;
        while i < n && indices[i] == cur + 1 {
            cur = indices[i];
            i += 1;
        }
        let mut s = start;
        let mut rem = (cur - start + 1) as usize;
        while rem > 0 {
            let chunk = rem.min(u16::MAX as usize);
            pool.push((s, chunk as u16));
            s += chunk as u32;
            rem -= chunk;
        }
    }
    let count = pool.len() - start_len;
    let len = match u16::try_from(count) {
        Ok(v) if pool.len() <= u32::MAX as usize => v,
        _ => {
            pool.truncate(start_len);
            return None;
        }
    };
    Some((off, len))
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
    let (mut prev_idx, mut cur_idx, mut rem_idx, mut add_idx) =
        (Vec::<u32>::new(), Vec::<u32>::new(), Vec::<u32>::new(), Vec::<u32>::new());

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
            let WindowSamples::DirectRuns { runs: prev_runs, .. } = &plans[w - 1].samples else {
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
                    Some(rem) => push_compressed_runs(&add_idx, &mut runs_pool).map(|add| (rem, add)),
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
        for w in 0..n_win {
            compute_pixel_climatology_into(
                clim_values,
                &sched.plans[w],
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
                mov_sc.raw_high[slot] = quantile_sorted(&mov_sc.sorted, param_high, compat.quantile_method);
            }
            if need_low {
                mov_sc.raw_low[slot] = quantile_sorted(&mov_sc.sorted, param_low, compat.quantile_method);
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
        clim_sc.raw_seas.copy_from_slice(&mov_sc.raw_seas[sl.clone()]);
        if need_high {
            clim_sc.raw_high.copy_from_slice(&mov_sc.raw_high[sl.clone()]);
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
            WindowSamples::General(doy_samples) => {
                let refs = &doy_samples[d];
                let exp = refs.len();
                if exp == 0 {
                    continue;
                }
                for &sref in refs {
                    let val = match sref {
                        SampleRef::Direct(i) => clim_values[i as usize],
                        SampleRef::Avg(a, b) => {
                            let va = clim_values[a as usize];
                            let vb = clim_values[b as usize];
                            if va.is_finite() && vb.is_finite() {
                                0.5 * (va + vb)
                            } else if va.is_finite() {
                                va
                            } else if vb.is_finite() {
                                vb
                            } else {
                                f64::NAN
                            }
                        }
                    };
                    if val.is_finite() {
                        sc.samples.push(val);
                        sum += val;
                    }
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

        let mean = sum / (valid as f64);
        sc.raw_seas[d] = mean;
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
                        let sum_sq: f64 = sc.samples.iter().map(|&v| { let dv = v - mean; dv * dv }).sum();
                        let sd = (sum_sq / ((valid - compat.var_ddof) as f64)).sqrt();
                        if need_high {
                            sc.raw_high[d] = mean + param_high * sd;
                        }
                        if need_low {
                            sc.raw_low[d] = mean - param_low * sd;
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

/// Mean of two optional finite values (omits a single NaN; matches MATLAB nanmean).
#[inline]
fn mean_pair_omitnan(a: f64, b: f64) -> f64 {
    match (a.is_finite(), b.is_finite()) {
        (true, true) => 0.5 * (a + b),
        (true, false) => a,
        (false, true) => b,
        (false, false) => f64::NAN,
    }
}

/// Circular moving average smoothing across a periodic DOY array into a reusable output buffer.
/// Pre-pads wrapped ends once so the inner window sum runs over contiguous slices without `rem_euclid`.
pub fn circular_smooth_into(
    arr: &[f64],
    width: usize,
    policy: SmoothNanPolicy,
    pad_buf: &mut Vec<f64>,
    out: &mut Vec<f64>,
) {
    let l = arr.len();
    out.resize(l, f64::NAN);
    if width <= 1 || l <= 1 {
        out.copy_from_slice(arr);
        return;
    }
    let half_left = (width / 2) as isize;
    let li = l as isize;
    let pad_len = l + width - 1;
    pad_buf.clear();
    pad_buf.reserve(pad_len);
    for k in 0..pad_len {
        let idx = (k as isize - half_left).rem_euclid(li) as usize;
        pad_buf.push(arr[idx]);
    }

    for i in 0..l {
        let mut base = 0.0f64;
        let mut sum = 0.0f64;
        let mut count = 0usize;
        let mut has_nan = false;
        for &v in &pad_buf[i..i + width] {
            if v.is_finite() {
                if count == 0 {
                    base = v;
                }
                sum += v - base;
                count += 1;
            } else {
                has_nan = true;
            }
        }
        out[i] = match policy {
            SmoothNanPolicy::OmitNan => {
                if count > 0 {
                    base + sum / (count as f64)
                } else {
                    f64::NAN
                }
            }
            SmoothNanPolicy::PropagateNan => {
                if !has_nan && count > 0 {
                    base + sum / (count as f64)
                } else {
                    f64::NAN
                }
            }
        };
    }
}

/// Circular moving average smoothing across a periodic DOY array.
#[cfg(test)]
pub fn circular_smooth(arr: &[f64], width: usize, policy: SmoothNanPolicy) -> Vec<f64> {
    let mut pad_buf = Vec::new();
    let mut out = Vec::new();
    circular_smooth_into(arr, width, policy, &mut pad_buf, &mut out);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_linear_detrend_removes_slope_and_preserves_mean() {
        let n = 1000;
        let vals: Vec<f64> = (0..n).map(|t| 15.0 + 0.01 * t as f64).collect();
        let mask = vec![1u8; n];
        let (det, coeffs) = detrend_pixel(&vals, &mask, DetrendOrder::Linear, None, 0);
        let orig_mean = vals.iter().sum::<f64>() / n as f64;
        assert!((coeffs[1] - 0.01).abs() < 1e-12);
        for &v in &det {
            assert!((v - orig_mean).abs() < 1e-10);
        }
    }

    #[test]
    fn test_quadratic_detrend_removes_curve() {
        let n = 500;
        let vals: Vec<f64> = (0..n)
            .map(|t| {
                let x = t as f64;
                10.0 + 0.02 * x + 1e-4 * x * x
            })
            .collect();
        let mask = vec![1u8; n];
        let (det, _coeffs) = detrend_pixel(&vals, &mask, DetrendOrder::Quadratic, None, 0);
        let orig_mean = vals.iter().sum::<f64>() / n as f64;
        for &v in &det {
            assert!((v - orig_mean).abs() < 1e-9);
        }
    }

    #[test]
    fn test_fwl_deseasonalized_detrend_unbiased_on_partial_years_and_seasonal_mask() {
        // 5.5 years of 12-month cycle with strong 10 C seasonality + true slope 0.05/step;
        // also mask out winter months in early years to mimic Arctic sea-ice retreat.
        let n = 66;
        let doys: Vec<u16> = (0..n).map(|t| ((t % 12) + 1) as u16).collect();
        let mut vals: Vec<f64> = (0..n)
            .map(|t| {
                let phase = 2.0 * std::f64::consts::PI * ((t % 12) as f64) / 12.0;
                10.0 + 10.0 * phase.sin() + 0.05 * (t as f64)
            })
            .collect();
        for t in 0..36 {
            if doys[t] >= 9 {
                vals[t] = f64::NAN;
            }
        }
        let mask = vec![1u8; n];
        let (_det_fwl, c_fwl) = detrend_pixel(&vals, &mask, DetrendOrder::Linear, Some(&doys), 12);
        let (_det_raw, c_raw) = detrend_pixel(&vals, &mask, DetrendOrder::Linear, None, 0);
        assert!((c_fwl[1] - 0.05).abs() < 1e-12);
        assert!((c_raw[1] - 0.05).abs() > 0.05);
    }

    #[test]
    fn test_circular_smooth_constant() {
        let arr = vec![20.0; 366];
        let sm = circular_smooth(&arr, 31, SmoothNanPolicy::OmitNan);
        for v in sm {
            assert!((v - 20.0).abs() < 1e-12);
        }
    }

    #[test]
    fn test_moving_incremental_bit_exact_with_independent_windows() {
        use crate::quantile::QuantileMethod;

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
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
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
                    &years, &doys, &years, 366, 5, true, boundary, 5, compat.feb29_mode,
                );
                assert!(sched.deltas.is_some());
                let mut ref_sc = ClimatologyScratch::new(366);
                let mut inc_sc = ClimatologyScratch::new(366);
                let mut mov_sc = MovingScratch::default();

                compute_moving_pixel_climatologies(
                    &vals, &sched, 0.90, 0.10, ThresholdMethod::Percentile, 31, 0.1, 10, &compat,
                    &mut inc_sc, &mut mov_sc,
                    |w, got| {
                        compute_pixel_climatology_into(
                            &vals, &sched.plans[w], 0.90, 0.10, ThresholdMethod::Percentile, 31, 0.1, 10,
                            &compat, &mut ref_sc,
                        );
                        for d in 0..366 {
                            assert_eq!(got.seas[d].to_bits(), ref_sc.seas[d].to_bits(), "seas mismatch w={w} d={d}");
                            assert_eq!(got.thresh_high[d].to_bits(), ref_sc.thresh_high[d].to_bits(), "hi mismatch w={w} d={d}");
                            assert_eq!(got.thresh_low[d].to_bits(), ref_sc.thresh_low[d].to_bits(), "lo mismatch w={w} d={d}");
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
        let gapped_det_years: Vec<i32> = years.iter().copied().filter(|&y| y <= 2003 || y >= 2011).collect();
        for (f29, snp, p_hi, p_lo, sm) in [
            (Feb29Mode::WindowDirect, SmoothNanPolicy::PropagateNan, 0.90, f64::NAN, 11),
            (Feb29Mode::Interp5961, SmoothNanPolicy::OmitNan, f64::NAN, 0.10, 31),
        ] {
            let compat = CompatConfig {
                quantile_method: QuantileMethod::Type7,
                strict_inequality: true,
                feb29_mode: f29,
                smooth_nan_policy: snp,
                var_ddof: 1,
            };
            let sched = build_moving_schedule(&years, &doys, &gapped_det_years, 366, 3, true, MovingBoundary::Clamp, 5, f29);
            let mut ref_sc = ClimatologyScratch::new(366);
            let mut inc_sc = ClimatologyScratch::new(366);
            let mut mov_sc = MovingScratch::default();
            compute_moving_pixel_climatologies(
                &vals, &sched, p_hi, p_lo, ThresholdMethod::Percentile, sm, 0.1, 0, &compat,
                &mut inc_sc, &mut mov_sc,
                |w, got| {
                    compute_pixel_climatology_into(
                        &vals, &sched.plans[w], p_hi, p_lo, ThresholdMethod::Percentile, sm, 0.1, 0, &compat, &mut ref_sc,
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
        let m_years: Vec<i32> = (2000..2012).flat_map(|y| std::iter::repeat(y).take(12)).collect();
        let m_doys: Vec<u16> = (0..12).flat_map(|_| 1u16..=12).collect();
        let m_vals: Vec<f64> = (0..m_years.len()).map(|i| if i % 9 == 0 { f64::NAN } else { 10.0 + (i % 17) as f64 }).collect();
        let m_compat = CompatConfig {
            quantile_method: QuantileMethod::Type7,
            strict_inequality: true,
            feb29_mode: Feb29Mode::WindowDirect,
            smooth_nan_policy: SmoothNanPolicy::OmitNan,
            var_ddof: 1,
        };
        let m_sched = build_moving_schedule(&m_years, &m_doys, &m_years, 12, 5, true, MovingBoundary::Clamp, 0, Feb29Mode::WindowDirect);
        let mut ref_m = ClimatologyScratch::new(12);
        let mut inc_m = ClimatologyScratch::new(12);
        let mut mov_m = MovingScratch::default();
        compute_moving_pixel_climatologies(
            &m_vals, &m_sched, 0.90, 0.10, ThresholdMethod::Percentile, 1, 0.0, 0, &m_compat,
            &mut inc_m, &mut mov_m,
            |w, got| {
                compute_pixel_climatology_into(
                    &m_vals, &m_sched.plans[w], 0.90, 0.10, ThresholdMethod::Percentile, 1, 0.0, 0, &m_compat, &mut ref_m,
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
