//! Per-pixel OLS linear and quadratic detrending with optional FWL seasonal orthogonalization.

use crate::compat::DetrendOrder;

const SCALE_THRESHOLD: f64 = 1e150;

/// Parameters of the actual subtraction, including the normalized quadratic
/// coefficients before rounding to per-step units. Raw OLS and FWL evaluate
/// the same centered polynomial in different floating-point orders.
#[derive(Debug, Default, Clone, Copy)]
pub struct TrendCenter {
    pub n_fit: usize,
    pub t_mean: f64,
    pub scale: f64,
    pub a1: f64,
    pub a2: f64,
    pub u2_mean: f64,
    pub fit_mean: f64,
    pub raw_quadratic: bool,
}

/// Reusable per-worker buffers for `detrend_pixel_into` (eliminates per-pixel heap allocations).
#[derive(Debug, Default)]
pub struct DetrendScratch {
    pub out: Vec<f64>,
    pub center: TrendCenter,
    d_cnt: Vec<usize>,
    d_m1: Vec<f64>,
    d_m2: Vec<f64>,
    d_my: Vec<f64>,
}

impl DetrendScratch {
    pub fn new(n: usize, year_len: usize) -> Self {
        Self {
            out: Vec::with_capacity(n),
            center: TrendCenter::default(),
            d_cnt: Vec::with_capacity(year_len),
            d_m1: Vec::with_capacity(year_len),
            d_m2: Vec::with_capacity(year_len),
            d_my: Vec::with_capacity(year_len),
        }
    }

    fn reset_doy_bufs(&mut self, year_len: usize, need_m2: bool) {
        self.d_cnt.clear();
        self.d_cnt.resize(year_len, 0);
        self.d_m1.clear();
        self.d_m1.resize(year_len, 0.0);
        self.d_my.clear();
        self.d_my.resize(year_len, 0.0);
        if need_m2 {
            self.d_m2.clear();
            self.d_m2.resize(year_len, 0.0);
        }
    }
}

/// Detrend a single pixel's 1D time series into `scratch.out` without per-pixel heap allocations.
///
/// When `doys_prevalidated` is `true`, trusts that `doys` has already been verified against `1..=year_len`.
pub fn detrend_pixel_into(
    values: &[f64],
    fit_mask: &[u8],
    order: DetrendOrder,
    doys: Option<&[u16]>,
    year_len: usize,
    doys_prevalidated: bool,
    scratch: &mut DetrendScratch,
) -> [f64; 3] {
    let n = values.len();
    // Workers reuse scratch across pixels, including failed and downgraded fits.
    scratch.center = TrendCenter {
        scale: 1.0,
        ..TrendCenter::default()
    };
    let valid_doys = doys.filter(|d| {
        year_len > 0
            && d.len() == n
            && (doys_prevalidated || d.iter().all(|&v| v >= 1 && (v as usize) <= year_len))
    });
    match order {
        DetrendOrder::None => {
            scratch.out.clear();
            scratch.out.extend_from_slice(values);
            [0.0, 0.0, 0.0]
        }
        DetrendOrder::Linear => {
            detrend_linear_into(values, fit_mask, n, valid_doys, year_len, scratch)
        }
        DetrendOrder::Quadratic => {
            detrend_quadratic_into(values, fit_mask, n, valid_doys, year_len, scratch)
        }
    }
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
#[cfg(test)]
pub fn detrend_pixel(
    values: &[f64],
    fit_mask: &[u8],
    order: DetrendOrder,
    doys: Option<&[u16]>,
    year_len: usize,
) -> (Vec<f64>, [f64; 3]) {
    let mut scratch = DetrendScratch::new(values.len(), year_len);
    let coeffs = detrend_pixel_into(values, fit_mask, order, doys, year_len, false, &mut scratch);
    (scratch.out, coeffs)
}

// Keep the common fit allocation-free. Only extreme rows need a second pass.
#[cold]
fn detrend_scaled(
    values: &[f64],
    fit_mask: &[u8],
    order: DetrendOrder,
    doys: Option<&[u16]>,
    year_len: usize,
    scratch: &mut DetrendScratch,
) -> [f64; 3] {
    let y_scale = values
        .iter()
        .zip(fit_mask)
        .filter(|(v, m)| **m != 0 && v.is_finite())
        .map(|(v, _)| v.abs())
        .fold(0.0, f64::max);
    let scaled: Vec<_> = values.iter().map(|v| v / y_scale).collect();
    let coeffs = detrend_pixel_into(&scaled, fit_mask, order, doys, year_len, true, scratch)
        .map(|v| v * y_scale);
    let c = &mut scratch.center;
    if c.n_fit < 2 {
        return coeffs;
    }
    // A normalized coefficient can exceed f64 even when the per-step fit is finite.
    while (c.a1.abs().max(c.a2.abs()) * y_scale).is_infinite() {
        c.scale *= 0.5;
        c.a1 *= 0.5;
        c.a2 *= 0.25;
        c.u2_mean *= 4.0;
    }
    c.a1 *= y_scale;
    c.a2 *= y_scale;
    c.fit_mean *= y_scale;
    c.raw_quadratic &= coeffs[0].is_finite();

    for (t, (&v, out)) in values.iter().zip(&mut scratch.out).enumerate() {
        if !v.is_finite() {
            continue;
        }
        if c.a1 == 0.0 && c.a2 == 0.0 {
            *out = v;
            continue;
        }
        let u = (t as f64 - c.t_mean) / c.scale;
        let removed = |unit: f64| {
            let (a1, a2) = (c.a1 / unit, c.a2 / unit);
            if c.raw_quadratic {
                (coeffs[0] / unit + a1 * u + a2 * u * u) - c.fit_mean / unit
            } else {
                a1 * u + a2 * (u * u - c.u2_mean)
            }
        };
        *out = v - removed(1.0);
        if !out.is_finite() {
            let unit = 2.0_f64.powi(256);
            *out = (v / unit - removed(unit)) * unit;
        }
    }
    coeffs
}

/// Fit linear OLS trend on valid `fit_mask` points (optionally FWL-deseasonalized) and subtract centered slope.
fn detrend_linear_into(
    values: &[f64],
    fit_mask: &[u8],
    n: usize,
    doys: Option<&[u16]>,
    year_len: usize,
    scratch: &mut DetrendScratch,
) -> [f64; 3] {
    let mut count = 0usize;
    let mut sum_t = 0.0f64;
    let mut sum_y = 0.0f64;
    for t in 0..n {
        if fit_mask[t] == 0 {
            continue;
        }
        if values[t].abs() <= SCALE_THRESHOLD {
            count += 1;
            sum_t += t as f64;
            sum_y += values[t];
        } else if values[t].is_finite() {
            return detrend_scaled(
                values,
                fit_mask,
                DetrendOrder::Linear,
                doys,
                year_len,
                scratch,
            );
        }
    }
    scratch.center.n_fit = count;
    if count < 2 {
        scratch.center.t_mean = f64::NAN;
        scratch.center.fit_mean = f64::NAN;
        scratch.center.a1 = f64::NAN;
        scratch.out.clear();
        scratch.out.resize(n, f64::NAN);
        return [f64::NAN, f64::NAN, 0.0];
    }
    let nf = count as f64;
    let mean_t = sum_t / nf;
    let mean_y = sum_y / nf;

    scratch.center.t_mean = mean_t;
    scratch.center.fit_mean = mean_y;
    let mut s_tt = 0.0f64;
    let mut s_ty = 0.0f64;
    if let Some(d_arr) = doys.filter(|_| year_len > 0) {
        scratch.reset_doy_bufs(year_len, false);
        for t in 0..n {
            if fit_mask[t] != 0 && values[t].is_finite() {
                let d = (d_arr[t] as usize) - 1;
                scratch.d_cnt[d] += 1;
                scratch.d_m1[d] += t as f64 - mean_t;
                scratch.d_my[d] += values[t] - mean_y;
            }
        }
        for d in 0..year_len {
            if scratch.d_cnt[d] > 0 {
                let inv = 1.0 / (scratch.d_cnt[d] as f64);
                scratch.d_m1[d] *= inv;
                scratch.d_my[d] *= inv;
            }
        }
        for t in 0..n {
            if fit_mask[t] != 0 && values[t].is_finite() {
                let d = (d_arr[t] as usize) - 1;
                let rt = (t as f64 - mean_t) - scratch.d_m1[d];
                let ry = (values[t] - mean_y) - scratch.d_my[d];
                s_tt += rt * rt;
                s_ty += rt * ry;
            }
        }
        if s_tt <= 1e-18 {
            return detrend_linear_into(values, fit_mask, n, None, 0, scratch);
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
            scratch.out.clear();
            scratch.out.extend_from_slice(values);
            return [mean_y, 0.0, 0.0];
        }
    }

    let slope = s_ty / s_tt;
    scratch.center.a1 = slope;
    scratch.out.clear();
    scratch.out.resize(n, f64::NAN);
    for t in 0..n {
        let v = values[t];
        if v.is_finite() {
            // Subtract slope * (t - mean_t) so mean over fit_mask stays equal to mean_y.
            scratch.out[t] = v - slope * (t as f64 - mean_t);
        }
    }
    [mean_y, slope, 0.0]
}

/// Fit quadratic OLS trend in normalized coordinates (optionally FWL-deseasonalized, falling back to linear if rank-deficient).
fn detrend_quadratic_into(
    values: &[f64],
    fit_mask: &[u8],
    n: usize,
    doys: Option<&[u16]>,
    year_len: usize,
    scratch: &mut DetrendScratch,
) -> [f64; 3] {
    let mut count = 0usize;
    let mut sum_t = 0.0f64;
    let mut sum_y = 0.0f64;
    let mut t_min = f64::INFINITY;
    let mut t_max = f64::NEG_INFINITY;
    for t in 0..n {
        if fit_mask[t] == 0 {
            continue;
        }
        if values[t].abs() <= SCALE_THRESHOLD {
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
        } else if values[t].is_finite() {
            return detrend_scaled(
                values,
                fit_mask,
                DetrendOrder::Quadratic,
                doys,
                year_len,
                scratch,
            );
        }
    }
    if count < 3 {
        return detrend_linear_into(values, fit_mask, n, doys, year_len, scratch);
    }
    let nf = count as f64;
    let mean_t = sum_t / nf;
    let mean_y = sum_y / nf;
    let scale = ((t_max - t_min) * 0.5).max(1.0);

    if let Some(d_arr) = doys.filter(|_| year_len > 0) {
        scratch.reset_doy_bufs(year_len, true);
        let mut sum_u2 = 0.0f64;
        for t in 0..n {
            if fit_mask[t] != 0 && values[t].is_finite() {
                let d = (d_arr[t] as usize) - 1;
                let u = (t as f64 - mean_t) / scale;
                let w = u * u;
                scratch.d_cnt[d] += 1;
                scratch.d_m1[d] += u;
                scratch.d_m2[d] += w;
                scratch.d_my[d] += values[t] - mean_y;
                sum_u2 += w;
            }
        }
        for d in 0..year_len {
            if scratch.d_cnt[d] > 0 {
                let inv = 1.0 / (scratch.d_cnt[d] as f64);
                scratch.d_m1[d] *= inv;
                scratch.d_m2[d] *= inv;
                scratch.d_my[d] *= inv;
            }
        }
        let (mut suu, mut suw, mut sww, mut suy, mut swy) =
            (0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64);
        for t in 0..n {
            if fit_mask[t] != 0 && values[t].is_finite() {
                let d = (d_arr[t] as usize) - 1;
                let u = (t as f64 - mean_t) / scale;
                let ru = u - scratch.d_m1[d];
                let rw = u * u - scratch.d_m2[d];
                let ry = (values[t] - mean_y) - scratch.d_my[d];
                suu += ru * ru;
                suw += ru * rw;
                sww += rw * rw;
                suy += ru * ry;
                swy += rw * ry;
            }
        }
        if suu <= 1e-18 {
            return detrend_quadratic_into(values, fit_mask, n, None, 0, scratch);
        }
        let denom = suu * sww;
        let det = denom - suw * suw;
        if !det.is_finite() || denom <= 1e-18 || det <= 1e-12 * denom {
            return detrend_linear_into(values, fit_mask, n, doys, year_len, scratch);
        }
        let a1 = (sww * suy - suw * swy) / det;
        let a2 = (suu * swy - suw * suy) / det;
        if !(a1.is_finite() && a2.is_finite()) {
            return detrend_linear_into(values, fit_mask, n, doys, year_len, scratch);
        }
        let mean_u2 = sum_u2 / nf;
        let a0 = mean_y - a2 * mean_u2;
        scratch.center = TrendCenter {
            n_fit: count,
            t_mean: mean_t,
            scale,
            a1,
            a2,
            u2_mean: mean_u2,
            fit_mean: mean_y,
            raw_quadratic: false,
        };
        scratch.out.clear();
        scratch.out.resize(n, f64::NAN);
        for t in 0..n {
            let v = values[t];
            if v.is_finite() {
                let u = (t as f64 - mean_t) / scale;
                scratch.out[t] = v - (a1 * u + a2 * (u * u - mean_u2));
            }
        }
        return [a0, a1 / scale, a2 / (scale * scale)];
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

    let Some([a0, a1, a2]) = solve_3x3([[s0, s1, s2], [s1, s2, s3], [s2, s3, s4]], [sy0, sy1, sy2])
    else {
        return detrend_linear_into(values, fit_mask, n, None, 0, scratch);
    };

    // Mean of fitted polynomial over valid fit_mask equals sy0 / s0 by OLS normal equations.
    let trend_ref = sy0 / s0;
    scratch.center = TrendCenter {
        n_fit: count,
        t_mean: mean_t,
        scale,
        a1,
        a2,
        u2_mean: s2 / s0,
        fit_mean: trend_ref,
        raw_quadratic: true,
    };

    scratch.out.clear();
    scratch.out.resize(n, f64::NAN);
    for t in 0..n {
        let v = values[t];
        if v.is_finite() {
            let u = (t as f64 - mean_t) / scale;
            let trend_val = a0 + a1 * u + a2 * u * u;
            scratch.out[t] = v - (trend_val - trend_ref);
        }
    }
    [a0, a1 / scale, a2 / (scale * scale)]
}

/// Solve 3x3 linear system A x = b with partial pivoting.
fn solve_3x3(mut a: [[f64; 3]; 3], mut b: [f64; 3]) -> Option<[f64; 3]> {
    for col in 0..3 {
        let mut pivot_row = col;
        let mut max_val = a[col][col].abs();
        for (row, a_row) in a.iter().enumerate().skip(col + 1) {
            let v = a_row[col].abs();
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extreme_fits_match_unit_series_and_reuse_scratch_for_sst() {
        let doys = [1, 2, 3, 4].repeat(12);
        let mask = [1; 48];
        let mut sc = DetrendScratch::new(48, 4);
        for order in [DetrendOrder::Linear, DetrendOrder::Quadratic] {
            for seasonal in [Some(doys.as_slice()), None] {
                for (scale, unit) in [
                    (1e307, vec![1.0; 48]),
                    (1e308, [-1.0, 1.0].repeat(24)),
                    (
                        1e308,
                        (0..48).map(|t| (t as f64 / 48.0).powi(2) - 0.25).collect(),
                    ),
                ] {
                    let values: Vec<_> = unit.iter().map(|v| v * scale).collect();
                    let (out, coeffs) = detrend_pixel(&unit, &mask, order, seasonal, 4);
                    let fit = detrend_pixel_into(&values, &mask, order, seasonal, 4, true, &mut sc);
                    for (v, expected) in sc.out.iter().chain(&fit).zip(out.iter().chain(&coeffs)) {
                        assert!((v / scale - expected).abs() < 1e-13);
                    }
                    assert_eq!(
                        sc.center.raw_quadratic,
                        order == DetrendOrder::Quadratic && seasonal.is_none()
                    );
                    assert!(
                        sc.center.fit_mean.is_finite()
                            && sc.center.a1.is_finite()
                            && sc.center.a2.is_finite()
                    );
                }
                let sst: Vec<_> = (0..48).map(|t| 15.0 + t as f64 / 16.0).collect();
                let fit = detrend_pixel_into(&sst, &mask, order, seasonal, 4, true, &mut sc);
                let raw = order == DetrendOrder::Quadratic && seasonal.is_none();
                assert_eq!(fit[0], if raw { 16.468749999999996 } else { 16.46875 });
                assert!(sc.out.iter().all(|&v| (v - 16.46875).abs() < 2e-14));
            }
        }
    }

    #[test]
    fn zero_extreme_trend_preserves_small_values_outside_fit() {
        let mut values = [1e308; 36];
        let mut mask = [1; 36];
        values[24..].fill(1e-280);
        mask[24..].fill(0);
        for order in [DetrendOrder::Linear, DetrendOrder::Quadratic] {
            let (out, _) = detrend_pixel(&values, &mask, order, None, 0);
            assert_eq!(out, values);
        }
    }

    #[test]
    fn unrepresentable_slope_still_has_a_finite_centered_fit() {
        let mut sc = DetrendScratch::new(2, 0);
        for amp in [1e307, 1e308] {
            let fit = detrend_pixel_into(
                &[-amp, amp],
                &[1, 1],
                DetrendOrder::Quadratic,
                None,
                0,
                true,
                &mut sc,
            );
            assert_eq!(fit[1], 2.0 * amp);
            assert_eq!(sc.center.a1 * (0.5 / sc.center.scale), amp);
            assert_eq!(sc.out, [0.0, 0.0]);
        }
    }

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
    fn replay_center_matches_each_fit_with_missing_values_and_partial_period() {
        let n = 84;
        let doys: Vec<_> = (0..n).map(|t| (t % 12 + 1) as u16).collect();
        let mask: Vec<_> = (0..n).map(|t| u8::from((8..65).contains(&t))).collect();
        let values: Vec<_> = (0..n)
            .map(|t| {
                if t == 28 || (t < 37 && doys[t] > 8) {
                    f64::NAN
                } else {
                    let x = t as f64;
                    10.0 + 0.03 * x + 0.002 * x * x + f64::from(doys[t])
                }
            })
            .collect();
        let fit: Vec<_> = (8..65).filter(|&t| values[t].is_finite()).collect();
        let nf = fit.len() as f64;
        let mean_t = fit.iter().map(|&t| t as f64).sum::<f64>() / nf;
        let mean_y = fit.iter().map(|&t| values[t]).sum::<f64>() / nf;
        let mut sc = DetrendScratch::new(n, 12);
        for order in [DetrendOrder::Quadratic, DetrendOrder::Linear] {
            for seasonal in [Some(doys.as_slice()), None] {
                let [intercept, slope, quad] =
                    detrend_pixel_into(&values, &mask, order, seasonal, 12, true, &mut sc);
                let c = sc.center;
                assert_eq!(c.n_fit, fit.len());
                assert_eq!(c.t_mean, mean_t);
                assert_eq!(c.fit_mean, mean_y);
                assert_eq!(
                    c.raw_quadratic,
                    order == DetrendOrder::Quadratic && seasonal.is_none()
                );
                if order == DetrendOrder::Quadratic {
                    assert_ne!(quad, 0.0);
                    let u2_mean = fit
                        .iter()
                        .map(|&t| ((t as f64 - mean_t) / c.scale).powi(2))
                        .sum::<f64>()
                        / nf;
                    assert!((c.u2_mean - u2_mean).abs() < 1e-12);
                } else {
                    assert_eq!((c.scale, c.a2, quad), (1.0, 0.0, 0.0));
                }
                for (t, &v) in values.iter().enumerate() {
                    if v.is_nan() {
                        assert!(sc.out[t].is_nan());
                        continue;
                    }
                    let dt = t as f64 - c.t_mean;
                    let centered = intercept + slope * dt + quad * dt * dt - c.fit_mean;
                    assert!((v - sc.out[t] - centered).abs() < 1e-12);
                    let u = dt / c.scale;
                    let removed = if c.raw_quadratic {
                        (intercept + c.a1 * u + c.a2 * u * u) - c.fit_mean
                    } else {
                        c.a1 * u + c.a2 * (u * u - c.u2_mean)
                    };
                    assert_eq!((v - removed).to_bits(), sc.out[t].to_bits());
                }
            }
        }
    }

    #[test]
    fn replay_center_tracks_fallbacks_and_failed_fits() {
        let values = [1.0, 3.0, 4.0, 7.0];
        let mut sc = DetrendScratch::new(4, 4);
        for count in [4, 2, 1, 0] {
            let mask: Vec<_> = (0..4).map(|t| u8::from(t < count)).collect();
            let coeffs = detrend_pixel_into(
                &values,
                &mask,
                DetrendOrder::Quadratic,
                Some(&[1, 2, 3, 4]),
                4,
                true,
                &mut sc,
            );
            let c = sc.center;
            assert_eq!(c.n_fit, count);
            assert_eq!(c.raw_quadratic, count == 4);
            if count == 2 {
                assert_eq!((c.t_mean, c.a1, c.a2, c.scale), (0.5, 2.0, 0.0, 1.0));
                assert_eq!(coeffs, [2.0, 2.0, 0.0]);
            } else if count < 2 {
                assert!(c.t_mean.is_nan() && c.a1.is_nan() && c.fit_mean.is_nan());
                assert!(sc.out.iter().all(|x| x.is_nan()));
            }
        }
    }

    #[test]
    fn test_detrend_scratch_reuse_across_orders_and_edge_cases() {
        let n = 60;
        let doys_rep: Vec<u16> = (0..n).map(|t| ((t % 12) + 1) as u16).collect();
        let doys_unique: Vec<u16> = (1..=n as u16).collect();
        let mask_all = vec![1u8; n];
        let mut mask_one = vec![0u8; n];
        mask_one[5] = 1;

        let quad_vals: Vec<f64> = (0..n)
            .map(|t| {
                12.0 + 0.03 * (t as f64) + 2e-4 * (t as f64) * (t as f64) + 3.0 * ((t % 12) as f64)
            })
            .collect();
        let lin_vals: Vec<f64> = (0..n).map(|t| 20.0 - 0.02 * (t as f64)).collect();

        let mut scratch = DetrendScratch::new(n, 60);
        let cases: [(&[f64], &[u8], DetrendOrder, Option<&[u16]>, usize); 5] = [
            (
                &quad_vals,
                &mask_all,
                DetrendOrder::Quadratic,
                Some(&doys_rep),
                12,
            ),
            (
                &lin_vals,
                &mask_all,
                DetrendOrder::Linear,
                Some(&doys_unique),
                60,
            ),
            (
                &quad_vals,
                &mask_one,
                DetrendOrder::Quadratic,
                Some(&doys_rep),
                12,
            ),
            (&lin_vals, &mask_all, DetrendOrder::None, None, 0),
            (&quad_vals, &mask_all, DetrendOrder::Quadratic, None, 0),
        ];
        for (vals, mask, order, doys, ylen) in cases {
            let coeffs = detrend_pixel_into(vals, mask, order, doys, ylen, false, &mut scratch);
            let (ref_out, ref_coeffs) = detrend_pixel(vals, mask, order, doys, ylen);
            assert_eq!(scratch.out.len(), ref_out.len());
            for (a, b) in scratch.out.iter().zip(ref_out.iter()) {
                assert_eq!(a.to_bits(), b.to_bits());
            }
            for (a, b) in coeffs.iter().zip(ref_coeffs.iter()) {
                assert_eq!(a.to_bits(), b.to_bits());
            }
        }
    }
}
