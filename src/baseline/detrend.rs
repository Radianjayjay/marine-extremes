//! Per-pixel OLS linear and quadratic detrending with optional FWL seasonal orthogonalization.

use crate::compat::DetrendOrder;

/// Reusable per-worker buffers for `detrend_pixel_into` (eliminates per-pixel heap allocations).
#[derive(Debug, Default)]
pub struct DetrendScratch {
    pub out: Vec<f64>,
    d_cnt: Vec<usize>,
    d_m1: Vec<f64>,
    d_m2: Vec<f64>,
    d_my: Vec<f64>,
}

impl DetrendScratch {
    pub fn new(n: usize, year_len: usize) -> Self {
        Self {
            out: Vec::with_capacity(n),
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
        if fit_mask[t] != 0 && values[t].is_finite() {
            count += 1;
            sum_t += t as f64;
            sum_y += values[t];
        }
    }
    if count < 2 {
        scratch.out.clear();
        scratch.out.resize(n, f64::NAN);
        return [f64::NAN, f64::NAN, 0.0];
    }
    let nf = count as f64;
    let mean_t = sum_t / nf;
    let mean_y = sum_y / nf;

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
