//! Quantile computation supporting both R/NumPy Type-7 and MATLAB Type-5 (Hazen) definitions.

use std::cmp::Ordering;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QuantileMethod {
    /// Hyndman & Fan Type 7 (linear interpolation on (i)/(n-1)): NumPy default, R default, heatwaveR, marineHeatWaves, m_mhw 'python'.
    Type7,
    /// Hyndman & Fan Type 5 (Hazen, linear interpolation on (i+0.5)/n): MATLAB quantile(), m_mhw default 'matlab'.
    Type5,
}

/// Fast comparator for NaN-free finite f64 slices (compiles to a single FP compare).
#[inline]
pub fn cmp_finite(a: &f64, b: &f64) -> Ordering {
    a.partial_cmp(b).unwrap_or(Ordering::Equal)
}

/// Interpolate finite endpoints without overflowing when their difference is infinite.
#[inline]
pub(crate) fn lerp_finite(a: f64, b: f64, frac: f64) -> f64 {
    if frac <= 0.0 {
        return a;
    }
    if frac >= 1.0 {
        return b;
    }
    let diff = b - a;
    if diff.is_finite() {
        let out = a + frac * diff;
        if out.is_finite() {
            return out;
        }
    }
    (1.0 - frac) * a + frac * b
}

/// Compute `(lo, hi, frac)` interpolation indices for quantile `q` on a sorted slice of length `n >= 2`.
#[inline]
fn quantile_indices(n: usize, q: f64, method: QuantileMethod) -> (usize, usize, f64) {
    let q = q.clamp(0.0, 1.0);
    match method {
        // R/NumPy default: linear interpolation at index q * (n - 1).
        QuantileMethod::Type7 => {
            let pos = (n - 1) as f64 * q;
            let lo = pos.floor() as usize;
            let hi = (lo + 1).min(n - 1);
            let frac = pos - lo as f64;
            (lo, hi, frac)
        }
        // MATLAB Hazen rule: piecewise-linear on midpoint grid (i + 0.5) / n.
        QuantileMethod::Type5 => {
            let nf = n as f64;
            let p_min = 0.5 / nf;
            let p_max = (nf - 0.5) / nf;
            if q <= p_min {
                return (0, 0, 0.0);
            }
            if q >= p_max {
                return (n - 1, n - 1, 0.0);
            }
            let pos = (q * nf - 0.5).clamp(0.0, (n - 1) as f64);
            let lo = pos.floor() as usize;
            let hi = (lo + 1).min(n - 1);
            let frac = pos - lo as f64;
            (lo, hi, frac)
        }
    }
}

/// Compute quantile `q` in [0, 1] from a **sorted** slice of finite f64 values.
#[inline]
pub fn quantile_sorted(sorted: &[f64], q: f64, method: QuantileMethod) -> f64 {
    let n = sorted.len();
    if n == 0 || !q.is_finite() {
        return f64::NAN;
    }
    if n == 1 {
        return sorted[0];
    }
    let (lo, hi, frac) = quantile_indices(n, q, method);
    lerp_finite(sorted[lo], sorted[hi], frac)
}

/// Compute one or two quantiles in linear time, with a bounded small-sample sort for two tails.
///
/// Produces bit-for-bit identical results to `sort_finite` followed by `quantile_sorted`.
#[inline]
pub fn quantiles_unsorted(
    buf: &mut [f64],
    q_high: Option<f64>,
    q_low: Option<f64>,
    method: QuantileMethod,
) -> (f64, f64) {
    let n = buf.len();
    let qh = q_high.filter(|q| q.is_finite());
    let ql = q_low.filter(|q| q.is_finite());
    if n == 0 || (qh.is_none() && ql.is_none()) {
        return (f64::NAN, f64::NAN);
    }
    if n == 1 {
        let v = buf[0];
        return (
            if qh.is_some() { v } else { f64::NAN },
            if ql.is_some() { v } else { f64::NAN },
        );
    }

    #[inline]
    fn min_f64(slice: &[f64]) -> f64 {
        let mut best = slice[0];
        for &v in &slice[1..] {
            if v < best {
                best = v;
            }
        }
        best
    }

    match (qh, ql) {
        (Some(q_h), None) => {
            let (lo, hi, frac) = quantile_indices(n, q_h, method);
            let (_, &mut vlo, right) = buf.select_nth_unstable_by(lo, cmp_finite);
            let vhi = if hi > lo { min_f64(right) } else { vlo };
            (lerp_finite(vlo, vhi, frac), f64::NAN)
        }
        (None, Some(q_l)) => {
            let (lo, hi, frac) = quantile_indices(n, q_l, method);
            let (_, &mut vlo, right) = buf.select_nth_unstable_by(lo, cmp_finite);
            let vhi = if hi > lo { min_f64(right) } else { vlo };
            (f64::NAN, lerp_finite(vlo, vhi, frac))
        }
        (Some(q_h), Some(q_l)) => {
            // A three-year window with the default ±5 days has at most 33 samples.
            // For two tails at this size, one short sort beats two rank selections.
            if n <= 33 {
                buf.sort_unstable_by(cmp_finite);
                return (
                    quantile_sorted(buf, q_h, method),
                    quantile_sorted(buf, q_l, method),
                );
            }
            let ih = quantile_indices(n, q_h, method);
            let il = quantile_indices(n, q_l, method);
            let swap = il.0 < ih.0;
            let ((lo_a, hi_a, frac_a), (lo_b, hi_b, frac_b)) =
                if swap { (il, ih) } else { (ih, il) };

            let (_, &mut va_lo, right_a) = buf.select_nth_unstable_by(lo_a, cmp_finite);
            let va_hi = if hi_a > lo_a { min_f64(right_a) } else { va_lo };
            let val_a = lerp_finite(va_lo, va_hi, frac_a);

            let val_b = if lo_b == lo_a {
                let vb_hi = if hi_b > lo_b {
                    if hi_a > lo_a {
                        va_hi
                    } else {
                        min_f64(right_a)
                    }
                } else {
                    va_lo
                };
                lerp_finite(va_lo, vb_hi, frac_b)
            } else {
                let rel = lo_b - (lo_a + 1);
                let (_, &mut vb_lo, right_b) = right_a.select_nth_unstable_by(rel, cmp_finite);
                let vb_hi = if hi_b > lo_b { min_f64(right_b) } else { vb_lo };
                lerp_finite(vb_lo, vb_hi, frac_b)
            };

            if swap {
                (val_b, val_a)
            } else {
                (val_a, val_b)
            }
        }
        (None, None) => (f64::NAN, f64::NAN),
    }
}

/// Sort a scratch buffer of finite f64 values in-place (NaNs must already be excluded).
#[cfg(test)]
#[inline]
pub fn sort_finite(buf: &mut [f64]) {
    buf.sort_unstable_by(|a, b| a.total_cmp(b));
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_type7_matches_numpy() {
        let mut v = vec![10.0, 20.0, 30.0, 40.0, 50.0];
        sort_finite(&mut v);
        assert!((quantile_sorted(&v, 0.9, QuantileMethod::Type7) - 46.0).abs() < 1e-12);
        assert!((quantile_sorted(&v, 0.1, QuantileMethod::Type7) - 14.0).abs() < 1e-12);
        assert!((quantile_sorted(&v, 0.5, QuantileMethod::Type7) - 30.0).abs() < 1e-12);
    }

    #[test]
    fn test_type5_matches_matlab() {
        // MATLAB quantile([10 20 30 40 50], 0.9) == 50.0 (since 0.9 == (5-0.5)/5)
        // MATLAB quantile([10 20 30 40 50], 0.8) == 45.0 (pos = 0.8*5 - 0.5 = 3.5 -> avg of 40 and 50)
        let mut v = vec![10.0, 20.0, 30.0, 40.0, 50.0];
        sort_finite(&mut v);
        assert!((quantile_sorted(&v, 0.9, QuantileMethod::Type5) - 50.0).abs() < 1e-12);
        assert!((quantile_sorted(&v, 0.8, QuantileMethod::Type5) - 45.0).abs() < 1e-12);
        assert!((quantile_sorted(&v, 0.1, QuantileMethod::Type5) - 10.0).abs() < 1e-12);
        assert!((quantile_sorted(&v, 0.2, QuantileMethod::Type5) - 15.0).abs() < 1e-12);
    }

    #[test]
    fn test_quantiles_unsorted_bit_exact_with_sorted() {
        let pairs = [
            (Some(0.90), Some(0.10)),
            (Some(0.10), Some(0.90)),
            (Some(0.50), Some(0.50)),
            (Some(0.0), Some(1.0)),
            (Some(0.01), Some(0.05)),
            (Some(0.95), None),
            (None, Some(0.05)),
        ];
        for method in [QuantileMethod::Type7, QuantileMethod::Type5] {
            for n in [1usize, 2, 3, 5, 11, 30, 32, 33, 34, 121, 330] {
                let mut seed = 0x9e3779b97f4a7c15u64 ^ (n as u64);
                let raw: Vec<f64> = (0..n)
                    .map(|i| {
                        seed = seed
                            .wrapping_mul(6364136223846793005)
                            .wrapping_add(1442695040888963407);
                        // Include some ties too
                        if i % 7 == 0 {
                            12.5
                        } else {
                            ((seed >> 11) as f64) * (1.0 / ((1u64 << 53) as f64)) * 35.0 - 2.0
                        }
                    })
                    .collect();
                let mut sorted = raw.clone();
                sort_finite(&mut sorted);
                for &(qh, ql) in &pairs {
                    let mut buf = raw.clone();
                    let (got_h, got_l) = quantiles_unsorted(&mut buf, qh, ql, method);
                    let exp_h = qh.map_or(f64::NAN, |q| quantile_sorted(&sorted, q, method));
                    let exp_l = ql.map_or(f64::NAN, |q| quantile_sorted(&sorted, q, method));
                    assert_eq!(
                        got_h.to_bits(),
                        exp_h.to_bits(),
                        "high mismatch n={n} method={method:?} qh={qh:?} ql={ql:?}"
                    );
                    assert_eq!(
                        got_l.to_bits(),
                        exp_l.to_bits(),
                        "low mismatch n={n} method={method:?} qh={qh:?} ql={ql:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn test_extreme_finite_interpolation() {
        let sorted = [-1e308, 1e308];
        for method in [QuantileMethod::Type5, QuantileMethod::Type7] {
            assert_eq!(quantile_sorted(&sorted, 0.5, method), 0.0);

            let mut unsorted = [1e308, -1e308];
            let (high, _) = quantiles_unsorted(&mut unsorted, Some(0.5), None, method);
            assert_eq!(high, 0.0);
        }

        // Finite difference whose naive `a + frac * (b - a)` rounds to inf at frac=1.0
        let a = 3.0 * 2.0_f64.powi(970);
        let b = f64::MAX;
        assert!((b - a).is_finite());
        assert_eq!(lerp_finite(a, b, 0.0), a);
        assert_eq!(lerp_finite(a, b, 1.0), b);
        assert!(lerp_finite(a, b, 0.9999999999999999).is_finite());
    }
}
