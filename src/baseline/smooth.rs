//! Circular moving-average smoothing across periodic DOY arrays.

use crate::compat::SmoothNanPolicy;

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
    fn test_circular_smooth_constant() {
        let arr = vec![20.0; 366];
        let sm = circular_smooth(&arr, 31, SmoothNanPolicy::OmitNan);
        for v in sm {
            assert!((v - 20.0).abs() < 1e-12);
        }
    }
}
