//! Circular moving-average smoothing across periodic DOY arrays.

use crate::compat::SmoothNanPolicy;

#[cold]
pub(super) fn scaled_mean(values: &[f64], count: usize) -> f64 {
    let finite = values.iter().copied().filter(|v| v.is_finite());
    let scale = finite.clone().map(f64::abs).fold(0.0, f64::max);
    finite.map(|v| v / scale).sum::<f64>() / count as f64 * scale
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
    let pad_len = l + (width - 1); // Both lengths are bounded by u16 at plan construction.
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
        out[i] = if count == 0 || (has_nan && matches!(policy, SmoothNanPolicy::PropagateNan)) {
            f64::NAN
        } else if !sum.is_finite() {
            scaled_mean(&pad_buf[i..i + width], count)
        } else {
            base + sum / count as f64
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
    fn oisst_cold_threshold_tie() {
        // 1° OISST, 2009-08-20. Keep the observed SST exactly on the 31-day
        // low threshold. A plain sum rounds the threshold up by one ULP.
        let sst = f64::from(-1.79_f32);
        let mut window = [sst; 31];
        for i in [6, 7, 11, 24] {
            window[i] = -1.790999960899353;
        }
        window[12..24].fill(f64::from(-1.8_f32));
        window[25..].copy_from_slice(&[
            -1.781999969482422,
            -1.781999969482422,
            -1.7719999790191652,
            -1.762999987602234,
            -1.7539999961853028,
            -1.762999987602234,
        ]);
        let threshold = circular_smooth(&window, 31, SmoothNanPolicy::OmitNan)[15];
        assert_eq!(threshold, sst);
        assert_eq!(window.iter().sum::<f64>() / 31.0, sst.next_up());
    }

    #[test]
    fn quarter_degree_oisst_cold_event_start() {
        // OISST 78.375°S 178.875°E. Both 2023-04-22 and 2025-04-22
        // equal the smoothed threshold, so the cold spells start on April 23.
        let sst = f64::from(-1.68_f32);
        let mut window = [-1.6899999380111694; 31];
        window[13] = -1.690999937057495;
        window[14..18].fill(-1.691999936103821);
        window[18..21].copy_from_slice(&[
            -1.6829999446868897,
            -1.672999954223633,
            -1.6549999713897705,
        ]);
        window[21..].fill(-1.6639999628067017);
        let threshold = circular_smooth(&window, 31, SmoothNanPolicy::OmitNan)[15];
        assert_eq!(threshold, sst);
        assert!(window.iter().sum::<f64>() / 31.0 > sst);
    }

    #[test]
    fn test_circular_smooth_constant() {
        let arr = vec![20.0; 366];
        let sm = circular_smooth(&arr, 31, SmoothNanPolicy::OmitNan);
        for v in sm {
            assert!((v - 20.0).abs() < 1e-12);
        }
    }
}
