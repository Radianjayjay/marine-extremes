//! Plan-construction parsing and validation.
use super::*;
use numpy::Element;

pub(super) fn optional_array_slice<'a, T: Element>(
    arr: Option<&'a PyReadonlyArray1<'_, T>>,
    name: &str,
) -> PyResult<&'a [T]> {
    match arr {
        Some(arr) => arr
            .as_slice()
            .map_err(|_| PyValueError::new_err(format!("{name} must be contiguous"))),
        None => Ok(&[]),
    }
}

/// Bound periodic buffers and compressed sample indices before constructing any windows.
pub(super) fn validate_window_sizes(
    n_clim: usize,
    clim_years: &[i32],
    half: usize,
    smooth: usize,
    mode: Feb29Mode,
) -> PyResult<()> {
    if n_clim > u32::MAX as usize {
        return Err(PyValueError::new_err(
            "climatology exceeds u32 sample indices",
        ));
    }
    if !(1..=u16::MAX as usize).contains(&smooth) {
        return Err(PyValueError::new_err("smooth_width must be in 1..=65535"));
    }
    if half > u16::MAX as usize {
        return Err(PyValueError::new_err("window_half_width must be <= 65535"));
    }
    if mode == Feb29Mode::HeatwaveRSeries {
        // Keep every moving-window plan small even for very large half widths.
        const MAX_HEATWAVER_PLAN_BYTES: usize = 16 * 1024 * 1024;
        let expanded = n_clim.saturating_add(n_clim / 365).saturating_add(2);
        let series_bytes = expanded.saturating_mul(
            size_of::<crate::baseline::SampleRef>()
                + size_of::<u16>()
                + size_of::<u8>()
                + size_of::<usize>(),
        );
        if series_bytes > MAX_HEATWAVER_PLAN_BYTES {
            return Err(PyValueError::new_err(
                "heatwaveR climatology exceeds memory budget",
            ));
        }
        let max_years = MAX_HEATWAVER_PLAN_BYTES / (366 * size_of::<(u32, u32)>());
        let mut years = std::collections::HashSet::new();
        for &year in clim_years {
            years.insert(year);
            if years.len() > max_years {
                return Err(PyValueError::new_err(
                    "heatwaveR climatology exceeds memory budget",
                ));
            }
        }
        let bytes = series_bytes
            .saturating_add(years.len().saturating_mul(366 * size_of::<(u32, u32)>()))
            .saturating_add(366 * 2 * size_of::<Vec<usize>>());
        if bytes > MAX_HEATWAVER_PLAN_BYTES {
            return Err(PyValueError::new_err(
                "heatwaveR climatology exceeds memory budget",
            ));
        }
    }
    if mode == Feb29Mode::OliverMatrix {
        // OliverMatrix wraps circularly mod 366; bounding half <= 366 and compact grid <= 64 MiB
        // prevents multi-gigabyte plan or per-thread scratch allocations.
        const MAX_OLIVER_GRID_BYTES: usize = 64 * 1024 * 1024;
        if half > 366 {
            return Err(PyValueError::new_err(
                "Oliver matrix window_half_width must be <= 366",
            ));
        }
        let max_years =
            MAX_OLIVER_GRID_BYTES / (366 * size_of::<Option<crate::baseline::SampleRef>>());
        let mut seen = std::collections::HashSet::new();
        for &y in clim_years {
            seen.insert(y);
            if seen.len() > max_years {
                return Err(PyValueError::new_err(
                    "Oliver matrix climatology exceeds memory budget",
                ));
            }
        }
    }
    Ok(())
}

/// Resolve and validate `n_active` row count for either packed (`indexed_rows=false`) or full-tile (`indexed_rows=true`) matrices.
pub(super) fn resolve_n_active(
    mat_nrows: usize,
    active_idx: &[i64],
    total_grid_pixels: usize,
    indexed_rows: bool,
    name: &str,
) -> PyResult<usize> {
    let n_active = if indexed_rows {
        if mat_nrows != total_grid_pixels {
            return Err(PyValueError::new_err(format!(
                "{name} nrows must match total_grid_pixels when indexed_rows=True"
            )));
        }
        active_idx.len()
    } else {
        mat_nrows
    };
    validate_active_indices(active_idx, n_active, total_grid_pixels)?;
    Ok(n_active)
}

// ============================================================================
// String parsers & boundary validators (called once at plan construction)
// ============================================================================

#[allow(clippy::too_many_arguments)]
pub(super) fn parse_compat_and_detect(
    quantile_method: &str,
    feb29_mode: &str,
    smooth_nan_policy: &str,
    strict_inequality: bool,
    var_ddof: usize,
    event_mode: &str,
    min_duration: usize,
    max_gap: usize,
    max_pad_length: usize,
    lower_bound: Option<f64>,
    bound_policy: &str,
) -> PyResult<(CompatConfig, DetectParams)> {
    let qm = match quantile_method {
        "type7" | "python" | "linear" => QuantileMethod::Type7,
        "type5" | "matlab" | "hazen" => QuantileMethod::Type5,
        s => {
            return Err(PyValueError::new_err(format!(
                "Unsupported quantile_method: '{s}'"
            )));
        }
    };
    let f29 = match feb29_mode {
        "interp_59_61" => Feb29Mode::Interp5961,
        "window_direct" => Feb29Mode::WindowDirect,
        "heatwaver_series" => Feb29Mode::HeatwaveRSeries,
        "oliver_matrix" => Feb29Mode::OliverMatrix,
        s => {
            return Err(PyValueError::new_err(format!(
                "Unsupported feb29_mode: '{s}'"
            )));
        }
    };
    let snp = match smooth_nan_policy {
        "omit" => SmoothNanPolicy::OmitNan,
        "propagate" => SmoothNanPolicy::PropagateNan,
        s => {
            return Err(PyValueError::new_err(format!(
                "Unsupported smooth_nan_policy: '{s}'"
            )));
        }
    };
    let em = match event_mode {
        "high" | "mhw" => EventMode::High,
        "low" | "mcs" => EventMode::Low,
        "both" => EventMode::Both,
        s => {
            return Err(PyValueError::new_err(format!(
                "Unsupported event mode: '{s}'"
            )));
        }
    };
    let bp = match bound_policy {
        "flag" => BoundPolicy::Flag,
        "mask" => BoundPolicy::Mask,
        "floor" => BoundPolicy::Floor,
        s => {
            return Err(PyValueError::new_err(format!(
                "Unsupported bound_policy: '{s}'"
            )));
        }
    };
    let compat = CompatConfig {
        quantile_method: qm,
        strict_inequality,
        feb29_mode: f29,
        smooth_nan_policy: snp,
        var_ddof,
    };
    let params = DetectParams {
        event_mode: em,
        min_duration,
        max_gap,
        max_pad_length,
        lower_bound,
        input_f32: false,
        bound_policy: bp,
        compat,
    };
    Ok((compat, params))
}

pub(super) fn parse_detrend_order(s: &str) -> PyResult<DetrendOrder> {
    match s {
        "none" => Ok(DetrendOrder::None),
        "linear" => Ok(DetrendOrder::Linear),
        "quadratic" => Ok(DetrendOrder::Quadratic),
        _ => Err(PyValueError::new_err(format!(
            "Unsupported detrend_order: '{s}'"
        ))),
    }
}

pub(super) fn parse_threshold_method(s: &str) -> PyResult<ThresholdMethod> {
    match s {
        "percentile" => Ok(ThresholdMethod::Percentile),
        "std" => Ok(ThresholdMethod::Std),
        _ => Err(PyValueError::new_err(format!(
            "Unsupported threshold_method: '{s}'"
        ))),
    }
}

pub(super) fn parse_moving_boundary(s: &str) -> PyResult<MovingBoundary> {
    match s {
        "clamp" => Ok(MovingBoundary::Clamp),
        "shrink" => Ok(MovingBoundary::Shrink),
        _ => Err(PyValueError::new_err(format!(
            "Unsupported moving_boundary: '{s}'"
        ))),
    }
}

/// Validate 1-based DOY values against `1..=year_len` before indexing climatology tables.
pub(super) fn validate_doys(doys: &[u16], year_len: usize, name: &str) -> PyResult<()> {
    if year_len == 0 || year_len > u16::MAX as usize {
        return Err(PyValueError::new_err("year_len must be in 1..=65535"));
    }
    if let Some(&bad) = doys.iter().find(|&&d| d == 0 || (d as usize) > year_len) {
        return Err(PyValueError::new_err(format!(
            "{name} contains out-of-range DOY {bad} (expected 1..={year_len})"
        )));
    }
    Ok(())
}

/// Validate that active pixel indices are in-bounds and strictly ascending for CSR assembly.
pub(super) fn validate_active_indices(
    active_idx: &[i64],
    n_active: usize,
    total_grid_pixels: usize,
) -> PyResult<()> {
    if total_grid_pixels
        .checked_add(1)
        .is_none_or(|n| n > isize::MAX as usize / size_of::<i64>())
    {
        return Err(PyValueError::new_err(
            "total_grid_pixels exceeds grid_offsets capacity",
        ));
    }
    if active_idx.len() != n_active {
        return Err(PyValueError::new_err(format!(
            "active_pixel_indices length {} != n_active {n_active}",
            active_idx.len()
        )));
    }
    let mut prev: i64 = -1;
    for &idx in active_idx {
        if idx < 0 || (idx as usize) >= total_grid_pixels {
            return Err(PyValueError::new_err(format!(
                "active_pixel_indices entry {idx} out of bounds [0, {total_grid_pixels})"
            )));
        }
        if idx <= prev {
            return Err(PyValueError::new_err(
                "active_pixel_indices must be strictly increasing",
            ));
        }
        prev = idx;
    }
    Ok(())
}

/// Expand DOY-indexed climatology/threshold curves onto each detection step.
pub(super) fn expand_doy_curves(
    doys: &[u16],
    s_row: &[f64],
    h_row: &[f64],
    l_row: &[f64],
    seas_t: &mut Vec<f64>,
    th_h_t: &mut Vec<f64>,
    th_l_t: &mut Vec<f64>,
) {
    seas_t.clear();
    th_h_t.clear();
    th_l_t.clear();
    for &d in doys {
        let di = (d as usize) - 1;
        seas_t.push(s_row[di]);
        th_h_t.push(h_row[di]);
        th_l_t.push(l_row[di]);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use numpy::{PyArrayMethods, ToPyArray};

    #[test]
    fn validation_borrows_numpy_input() {
        crate::proptests::initialize_python_with_numpy();
        Python::attach(|py| {
            let arr = [1u16, 2, 3].to_pyarray(py);
            let input = arr.readonly();
            let values = optional_array_slice(Some(&input), "det_doys").unwrap();
            assert_eq!(values.as_ptr(), input.as_slice().unwrap().as_ptr());
        });
    }

    #[test]
    fn rejects_unrepresentable_grid_offsets() {
        for pixels in [usize::MAX, isize::MAX as usize / size_of::<i64>()] {
            assert!(validate_active_indices(&[], 0, pixels).is_err());
        }
    }

    #[test]
    fn rejects_oversized_plan_buffers() {
        crate::proptests::initialize_python_with_numpy();
        Python::attach(|py| {
            for (half, smooth) in [(0, usize::MAX), (usize::MAX, 1)] {
                let result = py.get_type::<FixedPlan>().call1((
                    [2000i32].to_pyarray(py),
                    [1u16].to_pyarray(py),
                    [1u8].to_pyarray(py),
                    366,
                    0.9,
                    0.1,
                    half,
                    smooth,
                    0.0,
                    "type7",
                    "oliver_matrix",
                    "omit",
                ));
                assert!(result.is_err_and(|e| e.is_instance_of::<PyValueError>(py)));
            }
        });
    }
}
