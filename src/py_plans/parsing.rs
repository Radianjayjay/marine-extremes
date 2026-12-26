//! Plan-construction parsing and validation.
use super::*;
use numpy::Element;

pub(super) fn optional_array_vec<T: Element + Copy>(
    arr: Option<&PyReadonlyArray1<'_, T>>,
    name: &str,
) -> PyResult<Vec<T>> {
    match arr {
        Some(arr) => Ok(arr
            .as_slice()
            .map_err(|_| PyValueError::new_err(format!("{name} must be contiguous")))?
            .to_vec()),
        None => Ok(Vec::new()),
    }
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
    if year_len == 0 {
        return Err(PyValueError::new_err("year_len must be >= 1"));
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

// ============================================================================
// Compiled Plan 1: FixedPlan (FixedBaseline + DetrendedBaseline)
// ============================================================================
