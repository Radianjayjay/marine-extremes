//! Compiled stateful PyO3 execution plans (`FixedPlan`, `MovingPlan`, `CurvesPlan`),
//! parameter validators, SoA event packing, and unified Rayon tile runner.

mod events;
mod execution;
use execution::{
    opt_chunks_mut, run_tile_parallel, vec_to_opt_array2, vec_to_opt_array3, PixelOuts, TileFlags,
};
use numpy::ndarray::{Array1, Array2, Array3};
use numpy::{
    IntoPyArray, PyArray1, PyArray2, PyArray3, PyReadonlyArray1, PyReadonlyArray2,
    PyUntypedArrayMethods,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;
use rayon::prelude::*;

use crate::array_ops::{as_c_slice_2d, FloatArray2};
use crate::baseline::{
    build_moving_schedule, build_window_plan, compute_moving_pixel_climatologies,
    compute_pixel_climatology_into, detrend_pixel_into, ClimatologyScratch, DetrendScratch,
    MovingSchedule, WindowPlan,
};
use crate::compat::{
    BoundPolicy, CompatConfig, DetrendOrder, EventMode, Feb29Mode, MovingBoundary, SmoothNanPolicy,
    ThresholdMethod,
};
use crate::detect::{detect_pixel_with_curves, DetectDiagnostics, DetectParams, EventRecord};
use crate::quantile::QuantileMethod;

type ClimResult2D<'py> = (
    Bound<'py, PyArray2<f64>>,
    Bound<'py, PyArray2<f64>>,
    Bound<'py, PyArray2<f64>>,
    Py<PyAny>,
);

type DetrendedClimResult2D<'py> = (
    Bound<'py, PyArray2<f64>>,
    Bound<'py, PyArray2<f64>>,
    Bound<'py, PyArray2<f64>>,
    Bound<'py, PyArray2<f64>>,
    Py<PyAny>,
);

type MovingClimResult3D<'py> = (
    Bound<'py, PyArray1<i32>>,
    Bound<'py, PyArray3<f64>>,
    Bound<'py, PyArray3<f64>>,
    Bound<'py, PyArray3<f64>>,
    Py<PyAny>,
);

/// Resolve and validate `n_active` row count for either packed (`indexed_rows=false`) or full-tile (`indexed_rows=true`) matrices.
fn resolve_n_active(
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
fn parse_compat_and_detect(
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

fn parse_detrend_order(s: &str) -> PyResult<DetrendOrder> {
    match s {
        "none" => Ok(DetrendOrder::None),
        "linear" => Ok(DetrendOrder::Linear),
        "quadratic" => Ok(DetrendOrder::Quadratic),
        _ => Err(PyValueError::new_err(format!(
            "Unsupported detrend_order: '{s}'"
        ))),
    }
}

fn parse_threshold_method(s: &str) -> PyResult<ThresholdMethod> {
    match s {
        "percentile" => Ok(ThresholdMethod::Percentile),
        "std" => Ok(ThresholdMethod::Std),
        _ => Err(PyValueError::new_err(format!(
            "Unsupported threshold_method: '{s}'"
        ))),
    }
}

fn parse_moving_boundary(s: &str) -> PyResult<MovingBoundary> {
    match s {
        "clamp" => Ok(MovingBoundary::Clamp),
        "shrink" => Ok(MovingBoundary::Shrink),
        _ => Err(PyValueError::new_err(format!(
            "Unsupported moving_boundary: '{s}'"
        ))),
    }
}

/// Validate 1-based DOY values against `1..=year_len` before indexing climatology tables.
fn validate_doys(doys: &[u16], year_len: usize, name: &str) -> PyResult<()> {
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
fn validate_active_indices(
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
fn expand_doy_curves(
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

/// Compiled fixed/detrended execution plan caching `WindowPlan` across all spatial tiles.
#[pyclass(frozen)]
pub(crate) struct FixedPlan {
    plan: WindowPlan,
    n_clim: usize,
    year_len: usize,
    pctile_high: f64,
    pctile_low: f64,
    threshold_method: ThresholdMethod,
    smooth_width: usize,
    min_valid_fraction: f64,
    min_valid_count: usize,
    compat: CompatConfig,
    detect_params: DetectParams,
    det_doys: Vec<u16>,
    det_years: Option<Vec<i32>>,
    detrend_order: DetrendOrder,
    fit_mask: Vec<u8>,
    full_doys: Vec<u16>,
    deseasonalize: bool,
    clim_slice: (usize, usize),
    det_slice: (usize, usize),
}

impl FixedPlan {
    fn detrend_doys(&self) -> Option<&[u16]> {
        if self.deseasonalize && !self.full_doys.is_empty() {
            Some(&self.full_doys)
        } else {
            None
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn run_clim_and_detect_pixel(
        &self,
        clim_row: &[f64],
        det_row: &[f64],
        pixel_id: i64,
        outs: PixelOuts<'_>,
        diag: &mut DetectDiagnostics,
        clim_sc: &mut ClimatologyScratch,
        seas_t: &mut Vec<f64>,
        th_h_t: &mut Vec<f64>,
        th_l_t: &mut Vec<f64>,
        pad_buf: &mut Vec<f64>,
    ) -> Vec<EventRecord> {
        compute_pixel_climatology_into(
            clim_row,
            &self.plan,
            self.pctile_high,
            self.pctile_low,
            self.threshold_method,
            self.smooth_width,
            self.min_valid_fraction,
            self.min_valid_count,
            &self.compat,
            clim_sc,
        );
        if let Some(ps) = outs.clim {
            ps.copy_from_slice(&clim_sc.seas);
        }
        if let Some(ph) = outs.hi {
            ph.copy_from_slice(&clim_sc.thresh_high);
        }
        if let Some(pl) = outs.lo {
            pl.copy_from_slice(&clim_sc.thresh_low);
        }
        if let Some(pnv) = outs.n_valid {
            pnv.copy_from_slice(&clim_sc.n_valid);
        }
        if det_row.is_empty() {
            return Vec::new();
        }
        expand_doy_curves(
            &self.det_doys,
            &clim_sc.seas,
            &clim_sc.thresh_high,
            &clim_sc.thresh_low,
            seas_t,
            th_h_t,
            th_l_t,
        );
        detect_pixel_with_curves(
            pixel_id,
            det_row,
            seas_t,
            th_h_t,
            th_l_t,
            &self.detect_params,
            pad_buf,
            outs.intensity,
            outs.intensity_high,
            outs.intensity_low,
            outs.daily_cat,
            outs.event_cat,
            outs.fields,
            Some(diag),
        )
    }
}

#[pymethods]
impl FixedPlan {
    #[new]
    #[pyo3(signature = (
        clim_years, clim_doys, clim_in_period, year_len, pctile_high, pctile_low,
        window_half_width, smooth_width, min_valid_fraction, quantile_method, feb29_mode,
        smooth_nan_policy, *, det_doys=None, event_mode="high", min_duration=5, max_gap=2,
        max_pad_length=0, lower_bound=None, bound_policy="flag", strict_inequality=true,
        var_ddof=1, detrend_order="none", fit_mask=None, clim_slice_start=0,
        clim_slice_stop=None, det_slice_start=0, det_slice_stop=None, threshold_method="percentile",
        min_valid_count=0, full_doys=None, deseasonalize=true, det_years=None
    ))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        py: Python<'_>,
        clim_years: PyReadonlyArray1<'_, i32>,
        clim_doys: PyReadonlyArray1<'_, u16>,
        clim_in_period: PyReadonlyArray1<'_, u8>,
        year_len: usize,
        pctile_high: f64,
        pctile_low: f64,
        window_half_width: usize,
        smooth_width: usize,
        min_valid_fraction: f64,
        quantile_method: &str,
        feb29_mode: &str,
        smooth_nan_policy: &str,
        det_doys: Option<PyReadonlyArray1<'_, u16>>,
        event_mode: &str,
        min_duration: usize,
        max_gap: usize,
        max_pad_length: usize,
        lower_bound: Option<f64>,
        bound_policy: &str,
        strict_inequality: bool,
        var_ddof: usize,
        detrend_order: &str,
        fit_mask: Option<PyReadonlyArray1<'_, u8>>,
        clim_slice_start: usize,
        clim_slice_stop: Option<usize>,
        det_slice_start: usize,
        det_slice_stop: Option<usize>,
        threshold_method: &str,
        min_valid_count: usize,
        full_doys: Option<PyReadonlyArray1<'_, u16>>,
        deseasonalize: bool,
        det_years: Option<PyReadonlyArray1<'_, i32>>,
    ) -> PyResult<Self> {
        let c_years = clim_years
            .as_slice()
            .map_err(|_| PyValueError::new_err("clim_years must be contiguous"))?;
        let c_doys = clim_doys
            .as_slice()
            .map_err(|_| PyValueError::new_err("clim_doys must be contiguous"))?;
        let c_in = clim_in_period
            .as_slice()
            .map_err(|_| PyValueError::new_err("clim_in_period must be contiguous"))?;
        let n_clim = c_years.len();
        if c_doys.len() != n_clim || c_in.len() != n_clim {
            return Err(PyValueError::new_err(
                "clim_years, clim_doys, and clim_in_period must have equal length",
            ));
        }
        validate_doys(c_doys, year_len, "clim_doys")?;

        let d_doys_vec = match det_doys {
            Some(ref arr) => {
                let s = arr
                    .as_slice()
                    .map_err(|_| PyValueError::new_err("det_doys must be contiguous"))?;
                validate_doys(s, year_len, "det_doys")?;
                s.to_vec()
            }
            None => Vec::new(),
        };
        let d_years_opt = match det_years {
            Some(ref arr) => {
                let s = arr
                    .as_slice()
                    .map_err(|_| PyValueError::new_err("det_years must be contiguous"))?;
                if !d_doys_vec.is_empty() && s.len() != d_doys_vec.len() {
                    return Err(PyValueError::new_err(
                        "det_years length must match det_doys length",
                    ));
                }
                Some(s.to_vec())
            }
            None => None,
        };
        let (compat, detect_params) = parse_compat_and_detect(
            quantile_method,
            feb29_mode,
            smooth_nan_policy,
            strict_inequality,
            var_ddof,
            event_mode,
            min_duration,
            max_gap,
            max_pad_length,
            lower_bound,
            bound_policy,
        )?;
        let det_ord = parse_detrend_order(detrend_order)?;
        let tm = parse_threshold_method(threshold_method)?;

        let fit_mask_vec = match fit_mask {
            Some(ref arr) => arr
                .as_slice()
                .map_err(|_| PyValueError::new_err("fit_mask must be contiguous"))?
                .to_vec(),
            None => Vec::new(),
        };
        let full_doys_vec = match full_doys {
            Some(ref arr) => {
                let s = arr
                    .as_slice()
                    .map_err(|_| PyValueError::new_err("full_doys must be contiguous"))?;
                validate_doys(s, year_len, "full_doys")?;
                s.to_vec()
            }
            None => Vec::new(),
        };
        if !full_doys_vec.is_empty()
            && !fit_mask_vec.is_empty()
            && full_doys_vec.len() != fit_mask_vec.len()
        {
            return Err(PyValueError::new_err(
                "full_doys length must match fit_mask length",
            ));
        }
        let c_stop = match clim_slice_stop {
            Some(v) => v,
            None => clim_slice_start
                .checked_add(n_clim)
                .ok_or_else(|| PyValueError::new_err("clim_slice_start + n_clim overflowed"))?,
        };
        let d_stop = match det_slice_stop {
            Some(v) => v,
            None => det_slice_start
                .checked_add(d_doys_vec.len())
                .ok_or_else(|| {
                    PyValueError::new_err("det_slice_start + det_doys length overflowed")
                })?,
        };
        if !fit_mask_vec.is_empty() {
            let n_full = fit_mask_vec.len();
            if clim_slice_start > c_stop || c_stop > n_full || (c_stop - clim_slice_start) != n_clim
            {
                return Err(PyValueError::new_err(
                    "clim_slice bounds invalid for fit_mask / clim_years length",
                ));
            }
            if det_slice_start > d_stop
                || d_stop > n_full
                || (d_stop - det_slice_start) != d_doys_vec.len()
            {
                return Err(PyValueError::new_err(
                    "det_slice bounds invalid for fit_mask / det_doys length",
                ));
            }
        }

        let plan = py.detach(|| {
            build_window_plan(
                c_years,
                c_doys,
                c_in,
                year_len,
                window_half_width,
                compat.feb29_mode,
            )
        });
        Ok(Self {
            plan,
            n_clim,
            year_len,
            pctile_high,
            pctile_low,
            threshold_method: tm,
            smooth_width,
            min_valid_fraction,
            min_valid_count,
            compat,
            detect_params,
            det_doys: d_doys_vec,
            det_years: d_years_opt,
            detrend_order: det_ord,
            fit_mask: fit_mask_vec,
            full_doys: full_doys_vec,
            deseasonalize,
            clim_slice: (clim_slice_start, c_stop),
            det_slice: (det_slice_start, d_stop),
        })
    }

    #[pyo3(signature = (clim_data, *, return_valid_count=false))]
    fn compute_climatology<'py>(
        &self,
        py: Python<'py>,
        clim_data: FloatArray2<'py>,
        return_valid_count: bool,
    ) -> PyResult<ClimResult2D<'py>> {
        let mat = clim_data.as_matrix("clim_data")?;
        if mat.ncols() != self.n_clim {
            return Err(PyValueError::new_err(
                "clim_data ncols must match clim_years length",
            ));
        }
        let n_pixels = mat.nrows();
        let yl = self.year_len;
        let (s, h, l, nv) = py.detach(|| {
            let mut s = vec![f64::NAN; n_pixels * yl];
            let mut h = vec![f64::NAN; n_pixels * yl];
            let mut l = vec![f64::NAN; n_pixels * yl];
            let mut nv = if return_valid_count {
                vec![0i32; n_pixels * yl]
            } else {
                Vec::new()
            };
            if n_pixels > 0 {
                let nv_slots = opt_chunks_mut(&mut nv, yl, n_pixels);
                s.par_chunks_mut(yl)
                    .zip(h.par_chunks_mut(yl))
                    .zip(l.par_chunks_mut(yl))
                    .zip(nv_slots)
                    .enumerate()
                    .for_each_init(
                        || {
                            (
                                ClimatologyScratch::new(yl),
                                Vec::<f64>::with_capacity(self.n_clim),
                            )
                        },
                        |(clim_sc, row_buf), (p, (((so, ho), lo), nvo))| {
                            compute_pixel_climatology_into(
                                mat.row_f64(p, row_buf),
                                &self.plan,
                                self.pctile_high,
                                self.pctile_low,
                                self.threshold_method,
                                self.smooth_width,
                                self.min_valid_fraction,
                                self.min_valid_count,
                                &self.compat,
                                clim_sc,
                            );
                            so.copy_from_slice(&clim_sc.seas);
                            ho.copy_from_slice(&clim_sc.thresh_high);
                            lo.copy_from_slice(&clim_sc.thresh_low);
                            if let Some(dst) = nvo {
                                dst.copy_from_slice(&clim_sc.n_valid);
                            }
                        },
                    );
            }
            (s, h, l, nv)
        });
        Ok((
            Array2::from_shape_vec((n_pixels, yl), s)
                .map_err(|e| PyValueError::new_err(e.to_string()))?
                .into_pyarray(py),
            Array2::from_shape_vec((n_pixels, yl), h)
                .map_err(|e| PyValueError::new_err(e.to_string()))?
                .into_pyarray(py),
            Array2::from_shape_vec((n_pixels, yl), l)
                .map_err(|e| PyValueError::new_err(e.to_string()))?
                .into_pyarray(py),
            vec_to_opt_array2(py, nv, (n_pixels, yl), return_valid_count)?,
        ))
    }

    #[pyo3(signature = (full_data, *, return_valid_count=false))]
    fn compute_detrended_climatology<'py>(
        &self,
        py: Python<'py>,
        full_data: FloatArray2<'py>,
        return_valid_count: bool,
    ) -> PyResult<DetrendedClimResult2D<'py>> {
        let mat = full_data.as_matrix("full_data")?;
        if self.fit_mask.is_empty() || mat.ncols() != self.fit_mask.len() {
            return Err(PyValueError::new_err(
                "full_data ncols must match fit_mask length",
            ));
        }
        let n_pixels = mat.nrows();
        let yl = self.year_len;
        let (c0, c1) = self.clim_slice;
        let det_doys_opt = self.detrend_doys();
        let (s, h, l, tr, nv) = py.detach(|| {
            let mut s = vec![f64::NAN; n_pixels * yl];
            let mut h = vec![f64::NAN; n_pixels * yl];
            let mut l = vec![f64::NAN; n_pixels * yl];
            let mut tr = vec![f64::NAN; n_pixels * 3];
            let mut nv = if return_valid_count {
                vec![0i32; n_pixels * yl]
            } else {
                Vec::new()
            };
            if n_pixels > 0 {
                let nv_slots = opt_chunks_mut(&mut nv, yl, n_pixels);
                s.par_chunks_mut(yl)
                    .zip(h.par_chunks_mut(yl))
                    .zip(l.par_chunks_mut(yl))
                    .zip(tr.par_chunks_mut(3))
                    .zip(nv_slots)
                    .enumerate()
                    .for_each_init(
                        || {
                            (
                                ClimatologyScratch::new(yl),
                                DetrendScratch::new(mat.ncols(), yl),
                                Vec::<f64>::with_capacity(mat.ncols()),
                            )
                        },
                        |(clim_sc, det_sc, row_buf), (p, ((((so, ho), lo), to), nvo))| {
                            let coeffs = detrend_pixel_into(
                                mat.row_f64(p, row_buf),
                                &self.fit_mask,
                                self.detrend_order,
                                det_doys_opt,
                                yl,
                                true,
                                det_sc,
                            );
                            to.copy_from_slice(&coeffs);
                            compute_pixel_climatology_into(
                                &det_sc.out[c0..c1],
                                &self.plan,
                                self.pctile_high,
                                self.pctile_low,
                                self.threshold_method,
                                self.smooth_width,
                                self.min_valid_fraction,
                                self.min_valid_count,
                                &self.compat,
                                clim_sc,
                            );
                            so.copy_from_slice(&clim_sc.seas);
                            ho.copy_from_slice(&clim_sc.thresh_high);
                            lo.copy_from_slice(&clim_sc.thresh_low);
                            if let Some(dst) = nvo {
                                dst.copy_from_slice(&clim_sc.n_valid);
                            }
                        },
                    );
            }
            (s, h, l, tr, nv)
        });
        Ok((
            Array2::from_shape_vec((n_pixels, yl), s)
                .map_err(|e| PyValueError::new_err(e.to_string()))?
                .into_pyarray(py),
            Array2::from_shape_vec((n_pixels, yl), h)
                .map_err(|e| PyValueError::new_err(e.to_string()))?
                .into_pyarray(py),
            Array2::from_shape_vec((n_pixels, yl), l)
                .map_err(|e| PyValueError::new_err(e.to_string()))?
                .into_pyarray(py),
            Array2::from_shape_vec((n_pixels, 3), tr)
                .map_err(|e| PyValueError::new_err(e.to_string()))?
                .into_pyarray(py),
            vec_to_opt_array2(py, nv, (n_pixels, yl), return_valid_count)?,
        ))
    }

    #[pyo3(signature = (clim_data, det_data, active_pixel_indices, total_grid_pixels, *, return_clim=false, return_valid_count=false, return_intensity_ts=false, return_daily_category_ts=false, return_event_category_ts=false, return_diagnostics=false, clim_slice_start=None, clim_slice_stop=None, indexed_rows=false))]
    #[allow(clippy::too_many_arguments)]
    fn run_tile<'py>(
        &self,
        py: Python<'py>,
        clim_data: Option<FloatArray2<'py>>,
        det_data: FloatArray2<'py>,
        active_pixel_indices: PyReadonlyArray1<'py, i64>,
        total_grid_pixels: usize,
        return_clim: bool,
        return_valid_count: bool,
        return_intensity_ts: bool,
        return_daily_category_ts: bool,
        return_event_category_ts: bool,
        return_diagnostics: bool,
        clim_slice_start: Option<usize>,
        clim_slice_stop: Option<usize>,
        indexed_rows: bool,
    ) -> PyResult<Bound<'py, PyDict>> {
        let d_mat = det_data.as_matrix("det_data")?;
        let active_idx = active_pixel_indices
            .as_slice()
            .map_err(|_| PyValueError::new_err("active_pixel_indices must be contiguous"))?;
        let n_det = d_mat.ncols();
        if n_det != self.det_doys.len() {
            return Err(PyValueError::new_err(
                "Tile time length does not match compiled FixedPlan",
            ));
        }
        let n_active = resolve_n_active(
            d_mat.nrows(),
            active_idx,
            total_grid_pixels,
            indexed_rows,
            "det_data",
        )?;

        let expected_c_rows = if indexed_rows {
            total_grid_pixels
        } else {
            n_active
        };
        let c_mat_opt = match clim_data {
            Some(ref arr) => {
                if clim_slice_start.is_some() || clim_slice_stop.is_some() {
                    return Err(PyValueError::new_err(
                        "Cannot pass clim_slice_start/clim_slice_stop when clim_data is provided",
                    ));
                }
                let c_mat = arr.as_matrix("clim_data")?;
                if c_mat.nrows() != expected_c_rows {
                    return Err(PyValueError::new_err(
                        "clim_data and det_data must have matching row count",
                    ));
                }
                if c_mat.ncols() != self.n_clim {
                    return Err(PyValueError::new_err(
                        "Tile time length does not match compiled FixedPlan",
                    ));
                }
                Some(c_mat)
            }
            None => None,
        };
        let shared_clim_bounds = if c_mat_opt.is_none() {
            let cs = clim_slice_start.ok_or_else(|| {
                PyValueError::new_err(
                    "clim_slice_start and clim_slice_stop are required when clim_data is None",
                )
            })?;
            let ce = clim_slice_stop.ok_or_else(|| {
                PyValueError::new_err(
                    "clim_slice_start and clim_slice_stop are required when clim_data is None",
                )
            })?;
            if cs > ce || ce > n_det || (ce - cs) != self.n_clim {
                return Err(PyValueError::new_err(
                    "clim_slice bounds invalid for det_data / FixedPlan n_clim",
                ));
            }
            Some((cs, ce))
        } else {
            None
        };

        let yl = self.year_len;
        let flags = TileFlags::with_clim(
            self.detect_params.event_mode,
            yl,
            return_clim,
            return_valid_count,
            false,
            return_intensity_ts,
            return_daily_category_ts,
            return_event_category_ts,
            return_diagnostics,
        );
        let cbuf_cap = if c_mat_opt.is_some() { self.n_clim } else { 0 };
        let bufs = py.detach(|| {
            run_tile_parallel(
                n_active,
                n_det,
                total_grid_pixels,
                active_idx,
                self.det_years.as_deref(),
                flags,
                true,
                || {
                    (
                        ClimatologyScratch::new(yl),
                        Vec::with_capacity(n_det),
                        Vec::with_capacity(n_det),
                        Vec::with_capacity(n_det),
                        Vec::with_capacity(n_det),
                        Vec::with_capacity(cbuf_cap),
                        Vec::with_capacity(n_det),
                    )
                },
                |(clim_sc, st, ht, lt, pad, cbuf, dbuf), p, outs, diag| {
                    let r = if indexed_rows {
                        active_idx[p] as usize
                    } else {
                        p
                    };
                    let d_row = d_mat.row_f64(r, dbuf);
                    let c_row = match (&c_mat_opt, shared_clim_bounds) {
                        (Some(c_mat), _) => c_mat.row_f64(r, cbuf),
                        (None, Some((cs, ce))) => &d_row[cs..ce],
                        _ => unreachable!(),
                    };
                    self.run_clim_and_detect_pixel(
                        c_row,
                        d_row,
                        active_idx[p],
                        outs,
                        diag,
                        clim_sc,
                        st,
                        ht,
                        lt,
                        pad,
                    )
                },
            )
        });
        bufs.into_pydict(py, n_active, n_det, flags, None, yl)
    }

    #[pyo3(signature = (full_data, active_pixel_indices, total_grid_pixels, *, return_clim=false, return_valid_count=false, return_intensity_ts=false, return_daily_category_ts=false, return_event_category_ts=false, return_diagnostics=false, indexed_rows=false))]
    #[allow(clippy::too_many_arguments)]
    fn run_detrended_tile<'py>(
        &self,
        py: Python<'py>,
        full_data: FloatArray2<'py>,
        active_pixel_indices: PyReadonlyArray1<'py, i64>,
        total_grid_pixels: usize,
        return_clim: bool,
        return_valid_count: bool,
        return_intensity_ts: bool,
        return_daily_category_ts: bool,
        return_event_category_ts: bool,
        return_diagnostics: bool,
        indexed_rows: bool,
    ) -> PyResult<Bound<'py, PyDict>> {
        let f_mat = full_data.as_matrix("full_data")?;
        let active_idx = active_pixel_indices
            .as_slice()
            .map_err(|_| PyValueError::new_err("active_pixel_indices must be contiguous"))?;
        let n_full = f_mat.ncols();
        if self.fit_mask.is_empty() || n_full != self.fit_mask.len() {
            return Err(PyValueError::new_err(
                "full_data ncols must match fit_mask length",
            ));
        }
        let n_det = self.det_doys.len();
        let n_active = resolve_n_active(
            f_mat.nrows(),
            active_idx,
            total_grid_pixels,
            indexed_rows,
            "full_data",
        )?;

        let (c0, c1) = self.clim_slice;
        let (d0, d1) = self.det_slice;
        let det_doys_opt = self.detrend_doys();
        let yl = self.year_len;
        let flags = TileFlags::with_clim(
            self.detect_params.event_mode,
            yl,
            return_clim,
            return_valid_count,
            true,
            return_intensity_ts,
            return_daily_category_ts,
            return_event_category_ts,
            return_diagnostics,
        );
        let bufs = py.detach(|| {
            run_tile_parallel(
                n_active,
                n_det,
                total_grid_pixels,
                active_idx,
                self.det_years.as_deref(),
                flags,
                true,
                || {
                    (
                        ClimatologyScratch::new(yl),
                        DetrendScratch::new(n_full, yl),
                        Vec::with_capacity(n_det),
                        Vec::with_capacity(n_det),
                        Vec::with_capacity(n_det),
                        Vec::with_capacity(n_det),
                        Vec::with_capacity(n_full),
                    )
                },
                |(clim_sc, det_sc, st, ht, lt, pad, fbuf), p, mut outs, diag| {
                    let r = if indexed_rows {
                        active_idx[p] as usize
                    } else {
                        p
                    };
                    let coeffs = detrend_pixel_into(
                        f_mat.row_f64(r, fbuf),
                        &self.fit_mask,
                        self.detrend_order,
                        det_doys_opt,
                        yl,
                        true,
                        det_sc,
                    );
                    if let Some(tr) = outs.trend.take() {
                        tr.copy_from_slice(&coeffs);
                    }
                    self.run_clim_and_detect_pixel(
                        &det_sc.out[c0..c1],
                        &det_sc.out[d0..d1],
                        active_idx[p],
                        outs,
                        diag,
                        clim_sc,
                        st,
                        ht,
                        lt,
                        pad,
                    )
                },
            )
        });
        bufs.into_pydict(py, n_active, n_det, flags, None, yl)
    }
}

// ============================================================================
// Compiled Plan 2: MovingPlan (cached MovingSchedule across all tiles)
// ============================================================================

/// Compiled moving-baseline plan caching deduplicated `MovingSchedule` windows across tiles.
#[pyclass(frozen)]
pub(crate) struct MovingPlan {
    sched: MovingSchedule,
    n_clim: usize,
    year_len: usize,
    pctile_high: f64,
    pctile_low: f64,
    threshold_method: ThresholdMethod,
    smooth_width: usize,
    min_valid_fraction: f64,
    min_valid_count: usize,
    compat: CompatConfig,
    detect_params: DetectParams,
    det_doys: Vec<u16>,
    det_years: Vec<i32>,
}

#[pymethods]
impl MovingPlan {
    #[new]
    #[pyo3(signature = (
        clim_years, clim_doys, det_years, year_len, window_years, center, boundary,
        pctile_high, pctile_low, window_half_width, smooth_width, min_valid_fraction,
        quantile_method, feb29_mode, smooth_nan_policy, *, det_doys=None,
        event_mode="high", min_duration=5, max_gap=2, max_pad_length=0,
        lower_bound=None, bound_policy="flag", strict_inequality=true, var_ddof=1,
        threshold_method="percentile", min_valid_count=0
    ))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        py: Python<'_>,
        clim_years: PyReadonlyArray1<'_, i32>,
        clim_doys: PyReadonlyArray1<'_, u16>,
        det_years: PyReadonlyArray1<'_, i32>,
        year_len: usize,
        window_years: usize,
        center: bool,
        boundary: &str,
        pctile_high: f64,
        pctile_low: f64,
        window_half_width: usize,
        smooth_width: usize,
        min_valid_fraction: f64,
        quantile_method: &str,
        feb29_mode: &str,
        smooth_nan_policy: &str,
        det_doys: Option<PyReadonlyArray1<'_, u16>>,
        event_mode: &str,
        min_duration: usize,
        max_gap: usize,
        max_pad_length: usize,
        lower_bound: Option<f64>,
        bound_policy: &str,
        strict_inequality: bool,
        var_ddof: usize,
        threshold_method: &str,
        min_valid_count: usize,
    ) -> PyResult<Self> {
        let c_years = clim_years
            .as_slice()
            .map_err(|_| PyValueError::new_err("clim_years must be contiguous"))?;
        let c_doys = clim_doys
            .as_slice()
            .map_err(|_| PyValueError::new_err("clim_doys must be contiguous"))?;
        let d_years = det_years
            .as_slice()
            .map_err(|_| PyValueError::new_err("det_years must be contiguous"))?;
        let n_clim = c_years.len();
        if c_doys.len() != n_clim {
            return Err(PyValueError::new_err(
                "clim_years and clim_doys must have equal length",
            ));
        }
        validate_doys(c_doys, year_len, "clim_doys")?;
        if window_years == 0 {
            return Err(PyValueError::new_err("window_years must be >= 1"));
        }

        let d_doys_vec = match det_doys {
            Some(ref arr) => {
                let s = arr
                    .as_slice()
                    .map_err(|_| PyValueError::new_err("det_doys must be contiguous"))?;
                if s.len() != d_years.len() {
                    return Err(PyValueError::new_err(
                        "det_doys length must match det_years",
                    ));
                }
                validate_doys(s, year_len, "det_doys")?;
                s.to_vec()
            }
            None => Vec::new(),
        };
        let bnd = parse_moving_boundary(boundary)?;
        let tm = parse_threshold_method(threshold_method)?;
        let (compat, detect_params) = parse_compat_and_detect(
            quantile_method,
            feb29_mode,
            smooth_nan_policy,
            strict_inequality,
            var_ddof,
            event_mode,
            min_duration,
            max_gap,
            max_pad_length,
            lower_bound,
            bound_policy,
        )?;
        let sched = py.detach(|| {
            build_moving_schedule(
                c_years,
                c_doys,
                d_years,
                year_len,
                window_years,
                center,
                bnd,
                window_half_width,
                compat.feb29_mode,
            )
        });
        Ok(Self {
            sched,
            n_clim,
            year_len,
            pctile_high,
            pctile_low,
            threshold_method: tm,
            smooth_width,
            min_valid_fraction,
            min_valid_count,
            compat,
            detect_params,
            det_doys: d_doys_vec,
            det_years: d_years.to_vec(),
        })
    }

    #[getter]
    fn unique_years<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<i32>> {
        Array1::from_vec(self.sched.det_unique_years.clone()).into_pyarray(py)
    }

    #[pyo3(signature = (clim_data, *, return_valid_count=false))]
    fn compute_climatology<'py>(
        &self,
        py: Python<'py>,
        clim_data: FloatArray2<'py>,
        return_valid_count: bool,
    ) -> PyResult<MovingClimResult3D<'py>> {
        let mat = clim_data.as_matrix("clim_data")?;
        if mat.ncols() != self.n_clim {
            return Err(PyValueError::new_err(
                "clim_data ncols must match clim_years length",
            ));
        }
        let (n_pixels, n_uy, yl) = (
            mat.nrows(),
            self.sched.det_unique_years.len(),
            self.year_len,
        );
        let stride = n_uy * yl;
        let (s, h, l, nv) = py.detach(|| {
            let mut s = vec![f64::NAN; n_pixels * stride];
            let mut h = vec![f64::NAN; n_pixels * stride];
            let mut l = vec![f64::NAN; n_pixels * stride];
            let mut nv = if return_valid_count {
                vec![0i32; n_pixels * stride]
            } else {
                Vec::new()
            };
            if n_pixels > 0 && stride > 0 {
                let nv_slots = opt_chunks_mut(&mut nv, stride, n_pixels);
                s.par_chunks_mut(stride)
                    .zip(h.par_chunks_mut(stride))
                    .zip(l.par_chunks_mut(stride))
                    .zip(nv_slots)
                    .enumerate()
                    .for_each_init(
                        || {
                            (
                                ClimatologyScratch::new(yl),
                                Vec::<f64>::with_capacity(self.n_clim),
                            )
                        },
                        |(clim_sc, row_buf), (p, (((so, ho), lo), mut nvo))| {
                            let row = mat.row_f64(p, row_buf);
                            compute_moving_pixel_climatologies(
                                row,
                                &self.sched,
                                self.pctile_high,
                                self.pctile_low,
                                self.threshold_method,
                                self.smooth_width,
                                self.min_valid_fraction,
                                self.min_valid_count,
                                &self.compat,
                                clim_sc,
                                |w, sc| {
                                    for &yi in &self.sched.window_output_years[w] {
                                        let dst = yi * yl..(yi + 1) * yl;
                                        so[dst.clone()].copy_from_slice(&sc.seas);
                                        ho[dst.clone()].copy_from_slice(&sc.thresh_high);
                                        lo[dst].copy_from_slice(&sc.thresh_low);
                                    }
                                    if let Some(ref mut dst_nv) = nvo {
                                        for &yi in &self.sched.window_output_years[w] {
                                            dst_nv[yi * yl..(yi + 1) * yl]
                                                .copy_from_slice(&sc.n_valid);
                                        }
                                    }
                                },
                            );
                        },
                    );
            }
            (s, h, l, nv)
        });
        Ok((
            self.unique_years(py),
            Array3::from_shape_vec((n_pixels, n_uy, yl), s)
                .map_err(|e| PyValueError::new_err(e.to_string()))?
                .into_pyarray(py),
            Array3::from_shape_vec((n_pixels, n_uy, yl), h)
                .map_err(|e| PyValueError::new_err(e.to_string()))?
                .into_pyarray(py),
            Array3::from_shape_vec((n_pixels, n_uy, yl), l)
                .map_err(|e| PyValueError::new_err(e.to_string()))?
                .into_pyarray(py),
            vec_to_opt_array3(py, nv, (n_pixels, n_uy, yl), return_valid_count)?,
        ))
    }

    #[pyo3(signature = (clim_data, det_data, active_pixel_indices, total_grid_pixels, *, return_clim=false, return_valid_count=false, return_intensity_ts=false, return_daily_category_ts=false, return_event_category_ts=false, return_diagnostics=false, det_slice_start=None, det_slice_stop=None, indexed_rows=false))]
    #[allow(clippy::too_many_arguments)]
    fn run_tile<'py>(
        &self,
        py: Python<'py>,
        clim_data: FloatArray2<'py>,
        det_data: Option<FloatArray2<'py>>,
        active_pixel_indices: PyReadonlyArray1<'py, i64>,
        total_grid_pixels: usize,
        return_clim: bool,
        return_valid_count: bool,
        return_intensity_ts: bool,
        return_daily_category_ts: bool,
        return_event_category_ts: bool,
        return_diagnostics: bool,
        det_slice_start: Option<usize>,
        det_slice_stop: Option<usize>,
        indexed_rows: bool,
    ) -> PyResult<Bound<'py, PyDict>> {
        if self.det_doys.is_empty() && !self.sched.det_unique_years.is_empty() {
            return Err(PyValueError::new_err(
                "MovingPlan was constructed without det_doys",
            ));
        }
        let c_mat = clim_data.as_matrix("clim_data")?;
        let active_idx = active_pixel_indices
            .as_slice()
            .map_err(|_| PyValueError::new_err("active_pixel_indices must be contiguous"))?;
        let n_det = self.det_doys.len();
        if c_mat.ncols() != self.n_clim {
            return Err(PyValueError::new_err(
                "Tile time length does not match compiled MovingPlan",
            ));
        }
        let n_active = resolve_n_active(
            c_mat.nrows(),
            active_idx,
            total_grid_pixels,
            indexed_rows,
            "clim_data",
        )?;

        let expected_d_rows = if indexed_rows {
            total_grid_pixels
        } else {
            n_active
        };
        let d_mat_opt = match det_data {
            Some(ref arr) => {
                if det_slice_start.is_some() || det_slice_stop.is_some() {
                    return Err(PyValueError::new_err(
                        "Cannot pass det_slice_start/det_slice_stop when det_data is provided",
                    ));
                }
                let d_mat = arr.as_matrix("det_data")?;
                if d_mat.nrows() != expected_d_rows {
                    return Err(PyValueError::new_err(
                        "clim_data and det_data must have matching row count",
                    ));
                }
                if d_mat.ncols() != n_det {
                    return Err(PyValueError::new_err(
                        "Tile time length does not match compiled MovingPlan",
                    ));
                }
                Some(d_mat)
            }
            None => None,
        };
        let shared_det_bounds = if d_mat_opt.is_none() {
            let ds = det_slice_start.unwrap_or(0);
            let de = det_slice_stop.unwrap_or(self.n_clim);
            if ds > de || de > self.n_clim || (de - ds) != n_det {
                return Err(PyValueError::new_err(
                    "det_slice bounds invalid for clim_data / MovingPlan det_doys",
                ));
            }
            Some((ds, de))
        } else {
            None
        };

        let (n_uy, yl) = (self.sched.det_unique_years.len(), self.year_len);
        let flags = TileFlags::with_clim(
            self.detect_params.event_mode,
            n_uy * yl,
            return_clim,
            return_valid_count,
            false,
            return_intensity_ts,
            return_daily_category_ts,
            return_event_category_ts,
            return_diagnostics,
        );
        let dbuf_cap = if d_mat_opt.is_some() { n_det } else { 0 };
        let bufs = py.detach(|| {
            run_tile_parallel(
                n_active,
                n_det,
                total_grid_pixels,
                active_idx,
                Some(&self.det_years),
                flags,
                false,
                || {
                    (
                        ClimatologyScratch::new(yl),
                        vec![f64::NAN; n_det],
                        vec![f64::NAN; n_det],
                        vec![f64::NAN; n_det],
                        Vec::with_capacity(n_det),
                        Vec::with_capacity(self.n_clim),
                        Vec::with_capacity(dbuf_cap),
                    )
                },
                |(clim_sc, st, ht, lt, pad, cbuf, dbuf), p, mut outs, diag| {
                    let r = if indexed_rows {
                        active_idx[p] as usize
                    } else {
                        p
                    };
                    let c_row = c_mat.row_f64(r, cbuf);
                    compute_moving_pixel_climatologies(
                        c_row,
                        &self.sched,
                        self.pctile_high,
                        self.pctile_low,
                        self.threshold_method,
                        self.smooth_width,
                        self.min_valid_fraction,
                        self.min_valid_count,
                        &self.compat,
                        clim_sc,
                        |w, sc| {
                            for &t in &self.sched.window_det_positions[w] {
                                let di = (self.det_doys[t] as usize) - 1;
                                st[t] = sc.seas[di];
                                ht[t] = sc.thresh_high[di];
                                lt[t] = sc.thresh_low[di];
                            }
                            if let Some(ref mut ps) = outs.clim {
                                for &yi in &self.sched.window_output_years[w] {
                                    ps[yi * yl..(yi + 1) * yl].copy_from_slice(&sc.seas);
                                }
                            }
                            if let Some(ref mut ph) = outs.hi {
                                for &yi in &self.sched.window_output_years[w] {
                                    ph[yi * yl..(yi + 1) * yl].copy_from_slice(&sc.thresh_high);
                                }
                            }
                            if let Some(ref mut pl) = outs.lo {
                                for &yi in &self.sched.window_output_years[w] {
                                    pl[yi * yl..(yi + 1) * yl].copy_from_slice(&sc.thresh_low);
                                }
                            }
                            if let Some(ref mut pnv) = outs.n_valid {
                                for &yi in &self.sched.window_output_years[w] {
                                    pnv[yi * yl..(yi + 1) * yl].copy_from_slice(&sc.n_valid);
                                }
                            }
                        },
                    );
                    let d_row = match (&d_mat_opt, shared_det_bounds) {
                        (Some(d_mat), _) => d_mat.row_f64(r, dbuf),
                        (None, Some((ds, de))) => &c_row[ds..de],
                        _ => unreachable!(),
                    };
                    detect_pixel_with_curves(
                        active_idx[p],
                        d_row,
                        st,
                        ht,
                        lt,
                        &self.detect_params,
                        pad,
                        outs.intensity,
                        outs.intensity_high,
                        outs.intensity_low,
                        outs.daily_cat,
                        outs.event_cat,
                        outs.fields,
                        Some(diag),
                    )
                },
            )
        });
        let out = bufs.into_pydict(py, n_active, n_det, flags, Some(n_uy), yl)?;
        out.set_item("unique_years", self.unique_years(py))?;
        Ok(out)
    }
}

// ============================================================================
// Compiled Plan 3: CurvesPlan (FixedThreshold + ExternalClimatology)
// ============================================================================

/// Compiled detection-only plan for precomputed external climatologies or fixed thresholds.
#[pyclass(frozen)]
pub(crate) struct CurvesPlan {
    params: DetectParams,
    det_doys: Option<Vec<u16>>,
    det_years: Option<Vec<i32>>,
    year_len: usize,
}

#[pymethods]
impl CurvesPlan {
    #[new]
    #[pyo3(signature = (event_mode, min_duration, max_gap, max_pad_length, lower_bound, bound_policy, strict_inequality, var_ddof, *, det_doys=None, year_len=None, det_years=None))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        event_mode: &str,
        min_duration: usize,
        max_gap: usize,
        max_pad_length: usize,
        lower_bound: Option<f64>,
        bound_policy: &str,
        strict_inequality: bool,
        var_ddof: usize,
        det_doys: Option<PyReadonlyArray1<'_, u16>>,
        year_len: Option<usize>,
        det_years: Option<PyReadonlyArray1<'_, i32>>,
    ) -> PyResult<Self> {
        let (_, params) = parse_compat_and_detect(
            "type7",
            "interp_59_61",
            "omit",
            strict_inequality,
            var_ddof,
            event_mode,
            min_duration,
            max_gap,
            max_pad_length,
            lower_bound,
            bound_policy,
        )?;
        let (d_doys, yl) = match det_doys {
            Some(ref arr) => {
                let s = arr
                    .as_slice()
                    .map_err(|_| PyValueError::new_err("det_doys must be contiguous"))?;
                let y = year_len
                    .ok_or_else(|| PyValueError::new_err("year_len required with det_doys"))?;
                validate_doys(s, y, "det_doys")?;
                (Some(s.to_vec()), y)
            }
            None => (None, year_len.unwrap_or(0)),
        };
        let d_years = match det_years {
            Some(ref arr) => {
                let s = arr
                    .as_slice()
                    .map_err(|_| PyValueError::new_err("det_years must be contiguous"))?;
                if let Some(ref dd) = d_doys {
                    if s.len() != dd.len() {
                        return Err(PyValueError::new_err(
                            "det_years length must match det_doys length",
                        ));
                    }
                }
                Some(s.to_vec())
            }
            None => None,
        };
        Ok(Self {
            params,
            det_doys: d_doys,
            det_years: d_years,
            year_len: yl,
        })
    }

    #[pyo3(signature = (det_data, seas_ts, thresh_high_ts, thresh_low_ts, active_pixel_indices, total_grid_pixels, *, return_intensity_ts=false, return_daily_category_ts=false, return_event_category_ts=false, return_diagnostics=false))]
    #[allow(clippy::too_many_arguments)]
    fn run_curves<'py>(
        &self,
        py: Python<'py>,
        det_data: FloatArray2<'py>,
        seas_ts: PyReadonlyArray2<'py, f64>,
        thresh_high_ts: PyReadonlyArray2<'py, f64>,
        thresh_low_ts: PyReadonlyArray2<'py, f64>,
        active_pixel_indices: PyReadonlyArray1<'py, i64>,
        total_grid_pixels: usize,
        return_intensity_ts: bool,
        return_daily_category_ts: bool,
        return_event_category_ts: bool,
        return_diagnostics: bool,
    ) -> PyResult<Bound<'py, PyDict>> {
        let d_mat = det_data.as_matrix("det_data")?;
        let (n_active, n_det) = (d_mat.nrows(), d_mat.ncols());
        let s_slice = as_c_slice_2d(&seas_ts, "seas_ts")?;
        let h_slice = as_c_slice_2d(&thresh_high_ts, "thresh_high_ts")?;
        let l_slice = as_c_slice_2d(&thresh_low_ts, "thresh_low_ts")?;
        let active_idx = active_pixel_indices
            .as_slice()
            .map_err(|_| PyValueError::new_err("active_pixel_indices must be contiguous"))?;

        let expected = [n_active, n_det];
        if seas_ts.shape() != expected
            || thresh_high_ts.shape() != expected
            || thresh_low_ts.shape() != expected
        {
            return Err(PyValueError::new_err(
                "seas_ts, thresh_high_ts, and thresh_low_ts must match det_data shape",
            ));
        }
        validate_active_indices(active_idx, n_active, total_grid_pixels)?;
        if let Some(ref dy) = self.det_years {
            if dy.len() != n_det {
                return Err(PyValueError::new_err(
                    "det_years length must match det_data ncols",
                ));
            }
        }

        let flags = TileFlags::ts_only(
            self.params.event_mode,
            return_intensity_ts,
            return_daily_category_ts,
            return_event_category_ts,
            return_diagnostics,
        );
        let bufs = py.detach(|| {
            run_tile_parallel(
                n_active,
                n_det,
                total_grid_pixels,
                active_idx,
                self.det_years.as_deref(),
                flags,
                false,
                || (Vec::with_capacity(n_det), Vec::with_capacity(n_det)),
                |(pad, rbuf), p, outs, diag| {
                    let sl = p * n_det..(p + 1) * n_det;
                    detect_pixel_with_curves(
                        active_idx[p],
                        d_mat.row_f64(p, rbuf),
                        &s_slice[sl.clone()],
                        &h_slice[sl.clone()],
                        &l_slice[sl],
                        &self.params,
                        pad,
                        outs.intensity,
                        outs.intensity_high,
                        outs.intensity_low,
                        outs.daily_cat,
                        outs.event_cat,
                        outs.fields,
                        Some(diag),
                    )
                },
            )
        });
        bufs.into_pydict(py, n_active, n_det, flags, None, 0)
    }

    #[pyo3(signature = (det_data, seas_doy, thresh_high_doy, thresh_low_doy, active_pixel_indices, total_grid_pixels, *, return_intensity_ts=false, return_daily_category_ts=false, return_event_category_ts=false, return_diagnostics=false))]
    #[allow(clippy::too_many_arguments)]
    fn run_doy_curves<'py>(
        &self,
        py: Python<'py>,
        det_data: FloatArray2<'py>,
        seas_doy: PyReadonlyArray2<'py, f64>,
        thresh_high_doy: PyReadonlyArray2<'py, f64>,
        thresh_low_doy: PyReadonlyArray2<'py, f64>,
        active_pixel_indices: PyReadonlyArray1<'py, i64>,
        total_grid_pixels: usize,
        return_intensity_ts: bool,
        return_daily_category_ts: bool,
        return_event_category_ts: bool,
        return_diagnostics: bool,
    ) -> PyResult<Bound<'py, PyDict>> {
        let doys = self
            .det_doys
            .as_deref()
            .ok_or_else(|| PyValueError::new_err("CurvesPlan was constructed without det_doys"))?;
        let d_mat = det_data.as_matrix("det_data")?;
        let (n_active, n_det) = (d_mat.nrows(), d_mat.ncols());
        if n_det != doys.len() {
            return Err(PyValueError::new_err(
                "det_data ncols must match det_doys length",
            ));
        }
        let s_slice = as_c_slice_2d(&seas_doy, "seas_doy")?;
        let h_slice = as_c_slice_2d(&thresh_high_doy, "thresh_high_doy")?;
        let l_slice = as_c_slice_2d(&thresh_low_doy, "thresh_low_doy")?;
        let active_idx = active_pixel_indices
            .as_slice()
            .map_err(|_| PyValueError::new_err("active_pixel_indices must be contiguous"))?;

        let yl = self.year_len;
        let expected = [n_active, yl];
        if seas_doy.shape() != expected
            || thresh_high_doy.shape() != expected
            || thresh_low_doy.shape() != expected
        {
            return Err(PyValueError::new_err(
                "seas_doy, thresh_high_doy, and thresh_low_doy must have shape (n_active, year_len)",
            ));
        }
        validate_active_indices(active_idx, n_active, total_grid_pixels)?;
        if let Some(ref dy) = self.det_years {
            if dy.len() != n_det {
                return Err(PyValueError::new_err(
                    "det_years length must match det_data ncols",
                ));
            }
        }

        let flags = TileFlags::ts_only(
            self.params.event_mode,
            return_intensity_ts,
            return_daily_category_ts,
            return_event_category_ts,
            return_diagnostics,
        );
        let bufs = py.detach(|| {
            run_tile_parallel(
                n_active,
                n_det,
                total_grid_pixels,
                active_idx,
                self.det_years.as_deref(),
                flags,
                false,
                || {
                    (
                        Vec::with_capacity(n_det),
                        Vec::with_capacity(n_det),
                        Vec::with_capacity(n_det),
                        Vec::with_capacity(n_det),
                        Vec::with_capacity(n_det),
                    )
                },
                |(st, ht, lt, pad, rbuf), p, outs, diag| {
                    let sl = p * yl..(p + 1) * yl;
                    expand_doy_curves(
                        doys,
                        &s_slice[sl.clone()],
                        &h_slice[sl.clone()],
                        &l_slice[sl],
                        st,
                        ht,
                        lt,
                    );
                    detect_pixel_with_curves(
                        active_idx[p],
                        d_mat.row_f64(p, rbuf),
                        st,
                        ht,
                        lt,
                        &self.params,
                        pad,
                        outs.intensity,
                        outs.intensity_high,
                        outs.intensity_low,
                        outs.daily_cat,
                        outs.event_cat,
                        outs.fields,
                        Some(diag),
                    )
                },
            )
        });
        bufs.into_pydict(py, n_active, n_det, flags, None, 0)
    }
}
