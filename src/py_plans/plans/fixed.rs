use super::super::execution::{export_replay, ReplayRow};
use super::super::*;
use pyo3::exceptions::PyMemoryError;

fn output_buffer<T: Copy>(rows: usize, stride: usize, fill: T) -> PyResult<Vec<T>> {
    let len = rows
        .checked_mul(stride)
        .filter(|&n| n <= isize::MAX as usize / size_of::<T>().max(1))
        .ok_or_else(|| PyValueError::new_err("climatology output exceeds buffer capacity"))?;
    let mut buf = Vec::new();
    buf.try_reserve_exact(len)
        .map_err(|_| PyMemoryError::new_err("could not allocate climatology output"))?;
    buf.resize(len, fill);
    Ok(buf)
}

pub(super) fn climatology_buffers(
    rows: usize,
    stride: usize,
    return_valid_count: bool,
) -> PyResult<([Vec<f64>; 3], Vec<i32>)> {
    let curve = || output_buffer(rows, stride, f64::NAN);
    let curves = [curve()?, curve()?, curve()?];
    let counts = if return_valid_count {
        output_buffer(rows, stride, 0)?
    } else {
        Vec::new()
    };
    Ok((curves, counts))
}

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
        params: &DetectParams,
        clim_row: &[f64],
        det_row: &[f64],
        pixel_id: i64,
        mut outs: PixelOuts<'_>,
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
        copy_clim_window(&mut outs, 0, self.year_len, clim_sc);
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
            params,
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
        if n_clim == 0 {
            return Err(PyValueError::new_err("clim_years must not be empty"));
        }
        if c_doys.len() != n_clim || c_in.len() != n_clim {
            return Err(PyValueError::new_err(
                "clim_years, clim_doys, and clim_in_period must have equal length",
            ));
        }
        validate_doys(c_doys, year_len, "clim_doys")?;

        let d_doys = optional_array_slice(det_doys.as_ref(), "det_doys")?;
        validate_doys(d_doys, year_len, "det_doys")?;
        let d_years = optional_array_slice(det_years.as_ref(), "det_years")?;
        if det_years.is_some() && det_doys.is_some() && d_years.len() != d_doys.len() {
            return Err(PyValueError::new_err(
                "det_years length must match det_doys length",
            ));
        }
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

        let fit_mask = optional_array_slice(fit_mask.as_ref(), "fit_mask")?;
        let full_doys = optional_array_slice(full_doys.as_ref(), "full_doys")?;
        validate_doys(full_doys, year_len, "full_doys")?;
        if !full_doys.is_empty() && !fit_mask.is_empty() && full_doys.len() != fit_mask.len() {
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
            None => det_slice_start.checked_add(d_doys.len()).ok_or_else(|| {
                PyValueError::new_err("det_slice_start + det_doys length overflowed")
            })?,
        };
        if !fit_mask.is_empty() {
            let n_full = fit_mask.len();
            if clim_slice_start > c_stop || c_stop > n_full || (c_stop - clim_slice_start) != n_clim
            {
                return Err(PyValueError::new_err(
                    "clim_slice bounds invalid for fit_mask / clim_years length",
                ));
            }
            if det_slice_start > d_stop
                || d_stop > n_full
                || (d_stop - det_slice_start) != d_doys.len()
            {
                return Err(PyValueError::new_err(
                    "det_slice bounds invalid for fit_mask / det_doys length",
                ));
            }
        }

        validate_window_sizes(
            n_clim,
            c_years,
            window_half_width,
            smooth_width,
            compat.feb29_mode,
        )?;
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
            det_doys: d_doys.to_vec(),
            det_years: det_years.as_ref().map(|_| d_years.to_vec()),
            detrend_order: det_ord,
            fit_mask: fit_mask.to_vec(),
            full_doys: full_doys.to_vec(),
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
        let (s, h, l, nv) = py.detach(|| -> PyResult<_> {
            let ([mut s, mut h, mut l], mut nv) =
                climatology_buffers(n_pixels, yl, return_valid_count)?;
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
            Ok((s, h, l, nv))
        })?;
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

    /// Pass a dict as replay_out to collect the same per-pixel trend parameters
    /// as run_detrended_tile while preserving the five-element result tuple.
    #[pyo3(signature = (full_data, *, return_valid_count=false, replay_out=None))]
    fn compute_detrended_climatology<'py>(
        &self,
        py: Python<'py>,
        full_data: FloatArray2<'py>,
        return_valid_count: bool,
        replay_out: Option<Bound<'py, PyDict>>,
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
        let mut replay = if replay_out.is_some() {
            output_buffer(n_pixels, 1, ReplayRow::default())?
        } else {
            Vec::new()
        };
        let (s, h, l, tr, nv) = py.detach(|| -> PyResult<_> {
            let ([mut s, mut h, mut l], mut nv) =
                climatology_buffers(n_pixels, yl, return_valid_count)?;
            let mut tr = output_buffer(n_pixels, 3, f64::NAN)?;
            if n_pixels > 0 {
                (
                    s.par_chunks_mut(yl),
                    h.par_chunks_mut(yl),
                    l.par_chunks_mut(yl),
                    tr.par_chunks_mut(3),
                    opt_chunks_mut(&mut replay, 1, n_pixels),
                    opt_chunks_mut(&mut nv, yl, n_pixels),
                )
                    .into_par_iter()
                    .enumerate()
                    .for_each_init(
                        || {
                            (
                                ClimatologyScratch::new(yl),
                                DetrendScratch::new(mat.ncols(), yl),
                                Vec::<f64>::with_capacity(mat.ncols()),
                            )
                        },
                        |(clim_sc, det_sc, row_buf), (p, (so, ho, lo, to, row, nvo))| {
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
                            if let Some(row) = row {
                                row[0] = ReplayRow::from(&*det_sc);
                            }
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
            Ok((s, h, l, tr, nv))
        })?;
        if let Some(out) = replay_out {
            export_replay(&out, &replay)?;
        }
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
                        &self.detect_params.for_tile(&d_mat),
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

    #[pyo3(signature = (full_data, active_pixel_indices, total_grid_pixels, *, return_clim=false, return_valid_count=false, return_intensity_ts=false, return_daily_category_ts=false, return_event_category_ts=false, return_diagnostics=false, indexed_rows=false, return_replay=true))]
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
        return_replay: bool,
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
        let mut flags = TileFlags::with_clim(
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
        flags.replay = return_replay;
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
                    if let Some((tr, row)) = outs.trend.take() {
                        if let Some(row) = row {
                            *row = ReplayRow::from(&*det_sc);
                        }
                        tr.copy_from_slice(&coeffs);
                    }
                    self.run_clim_and_detect_pixel(
                        &self.detect_params.for_tile(&f_mat),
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

#[test]
fn climatology_checks_element_and_byte_capacity() {
    assert!(output_buffer(usize::MAX, 2, 0u8).is_err());
    assert!(output_buffer(isize::MAX as usize / 8 + 1, 1, f64::NAN).is_err());
    assert!(output_buffer(0, 365, f64::NAN).unwrap().is_empty());
}

#[test]
fn rejects_empty_climatology_calendar() {
    use numpy::ToPyArray;
    crate::proptests::initialize_python_with_numpy();
    Python::attach(|py| {
        let result = py.get_type::<FixedPlan>().call1((
            Vec::<i32>::new().to_pyarray(py),
            Vec::<u16>::new().to_pyarray(py),
            Vec::<u8>::new().to_pyarray(py),
            365,
            0.9,
            0.1,
            0,
            1,
            0.0,
            "type7",
            "window_direct",
            "omit",
        ));
        assert!(result.is_err_and(|err| err.is_instance_of::<PyValueError>(py)));
    });
}
