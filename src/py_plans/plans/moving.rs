use super::super::*;
use super::fixed::climatology_buffers;

/// Compiled moving-baseline plan caching deduplicated `MovingSchedule` windows across tiles.
#[pyclass(frozen)]
pub(crate) struct MovingPlan {
    sched: MovingSchedule,
    n_clim: usize,
    year_len: usize,
    clim_stride: usize,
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
    #[pyo3(get)]
    schedule_bytes: usize,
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
        threshold_method="percentile", min_valid_count=0, memory_limit=536870912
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
        memory_limit: usize,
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
        if n_clim == 0 || d_years.is_empty() {
            return Err(PyValueError::new_err(
                "clim_years and det_years must not be empty",
            ));
        }
        if c_doys.len() != n_clim {
            return Err(PyValueError::new_err(
                "clim_years and clim_doys must have equal length",
            ));
        }
        validate_doys(c_doys, year_len, "clim_doys")?;
        if window_years == 0 {
            return Err(PyValueError::new_err("window_years must be >= 1"));
        }

        let d_doys = optional_array_slice(det_doys.as_ref(), "det_doys")?;
        if det_doys.is_some() && d_doys.len() != d_years.len() {
            return Err(PyValueError::new_err(
                "det_doys length must match det_years",
            ));
        }
        validate_doys(d_doys, year_len, "det_doys")?;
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
        validate_window_sizes(
            n_clim,
            c_years,
            window_half_width,
            smooth_width,
            compat.feb29_mode,
        )?;
        let calendar_bytes =
            std::mem::size_of_val(d_years).saturating_add(std::mem::size_of_val(d_doys));
        if calendar_bytes >= memory_limit {
            return Err(pyo3::exceptions::PyMemoryError::new_err(
                "moving schedule exceeds memory_limit",
            ));
        }
        let sched = py
            .detach(|| {
                try_build_moving_schedule(
                    c_years,
                    c_doys,
                    d_years,
                    year_len,
                    window_years,
                    center,
                    bnd,
                    window_half_width,
                    compat.feb29_mode,
                    memory_limit.saturating_sub(calendar_bytes),
                )
            })
            .ok_or_else(|| {
                pyo3::exceptions::PyMemoryError::new_err("moving schedule exceeds memory_limit")
            })?;
        Ok(Self {
            schedule_bytes: sched.schedule_bytes + calendar_bytes,
            clim_stride: sched
                .det_unique_years
                .len()
                .checked_mul(year_len)
                .ok_or_else(|| PyValueError::new_err("moving climatology stride overflow"))?,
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
            det_doys: d_doys.to_vec(),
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
        let stride = self.clim_stride;
        let (s, h, l, nv) = py.detach(|| -> PyResult<_> {
            let ([mut s, mut h, mut l], mut nv) =
                climatology_buffers(n_pixels, stride, return_valid_count)?;
            if n_pixels > 0 {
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
            Ok((s, h, l, nv))
        })?;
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
        if self.det_doys.is_empty() {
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
            self.clim_stride,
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
                            for &yi in &self.sched.window_output_years[w] {
                                copy_clim_window(&mut outs, yi * yl, yl, sc);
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
                        &self
                            .detect_params
                            .for_tile(d_mat_opt.as_ref().unwrap_or(&c_mat)),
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
