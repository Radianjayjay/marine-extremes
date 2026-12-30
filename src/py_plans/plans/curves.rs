use super::super::*;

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
    #[pyo3(signature = (event_mode, min_duration, max_gap, max_pad_length, lower_bound, bound_policy, strict_inequality, var_ddof, *, det_doys=None, year_len=None, det_years=None, replay_f32=false))]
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
        replay_f32: bool,
    ) -> PyResult<Self> {
        let (_, mut params) = parse_compat_and_detect(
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
        params.input_f32 = replay_f32;
        let yl = if det_doys.is_some() {
            year_len.ok_or_else(|| PyValueError::new_err("year_len required with det_doys"))?
        } else {
            year_len.unwrap_or(0)
        };
        let d_doys = optional_array_slice(det_doys.as_ref(), "det_doys")?;
        let d_years = optional_array_slice(det_years.as_ref(), "det_years")?;
        if det_doys.is_some() {
            if det_years.is_some() && d_years.len() != d_doys.len() {
                return Err(PyValueError::new_err(
                    "det_years length must match det_doys length",
                ));
            }
            validate_doys(d_doys, yl, "det_doys")?;
        }
        Ok(Self {
            params,
            det_doys: det_doys.as_ref().map(|_| d_doys.to_vec()),
            det_years: det_years.as_ref().map(|_| d_years.to_vec()),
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
                        &self.params.for_tile(&d_mat),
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
                        &self.params.for_tile(&d_mat),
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
