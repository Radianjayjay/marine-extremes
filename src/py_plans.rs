//! Compiled stateful PyO3 execution plans (`FixedPlan`, `MovingPlan`, `CurvesPlan`),
//! parameter validators, SoA event packing, and unified Rayon tile runner.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU64, Ordering};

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
    MovingSchedule, MovingScratch, WindowPlan,
};
use crate::compat::{
    BoundPolicy, CompatConfig, DetrendOrder, EventMode, Feb29Mode, MovingBoundary, SmoothNanPolicy,
    ThresholdMethod,
};
use crate::detect::{
    detect_pixel_with_curves, DetectDiagnostics, DetectParams, EventRecord, CATEGORY_MISSING,
};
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

/// Split a flat per-tile output buffer into per-pixel mutable slices (or `None` when disabled).
fn opt_chunks_mut<T>(buf: &mut [T], chunk_len: usize, n_active: usize) -> Vec<Option<&mut [T]>> {
    if buf.is_empty() || chunk_len == 0 {
        (0..n_active).map(|_| None).collect()
    } else {
        buf.chunks_mut(chunk_len).map(Some).collect()
    }
}

// ============================================================================
// Single SoA event packer, inline tile summary & unified Rayon tile runner
// ============================================================================

struct TileSummary {
    n_events: i64,
    n_high: i64,
    n_low: i64,
    category_counts: Vec<(i8, i64)>,
    start_year_counts: Option<Vec<(i32, i64)>>,
    dur_min: Option<i64>,
    dur_max: Option<i64>,
    dur_sum: i64,
    max_abs_intensity: Option<f64>,
    max_abs_intensity_f32: Option<f64>,
}

enum YearCounter {
    Dense { min_yr: i32, counts: Vec<i64> },
    Sparse(BTreeMap<i32, i64>),
}

impl YearCounter {
    fn from_det_years(det_years: &[i32]) -> Self {
        if det_years.is_empty() {
            return Self::Sparse(BTreeMap::new());
        }
        let mut min_yr = det_years[0];
        let mut max_yr = det_years[0];
        for &y in det_years {
            if y < min_yr {
                min_yr = y;
            }
            if y > max_yr {
                max_yr = y;
            }
        }
        let span = (max_yr as i64) - (min_yr as i64) + 1;
        if span > 0 && span <= 4096 {
            Self::Dense {
                min_yr,
                counts: vec![0i64; span as usize],
            }
        } else {
            Self::Sparse(BTreeMap::new())
        }
    }

    #[inline]
    fn add(&mut self, yr: i32) {
        match self {
            Self::Dense { min_yr, counts } => {
                if let Some(slot) = usize::try_from(yr as i64 - *min_yr as i64)
                    .ok()
                    .and_then(|i| counts.get_mut(i))
                {
                    *slot += 1;
                }
            }
            Self::Sparse(map) => {
                *map.entry(yr).or_insert(0) += 1;
            }
        }
    }

    fn into_sorted_vec(self) -> Vec<(i32, i64)> {
        match self {
            Self::Dense { min_yr, counts } => counts
                .into_iter()
                .enumerate()
                .filter_map(|(i, c)| (c > 0).then_some((min_yr + i as i32, c)))
                .collect(),
            Self::Sparse(map) => map.into_iter().filter(|&(_, c)| c > 0).collect(),
        }
    }
}

fn summary_to_pydict<'py>(py: Python<'py>, s: TileSummary) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("n_events", s.n_events)?;
    d.set_item("n_high", s.n_high)?;
    d.set_item("n_low", s.n_low)?;
    let cats = PyDict::new(py);
    for (k, v) in s.category_counts {
        cats.set_item(k, v)?;
    }
    d.set_item("by_category_max", cats)?;
    match s.start_year_counts {
        Some(yrs) => {
            let yd = PyDict::new(py);
            for (k, v) in yrs {
                yd.set_item(k, v)?;
            }
            d.set_item("by_start_year", yd)?;
        }
        None => {
            d.set_item("by_start_year", py.None())?;
        }
    }
    d.set_item("dur_min", s.dur_min)?;
    d.set_item("dur_max", s.dur_max)?;
    d.set_item("dur_sum", s.dur_sum)?;
    d.set_item("max_abs_intensity", s.max_abs_intensity)?;
    d.set_item("max_abs_intensity_f32", s.max_abs_intensity_f32)?;
    Ok(d)
}

macro_rules! define_packed_events {
    ($($field:ident : $ty:ty),* $(,)?) => {
        struct PackedEvents {
            $($field: Vec<$ty>,)*
            grid_offsets: Vec<i64>,
        }

        fn pack_events(
            per_pixel_events: Vec<Vec<EventRecord>>,
            total_grid_pixels: usize,
            active_pixel_indices: &[i64],
            det_years: Option<&[i32]>,
        ) -> (PackedEvents, TileSummary) {
            let cap: usize = per_pixel_events.iter().map(|v| v.len()).sum();
            let mut pe = PackedEvents {
                $($field: Vec::with_capacity(cap),)*
                grid_offsets: vec![0i64; total_grid_pixels + 1],
            };
            let mut cur = 0usize;
            let mut count = 0i64;
            let mut n_high = 0i64;
            let mut n_low = 0i64;
            let mut cat_counts = [0i64; 256];
            let mut year_acc = det_years.map(YearCounter::from_det_years);
            let mut dur_min: Option<i64> = None;
            let mut dur_max: Option<i64> = None;
            let mut dur_sum = 0i64;
            let mut max_abs_f64: Option<f64> = None;
            let mut max_abs_f32: Option<f64> = None;

            for g in 0..total_grid_pixels {
                pe.grid_offsets[g] = count;
                if cur < active_pixel_indices.len() && active_pixel_indices[cur] as usize == g {
                    let evs = &per_pixel_events[cur];
                    for ev in evs {
                        $(pe.$field.push(ev.$field);)*
                        if ev.event_type > 0 {
                            n_high += 1;
                        } else {
                            n_low += 1;
                        }
                        cat_counts[(ev.category_max as u8) as usize] += 1;
                        let d = ev.duration as i64;
                        dur_min = Some(dur_min.map_or(d, |m| m.min(d)));
                        dur_max = Some(dur_max.map_or(d, |m| m.max(d)));
                        dur_sum += d;
                        if ev.int_max.is_finite() {
                            let a64 = ev.int_max.abs();
                            max_abs_f64 = Some(max_abs_f64.map_or(a64, |m| m.max(a64)));
                        }
                        let v32 = ev.int_max as f32;
                        if v32.is_finite() {
                            let a32 = (v32 as f64).abs();
                            max_abs_f32 = Some(max_abs_f32.map_or(a32, |m| m.max(a32)));
                        }
                        if let (Some(dy), Some(acc)) = (det_years, year_acc.as_mut()) {
                            if ev.index_start >= 0 {
                                if let Some(&yr) = dy.get(ev.index_start as usize) {
                                    acc.add(yr);
                                }
                            }
                        }
                    }
                    count += evs.len() as i64;
                    cur += 1;
                }
            }
            pe.grid_offsets[total_grid_pixels] = count;

            let mut category_counts = Vec::new();
            for c in -128i16..=127i16 {
                let ci = c as i8;
                let cnt = cat_counts[(ci as u8) as usize];
                if cnt > 0 {
                    category_counts.push((ci, cnt));
                }
            }
            let summary = TileSummary {
                n_events: count,
                n_high,
                n_low,
                category_counts,
                start_year_counts: year_acc.map(YearCounter::into_sorted_vec),
                dur_min,
                dur_max,
                dur_sum,
                max_abs_intensity: max_abs_f64,
                max_abs_intensity_f32: max_abs_f32,
            };
            (pe, summary)
        }

        fn packed_to_pydict<'py>(py: Python<'py>, pe: PackedEvents) -> PyResult<Bound<'py, PyDict>> {
            let d = PyDict::new(py);
            $(d.set_item(stringify!($field), PyArray1::from_vec(py, pe.$field))?;)*
            d.set_item("grid_offsets", PyArray1::from_vec(py, pe.grid_offsets))?;
            Ok(d)
        }
    };
}

define_packed_events! {
    pixel_idx: i64,
    event_type: i8,
    index_start: i32,
    index_peak: i32,
    index_end: i32,
    duration: i32,
    int_max: f64,
    int_mean: f64,
    int_std: f64,
    int_var: f64,
    int_cum: f64,
    int_max_rel_thresh: f64,
    int_mean_rel_thresh: f64,
    int_cum_rel_thresh: f64,
    rate_onset: f64,
    rate_decline: f64,
    category_max: i8,
    p_moderate: f64,
    p_strong: f64,
    p_severe: f64,
    p_extreme: f64,
    truncated_start: bool,
    truncated_end: bool,
    near_lower_bound: bool,
}

#[derive(Clone, Copy)]
struct TileFlags {
    event_mode: EventMode,
    clim_stride: usize,
    clim: bool,
    hi: bool,
    lo: bool,
    n_valid: bool,
    trend: bool,
    intensity: bool,
    intensity_high: bool,
    intensity_low: bool,
    daily_cat: bool,
    event_cat: bool,
}

impl TileFlags {
    fn ts_only(event_mode: EventMode, intensity: bool, daily_cat: bool, event_cat: bool) -> Self {
        let is_both = intensity && matches!(event_mode, EventMode::Both);
        Self {
            event_mode,
            clim_stride: 0,
            clim: false,
            hi: false,
            lo: false,
            n_valid: false,
            trend: false,
            intensity,
            intensity_high: is_both,
            intensity_low: is_both,
            daily_cat,
            event_cat,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn with_clim(
        event_mode: EventMode,
        clim_stride: usize,
        return_clim: bool,
        return_valid_count: bool,
        trend: bool,
        intensity: bool,
        daily_cat: bool,
        event_cat: bool,
    ) -> Self {
        let is_both = intensity && matches!(event_mode, EventMode::Both);
        Self {
            event_mode,
            clim_stride,
            clim: return_clim,
            hi: return_clim && matches!(event_mode, EventMode::High | EventMode::Both),
            lo: return_clim && matches!(event_mode, EventMode::Low | EventMode::Both),
            n_valid: return_valid_count,
            trend,
            intensity,
            intensity_high: is_both,
            intensity_low: is_both,
            daily_cat,
            event_cat,
        }
    }
}

struct PixelOuts<'a> {
    clim: Option<&'a mut [f64]>,
    hi: Option<&'a mut [f64]>,
    lo: Option<&'a mut [f64]>,
    n_valid: Option<&'a mut [i32]>,
    trend: Option<&'a mut [f64]>,
    intensity: Option<&'a mut [f64]>,
    intensity_high: Option<&'a mut [f64]>,
    intensity_low: Option<&'a mut [f64]>,
    daily_cat: Option<&'a mut [i8]>,
    event_cat: Option<&'a mut [i8]>,
}

struct TileOutBufs {
    packed: PackedEvents,
    summary: TileSummary,
    clim: Vec<f64>,
    hi: Vec<f64>,
    lo: Vec<f64>,
    n_valid: Vec<i32>,
    trend: Vec<f64>,
    intensity: Vec<f64>,
    intensity_high: Vec<f64>,
    intensity_low: Vec<f64>,
    daily_cat: Vec<i8>,
    event_cat: Vec<i8>,
    crossed_threshold_steps: u64,
    degenerate_threshold_steps: u64,
}

/// Single shared Rayon tile executor used by all 3 compiled plan classes.
#[allow(clippy::too_many_arguments)]
fn run_tile_parallel<S, I, F>(
    n_active: usize,
    n_det: usize,
    total_grid_pixels: usize,
    active_idx: &[i64],
    det_years: Option<&[i32]>,
    flags: TileFlags,
    run_when_empty_det: bool,
    init_scratch: I,
    per_pixel: F,
) -> TileOutBufs
where
    I: Fn() -> S + Sync + Send,
    F: Fn(&mut S, usize, PixelOuts<'_>, &mut DetectDiagnostics) -> Vec<EventRecord> + Sync + Send,
{
    let mut clim = if flags.clim {
        vec![f64::NAN; n_active * flags.clim_stride]
    } else {
        Vec::new()
    };
    let mut hi = if flags.hi {
        vec![f64::NAN; n_active * flags.clim_stride]
    } else {
        Vec::new()
    };
    let mut lo = if flags.lo {
        vec![f64::NAN; n_active * flags.clim_stride]
    } else {
        Vec::new()
    };
    let mut n_valid = if flags.n_valid {
        vec![0i32; n_active * flags.clim_stride]
    } else {
        Vec::new()
    };
    let mut trend = if flags.trend {
        vec![f64::NAN; n_active * 3]
    } else {
        Vec::new()
    };
    let mut intensity = if flags.intensity {
        vec![f64::NAN; n_active * n_det]
    } else {
        Vec::new()
    };
    let mut intensity_high = if flags.intensity_high {
        vec![f64::NAN; n_active * n_det]
    } else {
        Vec::new()
    };
    let mut intensity_low = if flags.intensity_low {
        vec![f64::NAN; n_active * n_det]
    } else {
        Vec::new()
    };
    let mut daily_cat = if flags.daily_cat {
        vec![CATEGORY_MISSING; n_active * n_det]
    } else {
        Vec::new()
    };
    let mut event_cat = if flags.event_cat {
        vec![CATEGORY_MISSING; n_active * n_det]
    } else {
        Vec::new()
    };
    let crossed_total = AtomicU64::new(0);
    let degenerate_total = AtomicU64::new(0);

    let per_pixel_events: Vec<Vec<EventRecord>> =
        if n_active > 0 && (n_det > 0 || run_when_empty_det) {
            let s_slots = opt_chunks_mut(&mut clim, flags.clim_stride, n_active);
            let h_slots = opt_chunks_mut(&mut hi, flags.clim_stride, n_active);
            let l_slots = opt_chunks_mut(&mut lo, flags.clim_stride, n_active);
            let nv_slots = opt_chunks_mut(&mut n_valid, flags.clim_stride, n_active);
            let t_slots = opt_chunks_mut(&mut trend, 3, n_active);
            let i_slots = opt_chunks_mut(&mut intensity, n_det, n_active);
            let ih_slots = opt_chunks_mut(&mut intensity_high, n_det, n_active);
            let il_slots = opt_chunks_mut(&mut intensity_low, n_det, n_active);
            let d_slots = opt_chunks_mut(&mut daily_cat, n_det, n_active);
            let e_slots = opt_chunks_mut(&mut event_cat, n_det, n_active);

            s_slots
                .into_par_iter()
                .zip(h_slots.into_par_iter())
                .zip(l_slots.into_par_iter())
                .zip(nv_slots.into_par_iter())
                .zip(t_slots.into_par_iter())
                .zip(i_slots.into_par_iter())
                .zip(ih_slots.into_par_iter())
                .zip(il_slots.into_par_iter())
                .zip(d_slots.into_par_iter())
                .zip(e_slots.into_par_iter())
                .enumerate()
                .map_init(
                    init_scratch,
                    |scratch, (p, (((((((((s, h), l), nv), tr), i), ih), il), dc), ec))| {
                        let mut diag = DetectDiagnostics::default();
                        let evs = per_pixel(
                            scratch,
                            p,
                            PixelOuts {
                                clim: s,
                                hi: h,
                                lo: l,
                                n_valid: nv,
                                trend: tr,
                                intensity: i,
                                intensity_high: ih,
                                intensity_low: il,
                                daily_cat: dc,
                                event_cat: ec,
                            },
                            &mut diag,
                        );
                        if diag.crossed_threshold_steps > 0 {
                            crossed_total
                                .fetch_add(diag.crossed_threshold_steps, Ordering::Relaxed);
                        }
                        if diag.degenerate_threshold_steps > 0 {
                            degenerate_total
                                .fetch_add(diag.degenerate_threshold_steps, Ordering::Relaxed);
                        }
                        evs
                    },
                )
                .collect()
        } else {
            vec![Vec::new(); n_active]
        };

    let (packed, summary) = pack_events(per_pixel_events, total_grid_pixels, active_idx, det_years);
    TileOutBufs {
        packed,
        summary,
        clim,
        hi,
        lo,
        n_valid,
        trend,
        intensity,
        intensity_high,
        intensity_low,
        daily_cat,
        event_cat,
        crossed_threshold_steps: crossed_total.into_inner(),
        degenerate_threshold_steps: degenerate_total.into_inner(),
    }
}

fn vec_to_opt_array2<'py, T: numpy::Element>(
    py: Python<'py>,
    flat: Vec<T>,
    shape: (usize, usize),
    enabled: bool,
) -> PyResult<Py<PyAny>> {
    if !enabled {
        return Ok(py.None());
    }
    let a =
        Array2::from_shape_vec(shape, flat).map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(a.into_pyarray(py).into_any().unbind())
}

fn vec_to_opt_array3<'py, T: numpy::Element>(
    py: Python<'py>,
    flat: Vec<T>,
    shape: (usize, usize, usize),
    enabled: bool,
) -> PyResult<Py<PyAny>> {
    if !enabled {
        return Ok(py.None());
    }
    let a =
        Array3::from_shape_vec(shape, flat).map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(a.into_pyarray(py).into_any().unbind())
}

impl TileOutBufs {
    fn into_pydict<'py>(
        self,
        py: Python<'py>,
        n_active: usize,
        n_det: usize,
        flags: TileFlags,
        clim_3d_years: Option<usize>,
        year_len: usize,
    ) -> PyResult<Bound<'py, PyDict>> {
        let out = PyDict::new(py);
        out.set_item("events", packed_to_pydict(py, self.packed)?)?;
        out.set_item("tile_summary", summary_to_pydict(py, self.summary)?)?;
        let int_obj = vec_to_opt_array2(py, self.intensity, (n_active, n_det), flags.intensity)?;
        out.set_item("intensity_ts", int_obj.clone_ref(py))?;
        let hi_obj = if flags.intensity_high {
            vec_to_opt_array2(py, self.intensity_high, (n_active, n_det), true)?
        } else if flags.intensity && matches!(flags.event_mode, EventMode::High) {
            int_obj.clone_ref(py)
        } else {
            py.None()
        };
        let lo_obj = if flags.intensity_low {
            vec_to_opt_array2(py, self.intensity_low, (n_active, n_det), true)?
        } else if flags.intensity && matches!(flags.event_mode, EventMode::Low) {
            int_obj
        } else {
            py.None()
        };
        out.set_item("intensity_high_ts", hi_obj)?;
        out.set_item("intensity_low_ts", lo_obj)?;
        out.set_item(
            "daily_category_ts",
            vec_to_opt_array2(py, self.daily_cat, (n_active, n_det), flags.daily_cat)?,
        )?;
        out.set_item(
            "event_category_ts",
            vec_to_opt_array2(py, self.event_cat, (n_active, n_det), flags.event_cat)?,
        )?;

        if flags.clim_stride > 0 {
            if let Some(n_uy) = clim_3d_years {
                out.set_item(
                    "clim",
                    vec_to_opt_array3(py, self.clim, (n_active, n_uy, year_len), flags.clim)?,
                )?;
                out.set_item(
                    "thresh_high",
                    vec_to_opt_array3(py, self.hi, (n_active, n_uy, year_len), flags.hi)?,
                )?;
                out.set_item(
                    "thresh_low",
                    vec_to_opt_array3(py, self.lo, (n_active, n_uy, year_len), flags.lo)?,
                )?;
                out.set_item(
                    "n_valid",
                    vec_to_opt_array3(
                        py,
                        self.n_valid,
                        (n_active, n_uy, year_len),
                        flags.n_valid,
                    )?,
                )?;
            } else {
                out.set_item(
                    "clim",
                    vec_to_opt_array2(py, self.clim, (n_active, year_len), flags.clim)?,
                )?;
                out.set_item(
                    "thresh_high",
                    vec_to_opt_array2(py, self.hi, (n_active, year_len), flags.hi)?,
                )?;
                out.set_item(
                    "thresh_low",
                    vec_to_opt_array2(py, self.lo, (n_active, year_len), flags.lo)?,
                )?;
                out.set_item(
                    "n_valid",
                    vec_to_opt_array2(py, self.n_valid, (n_active, year_len), flags.n_valid)?,
                )?;
            }
        }
        if flags.trend {
            out.set_item(
                "trend",
                vec_to_opt_array2(py, self.trend, (n_active, 3), true)?,
            )?;
        }
        out.set_item("crossed_threshold_steps", self.crossed_threshold_steps)?;
        out.set_item(
            "degenerate_threshold_steps",
            self.degenerate_threshold_steps,
        )?;
        Ok(out)
    }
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
            None => det_slice_start.checked_add(d_doys_vec.len()).ok_or_else(|| {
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
                    .zip(nv_slots.into_par_iter())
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
                    .zip(nv_slots.into_par_iter())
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

    #[pyo3(signature = (clim_data, det_data, active_pixel_indices, total_grid_pixels, *, return_clim=false, return_valid_count=false, return_intensity_ts=false, return_daily_category_ts=false, return_event_category_ts=false, clim_slice_start=None, clim_slice_stop=None, indexed_rows=false))]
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

    #[pyo3(signature = (full_data, active_pixel_indices, total_grid_pixels, *, return_clim=false, return_valid_count=false, return_intensity_ts=false, return_daily_category_ts=false, return_event_category_ts=false, indexed_rows=false))]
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
                    .zip(nv_slots.into_par_iter())
                    .enumerate()
                    .for_each_init(
                        || {
                            (
                                ClimatologyScratch::new(yl),
                                MovingScratch::default(),
                                Vec::<f64>::with_capacity(self.n_clim),
                            )
                        },
                        |(clim_sc, mov_sc, row_buf), (p, (((so, ho), lo), mut nvo))| {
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
                                mov_sc,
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

    #[pyo3(signature = (clim_data, det_data, active_pixel_indices, total_grid_pixels, *, return_clim=false, return_valid_count=false, return_intensity_ts=false, return_daily_category_ts=false, return_event_category_ts=false, det_slice_start=None, det_slice_stop=None, indexed_rows=false))]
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
                        MovingScratch::default(),
                        vec![f64::NAN; n_det],
                        vec![f64::NAN; n_det],
                        vec![f64::NAN; n_det],
                        Vec::with_capacity(n_det),
                        Vec::with_capacity(self.n_clim),
                        Vec::with_capacity(dbuf_cap),
                    )
                },
                |(clim_sc, mov_sc, st, ht, lt, pad, cbuf, dbuf), p, mut outs, diag| {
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
                        mov_sc,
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

    #[pyo3(signature = (det_data, seas_ts, thresh_high_ts, thresh_low_ts, active_pixel_indices, total_grid_pixels, *, return_intensity_ts=false, return_daily_category_ts=false, return_event_category_ts=false))]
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
                        Some(diag),
                    )
                },
            )
        });
        bufs.into_pydict(py, n_active, n_det, flags, None, 0)
    }

    #[pyo3(signature = (det_data, seas_doy, thresh_high_doy, thresh_low_doy, active_pixel_indices, total_grid_pixels, *, return_intensity_ts=false, return_daily_category_ts=false, return_event_category_ts=false))]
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
                        Some(diag),
                    )
                },
            )
        });
        bufs.into_pydict(py, n_active, n_det, flags, None, 0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mk_event(
        pixel_idx: i64,
        event_type: i8,
        index_start: i32,
        duration: i32,
        int_max: f64,
        category_max: i8,
    ) -> EventRecord {
        EventRecord {
            pixel_idx,
            event_type,
            index_start,
            index_peak: index_start,
            index_end: index_start + duration - 1,
            duration,
            int_max,
            int_mean: int_max,
            int_std: 0.0,
            int_var: 0.0,
            int_cum: int_max * (duration as f64),
            int_max_rel_thresh: 1.0,
            int_mean_rel_thresh: 1.0,
            int_cum_rel_thresh: duration as f64,
            rate_onset: 0.0,
            rate_decline: 0.0,
            category_max,
            p_moderate: 100.0,
            p_strong: 0.0,
            p_severe: 0.0,
            p_extreme: 0.0,
            truncated_start: false,
            truncated_end: false,
            near_lower_bound: false,
        }
    }

    #[test]
    fn pack_events_inline_summary_both_and_empty() {
        let det_years = vec![2001, 2001, 2002, 2003, 2003];
        let per_px = vec![
            vec![
                mk_event(1, 1, 0, 6, 3.123456789, 2),
                mk_event(1, -1, 2, 10, -4.5, 3),
            ],
            vec![],
            vec![mk_event(4, 1, 4, 5, 2.0, 1)],
        ];
        let (packed, summary) = pack_events(per_px, 6, &[1, 3, 4], Some(&det_years));
        assert_eq!(packed.grid_offsets, vec![0, 0, 2, 2, 2, 3, 3]);
        assert_eq!(summary.n_events, 3);
        assert_eq!(summary.n_high, 2);
        assert_eq!(summary.n_low, 1);
        assert_eq!(summary.category_counts, vec![(1, 1), (2, 1), (3, 1)]);
        assert_eq!(
            summary.start_year_counts,
            Some(vec![(2001, 1), (2002, 1), (2003, 1)])
        );
        assert_eq!(summary.dur_min, Some(5));
        assert_eq!(summary.dur_max, Some(10));
        assert_eq!(summary.dur_sum, 21);
        assert_eq!(summary.max_abs_intensity, Some(4.5));
        assert_eq!(summary.max_abs_intensity_f32, Some(4.5));

        // Empty tile
        let (pe_empty, sum_empty) = pack_events(vec![], 4, &[], Some(&det_years));
        assert_eq!(pe_empty.grid_offsets, vec![0, 0, 0, 0, 0]);
        assert_eq!(sum_empty.n_events, 0);
        assert_eq!(sum_empty.dur_min, None);
        assert_eq!(sum_empty.dur_max, None);
        assert_eq!(sum_empty.max_abs_intensity, None);
        assert_eq!(sum_empty.start_year_counts, Some(vec![]));

        // Sparse YearCounter (span > 4096) + f64 vs f32 peak difference, f32 overflow (1e40), and NaN
        let sparse_years = vec![100, 5000, 9999];
        let per_sparse = vec![vec![
            mk_event(0, 1, 0, 5, 3.123456789, 2),
            mk_event(0, 1, 1, 6, 1e40, 4), // finite in f64, +inf in f32
            mk_event(0, -1, 2, 7, f64::NAN, 1),
        ]];
        let (_, s_sp) = pack_events(per_sparse, 1, &[0], Some(&sparse_years));
        assert_eq!(s_sp.start_year_counts, Some(vec![(100, 1), (5000, 1), (9999, 1)]));
        assert_eq!(s_sp.max_abs_intensity, Some(1e40));
        assert_eq!(s_sp.max_abs_intensity_f32, Some((3.123456789f64 as f32) as f64));
    }
}
