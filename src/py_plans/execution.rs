//! Parallel tile execution and output buffers.
use super::events::{pack_events, packed_to_pydict, summary_to_pydict, PackedEvents, TileSummary};
use crate::baseline::{ClimatologyScratch, DetrendScratch};
use crate::compat::EventMode;
use crate::detect::{DetectDiagnostics, EventRecord, CATEGORY_MISSING};
use numpy::ndarray::{Array2, Array3};
use numpy::IntoPyArray;
use pyo3::exceptions::{PyMemoryError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;
use rayon::prelude::*;
use std::sync::atomic::{AtomicU64, Ordering};
/// Split a flat per-tile output buffer into per-pixel mutable slices (or `None` when disabled).
pub(super) fn opt_chunks_mut<T: Send>(
    buf: &mut [T],
    chunk_len: usize,
    n_active: usize,
) -> impl IndexedParallelIterator<Item = Option<&mut [T]>> {
    let empty = if buf.is_empty() { n_active } else { 0 };
    buf.par_chunks_mut(chunk_len.max(1))
        .map(Some)
        .chain((0..empty).into_par_iter().map(|_| None))
}

#[derive(Clone, Copy)]
pub(super) struct TileFlags {
    event_mode: EventMode,
    clim_stride: usize,
    clim: bool,
    hi: bool,
    lo: bool,
    n_valid: bool,
    trend: bool,
    pub(super) replay: bool,
    intensity: bool,
    intensity_high: bool,
    intensity_low: bool,
    daily_cat: bool,
    event_cat: bool,
    diagnostics: bool,
}

impl TileFlags {
    pub(super) fn ts_only(
        event_mode: EventMode,
        intensity: bool,
        daily_cat: bool,
        event_cat: bool,
        diagnostics: bool,
    ) -> Self {
        let is_both = intensity && matches!(event_mode, EventMode::Both);
        Self {
            event_mode,
            clim_stride: 0,
            clim: false,
            hi: false,
            lo: false,
            n_valid: false,
            trend: false,
            replay: false,
            intensity,
            intensity_high: is_both,
            intensity_low: is_both,
            daily_cat,
            event_cat,
            diagnostics,
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn with_clim(
        event_mode: EventMode,
        clim_stride: usize,
        return_clim: bool,
        return_valid_count: bool,
        trend: bool,
        intensity: bool,
        daily_cat: bool,
        event_cat: bool,
        diagnostics: bool,
    ) -> Self {
        Self {
            clim_stride,
            clim: return_clim,
            hi: return_clim && matches!(event_mode, EventMode::High | EventMode::Both),
            lo: return_clim && matches!(event_mode, EventMode::Low | EventMode::Both),
            n_valid: return_valid_count,
            trend,
            ..Self::ts_only(event_mode, intensity, daily_cat, event_cat, diagnostics)
        }
    }
}

/// Column order for the floating-point replay parameters in each active row.
const TREND_FIELDS: [&str; 6] = [
    "trend_t_mean",
    "trend_scale",
    "trend_a1",
    "trend_a2",
    "trend_u2_mean",
    "trend_fit_mean",
];

#[derive(Clone, Copy, Default)]
pub(super) struct ReplayRow {
    params: [f64; TREND_FIELDS.len()],
    n_fit: i64,
    raw_quadratic: bool,
}

impl From<&DetrendScratch> for ReplayRow {
    fn from(scratch: &DetrendScratch) -> Self {
        let c = scratch.center;
        Self {
            params: [c.t_mean, c.scale, c.a1, c.a2, c.u2_mean, c.fit_mean],
            n_fit: c.n_fit as i64,
            raw_quadratic: c.raw_quadratic,
        }
    }
}

pub(super) fn export_replay(out: &Bound<'_, PyDict>, rows: &[ReplayRow]) -> PyResult<()> {
    let py = out.py();
    for (i, key) in TREND_FIELDS.iter().enumerate() {
        let column: Vec<_> = rows.iter().map(|row| row.params[i]).collect();
        out.set_item(*key, column.into_pyarray(py))?;
    }
    let counts: Vec<_> = rows.iter().map(|row| row.n_fit).collect();
    let raw: Vec<_> = rows.iter().map(|row| row.raw_quadratic).collect();
    out.set_item("trend_n_fit", counts.into_pyarray(py))?;
    out.set_item("trend_raw_quadratic", raw.into_pyarray(py))
}

pub(super) struct PixelOuts<'a> {
    pub(super) clim: Option<&'a mut [f64]>,
    pub(super) hi: Option<&'a mut [f64]>,
    pub(super) lo: Option<&'a mut [f64]>,
    pub(super) n_valid: Option<&'a mut [i32]>,
    pub(super) trend: Option<(&'a mut [f64], Option<&'a mut ReplayRow>)>,
    pub(super) intensity: Option<&'a mut [f64]>,
    pub(super) intensity_high: Option<&'a mut [f64]>,
    pub(super) intensity_low: Option<&'a mut [f64]>,
    pub(super) daily_cat: Option<&'a mut [i8]>,
    pub(super) event_cat: Option<&'a mut [i8]>,
    pub(super) fields: Option<(&'a mut [f64], &'a mut [i8])>,
}

pub(super) fn copy_clim_window(
    outs: &mut PixelOuts<'_>,
    offset: usize,
    year_len: usize,
    sc: &ClimatologyScratch,
) {
    let range = offset..offset + year_len;
    if let Some(dst) = &mut outs.clim {
        dst[range.clone()].copy_from_slice(&sc.seas);
    }
    if let Some(dst) = &mut outs.hi {
        dst[range.clone()].copy_from_slice(&sc.thresh_high);
    }
    if let Some(dst) = &mut outs.lo {
        dst[range.clone()].copy_from_slice(&sc.thresh_low);
    }
    if let Some(dst) = &mut outs.n_valid {
        dst[range].copy_from_slice(&sc.n_valid);
    }
}

// Carry allocation failures across Python::detach to the plans' shared conversion step.
pub(super) struct TileResult(PyResult<TileOutBufs>);

struct TileOutBufs {
    packed: PackedEvents,
    summary: TileSummary,
    clim: Vec<f64>,
    hi: Vec<f64>,
    lo: Vec<f64>,
    n_valid: Vec<i32>,
    trend: Vec<f64>,
    replay: Vec<ReplayRow>,
    intensity: Vec<f64>,
    intensity_high: Vec<f64>,
    intensity_low: Vec<f64>,
    daily_cat: Vec<i8>,
    event_cat: Vec<i8>,
    anomalies: Vec<f64>,
    bits: Vec<i8>,
    crossed_threshold_steps: u64,
    degenerate_threshold_steps: u64,
}

fn tile_capacity_error() -> PyErr {
    PyValueError::new_err("detection tile output exceeds buffer capacity")
}

fn reserve_tile_vec<T>(len: usize) -> PyResult<Vec<T>> {
    if len > isize::MAX as usize / size_of::<T>().max(1) {
        return Err(tile_capacity_error());
    }
    let mut buf = Vec::new();
    buf.try_reserve_exact(len)
        .map_err(|_| PyMemoryError::new_err("could not allocate detection tile output"))?;
    Ok(buf)
}

fn tile_buffer<T: Copy>(enabled: bool, rows: usize, stride: usize, fill: T) -> PyResult<Vec<T>> {
    if !enabled {
        return Ok(Vec::new());
    }
    let len = rows.checked_mul(stride).ok_or_else(tile_capacity_error)?;
    let mut buf = reserve_tile_vec(len)?;
    buf.resize(len, fill);
    Ok(buf)
}

/// Single shared Rayon tile executor used by all 3 compiled plan classes.
#[allow(clippy::too_many_arguments)]
pub(super) fn run_tile_parallel<S, I, F>(
    n_active: usize,
    n_det: usize,
    total_grid_pixels: usize,
    active_idx: &[i64],
    det_years: Option<&[i32]>,
    flags: TileFlags,
    run_when_empty_det: bool,
    init_scratch: I,
    per_pixel: F,
) -> TileResult
where
    I: Fn() -> S + Sync + Send,
    F: Fn(&mut S, usize, PixelOuts<'_>, &mut DetectDiagnostics) -> Vec<EventRecord> + Sync + Send,
{
    let run = || {
        let stride = flags.clim_stride;
        let anomaly_stride = if flags.diagnostics {
            n_det.checked_mul(2).ok_or_else(tile_capacity_error)?
        } else {
            0
        };
        let mut clim = tile_buffer(flags.clim, n_active, stride, f64::NAN)?;
        let mut hi = tile_buffer(flags.hi, n_active, stride, f64::NAN)?;
        let mut lo = tile_buffer(flags.lo, n_active, stride, f64::NAN)?;
        let mut n_valid = tile_buffer(flags.n_valid, n_active, stride, 0i32)?;
        let mut trend = tile_buffer(flags.trend, n_active, 3, f64::NAN)?;
        let mut replay = tile_buffer(flags.replay, n_active, 1, ReplayRow::default())?;
        let mut intensity = tile_buffer(flags.intensity, n_active, n_det, f64::NAN)?;
        let mut intensity_high = tile_buffer(flags.intensity_high, n_active, n_det, f64::NAN)?;
        let mut intensity_low = tile_buffer(flags.intensity_low, n_active, n_det, f64::NAN)?;
        let mut daily_cat = tile_buffer(flags.daily_cat, n_active, n_det, CATEGORY_MISSING)?;
        let mut event_cat = tile_buffer(flags.event_cat, n_active, n_det, CATEGORY_MISSING)?;
        let mut anomalies = tile_buffer(flags.diagnostics, n_active, anomaly_stride, f64::NAN)?;
        let mut bits = tile_buffer(flags.diagnostics, n_active, n_det, 0i8)?;
        let crossed_total = AtomicU64::new(0);
        let degenerate_total = AtomicU64::new(0);

        let mut per_pixel_events = reserve_tile_vec(n_active)?;
        if n_active > 0 && (n_det > 0 || run_when_empty_det) {
            let s_slots = opt_chunks_mut(&mut clim, flags.clim_stride, n_active);
            let h_slots = opt_chunks_mut(&mut hi, flags.clim_stride, n_active);
            let l_slots = opt_chunks_mut(&mut lo, flags.clim_stride, n_active);
            let nv_slots = opt_chunks_mut(&mut n_valid, flags.clim_stride, n_active);
            let t_slots = opt_chunks_mut(&mut trend, 3, n_active)
                .zip(opt_chunks_mut(&mut replay, 1, n_active))
                .map(|(tr, rows)| tr.map(|t| (t, rows.map(|r| &mut r[0]))));
            let i_slots = opt_chunks_mut(&mut intensity, n_det, n_active);
            let ih_slots = opt_chunks_mut(&mut intensity_high, n_det, n_active);
            let il_slots = opt_chunks_mut(&mut intensity_low, n_det, n_active);
            let d_slots = opt_chunks_mut(&mut daily_cat, n_det, n_active);
            let e_slots = opt_chunks_mut(&mut event_cat, n_det, n_active);

            let anomalies = opt_chunks_mut(&mut anomalies, anomaly_stride, n_active);
            let bits = opt_chunks_mut(&mut bits, n_det, n_active);
            (
                s_slots, h_slots, l_slots, nv_slots, t_slots, i_slots, ih_slots, il_slots, d_slots,
                e_slots, anomalies, bits,
            )
                .into_par_iter()
                .enumerate()
                .map_init(
                    init_scratch,
                    |scratch, (p, (s, h, l, nv, tr, i, ih, il, dc, ec, anomalies, bits))| {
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
                                fields: anomalies.zip(bits),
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
                .collect_into_vec(&mut per_pixel_events);
        } else {
            per_pixel_events.resize_with(n_active, Vec::new);
        }

        let (packed, summary) =
            pack_events(per_pixel_events, total_grid_pixels, active_idx, det_years);
        Ok(TileOutBufs {
            packed,
            summary,
            clim,
            hi,
            lo,
            n_valid,
            trend,
            replay,
            intensity,
            intensity_high,
            intensity_low,
            daily_cat,
            event_cat,
            anomalies,
            bits,
            crossed_threshold_steps: crossed_total.into_inner(),
            degenerate_threshold_steps: degenerate_total.into_inner(),
        })
    };
    TileResult(run())
}

pub(super) fn vec_to_opt_array2<'py, T: numpy::Element>(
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

pub(super) fn vec_to_opt_array3<'py, T: numpy::Element>(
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

impl TileResult {
    pub(super) fn into_pydict<'py>(
        self,
        py: Python<'py>,
        n_active: usize,
        n_det: usize,
        flags: TileFlags,
        clim_3d_years: Option<usize>,
        year_len: usize,
    ) -> PyResult<Bound<'py, PyDict>> {
        self.0?
            .into_pydict(py, n_active, n_det, flags, clim_3d_years, year_len)
    }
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

        if flags.diagnostics {
            out.set_item(
                "anomalies",
                vec_to_opt_array3(py, self.anomalies, (n_active, 2, n_det), true)?,
            )?;
            out.set_item(
                "diagnostic_bits",
                vec_to_opt_array2(py, self.bits, (n_active, n_det), true)?,
            )?;
        }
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
                    vec_to_opt_array3(py, self.n_valid, (n_active, n_uy, year_len), flags.n_valid)?,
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
        if flags.replay {
            export_replay(&out, &self.replay)?;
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

#[test]
fn rejects_oversized_detection_buffers() {
    assert!(tile_buffer(true, usize::MAX, 2, 0i8).is_err());
    assert!(tile_buffer(true, isize::MAX as usize / 8 + 1, 1, f64::NAN).is_err());
    assert!(tile_buffer(false, usize::MAX, 2, 0i8).unwrap().is_empty());
    let flags = TileFlags::ts_only(EventMode::High, false, false, false, true);
    let result = run_tile_parallel(
        1,
        usize::MAX,
        1,
        &[0],
        None,
        flags,
        false,
        || (),
        |_, _, _, _| unreachable!(),
    );
    assert!(result.0.is_err());
}
