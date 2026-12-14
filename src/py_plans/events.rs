//! Columnar event packing and tile summaries.
use crate::detect::EventRecord;
use numpy::PyArray1;
use pyo3::prelude::*;
use pyo3::types::PyDict;
use std::collections::BTreeMap;
pub(super) struct TileSummary {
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

pub(super) fn summary_to_pydict<'py>(
    py: Python<'py>,
    s: TileSummary,
) -> PyResult<Bound<'py, PyDict>> {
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
        pub(super) struct PackedEvents {
            $($field: Vec<$ty>,)*
            grid_offsets: Vec<i64>,
        }

        pub(super) fn pack_events(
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

        pub(super) fn packed_to_pydict<'py>(py: Python<'py>, pe: PackedEvents) -> PyResult<Bound<'py, PyDict>> {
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
        assert_eq!(
            s_sp.start_year_counts,
            Some(vec![(100, 1), (5000, 1), (9999, 1)])
        );
        assert_eq!(s_sp.max_abs_intensity, Some(1e40));
        assert_eq!(
            s_sp.max_abs_intensity_f32,
            Some((3.123456789f64 as f32) as f64)
        );
    }
}
