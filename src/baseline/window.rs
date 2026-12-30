//! Window plan construction and compressed run helpers for DOY climatology sampling.

use std::collections::hash_map::Entry;
use std::collections::HashMap;
use std::sync::Arc;

use crate::compat::Feb29Mode;

use super::{SampleRef, WindowPlan, WindowSamples};

/// Build a reusable `WindowPlan` once from calendar arrays before parallel pixel processing.
///
/// - `clim_years`: year integer for each climatology time step
/// - `clim_doys`: 1-based DOY (`1..=year_len`). In 366-day leap-aligned Gregorian calendars,
///   non-leap years skip DOY 60 (Feb 28 = 59, Mar 1 = 61) and leap years have Feb 29 = 60.
/// - `clim_in_period`: 1 if step belongs to the nominal climatology period, 0 if buffer-only.
pub fn build_window_plan(
    clim_years: &[i32],
    clim_doys: &[u16],
    clim_in_period: &[u8],
    year_len: usize,
    window_half_width: usize,
    feb29_mode: Feb29Mode,
) -> WindowPlan {
    let n = clim_doys.len();
    let effective_mode = if year_len != 366 {
        Feb29Mode::WindowDirect
    } else {
        feb29_mode
    };

    match effective_mode {
        Feb29Mode::Interp5961 | Feb29Mode::WindowDirect => {
            let interp_feb29_after = effective_mode == Feb29Mode::Interp5961;
            let mut runs = vec![Vec::new(); year_len];
            let mut expected = vec![0usize; year_len];
            let mut positions = vec![Vec::new(); year_len];
            for t in 0..n {
                if clim_in_period[t] != 0 {
                    let d = clim_doys[t] as usize;
                    if (1..=year_len).contains(&d) {
                        positions[d - 1].push(t);
                    }
                }
            }

            for d_zero in 0..year_len {
                let d_one = (d_zero + 1) as u16;
                if interp_feb29_after && d_one == 60 {
                    continue;
                }
                let matches = &positions[d_zero];
                if !matches.is_empty() {
                    let mut list: Vec<(u32, u16)> = Vec::new();
                    let mut total = 0usize;
                    let mut emit = |start: usize, end: usize| {
                        total += end - start;
                        let mut cur = start;
                        let mut rem = end - start;
                        while rem > 0 {
                            let chunk = rem.min(u16::MAX as usize);
                            list.push((cur as u32, chunk as u16));
                            cur += chunk;
                            rem -= chunk;
                        }
                    };
                    let mut merged: Option<(usize, usize)> = None;
                    for &t in matches {
                        let lo = t.saturating_sub(window_half_width);
                        let hi = t.saturating_add(window_half_width).min(n - 1) + 1;
                        match &mut merged {
                            Some((_, end)) if lo <= *end => *end = (*end).max(hi),
                            Some(_) => {
                                let (start, end) = merged.replace((lo, hi)).unwrap();
                                emit(start, end);
                            }
                            None => merged = Some((lo, hi)),
                        }
                    }
                    if let Some((start, end)) = merged {
                        emit(start, end);
                    }
                    runs[d_zero] = list;
                    expected[d_zero] = total;
                }
            }
            WindowPlan {
                year_len,
                samples: WindowSamples::DirectRuns { runs, expected },
                interp_feb29_after,
            }
        }
        Feb29Mode::OliverMatrix => {
            // Replicates ecjoliver/marineHeatWaves:
            // Build (n_years, 366) grid over clim_in_period years, fill non-leap Feb 29 as
            // 0.5*(Feb 28 + Mar 1), wrap +/- W circularly over 0..366 per year, and interpolate
            // DOY 60 from DOY 59 & 61 after computing raw clim/thresh.
            let mut year_map: HashMap<i32, usize> = HashMap::new();
            let mut years_order: Vec<i32> = Vec::new();
            for t in 0..n {
                if clim_in_period[t] != 0 {
                    let y = clim_years[t];
                    if let Entry::Vacant(e) = year_map.entry(y) {
                        e.insert(years_order.len());
                        years_order.push(y);
                    }
                }
            }
            let ny = years_order.len();
            let mut grid: Vec<Option<SampleRef>> = vec![None; ny * 366];
            for t in 0..n {
                if clim_in_period[t] != 0 {
                    let yi = year_map[&clim_years[t]];
                    let d_zero = (clim_doys[t] as usize).saturating_sub(1);
                    if d_zero < 366 {
                        grid[yi * 366 + d_zero] = Some(SampleRef::Direct(t as u32));
                    }
                }
            }
            // Fill non-leap Feb 29 (index 59) as average of Feb 28 (58) and Mar 1 (60)
            for yi in 0..ny {
                let row = &mut grid[yi * 366..(yi + 1) * 366];
                if row[59].is_none() {
                    if let (Some(SampleRef::Direct(a)), Some(SampleRef::Direct(b))) =
                        (row[58], row[60])
                    {
                        row[59] = Some(SampleRef::Avg(a, b));
                    }
                }
            }
            WindowPlan {
                year_len: 366,
                samples: WindowSamples::OliverMatrix {
                    grid,
                    n_years: ny,
                    window_half_width,
                },
                interp_feb29_after: true,
            }
        }
        Feb29Mode::HeatwaveRSeries => {
            let refs = heatwaver_axis(clim_years, clim_doys);
            heatwaver_window(&refs, clim_doys, clim_in_period, window_half_width)
        }
    }
}

pub(super) fn heatwaver_axis_len(years: &[i32], doys: &[u16]) -> usize {
    doys.len() + synthetic_days(years, doys).count()
}

fn synthetic_days<'a>(years: &'a [i32], doys: &'a [u16]) -> impl Iterator<Item = usize> + 'a {
    doys.windows(2)
        .enumerate()
        .filter_map(move |(t, pair)| (pair == [59, 61] && years[t] == years[t + 1]).then_some(t))
}

/// Synthetic Feb 29 values depend only on the calendar, never on the moving period.
pub(super) fn heatwaver_axis(clim_years: &[i32], clim_doys: &[u16]) -> Arc<Vec<SampleRef>> {
    let n = clim_doys.len();
    let mut expanded_refs = Vec::with_capacity(heatwaver_axis_len(clim_years, clim_doys));
    let mut synthetic = synthetic_days(clim_years, clim_doys).peekable();

    for t in 0..n {
        expanded_refs.push(SampleRef::Direct(t as u32));

        // If this step is Feb 28 (DOY 59) and the next step is Mar 1 (DOY 61) of the SAME year,
        // insert synthetic Feb 29 (DOY 60).
        if synthetic.next_if_eq(&t).is_some() {
            expanded_refs.push(SampleRef::Avg(t as u32, (t + 1) as u32));
        }
    }
    Arc::new(expanded_refs)
}

pub(super) fn heatwaver_window(
    expanded_refs: &Arc<Vec<SampleRef>>,
    clim_doys: &[u16],
    clim_in_period: &[u8],
    window_half_width: usize,
) -> WindowPlan {
    let m = expanded_refs.len();
    let mut positions = vec![Vec::new(); 366];
    for (pos, &sample) in expanded_refs.iter().enumerate() {
        // DOY 60 is interpolated after sampling. Synthetic values still
        // participate in the non-wrapping windows around other days.
        let SampleRef::Direct(index) = sample else {
            continue;
        };
        let t = index as usize;
        let d = clim_doys[t] as usize;
        if clim_in_period[t] != 0 && (1..=366).contains(&d) {
            positions[d - 1].push(pos);
        }
    }
    let mut runs = vec![Vec::new(); 366];
    let mut expected = vec![0usize; 366];
    for d_zero in 0..366 {
        if d_zero == 59 {
            continue;
        }
        let mut total = 0usize;
        let mut merged: Option<(usize, usize)> = None;
        let mut emit = |start: usize, end: usize, list: &mut Vec<(u32, u32)>| {
            total += end - start;
            list.push((start as u32, (end - start) as u32));
        };
        for &pos in &positions[d_zero] {
            let lo = pos.saturating_sub(window_half_width);
            let hi = pos.saturating_add(window_half_width).min(m - 1) + 1;
            match &mut merged {
                Some((_, end)) if lo <= *end => *end = (*end).max(hi),
                Some(_) => {
                    let (start, end) = merged.replace((lo, hi)).unwrap();
                    emit(start, end, &mut runs[d_zero]);
                }
                None => merged = Some((lo, hi)),
            }
        }
        if let Some((start, end)) = merged {
            emit(start, end, &mut runs[d_zero]);
        }
        expected[d_zero] = total;
    }
    WindowPlan {
        year_len: 366,
        samples: WindowSamples::HeatwaveRSeries {
            refs: Arc::clone(expanded_refs),
            runs,
            expected,
        },
        interp_feb29_after: true,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::baseline::{compute_pixel_climatology_into, ClimatologyScratch};
    use crate::compat::{CompatConfig, ThresholdMethod};

    fn gregorian_axis(n_years: usize) -> (Vec<i32>, Vec<u16>, Vec<u8>) {
        let month_days = [31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31];
        let mut years = Vec::new();
        let mut doys = Vec::new();
        for year in 1999..1999 + n_years as i32 {
            let leap = year % 4 == 0 && (year % 100 != 0 || year % 400 == 0);
            let mut doy = 0u16;
            for (month, &days) in month_days.iter().enumerate() {
                for _ in 0..days + usize::from(leap && month == 1) {
                    doy += 1;
                    years.push(year);
                    doys.push(doy + u16::from(!leap && doy >= 60));
                }
            }
        }
        let mask = vec![1; years.len()];
        (years, doys, mask)
    }

    fn naive_plan(years: &[i32], doys: &[u16], in_period: &[u8], half: usize) -> WindowPlan {
        let mut refs = Vec::new();
        let mut expanded_doys = Vec::new();
        let mut expanded_mask = Vec::new();
        for t in 0..doys.len() {
            refs.push(SampleRef::Direct(t as u32));
            expanded_doys.push(doys[t]);
            expanded_mask.push(in_period[t]);
            if doys[t] == 59 && t + 1 < doys.len() && doys[t + 1] == 61 && years[t] == years[t + 1]
            {
                refs.push(SampleRef::Avg(t as u32, (t + 1) as u32));
                expanded_doys.push(60);
                expanded_mask.push(in_period[t] & in_period[t + 1]);
            }
        }
        let mut samples = vec![Vec::new(); 366];
        let mut included = vec![false; refs.len()];
        for d in 1..=366u16 {
            if d == 60 {
                continue;
            }
            included.fill(false);
            for pos in 0..refs.len() {
                if expanded_mask[pos] != 0 && expanded_doys[pos] == d {
                    let lo = pos.saturating_sub(half);
                    let hi = pos.saturating_add(half).min(refs.len() - 1);
                    included[lo..=hi].fill(true);
                }
            }
            samples[d as usize - 1] = included
                .iter()
                .enumerate()
                .filter_map(|(i, &keep)| keep.then_some(refs[i]))
                .collect();
        }
        WindowPlan {
            year_len: 366,
            samples: WindowSamples::General(samples),
            interp_feb29_after: true,
        }
    }

    fn assert_same_bits(actual: &[f64], expected: &[f64]) {
        assert_eq!(actual.len(), expected.len());
        for (&a, &e) in actual.iter().zip(expected) {
            assert!(
                a.is_nan() && e.is_nan() || a.to_bits() == e.to_bits(),
                "{a:?} != {e:?}"
            );
        }
    }

    #[test]
    fn heatwaver_compact_plan_is_bit_identical_for_normal_and_huge_windows() {
        let (years, doys, mask) = gregorian_axis(5);
        let values: Vec<f64> = (0..doys.len())
            .map(|i| {
                if i % 137 == 0 {
                    f64::NAN
                } else {
                    (i as f64 * 0.17).sin() * 10.0
                }
            })
            .collect();
        for half in [5, 16_500] {
            let compact =
                build_window_plan(&years, &doys, &mask, 366, half, Feb29Mode::HeatwaveRSeries);
            let naive = naive_plan(&years, &doys, &mask, half);
            let mut actual = ClimatologyScratch::new(366);
            let mut expected = ClimatologyScratch::new(366);
            compute_pixel_climatology_into(
                &values,
                &compact,
                0.9,
                0.1,
                ThresholdMethod::Percentile,
                3,
                0.5,
                1,
                &CompatConfig::default(),
                &mut actual,
            );
            compute_pixel_climatology_into(
                &values,
                &naive,
                0.9,
                0.1,
                ThresholdMethod::Percentile,
                3,
                0.5,
                1,
                &CompatConfig::default(),
                &mut expected,
            );
            assert_same_bits(&actual.raw_seas, &expected.raw_seas);
            assert_same_bits(&actual.raw_high, &expected.raw_high);
            assert_same_bits(&actual.raw_low, &expected.raw_low);
            assert_same_bits(&actual.seas, &expected.seas);
            assert_same_bits(&actual.thresh_high, &expected.thresh_high);
            assert_same_bits(&actual.thresh_low, &expected.thresh_low);
            assert_eq!(actual.n_valid, expected.n_valid);
        }
    }

    #[test]
    fn heatwaver_45_year_huge_window_plan_stays_small() {
        let (years, doys, mask) = gregorian_axis(45);
        let plan = build_window_plan(
            &years,
            &doys,
            &mask,
            366,
            16_500,
            Feb29Mode::HeatwaveRSeries,
        );
        let WindowSamples::HeatwaveRSeries {
            refs,
            runs,
            expected,
        } = &plan.samples
        else {
            panic!("expected compact heatwaveR storage");
        };
        let bytes = refs.capacity() * size_of::<SampleRef>()
            + runs
                .iter()
                .map(|v| v.capacity() * size_of::<(u32, u32)>())
                .sum::<usize>()
            + expected.capacity() * size_of::<usize>();
        assert!(bytes < 512 * 1024, "plan used {bytes} bytes");
    }
}
