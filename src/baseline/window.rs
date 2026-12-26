//! Window plan construction and compressed run helpers for DOY climatology sampling.

use std::collections::hash_map::Entry;
use std::collections::HashMap;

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
            let mut grid: Vec<Vec<Option<SampleRef>>> = vec![vec![None; 366]; ny];
            for t in 0..n {
                if clim_in_period[t] != 0 {
                    let yi = year_map[&clim_years[t]];
                    let d_zero = (clim_doys[t] as usize).saturating_sub(1);
                    if d_zero < 366 {
                        grid[yi][d_zero] = Some(SampleRef::Direct(t as u32));
                    }
                }
            }
            // Fill non-leap Feb 29 (index 59) as average of Feb 28 (58) and Mar 1 (60)
            for row in grid.iter_mut() {
                if row[59].is_none() {
                    if let (Some(SampleRef::Direct(a)), Some(SampleRef::Direct(b))) =
                        (row[58], row[60])
                    {
                        row[59] = Some(SampleRef::Avg(a, b));
                    }
                }
            }
            let mut doy_samples = vec![Vec::new(); 366];
            // Plan validation bounds this product using n_clim >= ny.
            let capacity = ny * (2 * window_half_width + 1);
            let w = window_half_width as isize;
            for (d_zero, slot) in doy_samples.iter_mut().enumerate() {
                if d_zero == 59 {
                    continue;
                }
                let mut list = Vec::with_capacity(capacity);
                for row in &grid {
                    for off in -w..=w {
                        let idx = (d_zero as isize + off).rem_euclid(366) as usize;
                        if let Some(sref) = row[idx] {
                            list.push(sref);
                        }
                    }
                }
                *slot = list;
            }
            WindowPlan {
                year_len: 366,
                samples: WindowSamples::General(doy_samples),
                interp_feb29_after: true,
            }
        }
        Feb29Mode::HeatwaveRSeries => {
            // Replicates heatwaveR::ts2clm:
            // Expand continuous time series so non-leap years have synthetic Feb 29 = 0.5*(Feb28+Mar1),
            // then slide a non-wrapping +/- W window along the expanded series (clamped at ends),
            // and interpolate DOY 60 from 59 & 61.
            let mut expanded_refs: Vec<SampleRef> = Vec::with_capacity(n + n / 365 + 2);
            let mut expanded_doys: Vec<u16> = Vec::with_capacity(n + n / 365 + 2);
            let mut expanded_in_period: Vec<u8> = Vec::with_capacity(n + n / 365 + 2);

            for t in 0..n {
                expanded_refs.push(SampleRef::Direct(t as u32));
                expanded_doys.push(clim_doys[t]);
                expanded_in_period.push(clim_in_period[t]);

                // If this step is Feb 28 (DOY 59) and the next step is Mar 1 (DOY 61) of the SAME year,
                // insert synthetic Feb 29 (DOY 60).
                if clim_doys[t] == 59
                    && t + 1 < n
                    && clim_doys[t + 1] == 61
                    && clim_years[t] == clim_years[t + 1]
                {
                    expanded_refs.push(SampleRef::Avg(t as u32, (t + 1) as u32));
                    expanded_doys.push(60);
                    expanded_in_period.push(clim_in_period[t] & clim_in_period[t + 1]);
                }
            }

            let m = expanded_refs.len();
            let mut doy_samples = vec![Vec::new(); 366];
            let mut included = vec![false; m];

            for (d_zero, slot) in doy_samples.iter_mut().enumerate() {
                let d_one = (d_zero + 1) as u16;
                if d_one == 60 {
                    continue;
                }
                included.fill(false);
                let mut any_match = false;
                for pos in 0..m {
                    if expanded_in_period[pos] != 0 && expanded_doys[pos] == d_one {
                        any_match = true;
                        let lo = pos.saturating_sub(window_half_width);
                        let hi = pos
                            .saturating_add(window_half_width)
                            .min(m.saturating_sub(1));
                        included[lo..=hi].fill(true);
                    }
                }
                if any_match {
                    let mut list = Vec::new();
                    for (k, &inc) in included.iter().enumerate() {
                        if inc {
                            list.push(expanded_refs[k]);
                        }
                    }
                    *slot = list;
                }
            }
            WindowPlan {
                year_len: 366,
                samples: WindowSamples::General(doy_samples),
                interp_feb29_after: true,
            }
        }
    }
}
