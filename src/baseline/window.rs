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
            let mut included = vec![false; n];

            for d_zero in 0..year_len {
                let d_one = (d_zero + 1) as u16;
                if interp_feb29_after && d_one == 60 {
                    continue;
                }
                included.fill(false);
                let mut any_match = false;
                for t in 0..n {
                    if clim_in_period[t] != 0 && clim_doys[t] == d_one {
                        any_match = true;
                        let lo = t.saturating_sub(window_half_width);
                        let hi = t.saturating_add(window_half_width).min(n.saturating_sub(1));
                        included[lo..=hi].fill(true);
                    }
                }
                if any_match {
                    let mut list: Vec<(u32, u16)> = Vec::new();
                    let mut total = 0usize;
                    let mut k = 0usize;
                    while k < n {
                        if included[k] {
                            let start = k;
                            while k < n && included[k] {
                                k += 1;
                            }
                            let mut cur = start;
                            let mut rem = k - start;
                            total += rem;
                            while rem > 0 {
                                let chunk = rem.min(u16::MAX as usize);
                                list.push((cur as u32, chunk as u16));
                                cur += chunk;
                                rem -= chunk;
                            }
                        } else {
                            k += 1;
                        }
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
            let w = window_half_width as isize;
            for (d_zero, slot) in doy_samples.iter_mut().enumerate() {
                if d_zero == 59 {
                    continue;
                }
                let mut list = Vec::with_capacity(ny * (2 * window_half_width + 1));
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
                        let hi = pos.saturating_add(window_half_width).min(m.saturating_sub(1));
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

pub(super) fn expand_runs(runs: &[(u32, u16)], out: &mut Vec<u32>) {
    out.clear();
    for &(start, len) in runs {
        let s = start;
        let e = s + len as u32;
        out.extend(s..e);
    }
}

pub(super) fn push_compressed_runs(
    indices: &[u32],
    pool: &mut Vec<(u32, u16)>,
) -> Option<(u32, u16)> {
    let start_len = pool.len();
    let off = u32::try_from(start_len).ok()?;
    let mut i = 0usize;
    let n = indices.len();
    while i < n {
        let start = indices[i];
        let mut cur = start;
        i += 1;
        while i < n && indices[i] == cur + 1 {
            cur = indices[i];
            i += 1;
        }
        let mut s = start;
        let mut rem = (cur - start + 1) as usize;
        while rem > 0 {
            let chunk = rem.min(u16::MAX as usize);
            pool.push((s, chunk as u16));
            s += chunk as u32;
            rem -= chunk;
        }
    }
    let count = pool.len() - start_len;
    let len = match u16::try_from(count) {
        Ok(v) if pool.len() <= u32::MAX as usize => v,
        _ => {
            pool.truncate(start_len);
            return None;
        }
    };
    Some((off, len))
}
