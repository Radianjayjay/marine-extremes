//! Climatology, detrending, and moving-baseline computation engines.

mod detrend;
mod fixed;
mod moving;
mod smooth;
mod window;

pub use detrend::{detrend_pixel_into, DetrendScratch};
pub use fixed::compute_pixel_climatology_into;
#[cfg(test)]
pub use moving::build_moving_schedule;
pub use moving::{compute_moving_pixel_climatologies, try_build_moving_schedule, MovingSchedule};
pub use window::build_window_plan;

/// A precomputed sample reference into a 1D pixel time series.
/// Using `u32` halves cache footprint for multi-decade / multi-century moving baselines.
#[derive(Debug, Clone, Copy)]
pub enum SampleRef {
    Direct(u32),
    /// Arithmetic mean of two indices (used for synthetic Feb 29 interpolation in non-leap years).
    Avg(u32, u32),
}

/// Storage for per-DOY sample indices inside a `WindowPlan`.
#[derive(Debug, Clone)]
pub enum WindowSamples {
    /// Compact contiguous `[start, start + len)` runs for pure direct-index plans (default & `m_mhw`).
    /// Shrinks multi-window `MovingSchedule` cache footprint by ~16x so plans stay L2/L3 resident.
    DirectRuns {
        runs: Vec<Vec<(u32, u16)>>,
        expected: Vec<usize>,
    },
    /// General per-sample refs supporting synthetic Feb 29 `Avg(a, b)`.
    #[cfg(test)]
    General(Vec<Vec<SampleRef>>),
    /// One expanded heatwaveR series plus merged per-DOY ranges into that series.
    HeatwaveRSeries {
        refs: std::sync::Arc<Vec<SampleRef>>,
        runs: Vec<Vec<(u32, u32)>>,
        expected: Vec<usize>,
    },
    /// Compact `(n_years, 366)` circular grid for `Feb29Mode::OliverMatrix`,
    /// avoiding `O(365 * n_years * (2*W + 1))` plan allocation.
    OliverMatrix {
        grid: Vec<Option<SampleRef>>,
        n_years: usize,
        window_half_width: usize,
    },
}

/// Precomputed DOY sample index plan shared across all spatial/depth pixels.
#[derive(Debug, Clone)]
pub struct WindowPlan {
    pub year_len: usize,
    pub samples: WindowSamples,
    /// If true, DOY index 59 (1-based DOY 60, Feb 29) is interpolated from DOY 58 and 60 before smoothing.
    pub interp_feb29_after: bool,
}

/// Reusable per-worker scratch buffers eliminating heap allocations inside pixel climatology loops.
#[derive(Debug, Clone)]
pub struct ClimatologyScratch {
    pub samples: Vec<f64>,
    pub raw_seas: Vec<f64>,
    pub raw_high: Vec<f64>,
    pub raw_low: Vec<f64>,
    pub n_valid: Vec<i32>,
    pub seas: Vec<f64>,
    pub thresh_high: Vec<f64>,
    pub thresh_low: Vec<f64>,
    pub smooth_pad: Vec<f64>,
}

impl ClimatologyScratch {
    pub fn new(year_len: usize) -> Self {
        Self {
            samples: Vec::with_capacity(512),
            raw_seas: vec![f64::NAN; year_len],
            raw_high: vec![f64::NAN; year_len],
            raw_low: vec![f64::NAN; year_len],
            n_valid: vec![0i32; year_len],
            seas: vec![f64::NAN; year_len],
            thresh_high: vec![f64::NAN; year_len],
            thresh_low: vec![f64::NAN; year_len],
            smooth_pad: Vec::with_capacity(year_len + 64),
        }
    }
}
