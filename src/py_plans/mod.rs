//! Compiled stateful PyO3 execution plans and shared execution helpers.

mod events;
mod execution;
mod parsing;
mod plans;

use execution::{
    copy_clim_window, opt_chunks_mut, run_tile_parallel, vec_to_opt_array2, vec_to_opt_array3,
    PixelOuts, TileFlags,
};
use numpy::ndarray::{Array1, Array2, Array3};
use numpy::{
    IntoPyArray, PyArray1, PyArray2, PyArray3, PyReadonlyArray1, PyReadonlyArray2,
    PyUntypedArrayMethods,
};
use parsing::*;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;
use rayon::prelude::*;

use crate::array_ops::{as_c_slice_2d, FloatArray2, FloatMatrix};
use crate::baseline::{
    build_window_plan, compute_moving_pixel_climatologies, compute_pixel_climatology_into,
    detrend_pixel_into, try_build_moving_schedule, ClimatologyScratch, DetrendScratch,
    MovingSchedule, WindowPlan,
};
use crate::compat::{
    BoundPolicy, CompatConfig, DetrendOrder, EventMode, Feb29Mode, MovingBoundary, SmoothNanPolicy,
    ThresholdMethod,
};
use crate::detect::{detect_pixel_with_curves, DetectDiagnostics, DetectParams, EventRecord};
use crate::quantile::QuantileMethod;

impl DetectParams {
    fn for_tile(mut self, tile: &FloatMatrix<'_>) -> Self {
        self.input_f32 |= matches!(tile, FloatMatrix::F32(..));
        self
    }
}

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

pub(crate) use plans::{CurvesPlan, FixedPlan, MovingPlan};
