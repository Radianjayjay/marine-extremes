//! PyO3 bindings exposing compiled stateful Rust execution plans (`FixedPlan`, `MovingPlan`,
//! `CurvesPlan`) with unified f64/f32 dispatch and cached `WindowPlan` / `MovingSchedule`.

mod array_ops;
mod baseline;
mod compat;
mod detect;
mod mask;
mod py_plans;
mod quantile;
mod spool_io;

#[cfg(test)]
mod proptests;

use pyo3::prelude::*;

use array_ops::{find_active_rows, transpose_into};
use detect::CATEGORY_MISSING;
use mask::{apply_mask_inplace, aux_any_valid};
use py_plans::{CurvesPlan, FixedPlan, MovingPlan};
use spool_io::{read_spool_strip_into, SpoolWriter};

#[pyfunction]
fn configure_threads(num_threads: usize) -> PyResult<bool> {
    if num_threads == 0 {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "num_threads must be >= 1",
        ));
    }
    match rayon::ThreadPoolBuilder::new()
        .num_threads(num_threads)
        .build_global()
    {
        Ok(()) => Ok(true),
        // rayon-core sets Error::source only for OS thread-spawn IOError, never for already-initialized.
        Err(e) if std::error::Error::source(&e).is_some() => {
            Err(pyo3::exceptions::PyOSError::new_err(e.to_string()))
        }
        Err(_) => Ok(false),
    }
}

#[pymodule]
fn _core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("CATEGORY_MISSING", CATEGORY_MISSING)?;
    m.add_function(wrap_pyfunction!(configure_threads, m)?)?;
    m.add_function(wrap_pyfunction!(find_active_rows, m)?)?;
    m.add_function(wrap_pyfunction!(transpose_into, m)?)?;
    m.add_function(wrap_pyfunction!(apply_mask_inplace, m)?)?;
    m.add_function(wrap_pyfunction!(aux_any_valid, m)?)?;
    m.add_function(wrap_pyfunction!(read_spool_strip_into, m)?)?;
    m.add_class::<SpoolWriter>()?;
    m.add_class::<FixedPlan>()?;
    m.add_class::<MovingPlan>()?;
    m.add_class::<CurvesPlan>()?;
    Ok(())
}
