//! PyO3 bindings exposing compiled stateful Rust execution plans (`FixedPlan`, `MovingPlan`,
//! `CurvesPlan`) with unified f64/f32 dispatch and cached `WindowPlan` / `MovingSchedule`.

mod array_ops;
mod baseline;
mod compat;
mod detect;
mod py_plans;
mod quantile;

use pyo3::prelude::*;

use array_ops::{find_active_rows, transpose_into};
use detect::CATEGORY_MISSING;
use py_plans::{CurvesPlan, FixedPlan, MovingPlan};

#[pymodule]
fn _core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("CATEGORY_MISSING", CATEGORY_MISSING)?;
    m.add_function(wrap_pyfunction!(find_active_rows, m)?)?;
    m.add_function(wrap_pyfunction!(transpose_into, m)?)?;
    m.add_class::<FixedPlan>()?;
    m.add_class::<MovingPlan>()?;
    m.add_class::<CurvesPlan>()?;
    Ok(())
}
