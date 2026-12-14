//! In-place masking and auxiliary variable selection.
use crate::array_ops::{as_c_slice_2d, as_c_slice_2d_mut, FloatArray2Mut};
use numpy::{PyReadonlyArray1, PyReadonlyArray2, PyReadwriteArray2, PyUntypedArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use rayon::prelude::*;
/// Zero-copy Python auxiliary mask array wrapper (2D or 1D across f64/f32/u8/i16/i32/bool).
#[derive(FromPyObject)]
pub(crate) enum AuxArray<'py> {
    F64_2(PyReadonlyArray2<'py, f64>),
    F32_2(PyReadonlyArray2<'py, f32>),
    U8_2(PyReadonlyArray2<'py, u8>),
    I16_2(PyReadonlyArray2<'py, i16>),
    I32_2(PyReadonlyArray2<'py, i32>),
    Bool2(PyReadonlyArray2<'py, bool>),
    F64_1(PyReadonlyArray1<'py, f64>),
    F32_1(PyReadonlyArray1<'py, f32>),
    U8_1(PyReadonlyArray1<'py, u8>),
    I16_1(PyReadonlyArray1<'py, i16>),
    I32_1(PyReadonlyArray1<'py, i32>),
    Bool1(PyReadonlyArray1<'py, bool>),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum AuxBroadcast {
    Full,
    Row,
    Col,
    Scalar,
}

enum AuxSlice<'a> {
    F64(&'a [f64]),
    F32(&'a [f32]),
    U8(&'a [u8]),
    I16(&'a [i16]),
    I32(&'a [i32]),
    Bool(&'a [bool]),
}

fn resolve_aux_2d_broadcast(
    ar: usize,
    ac: usize,
    nrows: usize,
    ncols: usize,
) -> PyResult<AuxBroadcast> {
    if ar == nrows && ac == ncols {
        Ok(AuxBroadcast::Full)
    } else if ar == nrows && ac == 1 {
        Ok(AuxBroadcast::Row)
    } else if ar == 1 && ac == ncols {
        Ok(AuxBroadcast::Col)
    } else if ar == 1 && ac == 1 {
        Ok(AuxBroadcast::Scalar)
    } else {
        Err(PyValueError::new_err(format!(
            "2D aux shape ({ar}, {ac}) is not broadcast-compatible with data shape ({nrows}, {ncols})"
        )))
    }
}

fn resolve_aux_1d_broadcast(
    len: usize,
    nrows: usize,
    ncols: usize,
    aux_axis: Option<usize>,
) -> PyResult<AuxBroadcast> {
    match aux_axis {
        Some(0) => {
            if len == nrows {
                Ok(AuxBroadcast::Row)
            } else {
                Err(PyValueError::new_err(format!(
                    "1D aux length {len} does not match data nrows {nrows} (aux_axis=0)"
                )))
            }
        }
        Some(1) => {
            if len == ncols {
                Ok(AuxBroadcast::Col)
            } else {
                Err(PyValueError::new_err(format!(
                    "1D aux length {len} does not match data ncols {ncols} (aux_axis=1)"
                )))
            }
        }
        Some(other) => Err(PyValueError::new_err(format!(
            "aux_axis must be 0, 1, or None, got {other}"
        ))),
        None => {
            if len == ncols {
                Ok(AuxBroadcast::Col)
            } else if len == nrows {
                Ok(AuxBroadcast::Row)
            } else {
                Err(PyValueError::new_err(format!(
                    "1D aux length {len} does not match data shape ({nrows}, {ncols})"
                )))
            }
        }
    }
}

impl<'py> AuxArray<'py> {
    fn as_slice_with_broadcast(
        &'py self,
        nrows: usize,
        ncols: usize,
        aux_axis: Option<usize>,
    ) -> PyResult<(AuxSlice<'py>, AuxBroadcast)> {
        macro_rules! check_2d {
            ($arr:expr, $var:ident) => {{
                let sl = as_c_slice_2d($arr, "aux")?;
                let sh = $arr.shape();
                let bc = resolve_aux_2d_broadcast(sh[0], sh[1], nrows, ncols)?;
                Ok((AuxSlice::$var(sl), bc))
            }};
        }
        macro_rules! check_1d {
            ($arr:expr, $var:ident) => {{
                let sl = $arr
                    .as_slice()
                    .map_err(|_| PyValueError::new_err("aux must be contiguous"))?;
                let bc = resolve_aux_1d_broadcast(sl.len(), nrows, ncols, aux_axis)?;
                Ok((AuxSlice::$var(sl), bc))
            }};
        }
        match self {
            Self::F64_2(a) => check_2d!(a, F64),
            Self::F32_2(a) => check_2d!(a, F32),
            Self::U8_2(a) => check_2d!(a, U8),
            Self::I16_2(a) => check_2d!(a, I16),
            Self::I32_2(a) => check_2d!(a, I32),
            Self::Bool2(a) => check_2d!(a, Bool),
            Self::F64_1(a) => check_1d!(a, F64),
            Self::F32_1(a) => check_1d!(a, F32),
            Self::U8_1(a) => check_1d!(a, U8),
            Self::I16_1(a) => check_1d!(a, I16),
            Self::I32_1(a) => check_1d!(a, I32),
            Self::Bool1(a) => check_1d!(a, Bool),
        }
    }

    fn as_flat_slice(&'py self) -> PyResult<AuxSlice<'py>> {
        macro_rules! flat_2d {
            ($arr:expr, $var:ident) => {{
                Ok(AuxSlice::$var(as_c_slice_2d($arr, "aux")?))
            }};
        }
        macro_rules! flat_1d {
            ($arr:expr, $var:ident) => {{
                Ok(AuxSlice::$var($arr.as_slice().map_err(|_| {
                    PyValueError::new_err("aux must be contiguous")
                })?))
            }};
        }
        match self {
            Self::F64_2(a) => flat_2d!(a, F64),
            Self::F32_2(a) => flat_2d!(a, F32),
            Self::U8_2(a) => flat_2d!(a, U8),
            Self::I16_2(a) => flat_2d!(a, I16),
            Self::I32_2(a) => flat_2d!(a, I32),
            Self::Bool2(a) => flat_2d!(a, Bool),
            Self::F64_1(a) => flat_1d!(a, F64),
            Self::F32_1(a) => flat_1d!(a, F32),
            Self::U8_1(a) => flat_1d!(a, U8),
            Self::I16_1(a) => flat_1d!(a, I16),
            Self::I32_1(a) => flat_1d!(a, I32),
            Self::Bool1(a) => flat_1d!(a, Bool),
        }
    }
}

trait MaskFloat: Copy + PartialOrd + Send + Sync {
    const NAN_VAL: Self;
    const MAX_F64: f64;
    fn from_f64_cast(v: f64) -> Self;
    fn is_nan_val(self) -> bool;
    fn is_finite_val(self) -> bool;
}

impl MaskFloat for f32 {
    const NAN_VAL: Self = f32::NAN;
    const MAX_F64: f64 = f32::MAX as f64;
    #[inline]
    fn from_f64_cast(v: f64) -> Self {
        v as f32
    }
    #[inline]
    fn is_nan_val(self) -> bool {
        self.is_nan()
    }
    #[inline]
    fn is_finite_val(self) -> bool {
        self.is_finite()
    }
}

impl MaskFloat for f64 {
    const NAN_VAL: Self = f64::NAN;
    const MAX_F64: f64 = f64::MAX;
    #[inline]
    fn from_f64_cast(v: f64) -> Self {
        v
    }
    #[inline]
    fn is_nan_val(self) -> bool {
        self.is_nan()
    }
    #[inline]
    fn is_finite_val(self) -> bool {
        self.is_finite()
    }
}

fn compile_float_val_ranges<F: MaskFloat>(vals: Option<&[f64]>, tol: f64) -> Vec<(F, F)> {
    let Some(vs) = vals else {
        return Vec::new();
    };
    let mut out = Vec::with_capacity(vs.len());
    for &v in vs {
        let lo = v - tol;
        let hi = v + tol;
        if lo > F::MAX_F64 || hi < -F::MAX_F64 {
            continue;
        }
        let lo_c = F::from_f64_cast(lo.max(-F::MAX_F64));
        let hi_c = F::from_f64_cast(hi.min(F::MAX_F64));
        out.push((lo_c, hi_c));
    }
    out
}

struct PrimaryRules<F: MaskFloat> {
    has_valid_bounds: bool,
    valid_min: Option<F>,
    valid_max: Option<F>,
    valid_inc_min: bool,
    valid_inc_max: bool,
    excl_ranges: Vec<(Option<F>, Option<F>)>,
    excl_val_ranges: Vec<(F, F)>,
    is_noop: bool,
}

impl<F: MaskFloat> PrimaryRules<F> {
    fn compile(
        valid_min: Option<f64>,
        valid_max: Option<f64>,
        valid_inc_min: bool,
        valid_inc_max: bool,
        excl_ranges: Option<&[(Option<f64>, Option<f64>)]>,
        excl_vals: Option<&[f64]>,
        excl_tol: f64,
    ) -> PyResult<Self> {
        if let Some(v) = valid_min {
            if !v.is_finite() {
                return Err(PyValueError::new_err("valid_min must be finite"));
            }
        }
        if let Some(v) = valid_max {
            if !v.is_finite() {
                return Err(PyValueError::new_err("valid_max must be finite"));
            }
        }
        if !excl_tol.is_finite() || excl_tol < 0.0 {
            return Err(PyValueError::new_err("excl_tol must be finite and >= 0"));
        }
        if let Some(vs) = excl_vals {
            if vs.iter().any(|v| !v.is_finite()) {
                return Err(PyValueError::new_err("excl_vals entries must be finite"));
            }
        }
        let mut compiled_excl_ranges = Vec::new();
        if let Some(rgs) = excl_ranges {
            for &(lo, hi) in rgs {
                if lo.is_none() && hi.is_none() {
                    return Err(PyValueError::new_err(
                        "excl_ranges entry must specify at least one bound",
                    ));
                }
                if let Some(l) = lo {
                    if !l.is_finite() {
                        return Err(PyValueError::new_err("excl_ranges bounds must be finite"));
                    }
                }
                if let Some(h) = hi {
                    if !h.is_finite() {
                        return Err(PyValueError::new_err("excl_ranges bounds must be finite"));
                    }
                }
                if let (Some(l), Some(h)) = (lo, hi) {
                    if l > h {
                        return Err(PyValueError::new_err(
                            "excl_ranges lower bound exceeds upper bound",
                        ));
                    }
                }
                compiled_excl_ranges.push((lo.map(F::from_f64_cast), hi.map(F::from_f64_cast)));
            }
        }
        let excl_val_ranges = compile_float_val_ranges::<F>(excl_vals, excl_tol);
        let has_valid_bounds = valid_min.is_some() || valid_max.is_some();
        let is_noop =
            !has_valid_bounds && compiled_excl_ranges.is_empty() && excl_val_ranges.is_empty();
        Ok(Self {
            has_valid_bounds,
            valid_min: valid_min.map(F::from_f64_cast),
            valid_max: valid_max.map(F::from_f64_cast),
            valid_inc_min,
            valid_inc_max,
            excl_ranges: compiled_excl_ranges,
            excl_val_ranges,
            is_noop,
        })
    }

    #[inline]
    fn keep(&self, v: F) -> bool {
        if self.is_noop || v.is_nan_val() {
            return true;
        }
        if self.has_valid_bounds {
            if !v.is_finite_val() {
                return false;
            }
            if let Some(lo) = self.valid_min {
                if self.valid_inc_min {
                    if v < lo {
                        return false;
                    }
                } else if v <= lo {
                    return false;
                }
            }
            if let Some(hi) = self.valid_max {
                if self.valid_inc_max {
                    if v > hi {
                        return false;
                    }
                } else if v >= hi {
                    return false;
                }
            }
        }
        for &(lo, hi) in &self.excl_ranges {
            let hit_lo = lo.is_none_or(|l| v >= l);
            let hit_hi = hi.is_none_or(|h| v <= h);
            if hit_lo && hit_hi {
                return false;
            }
        }
        for &(lo, hi) in &self.excl_val_ranges {
            if v >= lo && v <= hi {
                return false;
            }
        }
        true
    }
}

struct FloatAuxRules<F: MaskFloat> {
    has_bounds: bool,
    min: Option<F>,
    max: Option<F>,
    inc_min: bool,
    inc_max: bool,
    na_ranges: Vec<(F, F)>,
    excl_ranges: Vec<(F, F)>,
    nan_as_valid: bool,
}

impl<F: MaskFloat> FloatAuxRules<F> {
    #[allow(clippy::too_many_arguments)]
    fn compile(
        aux_min: Option<f64>,
        aux_max: Option<f64>,
        aux_inc_min: bool,
        aux_inc_max: bool,
        aux_na_vals: Option<&[f64]>,
        aux_excl_vals: Option<&[f64]>,
        aux_nan_as_valid: bool,
        aux_tol: f64,
    ) -> Self {
        Self {
            has_bounds: aux_min.is_some() || aux_max.is_some(),
            min: aux_min.map(F::from_f64_cast),
            max: aux_max.map(F::from_f64_cast),
            inc_min: aux_inc_min,
            inc_max: aux_inc_max,
            na_ranges: compile_float_val_ranges::<F>(aux_na_vals, aux_tol),
            excl_ranges: compile_float_val_ranges::<F>(aux_excl_vals, aux_tol),
            nan_as_valid: aux_nan_as_valid,
        }
    }

    #[inline]
    fn keep(&self, v: F) -> bool {
        let is_na = v.is_nan_val() || self.na_ranges.iter().any(|&(lo, hi)| v >= lo && v <= hi);
        let mut valid = v.is_finite_val() && !is_na;
        if valid && self.has_bounds {
            if let Some(lo) = self.min {
                if self.inc_min {
                    if v < lo {
                        valid = false;
                    }
                } else if v <= lo {
                    valid = false;
                }
            }
            if valid {
                if let Some(hi) = self.max {
                    if self.inc_max {
                        if v > hi {
                            valid = false;
                        }
                    } else if v >= hi {
                        valid = false;
                    }
                }
            }
        }
        let mut keep = if self.nan_as_valid {
            is_na || valid
        } else {
            valid
        };
        if keep && !v.is_nan_val() && self.excl_ranges.iter().any(|&(lo, hi)| v >= lo && v <= hi) {
            keep = false;
        }
        keep
    }
}

trait MaskInt: Copy + Ord + Send + Sync {
    const MIN_I64: i64;
    const MAX_I64: i64;
    fn from_clamped_i64(v: i64) -> Self;
}

impl MaskInt for u8 {
    const MIN_I64: i64 = u8::MIN as i64;
    const MAX_I64: i64 = u8::MAX as i64;
    #[inline]
    fn from_clamped_i64(v: i64) -> Self {
        v as u8
    }
}

impl MaskInt for i16 {
    const MIN_I64: i64 = i16::MIN as i64;
    const MAX_I64: i64 = i16::MAX as i64;
    #[inline]
    fn from_clamped_i64(v: i64) -> Self {
        v as i16
    }
}

impl MaskInt for i32 {
    const MIN_I64: i64 = i32::MIN as i64;
    const MAX_I64: i64 = i32::MAX as i64;
    #[inline]
    fn from_clamped_i64(v: i64) -> Self {
        v as i32
    }
}

fn compile_int_val_ranges<I: MaskInt>(vals: Option<&[f64]>, tol: f64) -> Vec<(I, I)> {
    let Some(vs) = vals else {
        return Vec::new();
    };
    let min_f = I::MIN_I64 as f64;
    let max_f = I::MAX_I64 as f64;
    const EXACT_INT_MAX: f64 = (1u64 << 53) as f64;
    const EXACT_STEP_CAP: f64 = (1u64 << 54) as f64;
    let mut out = Vec::with_capacity(vs.len());
    for &v in vs {
        // Exact i64 path for all exact f64 integers (including out-of-range i32 sentinels)
        // avoids f64 ULP rounding like (i32::MAX + 1) - (1 - 1e-10) == i32::MAX.
        if v.fract() == 0.0 && v.abs() <= EXACT_INT_MAX {
            if tol >= EXACT_STEP_CAP {
                out.push((
                    I::from_clamped_i64(I::MIN_I64),
                    I::from_clamped_i64(I::MAX_I64),
                ));
            } else {
                let vi = v as i64;
                let step = tol.floor() as i64;
                let lo = vi - step;
                let hi = vi + step;
                if hi >= I::MIN_I64 && lo <= I::MAX_I64 {
                    out.push((
                        I::from_clamped_i64(lo.max(I::MIN_I64)),
                        I::from_clamped_i64(hi.min(I::MAX_I64)),
                    ));
                }
            }
            continue;
        }
        let lo_f = v - tol;
        let hi_f = v + tol;
        let lo_c = if !lo_f.is_finite() && lo_f < 0.0 {
            min_f
        } else {
            lo_f.ceil()
        };
        let hi_c = if !hi_f.is_finite() && hi_f > 0.0 {
            max_f
        } else {
            hi_f.floor()
        };
        if lo_c > hi_c || hi_c < min_f || lo_c > max_f {
            continue;
        }
        let lo_i = I::from_clamped_i64(lo_c.max(min_f) as i64);
        let hi_i = I::from_clamped_i64(hi_c.min(max_f) as i64);
        out.push((lo_i, hi_i));
    }
    out
}

struct IntAuxRules<I: MaskInt> {
    /// `None` = no bounds check; `Some(None)` = empty interval (always false); `Some(Some((lo, hi)))` = inclusive range.
    bounds: Option<Option<(I, I)>>,
    na_ranges: Vec<(I, I)>,
    excl_ranges: Vec<(I, I)>,
    nan_as_valid: bool,
}

impl<I: MaskInt> IntAuxRules<I> {
    #[allow(clippy::too_many_arguments)]
    fn compile(
        aux_min: Option<f64>,
        aux_max: Option<f64>,
        aux_inc_min: bool,
        aux_inc_max: bool,
        aux_na_vals: Option<&[f64]>,
        aux_excl_vals: Option<&[f64]>,
        aux_nan_as_valid: bool,
        aux_tol: f64,
    ) -> Self {
        let bounds = if aux_min.is_none() && aux_max.is_none() {
            None
        } else {
            let min_f = I::MIN_I64 as f64;
            let max_f = I::MAX_I64 as f64;
            let lo_c = match aux_min {
                None => min_f,
                Some(lo) => {
                    if aux_inc_min {
                        lo.ceil()
                    } else {
                        lo.floor() + 1.0
                    }
                }
            };
            let hi_c = match aux_max {
                None => max_f,
                Some(hi) => {
                    if aux_inc_max {
                        hi.floor()
                    } else {
                        hi.ceil() - 1.0
                    }
                }
            };
            if lo_c > hi_c || hi_c < min_f || lo_c > max_f {
                Some(None)
            } else {
                Some(Some((
                    I::from_clamped_i64(lo_c.max(min_f) as i64),
                    I::from_clamped_i64(hi_c.min(max_f) as i64),
                )))
            }
        };
        Self {
            bounds,
            na_ranges: compile_int_val_ranges::<I>(aux_na_vals, aux_tol),
            excl_ranges: compile_int_val_ranges::<I>(aux_excl_vals, aux_tol),
            nan_as_valid: aux_nan_as_valid,
        }
    }

    #[inline]
    fn keep(&self, v: I) -> bool {
        let is_na = self.na_ranges.iter().any(|&(lo, hi)| v >= lo && v <= hi);
        let valid = !is_na
            && match self.bounds {
                None => true,
                Some(None) => false,
                Some(Some((lo, hi))) => v >= lo && v <= hi,
            };
        let mut keep = if self.nan_as_valid {
            is_na || valid
        } else {
            valid
        };
        if keep && self.excl_ranges.iter().any(|&(lo, hi)| v >= lo && v <= hi) {
            keep = false;
        }
        keep
    }
}

struct BoolAuxRules {
    numeric: Option<IntAuxRules<u8>>,
}

impl BoolAuxRules {
    #[allow(clippy::too_many_arguments)]
    fn compile(
        aux_min: Option<f64>,
        aux_max: Option<f64>,
        aux_inc_min: bool,
        aux_inc_max: bool,
        aux_na_vals: Option<&[f64]>,
        aux_excl_vals: Option<&[f64]>,
        aux_nan_as_valid: bool,
        aux_tol: f64,
    ) -> Self {
        let has_numeric = aux_min.is_some()
            || aux_max.is_some()
            || aux_na_vals.is_some_and(|v| !v.is_empty())
            || aux_excl_vals.is_some_and(|v| !v.is_empty());
        let numeric = if has_numeric {
            Some(IntAuxRules::<u8>::compile(
                aux_min,
                aux_max,
                aux_inc_min,
                aux_inc_max,
                aux_na_vals,
                aux_excl_vals,
                aux_nan_as_valid,
                aux_tol,
            ))
        } else {
            None
        };
        Self { numeric }
    }

    #[inline]
    fn keep(&self, b: bool) -> bool {
        match &self.numeric {
            None => b,
            Some(rules) => rules.keep(u8::from(b)),
        }
    }
}

fn validate_aux_params(
    aux_min: Option<f64>,
    aux_max: Option<f64>,
    aux_na_vals: Option<&[f64]>,
    aux_excl_vals: Option<&[f64]>,
    aux_tol: f64,
) -> PyResult<()> {
    if let Some(v) = aux_min {
        if !v.is_finite() {
            return Err(PyValueError::new_err("aux_min must be finite"));
        }
    }
    if let Some(v) = aux_max {
        if !v.is_finite() {
            return Err(PyValueError::new_err("aux_max must be finite"));
        }
    }
    if !aux_tol.is_finite() || aux_tol < 0.0 {
        return Err(PyValueError::new_err("aux_tol must be finite and >= 0"));
    }
    if let Some(vs) = aux_na_vals {
        if vs.iter().any(|v| !v.is_finite()) {
            return Err(PyValueError::new_err("aux_na_vals entries must be finite"));
        }
    }
    if let Some(vs) = aux_excl_vals {
        if vs.iter().any(|v| !v.is_finite()) {
            return Err(PyValueError::new_err(
                "aux_excl_vals entries must be finite",
            ));
        }
    }
    Ok(())
}

const MASK_CHUNK: usize = 4096;

fn apply_primary_only<F: MaskFloat>(data: &mut [F], primary: &PrimaryRules<F>) {
    if primary.is_noop || data.is_empty() {
        return;
    }
    data.par_chunks_mut(MASK_CHUNK).for_each(|chunk| {
        for v in chunk.iter_mut() {
            if !primary.keep(*v) {
                *v = F::NAN_VAL;
            }
        }
    });
}

fn apply_with_aux<F: MaskFloat, A: Copy + Sync, K: Fn(A) -> bool + Sync>(
    data: &mut [F],
    ncols: usize,
    primary: &PrimaryRules<F>,
    aux: &[A],
    bc: AuxBroadcast,
    aux_keep: K,
) {
    if ncols == 0 || data.is_empty() {
        return;
    }
    let eff_bc = match bc {
        AuxBroadcast::Col if data.len() == ncols => AuxBroadcast::Full,
        AuxBroadcast::Col if ncols == 1 => AuxBroadcast::Scalar,
        other => other,
    };
    match eff_bc {
        AuxBroadcast::Full => {
            data.par_chunks_mut(MASK_CHUNK)
                .zip(aux.par_chunks(MASK_CHUNK))
                .for_each(|(chunk, achunk)| {
                    if primary.is_noop {
                        for (v, &a) in chunk.iter_mut().zip(achunk.iter()) {
                            if !aux_keep(a) {
                                *v = F::NAN_VAL;
                            }
                        }
                    } else {
                        for (v, &a) in chunk.iter_mut().zip(achunk.iter()) {
                            if !aux_keep(a) || !primary.keep(*v) {
                                *v = F::NAN_VAL;
                            }
                        }
                    }
                });
        }
        AuxBroadcast::Row => {
            data.par_chunks_mut(ncols).enumerate().for_each(|(r, row)| {
                if !aux_keep(aux[r]) {
                    row.fill(F::NAN_VAL);
                } else if !primary.is_noop {
                    for v in row.iter_mut() {
                        if !primary.keep(*v) {
                            *v = F::NAN_VAL;
                        }
                    }
                }
            });
        }
        AuxBroadcast::Col => {
            // Precompute per-column keep flags once (parallelized for wide grids) instead of per row.
            let col_keep: Vec<bool> = if aux.len() >= MASK_CHUNK {
                aux.par_iter().map(|&a| aux_keep(a)).collect()
            } else {
                aux.iter().map(|&a| aux_keep(a)).collect()
            };
            data.par_chunks_mut(ncols).for_each(|row| {
                if primary.is_noop {
                    for (v, &keep) in row.iter_mut().zip(col_keep.iter()) {
                        if !keep {
                            *v = F::NAN_VAL;
                        }
                    }
                } else {
                    for (v, &keep) in row.iter_mut().zip(col_keep.iter()) {
                        if !keep || !primary.keep(*v) {
                            *v = F::NAN_VAL;
                        }
                    }
                }
            });
        }
        AuxBroadcast::Scalar => {
            if !aux_keep(aux[0]) {
                data.par_chunks_mut(MASK_CHUNK)
                    .for_each(|chunk| chunk.fill(F::NAN_VAL));
            } else {
                apply_primary_only(data, primary);
            }
        }
    }
}

struct AuxParams<'a> {
    min: Option<f64>,
    max: Option<f64>,
    inc_min: bool,
    inc_max: bool,
    na_vals: Option<&'a [f64]>,
    excl_vals: Option<&'a [f64]>,
    nan_as_valid: bool,
    tol: f64,
}

macro_rules! dispatch_aux_slice {
    ($slice:expr, $p:expr, |$s:ident, $r:ident| $body:expr) => {
        match $slice {
            AuxSlice::F64($s) => {
                let $r = FloatAuxRules::<f64>::compile(
                    $p.min,
                    $p.max,
                    $p.inc_min,
                    $p.inc_max,
                    $p.na_vals,
                    $p.excl_vals,
                    $p.nan_as_valid,
                    $p.tol,
                );
                $body
            }
            AuxSlice::F32($s) => {
                let $r = FloatAuxRules::<f32>::compile(
                    $p.min,
                    $p.max,
                    $p.inc_min,
                    $p.inc_max,
                    $p.na_vals,
                    $p.excl_vals,
                    $p.nan_as_valid,
                    $p.tol,
                );
                $body
            }
            AuxSlice::U8($s) => {
                let $r = IntAuxRules::<u8>::compile(
                    $p.min,
                    $p.max,
                    $p.inc_min,
                    $p.inc_max,
                    $p.na_vals,
                    $p.excl_vals,
                    $p.nan_as_valid,
                    $p.tol,
                );
                $body
            }
            AuxSlice::I16($s) => {
                let $r = IntAuxRules::<i16>::compile(
                    $p.min,
                    $p.max,
                    $p.inc_min,
                    $p.inc_max,
                    $p.na_vals,
                    $p.excl_vals,
                    $p.nan_as_valid,
                    $p.tol,
                );
                $body
            }
            AuxSlice::I32($s) => {
                let $r = IntAuxRules::<i32>::compile(
                    $p.min,
                    $p.max,
                    $p.inc_min,
                    $p.inc_max,
                    $p.na_vals,
                    $p.excl_vals,
                    $p.nan_as_valid,
                    $p.tol,
                );
                $body
            }
            AuxSlice::Bool($s) => {
                let $r = BoolAuxRules::compile(
                    $p.min,
                    $p.max,
                    $p.inc_min,
                    $p.inc_max,
                    $p.na_vals,
                    $p.excl_vals,
                    $p.nan_as_valid,
                    $p.tol,
                );
                $body
            }
        }
    };
}

fn apply_mask_typed<F: MaskFloat>(
    data: &mut [F],
    ncols: usize,
    primary: &PrimaryRules<F>,
    aux_info: Option<(AuxSlice<'_>, AuxBroadcast)>,
    p: &AuxParams<'_>,
) {
    let Some((aux_slice, bc)) = aux_info else {
        apply_primary_only(data, primary);
        return;
    };
    dispatch_aux_slice!(aux_slice, p, |s, rules| {
        apply_with_aux(data, ncols, primary, s, bc, |a| rules.keep(a));
    });
}

#[allow(clippy::too_many_arguments)]
fn apply_mask_py_typed<'py, F: MaskFloat + numpy::Element>(
    py: Python<'py>,
    d: &mut PyReadwriteArray2<'py, F>,
    aux: Option<&AuxArray<'py>>,
    aux_axis: Option<usize>,
    valid_min: Option<f64>,
    valid_max: Option<f64>,
    valid_inc_min: bool,
    valid_inc_max: bool,
    excl_ranges: Option<&[(Option<f64>, Option<f64>)]>,
    excl_vals: Option<&[f64]>,
    excl_tol: f64,
    aux_params: &AuxParams<'_>,
) -> PyResult<()> {
    let (nrows, ncols) = (d.shape()[0], d.shape()[1]);
    let primary = PrimaryRules::<F>::compile(
        valid_min,
        valid_max,
        valid_inc_min,
        valid_inc_max,
        excl_ranges,
        excl_vals,
        excl_tol,
    )?;
    let aux_info = match aux {
        Some(a) => Some(a.as_slice_with_broadcast(nrows, ncols, aux_axis)?),
        None => None,
    };
    let d_sl = as_c_slice_2d_mut(d, "data")?;
    py.detach(|| apply_mask_typed(d_sl, ncols, &primary, aux_info, aux_params));
    Ok(())
}

/// Rayon-parallel single-pass in-place masking kernel writing `NaN` into `data` with zero
/// temporary boolean array allocations.
#[pyfunction]
#[pyo3(signature = (
    data,
    aux=None,
    *,
    valid_min=None,
    valid_max=None,
    valid_inc_min=true,
    valid_inc_max=true,
    excl_ranges=None,
    excl_vals=None,
    excl_tol=0.0,
    aux_min=None,
    aux_max=None,
    aux_inc_min=true,
    aux_inc_max=true,
    aux_na_vals=None,
    aux_excl_vals=None,
    aux_nan_as_valid=false,
    aux_tol=0.0,
    aux_axis=None,
))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn apply_mask_inplace<'py>(
    py: Python<'py>,
    mut data: FloatArray2Mut<'py>,
    aux: Option<AuxArray<'py>>,
    valid_min: Option<f64>,
    valid_max: Option<f64>,
    valid_inc_min: bool,
    valid_inc_max: bool,
    excl_ranges: Option<Vec<(Option<f64>, Option<f64>)>>,
    excl_vals: Option<Vec<f64>>,
    excl_tol: f64,
    aux_min: Option<f64>,
    aux_max: Option<f64>,
    aux_inc_min: bool,
    aux_inc_max: bool,
    aux_na_vals: Option<Vec<f64>>,
    aux_excl_vals: Option<Vec<f64>>,
    aux_nan_as_valid: bool,
    aux_tol: f64,
    aux_axis: Option<usize>,
) -> PyResult<()> {
    validate_aux_params(
        aux_min,
        aux_max,
        aux_na_vals.as_deref(),
        aux_excl_vals.as_deref(),
        aux_tol,
    )?;
    let aux_params = AuxParams {
        min: aux_min,
        max: aux_max,
        inc_min: aux_inc_min,
        inc_max: aux_inc_max,
        na_vals: aux_na_vals.as_deref(),
        excl_vals: aux_excl_vals.as_deref(),
        nan_as_valid: aux_nan_as_valid,
        tol: aux_tol,
    };
    match &mut data {
        FloatArray2Mut::F32(d) => apply_mask_py_typed(
            py,
            d,
            aux.as_ref(),
            aux_axis,
            valid_min,
            valid_max,
            valid_inc_min,
            valid_inc_max,
            excl_ranges.as_deref(),
            excl_vals.as_deref(),
            excl_tol,
            &aux_params,
        ),
        FloatArray2Mut::F64(d) => apply_mask_py_typed(
            py,
            d,
            aux.as_ref(),
            aux_axis,
            valid_min,
            valid_max,
            valid_inc_min,
            valid_inc_max,
            excl_ranges.as_deref(),
            excl_vals.as_deref(),
            excl_tol,
            &aux_params,
        ),
    }
}

/// Zero-allocation short-circuit check returning `true` iff at least one element of `aux`
/// satisfies the auxiliary mask rules (exits immediately on first valid element).
#[pyfunction]
#[pyo3(signature = (
    aux,
    *,
    aux_min=None,
    aux_max=None,
    aux_inc_min=true,
    aux_inc_max=true,
    aux_na_vals=None,
    aux_excl_vals=None,
    aux_nan_as_valid=false,
    aux_tol=0.0,
))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn aux_any_valid<'py>(
    py: Python<'py>,
    aux: AuxArray<'py>,
    aux_min: Option<f64>,
    aux_max: Option<f64>,
    aux_inc_min: bool,
    aux_inc_max: bool,
    aux_na_vals: Option<Vec<f64>>,
    aux_excl_vals: Option<Vec<f64>>,
    aux_nan_as_valid: bool,
    aux_tol: f64,
) -> PyResult<bool> {
    validate_aux_params(
        aux_min,
        aux_max,
        aux_na_vals.as_deref(),
        aux_excl_vals.as_deref(),
        aux_tol,
    )?;
    let aux_params = AuxParams {
        min: aux_min,
        max: aux_max,
        inc_min: aux_inc_min,
        inc_max: aux_inc_max,
        na_vals: aux_na_vals.as_deref(),
        excl_vals: aux_excl_vals.as_deref(),
        nan_as_valid: aux_nan_as_valid,
        tol: aux_tol,
    };
    let slice = aux.as_flat_slice()?;
    let any = py.detach(|| {
        dispatch_aux_slice!(slice, aux_params, |s, r| {
            s.first().is_some_and(|&v| r.keep(v)) || s.par_iter().any(|&v| r.keep(v))
        })
    });
    Ok(any)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn primary_rules_valid_and_exclude_semantics() {
        let rules = PrimaryRules::<f32>::compile(
            Some(-9.0),
            Some(60.0),
            true,
            true,
            Some(&[(Some(10.0), Some(12.0))]),
            Some(&[-1.8]),
            1e-6,
        )
        .unwrap();
        let mut data = vec![
            20.0f32,
            -9.0,
            60.0,
            -9.1,
            60.1,
            11.0,
            -1.8,
            f32::NAN,
            f32::INFINITY,
            f32::NEG_INFINITY,
        ];
        apply_primary_only(&mut data, &rules);
        assert_eq!(data[0], 20.0);
        assert_eq!(data[1], -9.0);
        assert_eq!(data[2], 60.0);
        assert!(data[3].is_nan());
        assert!(data[4].is_nan());
        assert!(data[5].is_nan());
        assert!(data[6].is_nan());
        assert!(data[7].is_nan());
        assert!(data[8].is_nan());
        assert!(data[9].is_nan());
    }

    #[test]
    fn int_aux_u8_sea_ice_and_priority_semantics() {
        // Sea ice: aux_max=15, left-inclusive (<15), aux_na_value=255, aux_nan_as_valid=true, excl=10
        let rules = IntAuxRules::<u8>::compile(
            None,
            Some(15.0),
            true,
            false,
            Some(&[255.0]),
            Some(&[10.0]),
            true,
            0.0,
        );
        assert!(rules.keep(0));
        assert!(rules.keep(14));
        assert!(!rules.keep(15));
        assert!(!rules.keep(80));
        assert!(rules.keep(255));
        assert!(!rules.keep(10)); // excl overrides valid

        // aux_nan_as_valid=false rejects 255
        let rules_strict = IntAuxRules::<u8>::compile(
            None,
            Some(15.0),
            true,
            false,
            Some(&[255.0]),
            None,
            false,
            0.0,
        );
        assert!(!rules_strict.keep(255));
        assert!(rules_strict.keep(14));
    }

    #[test]
    fn float_aux_f32_boundary_matches_nep50() {
        let rules =
            FloatAuxRules::<f32>::compile(None, Some(0.15), true, true, None, None, true, 0.0);
        // 0.15f32 <= 0.15f32 must be true (matching NumPy 2.x NEP 50)
        assert!(rules.keep(0.15f32));
        assert!(rules.keep(f32::NAN));
        assert!(!rules.keep(f32::INFINITY));
        assert!(!rules.keep(f32::NEG_INFINITY));
    }

    #[test]
    fn broadcast_row_and_col_apply_mask() {
        let primary =
            PrimaryRules::<f64>::compile(None, None, true, true, None, None, 0.0).unwrap();
        let mut data = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]; // 2x3
        let row_mask = [true, false];
        apply_with_aux(&mut data, 3, &primary, &row_mask, AuxBroadcast::Row, |b| b);
        assert_eq!(&data[0..3], &[1.0, 2.0, 3.0]);
        assert!(data[3..6].iter().all(|v| v.is_nan()));

        let mut data2 = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]; // 2x3
        let col_mask = [true, false, true];
        apply_with_aux(&mut data2, 3, &primary, &col_mask, AuxBroadcast::Col, |b| b);
        assert_eq!(data2[0], 1.0);
        assert!(data2[1].is_nan());
        assert_eq!(data2[2], 3.0);
        assert_eq!(data2[3], 4.0);
        assert!(data2[4].is_nan());
        assert_eq!(data2[5], 6.0);

        // Scalar broadcast + empty-array guards
        let mut data3 = vec![1.0, 2.0, 3.0, 4.0];
        apply_with_aux(
            &mut data3,
            2,
            &primary,
            &[false],
            AuxBroadcast::Scalar,
            |b| b,
        );
        assert!(data3.iter().all(|v| v.is_nan()));
        let mut empty: Vec<f64> = Vec::new();
        apply_with_aux(
            &mut empty,
            3,
            &primary,
            &[true, false, true],
            AuxBroadcast::Col,
            |b| b,
        );
        apply_with_aux(&mut empty, 0, &primary, &[], AuxBroadcast::Col, |b| b);
    }

    #[test]
    fn large_i32_sentinel_bool_numeric_and_empty_interval_edge_cases() {
        // Large i32 sentinel with tol = 1.0 - 1e-10 must NOT mask neighbors (matches NumPy v ± floor(tol))
        let rules_i32 = IntAuxRules::<i32>::compile(
            None,
            None,
            true,
            true,
            None,
            Some(&[2_000_000_000.0]),
            false,
            1.0 - 1e-10,
        );
        assert!(rules_i32.keep(1_999_999_999));
        assert!(!rules_i32.keep(2_000_000_000));
        assert!(rules_i32.keep(2_000_000_001));

        // Out-of-range i32 integer sentinels (i32::MAX+1, i32::MIN-1) with tol=1-1e-10 must NOT mask i32::MAX/MIN
        let rules_oor = IntAuxRules::<i32>::compile(
            None,
            None,
            true,
            true,
            None,
            Some(&[2_147_483_648.0, -2_147_483_649.0]),
            false,
            1.0 - 1e-10,
        );
        assert!(rules_oor.keep(i32::MAX));
        assert!(rules_oor.keep(i32::MIN));

        // Wide single-row AuxBroadcast::Col (1 x 10_000) exercises MASK_CHUNK parallel path
        let primary_noop =
            PrimaryRules::<f64>::compile(None, None, true, true, None, None, 0.0).unwrap();
        let mut wide = vec![1.0f64; 10_000];
        let wide_mask: Vec<bool> = (0..10_000).map(|i| i % 2 == 0).collect();
        apply_with_aux(
            &mut wide,
            10_000,
            &primary_noop,
            &wide_mask,
            AuxBroadcast::Col,
            |b| b,
        );
        assert_eq!(wide[0], 1.0);
        assert!(wide[1].is_nan());
        assert_eq!(wide[9998], 1.0);
        assert!(wide[9999].is_nan());

        // Empty integer interval (10 < v < 10) rejects everything unless marked na with nan_as_valid
        let rules_empty = IntAuxRules::<u8>::compile(
            Some(10.0),
            Some(10.0),
            false,
            false,
            Some(&[255.0]),
            None,
            true,
            0.0,
        );
        assert!(!rules_empty.keep(10));
        assert!(rules_empty.keep(255));

        // BoolAuxRules numeric mode (aux_max=0 keeps False=0, excludes True=1)
        let bool_num = BoolAuxRules::compile(None, Some(0.0), true, true, None, None, false, 0.0);
        assert!(bool_num.keep(false));
        assert!(!bool_num.keep(true));

        // Open-ended excl_ranges (<= 0.0 and >= 100.0)
        let pr = PrimaryRules::<f64>::compile(
            None,
            None,
            true,
            true,
            Some(&[(None, Some(0.0)), (Some(100.0), None)]),
            None,
            0.0,
        )
        .unwrap();
        assert!(!pr.keep(-1.0));
        assert!(!pr.keep(0.0));
        assert!(pr.keep(50.0));
        assert!(!pr.keep(100.0));
        assert!(!pr.keep(150.0));
    }
}
