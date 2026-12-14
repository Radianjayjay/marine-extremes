//! Unified f64/f32 NumPy 2D matrix views, active-row scanning, and cache-blocked parallel transpose.

use numpy::{PyArray1, PyReadonlyArray2, PyReadwriteArray2, PyUntypedArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use rayon::prelude::*;

/// Zero-copy Python 2D array wrapper accepting either f64 or f32 C-contiguous tiles.
#[derive(FromPyObject)]
pub(crate) enum FloatArray2<'py> {
    F64(PyReadonlyArray2<'py, f64>),
    F32(PyReadonlyArray2<'py, f32>),
}

/// Mutable zero-copy Python 2D array wrapper for in-place parallel transpose targets.
#[derive(FromPyObject)]
pub(crate) enum FloatArray2Mut<'py> {
    F64(PyReadwriteArray2<'py, f64>),
    F32(PyReadwriteArray2<'py, f32>),
}

/// Borrowed flat matrix view whose rows promote f32 tiles to f64 inside Rayon workers.
pub(crate) enum FloatMatrix<'a> {
    F64(&'a [f64], usize, usize),
    F32(&'a [f32], usize, usize),
}

/// Borrow a 2D NumPy buffer only if strictly C-contiguous (rejects Fortran-order memory).
pub(crate) fn as_c_slice_2d<'a, T: numpy::Element>(
    arr: &'a PyReadonlyArray2<'_, T>,
    name: &str,
) -> PyResult<&'a [T]> {
    if !arr.is_c_contiguous() {
        return Err(PyValueError::new_err(format!(
            "{name} must be C-contiguous"
        )));
    }
    arr.as_slice()
        .map_err(|_| PyValueError::new_err(format!("{name} must be C-contiguous")))
}

/// Borrow a mutable 2D NumPy buffer only if strictly C-contiguous.
pub(crate) fn as_c_slice_2d_mut<'a, T: numpy::Element>(
    arr: &'a mut PyReadwriteArray2<'_, T>,
    name: &str,
) -> PyResult<&'a mut [T]> {
    if !arr.is_c_contiguous() {
        return Err(PyValueError::new_err(format!(
            "{name} must be C-contiguous"
        )));
    }
    arr.as_slice_mut()
        .map_err(|_| PyValueError::new_err(format!("{name} must be C-contiguous")))
}

impl<'py> FloatArray2<'py> {
    pub(crate) fn as_matrix(&'py self, name: &str) -> PyResult<FloatMatrix<'py>> {
        match self {
            Self::F64(a) => {
                let s = as_c_slice_2d(a, name)?;
                let sh = a.shape();
                Ok(FloatMatrix::F64(s, sh[0], sh[1]))
            }
            Self::F32(a) => {
                let s = as_c_slice_2d(a, name)?;
                let sh = a.shape();
                Ok(FloatMatrix::F32(s, sh[0], sh[1]))
            }
        }
    }
}

impl<'a> FloatMatrix<'a> {
    #[inline]
    pub(crate) fn nrows(&self) -> usize {
        match *self {
            Self::F64(_, r, _) | Self::F32(_, r, _) => r,
        }
    }

    #[inline]
    pub(crate) fn ncols(&self) -> usize {
        match *self {
            Self::F64(_, _, c) | Self::F32(_, _, c) => c,
        }
    }

    #[inline]
    pub(crate) fn row_has_finite(&self, p: usize) -> bool {
        #[inline]
        fn scan<T: Copy>(row: &[T], is_fin: fn(T) -> bool) -> bool {
            if row.first().is_some_and(|&v| is_fin(v)) {
                return true;
            }
            let (chunks, rem) = row.as_chunks::<64>();
            for ch in chunks {
                if ch.iter().fold(false, |acc, &v| acc | is_fin(v)) {
                    return true;
                }
            }
            rem.iter().any(|&v| is_fin(v))
        }
        match *self {
            Self::F64(s, _, c) => scan(&s[p * c..(p + 1) * c], f64::is_finite),
            Self::F32(s, _, c) => scan(&s[p * c..(p + 1) * c], f32::is_finite),
        }
    }

    #[inline]
    pub(crate) fn row_f64<'b>(&'a self, p: usize, buf: &'b mut Vec<f64>) -> &'b [f64]
    where
        'a: 'b,
    {
        match *self {
            Self::F64(s, _, c) => &s[p * c..(p + 1) * c],
            Self::F32(s, _, c) => {
                buf.clear();
                buf.extend(s[p * c..(p + 1) * c].iter().map(|&v| v as f64));
                buf.as_slice()
            }
        }
    }
}

/// Cache-blocked parallel transpose from `(n_t, src_cols)[:, src_col_start..src_col_end]`
/// into `(dst_rows, n_t)[dst_row_offset..dst_row_offset + n_copy, :]`.
/// Uses a 32x32 stack tile so writes to `dst` are contiguous per row (avoids dTLB thrashing).
fn transpose_blocked<T: Copy + Sync + Send>(
    src: &[T],
    n_t: usize,
    src_cols: usize,
    src_col_start: usize,
    n_copy: usize,
    dst: &mut [T],
    dst_row_offset: usize,
) {
    if n_copy == 0 || n_t == 0 {
        return;
    }
    const BLK: usize = 32;
    let init_val = src[0];
    let dst_sub = &mut dst[dst_row_offset * n_t..(dst_row_offset + n_copy) * n_t];
    dst_sub
        .par_chunks_mut(BLK * n_t)
        .enumerate()
        .for_each(|(br, dst_block)| {
            let r_base = br * BLK;
            let r_len = dst_block.len() / n_t;
            let mut tile = [init_val; BLK * BLK];
            let mut t_base = 0usize;
            while t_base < n_t {
                let t_end = (t_base + BLK).min(n_t);
                let t_len = t_end - t_base;
                for dt in 0..t_len {
                    let s_off = (t_base + dt) * src_cols + src_col_start + r_base;
                    let src_slice = &src[s_off..s_off + r_len];
                    for r in 0..r_len {
                        tile[r * t_len + dt] = src_slice[r];
                    }
                }
                for r in 0..r_len {
                    let d_off = r * n_t + t_base;
                    dst_block[d_off..d_off + t_len]
                        .copy_from_slice(&tile[r * t_len..(r + 1) * t_len]);
                }
                t_base = t_end;
            }
        });
}

fn transpose_typed<'py, T: numpy::Element + Copy + Sync + Send>(
    py: Python<'py>,
    s: &PyReadonlyArray2<'py, T>,
    d: &mut PyReadwriteArray2<'py, T>,
    dst_row_offset: usize,
    src_col_start: usize,
    src_col_end: Option<usize>,
) -> PyResult<()> {
    let (n_t, src_cols) = (s.shape()[0], s.shape()[1]);
    let (dst_rows, dst_cols) = (d.shape()[0], d.shape()[1]);
    let col_end = src_col_end.unwrap_or(src_cols);
    if dst_cols != n_t || src_col_start > col_end || col_end > src_cols {
        return Err(PyValueError::new_err(
            "Invalid transpose_into dimensions or column slice",
        ));
    }
    let n_copy = col_end - src_col_start;
    if dst_row_offset
        .checked_add(n_copy)
        .is_none_or(|end| end > dst_rows)
    {
        return Err(PyValueError::new_err(
            "transpose_into destination row slice out of bounds",
        ));
    }
    let s_sl = as_c_slice_2d(s, "src")?;
    let d_sl = as_c_slice_2d_mut(d, "dst")?;
    py.detach(|| {
        transpose_blocked(
            s_sl,
            n_t,
            src_cols,
            src_col_start,
            n_copy,
            d_sl,
            dst_row_offset,
        )
    });
    Ok(())
}

/// Return sorted 0-based row indices containing at least one finite value in `a` (or optional `b`).
#[pyfunction]
#[pyo3(signature = (a, b=None))]
pub(crate) fn find_active_rows<'py>(
    py: Python<'py>,
    a: FloatArray2<'py>,
    b: Option<FloatArray2<'py>>,
) -> PyResult<Bound<'py, PyArray1<i64>>> {
    let ma = a.as_matrix("a")?;
    let nrows = ma.nrows();
    let mb = match b {
        Some(ref arr) => {
            let m = arr.as_matrix("b")?;
            if m.nrows() != nrows {
                return Err(PyValueError::new_err(
                    "a and b must have the same number of rows",
                ));
            }
            Some(m)
        }
        None => None,
    };
    let active: Vec<i64> = py.detach(|| {
        let flags: Vec<u8> = (0..nrows)
            .into_par_iter()
            .map(|r| {
                let hit = ma.row_has_finite(r) || mb.as_ref().is_some_and(|m| m.row_has_finite(r));
                hit as u8
            })
            .collect();
        let count = flags.iter().map(|&f| f as usize).sum();
        let mut out = Vec::with_capacity(count);
        for (r, &f) in flags.iter().enumerate() {
            if f != 0 {
                out.push(r as i64);
            }
        }
        out
    });
    Ok(PyArray1::from_vec(py, active))
}

/// Parallel cache-blocked transpose from `(n_t, n_src_cols)` into `(n_dst_rows, n_t)`.
#[pyfunction]
#[pyo3(signature = (src, dst, dst_row_offset=0, src_col_start=0, src_col_end=None))]
pub(crate) fn transpose_into<'py>(
    py: Python<'py>,
    src: FloatArray2<'py>,
    mut dst: FloatArray2Mut<'py>,
    dst_row_offset: usize,
    src_col_start: usize,
    src_col_end: Option<usize>,
) -> PyResult<()> {
    match (&src, &mut dst) {
        (FloatArray2::F32(s), FloatArray2Mut::F32(d)) => {
            transpose_typed(py, s, d, dst_row_offset, src_col_start, src_col_end)
        }
        (FloatArray2::F64(s), FloatArray2Mut::F64(d)) => {
            transpose_typed(py, s, d, dst_row_offset, src_col_start, src_col_end)
        }
        _ => Err(PyValueError::new_err(
            "transpose_into requires matching src and dst dtypes",
        )),
    }
}
