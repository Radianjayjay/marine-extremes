//! Double-buffered background spool writer (with Linux `posix_fallocate` / `posix_fadvise`)
//! and fused chunked read + cache-blocked parallel transpose reader.

use std::fs::{File, OpenOptions};
use std::io::{self, BufWriter, Read, Seek, SeekFrom, Write};
use std::sync::mpsc::{self, Receiver, SyncSender};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};

use numpy::{PyReadonlyArray2, PyReadwriteArray2, PyUntypedArrayMethods};
use pyo3::exceptions::{PyOSError, PyValueError};
use pyo3::prelude::*;
use rayon::prelude::*;

use crate::array_ops::{as_c_slice_2d, as_c_slice_2d_mut, FloatArray2, FloatArray2Mut};

/// Evict strip page cache every 128 MiB per open strip on Linux to prevent dirty-page cliffs.
const FADVISE_CHUNK_BYTES: u64 = 128 * 1024 * 1024;
/// Bound chunked reader scratch buffer to ~16 MiB per read call (no 1 GiB strip allocations).
const MAX_READ_SCRATCH_BYTES: usize = 16 * 1024 * 1024;
const MAX_READ_CHUNK_T: usize = 512;

#[cfg(target_os = "linux")]
fn fallocate_file(file: &File, len: u64) {
    if len == 0 {
        return;
    }
    if let Ok(len_off) = libc::off_t::try_from(len) {
        use std::os::unix::io::AsRawFd;
        // FALLOC_FL_KEEP_SIZE fails fast on unsupported FS (no zero-fill stall) and keeps true st_size.
        unsafe {
            let _ = libc::fallocate(file.as_raw_fd(), libc::FALLOC_FL_KEEP_SIZE, 0, len_off);
        }
    }
}

#[cfg(not(target_os = "linux"))]
fn fallocate_file(_file: &File, _len: u64) {}

#[cfg(target_os = "linux")]
fn fadvise_dontneed(file: &File, offset: u64, len: u64) {
    if len == 0 {
        return;
    }
    if let (Ok(off), Ok(l)) = (libc::off_t::try_from(offset), libc::off_t::try_from(len)) {
        use std::os::unix::io::AsRawFd;
        // Best-effort: silently ignore EOPNOTSUPP / EINVAL / etc.
        unsafe {
            let _ = libc::posix_fadvise(file.as_raw_fd(), off, l, libc::POSIX_FADV_DONTNEED);
        }
    }
}

#[cfg(not(target_os = "linux"))]
fn fadvise_dontneed(_file: &File, _offset: u64, _len: u64) {}

struct BatchPayload {
    bytes: Vec<u8>,
    n_t: usize,
    n_pixels: usize,
}

struct OpenStrip {
    writer: BufWriter<File>,
    written_bytes: u64,
    advised_bytes: u64,
}

struct AppendStrip {
    path: String,
    written_bytes: u64,
    advised_bytes: u64,
}

enum WriterMode {
    KeepOpen(Vec<OpenStrip>),
    ReopenAppend {
        strips: Vec<AppendStrip>,
        scratch: Vec<u8>,
    },
}

fn write_batch_to_strips(
    mode: &mut WriterMode,
    strip_bounds: &[(usize, usize)],
    itemsize: usize,
    advise_every: Option<u64>,
    batch: &BatchPayload,
) -> io::Result<()> {
    let row_stride = batch.n_pixels * itemsize;
    match mode {
        WriterMode::KeepOpen(strips) => {
            for (st, &(col_start, col_end)) in strips.iter_mut().zip(strip_bounds.iter()) {
                let row_len = (col_end - col_start) * itemsize;
                if row_len == 0 {
                    continue;
                }
                let row_off = col_start * itemsize;
                for t in 0..batch.n_t {
                    let base = t * row_stride + row_off;
                    st.writer.write_all(&batch.bytes[base..base + row_len])?;
                }
                st.written_bytes += (batch.n_t as u64) * (row_len as u64);
                if let Some(thresh) = advise_every {
                    if st.written_bytes.saturating_sub(st.advised_bytes) >= thresh {
                        st.writer.flush()?;
                        // Re-advise from 0 so previously written-back clean chunks are actually evicted.
                        fadvise_dontneed(st.writer.get_ref(), 0, st.written_bytes);
                        st.advised_bytes = st.written_bytes;
                    }
                }
            }
        }
        WriterMode::ReopenAppend { strips, scratch } => {
            let cap = scratch.capacity().max(4096);
            for (st, &(col_start, col_end)) in strips.iter_mut().zip(strip_bounds.iter()) {
                let row_len = (col_end - col_start) * itemsize;
                if row_len == 0 {
                    continue;
                }
                let row_off = col_start * itemsize;
                let mut file = OpenOptions::new()
                    .create(true)
                    .append(true)
                    .open(&st.path)?;
                scratch.clear();
                for t in 0..batch.n_t {
                    let base = t * row_stride + row_off;
                    let slice = &batch.bytes[base..base + row_len];
                    if !scratch.is_empty() && scratch.len() + row_len > cap {
                        file.write_all(scratch)?;
                        scratch.clear();
                    }
                    if row_len >= cap {
                        file.write_all(slice)?;
                    } else {
                        scratch.extend_from_slice(slice);
                    }
                }
                if !scratch.is_empty() {
                    file.write_all(scratch)?;
                    scratch.clear();
                }
                st.written_bytes += (batch.n_t as u64) * (row_len as u64);
                if let Some(thresh) = advise_every {
                    if st.written_bytes.saturating_sub(st.advised_bytes) >= thresh {
                        fadvise_dontneed(&file, 0, st.written_bytes);
                        st.advised_bytes = st.written_bytes;
                    }
                }
            }
        }
    }
    Ok(())
}

fn flush_and_advise_strips(mode: &mut WriterMode, advise_dontneed: bool) -> io::Result<()> {
    match mode {
        WriterMode::KeepOpen(strips) => {
            for st in strips.iter_mut() {
                st.writer.flush()?;
                if advise_dontneed && st.written_bytes > 0 {
                    fadvise_dontneed(st.writer.get_ref(), 0, st.written_bytes);
                    st.advised_bytes = st.written_bytes;
                }
            }
        }
        WriterMode::ReopenAppend { strips, scratch } => {
            scratch.clear();
            scratch.shrink_to_fit();
            if advise_dontneed {
                for st in strips.iter_mut() {
                    if st.written_bytes > st.advised_bytes {
                        let file = File::open(&st.path)?;
                        fadvise_dontneed(&file, 0, st.written_bytes);
                        st.advised_bytes = st.written_bytes;
                    }
                }
            }
        }
    }
    Ok(())
}

fn spawn_writer_thread(
    mut mode: WriterMode,
    strip_bounds: Vec<(usize, usize)>,
    itemsize: usize,
    advise_every: Option<u64>,
    rx: Receiver<BatchPayload>,
    buf_pool: Arc<Mutex<Vec<Vec<u8>>>>,
    err_slot: Arc<Mutex<Option<String>>>,
) -> JoinHandle<io::Result<()>> {
    thread::spawn(move || {
        while let Ok(batch) = rx.recv() {
            if let Err(err) =
                write_batch_to_strips(&mut mode, &strip_bounds, itemsize, advise_every, &batch)
            {
                if let Ok(mut guard) = err_slot.lock() {
                    if guard.is_none() {
                        *guard = Some(err.to_string());
                    }
                }
                return Err(err);
            }
            // Return buffer for zero-page-fault reuse (cap at 2 buffers).
            if let Ok(mut pool) = buf_pool.lock() {
                if pool.len() < 2 {
                    pool.push(batch.bytes);
                }
            }
        }
        if let Err(err) = flush_and_advise_strips(&mut mode, advise_every.is_some()) {
            if let Ok(mut guard) = err_slot.lock() {
                if guard.is_none() {
                    *guard = Some(err.to_string());
                }
            }
            return Err(err);
        }
        Ok(())
    })
}

/// Double-buffered background spool writer that slices `(dt, n_pixels)` time batches directly
/// into per-strip binary files on a single dedicated writer thread.
#[pyclass]
pub(crate) struct SpoolWriter {
    tx: Option<SyncSender<BatchPayload>>,
    buf_pool: Arc<Mutex<Vec<Vec<u8>>>>,
    handle: Option<JoinHandle<io::Result<()>>>,
    err_slot: Arc<Mutex<Option<String>>>,
    total_time: usize,
    submitted_time: usize,
    itemsize: usize,
    max_col_end: usize,
}

/// Pure-Rust error type converted to `PyValueError` / `PyOSError` at the PyO3 boundary.
#[derive(Debug)]
enum SpoolError {
    Value(String),
    Os(String),
}

impl From<SpoolError> for PyErr {
    fn from(err: SpoolError) -> Self {
        match err {
            SpoolError::Value(msg) => PyValueError::new_err(msg),
            SpoolError::Os(msg) => PyOSError::new_err(msg),
        }
    }
}

impl SpoolWriter {
    #[allow(clippy::too_many_arguments)]
    fn open_internal(
        strip_paths: Vec<String>,
        strip_bounds: Vec<(usize, usize)>,
        total_time: usize,
        itemsize: usize,
        preallocate: bool,
        advise_dontneed: bool,
        keep_open: bool,
        buf_bytes: usize,
    ) -> Result<Self, SpoolError> {
        if strip_paths.len() != strip_bounds.len() {
            return Err(SpoolError::Value(
                "strip_paths and strip_bounds must have equal length".into(),
            ));
        }
        if itemsize != 4 && itemsize != 8 {
            return Err(SpoolError::Value(format!(
                "SpoolWriter itemsize must be 4 or 8, got {itemsize}"
            )));
        }
        let mut max_col_end = 0usize;
        for &(s, e) in &strip_bounds {
            if s > e {
                return Err(SpoolError::Value(format!(
                    "Invalid strip bounds ({s}, {e}): start > end"
                )));
            }
            let width = e - s;
            let _ = (total_time as u64)
                .checked_mul(width as u64)
                .and_then(|v| v.checked_mul(itemsize as u64))
                .ok_or_else(|| SpoolError::Value("Spool strip byte size overflow".into()))?;
            if e > max_col_end {
                max_col_end = e;
            }
        }
        let eff_buf = buf_bytes.clamp(4096, 64 * 1024 * 1024);
        // Scale per-strip eviction threshold inversely with strip count so aggregate dirty cache stays bounded.
        let advise_every = advise_dontneed
            .then(|| (FADVISE_CHUNK_BYTES / (strip_paths.len().max(1) as u64)).max(eff_buf as u64));

        let mode = if keep_open {
            let mut open_strips = Vec::with_capacity(strip_paths.len());
            for (path, &(s, e)) in strip_paths.iter().zip(strip_bounds.iter()) {
                let file = File::create(path).map_err(|err| {
                    SpoolError::Os(format!("Failed to create spool strip '{path}': {err}"))
                })?;
                if preallocate {
                    let strip_bytes = (total_time as u64) * ((e - s) as u64) * (itemsize as u64);
                    fallocate_file(&file, strip_bytes);
                }
                open_strips.push(OpenStrip {
                    writer: BufWriter::with_capacity(eff_buf, file),
                    written_bytes: 0,
                    advised_bytes: 0,
                });
            }
            WriterMode::KeepOpen(open_strips)
        } else {
            // Create/truncate strip files upfront (and preallocate if requested) so invalid paths fail fast.
            let mut append_strips = Vec::with_capacity(strip_paths.len());
            for (path, &(s, e)) in strip_paths.into_iter().zip(strip_bounds.iter()) {
                let file = File::create(&path).map_err(|err| {
                    SpoolError::Os(format!("Failed to create spool strip '{path}': {err}"))
                })?;
                if preallocate {
                    let strip_bytes = (total_time as u64) * ((e - s) as u64) * (itemsize as u64);
                    fallocate_file(&file, strip_bytes);
                }
                append_strips.push(AppendStrip {
                    path,
                    written_bytes: 0,
                    advised_bytes: 0,
                });
            }
            WriterMode::ReopenAppend {
                strips: append_strips,
                scratch: Vec::with_capacity(eff_buf),
            }
        };

        // Zero-capacity rendezvous channel enforces true 2-buffer double-buffering (1 writing, 1 staging).
        let (tx, rx) = mpsc::sync_channel::<BatchPayload>(0);
        let buf_pool = Arc::new(Mutex::new(Vec::with_capacity(2)));
        let err_slot = Arc::new(Mutex::new(None));
        let handle = spawn_writer_thread(
            mode,
            strip_bounds,
            itemsize,
            advise_every,
            rx,
            Arc::clone(&buf_pool),
            Arc::clone(&err_slot),
        );

        Ok(Self {
            tx: Some(tx),
            buf_pool,
            handle: Some(handle),
            err_slot,
            total_time,
            submitted_time: 0,
            itemsize,
            max_col_end,
        })
    }

    fn join_and_check_error(&mut self) -> Result<(), String> {
        self.tx.take();
        let mut first_err = self.err_slot.lock().ok().and_then(|g| g.clone());
        if let Some(handle) = self.handle.take() {
            match handle.join() {
                Ok(Ok(())) => {}
                Ok(Err(e)) => {
                    if first_err.is_none() {
                        first_err = Some(e.to_string());
                    }
                }
                Err(_) => {
                    if first_err.is_none() {
                        first_err = Some("SpoolWriter background thread panicked".to_string());
                    }
                }
            }
        }
        if let Some(ref msg) = first_err {
            if let Ok(mut g) = self.err_slot.lock() {
                if g.is_none() {
                    *g = Some(msg.clone());
                }
            }
        }
        if let Ok(mut p) = self.buf_pool.lock() {
            p.clear();
            p.shrink_to_fit();
        }
        match first_err {
            Some(msg) => Err(msg),
            None => Ok(()),
        }
    }

    fn submit_raw_bytes(
        &mut self,
        raw: &[u8],
        n_t: usize,
        n_pixels: usize,
    ) -> Result<(), SpoolError> {
        if let Some(msg) = self.err_slot.lock().ok().and_then(|g| g.clone()) {
            let _ = self.join_and_check_error();
            return Err(SpoolError::Os(msg));
        }
        let tx = match self.tx.as_ref() {
            Some(tx) => tx,
            None => {
                return Err(SpoolError::Value(
                    "SpoolWriter has already been finished".into(),
                ))
            }
        };
        if n_pixels < self.max_col_end {
            return Err(SpoolError::Value(format!(
                "Batch pixel width {n_pixels} is smaller than max strip bound {}",
                self.max_col_end
            )));
        }
        let new_time = self
            .submitted_time
            .checked_add(n_t)
            .ok_or_else(|| SpoolError::Value("Submitted time steps overflowed".into()))?;
        if new_time > self.total_time {
            return Err(SpoolError::Value(format!(
                "Submitted time steps ({new_time}) exceed total_time ({})",
                self.total_time
            )));
        }
        if n_t == 0 {
            return Ok(());
        }
        let expected_len = n_t
            .checked_mul(n_pixels)
            .and_then(|v| v.checked_mul(self.itemsize))
            .ok_or_else(|| SpoolError::Value("Batch byte size overflow".into()))?;
        if raw.len() != expected_len {
            return Err(SpoolError::Value(
                "Batch raw byte length mismatch with shape and itemsize".into(),
            ));
        }
        let mut buf = self
            .buf_pool
            .lock()
            .ok()
            .and_then(|mut p| p.pop())
            .unwrap_or_default();
        buf.clear();
        buf.extend_from_slice(raw);
        let payload = BatchPayload {
            bytes: buf,
            n_t,
            n_pixels,
        };
        if tx.send(payload).is_err() {
            let msg = self
                .join_and_check_error()
                .err()
                .unwrap_or_else(|| "SpoolWriter background thread terminated unexpectedly".into());
            return Err(SpoolError::Os(msg));
        }
        self.submitted_time = new_time;
        Ok(())
    }
}

impl Drop for SpoolWriter {
    fn drop(&mut self) {
        self.tx.take();
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
}

#[pymethods]
impl SpoolWriter {
    #[new]
    #[pyo3(signature = (
        strip_paths,
        strip_bounds,
        total_time,
        itemsize,
        preallocate=false,
        advise_dontneed=false,
        keep_open=true,
        buf_bytes=262_144,
    ))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        strip_paths: Vec<String>,
        strip_bounds: Vec<(usize, usize)>,
        total_time: usize,
        itemsize: usize,
        preallocate: bool,
        advise_dontneed: bool,
        keep_open: bool,
        buf_bytes: usize,
    ) -> PyResult<Self> {
        Self::open_internal(
            strip_paths,
            strip_bounds,
            total_time,
            itemsize,
            preallocate,
            advise_dontneed,
            keep_open,
            buf_bytes,
        )
        .map_err(Into::into)
    }

    fn submit_batch<'py>(&mut self, py: Python<'py>, batch_t_px: FloatArray2<'py>) -> PyResult<()> {
        fn borrow_raw<'a, T: numpy::Element>(
            a: &'a PyReadonlyArray2<'_, T>,
        ) -> PyResult<(&'a [u8], usize, usize, usize)> {
            let sl = as_c_slice_2d(a, "batch_t_px")?;
            let sh = a.shape();
            // SAFETY: f32/f64 slices have no padding and valid native-endian byte representations.
            let bytes = unsafe {
                std::slice::from_raw_parts(sl.as_ptr() as *const u8, std::mem::size_of_val(sl))
            };
            Ok((bytes, sh[0], sh[1], std::mem::size_of::<T>()))
        }
        let (raw_slice, n_t, n_pixels, elem_size) = match &batch_t_px {
            FloatArray2::F32(a) => borrow_raw(a)?,
            FloatArray2::F64(a) => borrow_raw(a)?,
        };
        if elem_size != self.itemsize {
            return Err(PyValueError::new_err(format!(
                "batch_t_px itemsize ({elem_size}) does not match SpoolWriter itemsize ({})",
                self.itemsize
            )));
        }
        // Release GIL while copying into recycled buffer and blocking on rendezvous backpressure.
        py.detach(|| self.submit_raw_bytes(raw_slice, n_t, n_pixels))
            .map_err(Into::into)
    }

    fn finish(&mut self, py: Python<'_>) -> PyResult<()> {
        py.detach(|| self.join_and_check_error())
            .map_err(PyOSError::new_err)?;
        if self.submitted_time != self.total_time {
            return Err(PyValueError::new_err(format!(
                "SpoolWriter finished with {} of {} time steps submitted",
                self.submitted_time, self.total_time
            )));
        }
        Ok(())
    }

    fn close(&mut self, py: Python<'_>) {
        py.detach(|| {
            let _ = self.join_and_check_error();
        });
    }
}

trait SpoolFloat: Copy + Send + Sync {
    const ZERO: Self;
    const BYTES: usize;
    fn from_ne_slice(bytes: &[u8]) -> Self;
}

impl SpoolFloat for f32 {
    const ZERO: Self = 0.0;
    const BYTES: usize = 4;
    #[inline]
    fn from_ne_slice(bytes: &[u8]) -> Self {
        f32::from_ne_bytes([bytes[0], bytes[1], bytes[2], bytes[3]])
    }
}

impl SpoolFloat for f64 {
    const ZERO: Self = 0.0;
    const BYTES: usize = 8;
    #[inline]
    fn from_ne_slice(bytes: &[u8]) -> Self {
        f64::from_ne_bytes([
            bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
        ])
    }
}

#[allow(clippy::too_many_arguments)]
fn read_strip_into_slice<T: SpoolFloat>(
    path: &str,
    n_time: usize,
    strip_width: usize,
    dst: &mut [T],
    dst_rows: usize,
    dst_cols: usize,
    dst_row_offset: usize,
    col_start: usize,
    col_end: usize,
    t_start: usize,
    t_stop: usize,
) -> Result<(), SpoolError> {
    if col_start > col_end || col_end > strip_width {
        return Err(SpoolError::Value(
            "read_spool_strip_into column slice out of bounds".into(),
        ));
    }
    if t_start > t_stop || t_stop > n_time {
        return Err(SpoolError::Value(
            "read_spool_strip_into time slice out of bounds".into(),
        ));
    }
    let n_copy = col_end - col_start;
    let n_t = t_stop - t_start;
    if dst_cols != n_t {
        return Err(SpoolError::Value(format!(
            "read_spool_strip_into dst ncols ({dst_cols}) != t_stop - t_start ({n_t})"
        )));
    }
    let dst_row_end = dst_row_offset.checked_add(n_copy).ok_or_else(|| {
        SpoolError::Value("read_spool_strip_into dst_row_offset + n_copy overflowed".into())
    })?;
    if dst_row_end > dst_rows {
        return Err(SpoolError::Value(
            "read_spool_strip_into destination row slice out of bounds".into(),
        ));
    }
    let _ = dst_rows
        .checked_mul(dst_cols)
        .ok_or_else(|| SpoolError::Value("read_spool_strip_into dst size overflowed".into()))?;
    let row_bytes = strip_width.checked_mul(T::BYTES).ok_or_else(|| {
        SpoolError::Value("read_spool_strip_into strip row bytes overflowed".into())
    })?;
    let total_file_bytes = (n_time as u64)
        .checked_mul(row_bytes as u64)
        .ok_or_else(|| {
            SpoolError::Value("read_spool_strip_into total file bytes overflowed".into())
        })?;
    let seek_offset = (t_start as u64)
        .checked_mul(row_bytes as u64)
        .ok_or_else(|| SpoolError::Value("read_spool_strip_into seek offset overflowed".into()))?;
    let read_total_bytes = (n_t as u64)
        .checked_mul(row_bytes as u64)
        .ok_or_else(|| SpoolError::Value("read_spool_strip_into read length overflowed".into()))?;
    let required_end = seek_offset
        .checked_add(read_total_bytes)
        .ok_or_else(|| SpoolError::Value("read_spool_strip_into file range overflowed".into()))?;
    if required_end > total_file_bytes {
        return Err(SpoolError::Value(
            "read_spool_strip_into range exceeds declared n_time * strip_width".into(),
        ));
    }

    if n_copy == 0 || n_t == 0 {
        return Ok(());
    }

    let mut file = File::open(path)
        .map_err(|e| SpoolError::Os(format!("Failed to open spool strip '{path}': {e}")))?;
    let file_len = file
        .metadata()
        .map_err(|e| SpoolError::Os(format!("Failed to stat spool strip '{path}': {e}")))?
        .len();
    if file_len < required_end {
        return Err(SpoolError::Os(format!(
            "Truncated spool strip '{path}': size {file_len} < required {required_end}"
        )));
    }
    file.seek(SeekFrom::Start(seek_offset))
        .map_err(|e| SpoolError::Os(format!("Failed to seek spool strip '{path}': {e}")))?;

    let chunk_t = MAX_READ_SCRATCH_BYTES
        .checked_div(row_bytes)
        .map_or(1, |q| q.clamp(1, MAX_READ_CHUNK_T).min(n_t));
    let scratch_bytes = chunk_t.checked_mul(row_bytes).ok_or_else(|| {
        SpoolError::Value("read_spool_strip_into scratch buffer overflowed".into())
    })?;
    let mut scratch = vec![0u8; scratch_bytes];

    const BLK: usize = 32;
    let dst_sub = &mut dst[dst_row_offset * n_t..dst_row_end * n_t];
    let mut t_off = 0usize;
    while t_off < n_t {
        let cur_t = (n_t - t_off).min(chunk_t);
        let cur_bytes = cur_t * row_bytes;
        file.read_exact(&mut scratch[..cur_bytes])
            .map_err(|e| SpoolError::Os(format!("Failed reading spool strip '{path}': {e}")))?;

        let buf = &scratch[..cur_bytes];
        let row_chunk_elems = n_copy.min(BLK) * n_t;
        dst_sub
            .par_chunks_mut(row_chunk_elems)
            .enumerate()
            .for_each(|(br, dst_block)| {
                let r_base = br * BLK;
                let r_len = dst_block.len() / n_t;
                let mut tile = [T::ZERO; BLK * BLK];
                let mut tb = 0usize;
                while tb < cur_t {
                    let te = (tb + BLK).min(cur_t);
                    let t_len = te - tb;
                    for dt in 0..t_len {
                        let s_row = ((tb + dt) * strip_width + col_start + r_base) * T::BYTES;
                        for r in 0..r_len {
                            let off = s_row + r * T::BYTES;
                            tile[r * t_len + dt] = T::from_ne_slice(&buf[off..off + T::BYTES]);
                        }
                    }
                    for r in 0..r_len {
                        let d_off = r * n_t + t_off + tb;
                        dst_block[d_off..d_off + t_len]
                            .copy_from_slice(&tile[r * t_len..(r + 1) * t_len]);
                    }
                    tb = te;
                }
            });

        t_off += cur_t;
    }

    Ok(())
}

/// Fused chunked binary spool read + 32x32 cache-blocked parallel transpose directly into `dst`.
#[pyfunction]
#[pyo3(signature = (path, n_time, strip_width, dst, dst_row_offset, col_start, col_end, t_start, t_stop))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn read_spool_strip_into<'py>(
    py: Python<'py>,
    path: &str,
    n_time: usize,
    strip_width: usize,
    mut dst: FloatArray2Mut<'py>,
    dst_row_offset: usize,
    col_start: usize,
    col_end: usize,
    t_start: usize,
    t_stop: usize,
) -> PyResult<()> {
    #[allow(clippy::too_many_arguments)]
    fn read_py_typed<T: SpoolFloat + numpy::Element>(
        py: Python<'_>,
        path: &str,
        n_time: usize,
        strip_width: usize,
        d: &mut PyReadwriteArray2<'_, T>,
        dst_row_offset: usize,
        col_start: usize,
        col_end: usize,
        t_start: usize,
        t_stop: usize,
    ) -> PyResult<()> {
        let (dst_rows, dst_cols) = (d.shape()[0], d.shape()[1]);
        let d_sl = as_c_slice_2d_mut(d, "dst")?;
        py.detach(|| {
            read_strip_into_slice(
                path,
                n_time,
                strip_width,
                d_sl,
                dst_rows,
                dst_cols,
                dst_row_offset,
                col_start,
                col_end,
                t_start,
                t_stop,
            )
        })
        .map_err(Into::into)
    }
    match &mut dst {
        FloatArray2Mut::F32(d) => read_py_typed(
            py,
            path,
            n_time,
            strip_width,
            d,
            dst_row_offset,
            col_start,
            col_end,
            t_start,
            t_stop,
        ),
        FloatArray2Mut::F64(d) => read_py_typed(
            py,
            path,
            n_time,
            strip_width,
            d,
            dst_row_offset,
            col_start,
            col_end,
            t_start,
            t_stop,
        ),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};

    static TEST_SEQ: AtomicU64 = AtomicU64::new(0);

    fn temp_dir(tag: &str) -> PathBuf {
        let id = TEST_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir =
            std::env::temp_dir().join(format!("mx_spool_test_{tag}_{}_{id}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn spool_writer_and_reader_f32_and_f64_roundtrip() {
        for keep_open in [true, false] {
            let dir = temp_dir(if keep_open { "open" } else { "reopen" });
            let n_time = 70usize;
            let n_pixels = 50usize;
            let bounds = vec![(0usize, 19usize), (19usize, 50usize)];
            let paths: Vec<String> = (0..bounds.len())
                .map(|i| {
                    dir.join(format!("strip_{i}.bin"))
                        .to_string_lossy()
                        .into_owned()
                })
                .collect();

            // Build deterministic f32 source data (n_time, n_pixels) including NaN
            let mut src_f32 = vec![0.0f32; n_time * n_pixels];
            for t in 0..n_time {
                for p in 0..n_pixels {
                    src_f32[t * n_pixels + p] = if (t + p) % 17 == 0 {
                        f32::NAN
                    } else {
                        (t as f32) * 100.0 + (p as f32) * 0.25
                    };
                }
            }

            let mut writer = SpoolWriter::open_internal(
                paths.clone(),
                bounds.clone(),
                n_time,
                4,
                true,
                true,
                keep_open,
                8192,
            )
            .unwrap();
            for chunk_start in (0..n_time).step_by(13) {
                let chunk_end = (chunk_start + 13).min(n_time);
                let dt = chunk_end - chunk_start;
                let sub = &src_f32[chunk_start * n_pixels..chunk_end * n_pixels];
                let raw = unsafe {
                    std::slice::from_raw_parts(
                        sub.as_ptr() as *const u8,
                        std::mem::size_of_val(sub),
                    )
                };
                writer.submit_raw_bytes(raw, dt, n_pixels).unwrap();
            }
            writer.join_and_check_error().unwrap();

            // Partial time slice [5..63) and sub-strip columns into offset dst
            let (t0, t1) = (5usize, 63usize);
            let nt_sub = t1 - t0;
            let mut dst = vec![-999.0f32; 40 * nt_sub];
            read_strip_into_slice(
                &paths[0], n_time, 19, &mut dst, 40, nt_sub, 2, 3, 17, t0, t1,
            )
            .unwrap();
            read_strip_into_slice(
                &paths[1], n_time, 31, &mut dst, 40, nt_sub, 16, 0, 20, t0, t1,
            )
            .unwrap();

            for r in 0..14 {
                let p = 3 + r;
                for dt in 0..nt_sub {
                    let got = dst[(2 + r) * nt_sub + dt];
                    let exp = src_f32[(t0 + dt) * n_pixels + p];
                    assert_eq!(got.to_bits(), exp.to_bits());
                }
            }
            for r in 0..20 {
                let p = 19 + r;
                for dt in 0..nt_sub {
                    let got = dst[(16 + r) * nt_sub + dt];
                    let exp = src_f32[(t0 + dt) * n_pixels + p];
                    assert_eq!(got.to_bits(), exp.to_bits());
                }
            }

            let _ = std::fs::remove_dir_all(&dir);
        }
    }

    #[test]
    fn spool_reader_overflow_and_bounds_guards() {
        let mut dst = vec![0.0f64; 10];
        // Overflow in strip_width * 8
        let err = read_strip_into_slice(
            "/nonexistent",
            10,
            usize::MAX / 2,
            &mut dst,
            2,
            5,
            0,
            0,
            2,
            0,
            5,
        );
        assert!(err.is_err());
        // Overflow in dst_row_offset + n_copy
        let err2 = read_strip_into_slice(
            "/nonexistent",
            10,
            4,
            &mut dst,
            2,
            5,
            usize::MAX,
            0,
            2,
            0,
            5,
        );
        assert!(err2.is_err());
        // Out of bounds t_stop > n_time
        let err3 = read_strip_into_slice("/nonexistent", 4, 4, &mut dst, 2, 5, 0, 0, 2, 0, 5);
        assert!(err3.is_err());
    }

    #[test]
    fn spool_writer_drop_without_finish_joins_cleanly() {
        let dir = temp_dir("drop");
        let path = dir.join("strip_0.bin").to_string_lossy().into_owned();
        {
            let mut w = SpoolWriter::open_internal(
                vec![path.clone()],
                vec![(0, 8)],
                10,
                8,
                false,
                false,
                true,
                4096,
            )
            .unwrap();
            let batch = vec![1.0f64; 2 * 8];
            let sl = batch.as_slice();
            let raw = unsafe {
                std::slice::from_raw_parts(sl.as_ptr() as *const u8, std::mem::size_of_val(sl))
            };
            w.submit_raw_bytes(raw, 2, 8).unwrap();
            // Intentionally drop without calling finish()
        }
        // After Drop, writer thread has exited and flushed/closed file cleanly
        let meta = std::fs::metadata(&path).unwrap();
        assert_eq!(meta.len(), (2 * 8 * 8) as u64);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn spool_multi_chunk_reader_and_truncated_writer_guards() {
        let dir = temp_dir("multichunk");
        let n_time = 600usize; // > MAX_READ_CHUNK_T (512) with partial final chunk
        let n_pixels = 20usize;
        let path = dir.join("strip_0.bin").to_string_lossy().into_owned();
        let src: Vec<f64> = (0..n_time * n_pixels)
            .map(|i| (i as f64) * 0.5 - 10.0)
            .collect();

        // Huge buf_bytes is clamped instead of panicking in BufWriter::with_capacity
        let mut w = SpoolWriter::open_internal(
            vec![path.clone()],
            vec![(0, n_pixels)],
            n_time,
            8,
            true,
            true,
            true,
            usize::MAX,
        )
        .unwrap();
        for t0 in (0..n_time).step_by(97) {
            let t1 = (t0 + 97).min(n_time);
            let sub = &src[t0 * n_pixels..t1 * n_pixels];
            let raw = unsafe {
                std::slice::from_raw_parts(sub.as_ptr() as *const u8, std::mem::size_of_val(sub))
            };
            w.submit_raw_bytes(raw, t1 - t0, n_pixels).unwrap();
        }
        w.join_and_check_error().unwrap();
        assert_eq!(w.submitted_time, n_time);
        assert!(w.buf_pool.lock().unwrap().is_empty());

        let (t_start, t_stop) = (17usize, 591usize); // 574 steps -> 2 chunks (512 + 62)
        let n_t = t_stop - t_start;
        let mut dst = vec![-1.0f64; 15 * n_t];
        read_strip_into_slice(
            &path, n_time, n_pixels, &mut dst, 15, n_t, 3, 4, 15, t_start, t_stop,
        )
        .unwrap();
        for r in 0..11 {
            for dt in 0..n_t {
                assert_eq!(
                    dst[(3 + r) * n_t + dt],
                    src[(t_start + dt) * n_pixels + (4 + r)]
                );
            }
        }

        // Preallocated strip with only partial timesteps written must keep true st_size < full
        let trunc_path = dir.join("trunc.bin").to_string_lossy().into_owned();
        let mut wt = SpoolWriter::open_internal(
            vec![trunc_path.clone()],
            vec![(0, 4)],
            10,
            8,
            true,
            false,
            true,
            4096,
        )
        .unwrap();
        let part = vec![2.0f64; 3 * 4];
        let raw = unsafe {
            std::slice::from_raw_parts(
                part.as_ptr() as *const u8,
                std::mem::size_of_val(part.as_slice()),
            )
        };
        wt.submit_raw_bytes(raw, 3, 4).unwrap();
        wt.join_and_check_error().unwrap();
        assert_eq!(wt.submitted_time, 3);
        let mut small = vec![0.0f64; 4 * 10];
        assert!(
            read_strip_into_slice(&trunc_path, 10, 4, &mut small, 4, 10, 0, 0, 4, 0, 10).is_err()
        );

        let _ = std::fs::remove_dir_all(&dir);
    }
}
