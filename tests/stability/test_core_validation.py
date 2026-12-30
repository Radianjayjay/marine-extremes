from __future__ import annotations

import numpy as np
import pytest

from marine_extremes import _core


@pytest.mark.l1
def test_b4_rust_ffi_rejects_bad_inputs_with_value_error():
    data = np.ones((2, 10), dtype=np.float64)
    years = np.full(10, 2000, dtype=np.int32)
    bad_doys = np.array([1, 2, 400, 4, 5, 6, 7, 8, 9, 10], dtype=np.uint16)
    zero_doys = np.array([0, 2, 3, 4, 5, 6, 7, 8, 9, 10], dtype=np.uint16)
    in_p = np.ones(10, dtype=np.uint8)

    with pytest.raises(ValueError, match="year_len"):
        _core.FixedPlan(years, np.ones(10, dtype=np.uint16), in_p, 0, 0.9, 0.1, 5, 31, 0.0, "type7", "interp_59_61", "omit")
    with pytest.raises(ValueError, match="out-of-range DOY"):
        _core.FixedPlan(years, bad_doys, in_p, 366, 0.9, 0.1, 5, 31, 0.0, "type7", "interp_59_61", "omit")
    with pytest.raises(ValueError, match="out-of-range DOY"):
        _core.FixedPlan(years, zero_doys, in_p, 366, 0.9, 0.1, 5, 31, 0.0, "type7", "interp_59_61", "omit")

    plan = _core.CurvesPlan("high", 5, 2, 0, None, "flag", True, 1)
    seas = np.zeros((2, 10), dtype=np.float64)
    th = np.ones((2, 10), dtype=np.float64)
    tl = -np.ones((2, 10), dtype=np.float64)
    # Unsorted active_pixel_indices
    with pytest.raises(ValueError, match="strictly increasing"):
        plan.run_curves(data, seas, th, tl, np.array([1, 0], dtype=np.int64), 2)
    # Mismatched shape
    with pytest.raises(ValueError, match="shape"):
        plan.run_curves(data, np.zeros((1, 10), dtype=np.float64), th, tl, np.array([0, 1], dtype=np.int64), 2)


def test_empty_climatology_cannot_overflow_output_capacity():
    years = np.empty(0, dtype=np.int32)
    doys = np.empty(0, dtype=np.uint16)
    target = np.array([2000], dtype=np.int32)
    data = np.empty((2**52, 0), dtype=np.float64)
    args = (0.9, 0.1, 0, 1, 0.0, "type7", "window_direct", "omit")
    with pytest.raises((ValueError, MemoryError)):
        _core.FixedPlan(years, doys, np.empty(0, dtype=np.uint8), 365, *args).compute_climatology(data)
    with pytest.raises((ValueError, MemoryError)):
        _core.MovingPlan(years, doys, target, 365, 1, True, "clamp", *args).compute_climatology(data)
    with pytest.raises(ValueError, match="det_years"):
        _core.MovingPlan(target, np.ones(1, dtype=np.uint16), years, 365, 1, True, "clamp", *args)


def test_find_active_rows_f32_f64_and_or() -> None:
    for dtype in (np.float32, np.float64):
        # Include >64 columns to exercise the 64-element SIMD chunk loop on all-NaN land rows
        a = np.full((7, 140), np.nan, dtype=dtype)
        a[1, 0] = 1.5
        a[3, 139] = -2.0
        a[4, 70] = np.inf  # non-finite must NOT count as active
        a[6, 65] = 0.0
        got = _core.find_active_rows(a)
        np.testing.assert_array_equal(got, np.array([1, 3, 6], dtype=np.int64))

        b = np.full((7, 5), np.nan, dtype=dtype)
        b[0, 2] = 3.0
        b[4, 1] = -0.5
        got_or = _core.find_active_rows(a, b)
        np.testing.assert_array_equal(got_or, np.array([0, 1, 3, 4, 6], dtype=np.int64))

        # 0-dim edge cases
        np.testing.assert_array_equal(_core.find_active_rows(np.empty((0, 5), dtype=dtype)), np.empty(0, dtype=np.int64))
        np.testing.assert_array_equal(_core.find_active_rows(np.empty((5, 0), dtype=dtype)), np.empty(0, dtype=np.int64))

        # Validation: mismatched nrows and non-contiguous input rejected
        with pytest.raises(ValueError, match="same number of rows"):
            _core.find_active_rows(a, np.zeros((3, 5), dtype=dtype))
        with pytest.raises(ValueError, match="C-contiguous"):
            _core.find_active_rows(np.asfortranarray(a))

    # Mixed f32 + f64 OR
    af = np.full((4, 10), np.nan, dtype=np.float32)
    af[1, 3] = 1.0
    bd = np.full((4, 8), np.nan, dtype=np.float64)
    bd[3, 7] = -1.0
    np.testing.assert_array_equal(_core.find_active_rows(af, bd), np.array([1, 3], dtype=np.int64))


def test_transpose_into_blocked_f32_f64_and_bounds() -> None:
    rng = np.random.default_rng(18)
    for dtype in (np.float32, np.float64):
        src = rng.standard_normal((137, 91)).astype(dtype)
        dst = np.full((100, 137), np.nan, dtype=dtype)
        _core.transpose_into(src, dst, 5, 10, 77)
        np.testing.assert_array_equal(dst[5:72, :], src[:, 10:77].T)
        assert np.all(np.isnan(dst[:5, :]))
        assert np.all(np.isnan(dst[72:, :]))

        # Full copy + zero-length/0-dim no-ops
        dst_full = np.empty((91, 137), dtype=dtype)
        _core.transpose_into(src, dst_full)
        np.testing.assert_array_equal(dst_full, src.T)
        _core.transpose_into(src, dst, 0, 5, 5)  # empty column slice
        _core.transpose_into(np.empty((0, 4), dtype=dtype), np.empty((4, 0), dtype=dtype))
        _core.transpose_into(np.empty((4, 0), dtype=dtype), np.empty((0, 4), dtype=dtype))

    # Error handling: dtype mismatch, out of bounds, overflow, Fortran-order, aliased, read-only dst
    with pytest.raises(ValueError, match="matching"):
        _core.transpose_into(np.zeros((4, 3), dtype=np.float32), np.zeros((3, 4), dtype=np.float64))
    with pytest.raises(ValueError, match="out of bounds"):
        _core.transpose_into(np.zeros((4, 5), dtype=np.float32), np.zeros((3, 4), dtype=np.float32), 1, 0, 5)
    with pytest.raises(ValueError, match="out of bounds"):
        _core.transpose_into(np.zeros((4, 2), dtype=np.float32), np.zeros((3, 4), dtype=np.float32), (1 << 64) - 1, 0, 2)
    with pytest.raises(ValueError, match="C-contiguous"):
        _core.transpose_into(np.asfortranarray(np.zeros((4, 3), dtype=np.float32)), np.zeros((3, 4), dtype=np.float32))
    sq = np.zeros((4, 4), dtype=np.float32)
    with pytest.raises(TypeError, match="already borrowed"):  # rust-numpy dynamic borrow rejects aliased mutable dst
        _core.transpose_into(sq, sq)
    ro = np.zeros((3, 4), dtype=np.float32)
    ro.setflags(write=False)
    with pytest.raises(TypeError, match="not writeable"):
        _core.transpose_into(np.zeros((4, 3), dtype=np.float32), ro)


def test_direct_core_indexed_rows_validation() -> None:
    years = np.repeat(np.arange(2000, 2003, dtype=np.int32), 10)
    doys = np.tile(np.arange(1, 11, dtype=np.uint16), 3)
    in_p = np.ones(30, dtype=np.uint8)
    fp = _core.FixedPlan(
        years, doys, in_p, 10, 0.9, 0.1, 1, 1, 0.0, "type7", "window_direct", "omit", det_doys=doys, event_mode="both"
    )
    arr = np.full((4, 30), np.nan, dtype=np.float32)
    arr[1] = np.linspace(10.0, 20.0, 30, dtype=np.float32)
    arr[3] = np.linspace(20.0, 10.0, 30, dtype=np.float32)
    idx = np.array([1, 3], dtype=np.int64)

    # FixedPlan shared + separate clim_data + empty active_idx
    r_packed = fp.run_tile(None, arr[idx].copy(), idx, 4, clim_slice_start=0, clim_slice_stop=30, indexed_rows=False)
    r_indexed = fp.run_tile(None, arr, idx, 4, clim_slice_start=0, clim_slice_stop=30, indexed_rows=True)
    r_sep = fp.run_tile(arr, arr, idx, 4, indexed_rows=True)
    np.testing.assert_array_equal(r_indexed["events"]["grid_offsets"], r_packed["events"]["grid_offsets"])
    np.testing.assert_array_equal(r_indexed["events"]["int_max"], r_packed["events"]["int_max"])
    np.testing.assert_array_equal(r_sep["events"]["int_max"], r_packed["events"]["int_max"])
    r_empty = fp.run_tile(None, arr, np.empty(0, dtype=np.int64), 4, clim_slice_start=0, clim_slice_stop=30, indexed_rows=True)
    assert r_empty["events"]["int_max"].size == 0

    with pytest.raises(ValueError, match="total_grid_pixels"):
        fp.run_tile(None, arr[:2].copy(), idx, 4, clim_slice_start=0, clim_slice_stop=30, indexed_rows=True)
    with pytest.raises(ValueError, match="matching row count"):
        fp.run_tile(arr[:2].copy(), arr, idx, 4, indexed_rows=True)

    # FixedPlan detrended with indexed_rows=True
    fp_det = _core.FixedPlan(
        years, doys, in_p, 10, 0.9, 0.1, 1, 1, 0.0, "type7", "window_direct", "omit",
        det_doys=doys, event_mode="both", detrend_order="linear", fit_mask=in_p,
        clim_slice_start=0, clim_slice_stop=30, det_slice_start=0, det_slice_stop=30,
    )
    rd_p = fp_det.run_detrended_tile(arr[idx].copy(), idx, 4, indexed_rows=False)
    rd_i = fp_det.run_detrended_tile(arr, idx, 4, indexed_rows=True)
    np.testing.assert_array_equal(rd_i["events"]["int_max"], rd_p["events"]["int_max"])

    # MovingPlan with det_data=None, separate det_data, and missing det_doys guard
    mp = _core.MovingPlan(
        years, doys, years, 10, 2, True, "clamp", 0.9, 0.1, 1, 1, 0.0, "type7", "window_direct", "omit",
        det_doys=doys, event_mode="both",
    )
    rm_p = mp.run_tile(arr[idx].copy(), arr[idx].copy(), idx, 4, indexed_rows=False)
    rm_none = mp.run_tile(arr, None, idx, 4, det_slice_start=0, det_slice_stop=30, indexed_rows=True)
    rm_sep = mp.run_tile(arr, arr, idx, 4, indexed_rows=True)
    np.testing.assert_array_equal(rm_none["events"]["int_max"], rm_p["events"]["int_max"])
    np.testing.assert_array_equal(rm_sep["events"]["int_max"], rm_p["events"]["int_max"])

    mp_no_det = _core.MovingPlan(
        years, doys, years, 10, 2, True, "clamp", 0.9, 0.1, 1, 1, 0.0, "type7", "window_direct", "omit",
    )
    with pytest.raises(ValueError, match="without det_doys"):
        mp_no_det.run_tile(arr, None, idx, 4, return_clim=True, det_slice_start=0, det_slice_stop=0, indexed_rows=True)


@pytest.mark.parametrize("name", ["smooth_width", "window_half_width"])
def test_rejects_unrepresentable_window_sizes(name):
    from marine_extremes.parameters import _validate_common_params

    widths = dict(smooth_width=1, window_half_width=0)
    widths[name] = 2**64 - 1
    with pytest.raises(ValueError, match=name):
        _validate_common_params(min_valid_fraction=0., **widths)
