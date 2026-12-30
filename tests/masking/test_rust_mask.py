from __future__ import annotations

import numpy as np
import pytest
import xarray as xr

import marine_extremes as mx


@pytest.mark.parametrize("data_dtype", [np.float32, np.float64])
@pytest.mark.parametrize("aux_dtype", [np.uint8, np.int16, np.int32, np.float32, np.float64, np.bool_])
def test_rust_apply_mask_inplace_bit_exact_vs_numpy(data_dtype: type, aux_dtype: type) -> None:
    """Verify _core.apply_mask_inplace and _core.aux_any_valid match NumPy _eval_data_keep/_eval_aux_keep bit-for-bit."""
    from marine_extremes import _core
    from marine_extremes.masking import _eval_aux_keep, _eval_data_keep, _parse_inclusive

    rng = np.random.default_rng(2026)
    nrows, ncols = 12, 12  # square shape also exercises unambiguous 1D aux_axis broadcast
    base_data = rng.uniform(-12.0, 65.0, size=(nrows, ncols)).astype(data_dtype)
    base_data[0, 0] = np.nan
    base_data[0, 1] = np.inf
    base_data[0, 2] = -np.inf
    base_data[1, 0] = data_dtype(-1.8)
    base_data[1, 1] = data_dtype(10.0)
    base_data[1, 2] = data_dtype(-9.0)
    base_data[1, 3] = data_dtype(60.0)

    if aux_dtype is np.bool_:
        aux_2d = rng.random((nrows, ncols)) > 0.35
        aux_row = rng.random(nrows) > 0.35
        aux_col = rng.random(ncols) > 0.35
        # Plain bool mask (no numeric rules)
        got = base_data.copy()
        _core.apply_mask_inplace(
            got,
            aux_2d,
            valid_min=-9.0,
            valid_max=60.0,
            excl_ranges=[(10.0, 12.0)],
            excl_vals=[-1.8],
            excl_tol=1e-6,
        )
        keep_d = _eval_data_keep(
            base_data, ex_vals=[-1.8], ex_range=(10.0, 12.0), val_range=(-9.0, 60.0), tol=1e-6
        )
        ref = base_data.copy()
        ref[~(keep_d & aux_2d)] = np.nan
        np.testing.assert_array_equal(got, ref)
        assert _core.aux_any_valid(aux_2d) is bool(np.any(aux_2d))
        assert _core.aux_any_valid(np.zeros((nrows, ncols), dtype=np.bool_)) is False

        # 1D row and col broadcasts on square matrix
        got_r = base_data.copy()
        _core.apply_mask_inplace(got_r, aux_row, aux_axis=0)
        ref_r = base_data.copy()
        ref_r[~aux_row, :] = np.nan
        np.testing.assert_array_equal(got_r, ref_r)

        got_c = base_data.copy()
        _core.apply_mask_inplace(got_c, aux_col, aux_axis=1)
        ref_c = base_data.copy()
        ref_c[:, ~aux_col] = np.nan
        np.testing.assert_array_equal(got_c, ref_c)
        return

    if np.issubdtype(aux_dtype, np.integer):
        aux_2d = rng.integers(0, 30, size=(nrows, ncols)).astype(aux_dtype)
        aux_2d[0, 3] = aux_dtype(15)
        aux_2d[0, 4] = aux_dtype(5)
        aux_2d[0, 5] = aux_dtype(10)  # aux_excl_vals priority
        na_code = 255 if aux_dtype is np.uint8 else -99
        aux_2d[2, :] = aux_dtype(na_code)
        aux_row = aux_2d[:, 0].copy()
        aux_col = aux_2d[0, :].copy()
        lo_a, hi_a = 5.0, 15.0
        na_vals = [na_code]
        ex_vals = [10]
        tol = 1e-6
    else:
        aux_2d = rng.uniform(-0.2, 0.4, size=(nrows, ncols)).astype(aux_dtype)
        aux_2d[0, 3] = aux_dtype(0.15)  # NEP 50 float32 boundary!
        aux_2d[0, 4] = aux_dtype(0.0)
        aux_2d[0, 5] = aux_dtype(0.05)  # aux_excl_vals priority
        aux_2d[2, 0] = np.nan
        aux_2d[2, 1] = np.inf
        aux_2d[2, 2] = -np.inf
        aux_2d[2, 3] = aux_dtype(-999.0)
        aux_row = aux_2d[:, 0].copy()
        aux_col = aux_2d[0, :].copy()
        lo_a, hi_a = 0.0, 0.15
        na_vals = [-999.0]
        ex_vals = [0.05]
        tol = 1e-6

    for inc_mode in ("both", "left", "right", "neither"):
        inc_lo, inc_hi = _parse_inclusive(inc_mode, "aux_inclusive")
        for nan_valid in (True, False):
            # 2D full + fused primary data rules
            got = base_data.copy()
            _core.apply_mask_inplace(
                got,
                aux_2d,
                valid_min=-9.0,
                valid_max=60.0,
                excl_ranges=[(10.0, 12.0)],
                excl_vals=[-1.8],
                excl_tol=tol,
                aux_min=lo_a,
                aux_max=hi_a,
                aux_inc_min=inc_lo,
                aux_inc_max=inc_hi,
                aux_na_vals=[float(v) for v in na_vals],
                aux_excl_vals=[float(v) for v in ex_vals],
                aux_nan_as_valid=nan_valid,
                aux_tol=tol,
            )
            keep_d = _eval_data_keep(
                base_data, ex_vals=[-1.8], ex_range=(10.0, 12.0), val_range=(-9.0, 60.0), tol=tol
            )
            keep_a = _eval_aux_keep(
                aux_2d,
                lo_a=lo_a,
                hi_a=hi_a,
                inc_lo=inc_lo,
                inc_hi=inc_hi,
                na_vals=na_vals,
                ex_vals=ex_vals,
                aux_nan_as_valid=nan_valid,
                tol=tol,
            )
            ref = base_data.copy()
            ref[~(keep_d & keep_a)] = np.nan
            np.testing.assert_array_equal(got, ref)
            assert _core.aux_any_valid(
                aux_2d,
                aux_min=lo_a,
                aux_max=hi_a,
                aux_inc_min=inc_lo,
                aux_inc_max=inc_hi,
                aux_na_vals=[float(v) for v in na_vals],
                aux_excl_vals=[float(v) for v in ex_vals],
                aux_nan_as_valid=nan_valid,
                aux_tol=tol,
            ) is bool(np.any(keep_a))

            # 1D row broadcast (aux_axis=0) and col broadcast (aux_axis=1)
            for aux_1d, axis in ((aux_row, 0), (aux_col, 1)):
                got_1d = base_data.copy()
                _core.apply_mask_inplace(
                    got_1d,
                    aux_1d,
                    aux_min=lo_a,
                    aux_max=hi_a,
                    aux_inc_min=inc_lo,
                    aux_inc_max=inc_hi,
                    aux_na_vals=[float(v) for v in na_vals],
                    aux_excl_vals=[float(v) for v in ex_vals],
                    aux_nan_as_valid=nan_valid,
                    aux_tol=tol,
                    aux_axis=axis,
                )
                keep_1d = _eval_aux_keep(
                    aux_1d,
                    lo_a=lo_a,
                    hi_a=hi_a,
                    inc_lo=inc_lo,
                    inc_hi=inc_hi,
                    na_vals=na_vals,
                    ex_vals=ex_vals,
                    aux_nan_as_valid=nan_valid,
                    tol=tol,
                )
                ref_1d = base_data.copy()
                if axis == 0:
                    ref_1d[~keep_1d, :] = np.nan
                else:
                    ref_1d[:, ~keep_1d] = np.nan
                np.testing.assert_array_equal(got_1d, ref_1d)


def test_rust_bool_aux_numeric_rules_and_mixed_dtype_reuse_primary_data() -> None:
    """Verify BoolAuxRules numeric mode and float32->float64 reuse_primary_data masking parity."""
    from marine_extremes import _core
    from marine_extremes.streaming import SpatialTile, _load_tile_2d

    data = np.array([[10.0, 20.0, 30.0], [40.0, 50.0, 60.0]], dtype=np.float64)
    aux_b = np.array([[True, False, True], [False, True, False]], dtype=np.bool_)
    got = data.copy()
    _core.apply_mask_inplace(got, aux_b, aux_min=0.5, aux_inc_min=True)
    ref = data.copy()
    ref[~aux_b] = np.nan
    np.testing.assert_array_equal(got, ref)
    assert _core.aux_any_valid(aux_b, aux_min=0.5, aux_excl_vals=[1.0]) is False

    # Mixed dtype: float32 DataArray loaded into float64 with reuse_primary_data=True
    vals = np.array([[[15.0, 99.0], [-1.8, 22.0]], [[18.0, 25.0], [10.5, 20.0]]], dtype=np.float32)
    da = xr.DataArray(vals, dims=("time", "lat", "lon"))
    mask = mx.build_mask(data=da, valid_range=(-9.0, 60.0), exclude_value=[-1.8], exclude_range=(10.0, 11.0))
    tile = SpatialTile(
        isel_dict={"lat": slice(0, 2), "lon": slice(0, 2)},
        tile_shape=(2, 2),
        flat_start=0,
        flat_end=4,
    )
    loaded = _load_tile_2d(da, tile, "time", None, np.dtype(np.float64), mask, time_first=False)
    # Primary data rules must evaluate on native float32 before widening to float64 (float32(-1.8) != float64(-1.8)).
    assert np.isnan(loaded[2, 0])
    expected_f32 = vals.copy()
    expected_f32[expected_f32 > 60.0] = np.nan
    expected_f32[expected_f32 == np.float32(-1.8)] = np.nan
    expected_f32[(expected_f32 >= 10.0) & (expected_f32 <= 11.0)] = np.nan
    expected = expected_f32.astype(np.float64).transpose(1, 2, 0).reshape(4, 2)
    np.testing.assert_array_equal(loaded, expected)

    # Out-of-range i32 integer sentinels with tol=1-1e-10 must keep i32::MAX / i32::MIN identically to NumPy
    from marine_extremes.masking import _eval_aux_keep

    a_i32 = np.array([[2_147_483_647, -2_147_483_648]], dtype=np.int32)
    d_i32 = np.array([[10.0, 20.0]], dtype=np.float64)
    _core.apply_mask_inplace(d_i32, a_i32, aux_excl_vals=[2_147_483_648.0, -2_147_483_649.0], aux_tol=1.0 - 1e-10)
    keep_np = _eval_aux_keep(
        a_i32,
        lo_a=None,
        hi_a=None,
        inc_lo=True,
        inc_hi=True,
        na_vals=None,
        ex_vals=[2_147_483_648, -2_147_483_649],
        aux_nan_as_valid=False,
        tol=1.0 - 1e-10,
    )
    assert keep_np.tolist() == [[True, True]]
    np.testing.assert_array_equal(d_i32, np.array([[10.0, 20.0]]))
