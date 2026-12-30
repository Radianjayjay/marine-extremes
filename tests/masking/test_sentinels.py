from __future__ import annotations

import numpy as np
import pytest
import xarray as xr

import marine_extremes as mx


@pytest.mark.parametrize("dtype", [np.int64, np.uint64])
@pytest.mark.parametrize("partial", [False, True])
def test_masked_integer_sentinels_are_exact(dtype, partial):
    code = np.iinfo(dtype).max
    values = np.array([code - 1, code, 10, code], dtype=dtype)
    masked = np.ma.array(values, mask=[False, False, True, True] if partial else False)
    keep = mx.build_mask(masked, exclude_value=code, atol=0)
    assert not np.ma.isMaskedArray(keep)
    np.testing.assert_array_equal(keep, [True, False, True, partial])
    np.testing.assert_array_equal(
        mx.build_mask(aux=masked, aux_na_value=code, aux_nan_as_valid=False, atol=0),
        [True, False, not partial, False],
    )
    np.testing.assert_array_equal(
        mx.build_mask(aux=masked, aux_exclude_value=code, aux_nan_as_valid=True, atol=0),
        [True, False, True, partial],
    )


def test_auxiliary_bounds_and_exact_missing_codes():
    # 4b. build_mask aux_inclusive, aux_exclude_value, & aux_na_value
    sic = np.array([0.0, 0.14, 0.15, 0.20, np.nan])
    assert np.array_equal(
        mx.build_mask(aux=sic, aux_max=0.15, aux_inclusive=False, aux_nan_as_valid=True),
        np.array([True, True, False, False, True]),
    )
    assert np.array_equal(
        mx.build_mask(aux=sic, aux_min=0.0, aux_max=0.15, aux_inclusive="left", aux_nan_as_valid=False),
        np.array([True, True, False, False, False]),
    )
    qc = np.array([3.0, 4.0, 5.0, 255.0, np.nan])
    assert np.array_equal(
        mx.build_mask(aux=qc, aux_min=4.0, aux_exclude_value=255.0, aux_nan_as_valid=False),
        np.array([False, True, True, False, False]),
    )
    # Raw uint8 sea-ice concentration (0..100, 255=no-data/unobserved treated like NaN)
    sic_u8 = np.array([0, 14, 15, 80, 255], dtype=np.uint8)
    assert np.array_equal(
        mx.build_mask(aux=sic_u8, aux_max=15, aux_inclusive="left", aux_na_value=255, aux_nan_as_valid=True),
        np.array([True, True, False, False, True]),
    )
    assert np.array_equal(
        mx.build_mask(aux=sic_u8, aux_max=15, aux_inclusive="left", aux_na_value=255, aux_nan_as_valid=False),
        np.array([True, True, False, False, False]),
    )
    # Contrast: aux_exclude_value always forces False even when aux_nan_as_valid=True
    assert np.array_equal(
        mx.build_mask(aux=sic_u8, aux_max=15, aux_inclusive="left", aux_exclude_value=255, aux_nan_as_valid=True),
        np.array([True, True, False, False, False]),
    )
    # aux_na_value inside [aux_min, aux_max] still obeys aux_nan_as_valid rather than passing bounds
    aux_in = np.array([-999.0, 0.0, 10.0, np.nan])
    assert np.array_equal(
        mx.build_mask(aux=aux_in, aux_min=-1000.0, aux_max=100.0, aux_na_value=-999.0, aux_nan_as_valid=False),
        np.array([False, True, True, False]),
    )
    assert np.array_equal(
        mx.build_mask(aux=aux_in, aux_min=-1000.0, aux_max=100.0, aux_na_value=[-999.0, 255.0], aux_nan_as_valid=True),
        np.array([True, True, True, True]),
    )
    # aux_na_value alone with aux_nan_as_valid=False drops NaN + sentinel codes
    assert np.array_equal(
        mx.build_mask(aux=sic_u8, aux_na_value=255, aux_nan_as_valid=False),
        np.array([True, True, True, True, False]),
    )
    # 1D ndarray sentinel input (CF flag_values / missing_value attrs)
    assert np.array_equal(
        mx.build_mask(aux=sic_u8, aux_max=15, aux_inclusive="left", aux_na_value=np.array([254, 255], dtype=np.uint8), aux_nan_as_valid=True),
        np.array([True, True, False, False, True]),
    )
    # Exact int64 / uint64 matching without float64 precision loss or spurious overlap
    u64 = np.array([18446744073709551614, 18446744073709551615, 18446744073709550600, 10], dtype=np.uint64)
    assert np.array_equal(
        mx.build_mask(aux=u64, aux_na_value=18446744073709551614, atol=0.0, aux_nan_as_valid=False),
        np.array([False, True, True, True]),
    )
    i64 = np.array([2**63 - 1, 2**63 - 2, 10], dtype=np.int64)
    assert np.array_equal(
        mx.build_mask(aux=i64, aux_na_value=2**63 - 1, aux_exclude_value=2**63 - 2, atol=0.0, aux_nan_as_valid=True),
        np.array([True, False, True]),
    )
    # float32 defense-in-depth at 2*tol boundary: aux_exclude_value always wins over is_aux_na
    f32_b = np.array([1e-6], dtype=np.float32)
    assert np.array_equal(
        mx.build_mask(aux=f32_b, aux_na_value=0.0, aux_exclude_value=2e-6 + 1e-14, atol=1e-6, aux_nan_as_valid=True),
        np.array([False]),
    )
    # float16 / float32 out-of-range and extreme sentinels emit zero RuntimeWarning; float32(1e20) still matches 1e20
    import warnings as _warnings
    with _warnings.catch_warnings(record=True) as w_rec:
        _warnings.simplefilter("always")
        assert np.array_equal(
            mx.build_mask(aux=np.array([0.0, 1.0, np.nan], dtype=np.float16), aux_max=5.0, aux_na_value=99999.0, aux_nan_as_valid=True),
            np.array([True, True, True]),
        )
        assert np.array_equal(
            mx.build_mask(aux=np.array([-3e38, 0.0, 3e38], dtype=np.float32), aux_na_value=3e38, aux_nan_as_valid=False),
            np.array([True, True, False]),
        )
        assert np.array_equal(
            mx.build_mask(aux=np.array([1.0, 1e20], dtype=np.float32), aux_exclude_value=1e20, aux_nan_as_valid=True),
            np.array([True, False]),
        )
    assert not [w for w in w_rec if issubclass(w.category, RuntimeWarning)]
    # scope="pixel" + max_excluded_fraction with aux_na_value under True vs False
    px_sic = xr.DataArray(
        np.array([[0, 255], [0, 255], [10, 255], [10, 20]], dtype=np.uint8),
        dims=("time", "loc"),
    )
    assert np.array_equal(
        mx.build_mask(aux=px_sic, aux_max=15, aux_inclusive="left", aux_na_value=255, aux_nan_as_valid=True, scope="pixel", max_excluded_fraction=0.3),
        np.array([True, True]),  # loc 1 has only 1/4=0.25 excluded (the 20), 255 kept as valid
    )
    assert np.array_equal(
        mx.build_mask(aux=px_sic, aux_max=15, aux_inclusive="left", aux_na_value=255, aux_nan_as_valid=False, scope="pixel", max_excluded_fraction=0.3),
        np.array([True, False]),  # loc 1 has 4/4=1.0 excluded
    )
    with pytest.raises(ValueError, match="empty interval"):
        mx.build_mask(aux=sic, aux_min=0.15, aux_max=0.15, aux_inclusive=False, aux_nan_as_valid=True)
