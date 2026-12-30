from __future__ import annotations

import os

import numpy as np
import pytest

import marine_extremes as mx
from marine_extremes import _core
from tests.support.synthetic import make_grid_da


def test_invalid_detection_slices_and_fortran_arrays():
    # FixedPlan det_doys=None with invalid det_slice raises ValueError (never PanicException)
    years = np.full(10, 2000, dtype=np.int32)
    doys = np.arange(1, 11, dtype=np.uint16)
    in_p = np.ones(10, dtype=np.uint8)
    with pytest.raises(ValueError, match="det_slice"):
        _core.FixedPlan(
            years, doys, in_p, 366, 0.9, 0.1, 5, 31, 0.0, "type7", "interp_59_61", "omit",
            det_doys=None, detrend_order="linear", fit_mask=in_p,
            clim_slice_start=0, clim_slice_stop=10, det_slice_start=5, det_slice_stop=20,
        )
    with pytest.raises(ValueError, match="det_slice"):
        _core.FixedPlan(
            years, doys, in_p, 366, 0.9, 0.1, 5, 31, 0.0, "type7", "interp_59_61", "omit",
            det_doys=None, detrend_order="linear", fit_mask=in_p,
            clim_slice_start=0, clim_slice_stop=10, det_slice_start=0, det_slice_stop=5,
        )

    # Fortran-contiguous 2D arrays rejected at PyO3 boundary (no silent row/col corruption)
    c_arr = np.vstack([np.full(10, 10.0), np.full(10, 50.0)])
    f_arr = np.asfortranarray(c_arr)
    fp = _core.FixedPlan(years, doys, in_p, 366, 0.9, 0.1, 5, 31, 0.0, "type7", "interp_59_61", "omit")
    with pytest.raises(ValueError, match="C-contiguous"):
        fp.compute_climatology(f_arr)
    cp = _core.CurvesPlan("high", 5, 2, 0, None, "flag", True, 1)
    with pytest.raises(ValueError, match="C-contiguous"):
        cp.run_curves(f_arr, np.zeros((2, 10)), np.ones((2, 10)), -np.ones((2, 10)), np.array([0, 1], dtype=np.int64), 2)
    with pytest.raises(ValueError, match="C-contiguous"):
        cp.run_curves(c_arr, np.asfortranarray(np.zeros((2, 10))), np.ones((2, 10)), -np.ones((2, 10)), np.array([0, 1], dtype=np.int64), 2)


def test_failed_external_fit_releases_file_handles(tmp_path):
    # Failed _PreparedFixed with external clim_data file does not leak file descriptors
    da = make_grid_da(shape=(2, 2))
    ext_nc = tmp_path / "ext_clim.nc"
    da.to_dataset(name="sst").to_netcdf(ext_nc)
    if os.path.isdir("/proc/self/fd"):
        before_fd = len(os.listdir("/proc/self/fd"))
        caught_excs = []
        for _ in range(10):
            try:
                mx.detect(da, baseline=mx.FixedBaseline("1900-01-01", "1905-12-31", clim_data=ext_nc, clim_var="sst"))
            except ValueError as exc:
                caught_excs.append(exc)
        after_fd = len(os.listdir("/proc/self/fd"))
        assert len(caught_excs) == 10
        assert after_fd - before_fd <= 2
