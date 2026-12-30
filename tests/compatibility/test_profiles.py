import numpy as np
import pytest

import marine_extremes as mx
from marine_extremes.compat import CompatProfile
from tests.science.oracle import (
    _assert_event_frames_close,
    oracle_climatology_1d,
    oracle_detect_fixed,
)
from tests.support.detection import _detect
from tests.support.synthetic import _base_series, _to_xarray

# Explicit conventions keep this reference independent of the production preset table.
PROFILES = {
    "standard": ("type7", True, "interp_59_61", 1),
    "m_mhw": ("type5", False, "interp_59_61", 1),
    "m_mhw_python": ("type7", False, "interp_59_61", 1),
    "oliver": ("type7", True, "interp_59_61", 0),
    "heatwaveR": ("type7", True, "heatwaver_series", 1),
    "custom": ("type5", False, "interp_59_61", 0),
}


@pytest.mark.l1
@pytest.mark.parametrize("compat", PROFILES)
def test_compat_profiles_all_five_and_custom(compat):
    times, vals = _base_series(n_years=4, seed=14)
    period = ("2000-01-01", "2003-12-31")
    method, strict, feb29, ddof = PROFILES[compat]
    expected = oracle_detect_fixed(
        vals, times, baseline=period, event="both", quantile_method=method,
        strict_inequality=strict, feb29_mode=feb29, var_ddof=ddof,
    )
    profile = compat
    if compat == "custom":
        profile = CompatProfile(
            name="custom", quantile_method="type5", strict_inequality=False,
            feb29_mode="interp_59_61", smooth_nan_policy="omit", var_ddof=0,
        )
    with _detect(_to_xarray(vals, times), baseline=mx.FixedBaseline(*period), event="both", compat=profile) as res:
        assert np.isfinite(res.clim.values[59])
        for grid, reference in (
            (res.clim, expected.seas),
            (res.thresh_high, expected.thresh_high),
            (res.thresh_low, expected.thresh_low),
        ):
            np.testing.assert_allclose(grid.values, reference, atol=1e-9, rtol=1e-9, equal_nan=True)
        assert not expected.events.empty
        _assert_event_frames_close(res.events.to_pandas(), expected.events)


def test_heatwaver_and_oliver_feb29_modes_match_oracle():
    times, vals = _base_series(n_years=4, seed=15)
    da = _to_xarray(vals, times)
    for compat, mode in (("heatwaveR", "heatwaver_series"), ("oliver", "oliver_matrix")):
        if compat == "oliver":
            # oliver preset uses interp_59_61; custom profile forces oliver_matrix
            prof = CompatProfile(name="oliver_custom", quantile_method="type7", strict_inequality=True,
                                 feb29_mode="oliver_matrix", smooth_nan_policy="omit", var_ddof=0)
        else:
            prof = compat
        res = _detect(da, baseline=mx.FixedBaseline("2000-01-01", "2003-12-31"), event="both", compat=prof)
        orc = oracle_climatology_1d(
            vals, times, baseline=("2000-01-01", "2003-12-31"),
            quantile_method="type7", feb29_mode=mode, var_ddof=(0 if compat == "oliver" else 1),
        )
        assert np.allclose(res.clim.values, orc["seas"], atol=1e-9, rtol=1e-9, equal_nan=True)
        assert np.allclose(res.thresh_high.values, orc["thresh_high"], atol=1e-9, rtol=1e-9, equal_nan=True)
        assert np.allclose(res.thresh_low.values, orc["thresh_low"], atol=1e-9, rtol=1e-9, equal_nan=True)
