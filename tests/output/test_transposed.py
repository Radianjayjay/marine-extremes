from __future__ import annotations

import numpy as np

import marine_extremes as mx
from tests.support.synthetic import make_grid_da


def test_save_transposed_climatology(tmp_path):
    da = make_grid_da(shape=(2, 2))
    # DetectResult.save() handles user-transposed grid DataArrays cleanly
    r_tr = mx.detect(da, baseline=("2000-01-01", "2002-12-31"))
    r_tr.clim = r_tr.clim.transpose("doy", "lon", "lat")
    nc_tr = tmp_path / "transposed_save.nc"
    r_tr.save(nc_tr)
    with mx.open(nc_tr) as r_tr_open:
        np.testing.assert_allclose(r_tr_open.clim.values, r_tr.clim.transpose("lat", "lon", "doy").values, equal_nan=True)
