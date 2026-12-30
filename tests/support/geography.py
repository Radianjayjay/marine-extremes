import numpy as np
import pandas as pd
import xarray as xr

import marine_extremes as mx


def _grid(curved=False):
    dims, shape = (("j", "i"), (2, 2)) if curved else (("ncells",), (4,))
    values = np.zeros((12, 4))
    values[:6, :] = [3, 4, 5, 6]
    return xr.DataArray(
        values.reshape((12, *shape)),
        dims=("time", *dims),
        coords={
            "time": pd.date_range("2001-01-01", periods=12),
            "nav_lat": (dims, np.array([0, 1, 70, np.nan]).reshape(shape)),
            "longitude_aux": (dims, np.array([-179, 173, 15, 180]).reshape(shape), {"standard_name": "longitude"}),
        },
    )


def _detect(data, **kw):
    return mx.detect(data, event="high", baseline=mx.FixedThreshold(threshold_high=1, climatology=0), **kw)


def _seasonal_grid():
    time = pd.date_range("2000-01-01", periods=366)
    lat = np.array([[10.0, 11.0], [20.0, 21.0]])
    lon = np.array([[120.0, 121.0], [130.0, 131.0]])
    values = 20 + np.sin(2 * np.pi * np.arange(366) / 366)[:, None, None]
    return xr.DataArray(
        np.broadcast_to(values, (366, 2, 2)).copy(),
        dims=("time", "y", "x"),
        coords={
            "time": time,
            "nav_lat": (("y", "x"), lat, {"standard_name": "latitude"}),
            "aux_lon": (("y", "x"), lon, {"standard_name": "longitude"}),
        },
    )
