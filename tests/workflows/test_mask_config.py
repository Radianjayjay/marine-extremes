from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr


def test_configured_ice_codes_and_valid_count(tmp_path: Path):
    from marine_extremes.config import run_from_config
    t_part = pd.date_range("2000-01-01", "2005-06-30", freq="D")
    idx_f = np.arange(t_part.size, dtype=np.float64)
    true_slope = 0.002
    y_part = 10.0 + 8.0 * np.sin(2.0 * np.pi * idx_f / 365.25) + true_slope * idx_f
    # Config round-trip for new keys (min_valid_count, deseasonalize, aux_inclusive, aux_na_value, aux_exclude_value)
    nc_in = tmp_path / "in.nc"
    ice_u8 = np.full((t_part.size, 2, 2), 10, dtype=np.uint8)
    ice_u8[:, 0, 1] = 255  # no-data code: must stay valid under aux_na_value=255 + aux_nan_as_valid=True
    ice_u8[:, 1, 1] = 20   # ice-covered: must be masked out under aux_max=15
    da_in = xr.Dataset(
        {
            "sst": (("time", "lat", "lon"), np.broadcast_to(y_part[:, None, None], (t_part.size, 2, 2)).copy()),
            "ice": (("time", "lat", "lon"), ice_u8),
        },
        coords={"time": t_part, "lat": [0.0, 1.0], "lon": [10.0, 11.0]},
    )
    da_in.to_netcdf(nc_in)
    cfg_p = tmp_path / "cfg.yaml"
    cfg_p.write_text(
        f"data: {nc_in}\nvar: sst\nout: {tmp_path / 'out.nc'}\nmin_valid_count: 10\n"
        "baseline:\n  kind: detrended\n  method: linear\n  deseasonalize: true\n"
        "mask:\n  aux: ice\n  aux_max: 15\n  aux_inclusive: left\n  aux_na_value: 255\n  aux_exclude_value: 254\n  aux_nan_as_valid: true\n",
        encoding="utf-8",
    )
    with run_from_config(cfg_p) as r_cfg:
        assert r_cfg.metadata["min_valid_count"] == 10
        assert np.isfinite(r_cfg.clim.isel(lat=0, lon=1)).any()
        assert np.isnan(r_cfg.clim.isel(lat=1, lon=1)).all()
