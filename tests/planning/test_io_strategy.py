from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
import xarray as xr

import marine_extremes as mx
from marine_extremes import api as api_mod
from marine_extremes import runtime as runtime_mod
from marine_extremes import streaming as streaming_mod
from tests.support.synthetic import make_grid


def test_estimate_max_tile_pixels_union_budget() -> None:
    """Shared union input time yields larger tile budgets than separate clim+det loads."""
    from marine_extremes.streaming import estimate_max_tile_pixels

    t_separate = estimate_max_tile_pixels(
        8 * 1024**3, 10957, 16071,
        return_clim=False, return_intensity_ts=False,
        return_daily_category_ts=False, return_event_category_ts=False,
        input_itemsize=4,
    )
    t_union = estimate_max_tile_pixels(
        8 * 1024**3, 10957, 16071,
        return_clim=False, return_intensity_ts=False,
        return_daily_category_ts=False, return_event_category_ts=False,
        input_itemsize=4, n_input_time=16071,
    )
    t_moving = estimate_max_tile_pixels(
        8 * 1024**3, 16071, 16071,
        return_clim=False, return_intensity_ts=False,
        return_daily_category_ts=False, return_event_category_ts=False,
        input_itemsize=4, n_input_time=16071,
    )
    assert t_union > t_separate
    assert t_moving > t_union


def test_auto_io_strategy_oserror_falls_back_to_tile(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    da = make_grid(n_years=2, n_lat=4, n_lon=4)
    nc_path = tmp_path / "compressed.nc"
    da.to_dataset(name="sst").to_netcdf(
        nc_path, encoding={"sst": {"zlib": True, "complevel": 1, "chunksizes": (1, 4, 4)}}
    )

    monkeypatch.setattr(api_mod, "estimate_max_tile_pixels", lambda *a, **k: 4)
    monkeypatch.setattr(
        runtime_mod.tempfile, "gettempdir", lambda: (_ for _ in ()).throw(FileNotFoundError("no tmpdir"))
    )

    with pytest.warns(UserWarning, match="falling back to io_strategy='tile'"):
        with mx.detect(nc_path, var="sst", event="high", memory_limit="4KB", io_strategy="auto") as res:
            assert res.metadata["timing_breakdown"]["io_strategy"] == "tile"
            assert "inaccessible" in res.metadata["io_reason"]
            assert res.events is not None


def test_auto_uses_spatially_aligned_chunks_without_spooling(tmp_path, monkeypatch):
    data = make_grid(n_years=2, n_lat=8, n_lon=6)
    monkeypatch.setattr(api_mod, "estimate_max_tile_pixels", lambda *a, **k: 12)
    for rows, expected in [(8, "transpose_spool"), (2, "tile")]:
        path = tmp_path / f"chunks_{rows}.nc"
        data.to_dataset(name="sst").to_netcdf(
            path, encoding={"sst": {"zlib": True, "chunksizes": (1, rows, 6)}}
        )
        with mx.detect(path, memory_limit=data.nbytes, spool_dir=tmp_path) as result:
            timing = result.metadata["timing_breakdown"]
            assert timing["io_strategy"] == expected
            if rows == 8:
                reference = result.events.to_pandas()
            else:
                assert "aligned" in result.metadata["io_reason"]
                pd.testing.assert_frame_equal(reference, result.events.to_pandas(), check_exact=True)


def test_full_shard_uses_streaming_tile_iterator():
    with patch.object(streaming_mod, "iter_spatial_tiles", wraps=streaming_mod.iter_spatial_tiles) as iterator:
        tiles = list(streaming_mod.iter_shard_tiles(("lat", "lon"), (4, 4), 4, 0, 16))
    iterator.assert_called_once_with(("lat", "lon"), (4, 4), 4)
    assert [(tile.flat_start, tile.flat_end) for tile in tiles] == [(0, 4), (4, 8), (8, 12), (12, 16)]


def test_preread_uses_streaming_tile_loader():
    data = xr.DataArray(
        np.arange(12.0).reshape(6, 2), dims=("time", "x"), coords={"time": pd.date_range("2001", periods=6)}
    )
    opened = streaming_mod.open_data_input(data)
    try:
        with patch.object(streaming_mod, "load_tile_as_pixels_x_time", wraps=streaming_mod.load_tile_as_pixels_x_time) as load:
            streaming_mod.preread_time_batched(opened, np.dtype("float64"), 16 * 1024**2)
        load.assert_called_once()
        np.testing.assert_array_equal(opened.da.values, data.values.T)
    finally:
        opened.close()
