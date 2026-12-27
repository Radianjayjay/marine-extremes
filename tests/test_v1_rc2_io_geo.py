"""Regression tests for packed inputs, CSV fidelity and parallel reader limits."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import xarray as xr

import marine_extremes as mx
from marine_extremes import runtime, spool, streaming
from marine_extremes.io.tabular import _CsvAdapter


@pytest.mark.parametrize("dim", ["station", "station_idx", "pixel_idx", "duration"])
@pytest.mark.parametrize("labels", [["001", "002"], ["1e3", "2e3"], [" 1", "2 "], ["NA", "OC"]])
def test_csv_string_coordinates(tmp_path, dim, labels):
    da = xr.DataArray(
        np.ones((10, 2)), dims=("time", dim),
        coords={"time": pd.date_range("2001-01-01", periods=10), dim: labels},
    )
    path = tmp_path / "events.csv"
    with mx.detect(da, out=path, baseline=mx.FixedThreshold(0)) as direct, mx.open(path) as reopened:
        for result in (direct, reopened):
            cat = result.events
            assert cat.spatial_dims == (dim,)
            assert cat.spatial_coords[dim].tolist() == labels
            table = cat.to_arrow()
            assert table.column(cat.spatial_columns[dim][0]).to_pylist() == labels
            assert table.column("duration").to_pylist() == [10, 10]
            assert table.column("pixel_idx").to_pylist() == [0, 1]


def test_csv_chunks_and_memory_guard(tmp_path, monkeypatch):
    path = tmp_path / "numeric.csv"
    path.write_text("station_idx,station,x_idx,x\n0,101,0,1\n1,102,1,002\n")
    original = pd.read_csv

    def bounded(*args, **kwargs):
        if kwargs.get("nrows") != 0:
            assert kwargs["chunksize"] > 0
            kwargs["chunksize"] = 1
        return original(*args, **kwargs)

    monkeypatch.setattr(pd, "read_csv", bounded)
    table = _CsvAdapter.read_events(path)
    assert table.column("station").to_pylist() == ["101", "102"]
    assert table.column("x").to_pylist() == ["1", "002"]
    cat = mx.EventCatalog.open(path, dtype={"station": int}, keep_default_na=False)
    assert cat.spatial_coords["station"].tolist() == [101, 102]
    with pytest.raises(MemoryError, match="memory_limit"):
        _CsvAdapter.read_events(path, mem_bytes=1)
    monkeypatch.setattr(runtime, "parse_memory_limit", lambda _: 100)
    with pytest.raises(MemoryError, match="memory_limit"):
        mx.open(path)


def test_zarr_validity_before_scaling(tmp_path):
    ds = xr.Dataset({"sst": ("time", np.arange(4, dtype=np.int16))})
    ds.sst.attrs.update(valid_range=[0, 1], scale_factor=1e-16, add_offset=25.0)
    nc, zarr = tmp_path / "packed.nc", tmp_path / "packed.zarr"
    ds.to_netcdf(nc)
    ds.to_zarr(zarr, consolidated=False)
    for path in (nc, zarr):
        with streaming.open_path_dataset(path)[0] as decoded:
            np.testing.assert_array_equal(decoded.sst.values, [25, 25, np.nan, np.nan])
        with streaming.open_path_dataset(path, mask_and_scale=False)[0] as raw:
            np.testing.assert_array_equal(raw.sst.values, [0, 1, 2, 3])


def test_reader_uses_one_allowance(monkeypatch):
    mib = 1024**2
    da = SimpleNamespace(_in_memory=False, encoding={"_mx_source_paths": [Path("a.nc")]},
                         sizes={"time": 128}, nbytes=128 * mib)
    opened = SimpleNamespace(da=da, source_file_count=128, time_dim="time")
    monkeypatch.setenv("MX_SPOOL_WORKERS", "8")
    monkeypatch.setattr(runtime, "pool_cpu_count", lambda: 8)
    monkeypatch.setattr(spool, "detect_compressed_fullframe_netcdf", lambda *_: False)
    monkeypatch.setattr(Path, "read_text", lambda self: "0 0")
    resources = {"avail_bytes": 4096 * mib, "hard_cap_bytes": 512 * mib}
    assert spool.direct_reader_limits(opened, 4096 * mib, da.nbytes, resources=resources)[:2] == (1, 0)
    resources["hard_cap_bytes"] = 4096 * mib
    assert spool.direct_reader_limits(opened, 512 * mib, da.nbytes, resources=resources)[:2] == (1, 0)
    workers, steps, _ = spool.direct_reader_limits(opened, 900 * mib, da.nbytes, resources=resources)
    assert workers == 2 and steps > 0
    assert 256 + workers * (256 + 8 * steps) <= 900


def test_csv_sparse_grid_budget(tmp_path):
    path = tmp_path / "sparse.csv"
    path.write_text("x_idx,x\n100000000,1\n")
    with pytest.raises(MemoryError, match="spatial grid"):
        _CsvAdapter().open(path, events_in_memory=True, mem_bytes=65536)


def test_a16_compute_climatology_external_moving_uses_target_years():
    ref_time = xr.date_range("1999-01-01", "1999-12-01", freq="MS")
    tgt_time = xr.date_range("2000-01-01", "2000-12-01", freq="MS")
    ref = xr.DataArray(np.full(len(ref_time), 20.0), dims=("time",), coords={"time": ref_time}, name="sst")
    tgt = xr.DataArray(np.full(len(tgt_time), 25.0), dims=("time",), coords={"time": tgt_time}, name="sst")
    base = mx.MovingBaseline(window_years=5, boundary="shrink", clim_data=ref)
    clim_ds = mx.compute_climatology(tgt, baseline=base, freq="monthly")
    assert clim_ds.coords["year"].values.tolist() == [2000]
    with mx.detect(tgt, baseline=mx.ExternalClimatology.from_dataset(clim_ds), freq="monthly") as replay:
        assert len(replay.events) == 1


def test_b15_public_mx_open_csv_dtype_override(tmp_path):
    t = xr.date_range("2001-01-01", periods=10, freq="D")
    da = xr.DataArray(
        np.full((10, 2), 2.0),
        dims=("time", "station"),
        coords={"time": t, "station": ["100", "200"]},
        name="sst",
    )
    csv_path = tmp_path / "stations.csv"
    pq_path = tmp_path / "stations.parquet"
    with mx.detect(da, out=csv_path, baseline=mx.FixedThreshold(1.0)):
        pass
    with mx.detect(da, out=pq_path, baseline=mx.FixedThreshold(1.0)):
        pass
    with mx.open(csv_path, dtype={"station": str}, keep_default_na=False) as reopened:
        assert reopened.events.to_pandas()["station"].tolist() == ["100", "200"]
    with pytest.raises(ValueError, match="CSV"):
        mx.open(pq_path, dtype={"station": str})
