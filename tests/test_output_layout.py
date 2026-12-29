import numpy as np
import pytest
import xarray as xr

import marine_extremes as mx


@pytest.fixture
def data():
    dates = np.arange("2000-12-26", "2001-01-09", dtype="datetime64[D]")
    values = np.ones((14, 2, 3))
    values[:7, 1, :] = 0
    return xr.DataArray(values, name="sst", dims=("time", "lon", "lat"),
                        coords={"time": dates, "lat": [20, 10, 0], "lon": [0, 1]})


BASE = mx.FixedThreshold(threshold_high=0.5)


@pytest.mark.parametrize("layout", ["yearly", "monthly", "input", "latitude"])
def test_layout(tmp_path, data, layout):
    for i, cut in enumerate([slice(None, 5), slice(5, None)]):
        data.isel(time=cut).to_netcdf(tmp_path / f"in{i}.nc")
    args = dict(data=str(tmp_path / "in*.nc"), out=tmp_path / "events.nc", baseline=BASE,
                output_layout=layout, return_diagnostics=True, detect_period=("2000-12-27", "2001-01-08"))
    if layout == "latitude":
        args["lat_chunk_size"] = 2
    assert "2 NetCDF files" in mx.plan(**args).summary()
    with mx.detect(**args) as result:
        paths = result.metadata["output_paths"]
        assert len(paths) == 2 and not args["out"].exists()
        with mx.open(paths[0]) as a, mx.open(paths[1]) as b:
            assert len(a.events) + len(b.events) == len(result.events) == 6
            axis = "lat" if layout == "latitude" else "time"
            for key in result.to_dataset().data_vars:
                joined = xr.concat([a.to_dataset()[key], b.to_dataset()[key]], dim=axis)
                xr.testing.assert_equal(joined, result.to_dataset()[key])
            if layout == "latitude":
                assert b.events.to_pandas().pixel_idx.tolist() == [0, 1]
                assert b.events.to_pandas().lat_idx.tolist() == [0, 0]
                assert b.events.grid_offsets.tolist() == [0, 1, 2]
            else:
                assert a.intensity_ts.sizes["time"] == (4 if layout == "input" else 5)
                assert a.events.to_pandas().duration.tolist() == [13] * 3
                assert b.events.to_pandas().duration.tolist() == [7] * 3
    assert not list(tmp_path.glob(".*.tmp.*"))
    with pytest.raises(FileExistsError):
        mx.detect(**args)


def test_layout_validation(data, tmp_path):
    for opts in [dict(output_layout="monthly", shard="0/2"), dict(output_layout="bad"),
                 dict(lat_chunk_size=1), dict(output_layout="latitude", lat_chunk_size=0)]:
        with pytest.raises(ValueError):
            mx.detect(data, out=tmp_path / "r.nc", baseline=BASE, **opts)
    assert not list(tmp_path.glob("*.nc"))


def test_failed_export_leaves_no_parts(tmp_path, data, monkeypatch):
    from marine_extremes.io import layout

    original = layout.write_part

    def fail_second(*args):
        if args[4].start:
            raise OSError("disk full")
        original(*args)

    monkeypatch.setattr(layout, "write_part", fail_second)
    with pytest.raises(OSError, match="disk full"):
        mx.detect(data, out=tmp_path / "events.nc", output_layout="yearly", baseline=BASE)
    assert not list(tmp_path.glob("*.nc"))


def test_empty_part_and_side_output(tmp_path, data):
    with mx.detect(data, out=tmp_path / "events.nc", output_layout="monthly",
                   clim_out=tmp_path / "clim.nc", return_clim=True, min_duration=20) as result:
        for path in result.metadata["output_paths"]:
            with mx.open(path) as part:
                assert len(part.events) == 0
                xr.testing.assert_equal(part.clim, result.clim)
        assert (tmp_path / "clim.nc").exists()
