from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import xarray as xr

import marine_extremes as mx
from marine_extremes import geography
from tests.support.geography import _detect

try:  # The MCP server is an optional extra.
    from marine_extremes import mcp_server
except Exception:  # pragma: no cover - optional dependency
    mcp_server = None


CF_LON_ATTRS = {"standard_name": "longitude", "units": "degrees_east", "axis": "X"}


WRAP = {"lon": [170, -170]}


T = np.arange("2001-01-01", "2001-01-11", dtype="datetime64[D]")


def field(axis: str = "x", labels=(0, 1), values: float = 2.0) -> xr.DataArray:
    """Ten-day field that yields exactly one event per cell."""
    data = np.full((T.size, len(labels)), values, dtype=np.float64)
    return xr.DataArray(
        data, dims=("time", axis), coords={"time": T, axis: list(labels)}, name="sst"
    )


TH = mx.FixedThreshold(1)


def with_catalog(da: xr.DataArray, fmt: str, tmp_path, check, **kw) -> None:
    """Run ``check(events)`` against a memory catalog or a reopened on-disk catalog."""
    if fmt == "memory":
        with mx.detect(da, baseline=TH, **kw) as res:
            check(res.events)
        return
    out = tmp_path / f"events.{fmt}"
    with mx.detect(da, baseline=TH, out=out, **kw):
        pass
    check(mx.EventCatalog.open(out))


OPTIONS = dict(
    baseline=mx.FixedThreshold(0), return_clim=False, return_intensity_ts=True, return_daily_category_ts=False
)


@pytest.mark.parametrize(
    "values,lo,hi,expected",
    [
        ((-179.0, -170.0, 0.0, 170.0, 179.0), 170, -170, [0, 1, 3, 4]),  # antimeridian wrap
        ((350.0, 0.0, 10.0), 350, 10, [0, 1, 2]),  # prime-meridian wrap
        ((0.0, 90.0, 180.0, 270.0), 0, 360, [0, 1, 2, 3]),  # full circle (0-360)
        ((-180.0, -90.0, 0.0, 90.0), -180, 180, [0, 1, 2, 3]),  # full circle (+-180)
        ((-180.0, -90.0, 0.0, 90.0), 170, 180, [0]),  # inclusive periodic endpoint
        ((0.0, 90.0, 180.0, 270.0), 350, 360, [0]),  # inclusive periodic endpoint
        ((10.0, 20.0), 10, 10, [0]),  # zero-width point bounds
        ((170.0, 179.0, -179.0, -170.0), 170, -170, [0, 1, 2, 3]),  # non-monotonic wrapped
    ],
)
def test_g01_cyclic_lon_selection(values, lo, hi, expected):
    idx, _wrap = geography.cyclic_lon_selection(values, lo, hi)
    assert sorted(idx.tolist()) == expected


def test_g01_cyclic_angle_distance():
    dist = geography.cyclic_angle_distance([0.0, 90.0, 180.0, 270.0], -90.0)
    np.testing.assert_allclose(dist, [90.0, 180.0, 90.0, 0.0])


def test_g01_role_detection():
    assert geography.coord_role("x", {"standard_name": "longitude"})["role"] == "longitude"
    assert geography.coord_role("x", {"axis": "X", "units": "degrees_east"})["role"] == "longitude"
    assert geography.coord_role("xt_ocean")["role"] == "longitude"
    assert geography.coord_role("nav_lon")["role"] == "longitude"
    assert "role" not in geography.coord_role("x", {"units": "m"})
    assert not geography.role_is_longitude(geography.coord_role("x", {"units": "m"}))
    assert geography.role_is_longitude(geography.coord_role("lon"))


@pytest.mark.parametrize("fmt", ["memory", "parquet", "nc", "zarr"])
def test_g01_cf_longitude_survives_reopen(tmp_path, fmt):
    """A dim named ``x`` is longitude only because of its CF metadata, in detect and in the catalog."""
    x = field("x", (-179.0, -170.0, 0.0, 170.0, 179.0))
    x.x.attrs.update(CF_LON_ATTRS)

    def check(events):
        assert events.is_longitude_dim("x")
        assert "x" in events.longitude_dims
        np.testing.assert_array_equal(events.count_map(region=WRAP), [1, 1, 0, 1, 1])
        np.testing.assert_array_equal(events.count_map(region={"x": [170, -170]}), [1, 1, 0, 1, 1])
        got = events.filter(region=WRAP)
        assert sorted(got.pixel_idx.tolist()) == [0, 1, 3, 4]
        assert int(events.aggregate("all", region=WRAP).n_events.iloc[0]) == 4

    with_catalog(x, fmt, tmp_path, check)


def test_g01_projected_x_is_never_wrapped():
    """Without CF longitude metadata a projected ``x`` axis keeps plain interval semantics."""
    x = field("x", (-179.0, -170.0, 0.0, 170.0, 179.0))
    x.x.attrs.update(units="m", standard_name="projection_x_coordinate")
    with mx.detect(x, baseline=TH) as res:
        events = res.events
        assert not events.is_longitude_dim("x")
        np.testing.assert_array_equal(events.count_map(region={"x": [0.0, 179.0]}), [0, 0, 1, 1, 1])


@pytest.mark.parametrize(
    "lons,bounds",
    [([-180.0, -90.0, 0.0, 90.0], [170, 180]), ([0.0, 90.0, 180.0, 270.0], [350, 360])],
)
@pytest.mark.parametrize("fmt", ["memory", "parquet"])
def test_g01_inclusive_endpoint(tmp_path, lons, bounds, fmt):
    def check(events):
        np.testing.assert_array_equal(events.count_map(region={"lon": bounds}), [1, 0, 0, 0])
        got = events.filter(region={"lon": bounds})
        assert got.lon.tolist() == [lons[0]]

    with_catalog(field("lon", lons), fmt, tmp_path, check)


def test_g01_cropped_wrap_region_refilters():
    """A wrap crop leaves non-monotonic coordinates that must still be filterable."""
    with mx.detect(field("lon", (-179.0, -170.0, 0.0, 170.0, 179.0)), region=WRAP, baseline=TH) as res:
        events = res.events
        coords = np.asarray(events.spatial_coords["lon"], dtype=float)
        assert coords.size == 4
        assert not np.all(np.diff(coords) > 0)  # non-monotonic after the wrap crop
        np.testing.assert_array_equal(events.count_map(region={"lon": [178, -178]}), [0, 1, 1, 0])
        assert len(events.filter(region={"lon": [178, -178]})) == 2
        assert int(events.aggregate("all", region={"lon": [178, -178]}).n_events.iloc[0]) == 2


@pytest.mark.parametrize("fmt", ["memory", "parquet"])
def test_g01_regular_longitude_nearest(tmp_path, fmt):
    def check(events):
        assert events.sel(lon=-90.0).lon.tolist() == [270.0]
        assert events.sel(lon=90.0).lon.tolist() == [90.0]
        # Equidistant target: the choice must be deterministic across repeated lookups.
        first = events.sel(lon=45.0).lon.tolist()
        assert first == events.sel(lon=45.0).lon.tolist()
        assert first[0] in (0.0, 90.0)

    with_catalog(field("lon", (0.0, 90.0, 180.0, 270.0)), fmt, tmp_path, check)


def test_g01_longitude_conventions_and_descending_axes():
    with mx.detect(field("lon", (270.0, 180.0, 90.0, 0.0)), baseline=TH) as res:
        events = res.events
        np.testing.assert_array_equal(events.count_map(region={"lon": [80, 100]}), [0, 0, 1, 0])
        # 350 -> 10 going east covers 0 but not 270 (which is 80 degrees west of 350).
        np.testing.assert_array_equal(events.count_map(region={"lon": [350, 10]}), [0, 0, 0, 1])
    with mx.detect(field("xt_ocean", (350.0, 10.0)), baseline=TH) as res:
        events = res.events
        assert events.is_longitude_dim("xt_ocean")
        np.testing.assert_array_equal(events.count_map(region={"xt_ocean": [345, 15]}), [1, 1])


@pytest.mark.skipif(mcp_server is None, reason="MCP server unavailable")
def test_g01_mcp_honors_cyclic_longitude(tmp_path):
    path = tmp_path / "mcp.parquet"
    with mx.detect(field("lon", (0.0, 90.0, 180.0, 270.0)), baseline=TH, out=path):
        pass
    got = mcp_server.query_events(str(path), coords={"lon": -90.0})
    assert got["total_matched"] == 1
    assert [row["lon"] for row in got["events"]] == [270.0]
    summary = mcp_server.summarize_result(str(path), region={"lon": [350, 360]})
    assert summary["groups"][0]["n_events"] == 1


@pytest.mark.parametrize("unit", ["degrees_east", "degree_east", "degrees_E", "degree_E", "degreesE", "degreeE"])
def test_units_only_crop_and_no_role_leak(unit):
    da = field("x", [0, 90, 180, 270])
    da.x.attrs["units"] = unit
    assert geography.coord_attrs_are_latitude({"units": unit.replace("east", "north").replace("E", "N")})
    with mx.detect(da, baseline=TH, region={"lon": [270, 0]}) as result:
        assert result.events.spatial_coords["x"].tolist() == [270, 0]
        assert result.events.is_longitude_dim("x")
    for labels in ([270, 0], [0, 90, 180, 270]):
        with mx.detect(field("x", labels), baseline=TH) as result:
            assert not result.events.is_longitude_dim("x")


@pytest.mark.parametrize("fmt", ["nc", "parquet", "zarr"])
@pytest.mark.parametrize("dim", ["duration", "grid_offsets"])
def test_backend_names_and_mapped_selector(tmp_path, fmt, dim):
    def check(events):
        assert events.sel(**{f"coord_{dim}": 7}).pixel_idx.tolist() == [0]
        with pytest.raises(KeyError, match="Duplicate"):
            events.sel(**{dim: 7, f"coord_{dim}": 8})

    with_catalog(field(dim, [7, 8]), fmt, tmp_path, check)


def test_mapped_selector_ambiguity():
    da = field("duration", [1, 2]).expand_dims(coord_duration=[3, 4], axis=2)
    with mx.detect(da, baseline=TH) as result:
        cols = result.events.spatial_columns
        assert cols["coord_duration"][0] == "coord_duration"
        assert cols["duration"][0] != "coord_duration"
        assert len(result.events.sel(**{cols["duration"][0]: 1, "coord_duration": 3})) == 1
        assert len(result.events.sel(duration=1, coord_duration=3)) == 1


@pytest.mark.parametrize("ext", ["npz", "mat"])
def test_persisted_cyclic_longitude(tmp_path, grid, ext):
    da = grid.isel(lat=0, drop=True).rename(lon="x").assign_coords(x=[-175, 0, 175])
    da.x.attrs["standard_name"] = "longitude"
    path = tmp_path / f"cyclic.{ext}"
    mx.detect(da, out=path, **OPTIONS).close()
    with mx.open(path) as result:
        np.testing.assert_array_equal(result.events.count_map(region={"x": [170, -170]}), [1, 0, 1])


def test_r2_09_curvilinear_cf_units_support_region_selection_and_roundtrip(tmp_path: Path) -> None:
    values = np.full((20, 2, 3), 25.0)
    data = xr.DataArray(
        values,
        dims=("time", "nlat", "nlon"),
        coords={
            "time": pd.date_range("2001-01-01", periods=20),
            "TLAT": (("nlat", "nlon"), [[10.0, 10.0, 10.0], [20.0, 20.0, 20.0]], {"units": "degrees_north"}),
            "TLONG": (("nlat", "nlon"), [[100.0, 110.0, 120.0], [100.0, 110.0, 120.0]], {"units": "degrees_east"}),
        },
        name="sst",
    )
    with mx.detect(
        data,
        baseline=mx.FixedThreshold(20.0),
        region={"lat": [15, 25], "lon": [105, 115]},
        min_duration=1,
    ) as result:
        assert len(result.events) > 0
        assert len(result.events.sel(lat=20.1, lon=110.1)) > 0
        assert result.events.geographic_coords["lat"].dims == ("nlat", "nlon")
        for suffix in ("nc", "zarr"):
            path = result.save(tmp_path / f"curvilinear.{suffix}")
            with mx.open(path) as reopened:
                assert reopened.events.geographic_coords["lat"].shape == (2, 3)
                assert len(reopened.events.sel(lat=20.1, lon=110.1)) > 0


def test_rotated_longitude_internal_seam_can_be_sliced_again():
    from marine_extremes.streaming import slice_region

    lon = np.roll(np.arange(.5, 360., 10.), -2)
    da = xr.DataArray(lon, dims="lon", coords={"lon": lon})
    cropped = slice_region(da, {"lon": [5., 35.]}, time_dim="time")
    np.testing.assert_array_equal(cropped.lon, [10.5, 20.5, 30.5])
    np.testing.assert_array_equal(slice_region(cropped, {"lon": [15., 25.]}, time_dim="time"), [20.5])


def test_ocean_axis_aliases_format_event_locations():
    da = xr.DataArray(np.full((10, 1, 1), 3.), dims=("time", "yt_ocean", "xt_ocean"),
                      coords={"time": pd.date_range("2001", periods=10), "yt_ocean": [-5.], "xt_ocean": [190.]})
    with _detect(da) as result:
        assert result.events.to_entries()["location"].tolist() == ["5°S, 170°W"]


def test_descending_longitude_preserves_positional_thresholds():
    da = xr.DataArray(np.full((6, 3), 5.), dims=("time", "lon"),
                      coords={"time": pd.date_range("2001", periods=6), "lon": [3., 2., 1.]})
    with mx.detect(da, region={"lon": [1, 3]}, baseline=mx.FixedThreshold(np.array([1., 6., 6.]))) as r:
        assert r.events.to_pandas().lon.tolist() == [3.]


@pytest.mark.parametrize("reverse", [False, True])
def test_rotated_longitudes_crossing_seams(reverse):
    lon = np.roll(np.arange(.5, 360., 10.), -2)
    if reverse:
        lon = lon[::-1]
    for lo, hi, expected in [(5., 35., [10.5, 20.5, 30.5]), (350., 15., [350.5, .5, 10.5]),
                             (170., -165., [170.5, 180.5, 190.5])]:
        idx, wrap = geography.cyclic_lon_selection(lon, lo, hi)
        assert wrap
        np.testing.assert_array_equal(lon[idx], expected)


@pytest.mark.parametrize("source", ["numpy", "external", "list", "config"])
def test_numpy_baseline_follows_wrapped_grid(tmp_path, source):
    external = source == "external"
    data = xr.DataArray(np.full((6, 3), 5.), dims=("time", "lon"),
                        coords={"time": pd.date_range("2001", periods=6), "lon": [10, 0, 350]})
    region = {"lon": [345, 15]}
    high = xr.DataArray([1., 6., 6.], dims="lon", coords={"lon": data.lon})
    if external:
        high = high.expand_dims(doy=366, axis=-1)
    seas = high - 1.

    def baseline(h, c):
        return mx.ExternalClimatology(seas=c, thresh_high=h) if external else mx.FixedThreshold(h, climatology=c)

    with mx.detect(data, region=region, baseline=baseline(high, seas)) as reference:
        expected = reference.events.to_pandas()
        assert expected.lon.tolist() == [10]

    def check(result):
        events = result.events.to_pandas()
        assert events.lon.tolist() == [10]
        pd.testing.assert_frame_equal(events, expected, check_exact=True)

    if source == "config":
        data.to_dataset(name="sst").to_netcdf(tmp_path / "data.nc")
        cfg = tmp_path / "region.yaml"
        cfg.write_text(
            f"data: {tmp_path / 'data.nc'}\nvar: sst\nregion: {region}\n"
            f"baseline: {{kind: threshold, threshold_high: {high.values.tolist()}, "
            f"climatology: {seas.values.tolist()}}}\n"
        )
        with mx.run_from_config(cfg) as result:
            check(result)
        return

    raw = (baseline(high.values.tolist(), seas.values.tolist()) if source == "list"
           else baseline(high.values, seas.values))
    with mx.detect(data, region=region, baseline=raw) as result:
        check(result)
    with mx.open_spool(data, region=region, spool_dir=tmp_path) as spool, mx.detect(spool, baseline=raw) as result:
        check(result)


def test_numpy_clim_data_follows_wrapped_grid():
    dates = pd.date_range("2001", periods=12, freq="MS")
    data = xr.DataArray(np.full((12, 3), 5.), dims=("time", "lon"), coords={"time": dates, "lon": [10, 0, 350]})
    base = mx.FixedBaseline(clim_data=np.tile([1., 6., 6.], (12, 1)), clim_time=dates)
    with mx.detect(data, baseline=base, region={"lon": [345, 15]}, freq="monthly", min_duration=1) as result:
        assert result.events.to_pandas().lon.tolist() == [10]
