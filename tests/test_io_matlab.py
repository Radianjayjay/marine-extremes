"""Tests for MATLAB v7.3 HDF5 and detectc cell layouts (plus MATLAB R2025b checks when installed)."""

from __future__ import annotations

import subprocess
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import xarray as xr

import marine_extremes as mx
from marine_extremes import DetrendedBaseline, FixedBaseline
from synthetic_data import make_grid_da
from synthetic_data import make_grid_da as _make_grid_da

MATLAB_BIN = Path("/usr/local/MATLAB/R2025b/bin/matlab")


def _make_io_grid(
    *,
    n_years: int = 8,
    lat: int = 4,
    lon: int = 5,
    noon_timestamps: bool = False,
    seed: int = 123,
) -> xr.DataArray:
    rng = np.random.default_rng(seed)
    start = "2010-01-01 12:00:00" if noon_timestamps else "2010-01-01"
    end = f"{2010 + n_years - 1}-12-31 12:00:00" if noon_timestamps else f"{2010 + n_years - 1}-12-31"
    times = pd.date_range(start, end, freq="D")
    n_t = len(times)
    doy = times.dayofyear.to_numpy()
    seasonal = 16.0 + 4.5 * np.sin(2.0 * np.pi * (doy - 30) / 365.25)

    data = np.empty((n_t, lat, lon), dtype=np.float64)
    for i in range(lat):
        for j in range(lon):
            if i == 0:
                # Entire first lat row is land (exercises pure-land tile branch)
                data[:, i, j] = np.nan
            else:
                noise = rng.normal(0.0, 0.7, size=n_t)
                series = seasonal + 0.5 * i - 0.3 * j + noise
                series[120:132] += 4.2
                series[450:462] -= 4.0
                series[900:910] += 3.8
                data[:, i, j] = series

    return xr.DataArray(
        data,
        dims=("time", "lat", "lon"),
        coords={
            "time": times,
            "lat": np.linspace(-44.0, -41.0, lat),
            "lon": np.linspace(145.0, 149.0, lon),
        },
        name="sst",
        attrs={"units": "degC"},
    )



def test_detectc_writes_v73_hdf5_and_reopens(tmp_path: Path):
    import h5py

    da = _make_io_grid(n_years=3, lat=2, lon=2)
    out = tmp_path / "big_detectc.mat"
    res = mx.detect(da, baseline=("2010-01-01", "2011-12-31"), out=out, mat_layout="detectc")
    assert out.read_bytes()[:10] == b"MATLAB 7.3"
    with h5py.File(out, "r") as fh:
        assert bytes(fh["MHW"].attrs["MATLAB_class"]) == b"cell"
        assert "#refs#" in fh
    with mx.open(out) as reopened:
        assert len(reopened.events) == len(res.events)
    res.close()


def test_legacy_v5_file_rejected_with_clear_error(tmp_path: Path):
    p = tmp_path / "legacy.mat"
    p.write_bytes(b"MATLAB 5.0 MAT-file, Platform: GLNXA64" + b"\x00" * 90)
    with pytest.raises(ValueError, match="legacy MATLAB v5"):
        mx.open(p)


def test_detectc_reads_matlab_typed_empty_values(tmp_path: Path):
    """MATLAB stores `x=[]` as class double + MATLAB_empty=1 + uint64 dims payload, not canonical empty."""
    import h5py

    from marine_extremes.io import matlab as io

    da = _make_io_grid(n_years=3, lat=2, lon=2)
    out = tmp_path / "typed_empty.mat"
    res = mx.detect(da, baseline=("2010-01-01", "2011-12-31"), out=out, mat_layout="detectc")
    n_events = len(res.events)
    res.close()
    with h5py.File(out, "a") as fh:
        refs = fh["MHW"][...]
        grp = fh["#refs#"]
        empty = grp.create_dataset("typed_empty_elem", data=np.array([0, 0], dtype=np.uint64))
        empty.attrs["MATLAB_class"] = np.bytes_(b"double")
        empty.attrs["MATLAB_empty"] = np.uint8(1)
        populated = next(i for i, ref in enumerate(refs.flat) if fh[ref].attrs.get("MATLAB_class") != b"canonical empty")
        removed_rows = int(fh[refs.flat[populated]].shape[-1])
        refs.flat[populated] = empty.ref
        fh["MHW"][...] = refs
        # Keep persisted CSR grid_offsets consistent with the emptied MATLAB cell.
        flat_pix = int(np.ravel_multi_index(np.unravel_index(populated, refs.shape)[::-1], refs.shape[::-1]))
        raw_off = np.asarray(fh["grid_offsets"][...])
        off_1d = raw_off.reshape(-1).copy()
        off_1d[flat_pix + 1 :] -= removed_rows
        fh["grid_offsets"][...] = off_1d.reshape(raw_off.shape)
    with h5py.File(out, "r") as fh:
        assert io._read_mat_v73_cell(fh, "MHW").flat[0].dtype == np.float64
        assert io._read_mat_v73_cell(fh, "MHW").flat[0].size == 0
    with mx.open(out) as reopened:
        assert reopened.events.to_pandas().shape[0] < n_events

    empty_grid_file = tmp_path / "typed_empty_grid.mat"
    with h5py.File(empty_grid_file, "w", userblock_size=512) as fh:
        ds = fh.create_dataset("mclim", data=np.array([3, 4, 0], dtype=np.uint64))
        ds.attrs["MATLAB_class"] = np.bytes_(b"double")
        ds.attrs["MATLAB_empty"] = np.uint8(1)
    io._write_mat_v73_header(empty_grid_file)
    with h5py.File(empty_grid_file, "r") as fh:
        arr = io._read_mat_v73_array(fh, "mclim")
        assert arr.dtype == np.float64
        assert arr.shape == (3, 4, 0)


def test_detectc_corrupt_meta_closes_file_handle(tmp_path: Path):
    import h5py

    from marine_extremes.io import matlab as io

    p = tmp_path / "corrupt.mat"
    with h5py.File(p, "w", userblock_size=512) as fh:
        io._write_mat_v73_char(fh, "marine_extremes_meta_json", "{not json")
        fh["MHW"] = np.array([0], dtype=np.uint64)
    io._write_mat_v73_header(p)
    retained = []
    for _ in range(5):
        try:
            mx.open(p)
        except ValueError as exc:
            retained.append(exc)
    assert len(retained) == 5
    fh = h5py.File(p, "a")
    fh.close()


def test_mat_v73_char_empty_and_astral_roundtrip(tmp_path: Path):
    import h5py

    from marine_extremes.io import matlab as io

    p = tmp_path / "chars.mat"
    with h5py.File(p, "w", userblock_size=512) as fh:
        io._write_mat_v73_char(fh, "empty", "")
        io._write_mat_v73_char(fh, "astral", "wave 🌊 ok")
    io._write_mat_v73_header(p)
    with h5py.File(p, "r") as fh:
        assert io._decode_mat_v73_char(fh["empty"]) == ""
        assert io._decode_mat_v73_char(fh["astral"]) == "wave 🌊 ok"
        assert fh["empty"].dtype == np.uint64


@pytest.mark.skipif(not MATLAB_BIN.exists(), reason="Local MATLAB R2025b not installed")
def test_matlab_r2025b_loads_single_file_mat_and_nc(tmp_path: Path) -> None:
    """Verify real MATLAB R2025b loads every single-file .mat (v7.3 struct & detectc cell) AND .nc output."""
    da = _make_io_grid(n_years=7, lat=4, lon=5)
    base = DetrendedBaseline(method="linear", start="2010-01-01", end="2014-12-31")
    mem = mx.detect(da, event="both", baseline=base, return_event_category_ts=True)

    f_v73 = tmp_path / "single_v73.mat"
    mx.detect(da, event="both", baseline=base, return_event_category_ts=True, out=f_v73, mat_layout="v73", memory_limit="2MB")

    f_det = tmp_path / "single_detectc.mat"
    mx.detect(da, event="both", baseline=base, return_event_category_ts=True, out=f_det, mat_layout="detectc", memory_limit="2MB")

    f_nc = tmp_path / "single.nc"
    mx.detect(da, event="both", baseline=base, return_event_category_ts=True, out=f_nc, memory_limit="2MB")

    f_cat_v73 = mem.events.to_mat(tmp_path / "cat_v73.mat", layout="v73")

    da_zero = xr.full_like(da, 18.0)
    f_zero_v73 = tmp_path / "zero_v73.mat"
    mx.detect(da_zero, event="high", baseline=FixedBaseline("2010-01-01", "2014-12-31"), out=f_zero_v73, mat_layout="v73")
    f_zero_det = tmp_path / "zero_det.mat"
    mx.detect(da_zero, event="high", baseline=FixedBaseline("2010-01-01", "2014-12-31"), out=f_zero_det, mat_layout="detectc")

    da4 = xr.concat([da, da - 1.5], dim=xr.DataArray([5.0, 50.0], dims=["depth"], name="depth")).transpose(
        "time", "depth", "lat", "lon"
    )
    r4 = mx.detect(da4, event="high", baseline=FixedBaseline("2010-01-01", "2014-12-31"))
    f4_v73 = r4.to_mat(tmp_path / "d4_v73.mat", layout="v73")
    f4_det = r4.to_mat(tmp_path / "d4_det.mat", layout="detectc")

    n_ev = len(mem.events)
    n_t = da.sizes["time"]
    probe_clim = float(mem.clim.values[2, 3, 100])
    probe_int = float(mem.intensity_ts.values[2, 3, 125])
    probe_cat = int(mem.daily_category_ts.values[2, 3, 125])
    probe_slope = float(mem.trend["slope_per_step"].values[2, 3])
    cell_df = mem.events.isel(lat=2, lon=3)
    cell_n = len(cell_df)
    cell_first_dur = int(cell_df["duration"].iloc[0])
    cell_first_imax = float(cell_df["int_max"].iloc[0])
    first_global_imax = float(mem.events.to_pandas()["int_max"].iloc[0])

    script = tmp_path / "verify_single_files.m"
    script.write_text(
        f"""
try
    % 1. Single-file v7.3 .mat (grids + events struct + matfile partial read)
    s = load('{f_v73}');
    assert(isequal(size(s.clim), [4, 5, 366]), 'v73 clim shape mismatch');
    assert(isequal(size(s.intensity_ts), [4, 5, {n_t}]), 'v73 intensity_ts shape mismatch');
    assert(isa(s.daily_category_ts, 'int8'), 'v73 daily_category_ts must be int8');
    assert(all(s.daily_category_ts(1, :, :) == int8(-128), 'all'), 'v73 land row must be -128');
    assert(abs(s.clim(3, 4, 101) - {probe_clim:.15g}) < 1e-12, 'v73 clim probe mismatch');
    assert(abs(s.intensity_ts(3, 4, 126) - {probe_int:.15g}) < 1e-12, 'v73 intensity probe mismatch');
    assert(s.daily_category_ts(3, 4, 126) == int8({probe_cat}), 'v73 cat probe mismatch');
    assert(abs(s.trend_slope_per_step(3, 4) - {probe_slope:.15g}) < 1e-12, 'v73 trend mismatch');
    assert(isstruct(s.events), 'v73 events must be struct');
    assert(isequal(size(s.events.int_max), [{n_ev}, 1]), 'v73 events.int_max Nx1 mismatch');
    assert(isa(s.events.duration, 'int32') && isa(s.events.event_type, 'int8'));
    assert(islogical(s.events.truncated_start));
    assert(abs(s.events.int_max(1) - {first_global_imax:.15g}) < 1e-12);
    assert(isequal(size(s.grid_offsets), [21, 1]));

    mf = matfile('{f_v73}');
    assert(abs(mf.clim(3, 4, 101) - {probe_clim:.15g}) < 1e-12, 'matfile partial read mismatch');

    % 2. Single-file v7.3 detectc .mat (MHW cell + mclim/m90/mhw_ts/category_ts/trend)
    d = load('{f_det}');
    assert(iscell(d.MHW) && isequal(size(d.MHW), [4, 5]), 'detectc MHW shape mismatch');
    assert(isempty(d.MHW{{1, 1}}), 'detectc land cell must be empty');
    blk = d.MHW{{3, 4}};
    assert(size(blk, 1) == {cell_n} && blk(1, 3) == {cell_first_dur});
    assert(abs(blk(1, 4) - {cell_first_imax:.15g}) < 1e-12);
    assert(isequal(size(d.mclim), [4, 5, 366]));
    assert(abs(d.mclim(3, 4, 101) - {probe_clim:.15g}) < 1e-12);
    assert(isfield(d, 'mhw_ts') && isfield(d, 'category_ts') && isfield(d, 'trend_slope_per_step'));

    % 3. Single-file NetCDF4 .nc via MATLAB native ncread() (root grids + /events subgroup!)
    nc_clim = ncread('{f_nc}', '/clim');
    assert(isequal(size(nc_clim), [366, 5, 4]), 'nc clim Fortran-order shape mismatch');
    assert(abs(nc_clim(101, 4, 3) - {probe_clim:.15g}) < 1e-12, 'nc clim probe mismatch');
    nc_imax = ncread('{f_nc}', '/events/int_max');
    assert(numel(nc_imax) == {n_ev} && abs(nc_imax(1) - {first_global_imax:.15g}) < 1e-12);

    % 4. EventCatalog standalone v7.3 .mat
    ct = load('{f_cat_v73}');
    assert(isstruct(ct.events) && isequal(size(ct.events.int_max), [{n_ev}, 1]));

    % 5. Zero-event v7.3 struct and detectc cell files
    zv = load('{f_zero_v73}');
    assert(isstruct(zv.events) && isempty(zv.events.int_max) && isa(zv.events.int_max, 'double'));
    assert(isempty(zv.events.truncated_start) && islogical(zv.events.truncated_start));
    zd = load('{f_zero_det}');
    assert(iscell(zd.MHW) && isempty(zd.MHW{{2, 2}}));

    % 6. 4D single files
    d4v = load('{f4_v73}');
    assert(isequal(size(d4v.clim), [2, 4, 5, 366]));
    d4d = load('{f4_det}');
    assert(iscell(d4d.MHW) && isequal(size(d4d.MHW), [2, 4, 5]));

    disp('MATLAB_SINGLE_FILE_VERIFY_OK');
catch ME
    disp(getReport(ME));
    exit(1);
end
""",
        encoding="utf-8",
    )

    proc = subprocess.run(
        [str(MATLAB_BIN), "-batch", f"run('{script}')"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"MATLAB verification failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert "MATLAB_SINGLE_FILE_VERIFY_OK" in proc.stdout


def test_b8_zero_events_string_coords_and_detectc_to_feather(tmp_path: Path):
    dates = pd.date_range("2000-01-01", "2001-12-31", freq="D")
    da_str = xr.DataArray(
        np.full((dates.size, 2), 20.0),
        dims=("time", "station"),
        coords={"time": dates, "station": np.array(["A", "B"], dtype=object)},
    )
    for ext in (".nc", ".zarr", ".npz", ".parquet", ".feather", ".csv"):
        p = tmp_path / f"zero_str{ext}"
        with mx.detect(da_str, baseline=mx.FixedThreshold(threshold_high=25.0, climatology=20.0), out=p) as r:
            assert len(r.events) == 0

    mat_p = tmp_path / "zero_str.mat"
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with mx.detect(da_str, baseline=mx.FixedThreshold(threshold_high=25.0, climatology=20.0), out=mat_p) as r:
            assert len(r.events) == 0
    assert any("skips string column" in str(w.message) for w in caught)

    # detectc -> reopen -> save to .feather -> reopen must keep non-zero offsets & events
    da = _make_grid_da()
    dc_p = tmp_path / "dc.mat"
    fth_p = tmp_path / "dc_conv.feather"
    r0 = mx.detect(da, baseline=("2000-01-01", "2002-12-31"), out=dc_p, mat_layout="detectc")
    n0 = len(r0.events)
    assert n0 > 0
    r0.save(fth_p)
    r_fth = mx.open(fth_p)
    assert len(r_fth.events) == n0
    assert int(r_fth.events.grid_offsets[-1]) == n0
    with pytest.raises(KeyError, match="detectc"):
        r0.events.filter(exclude_truncated=True)


def test_r2_mat_v73_lazy_grids_and_to_dataset_to_netcdf(tmp_path: Path):
    from xarray.core import indexing

    da = _make_grid_da()
    mat_p = tmp_path / "lazy_v73.mat"
    with mx.detect(da, baseline=("2000-01-01", "2002-12-31"), out=mat_p) as r:
        assert isinstance(r.intensity_ts.variable._data, indexing.LazilyIndexedArray)
        # Negative-step slicing works cleanly on lazy BackendArray
        np.testing.assert_allclose(r.clim[::-1, :, :].values, r.clim.values[::-1, :, :], equal_nan=True)
        # B5: to_dataset().to_netcdf() works with default lower_bound=None
        ds_nc = tmp_path / "from_to_dataset.nc"
        r.to_dataset().to_netcdf(ds_nc)
        with xr.open_dataset(ds_nc) as check_ds:
            assert "clim" in check_ds

OPTIONS = dict(
    baseline=mx.FixedThreshold(0), return_clim=False, return_intensity_ts=True, return_daily_category_ts=False
)

@pytest.fixture
def grid():
    return make_grid_da(shape=(4, 3)).isel(time=slice(12)).assign_coords(lat=np.arange(4))

# From test_v1_r1_io_sharding_fixes.py
def test_mat_reserved_spatial_names(tmp_path, grid):
    path = tmp_path / "reserved.mat"
    mx.detect(grid.rename(lat="events", lon="grid_offsets"), out=path, **OPTIONS).close()
    for eager in (True, False):
        with mx.open(path, events_in_memory=eager) as result:
            assert result.events.to_arrow()["coord_events"].to_pylist() == np.repeat(grid.lat.values, 3).tolist()
            np.testing.assert_array_equal(result.events.grid_offsets, np.arange(13))
