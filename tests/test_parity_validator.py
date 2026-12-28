"""Independent vp-validator behavior and adversarial diagnostics."""

import json
import math
import shutil
from pathlib import Path

import netCDF4
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import xarray as xr

import marine_extremes as mx
from scientific_oracle import (
    _time_parts,
)
from synthetic_data import _daily_sst


def _make_outputs(tmp_path: Path, da: xr.DataArray, *, event: str = "both", empty: bool = False):
    base = mx.FixedBaseline("2000-01-01", "2002-12-31")
    ref_dir = tmp_path / "ref"
    cand_dir = tmp_path / "cand"
    ref_dir.mkdir()
    cand_dir.mkdir()
    if empty:
        flat = np.full_like(da.values, 20.0)
        da = xr.DataArray(flat, dims=da.dims, coords=da.coords, name="sst")
        base = mx.FixedBaseline("2000-01-01", "2002-12-31")
    paths = {}
    for label, d in (("ref", ref_dir), ("cand", cand_dir)):
        mx.detect(
            da, baseline=base, event=event, return_valid_count=True,
            return_intensity_ts=True, return_daily_category_ts=True,
            out=d / "out.nc",
        )
        mx.detect(da, baseline=base, event=event, out=d / "events.parquet")
        paths[label] = (d / "out.nc", d / "events.parquet")
    return paths

@pytest.fixture(scope="module")
def small_grid_da() -> xr.DataArray:
    times = list(pd.date_range("2000-01-01", "2002-12-31", freq="D"))
    nt = len(times)
    doy = np.array([_time_parts(t)[3] for t in times], dtype=float)
    rng = np.random.default_rng(123)
    arr = 18.0 + 3.5 * np.sin(2 * np.pi * doy / 365.25)[:, None, None] + rng.normal(
        0, 0.4, (nt, 2, 2)
    )
    # high event in pixel (0,0), low event in pixel (1,1)
    arr[400:412, 0, 0] += 5.0
    arr[700:709, 1, 1] -= 5.5
    return xr.DataArray(
        arr,
        dims=("time", "lat", "lon"),
        coords={"time": pd.DatetimeIndex(times), "lat": [10.0, 20.0], "lon": [120.0, 130.0]},
        name="sst",
    )

# From test_v1_m5_oracle_and_validator.py
def test_validator_all_four_evidence_levels_pass(vp, tmp_path, small_grid_da):
    paths = _make_outputs(tmp_path, small_grid_da)
    (ref_nc, ref_pq), (cand_nc, cand_pq) = paths["ref"], paths["cand"]
    for level, src_pair in (
        ("count", (ref_pq, cand_pq)),
        ("spot", (ref_pq, cand_pq)),
        ("event", (ref_pq, cand_pq)),
        ("grid", (ref_nc, cand_nc)),
    ):
        report = vp.verify_parity(src_pair[0], src_pair[1], level=level)
        assert report["passed"], report
        assert report["evidence_level"] == level
        assert report["diff_count"] == 0
        assert report["first_diff"] is None
        assert "error_distribution" in report and "threshold_boundary_diffs" in report
        assert "scanned_rows" in report and "scanned_scope" in report
    # JSON report and summary formatting
    out_json = tmp_path / "report.json"
    report = vp.verify_parity(ref_nc, cand_nc, level="grid", json_path=out_json)
    loaded = json.loads(out_json.read_text())
    assert loaded["passed"] is True and loaded["evidence_level"] == "grid"
    text = vp.format_summary(report)
    assert "PASS" in text and "grid" in text
    # CLI exit code 0 and --json '-'
    rc = vp.main([str(ref_nc), str(cand_nc), "--level", "grid"])
    assert rc == 0

# From test_v1_m5_oracle_and_validator.py
def test_validator_empty_zero_event_parity_and_schema_checks(vp, tmp_path):
    # Build a grid with zero extremes -> 0-row event table
    times = list(pd.date_range("2000-01-01", "2002-12-31", freq="D"))
    nt = len(times)
    arr = np.full((nt, 2, 2), 20.0)
    da = xr.DataArray(arr, dims=("time", "lat", "lon"),
                      coords={"time": times, "lat": [0.0, 1.0], "lon": [10.0, 11.0]}, name="sst")
    # Fixed baseline constant -> std zero; use threshold std with impossible exceedance? constant has threshold 20 so no event strict
    paths = _make_outputs(tmp_path, da, event="high", empty=True)
    (ref_nc, ref_pq), (cand_nc, cand_pq) = paths["ref"], paths["cand"]
    # Confirm truly zero rows
    assert pq.read_table(ref_pq).num_rows == 0
    for level, (a, b) in (("count", (ref_pq, cand_pq)), ("spot", (ref_pq, cand_pq)),
                          ("event", (ref_pq, cand_pq)), ("grid", (ref_nc, cand_nc))):
        report = vp.verify_parity(a, b, level=level)
        assert report["passed"], report
        if level == "event":
            assert report["counts"]["ref_events"] == 0
    # Schema dtype mismatch in empty tables is caught even at count level
    table = pq.read_table(ref_pq)
    cols = []
    for i, f in enumerate(table.schema):
        if f.name == "duration":
            cols.append(pa.array(np.array([], dtype=np.int64), type=pa.int64()))
        else:
            cols.append(table.column(i))
    bad_pq = tmp_path / "bad_empty.parquet"
    pq.write_table(pa.Table.from_arrays(cols, schema=pa.schema([
        (f.name, pa.int64() if f.name == "duration" else f.type) for f in table.schema
    ])), bad_pq)
    report = vp.verify_parity(ref_pq, bad_pq, level="count")
    assert not report["passed"]
    assert report["first_diff"] is not None
    # Empty event grid spatial mismatch still caught at count level
    cand_ds = xr.open_dataset(cand_nc)
    cand_ds2 = cand_ds.assign_coords(lat=[0.0, 2.0])
    bad_nc = tmp_path / "bad_spatial.nc"
    cand_ds2.to_netcdf(bad_nc)
    report = vp.verify_parity(ref_nc, bad_nc, level="count")
    assert not report["passed"]

# From test_v1_m5_oracle_and_validator.py
def test_validator_catches_one_row_and_one_ulp_and_threshold_boundary(vp, tmp_path, small_grid_da):
    paths = _make_outputs(tmp_path, small_grid_da)
    (ref_nc, ref_pq), (_cand_nc, cand_pq) = paths["ref"], paths["cand"]

    # 1-row discrepancy: drop one event row
    table = pq.read_table(cand_pq)
    assert table.num_rows >= 2
    one_less = table.slice(0, table.num_rows - 1)
    mod_pq = tmp_path / "mod.parquet"
    pq.write_table(one_less, mod_pq)
    rep = vp.verify_parity(ref_pq, mod_pq, level="event")
    assert not rep["passed"]
    assert rep["counts"]["cand_events"] == table.num_rows - 1
    assert rep["first_diff"] is not None

    # 1-row value discrepancy
    cols = [table.column(i) for i in range(table.num_columns)]
    names = table.schema.names
    idx_dur = names.index("duration")
    arr = cols[idx_dur].to_numpy(zero_copy_only=False).copy()
    arr[0] += 1
    cols[idx_dur] = pa.array(arr, type=table.schema.field(idx_dur).type)
    val_pq = tmp_path / "valmod.parquet"
    pq.write_table(pa.Table.from_arrays(cols, schema=table.schema), val_pq)
    rep = vp.verify_parity(ref_pq, val_pq, level="event")
    assert not rep["passed"] and rep["diff_count"] >= 1

    # 1-ULP float discrepancy in an event column (int_max): passes with loose tol, fails at 0 tolerance
    idx_col = names.index("int_max")
    farray = cols[idx_col].to_numpy(zero_copy_only=False).copy()
    farray[0] = np.nextafter(farray[0], np.inf)
    cols2 = [table.column(i) for i in range(table.num_columns)]
    cols2[idx_col] = pa.array(farray, type=table.schema.field(idx_col).type)
    ulp_pq = tmp_path / "ulp.parquet"
    pq.write_table(pa.Table.from_arrays(cols2, schema=table.schema), ulp_pq)
    rep_loose = vp.verify_parity(ref_pq, ulp_pq, level="event", atol=1e-9, rtol=1e-9)
    assert rep_loose["passed"]
    rep_tight = vp.verify_parity(ref_pq, ulp_pq, level="event", atol=0.0, rtol=0.0)
    assert not rep_tight["passed"]
    ed = rep_tight["error_distribution"]
    assert ed["max_abs_diff"] > 0
    assert rep_tight["first_diff"]["ref"] != rep_tight["first_diff"]["cand"]

    # 1-ULP grid array discrepancy in NetCDF 'clim' / 'seas' array
    import netCDF4
    ulp_nc = tmp_path / "ulp.nc"
    shutil.copy2(ref_nc, ulp_nc)
    root = netCDF4.Dataset(ulp_nc, "r+")
    var = "clim" if "clim" in root.variables else "seas"
    vals = np.array(root.variables[var][:], dtype=np.float64)
    flat = vals.ravel()
    flat[0] = np.nextafter(flat[0], np.inf)
    root.variables[var][:] = flat.reshape(vals.shape)
    root.close()
    rep_g_loose = vp.verify_parity(ref_nc, ulp_nc, level="grid", atol=1e-9, rtol=1e-9)
    assert rep_g_loose["passed"]
    rep_g_tight = vp.verify_parity(ref_nc, ulp_nc, level="grid", atol=0.0, rtol=0.0)
    assert not rep_g_tight["passed"]
    assert rep_g_tight["error_distribution"]["max_abs_diff"] > 0

# From test_v1_m5_oracle_and_validator.py
def test_validator_catches_csr_and_seam_discrepancies(vp, tmp_path, small_grid_da):
    paths = _make_outputs(tmp_path, small_grid_da)
    from marine_extremes.io.common import _encode_csr_counts

    ref_nc, ref_pq = paths["ref"]
    table = pq.read_table(ref_pq)

    metadata = pq.read_metadata(ref_pq).metadata.copy()
    offsets = mx.EventCatalog.open(ref_pq).grid_offsets.copy()
    offsets[1] -= 1
    metadata[b"marine_extremes_csr"] = _encode_csr_counts(offsets).encode()
    csr_pq = tmp_path / "csr.parquet"
    pq.write_table(table.replace_schema_metadata(metadata), csr_pq)
    intact = tmp_path / "intact.parquet"
    shutil.copyfile(ref_pq, intact)
    for path in (intact, csr_pq):
        shutil.copyfile(ref_nc, path.with_suffix(".nc"))
    rep = vp.verify_parity(intact, csr_pq, level="grid")
    assert rep["counts"]["grid_sections"] > 0
    assert rep["first_diff"]["section"] == "csr_grid_offsets", rep
    assert rep["sections"]["csr_grid_offsets"]["diffs"] == 1

    # Sharded output: 2 shards vs unsharded should pass, then corrupt one shard row -> caught at spot/event
    base = mx.FixedBaseline("2000-01-01", "2002-12-31")
    sh_dir = tmp_path / "shards"
    sh_dir.mkdir()
    for shard in ((0, 2), (1, 2)):
        mx.detect(small_grid_da, baseline=base, event="both", out=sh_dir / "out.parquet", shard=shard)
    shard_files = sorted(sh_dir.glob("out.shard_*.parquet"))
    assert len(shard_files) == 2
    rep_sh = vp.verify_parity(sh_dir / "out.parquet", ref_pq, level="spot")
    assert rep_sh["passed"], rep_sh
    assert rep_sh.get("spot", {}).get("shard_boundaries", 0) >= 1
    # Corrupt one row in the second shard and ensure spot/event catches it
    t1 = pq.read_table(shard_files[1])
    if t1.num_rows > 0:
        idx = t1.schema.names.index("duration")
        a = t1.column(idx).to_numpy(zero_copy_only=False).copy()
        a[0] += 2
        cl = [t1.column(i) for i in range(t1.num_columns)]
        cl[idx] = pa.array(a, type=t1.schema.field(idx).type)
        pq.write_table(pa.Table.from_arrays(cl, schema=t1.schema), shard_files[1])
    rep_bad = vp.verify_parity(sh_dir / "out.parquet", ref_pq, level="event")
    assert not rep_bad["passed"]

# From test_v1_m5_oracle_and_validator.py
def test_validator_single_zarr_and_csv_formats(vp, tmp_path, small_grid_da):
    base = mx.FixedBaseline("2000-01-01", "2002-12-31")
    zref = tmp_path / "zref"
    zcand = tmp_path / "zcand"
    zref.mkdir()
    zcand.mkdir()
    mx.detect(small_grid_da, baseline=base, event="both", return_valid_count=True, out=zref / "out.zarr")
    mx.detect(small_grid_da, baseline=base, event="both", return_valid_count=True, out=zcand / "out.zarr")
    report = vp.verify_parity(zref / "out.zarr", zcand / "out.zarr", level="grid")
    assert report["passed"], report
    # CSV event tables
    cref = tmp_path / "cref.csv"
    ccand = tmp_path / "ccand.csv"
    mx.detect(small_grid_da, baseline=base, event="both", out=cref)
    mx.detect(small_grid_da, baseline=base, event="both", out=ccand)
    report_csv = vp.verify_parity(cref, ccand, level="event")
    assert report_csv["passed"], report_csv

# From test_v1_m5_oracle_and_validator.py
def test_validator_multiaxis_tiles(vp):
    from itertools import islice

    shape = (50, 3600, 7200, 17106)
    tiles = vp._iter_chunk_slices(shape, 1_000_000)
    volumes = [math.prod(s.stop - s.start for s in block) for _, block in islice(tiles, 256)]
    assert 0 < max(volumes) <= 1_000_000
    visits = np.zeros((3, 4, 5, 6), dtype=int)
    for start, block in vp._iter_chunk_slices(visits.shape, 13):
        assert start == tuple(s.start for s in block)
        assert visits[block].size <= 13
        visits[block] += 1
    assert np.all(visits == 1)

# From test_v1_m5_oracle_and_validator.py
def test_validator_reservoir_is_independent_of_chunk_boundaries(vp):
    values = np.repeat([0.0, 1.0], 50_000)
    for data in (values, values[::-1]):
        whole = vp._Diagnostics()
        whole.observe_abs(data)
        split = vp._Diagnostics()
        for chunk in np.split(data, [11, 50_000, 99_999]):
            split.observe_abs(chunk)
        assert split._reservoir == whole._reservoir
        assert split.error_distribution()["p95_abs_diff"] == 1.0

# From test_v1_m5_oracle_and_validator.py
def test_validator_curvilinear_shift_and_time_origin(vp, tmp_path, small_grid_da):
    import netCDF4

    da = small_grid_da.rename(lat="j", lon="i").assign_coords(
        lat=(("j", "i"), [[10., 11.], [20., 21.]]),
        lon=(("j", "i"), [[120., 130.], [121., 131.]]),
    )
    base = mx.FixedBaseline("2000-01-01", "2002-12-31")
    for i in (0, 1):
        mx.detect(da.assign_coords(lat=da.lat + i), baseline=base, out=tmp_path / f"{i}.parquet")
    report = vp.verify_parity(tmp_path / "0.parquet", tmp_path / "1.parquet")
    assert report["first_diff"]["section"] == "geographic_coords", report
    assert report["first_diff"]["column"] == "lat"

    ref, cand = tmp_path / "original.nc", tmp_path / "shifted.nc"
    mx.detect(da, baseline=base, return_intensity_ts=True, out=ref).close()
    shutil.copyfile(ref, cand)
    with netCDF4.Dataset(cand, "r+") as root:
        time = root.variables["time"]
        assert "1970" in time.units
        time.units = time.units.replace("1970", "1971")
    report = vp.verify_parity(ref, cand)
    assert report["first_diff"]["section"] == "grid_coords", report
    assert report["first_diff"]["column"] == "time"

# From test_v1_m5_oracle_and_validator.py
def test_validator_grid_requires_scientific_data(vp, tmp_path, small_grid_da):
    result = mx.detect(small_grid_da, baseline=mx.FixedBaseline("2000-01-01", "2002-12-31"))
    path = result.events.save(tmp_path / "only.zarr")
    report = vp.verify_parity(path, path, level="grid")
    assert not report["passed"]
    assert report["counts"]["grid_sections"] == 0
    assert report["first_diff"]["section"] == "grid_values"
    full = result.save(tmp_path / "full.nc")
    report = vp.verify_parity(full, full, level="grid", grid_chunk_elements=91)
    assert report["passed"], report
    expected = {name: var.size for name, var in result.to_dataset().data_vars.items()}
    assert report["sections"]["grid_values"]["variables"] == expected
    assert report["counts"]["grid_sections"] == len(expected)

# From test_v1_m5_oracle_and_validator.py
def test_validator_protects_inputs_and_stages_report(vp, tmp_path, small_grid_da, monkeypatch):
    path = tmp_path / "original.parquet"
    companion = tmp_path / "different.nc"
    mx.detect(small_grid_da, baseline=mx.FixedBaseline("2000-01-01", "2002-12-31"), out=path, clim_out=companion)
    before = path.read_bytes()
    alias = tmp_path / "alias"
    alias.symlink_to(path)
    hardlink = tmp_path / "hardlink"
    hardlink.hardlink_to(path)
    for target in (path, companion, alias, hardlink):
        with pytest.raises(ValueError, match="overlap|symlink"):
            vp.verify_parity(path, path, json_path=target)
    assert path.read_bytes() == before
    dest = tmp_path / "old.json"
    dest.write_text("old")
    files = set(tmp_path.iterdir())

    def fail_replace(src, dst):
        assert Path(src).parent == dst.parent and json.loads(Path(src).read_text())["passed"]
        raise OSError("replace failed")

    monkeypatch.setattr(vp.os, "replace", fail_replace)
    with pytest.raises(OSError, match="replace failed"):
        vp.verify_parity(path, path, json_path=dest)
    assert dest.read_text() == "old"
    assert set(tmp_path.iterdir()) == files

# From test_v1_m5_oracle_and_validator.py
def test_validator_nonzero_shard_and_complete_seam_pixel(vp, tmp_path):
    values = np.tile([2.] * 6 + [0.] * 4, 600)
    da = xr.DataArray(
        np.broadcast_to(values[:, None], (len(values), 8)), dims=("time", "site"),
        coords={"time": pd.date_range("2000-01-01", periods=len(values)), "site": np.arange(8)},
    )
    base = mx.FixedThreshold(threshold_high=1, climatology=0)
    ref = tmp_path / "ref.parquet"
    stem = tmp_path / "part.parquet"
    mx.detect(da, event="high", baseline=base, out=ref)
    for rank in (0, 1):
        with mx.detect(da, event="high", baseline=base, out=stem, shard=(rank, 2)) as part:
            path = part.out_path
    report = vp.verify_parity(path, path, level="event", chunk_rows=97, max_spot_rows=3)
    assert report["passed"], report
    assert report["scanned_rows"] == 2400
    with pytest.raises(ValueError, match="overlap"):
        vp.verify_parity(stem, ref, json_path=path)
    table = pq.read_table(path)
    metadata = pq.read_metadata(path).metadata
    duration = table["duration"].to_numpy().copy()
    duration[550] += 1
    table = table.set_column(table.schema.get_field_index("duration"), table.schema.field("duration"), pa.array(duration))
    pq.write_table(table.replace_schema_metadata(metadata), path)
    report = vp.verify_parity(ref, stem, level="spot", chunk_rows=97, max_spots=1, max_spot_rows=1)
    assert report["first_diff"]["row"] == 4 * 600 + 550, report
    assert report["first_diff"]["pixel"] == 4
    assert report["spot"]["seam_pixels_checked"] == report["spot"]["sampled_pixels"] == 2
    assert report["spot"]["sampled_rows"] == report["scanned_rows"] == 1204

# From test_v1_m5_oracle_and_validator.py
def test_validator_csv_streams_and_projects_counts(vp, tmp_path, monkeypatch):
    ref, cand = tmp_path / "a.csv", tmp_path / "b.csv"
    data = pd.DataFrame({"pixel_idx": np.zeros(37, dtype=int), "event_type": ["high"] * 37, "duration": [5] * 37})
    data.to_csv(ref, index=False)
    data.loc[35, "duration"] = 7
    data.to_csv(cand, index=False)
    monkeypatch.setattr(pd, "read_csv", lambda *a, **kw: pytest.fail("eager CSV read"))
    cat = vp._CsvCatalog(ref, 7)
    assert [len(t) for t in cat.iter_chunks(7)] == [7] * 5 + [2]
    def projected(chunk_rows, columns):
        assert columns == ["event_type"]
        return vp._CsvCatalog.iter_chunks(cat, chunk_rows, columns)

    monkeypatch.setattr(cat, "iter_chunks", projected)
    assert vp._event_type_breakdown(cat, 7) == {"high": 37}
    report = vp.verify_parity(ref, cand, level="event", chunk_rows=7)
    assert report["first_diff"]["row"] == 35, report

# From test_v1_m5_oracle_and_validator.py
def test_validator_auxiliary_grid_coordinate_metadata(vp):
    ref = xr.Dataset(coords={"lat": (("j", "i"), [[1., 2.], [3., 4.]], {"standard_name": "latitude",
                                                                        "units": "degrees_north"})})
    for lat in (ref.lat.transpose(), ref.lat.assign_attrs(units="radians"),
                ref.lat.assign_attrs(standard_name="longitude"), ref.lat.copy(data=ref.lat.values + 1)):
        diag = vp._Diagnostics()
        vp._compare_grid_metadata(ref, xr.Dataset(coords={"lat": lat}), diag, 2)
        assert diag.first_diff["section"] == "grid_coords"
        assert diag.first_diff["column"] == "lat"

# From test_v1_r1_io_sharding_fixes.py
def test_csr_parity_counts_mismatches_in_bounded_blocks(vp, monkeypatch):
    _compare_csr, _Diagnostics = vp._compare_csr, vp._Diagnostics

    class Catalog:
        grid_offsets = np.zeros(2_000_003, dtype=np.int64)

        def __len__(self):
            return 0

    a, b = Catalog(), Catalog()
    b.grid_offsets = a.grid_offsets.copy()
    b.grid_offsets[1_000_001:-1] = 1
    count = np.count_nonzero
    lengths = []

    def bounded(block):
        lengths.append(block.size)
        return count(block)

    diag = _Diagnostics()
    monkeypatch.setattr(np, "count_nonzero", bounded)
    _compare_csr(a, b, diag)
    assert lengths == [1_000_000, 1_000_000, 3]
    assert diag.first_diff["index"] == 1_000_001 and diag.diff_count == 1_000_001

# From test_v1_r2_io_sharding_parity_fixes.py
@pytest.mark.parametrize("tol", [math.nan, math.inf, -1.0, -math.inf])
def test_verify_parity_rejects_bad_tolerance(vp, tol):
    for name in ("atol", "rtol"):
        with pytest.raises(ValueError, match=f"{name} must be finite and non-negative"):
            vp.verify_parity("a", "b", **{name: tol})

# From test_v1_r2_io_sharding_parity_fixes.py
@pytest.mark.parametrize("flag", ["--atol", "--rtol"])
def test_verify_parity_cli_rejects_bad_tolerance(vp, flag):
    assert vp.main(["a.nc", "b.nc", flag, "nan"]) == 2

def _write_packed_coord(path, add_offset, payload=(1, 2, 3)):
    with netCDF4.Dataset(path, "w") as nc:
        nc.createDimension("lon", len(payload))
        var = nc.createVariable("lon", "i2", ("lon",))
        var.scale_factor, var.add_offset = np.float32(0.5), np.float32(add_offset)
        var[:] = np.asarray(payload, dtype=np.int16)

# From test_v1_r2_io_sharding_parity_fixes.py
def test_verify_parity_compares_packed_coords(vp, tmp_path):
    a, b, c = (tmp_path / f"{name}.nc" for name in "abc")
    _write_packed_coord(a, 0.0)
    _write_packed_coord(b, 5.0)  # identical int16 payload, different add_offset
    _write_packed_coord(c, 0.0, payload=(1, 2, 4))  # identical packing, one raw value differs
    coords = [xr.open_dataset(p, mask_and_scale=False).coords for p in (a, b, c)]

    diag = vp._Diagnostics()
    vp._compare_coords(coords[0], coords[1], diag, "grid_coords", 1024)
    assert diag.first_diff["column"] == "lon:decoding"

    diag = vp._Diagnostics()
    vp._compare_coords(coords[0], coords[2], diag, "grid_coords", 1024)
    assert diag.diff_count == 1 and diag.first_diff["index"] == 2

# From test_v1_r2_io_sharding_parity_fixes.py
def test_verify_parity_integer_coords_compare_exactly(vp):
    big = 2**53
    diag = vp._Diagnostics()
    vp._compare_spatial_coords({"station": np.array([big, big + 1], dtype=np.int64)},
                                   {"station": np.array([big, big], dtype=np.int64)}, diag)
    assert diag.diff_count == 1
    assert (diag.first_diff["index"], diag.first_diff["ref"], diag.first_diff["cand"]) == (1, big + 1, big)

# From test_v1_rc3_audit_fixes.py
def test_f06_verify_parity_catches_packed_offset_and_scale_mismatch(vp, tmp_path: Path) -> None:
    da = _daily_sst()
    base = mx.FixedBaseline("2000", "2002")
    ref_nc = tmp_path / "ref.nc"
    cand_nc = tmp_path / "cand.nc"
    mx.detect(da, baseline=base, out=ref_nc, return_clim=True).close()
    shutil.copy2(ref_nc, cand_nc)

    # Replace `clim` in both files with identical int16 raw codes but different add_offset.
    codes = np.arange(4 * 2 * 366, dtype=np.int16).reshape(4, 2, 366)
    for path, offset in ((ref_nc, 0.0), (cand_nc, 5.0)):
        with netCDF4.Dataset(str(path), "r+") as nc:
            nc.variables["clim"][:] = 0.0  # keep dimensions intact
        # Rewrite a clean NetCDF pair carrying packed int16 `clim`.
        packed_path = path.with_name(f"packed_{path.name}")
        with netCDF4.Dataset(str(path), "r") as src, netCDF4.Dataset(str(packed_path), "w") as dst:
            for k in src.ncattrs():
                dst.setncattr(k, src.getncattr(k))
            for dname, dim in src.dimensions.items():
                dst.createDimension(dname, len(dim))
            for vname, var in src.variables.items():
                if vname == "clim":
                    v = dst.createVariable("clim", "i2", var.dimensions)
                    v.setncattr("scale_factor", 0.01)
                    v.setncattr("add_offset", offset)
                    v.set_auto_maskandscale(False)
                    v[:] = codes
                else:
                    v = dst.createVariable(vname, var.datatype, var.dimensions)
                    for ak in var.ncattrs():
                        if ak != "_FillValue":
                            v.setncattr(ak, var.getncattr(ak))
                    v.set_auto_maskandscale(False)
                    v[:] = var[:]
            if "events" in src.groups:
                eg_src = src.groups["events"]
                eg_dst = dst.createGroup("events")
                for k in eg_src.ncattrs():
                    eg_dst.setncattr(k, eg_src.getncattr(k))
                for dname, dim in eg_src.dimensions.items():
                    eg_dst.createDimension(dname, len(dim))
                for vname, var in eg_src.variables.items():
                    v = eg_dst.createVariable(vname, var.datatype, var.dimensions)
                    for ak in var.ncattrs():
                        if ak != "_FillValue":
                            v.setncattr(ak, var.getncattr(ak))
                    v.set_auto_maskandscale(False)
                    v[:] = var[:]

    rep_diff = vp.verify_parity(tmp_path / "packed_ref.nc", tmp_path / "packed_cand.nc", level="grid")
    assert not rep_diff["passed"]
    assert rep_diff["sections"]["grid_schema"]["diffs"] > 0
    assert rep_diff["sections"]["grid_values"]["diffs"] > 0

    rep_same = vp.verify_parity(tmp_path / "packed_ref.nc", tmp_path / "packed_ref.nc", level="grid")
    assert rep_same["passed"]

# From test_v1_rc3_audit_fixes.py
def test_f10_csv_catalog_bounded_sorted_runs_and_order_check(vp, tmp_path: Path) -> None:
    da = _daily_sst()
    csv_path = tmp_path / "events.csv"
    r = mx.detect(da, baseline=mx.FixedBaseline("2000", "2002"), out=csv_path)
    expected_offsets = np.asarray(r.events.grid_offsets, dtype=np.int64)
    r.close()

    cat = vp._CsvCatalog(csv_path, chunk_rows=2)
    assert np.array_equal(cat.grid_offsets, expected_offsets)

    # Corrupt ordering by reversing rows: must raise ValueError.
    lines = csv_path.read_text(encoding="utf-8").splitlines()
    assert len(lines) > 3
    bad_csv = tmp_path / "unsorted.csv"
    bad_csv.write_text("\n".join([lines[0], *reversed(lines[1:])]) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="sorted"):
        vp._CsvCatalog(bad_csv, chunk_rows=2)

# From test_v1_rc3_audit_fixes.py
def test_f11_verify_parity_supports_completed_zarr_region_store(vp, tmp_path: Path) -> None:
    da = _daily_sst()
    base = mx.FixedBaseline("2000", "2002")
    ref_zarr = tmp_path / "ref.zarr"
    store = tmp_path / "region.zarr"

    mx.detect(da, baseline=base, out=ref_zarr, return_clim=True).close()
    mx.init_zarr_output(da, store, shard_count=2, baseline=base, return_clim=True)
    for idx in range(2):
        mx.detect(da, baseline=base, shard=f"{idx}/2", out=store, zarr_region=True, return_clim=True).close()

    rep_self = vp.verify_parity(store, store, level="grid")
    assert rep_self["passed"], rep_self
    rep_vs_ref = vp.verify_parity(ref_zarr, store, level="grid")
    assert rep_vs_ref["passed"], rep_vs_ref


@pytest.fixture(scope="module")
def vp(request):
    """Load the independent validator from pytest's root without sys.path edits."""
    import importlib.util
    import sys

    path = request.config.rootpath / "benchmarks" / "verify_parity.py"
    spec = importlib.util.spec_from_file_location("verify_parity_domain_tests", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # dataclasses resolve their module through sys.modules
    spec.loader.exec_module(module)
    return module
