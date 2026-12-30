from __future__ import annotations

from pathlib import Path

import netCDF4
import numpy as np
import pandas as pd
import pytest
import xarray as xr
import zarr

import marine_extremes as mx
from marine_extremes.sharding import (
    merge,
    merge_formats,
    merge_shards,
)
from tests.support.shards import OPTIONS, _make_test_grid
from tests.support.synthetic import make_grid_da


def test_merge_shards_validation_errors(tmp_path: Path) -> None:
    da = _make_test_grid(n_lat=8, n_lon=4, seed=808)
    base_a = mx.FixedBaseline("2000-01-01", "2003-12-31")
    base_b = mx.FixedBaseline("2001-01-01", "2004-12-31")

    pq_a = tmp_path / "a.parquet"
    pq_b = tmp_path / "b.parquet"
    shards_a = []
    for i in range(4):
        with mx.detect(da, event="high", baseline=base_a, out=pq_a, shard=f"{i}/4") as r:
            shards_a.append(r.out_path)
    with mx.detect(da, event="high", baseline=base_b, out=pq_b, shard="3/4") as r_bad:
        shard_bad_hash = r_bad.out_path

    with pytest.raises(ValueError, match="Missing shard"):
        mx.open_shards(shards_a[:3])
    with pytest.raises(ValueError, match="Duplicate shard"):
        mx.open_shards([*shards_a, shards_a[0]])
    with pytest.raises(ValueError, match="config hash mismatch"):
        mx.open_shards([*shards_a[:3], shard_bad_hash])

    # 1. Missing shard
    with pytest.raises(ValueError, match="Missing shard"):
        merge_shards(shards_a[:3], tmp_path / "m_missing.parquet")

    # 2. Duplicate shard
    with pytest.raises(ValueError, match="Duplicate shard"):
        merge_shards([shards_a[0], shards_a[0], shards_a[1], shards_a[2]], tmp_path / "m_dup.parquet")

    # 3. Mismatched baseline / config hash
    with pytest.raises(ValueError, match="config hash mismatch"):
        merge_shards([shards_a[0], shards_a[1], shards_a[2], shard_bad_hash], tmp_path / "m_hash.parquet")


def test_merge_shards_overlap_format_string_nc_events_only_zarr_and_csv_entries(tmp_path: Path) -> None:
    da = _make_test_grid(n_lat=6, n_lon=4, seed=1003)
    base = mx.FixedBaseline("2000-01-01", "2003-12-31")

    # 1. Upfront overlap/format guards in merge_shards never overwrite out or delete shards
    pq_out = tmp_path / "guard.parquet"
    clim_out = tmp_path / "guard_clim.nc"
    shards = []
    for i in range(2):
        with mx.detect(da, event="high", baseline=base, out=pq_out, clim_out=clim_out, shard=f"{i}/2") as r:
            shards.append(r.out_path)

    with pytest.raises(ValueError, match="does not match shard format"):
        merge_shards(shards, tmp_path / "wrong_ext.nc")
    with pytest.raises(ValueError, match="must not overlap out"):
        merge_shards(shards, tmp_path / "same.parquet", clim_out=tmp_path / "same.parquet", delete_shards=True)
    assert all(p.exists() for p in shards)
    assert not (tmp_path / "same.parquet").exists()

    # 2. String spatial coords in NetCDF shard merge
    da_str = xr.DataArray(
        da.values[:, :4, 0],
        dims=("time", "station"),
        coords={"time": da.coords["time"].values, "station": ["S1", "Station_Two", "S3", "Station_Four"]},
        name="sst",
    )
    with mx.detect(da_str, event="both", baseline=base) as ref_str:
        ref_str_df = ref_str.events.to_pandas()
    nc_str_base = tmp_path / "str_nc.nc"
    for i in range(2):
        with mx.detect(da_str, event="both", baseline=base, out=nc_str_base, shard=f"{i}/2"):
            pass
    merged_str_nc = merge_shards(str(tmp_path / "str_nc.shard_*_of_0002.nc"), tmp_path / "str_nc_merged.nc")
    with mx.open(merged_str_nc) as got_str:
        pd.testing.assert_frame_equal(got_str.events.to_pandas(), ref_str_df, check_exact=True)

    # 3. Events-only Zarr shard merge + 1D DetrendedBaseline 0D trend Zarr shard merge
    z_ev_base = tmp_path / "ev_only.zarr"
    with mx.detect(da, event="high", baseline=base, return_clim=False, return_intensity_ts=False, return_daily_category_ts=False) as ref_evz:
        ref_evz_df = ref_evz.events.to_pandas()
    for i in range(2):
        with mx.detect(
            da, event="high", baseline=base, return_clim=False, return_intensity_ts=False, return_daily_category_ts=False,
            out=z_ev_base, shard=f"{i}/2",
        ):
            pass
    merged_evz = merge_shards(str(tmp_path / "ev_only.shard_*_of_0002.zarr"), tmp_path / "ev_only_merged.zarr")
    with mx.open(merged_evz) as got_evz:
        pd.testing.assert_frame_equal(got_evz.events.to_pandas(), ref_evz_df, check_exact=True)

    da_1d = da.isel(lat=1, lon=0)
    det_base = mx.DetrendedBaseline("linear", start="2000-01-01", end="2003-12-31")
    with mx.detect(da_1d, event="high", baseline=det_base) as ref_1d:
        ref_slope = float(ref_1d.trend["slope_per_step"].values)
    with mx.detect(da_1d, event="high", baseline=det_base, out=tmp_path / "det1d_s.zarr", shard="0/1"):
        pass
    merged_1d = merge_shards(str(tmp_path / "det1d_s.shard_*_of_0001.zarr"), tmp_path / "det1d_merged.zarr")
    with mx.open(merged_1d) as got_1d:
        assert got_1d.trend is not None and "slope_per_step" in got_1d.trend
        assert float(got_1d.trend["slope_per_step"].values) == ref_slope

    # 4. csv_entries sharded merge preserves chronological parity + rejects clim_out
    ref_ce = tmp_path / "ref_entries.csv"
    with mx.detect(da, event="both", baseline=base, out=ref_ce, out_format="csv_entries"):
        pass
    ce_base = tmp_path / "sh_entries.csv"
    ce_shards = []
    for i in range(2):
        with mx.detect(da, event="both", baseline=base, out=ce_base, out_format="csv_entries", shard=f"{i}/2") as r_ce:
            ce_shards.append(r_ce.out_path)
    with pytest.raises(ValueError, match="not supported for CSV"):
        merge_shards(ce_shards, tmp_path / "ce_bad.csv", clim_out=tmp_path / "ce_clim.nc")
    merged_ce = merge_shards(ce_shards, tmp_path / "merged_entries.csv")
    assert merged_ce.read_bytes() == ref_ce.read_bytes()


def test_merge_shards_shard0_empty_and_all_zero_events_across_formats(tmp_path: Path) -> None:
    """Shard-0 empty (all-NaN) and all-zero-event merges preserve exact parity across all formats."""
    base = mx.FixedBaseline("2000-01-01", "2003-12-31")
    da_s0_empty = _make_test_grid(n_lat=6, n_lon=4, seed=1101).copy()
    da_s0_empty.values[:, :3, :] = np.nan  # Shard 0 of 2 has 0 events; shard 1 has events
    da_all_empty = xr.full_like(da_s0_empty, np.nan)

    for label, da in (("s0_empty", da_s0_empty), ("all_empty", da_all_empty)):
        with mx.detect(da, event="both", baseline=base) as ref:
            ref_df = ref.events.to_pandas()
            ref_clim = ref.clim.values.copy()

        for ext, out_fmt in (
            ("parquet", None),
            ("nc", None),
            ("feather", None),
            ("zarr", None),
            ("csv", None),
            ("entries.csv", "csv_entries"),
        ):
            sub = tmp_path / f"{label}_{ext.replace('.', '_')}"
            sub.mkdir()
            base_out = sub / f"out.{ext}"
            shard_paths = []
            for i in range(2):
                with mx.detect(da, event="both", baseline=base, out=base_out, out_format=out_fmt, shard=f"{i}/2") as r:
                    shard_paths.append(r.out_path)
            merged = merge_shards(shard_paths, sub / f"merged.{ext}")
            if out_fmt == "csv_entries":
                ref_ce = sub / "ref_entries.csv"
                with mx.detect(da, event="both", baseline=base, out=ref_ce, out_format="csv_entries"):
                    pass
                assert merged.read_bytes() == ref_ce.read_bytes()
            elif ext == "csv":
                ref_csv = sub / "ref.csv"
                with mx.detect(da, event="both", baseline=base, out=ref_csv):
                    pass
                assert merged.read_bytes() == ref_csv.read_bytes()
            else:
                with mx.open(merged) as got:
                    assert got.events is not None
                    got_df = got.events.to_pandas()
                    if len(ref_df) == 0:
                        assert len(got_df) == 0 and list(got_df.columns) == list(ref_df.columns)
                        assert int(got.events.grid_offsets[-1]) == 0
                    else:
                        pd.testing.assert_frame_equal(got_df, ref_df, check_exact=True)
                    if ext in ("nc", "zarr"):
                        np.testing.assert_array_equal(got.clim.values, ref_clim)


def test_merge_shards_zarr_clim_out_relative_cwd_and_atomic_corrupt_clim_guard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Zarr clim_out merges bit-exact, relative clim_out resolves across cwds, and corrupt clim_out preserves out."""
    da = _make_test_grid(n_lat=6, n_lon=4, seed=1102)
    base = mx.FixedBaseline("2000-01-01", "2003-12-31")
    with mx.detect(da, event="both", baseline=base, return_valid_count=True) as ref:
        ref_df = ref.events.to_pandas()
        ref_clim = ref.clim.values.copy()

    # 1. Run with relative paths from work_a, then merge from a different cwd work_b
    work_a = tmp_path / "work_a"
    work_b = tmp_path / "work_b"
    work_a.mkdir()
    work_b.mkdir()
    monkeypatch.chdir(work_a)
    for i in range(2):
        with mx.detect(
            da,
            event="both",
            baseline=base,
            return_valid_count=True,
            out=Path("sub/ev.parquet"),
            clim_out=Path("sub/clim.zarr"),
            shard=f"{i}/2",
        ):
            pass

    monkeypatch.chdir(work_b)
    shard_pqs = sorted((work_a / "sub").glob("ev.shard_*_of_0002.parquet"))
    merged_pq = work_b / "merged.parquet"
    merged_clim_z = work_b / "merged_clim.zarr"
    merge_shards(shard_pqs, merged_pq, clim_out=merged_clim_z)
    with mx.open(merged_pq) as got_pq:
        pd.testing.assert_frame_equal(got_pq.events.to_pandas(), ref_df, check_exact=True)
    with xr.open_zarr(merged_clim_z, consolidated=False) as ds_cz:
        np.testing.assert_array_equal(ds_cz["seas"].values, ref_clim)

    # 2. Corrupt companion clim_out shard must fail WITHOUT clobbering pre-existing out_path
    sentinel = b"EXISTING_OUTPUT_SENTINEL"
    protected_out = tmp_path / "protected.parquet"
    protected_out.write_bytes(sentinel)
    corrupt_clim_dir = work_a / "sub" / "clim.shard_0001_of_0002.zarr"
    (corrupt_clim_dir / "zarr.json").write_text("{not valid json", encoding="utf-8")
    with pytest.raises((ValueError, OSError)):
        merge_shards(shard_pqs, protected_out, clim_out=tmp_path / "should_not_exist.zarr")
    assert protected_out.read_bytes() == sentinel
    assert not (tmp_path / "should_not_exist.zarr").exists()


@pytest.mark.parametrize("ext", ["nc", "zarr", "npz", "mat"])
def test_float_csr_rejected_on_open_and_merge(tmp_path, ext):
    data = xr.DataArray(np.ones((10, 2)), dims=("time", "x"), coords={"time": pd.date_range("2001", periods=10)})
    mergeable = ext in ("nc", "zarr")
    with mx.detect(data, baseline=mx.FixedThreshold(0.5), out=tmp_path / f"data.{ext}",
                   shard=(0, 1) if mergeable else None) as result:
        path = result.out_path
        assert len(result.events) == 2
    offsets = np.array([0.0, 0.9, 2.0])
    if ext == "zarr":
        import zarr

        zarr.open_group(path, mode="r+")["events"].create_array("grid_offsets", data=offsets, overwrite=True)
    elif ext == "npz":
        with np.load(path) as f:
            payload = dict(f)
        payload["grid_offsets"] = offsets
        np.savez(path, **payload)
    elif ext == "mat":
        import h5py

        with h5py.File(path, "r+") as f:
            del f["grid_offsets"]
            f["grid_offsets"] = offsets[None, :]
    else:
        import netCDF4

        with netCDF4.Dataset(path, "r+") as ds:
            group = ds.groups["events"]
            group.renameVariable("grid_offsets", "old_offsets")
            group.createVariable("grid_offsets", "f8", ("grid_offsets",))[:] = offsets
        import h5py

        with h5py.File(path, "r+") as f:
            del f["events/old_offsets"]
    with pytest.raises(ValueError, match="grid_offsets"):
        mx.open(path)
    if mergeable:
        with pytest.raises(ValueError, match="grid_offsets"):
            mx.merge_shards([path], tmp_path / f"merged.{ext}")


@pytest.mark.parametrize("all_columns", [False, True])
def test_zarr_merge_rejects_truncated_event_column_before_append(tmp_path, monkeypatch, all_columns):

    data = _make_test_grid(n_lat=4, n_lon=2)
    paths = []
    for rank in range(2):
        with mx.detect(data, out=tmp_path / "data.zarr", shard=(rank, 2)) as result:
            paths.append(result.out_path)
    events = zarr.open_group(paths[1], mode="r+")["events"]
    for name in events.attrs["event_columns"] if all_columns else ["duration"]:
        column = events[name]
        column.resize((column.shape[0] - 1,))
    monkeypatch.setattr(zarr.Array, "append", lambda *a, **kw: pytest.fail("appended before validation"))
    with pytest.raises(ValueError, match="event|grid_offsets"):
        mx.merge_shards(paths, tmp_path / "merged.zarr")


def test_zarr_merge_requires_shard_metadata(tmp_path):
    path = tmp_path / "events.zarr"
    with mx.detect(_make_test_grid(n_lat=2, n_lon=2), out=path):
        pass
    with pytest.raises(ValueError, match="missing shard metadata"):
        mx.merge_shards([path], tmp_path / "merged.zarr")


@pytest.mark.parametrize("variable", ["intensity_ts", "events/duration", "lat"])
def test_zarr_inventory_protects_open_merge_and_delete(tmp_path, variable):
    data = _make_test_grid(n_lat=4, n_lon=2, end="2000-01-20")
    paths = []
    for rank in range(2):
        with mx.detect(data, baseline=mx.FixedThreshold(0), out=tmp_path / "s.zarr", shard=(rank, 2)) as result:
            paths.append(result.out_path)
    merged = tmp_path / "merged.zarr"
    mx.merge_shards(paths, merged)
    for store in (merged, paths[1]):
        chunk = next(p for p in (store / variable / "c").rglob("*") if p.is_file())
        chunk.unlink()
        with pytest.raises(ValueError, match="chunk"):
            mx.open(store)
    target = tmp_path / "bad.zarr"
    with pytest.raises(ValueError, match="chunk"):
        mx.merge_shards(paths, target, delete_shards=True)
    assert not target.exists() and all(p.exists() for p in paths)


@pytest.mark.parametrize("companion", [False, True])
def test_zarr_chunk_loss_after_preflight_rolls_back_merge(tmp_path, monkeypatch, companion):
    data = _make_test_grid(n_lat=4, n_lon=2)
    paths, clims = [], []
    for rank in range(2):
        with mx.detect(data, out=tmp_path / "s.zarr", clim_out=tmp_path / "c.zarr", shard=(rank, 2)) as result:
            paths.append(result.out_path)
            clims.append(Path(result.metadata["clim_out"]))

    store, variable = (clims[1], "lat") if companion else (paths[1], "intensity_ts")
    chunk = next(p for p in (store / variable / "c").rglob("*") if p.is_file())
    scan = merge_formats._scan_grid_shards

    def lose_chunk(inputs, *args, **kwargs):
        result = scan(inputs, *args, **kwargs)
        if store in inputs:
            chunk.unlink()
        return result

    monkeypatch.setattr(merge_formats, "_scan_grid_shards", lose_chunk)
    out, clim_out = tmp_path / "merged.zarr", tmp_path / "merged_clim.zarr"
    with pytest.raises(ValueError, match="chunk"):
        mx.merge_shards(paths, out, clim_out=clim_out, delete_shards=True)
    assert not out.exists() and not clim_out.exists()
    assert all(p.exists() for p in paths + clims)


def test_zarr_delete_rechecks_chunks_under_lock(tmp_path, monkeypatch):
    data = _make_test_grid(n_lat=2, n_lon=2, end="2000-01-20")
    with mx.detect(data, baseline=mx.FixedThreshold(0), out=tmp_path / "s.zarr", shard=(0, 1)) as result:
        path = result.out_path
    publish = merge.publish_staged_outputs

    def lose_chunk_after_publish(pairs):
        publish(pairs)
        next(p for p in (path / "intensity_ts" / "c").rglob("*") if p.is_file()).unlink()

    monkeypatch.setattr(merge, "publish_staged_outputs", lose_chunk_after_publish)
    with pytest.warns(UserWarning, match="chunk"):
        mx.merge_shards([path], tmp_path / "merged.zarr", delete_shards=True)
    assert path.exists()


@pytest.mark.parametrize("ext", ["nc", "zarr"])
def test_reserved_spatial_names_and_merge_chunks(tmp_path, ext):
    da = make_grid_da(shape=(20, 2)).isel(time=slice(12)).rename(lat="events", lon="grid_offsets")
    path = tmp_path / f"merged.{ext}"
    paths = []
    for i in range(2):
        with mx.detect(da, out=path, shard=(i, 2), **OPTIONS) as result:
            paths.append(result.out_path)
    mx.merge_shards(paths, path)
    with mx.open(path) as merged:
        assert merged.events.spatial_dims == ("events", "grid_offsets")
        assert merged.events.to_arrow()["pixel_idx"].to_pylist() == list(range(40))
        assert merged.intensity_ts.encoding["chunks" if ext == "zarr" else "chunksizes"][0] == 16


def test_merged_trend_sample_count_preserves_int64(tmp_path):
    da = make_grid_da()
    out, clim = (tmp_path / 'merged.nc', tmp_path / 'clim.nc')
    shards = []
    for i in range(2):
        with mx.detect(da, baseline=mx.DetrendedBaseline(), out=out, clim_out=clim, shard=(i, 2)) as result:
            shards.append(result.out_path)
    mx.merge_shards(shards, out, clim_out=clim)
    with netCDF4.Dataset(clim) as ds:
        assert ds['trend_n_fit'].dtype == np.dtype('int64')
        np.testing.assert_array_equal(ds['trend_n_fit'][:], da.sizes['time'])


def test_relative_companions_resume_and_merge_from_another_cwd(tmp_path, monkeypatch):
    data = _make_test_grid(n_lat=2, n_lon=2)
    monkeypatch.chdir(tmp_path)
    out, clim = Path("events/run.parquet"), Path("climatology/run.nc")
    with mx.detect(data, out=out, clim_out=clim, shard=(0, 1)) as first:
        shard = first.out_path.resolve()
        recorded = Path(first.metadata["clim_out"])
        assert recorded.parent == Path("../climatology")
        assert (shard.parent / recorded).is_file()
    monkeypatch.chdir(tmp_path / "events")
    with mx.detect(data, out=tmp_path / out, clim_out=tmp_path / clim, shard=(0, 1), resume=True) as resumed:
        assert resumed.metadata["resumed"]
    merge_shards([shard], "merged.parquet", clim_out="merged.nc")
    assert Path("merged.nc").is_file()


def test_relative_companions_cannot_cross_experiment_roots(tmp_path, monkeypatch):
    da = _make_test_grid(n_lat=4, n_lon=4, seed=1201)
    # Cross-directory relative clim_out resolves shard's own dir first & rejects mismatched clim hash
    exp1 = tmp_path / "exp1"
    exp2 = tmp_path / "exp2"
    exp1.mkdir()
    exp2.mkdir()
    b1 = mx.FixedBaseline("2000-01-01", "2002-12-31")
    b2 = mx.FixedBaseline("2001-01-01", "2004-12-31")
    monkeypatch.chdir(exp1)
    for i in range(2):
        with mx.detect(da, event="high", baseline=b1, out=Path("ev.parquet"), clim_out=Path("clim.nc"), shard=f"{i}/2"):
            pass
    monkeypatch.chdir(exp2)
    for i in range(2):
        with mx.detect(da, event="high", baseline=b2, out=Path("ev.parquet"), clim_out=Path("clim.nc"), shard=f"{i}/2"):
            pass
    with mx.detect(da, event="high", baseline=b1) as ref_b1:
        ref_b1_clim = ref_b1.clim.values.copy()
    # Merge exp1 from cwd=exp2 with delete_shards=True: must merge exp1's clim and NEVER touch exp2's clim shards
    merge_shards(
        str(exp1 / "ev.shard_*_of_0002.parquet"),
        exp1 / "merged.parquet",
        clim_out=exp1 / "merged_clim.nc",
        delete_shards=True,
    )
    assert len(list(exp2.glob("clim.shard_*_of_0002.nc"))) == 2
    with xr.open_dataset(exp1 / "merged_clim.nc") as ds_c1:
        np.testing.assert_array_equal(ds_c1["seas"].values, ref_b1_clim)

    # A missing marked companion must never fall back to another experiment in the CWD.
    exp3 = tmp_path / "exp3"
    exp3.mkdir()
    monkeypatch.chdir(exp3)
    for i in range(2):
        with mx.detect(da, event="high", baseline=b1, out=Path("ev.parquet"), clim_out=Path("clim.nc"), shard=f"{i}/2"):
            pass
    for cp in exp3.glob("clim.shard_*_of_0002.nc"):
        cp.unlink()
    monkeypatch.chdir(exp2)
    with pytest.raises(FileNotFoundError, match="Companion clim_out shard path"):
        merge_shards(
            str(exp3 / "ev.shard_*_of_0002.parquet"),
            exp3 / "bad_merged.parquet",
            clim_out=exp3 / "bad_clim.nc",
            delete_shards=True,
        )
    assert len(list(exp2.glob("clim.shard_*_of_0002.nc"))) == 2
