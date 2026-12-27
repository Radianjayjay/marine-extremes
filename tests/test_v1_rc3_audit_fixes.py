"""Regression tests for all 11 Codex02 1.0.0rc2 fresh-audit findings."""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path
from typing import Any

import netCDF4
import numpy as np
import pandas as pd
import pytest
import xarray as xr
import zarr

import marine_extremes as mx
from marine_extremes.catalog import EventSummaryAccumulator
from marine_extremes.io.common import (
    _decode_csr_counts,
    _encode_csr_counts,
    _output_lock,
    publish_staged_outputs,
)
from marine_extremes.io.zarr import inspect_zarr_shards

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
from benchmarks.verify_parity import _CsvCatalog, verify_parity  # noqa: E402


def _daily_sst(
    n_years: int = 3,
    n_lat: int = 4,
    n_lon: int = 2,
    *,
    dtype: Any = np.float32,
    trend: float = 0.0,
) -> xr.DataArray:
    time = pd.date_range("2000-01-01", periods=n_years * 365, freq="D")
    rng = np.random.default_rng(42)
    t_idx = np.arange(time.size, dtype=np.float64)[:, None, None]
    base = 18.0 + 4.0 * np.sin(2.0 * np.pi * t_idx / 365.0) + trend * t_idx
    noise = rng.normal(0.0, 0.35, size=(time.size, n_lat, n_lon))
    # Inject a clear MHW spike in year 2 so every pixel has events.
    noise[400:415, :, :] += 4.5
    data = (base + noise).astype(dtype)
    return xr.DataArray(
        data,
        dims=("time", "lat", "lon"),
        coords={
            "time": time,
            "lat": np.linspace(10.0, 10.0 + n_lat - 1, n_lat),
            "lon": np.linspace(120.0, 120.0 + n_lon - 1, n_lon),
        },
        name="sst",
        attrs={"units": "degC"},
    )


# Finding 1: merge_shards uses publish_staged_outputs instead of independent rollback
def test_f01_merge_shards_respects_destination_lock_and_restores_on_failure(tmp_path: Path) -> None:
    da = _daily_sst()
    base = mx.FixedBaseline("2000", "2002")
    out_base = tmp_path / "merged.parquet"
    clim_base = tmp_path / "clim.nc"
    shards = []
    for idx in range(2):
        r = mx.detect(
            da,
            baseline=base,
            shard=f"{idx}/2",
            out=out_base,
            clim_out=clim_base,
            return_clim=True,
        )
        shards.append(r.out_path)
        r.close()

    # Pre-seed an existing clim_out and hold its lock to simulate concurrent publisher B.
    clim_base.write_bytes(b"existing-clim-from-B")
    with _output_lock(clim_base.resolve()):
        with pytest.raises(ValueError, match="locked by another writer"):
            mx.merge_shards(shards, out=out_base, clim_out=clim_base)
    assert clim_base.read_bytes() == b"existing-clim-from-B"
    assert not out_base.exists()


# Finding 2: ordinary Zarr publication cannot replace an active/initialized region store
def test_f02_ordinary_zarr_cannot_replace_region_store(tmp_path: Path) -> None:
    da = _daily_sst()
    base = mx.FixedBaseline("2000", "2002")
    store = tmp_path / "ocean.zarr"
    mx.init_zarr_output(da, store, shard_count=2, baseline=base, return_clim=True)

    # Ordinary detect(..., out=store) is rejected up front.
    with pytest.raises(FileExistsError, match="zarr_region store"):
        mx.detect(da, baseline=base, out=store, return_clim=True)

    # Even direct publish_staged_outputs respects an active region worker's shared lock.
    stage = tmp_path / ".stage.zarr"
    stage.mkdir()
    with _output_lock(store.resolve().with_suffix(".region"), shared=True):
        with pytest.raises(ValueError, match="locked by another writer"):
            publish_staged_outputs([(stage, store)])
    # And without a worker lock, ordinary replacement is still refused.
    with pytest.raises(FileExistsError, match="zarr_region store"):
        publish_staged_outputs([(stage, store)])


# Finding 3: resume rejects incomplete detrended clim_out (including Parquet primary)
def test_f03_resume_rejects_incomplete_detrended_clim_parquet_primary(tmp_path: Path) -> None:
    da = _daily_sst(trend=0.005)
    base = mx.DetrendedBaseline(method="linear", start="2000", end="2002")
    out_pq = tmp_path / "events.parquet"
    clim_zarr = tmp_path / "clim.zarr"

    r0 = mx.detect(
        da,
        baseline=base,
        shard="0/2",
        out=out_pq,
        clim_out=clim_zarr,
        return_clim=True,
        return_valid_count=True,
    )
    shard_clim = Path(r0.metadata["clim_out"])
    r0.close()

    # Valid resume succeeds.
    r1 = mx.detect(
        da,
        baseline=base,
        shard="0/2",
        out=out_pq,
        clim_out=clim_zarr,
        return_clim=True,
        return_valid_count=True,
        resume=True,
    )
    assert r1.metadata.get("resumed") is True
    r1.close()

    # Delete a required replay column (`trend_scale`): resume must reject & recompute.
    shutil.rmtree(shard_clim / "trend_scale")
    r2 = mx.detect(
        da,
        baseline=base,
        shard="0/2",
        out=out_pq,
        clim_out=clim_zarr,
        return_clim=True,
        return_valid_count=True,
        resume=True,
    )
    assert not r2.metadata.get("resumed")
    r2.close()
    assert (shard_clim / "trend_scale").is_dir()

    # Remove required replay attribute (`trend_time_origin`): resume must reject & recompute.
    root = zarr.open_group(str(shard_clim), mode="r+")
    del root.attrs["trend_time_origin"]
    r3 = mx.detect(
        da,
        baseline=base,
        shard="0/2",
        out=out_pq,
        clim_out=clim_zarr,
        return_clim=True,
        return_valid_count=True,
        resume=True,
    )
    assert not r3.metadata.get("resumed")
    r3.close()


# Finding 4: streaming CSR compression & chunked summary accumulator + planner scratch
def test_f04_streaming_csr_encode_and_summary_finalize_exact() -> None:
    counts = np.array([0, 3, 0, 1, 7, 2, 0, 5, 4, 0, 9, 1, 2, 0, 6], dtype=np.int64)
    offsets = np.concatenate(([0], np.cumsum(counts)))
    enc_small = _encode_csr_counts(offsets, block_pixels=4)
    enc_full = _encode_csr_counts(offsets, block_pixels=100)
    assert np.array_equal(_decode_csr_counts(enc_small), offsets)
    assert np.array_equal(_decode_csr_counts(enc_full), offsets)

    acc = EventSummaryAccumulator()
    summary = acc.finalize(offsets, ("lat", "lon"), (3, 5))
    assert summary["n_events"] == int(counts.sum())
    assert summary["spatial_counts"] == {
        "n_pixels": counts.size,
        "pixels_with_events": int(np.count_nonzero(counts)),
        "max_events_per_pixel": int(counts.max()),
        "mean_events_per_pixel": float(counts.mean()),
    }


# Finding 5: damaged modern Zarr manifest cannot fall back to legacy_unverified
def test_f05_damaged_modern_zarr_manifest_rejected(tmp_path: Path) -> None:
    da = _daily_sst()
    base = mx.FixedBaseline("2000", "2002")
    store = tmp_path / "damaged.zarr"
    mx.init_zarr_output(da, store, shard_count=2, baseline=base, return_clim=True)

    # Strip top-level run_id while keeping modern manifest fields.
    root = zarr.open_group(str(store), mode="r+")
    del root.attrs["run_id"]

    with pytest.raises(ValueError, match="not initialized|invalid run_id|manifest"):
        inspect_zarr_shards(zarr.open_group(str(store), mode="r"), store)
    with pytest.raises(ValueError):
        mx.open(store)


# Finding 6: verify_parity compares packed decoding metadata and decoded physical values
def test_f06_verify_parity_catches_packed_offset_and_scale_mismatch(tmp_path: Path) -> None:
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

    rep_diff = verify_parity(tmp_path / "packed_ref.nc", tmp_path / "packed_cand.nc", level="grid")
    assert not rep_diff["passed"]
    assert rep_diff["sections"]["grid_schema"]["diffs"] > 0
    assert rep_diff["sections"]["grid_values"]["diffs"] > 0

    rep_same = verify_parity(tmp_path / "packed_ref.nc", tmp_path / "packed_ref.nc", level="grid")
    assert rep_same["passed"]


# Finding 7: OliverMatrix rejects huge window_half_width cleanly without multi-GB allocation
def test_f07_oliver_matrix_rejects_huge_window_and_preserves_normal_results() -> None:
    da = _daily_sst(n_years=3, n_lat=2, n_lon=1)
    prof = mx.CompatProfile(name="oliver_mat", feb29_mode="oliver_matrix", var_ddof=0)
    with pytest.raises(ValueError, match="window_half_width"):
        mx.detect(
            da,
            baseline=mx.FixedBaseline("2000", "2002"),
            window_half_width=65535,
            compat=prof,
        )
    # Normal half-width works cleanly and stays finite.
    res = mx.detect(
        da,
        baseline=mx.FixedBaseline("2000", "2002"),
        window_half_width=5,
        compat=prof,
        return_clim=True,
    )
    assert res.clim is not None and np.isfinite(res.clim.values).all()
    res.close()


# Finding 8: Zarr worker resume/finalization only hashes its own shard companion
def test_f08_zarr_worker_hashes_only_own_shard(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import marine_extremes.io.zarr as zarr_mod

    da = _daily_sst(n_lat=6, n_lon=2)
    base = mx.FixedBaseline("2000", "2002")
    store = tmp_path / "sharded.zarr"
    mx.init_zarr_output(da, store, shard_count=3, baseline=base, return_clim=True)

    for idx in range(2):
        r = mx.detect(da, baseline=base, shard=f"{idx}/3", out=store, zarr_region=True, return_clim=True)
        r.close()

    hashed: list[Path] = []
    real_sha = zarr_mod.file_sha256

    def spy_sha(path: Path) -> str:
        hashed.append(Path(path))
        return real_sha(path)

    monkeypatch.setattr(zarr_mod, "file_sha256", spy_sha)

    # Finalizing shard 2 must only hash shard 2's companion (not shards 0 or 1).
    r2 = mx.detect(da, baseline=base, shard="2/3", out=store, zarr_region=True, return_clim=True)
    r2.close()
    assert hashed and all("shard_0002_of_0003" in p.name for p in hashed)

    # Resuming shard 1 must only hash shard 1's companion (exactly once).
    hashed.clear()
    r1 = mx.detect(da, baseline=base, shard="1/3", out=store, zarr_region=True, return_clim=True, resume=True)
    assert r1.metadata.get("resumed") is True
    r1.close()
    assert len(hashed) == 1 and "shard_0001_of_0003" in hashed[0].name


# Finding 9: init_zarr_output preserves detrended replay working_dtype and workers validate it
def test_f09_init_zarr_output_matches_detrended_replay_working_dtype(tmp_path: Path) -> None:
    da = _daily_sst(dtype=np.float32, trend=0.005)
    clim_path = tmp_path / "detrended_clim.nc"
    ds_clim = mx.compute_climatology(
        da,
        baseline=mx.DetrendedBaseline(method="linear", start="2000", end="2002"),
        working_dtype="auto",
    )
    assert ds_clim["seas"].dtype == np.float64
    assert ds_clim.attrs["trend_input_dtype"] == "float32"
    ds_clim.to_netcdf(clim_path)
    ext = mx.ExternalClimatology(seas=clim_path, thresh_high=clim_path)
    store = tmp_path / "replay.zarr"
    mx.init_zarr_output(da, store, shard_count=2, baseline=ext, return_intensity_ts=True, working_dtype="auto")

    root = zarr.open_group(str(store), mode="r")
    assert root.attrs["working_dtype"] == "float32"

    # Worker succeeds because manifest working_dtype matches replay working_dtype.
    r0 = mx.detect(
        da, baseline=ext, shard="0/2", out=store, zarr_region=True, return_intensity_ts=True, working_dtype="auto"
    )
    r0.close()

    # Tampering manifest working_dtype to float64 is caught by worker validation.
    root_rw = zarr.open_group(str(store), mode="r+")
    root_rw.attrs["working_dtype"] = "float64"
    meta = json.loads(root_rw.attrs["marine_extremes_metadata_json"])
    meta["working_dtype"] = "float64"
    root_rw.attrs["marine_extremes_metadata_json"] = json.dumps(meta)
    with pytest.raises(ValueError, match="working_dtype"):
        mx.detect(
            da, baseline=ext, shard="1/2", out=store, zarr_region=True, return_intensity_ts=True, working_dtype="auto"
        )


# Finding 10: _CsvCatalog streams sorted runs without per-pixel dict and rejects unsorted pixel_idx
def test_f10_csv_catalog_bounded_sorted_runs_and_order_check(tmp_path: Path) -> None:
    da = _daily_sst()
    csv_path = tmp_path / "events.csv"
    r = mx.detect(da, baseline=mx.FixedBaseline("2000", "2002"), out=csv_path)
    expected_offsets = np.asarray(r.events.grid_offsets, dtype=np.int64)
    r.close()

    cat = _CsvCatalog(csv_path, chunk_rows=2)
    assert np.array_equal(cat.grid_offsets, expected_offsets)

    # Corrupt ordering by reversing rows: must raise ValueError.
    lines = csv_path.read_text(encoding="utf-8").splitlines()
    assert len(lines) > 3
    bad_csv = tmp_path / "unsorted.csv"
    bad_csv.write_text("\n".join([lines[0], *reversed(lines[1:])]) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="sorted"):
        _CsvCatalog(bad_csv, chunk_rows=2)


# Finding 11: verify_parity directly validates completed zarr_region=True stores
def test_f11_verify_parity_supports_completed_zarr_region_store(tmp_path: Path) -> None:
    da = _daily_sst()
    base = mx.FixedBaseline("2000", "2002")
    ref_zarr = tmp_path / "ref.zarr"
    store = tmp_path / "region.zarr"

    mx.detect(da, baseline=base, out=ref_zarr, return_clim=True).close()
    mx.init_zarr_output(da, store, shard_count=2, baseline=base, return_clim=True)
    for idx in range(2):
        mx.detect(da, baseline=base, shard=f"{idx}/2", out=store, zarr_region=True, return_clim=True).close()

    rep_self = verify_parity(store, store, level="grid")
    assert rep_self["passed"], rep_self
    rep_vs_ref = verify_parity(ref_zarr, store, level="grid")
    assert rep_vs_ref["passed"], rep_vs_ref
