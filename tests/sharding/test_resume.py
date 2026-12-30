from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import xarray as xr
import zarr

import marine_extremes as mx
import marine_extremes.api as api
from marine_extremes.io.zarr import shard_marker_path
from tests.support.shards import _grid, _options


@pytest.mark.parametrize("filename", ["events.parquet", "events.nc"])
def test_resume_file_shard_skips_only_verified_matching_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, filename: str
) -> None:
    da = _grid()
    out = tmp_path / filename
    with mx.detect(da, out=out, shard=(0, 2), **_options()) as first:
        shard_path = Path(first.out_path)
        assert shard_path.exists()
        assert first.metadata["experiment_hash"]
        assert not first.metadata.get("resumed", False)

    def unexpected(*args: object, **kwargs: object) -> None:
        raise AssertionError("verified shard was recomputed")

    monkeypatch.setattr(api, "run_tiles", unexpected)
    with mx.detect(da, out=out, shard=(0, 2), resume=True, **_options()) as resumed:
        assert resumed.metadata["resumed"] is True
        assert resumed.metadata["experiment_hash"] == first.metadata["experiment_hash"]
    monkeypatch.undo()

    # Corruption is never mistaken for a successful resume.
    shard_path.write_bytes(b"corrupt parquet")
    with mx.detect(da, out=out, shard=(0, 2), resume=True, **_options()) as recomputed:
        assert not recomputed.metadata.get("resumed", False)
        assert recomputed.metadata["experiment_hash"] == first.metadata["experiment_hash"]
    assert shard_path.stat().st_size > len(b"corrupt parquet")


def test_resume_zarr_marker_verification_and_partial_open(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    da = _grid()
    store = tmp_path / "grid.zarr"
    options = _options()
    mx.init_zarr_output(da, store, shard_count=2, **options)
    with mx.detect(da, out=store, shard=(0, 2), zarr_region=True, **options) as first:
        run_id = first.metadata["run_id"]
        assert not first.metadata.get("resumed", False)
    marker = shard_marker_path(store, 0, 2)
    payload = json.loads(marker.read_text())
    assert payload["status"] == "complete"
    assert payload["run_id"] == run_id
    assert payload["companion_size"] > 0
    assert len(payload["companion_sha256"]) == 64

    with pytest.raises(ValueError, match="missing shards"):
        mx.open(store)
    with mx.open(store, allow_incomplete=True) as partial:
        assert partial.metadata["missing_shards"] == [1]
        assert partial.metadata["shard_completion"]["coverage_mask"] == [True, False]

    def unexpected(*args: object, **kwargs: object) -> None:
        raise AssertionError("verified zarr shard was recomputed")

    monkeypatch.setattr(api, "run_tiles", unexpected)
    with mx.detect(da, out=store, shard=(0, 2), zarr_region=True, resume=True, **options) as resumed:
        assert resumed.metadata["resumed"] is True
    monkeypatch.undo()

    marker.unlink()
    with mx.detect(da, out=store, shard=(0, 2), zarr_region=True, resume=True, **options) as recomputed:
        assert not recomputed.metadata.get("resumed", False)
    assert marker.exists()

    # Only the coordinator can rotate a run.
    changed = _options(min_duration=2)
    with pytest.raises(ValueError, match="experiment mismatch"):
        mx.detect(da, out=store, shard=(0, 2), zarr_region=True, resume=True, **changed)
    assert marker.exists()
    mx.init_zarr_output(da, store, shard_count=2, resume=True, **changed)
    assert not marker.exists()
    assert not Path(payload["companion_parquet"]).exists()
    with mx.detect(da, out=store, shard=(0, 2), zarr_region=True, resume=True, **changed) as result:
        assert result.metadata["run_id"] != run_id
        assert not result.metadata.get("resumed", False)


def test_empty_zarr_shard_writes_verifiable_completion_marker(tmp_path: Path) -> None:
    da = _grid()
    mask = xr.DataArray(
        np.zeros((2, 4), dtype=bool), dims=("lat", "lon"), coords={"lat": da.lat, "lon": da.lon}
    )
    store = tmp_path / "empty.zarr"
    options = _options(mask=mask)
    mx.init_zarr_output(da, store, shard_count=2, **options)
    with mx.detect(da, out=store, shard=(0, 2), zarr_region=True, **options) as result:
        assert len(result.events) == 0
    marker = json.loads(shard_marker_path(store, 0, 2).read_text())
    assert marker["status"] == "complete"
    assert marker["n_events"] == 0
    with mx.open(store, allow_incomplete=True) as partial:
        assert partial.metadata["shard_completion"]["coverage_mask"] == [True, False]


def test_init_zarr_resume_validates_shard_count_and_companion_integrity(tmp_path: Path) -> None:
    da = _grid()
    store = tmp_path / "grid.zarr"
    options = _options()
    mx.init_zarr_output(da, store, shard_count=2, **options)
    with pytest.raises(ValueError, match="shard_count"):
        mx.init_zarr_output(da, store, shard_count=3, resume=True, **options)
    with pytest.raises(ValueError, match="event"):
        mx.init_zarr_output(da, store, shard_count=2, resume=True, **_options(event="low"))

    with mx.detect(da, out=store, shard=(0, 2), zarr_region=True, **options):
        pass
    marker = json.loads(shard_marker_path(store, 0, 2).read_text())
    companion = Path(marker["companion_parquet"])
    assert companion.is_file()
    # Corrupt companion size: inspect_zarr_shards must flag shard 0 as mismatched.
    companion.write_bytes(b"short")
    with pytest.raises(ValueError, match="mismatched shards=\\[0\\]"):
        mx.open(store)


def test_sharded_minimal_provenance_reason_is_accurate(tmp_path: Path) -> None:
    da = _grid()
    out = tmp_path / "events.parquet"
    with mx.detect(da, out=out, shard=(0, 2), **_options(provenance="minimal")) as res:
        reason = res.metadata.get("hash_skipped_reason") or ""
        assert "minimal" in reason


@pytest.mark.parametrize("region", [False, True])
@pytest.mark.parametrize("suffix", [".nc", ".zarr"])
def test_resume_checks_clim_root_metadata_and_output_schema(tmp_path, region, suffix):
    da = _grid()
    out = tmp_path / ("regions.zarr" if region else "result.nc")
    options = _options(baseline=mx.FixedBaseline())
    if region:
        mx.init_zarr_output(da, out, shard_count=2, **options)
    kwargs = dict(out=out, shard=(1, 2), zarr_region=region, clim_out=tmp_path / ("side" + suffix), **options)
    with mx.detect(da, **kwargs) as result:
        side = Path(result.metadata["clim_out"])
    with mx.detect(da, resume=True, **kwargs) as result:
        assert result.metadata["resumed"] and result.metadata["shard_index"] == 1
    if suffix == ".nc":
        import netCDF4

        with netCDF4.Dataset(side, "r+") as nc:
            nc.setncattr("shard_config_hash", "wrong")
    else:
        side.rename(tmp_path / "moved.zarr")
    with mx.detect(da, resume=True, **kwargs) as result:
        assert not result.metadata.get("resumed")
    kwargs.update(return_daily_category_ts=True, events_dtype="float32")
    if region:
        with pytest.raises(ValueError, match="daily_category_ts"):
            mx.detect(da, resume=True, **kwargs)
    else:
        with mx.detect(da, resume=True, **kwargs) as result:
            assert not result.metadata.get("resumed") and result.daily_category_ts is not None
        kwargs.update(events_dtype="float64")
        with mx.detect(da, resume=True, **kwargs) as result:
            assert not result.metadata.get("resumed")


def test_marker_integrity_and_standalone_copy(tmp_path):

    da = _grid()
    options = _options(baseline=mx.FixedBaseline(clim_data=da.astype("f8")), working_dtype="auto")
    path = mx.init_zarr_output(da, tmp_path / "x.zarr", shard_count=1, **options)
    with mx.detect(da, out=path, shard=(0, 1), zarr_region=True, **options):
        pass
    with mx.open(path) as result:
        assert result.metadata["working_dtype"] == "float64"
        copy = result.save(tmp_path / "copy.zarr")
    with mx.open(copy) as result:
        assert "run_id" not in result.metadata
        assert result.metadata["shard_completion"]["status"] == "not_sharded"
    marker = shard_marker_path(path, 0, 1)
    payload = json.loads(marker.read_text())
    for bad in ("[", "[]", json.dumps({**payload, "companion_parquet": None}),
                json.dumps({**payload, "companion_parquet": str(copy)}),
                json.dumps({**payload, "shard_bounds": {}})):
        marker.write_text(bad)
        with pytest.raises(ValueError, match="mismatched shards"):
            mx.open(path)
    marker.write_text(json.dumps(payload))
    companion = Path(payload["companion_parquet"])
    companion.write_bytes(b"x" * companion.stat().st_size)
    with pytest.raises(ValueError, match="mismatched shards"):
        mx.open(path)
    with mx.detect(da, out=path, shard=(0, 1), zarr_region=True, resume=True, **options) as result:
        assert not result.metadata.get("resumed")
    zarr.open_group(path, mode="r+").attrs["zarr_shard_bounds"] = []
    with pytest.raises(ValueError, match="shard plan"):
        mx.open(path)


def test_coordinator_publishes_complete_plan_and_reuses_matching_run(tmp_path, monkeypatch):

    from marine_extremes.sharding import zarr_init

    publish = zarr_init.publish_staged_outputs
    runs = []

    def inspect(pairs):
        stage, target = pairs[0]
        assert stage != target
        root = zarr.open_group(stage, mode="r")
        assert len(zarr_init.region_plan(root)) == 2
        runs.append(root.attrs["run_id"])
        publish(pairs)

    monkeypatch.setattr(zarr_init, "publish_staged_outputs", inspect)
    da = _grid()
    path = mx.init_zarr_output(da, tmp_path / "x.zarr", shard_count=2, **_options())
    mx.init_zarr_output(da, path, shard_count=2, resume=True, **_options())
    mx.init_zarr_output(da, path, shard_count=2, resume=True, **_options(min_duration=2))
    assert len(set(runs)) == len(runs) == 2


def test_external_clim_var_switch_invalidates_resume_and_blocks_heterogeneous_merge(tmp_path: Path) -> None:
    import pandas as pd

    time = pd.date_range("2001-01-01", periods=8)
    da = xr.DataArray(
        np.full((8, 4, 2), 2.0, dtype=np.float64),
        dims=("time", "lat", "lon"),
        coords={"time": time, "lat": [0.0, 1.0, 2.0, 3.0], "lon": [5.0, 6.0]},
        name="sst",
    )
    ref = xr.Dataset({"cold": xr.full_like(da, 1.0), "hot": xr.full_like(da, 3.0)})
    baseline = mx.FixedBaseline(clim_data=ref)

    with mx.detect(da, var="cold", baseline=baseline, shard="0/2", out=tmp_path / "e.nc") as cold_fresh:
        cold_hash = cold_fresh.metadata["experiment_hash"]
        assert len(cold_fresh.events) == 4
        assert np.isclose(np.nanmean(cold_fresh.clim.values), 1.0)

    with mx.detect(da, var="hot", baseline=baseline, shard="0/2", out=tmp_path / "hot_fresh.nc") as hot_fresh:
        hot_hash = hot_fresh.metadata["experiment_hash"]
        assert len(hot_fresh.events) == 0
        assert np.isclose(np.nanmean(hot_fresh.clim.values), 3.0)

    assert cold_hash != hot_hash

    # Heterogeneous shards (shard 0 from cold, shard 1 from hot) must not merge.
    with mx.detect(da, var="hot", baseline=baseline, shard="1/2", out=tmp_path / "e.nc") as hot_shard1:
        assert len(hot_shard1.events) == 0
    with pytest.raises(ValueError, match="experiment_hash|shard_config_hash|mismatch"):
        mx.merge_shards(sorted(tmp_path.glob("e.shard*.nc")), tmp_path / "joined.nc")

    # Resuming shard 0 with var="hot" must recompute and match hot_fresh.
    with mx.detect(da, var="hot", baseline=baseline, shard="0/2", out=tmp_path / "e.nc", resume=True) as hot_resumed:
        assert not hot_resumed.metadata.get("resumed", False)
        assert hot_resumed.metadata["experiment_hash"] == hot_hash
        assert len(hot_resumed.events) == 0
        assert np.isclose(np.nanmean(hot_resumed.clim.values), 3.0)

    # Normal control: repeating the identical hot config must resume.
    with mx.detect(da, var="hot", baseline=baseline, shard="0/2", out=tmp_path / "e.nc", resume=True) as hot_cached:
        assert hot_cached.metadata.get("resumed") is True
        assert hot_cached.metadata["experiment_hash"] == hot_hash

    # File-backed multi-variable clim_data and Zarr region init must follow the same rule.
    ref_path = tmp_path / "ref.nc"
    ref.to_netcdf(ref_path)
    file_base = mx.FixedBaseline(clim_data=ref_path)
    zarr_out = tmp_path / "region.zarr"
    mx.init_zarr_output(da, zarr_out, shard_count=2, var="cold", baseline=file_base)
    with mx.detect(da, var="cold", baseline=file_base, out=zarr_out, shard="0/2", zarr_region=True) as zr_cold:
        assert len(zr_cold.events) == 4
    with pytest.raises(ValueError, match="experiment mismatch"):
        mx.detect(da, var="hot", baseline=file_base, out=zarr_out, shard="1/2", zarr_region=True)
    with mx.detect(da, var="cold", baseline=file_base, out=zarr_out, shard="0/2", zarr_region=True, resume=True) as zr_again:
        assert zr_again.metadata.get("resumed") is True

    # compute_climatology must also distinguish the selected external variable.
    c_cold = mx.compute_climatology(da, var="cold", baseline=baseline)
    c_hot = mx.compute_climatology(da, var="hot", baseline=baseline)
    assert c_cold.attrs["baseline_hash"] != c_hot.attrs["baseline_hash"]
    assert c_cold.attrs["experiment_hash"] != c_hot.attrs["experiment_hash"]


def test_incomplete_zarr_refuses_standalone_export_while_complete_and_single_shard_succeed(tmp_path: Path) -> None:
    import pandas as pd

    time = pd.date_range("2001-01-01", periods=8)
    da = xr.DataArray(
        np.full((8, 4, 2), 2.0, dtype=np.float64),
        dims=("time", "lat", "lon"),
        coords={"time": time, "lat": [0.0, 1.0, 2.0, 3.0], "lon": [5.0, 6.0]},
        name="sst",
    )
    out = tmp_path / "out.zarr"
    kw = dict(baseline=mx.FixedThreshold(1.0))
    mx.init_zarr_output(da, out, shard_count=2, **kw)
    with mx.detect(da, out=out, shard="1/2", zarr_region=True, **kw):
        pass

    with mx.open(out, allow_incomplete=True) as partial:
        assert partial.metadata["missing_shards"] == [0]
        for suffix in ("partial.zarr", "partial.nc", "partial.parquet"):
            with pytest.raises(ValueError, match="incomplete|missing shards"):
                partial.save(tmp_path / suffix)

    # Normal control 1: a single completed shard (scoped to its own extent) can be exported.
    with mx.detect(da, out=out, shard="1/2", zarr_region=True, resume=True, **kw) as shard1:
        assert shard1.metadata["resumed"] is True
        shard_copy = shard1.save(tmp_path / "shard1_only.zarr")
    with mx.open(shard_copy) as reopened_shard:
        assert reopened_shard.daily_category_ts.shape == (2, 2, 8)
        assert len(reopened_shard.events) == 4

    # Normal control 2: once all shards finish, full-domain standalone export succeeds.
    with mx.detect(da, out=out, shard="0/2", zarr_region=True, **kw):
        pass
    with mx.open(out) as complete:
        full_copy = complete.save(tmp_path / "complete.zarr")
    with mx.open(full_copy) as reopened_full:
        assert reopened_full.metadata["shard_completion"]["status"] == "not_sharded"
        assert reopened_full.daily_category_ts.shape == (4, 2, 8)
        assert int((reopened_full.daily_category_ts.values == 2).sum()) == 4 * 2 * 8


def test_corrupt_parquet_data_page_triggers_recompute_on_resume(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import pandas as pd
    import pyarrow.parquet as pq

    time = pd.date_range("2001-01-01", periods=8)
    da = xr.DataArray(
        np.full((8, 4, 2), 2.0, dtype=np.float64),
        dims=("time", "lat", "lon"),
        coords={"time": time, "lat": [0.0, 1.0, 2.0, 3.0], "lon": [5.0, 6.0]},
        name="sst",
    )
    out = tmp_path / "out.parquet"
    kw = dict(out=out, shard="0/2", baseline=mx.FixedThreshold(1.0))
    with mx.detect(da, **kw) as first:
        shard_path = Path(first.out_path)
        assert len(first.events) == 4

    # Normal control: intact Parquet resumes without recomputation.
    def unexpected(*args: object, **kwargs: object) -> None:
        raise AssertionError("intact parquet shard was recomputed")

    monkeypatch.setattr(api, "run_tiles", unexpected)
    with mx.detect(da, **kw, resume=True) as resumed:
        assert resumed.metadata.get("resumed") is True
        assert len(resumed.events.to_pandas()) == 4
    monkeypatch.undo()

    # Zero out row group 0, column 0's compressed data page while leaving footer & CSR intact.
    pf = pq.ParquetFile(shard_path)
    col = pf.metadata.row_group(0).column(0)
    offset = col.dictionary_page_offset or col.data_page_offset
    size = col.total_compressed_size
    pf.close()
    with shard_path.open("r+b") as handle:
        handle.seek(offset)
        handle.write(bytes(size))

    with mx.detect(da, **kw, resume=True) as recomputed:
        assert not recomputed.metadata.get("resumed", False)
        df = recomputed.events.to_pandas()
        assert len(df) == 4
        assert df["duration"].tolist() == [8, 8, 8, 8]

    # Tampered CSR offsets that still pass structural checks must fail verification and trigger recompute.
    from marine_extremes.io.tabular import verify_parquet_shard

    with mx.open(shard_path) as ok_res:
        bad_offsets = np.array([0, 4, 4, 4, 4], dtype=np.int64)
        with pytest.raises(ValueError, match="CSR|pixel_idx|digest"):
            verify_parquet_shard(
                shard_path, ok_res.metadata["experiment_hash"], bad_offsets, 4, pixel_start=0
            )

    # Out-of-ns dates (year 2500 and year -50) must resume cleanly across Parquet timestamp[s]->[ms] widening.
    for year in ("2500", "-0050"):
        dates = np.datetime64(f"{year}-01-01", "s") + np.arange(8) * np.timedelta64(1, "D")
        da_yr = xr.DataArray(
            np.full((8, 4, 2), 2.0, dtype=np.float64),
            dims=("time", "lat", "lon"),
            coords={"time": dates, "lat": [0.0, 1.0, 2.0, 3.0], "lon": [5.0, 6.0]},
            name="sst",
        )
        out_yr = tmp_path / f"yr_{year}.parquet"
        kw_yr = dict(out=out_yr, shard="0/2", baseline=mx.FixedThreshold(1.0))
        with mx.detect(da_yr, **kw_yr) as first_yr:
            assert len(first_yr.events) == 4
        with mx.detect(da_yr, **kw_yr, resume=True) as resumed_yr:
            assert resumed_yr.metadata.get("resumed") is True


def test_resume_switches_companion_clim_out_path_and_merges_cleanly(tmp_path: Path) -> None:
    import pandas as pd

    time = pd.date_range("2001-01-01", periods=8)
    da = xr.DataArray(
        np.full((8, 4, 2), 2.0, dtype=np.float64),
        dims=("time", "lat", "lon"),
        coords={"time": time, "lat": [0.0, 1.0, 2.0, 3.0], "lon": [5.0, 6.0]},
        name="sst",
    )
    kw = dict(out=tmp_path / "s.nc", shard="0/2")
    with mx.detect(da, **kw, clim_out=tmp_path / "a.nc", resume=True) as r1:
        assert not r1.metadata.get("resumed", False)
        a_shard0 = Path(r1.metadata["clim_out"]).resolve()
        assert a_shard0.name.startswith("a.")

    # Switching to b.nc must recompute and point metadata["clim_out"] to b.
    with mx.detect(da, **kw, clim_out=tmp_path / "b.nc", resume=True) as r2:
        assert not r2.metadata.get("resumed", False)
        b_shard0 = Path(r2.metadata["clim_out"]).resolve()
        assert b_shard0.name.startswith("b.")

    # Switching back to existing a.nc must not reuse the stale b.nc reference.
    with mx.detect(da, **kw, clim_out=tmp_path / "a.nc", resume=True) as r3:
        assert not r3.metadata.get("resumed", False)
        assert Path(r3.metadata["clim_out"]).resolve() == a_shard0

    # Normal control: repeating the same a.nc target resumes cleanly.
    with mx.detect(da, **kw, clim_out=tmp_path / "a.nc", resume=True) as r4:
        assert r4.metadata.get("resumed") is True
        assert Path(r4.metadata["clim_out"]).resolve() == a_shard0

    # Write shard 1 with a.nc, delete b.nc, and verify merge_shards succeeds using a.nc.
    with mx.detect(da, out=tmp_path / "s.nc", shard="1/2", clim_out=tmp_path / "a.nc"):
        pass
    for old_b in tmp_path.glob("b.shard*.nc"):
        old_b.unlink()
    joined = mx.merge_shards(
        sorted(tmp_path.glob("s.shard*.nc")), tmp_path / "joined.nc", clim_out=tmp_path / "joined-clim.nc"
    )
    assert joined.exists() and (tmp_path / "joined-clim.nc").exists()
