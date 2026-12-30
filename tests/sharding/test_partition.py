from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import xarray as xr

import marine_extremes as mx
from marine_extremes.sharding import (
    ShardSpec,
    init_zarr_output,
    merge_shards,
    parse_shard,
    shard_output_path,
)
from tests.support.shards import _clear_hpc_env, _make_test_grid


@pytest.mark.l1
def test_parse_shard_formats_schedulers_and_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    _clear_hpc_env(monkeypatch)

    assert parse_shard(None) is None
    assert parse_shard((0, 4)) == ShardSpec(0, 4)
    assert parse_shard([2, 4]) == ShardSpec(2, 4)
    assert parse_shard("1/4") == ShardSpec(1, 4)
    assert parse_shard(ShardSpec(3, 4)) == ShardSpec(3, 4)

    # Slurm (default min=0)
    monkeypatch.setenv("SLURM_ARRAY_TASK_ID", "3")
    monkeypatch.setenv("SLURM_ARRAY_TASK_COUNT", "8")
    assert parse_shard("auto") == ShardSpec(3, 8)

    # Slurm (1-based via SLURM_ARRAY_TASK_MIN + SLURM_ARRAY_TASK_MAX)
    _clear_hpc_env(monkeypatch)
    monkeypatch.setenv("SLURM_ARRAY_TASK_ID", "2")
    monkeypatch.setenv("SLURM_ARRAY_TASK_MIN", "1")
    monkeypatch.setenv("SLURM_ARRAY_TASK_MAX", "4")
    assert parse_shard("auto") == ShardSpec(1, 4)

    # PBS (1-based PBS_ARRAY_INDEX -> 0-based)
    _clear_hpc_env(monkeypatch)
    monkeypatch.setenv("PBS_ARRAY_INDEX", "3")
    monkeypatch.setenv("MX_SHARD_COUNT", "4")
    assert parse_shard("auto") == ShardSpec(2, 4)

    # PBS with PBS_ARRAYID + custom PBS_ARRAY_MIN=0
    _clear_hpc_env(monkeypatch)
    monkeypatch.setenv("PBS_ARRAYID", "0")
    monkeypatch.setenv("PBS_ARRAY_MIN", "0")
    monkeypatch.setenv("MX_SHARD_COUNT", "4")
    assert parse_shard("auto") == ShardSpec(0, 4)

    # MPI (OpenMPI and PMI)
    _clear_hpc_env(monkeypatch)
    monkeypatch.setenv("OMPI_COMM_WORLD_RANK", "1")
    monkeypatch.setenv("OMPI_COMM_WORLD_SIZE", "4")
    assert parse_shard("auto") == ShardSpec(1, 4)

    _clear_hpc_env(monkeypatch)
    monkeypatch.setenv("PMI_RANK", "2")
    monkeypatch.setenv("PMI_SIZE", "6")
    assert parse_shard("auto") == ShardSpec(2, 6)

    # Error cases
    _clear_hpc_env(monkeypatch)
    with pytest.raises(ValueError, match="could not detect"):
        parse_shard("auto")
    with pytest.raises(ValueError, match="0 <= index < count"):
        parse_shard("4/4")
    with pytest.raises(ValueError, match="count must be >= 1"):
        parse_shard((0, 0))
    with pytest.raises(ValueError, match="Invalid shard"):
        parse_shard("bad_spec")
    monkeypatch.setenv("PBS_ARRAY_INDEX", "1")
    with pytest.raises(ValueError, match="MX_SHARD_COUNT"):
        parse_shard("auto")


@pytest.mark.l1
@pytest.mark.parametrize(
    "offsets",
    [
        np.array([1, 0, 1]),
        np.array([0, 1, 0]),
        np.array([0, -1, 1]),
        np.array([0.0, 1.0, 1.0]),
        np.array([0, 1]),
        np.array([0, 0, 1, 0, 1]),
    ],
)
def test_shard_csr_validation_rejects_invalid_offsets(offsets):
    from types import SimpleNamespace

    from marine_extremes.sharding.validation import _extract_shard_csr_slice

    shard = SimpleNamespace(flat_start=1, flat_end=3, path=Path("corrupt.parquet"))
    with pytest.raises(ValueError, match="CSR"):
        _extract_shard_csr_slice(offsets, shard, total_pixels=4, expected_rows=1, fmt_label="Parquet")


def test_unsharded_spool_with_shard_falls_back_to_flat_split_and_rejects_zarr_region(tmp_path: Path) -> None:
    da = _make_test_grid(n_lat=8, n_lon=4, seed=1001)
    base = mx.FixedBaseline("2000-01-01", "2003-12-31")
    with mx.detect(da, event="both", baseline=base, working_dtype="float32") as ref:
        ref_df = ref.events.to_pandas()
        ref_clim = ref.clim.values.copy()

    with mx.open_spool(da, working_dtype="float32", spool_dir=tmp_path / "full_sp") as sp:
        assert sp.shard_bounds is None
        # Sharding an unsharded SpoolHandle must emit flat-split metadata and merge bit-exact in NetCDF & Parquet
        nc_base = tmp_path / "unsharded_sp.nc"
        pq_base = tmp_path / "unsharded_sp.parquet"
        for i in range(4):
            with mx.detect(sp, event="both", baseline=base, working_dtype="float32", out=nc_base, shard=f"{i}/4") as r:
                assert r.metadata["shard_outer_start"] is None
                assert r.metadata["shard_outer_end"] is None
            with mx.detect(sp, event="both", baseline=base, working_dtype="float32", out=pq_base, shard=f"{i}/4"):
                pass

        # zarr_region=True must reject an unsharded SpoolHandle cleanly
        z_out = tmp_path / "bad_region.zarr"
        init_zarr_output(da, z_out, shard_count=4, event="high", baseline=base)
        with pytest.raises(ValueError, match="outer-dimension aligned"):
            mx.detect(sp, event="high", baseline=base, working_dtype="float32", out=z_out, shard="0/4", zarr_region=True)

        # compute_climatology on flat-split shard must omit None attrs so to_netcdf() succeeds
        c0 = mx.compute_climatology(sp, baseline=base, working_dtype="float32", shard="0/4")
        assert "shard_outer_start" not in c0.attrs
        c0.to_netcdf(tmp_path / "clim_flat.nc")

    merged_nc = merge_shards(str(tmp_path / "unsharded_sp.shard_*_of_0004.nc"), tmp_path / "merged_sp.nc")
    with mx.open(merged_nc) as got_nc:
        pd.testing.assert_frame_equal(got_nc.events.to_pandas(), ref_df, check_exact=True)
        np.testing.assert_array_equal(got_nc.clim.values, ref_clim)

    merged_pq = merge_shards(str(tmp_path / "unsharded_sp.shard_*_of_0004.parquet"), tmp_path / "merged_sp.parquet")
    with mx.open(merged_pq) as got_pq:
        pd.testing.assert_frame_equal(got_pq.events.to_pandas(), ref_df, check_exact=True)


@pytest.mark.parametrize("labeled", [True, False])
def test_sharded_region_rejects_full_external_climatology(labeled):
    from dataclasses import replace

    da = _make_test_grid(n_lat=10, n_lon=4, seed=1002)
    full_clim = mx.compute_climatology(da, baseline=("2000-01-01", "2003-12-31"))
    ext = mx.ExternalClimatology.from_dataset(full_clim)
    if not labeled:
        ext = replace(ext, seas=ext.seas.values, thresh_high=ext.thresh_high.values,
                      thresh_low=ext.thresh_low.values)
    reg = {"lat": [0.0, 30.0]}  # selects 5 of 10 latitudes
    # Full-domain ExternalClimatology crops cleanly to the selected region before sharding.
    with (
        mx.detect(da.sel(lat=slice(0.0, 30.0)), event="high", baseline=mx.ExternalClimatology.from_dataset(full_clim.sel(lat=slice(0.0, 30.0))), shard="0/2") as ref,
        mx.detect(da, event="high", baseline=ext, region=reg, shard="0/2") as got,
    ):
        pd.testing.assert_frame_equal(got.events.to_pandas(), ref.events.to_pandas(), check_exact=True)
    # A shape matching neither full nor cropped grid must still be rejected.
    bad_clim = full_clim.isel(lat=slice(0, 9))
    bad_ext = mx.ExternalClimatology.from_dataset(bad_clim)
    if not labeled:
        bad_ext = replace(bad_ext, seas=bad_ext.seas.values, thresh_high=bad_ext.thresh_high.values,
                          thresh_low=bad_ext.thresh_low.values)
    with pytest.raises(ValueError, match="expected 5|does not match"):
        mx.detect(da, event="high", baseline=bad_ext, region=reg, shard="0/2").close()


@pytest.mark.parametrize("source", ["labeled", "numpy", "list"])
def test_sharded_region_crops_fixed_threshold(source):
    da = _make_test_grid(n_lat=10, n_lon=4, seed=1002)
    threshold = xr.DataArray(np.arange(40.).reshape(10, 4), dims=("lat", "lon"), coords={"lat": da.lat, "lon": da.lon})
    with mx.detect(da.isel(lat=slice(5, None)), baseline=mx.FixedThreshold(threshold.values[5:]), shard="0/2") as ref:
        expected = ref.events.to_pandas()
        assert not expected.empty
    values = {"labeled": threshold, "numpy": threshold.values, "list": threshold.values.tolist()}[source]
    with mx.detect(da, baseline=mx.FixedThreshold(values), region={"lat": [0., 30.]}, shard="0/2") as result:
        pd.testing.assert_frame_equal(result.events.to_pandas(), expected, check_exact=True)


def test_sharded_external_arrays_and_masks_validate_full_outer_size_and_time_last_mask(tmp_path: Path) -> None:
    da = _make_test_grid(n_lat=10, n_lon=4, seed=1002)
    reg = {"lat": [0.0, 30.0]}

    # A shape matching neither the full nor the selected grid must still fail.
    bad_th = np.full((9, 4), 25.0)
    with pytest.raises(ValueError, match="expected 5"):
        mx.detect(da, event="high", baseline=mx.FixedThreshold(threshold_high=bad_th, climatology=20.0), region=reg, shard="0/2")

    good_list = np.full((10, 4), 23.0).tolist()
    with mx.detect(da, event="high", baseline=mx.FixedThreshold(threshold_high=good_list, climatology=20.0), shard="0/2") as r_list:
        assert r_list.events is not None

    # Mismatched clim_data SpoolHandle shard rejected
    with (
        mx.open_spool(da, spool_dir=tmp_path / "cd_s0", shard="0/2") as sp0,
        mx.open_spool(da, spool_dir=tmp_path / "cd_s1", shard="1/2") as sp1,
    ):
        with pytest.raises(ValueError, match="clim_data SpoolHandle shard"):
            mx.detect(sp1, event="high", baseline=mx.FixedBaseline("2000-01-01", "2003-12-31", clim_data=sp0))

    # Time-last NumPy boolean mask (lat, lon, time) works bit-exact under outer-aligned sharding
    mask_tlast = np.ones((da.sizes["lat"], da.sizes["lon"], da.sizes["time"]), dtype=bool)
    mask_tlast[2, 1, :] = False
    base = mx.FixedBaseline("2000-01-01", "2003-12-31")
    with mx.detect(da, event="high", baseline=base, mask=mask_tlast) as ref_m:
        ref_df = ref_m.events.to_pandas()
    out_pq = tmp_path / "tlast.parquet"
    for i in range(2):
        with mx.detect(da, event="high", baseline=base, mask=mask_tlast, out=out_pq, shard=f"{i}/2"):
            pass
    merged = merge_shards(str(tmp_path / "tlast.shard_*_of_0002.parquet"), tmp_path / "tlast_merged.parquet")
    with mx.open(merged) as got_m:
        pd.testing.assert_frame_equal(got_m.events.to_pandas(), ref_df, check_exact=True)


def test_extract_shard_csr_rejects_corrupt_global_offsets_before_rebasing(tmp_path):
    from marine_extremes.sharding.validation import _extract_shard_csr_slice, _ShardInfo

    inf = _ShardInfo(
        path=tmp_path / "s.parquet",
        index=1,
        count=2,
        flat_start=1,
        flat_end=3,
        total_pixels=4,
        outer_start=None,
        outer_end=None,
        spatial_dims=("lat", "lon"),
        full_spatial_shape=(2, 2),
        shard_spatial_shape=(1, 2),
        spatial_coords={},
        config_hash="abc",
        metadata={},
    )
    corrupt_global = np.array([0, -1, -1, 0, 0], dtype=np.int64)
    with pytest.raises(ValueError, match="before rebasing"):
        _extract_shard_csr_slice(corrupt_global, inf, total_pixels=4, expected_rows=1, fmt_label="Parquet")


def test_shard_output_path_is_idempotent_and_rejects_conflicts():
    spec = ShardSpec(0, 2)
    for name in ("result.parquet", "result"):
        path = shard_output_path(Path(name), spec)
        assert shard_output_path(path, spec) == path
        with pytest.raises(ValueError, match="conflicts"):
            shard_output_path(path, ShardSpec(1, 2))
