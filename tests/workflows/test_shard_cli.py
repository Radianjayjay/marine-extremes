from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import xarray as xr
import yaml

import marine_extremes as mx
from marine_extremes.config import main as run_cli_main
from marine_extremes.sharding import (
    main_merge,
    merge_shards,
    parse_shard,
)
from tests.support.shards import _clear_hpc_env, _make_test_grid


def test_cli_shard_merge_and_zarr_region_end_to_end(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _clear_hpc_env(monkeypatch)
    da = _make_test_grid(n_lat=8, n_lon=4, seed=909)
    nc_in = tmp_path / "cli_in.nc"
    xr.Dataset({"sst": da}).to_netcdf(nc_in)

    # 1. Parquet + clim_out via marine-extremes-run --shard + marine-extremes-merge
    out_pq = tmp_path / "cli_ev.parquet"
    out_clim = tmp_path / "cli_clim.nc"
    cfg_pq = tmp_path / "cfg_pq.yaml"
    cfg_pq.write_text(
        yaml.dump(
            {
                "data": str(nc_in),
                "var": "sst",
                "out": str(out_pq),
                "clim_out": str(out_clim),
                "event": "both",
                "baseline": {"kind": "fixed", "start": "2000-01-01", "end": "2003-12-31"},
            }
        ),
        encoding="utf-8",
    )

    for i in range(2):
        run_cli_main([str(cfg_pq), "--shard", f"{i}/2"])

    merged_pq = tmp_path / "cli_merged.parquet"
    merged_clim = tmp_path / "cli_merged_clim.nc"
    main_merge(
        [
            str(tmp_path / "cli_ev.shard_*_of_0002.parquet"),
            "-o",
            str(merged_pq),
            "--clim-out",
            str(merged_clim),
            "--delete-shards",
        ]
    )
    assert merged_pq.exists() and merged_clim.exists()
    assert list(tmp_path.glob("cli_ev.shard_*")) == []
    assert list(tmp_path.glob("cli_clim.shard_*")) == []

    with mx.detect(da, event="both", baseline=("2000-01-01", "2003-12-31")) as ref:
        ref_df = ref.events.to_pandas()
    with mx.open(merged_pq) as got:
        pd.testing.assert_frame_equal(got.events.to_pandas(), ref_df, check_exact=True)

    # 2. Zarr --init-zarr --shards 2 + --shard auto --zarr-region (simulated Slurm array)
    out_zarr = tmp_path / "cli_region.zarr"
    cfg_zarr = tmp_path / "cfg_zarr.yaml"
    cfg_zarr.write_text(
        yaml.dump(
            {
                "data": str(nc_in),
                "var": "sst",
                "out": str(out_zarr),
                "event": "high",
                "baseline": {"kind": "fixed", "start": "2000-01-01", "end": "2003-12-31"},
            }
        ),
        encoding="utf-8",
    )
    run_cli_main([str(cfg_zarr), "--init-zarr", "--shards", "2"])
    assert out_zarr.is_dir()

    monkeypatch.setenv("SLURM_ARRAY_TASK_COUNT", "2")
    monkeypatch.setenv("SLURM_ARRAY_TASK_MIN", "0")
    for i in range(2):
        monkeypatch.setenv("SLURM_ARRAY_TASK_ID", str(i))
        run_cli_main([str(cfg_zarr), "--shard", "auto", "--zarr-region"])

    with mx.detect(da, event="high", baseline=("2000-01-01", "2003-12-31")) as ref_hi:
        with xr.open_zarr(out_zarr, consolidated=False) as ds_z:
            np.testing.assert_array_equal(ds_z["clim"].values, ref_hi.clim.values)
            np.testing.assert_array_equal(ds_z["daily_category_ts"].values, ref_hi.daily_category_ts.values)


def test_zarr_string_coords_reversed_lat_mask_and_cli_slurm_guards(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify Zarr string coords, _coords_equal mixed str dtypes, reversed-lat sharded mask, sparse Slurm, CLI guards."""
    from marine_extremes.sharding.validation import _coords_equal

    # 1. _coords_equal mixed string dtypes (object vs <U)
    assert _coords_equal(np.array(["A", "B"], dtype=object), np.array(["A", "B"], dtype="<U4"))

    # 2. Zarr string spatial coords shard merge
    da = _make_test_grid(n_lat=6, n_lon=4, seed=1105)
    base = mx.FixedBaseline("2000-01-01", "2003-12-31")
    da_str = xr.DataArray(
        da.values[:, :4, 0],
        dims=("time", "station"),
        coords={"time": da.coords["time"].values, "station": ["S1", "Station_Two", "S3", "Station_Four"]},
        name="sst",
    )
    with mx.detect(da_str, event="both", baseline=base) as ref_str:
        ref_str_df = ref_str.events.to_pandas()
        ref_str_clim = ref_str.clim.values.copy()
    z_str_base = tmp_path / "str_z.zarr"
    for i in range(2):
        with mx.detect(da_str, event="both", baseline=base, out=z_str_base, shard=f"{i}/2"):
            pass
    merged_z_str = merge_shards(str(tmp_path / "str_z.shard_*_of_0002.zarr"), tmp_path / "str_z_merged.zarr")
    with mx.open(merged_z_str) as got_z_str:
        pd.testing.assert_frame_equal(got_z_str.events.to_pandas(), ref_str_df, check_exact=True)
        np.testing.assert_array_equal(got_z_str.clim.values, ref_str_clim)

    # 3. Reversed-latitude mask (in-memory DataArray AND file-backed LazyMask) + permuted station mask
    mask_vals = np.ones((da.sizes["lat"], da.sizes["lon"]), dtype=bool)
    mask_vals[1, :] = False  # ascending lat index 1 masked
    mask_rev_da = xr.DataArray(
        mask_vals[::-1, :],
        dims=("lat", "lon"),
        coords={"lat": da.coords["lat"].values[::-1], "lon": da.coords["lon"].values},
        name="m",
    )
    mask_rev_nc = tmp_path / "mask_rev.nc"
    mask_rev_da.to_dataset(name="m").to_netcdf(mask_rev_nc)
    with xr.open_dataset(mask_rev_nc) as ds_mrev:
        lazy_rev = mx.build_mask(mask=ds_mrev["m"])
        assert isinstance(lazy_rev, mx.LazyMask)
        for m_label, m_obj in (("da", mask_rev_da), ("lazy", lazy_rev)):
            with mx.detect(da, event="both", baseline=base, mask=m_obj) as ref_m:
                ref_m_df = ref_m.events.to_pandas()
                ref_m_clim = ref_m.clim.values.copy()
            nc_m = tmp_path / f"rev_{m_label}.nc"
            shards_m = []
            for i in range(2):
                with mx.detect(da, event="both", baseline=base, mask=m_obj, out=nc_m, shard=f"{i}/2") as r_m:
                    shards_m.append(r_m.out_path)
            merged_m = merge_shards(shards_m, tmp_path / f"rev_{m_label}_merged.nc")
            with mx.open(merged_m) as got_m:
                pd.testing.assert_frame_equal(got_m.events.to_pandas(), ref_m_df, check_exact=True)
                np.testing.assert_array_equal(got_m.clim.values, ref_m_clim)

    # Non-reversed permuted station mask matches unsharded detect bit-exact
    perm_mask = xr.DataArray(
        np.array([True, False, True, True], dtype=bool),
        dims=("station",),
        coords={"station": ["S3", "S1", "Station_Four", "Station_Two"]},
    )
    with mx.detect(da_str, event="both", baseline=base, mask=perm_mask) as ref_pm:
        ref_pm_df = ref_pm.events.to_pandas()
    pm_base = tmp_path / "perm_st.parquet"
    pm_shards = []
    for i in range(2):
        with mx.detect(da_str, event="both", baseline=base, mask=perm_mask, out=pm_base, shard=f"{i}/2") as r_pm:
            pm_shards.append(r_pm.out_path)
    merged_pm = merge_shards(pm_shards, tmp_path / "perm_st_merged.parquet")
    with mx.open(merged_pm) as got_pm:
        pd.testing.assert_frame_equal(got_pm.events.to_pandas(), ref_pm_df, check_exact=True)

    # 4. Sparse Slurm job array rejected explicitly
    _clear_hpc_env(monkeypatch)
    monkeypatch.setenv("SLURM_ARRAY_TASK_ID", "2")
    monkeypatch.setenv("SLURM_ARRAY_TASK_MIN", "0")
    monkeypatch.setenv("SLURM_ARRAY_TASK_MAX", "5")
    monkeypatch.setenv("SLURM_ARRAY_TASK_STEP", "1")
    monkeypatch.setenv("SLURM_ARRAY_TASK_COUNT", "3")
    with pytest.raises(ValueError, match="Non-contiguous/sparse Slurm"):
        parse_shard("auto")

    # 5. CLI guards: --shards without --init-zarr, and --init-zarr combined with --shard/--zarr-region
    dummy_cfg = tmp_path / "dummy.yaml"
    dummy_cfg.write_text("data: x.nc\n", encoding="utf-8")
    with pytest.raises(SystemExit) as exc1:
        run_cli_main([str(dummy_cfg), "--shards", "4"])
    assert exc1.value.code == 2
    with pytest.raises(SystemExit) as exc2:
        run_cli_main([str(dummy_cfg), "--init-zarr", "--shards", "4", "--shard", "0/4"])
    assert exc2.value.code == 2
