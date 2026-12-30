from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pytest
import xarray as xr

import marine_extremes as mx
from marine_extremes.sharding import (
    ShardSpec,
    compute_shard_spatial_bounds,
    init_zarr_output,
    merge_shards,
    shard_output_path,
)
from tests.support.shards import _make_test_grid


@pytest.mark.parametrize("baseline_kind", ["fixed", "moving"])
def test_sharded_parquet_and_clim_out_bit_exact_parity(tmp_path: Path, baseline_kind: str) -> None:
    da = _make_test_grid(n_lat=10, n_lon=6, seed=101 if baseline_kind == "fixed" else 202)
    nc_in = tmp_path / f"input_{baseline_kind}.nc"
    xr.Dataset({"sst": da}).to_netcdf(nc_in, encoding={"sst": {"zlib": True, "complevel": 1}})

    if baseline_kind == "fixed":
        base: mx.FixedBaseline | mx.MovingBaseline = mx.FixedBaseline(start="2000-01-01", end="2003-12-31")
    else:
        base = mx.MovingBaseline(window_years=3, center=True, boundary="clamp")

    ref_pq = tmp_path / f"ref_{baseline_kind}.parquet"
    ref_clim = tmp_path / f"ref_{baseline_kind}_clim.nc"
    with mx.detect(
        nc_in,
        var="sst",
        event="both",
        baseline=base,
        return_valid_count=True,
        out=ref_pq,
        clim_out=ref_clim,
        working_dtype="float32",
    ) as ref:
        ref_df = ref.events.to_pandas()
        ref_offsets = ref.events.grid_offsets.copy()
        ref_summary = ref.events.summary()
        ref_sel_0 = ref.events.sel(lat=float(da.lat[2]), lon=float(da.lon[2]))
        ref_sel_1 = ref.events.sel(lat=float(da.lat[8]), lon=float(da.lon[2]))

    shard_base_pq = tmp_path / f"sharded_{baseline_kind}.parquet"
    shard_base_clim = tmp_path / f"sharded_{baseline_kind}_clim.nc"
    for i in range(4):
        with mx.detect(
            nc_in,
            var="sst",
            event="both",
            baseline=base,
            return_valid_count=True,
            out=shard_base_pq,
            clim_out=shard_base_clim,
            working_dtype="float32",
            io_strategy="transpose_spool" if i % 2 == 0 else "tile",
            spool_dir=tmp_path / f"spool_{baseline_kind}_{i}",
            shard=f"{i}/4",
        ) as sres:
            assert sres.metadata["shard_index"] == i
            assert sres.metadata["shard_count"] == 4
            assert sres.out_path == shard_output_path(shard_base_pq, ShardSpec(i, 4))

    merged_pq = tmp_path / f"merged_{baseline_kind}.parquet"
    merged_clim = tmp_path / f"merged_{baseline_kind}_clim.nc"
    glob_pat = str(tmp_path / f"sharded_{baseline_kind}.shard_*_of_0004.parquet")
    direct = mx.open_shards(sorted(tmp_path.glob("*.shard_*.parquet"), reverse=True))
    assert not merged_pq.exists() and direct.is_disk_backed
    np.testing.assert_array_equal(direct.grid_offsets, ref_offsets)
    pd.testing.assert_frame_equal(direct.to_pandas(), ref_df, check_exact=True)
    assert direct.summary() == ref_summary
    pd.testing.assert_frame_equal(direct.isel(lat=2, lon=2), ref_sel_0, check_exact=True)
    pd.testing.assert_frame_equal(direct.sel(lat=float(da.lat[8]), lon=float(da.lon[2])), ref_sel_1, check_exact=True)
    np.testing.assert_array_equal(direct.count_map().values.ravel(), np.diff(ref_offsets))
    assert sum(len(t) for t in direct.iter_chunks(17)) == len(ref_df)
    out_p = merge_shards(glob_pat, merged_pq, clim_out=merged_clim)
    assert out_p == merged_pq
    assert merged_clim.exists()

    with mx.open(merged_pq) as got:
        assert "shard_index" not in got.metadata
        pd.testing.assert_frame_equal(got.events.to_pandas(), ref_df, check_exact=True)
        np.testing.assert_array_equal(got.events.grid_offsets, ref_offsets)
        assert got.events.summary() == ref_summary
        pd.testing.assert_frame_equal(
            got.events.sel(lat=float(da.lat[2]), lon=float(da.lon[2])), ref_sel_0, check_exact=True
        )
        pd.testing.assert_frame_equal(
            got.events.sel(lat=float(da.lat[8]), lon=float(da.lon[2])), ref_sel_1, check_exact=True
        )

    with xr.open_dataset(ref_clim) as ds_ref, xr.open_dataset(merged_clim) as ds_got:
        assert set(ds_got.data_vars) == set(ds_ref.data_vars)
        for v in ds_ref.data_vars:
            a, b = ds_ref[v].values, ds_got[v].values
            assert a.dtype == b.dtype and a.shape == b.shape
            if np.issubdtype(a.dtype, np.floating):
                mask_fin = np.isfinite(a) | np.isfinite(b)
                if np.any(mask_fin):
                    assert float(np.max(np.abs(a[mask_fin] - b[mask_fin]))) == 0.0
                np.testing.assert_array_equal(np.isnan(a), np.isnan(b))
            else:
                np.testing.assert_array_equal(a, b)


def test_sharded_netcdf_full_grids_and_events_bit_exact_parity(tmp_path: Path) -> None:
    da = _make_test_grid(n_lat=10, n_lon=5, seed=404)
    base = mx.DetrendedBaseline(method="linear", start="2000-01-01", end="2003-12-31")

    ref_nc = tmp_path / "ref_full.nc"
    with mx.detect(
        da,
        event="both",
        baseline=base,
        return_clim=True,
        return_valid_count=True,
        return_intensity_ts=True,
        return_daily_category_ts=True,
        return_event_category_ts=True,
        out=ref_nc,
    ) as ref:
        ref_df = ref.events.to_pandas()
        ref_offsets = ref.events.grid_offsets.copy()

    shard_nc = tmp_path / "sharded_full.nc"
    for i in range(4):
        with mx.detect(
            da,
            event="both",
            baseline=base,
            return_clim=True,
            return_valid_count=True,
            return_intensity_ts=True,
            return_daily_category_ts=True,
            return_event_category_ts=True,
            out=shard_nc,
            shard=(i, 4),
        ):
            pass

    merged_nc = tmp_path / "merged_full.nc"
    merge_shards(str(tmp_path / "sharded_full.shard_*_of_0004.nc"), merged_nc)

    with mx.open(ref_nc) as r_ref, mx.open(merged_nc) as r_got:
        pd.testing.assert_frame_equal(r_got.events.to_pandas(), ref_df, check_exact=True)
        np.testing.assert_array_equal(r_got.events.grid_offsets, ref_offsets)
        for attr in (
            "clim",
            "thresh_high",
            "thresh_low",
            "n_valid",
            "intensity_ts",
            "intensity_high_ts",
            "intensity_low_ts",
            "daily_category_ts",
            "event_category_ts",
        ):
            va = getattr(r_ref, attr).values
            vb = getattr(r_got, attr).values
            assert va.dtype == vb.dtype and va.shape == vb.shape
            np.testing.assert_array_equal(va, vb)
        assert r_ref.trend is not None and r_got.trend is not None
        for tv in r_ref.trend.data_vars:
            np.testing.assert_array_equal(r_ref.trend[tv].values, r_got.trend[tv].values)


def test_sharded_feather_csv_flat_split_and_delete_shards(tmp_path: Path) -> None:
    # Small outer dim (n_lat=2 < 4 shards) exercises flat-split fallback!
    da = _make_test_grid(n_lat=2, n_lon=8, seed=505)
    b0 = compute_shard_spatial_bounds(da.shape[1:], ShardSpec(0, 4))
    assert not b0.is_outer_aligned and (b0.flat_start, b0.flat_end) == (0, 4)

    with mx.detect(da, event="both", baseline=("2000-01-01", "2003-12-31")) as ref:
        ref_df = ref.events.to_pandas()
        ref_offsets = ref.events.grid_offsets.copy()

    for ext in (".parquet", ".feather", ".csv", ".nc"):
        base_out = tmp_path / f"flat{ext}"
        shard_paths = []
        for i in range(4):
            with mx.detect(
                da,
                event="both",
                baseline=("2000-01-01", "2003-12-31"),
                out=base_out,
                shard=f"{i}/4",
            ) as sres:
                assert sres.out_path is not None
                shard_paths.append(sres.out_path)
        merged = tmp_path / f"flat_merged{ext}"
        merge_shards(shard_paths, merged, delete_shards=True)
        for sp in shard_paths:
            assert not sp.exists()
        with mx.open(merged) as got:
            if ext == ".csv":
                ref_csv = tmp_path / "flat_ref.csv"
                with mx.detect(da, event="both", baseline=("2000-01-01", "2003-12-31"), out=ref_csv):
                    pass
                assert merged.read_bytes() == ref_csv.read_bytes()
                pd.testing.assert_frame_equal(
                    got.events.to_pandas(), ref_df, check_dtype=False, check_exact=False, rtol=1e-12, atol=1e-12
                )
            else:
                pd.testing.assert_frame_equal(got.events.to_pandas(), ref_df, check_exact=True)
                if ext in (".parquet", ".nc"):
                    np.testing.assert_array_equal(got.events.grid_offsets, ref_offsets)


def test_sharded_open_spool_and_compute_climatology_parity(tmp_path: Path) -> None:
    da = _make_test_grid(n_lat=8, n_lon=4, seed=606)
    base = mx.FixedBaseline("2000-01-01", "2003-12-31")
    ref_clim = mx.compute_climatology(da, baseline=base, return_valid_count=True)
    with mx.detect(da, event="high", baseline=base, working_dtype="float32") as ref_det:
        ref_df = ref_det.events.to_pandas()

    clim_parts = []
    pq_base = tmp_path / "spool_sharded.parquet"
    for i in range(4):
        c_i = mx.compute_climatology(da, baseline=base, return_valid_count=True, shard=f"{i}/4")
        assert c_i.attrs["shard_index"] == i and c_i.attrs["shard_count"] == 4
        clim_parts.append(c_i)
        with mx.open_spool(da, working_dtype="float32", spool_dir=tmp_path / f"sp_{i}", shard=f"{i}/4") as sp:
            assert sp.spatial_shape == (2, 4)
            with mx.detect(sp, event="high", baseline=base, working_dtype="float32", out=pq_base):
                pass

    clim_cat = xr.concat(clim_parts, dim="lat")
    np.testing.assert_array_equal(clim_cat["seas"].values, ref_clim["seas"].values)
    np.testing.assert_array_equal(clim_cat["n_valid"].values, ref_clim["n_valid"].values)

    merged = merge_shards(str(tmp_path / "spool_sharded.shard_*_of_0004.parquet"), tmp_path / "spool_merged.parquet")
    with mx.open(merged) as got:
        pd.testing.assert_frame_equal(got.events.to_pandas(), ref_df, check_exact=True)


def test_flat_split_netcdf_zarr_full_grid_parity_and_4d_open_spool_bounds(tmp_path: Path) -> None:
    """Flat-split NetCDF/Zarr merges preserve all grids bit-exact and 4D open_spool spools only shard pixels."""
    da = _make_test_grid(n_lat=3, n_lon=4, seed=1104)
    base = mx.FixedBaseline("2000-01-01", "2003-12-31")
    with mx.detect(da, event="both", baseline=base, return_valid_count=True) as ref:
        ref_df = ref.events.to_pandas()
        ref_clim = ref.clim.values.copy()
        ref_int = ref.intensity_ts.values.copy()
        ref_cat = ref.daily_category_ts.values.copy()

    # n_lat=3 < 5 shards forces flat-split across both NetCDF and Zarr
    for ext in ("nc", "zarr"):
        out_base = tmp_path / f"flat5.{ext}"
        shards = []
        for i in range(5):
            with mx.detect(da, event="both", baseline=base, return_valid_count=True, out=out_base, shard=f"{i}/5") as r:
                assert r.metadata["shard_outer_start"] is None
                shards.append(r.out_path)
        merged = merge_shards(shards, tmp_path / f"flat5_merged.{ext}")
        with mx.open(merged) as got:
            pd.testing.assert_frame_equal(got.events.to_pandas(), ref_df, check_exact=True)
            np.testing.assert_array_equal(got.clim.values, ref_clim)
            np.testing.assert_array_equal(got.intensity_ts.values, ref_int)
            np.testing.assert_array_equal(got.daily_category_ts.values, ref_cat)

    # 4D (time, depth=2, lat=3, lon=4) with shard="1/4" (flat-split: 6 of 24 pixels)
    da_4d = xr.concat([da, da + 0.5], dim=xr.DataArray([0.0, 10.0], dims="depth", name="depth")).transpose(
        "time", "depth", "lat", "lon"
    )
    with mx.open_spool(da_4d, working_dtype="float32", spool_dir=tmp_path / "sp4d", shard="1/4") as sp:
        assert sp.shard_bounds is not None and not sp.shard_bounds.is_outer_aligned
        spooled_px = sum(hi - lo for lo, hi, _ in sp.spool._strips)
        assert spooled_px == sp.shard_bounds.n_pixels == 6
        with mx.detect(sp, event="both", baseline=base, working_dtype="float32") as r4:
            assert r4.events is not None


def test_direct_shard_empty_middle_and_cross_boundary(tmp_path: Path) -> None:
    da = _make_test_grid(n_lat=6, n_lon=4)
    da.values[:, 2:4, :] = np.nan
    for i in range(3):
        with mx.detect(da, event="both", shard=(i, 3), out=tmp_path / "out.parquet"):
            pass
    cat = mx.open_shards(tmp_path)
    assert cat.isel(lat=2, lon=1).empty
    pos = int(cat.grid_offsets[8])
    assert 0 < pos < len(cat)
    pd.testing.assert_frame_equal(
        cat._slice_rows(pos - 1, pos + 1), cat.to_pandas().iloc[pos - 1:pos + 1].reset_index(drop=True)
    )


def test_persistent_full_spool_rebased_for_zarr_shards(tmp_path: Path) -> None:
    da = _make_test_grid(n_lat=8, n_lon=5, seed=972)
    options = dict(event="both", return_valid_count=True, return_intensity_ts=False, return_daily_category_ts=False)
    path = init_zarr_output(da, tmp_path / "shared.zarr", shard_count=2, **options)
    with mx.detect(da, **options) as ref, mx.open_spool(da, cache_dir=tmp_path / "cache") as handle:
        assert len(handle.spool._strips) == 1  # both shards share this strip
        for i in (1, 0):
            with mx.detect(handle, shard=(i, 2), out=path, zarr_region=True, **options):
                pass
        with xr.open_zarr(path, consolidated=False) as got:
            for name in ("clim", "thresh_high", "thresh_low", "n_valid"):
                np.testing.assert_array_equal(got[name].values, getattr(ref, name).values)
        cat = mx.open_shards(str(tmp_path / "shared.shard_*.parquet"))
        pd.testing.assert_frame_equal(cat.to_pandas(), ref.events.to_pandas(), check_exact=True)
        with mx.detect(handle, **options) as again:
            np.testing.assert_array_equal(again.events.grid_offsets, ref.events.grid_offsets)


def test_direct_shards_without_footer_indexes_and_bad_coordinates(tmp_path):


    da = _make_test_grid(n_lat=6, n_lon=4)
    paths = []
    for i in range(2):
        with mx.detect(da, shard=(i, 2), out=tmp_path / "out.parquet") as result:
            path = result.out_path
        paths.append(path)
        table = pq.read_table(path)
        raw = pq.read_metadata(path).metadata[b"marine_extremes_meta"]
        pq.write_table(table.replace_schema_metadata({b"marine_extremes_meta": raw}), path, row_group_size=7)

    with mx.detect(da) as ref:
        direct = mx.open_shards(paths[::-1])
        assert direct.summary(chunk_rows=9) == ref.events.summary()
        np.testing.assert_array_equal(direct.grid_offsets, ref.events.grid_offsets)
    meta = json.loads(raw)
    meta["spatial_shape"][1] += 1
    pq.write_table(table.replace_schema_metadata({b"marine_extremes_meta": json.dumps(meta).encode()}), path)
    with pytest.raises(ValueError, match="coordinate shape"):
        mx.open_shards(paths)
    with pytest.raises(ValueError, match="coordinate shape"):
        mx.merge_shards(paths, tmp_path / "merged.parquet")


def test_full_cache_external_baseline_and_climatology_shard(tmp_path):
    da = _make_test_grid(n_lat=6, n_lon=4)
    climate = da + 0.25
    with mx.open_spool(climate, cache_dir=tmp_path / "cache") as handle:
        for source in (climate, handle):
            base = mx.FixedBaseline("2000-01-01", "2003-12-31", clim_data=source)
            with mx.detect(da, baseline=base, shard="1/2") as res:
                if source is climate:
                    expected = res.events.to_pandas()
                    curves = res.clim.values.copy()
                else:
                    pd.testing.assert_frame_equal(res.events.to_pandas(), expected, check_exact=True)
                    np.testing.assert_array_equal(res.clim.values, curves)
            ds = mx.compute_climatology(da, baseline=base, shard="1/2")
            np.testing.assert_array_equal(ds.seas.values, curves)
            np.testing.assert_array_equal(ds.lat.values, da.lat.values[3:])


def test_bracketed_shard_directory_is_literal_with_plain_sibling(tmp_path: Path) -> None:
    da = _make_test_grid(n_lat=4, n_lon=2)
    base = mx.FixedThreshold(threshold_high=24.0, climatology=18.0)
    literal = tmp_path / "[A]"
    plain = tmp_path / "A"
    literal.mkdir()
    plain.mkdir()
    paths = []
    for i in range(2):
        with mx.detect(da, baseline=base, out=literal / "events.parquet", shard=f"{i}/2") as result:
            paths.append(result.out_path)
        mx.detect(da, baseline=mx.FixedThreshold(threshold_high=30.0, climatology=18.0),
                  out=plain / "events.parquet", shard=f"{i}/2")
    by_path = mx.open_shards(paths)
    by_directory = mx.open_shards(literal)
    assert len(by_path) > 0
    assert by_directory.summary() == by_path.summary()


def test_spool_rounding_changes_experiment_identity(tmp_path):
    data = xr.DataArray(
        np.full((12, 2), 1.0 + 1e-9), dims=("time", "cell"),
        coords={"time": pd.date_range("2001-01-01", periods=12)},
    )
    base = mx.FixedThreshold(threshold_high=1)
    paths = []
    for rank, dtype in enumerate(("float32", "float64")):
        with mx.open_spool(data, working_dtype=dtype, cache_dir=tmp_path / "cache") as spool:
            with mx.detect(
                spool, working_dtype="float64", shard=(rank, 2), out=tmp_path / "mixed.parquet", baseline=base,
            ) as part:
                assert len(part.events) == rank
                paths.append(part.out_path)
    with pytest.raises(ValueError, match="config hash mismatch"):
        mx.open_shards(paths)


def test_external_climatology_full_domain_with_region_and_shards(tmp_path: Path) -> None:
    t = pd.date_range("2001-01-01", periods=8)
    da = xr.DataArray(
        np.full((8, 4, 2), 2.0, dtype=np.float64),
        dims=("time", "lat", "lon"),
        coords={"time": t, "lat": [0.0, 1.0, 2.0, 3.0], "lon": [5.0, 6.0]},
        name="sst",
    )
    seas = xr.zeros_like(da)
    thresh_high = seas + 1.0
    thresh_low = seas - 1.0
    region = {"lat": [1.0, 2.0]}

    # Full-domain ExternalClimatology (both single and dual thresholds)
    base_full = mx.ExternalClimatology(seas, thresh_high=thresh_high, thresh_low=thresh_low)
    with mx.detect(da, event="both", baseline=base_full, region=region) as ref:
        ref_df = ref.events.to_pandas()
        assert len(ref_df) == 4

    shards = []
    for sh in ("0/2", "1/2"):
        with mx.detect(da, event="both", baseline=base_full, region=region, shard=sh, out=tmp_path / "ext.parquet") as part:
            assert len(part.events) == 2
            shards.append(part.out_path)
    merged = merge_shards(shards, tmp_path / "ext_merged.parquet")
    with mx.open(merged) as got:
        pd.testing.assert_frame_equal(got.events.to_pandas(), ref_df, check_exact=True)

    # Normal control: pre-cropped ExternalClimatology matching the region also works with shards.
    cropped = mx.ExternalClimatology(
        seas.sel(lat=slice(1.0, 2.0)), thresh_high=thresh_high.sel(lat=slice(1.0, 2.0))
    )
    with mx.detect(da, baseline=cropped, region=region, shard="0/2") as part0:
        assert len(part0.events) == 2

    # Full-domain detrended ExternalClimatology from compute_climatology also works with region + shards.
    t_long = pd.date_range("2000-01-01", "2002-12-31", freq="D")
    rng = np.random.default_rng(77)
    da_long = xr.DataArray(
        20.0 + rng.normal(0.0, 1.0, size=(len(t_long), 4, 2)),
        dims=("time", "lat", "lon"),
        coords={"time": t_long, "lat": [0.0, 1.0, 2.0, 3.0], "lon": [5.0, 6.0]},
        name="sst",
    )
    clim_ds = mx.compute_climatology(da_long, baseline=mx.DetrendedBaseline("linear"))
    ext_det = mx.ExternalClimatology.from_dataset(clim_ds)
    with mx.detect(da_long, baseline=ext_det, region=region) as ref_det:
        ref_det_df = ref_det.events.to_pandas()
    det_shards = []
    for sh in ("0/2", "1/2"):
        with mx.detect(
            da_long, baseline=ext_det, region=region, shard=sh, out=tmp_path / "det_ext.parquet"
        ) as part:
            det_shards.append(part.out_path)
    with mx.open(merge_shards(det_shards, tmp_path / "det_ext_merged.parquet")) as got_det:
        pd.testing.assert_frame_equal(got_det.events.to_pandas(), ref_det_df, check_exact=True)
