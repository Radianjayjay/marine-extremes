from __future__ import annotations

import json
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import xarray as xr
import yaml
import zarr

import marine_extremes as mx
from marine_extremes.io import zarr as zarr_mod
from marine_extremes.sharding import (
    init_zarr_output,
    merge_shards,
)
from tests.support.shards import _make_test_grid
from tests.support.synthetic import _daily_sst


def _run_zarr_region_shard_worker(args: tuple[str, str, int, int]) -> str:
    nc_in_str, conc_zarr_str, idx, count = args
    base = mx.FixedBaseline("2000-01-01", "2003-12-31")
    with mx.detect(
        nc_in_str,
        var="sst",
        event="both",
        baseline=base,
        return_clim=True,
        return_valid_count=True,
        return_intensity_ts=True,
        return_daily_category_ts=True,
        return_event_category_ts=True,
        out=conc_zarr_str,
        shard=f"{idx}/{count}",
        zarr_region=True,
    ) as sres:
        return str(sres.metadata["zarr_region_events_path"])


def _m2science_grid():
    return xr.DataArray(np.full((10, 2, 2), 2.0), dims=('time', 'j', 'i'), name='sst', coords={'time': xr.date_range('2001', periods=10), 'j': [0, 1], 'i': [1, 2], 'nav_lat': (('j', 'i'), [[13.0, 13.0], [14.0, 14.0]]), 'nav_lon': (('j', 'i'), [[-170.0, 120.0], [-170.0, 120.0]])})


@pytest.mark.parametrize("n_lat", [12, 10])
def test_zarr_init_and_concurrent_region_writes_bit_exact(tmp_path: Path, n_lat: int) -> None:
    da = _make_test_grid(n_lat=n_lat, n_lon=6, seed=707 + n_lat)
    nc_in = tmp_path / f"zarr_in_{n_lat}.nc"
    xr.Dataset({"sst": da}).to_netcdf(nc_in)

    base = mx.FixedBaseline("2000-01-01", "2003-12-31")
    ref_zarr = tmp_path / f"ref_{n_lat}.zarr"
    with mx.detect(
        nc_in,
        var="sst",
        event="both",
        baseline=base,
        return_clim=True,
        return_valid_count=True,
        return_intensity_ts=True,
        return_daily_category_ts=True,
        return_event_category_ts=True,
        out=ref_zarr,
    ) as ref:
        ref_df = ref.events.to_pandas()

    conc_zarr = tmp_path / f"conc_{n_lat}.zarr"
    init_zarr_output(
        nc_in,
        conc_zarr,
        shard_count=4,
        var="sst",
        event="both",
        baseline=base,
        return_clim=True,
        return_valid_count=True,
        return_intensity_ts=True,
        return_daily_category_ts=True,
        return_event_category_ts=True,
    )

    # Execute all 4 shards in separate spawned processes concurrently against the single pre-initialized Zarr store
    # (matches real HPC job arrays and avoids non-thread-safe in-process libhdf5/netCDF4 calls).
    ctx = mp.get_context("spawn")
    worker_args = [(str(nc_in), str(conc_zarr), idx, 4) for idx in range(4)]
    with ProcessPoolExecutor(max_workers=4, mp_context=ctx) as pool:
        ev_shard_paths = [Path(p) for p in pool.map(_run_zarr_region_shard_worker, worker_args)]

    with xr.open_zarr(ref_zarr, consolidated=False) as ds_ref, xr.open_zarr(conc_zarr, consolidated=False) as ds_got:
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

    # Companion per-shard events Parquets merge bit-exact with single-process run
    merged_ev = merge_shards(ev_shard_paths, tmp_path / f"conc_events_{n_lat}.parquet")
    with mx.open(merged_ev) as got_ev:
        pd.testing.assert_frame_equal(got_ev.events.to_pandas(), ref_df, check_exact=True)


def test_zarr_region_validates_dtype_and_shape_and_config_out_format(tmp_path: Path) -> None:
    from marine_extremes.config import init_zarr_from_config

    da = _make_test_grid(n_lat=8, n_lon=4, seed=1004)
    nc_in = tmp_path / "zr_val.nc"
    xr.Dataset({"sst": da}).to_netcdf(nc_in)
    base = mx.FixedBaseline("2000-01-01", "2003-12-31")

    # init_zarr_from_config honors out_format: zarr suffix alignment
    cfg_p = tmp_path / "zr_cfg.yaml"
    cfg_p.write_text(
        yaml.dump(
            {
                "data": str(nc_in),
                "var": "sst",
                "out": str(tmp_path / "aligned_store.nc"),
                "out_format": "zarr",
                "event": "high",
                "baseline": {"kind": "fixed", "start": "2000-01-01", "end": "2003-12-31"},
                "clim_dtype": "float64",
            }
        ),
        encoding="utf-8",
    )
    z_aligned = init_zarr_from_config(cfg_p, shard_count=2)
    assert z_aligned == tmp_path / "aligned_store.zarr" and z_aligned.is_dir()

    # Mismatched clim_dtype rejected before writing chunks
    with pytest.raises(ValueError, match="dtype"):
        mx.detect(
            nc_in, var="sst", event="high", baseline=base, clim_dtype="float32",
            out=z_aligned, shard="0/2", zarr_region=True,
        )
    # Mismatched detect_period shape rejected before writing chunks
    with pytest.raises(ValueError, match="shape"):
        mx.detect(
            nc_in, var="sst", event="high", baseline=base, detect_period=("2001-01-01", "2002-12-31"),
            out=z_aligned, shard="0/2", zarr_region=True,
        )


def test_zarr_region_baselines_metadata_and_coord_period_guards(tmp_path: Path) -> None:
    """Verify zarr_region with Moving/Detrended/FixedThreshold/region/float32, Parquet metadata, and strict guards."""
    da = _make_test_grid(n_lat=8, n_lon=4, seed=1103)
    reg = {"lat": [-20.0, 20.0]}

    # 1. Gridless init_zarr_output rejected
    with pytest.raises(ValueError, match="at least one grid output variable"):
        init_zarr_output(
            da,
            tmp_path / "gridless.zarr",
            shard_count=2,
            return_clim=False,
            return_intensity_ts=False,
            return_daily_category_ts=False,
            return_event_category_ts=False,
        )

    # 2. MovingBaseline + region + float32 + companion Parquet metadata + <var>/c pre-creation
    mov = mx.MovingBaseline(window_years=3, center=True, boundary="clamp")
    z_mov = init_zarr_output(
        da,
        tmp_path / "mov_reg.zarr",
        shard_count=2,
        event="both",
        baseline=mov,
        region=reg,
        clim_dtype="float32",
        intensity_dtype="float32",
        detect_period=("2001-01-01", "2002-12-31"),
    )
    assert (z_mov / "clim" / "c").is_dir()

    # Equal-length (730 days) shifted detect_period rejected by moving_years / det_time value check
    with pytest.raises(ValueError, match="detect_period|year"):
        mx.detect(
            da,
            event="both",
            baseline=mov,
            region=reg,
            clim_dtype="float32",
            intensity_dtype="float32",
            detect_period=("2002-01-01", "2003-12-31"),
            out=z_mov,
            shard="0/2",
            zarr_region=True,
        )
    # Shifted spatial region with same grid shape (4 lats) rejected
    with pytest.raises(ValueError, match="coordinate 'lat'"):
        mx.detect(
            da,
            event="both",
            baseline=mov,
            region={"lat": [-30.0, 0.0]},
            clim_dtype="float32",
            intensity_dtype="float32",
            detect_period=("2001-01-01", "2002-12-31"),
            out=z_mov,
            shard="0/2",
            zarr_region=True,
        )

    ev_shards = []
    for i in range(2):
        with mx.detect(
            da,
            event="both",
            baseline=mov,
            region=reg,
            clim_dtype="float32",
            intensity_dtype="float32",
            detect_period=("2001-01-01", "2002-12-31"),
            out=z_mov,
            shard=f"{i}/2",
            zarr_region=True,
        ) as r:
            ev_p = Path(r.metadata["zarr_region_events_path"])
            ev_shards.append(ev_p)
    # Companion Parquet must record out_format="parquet", and merged Parquet must strip zarr_region_events_path
    with mx.open(ev_shards[0]) as r_s0:
        assert r_s0.metadata["out_format"] == "parquet"
    merged_mov_ev = merge_shards(ev_shards, tmp_path / "mov_ev_merged.parquet")
    with mx.open(merged_mov_ev) as r_mev:
        assert "zarr_region_events_path" not in r_mev.metadata
    with mx.detect(
        da,
        event="both",
        baseline=mov,
        region=reg,
        clim_dtype="float32",
        intensity_dtype="float32",
        detect_period=("2001-01-01", "2002-12-31"),
    ) as ref_mov:
        with mx.open(z_mov) as got_mov:
            np.testing.assert_array_equal(got_mov.clim.values, ref_mov.clim.values)
            np.testing.assert_array_equal(got_mov.intensity_ts.values, ref_mov.intensity_ts.values)
        with mx.open(merged_mov_ev) as got_ev:
            pd.testing.assert_frame_equal(got_ev.events.to_pandas(), ref_mov.events.to_pandas(), check_exact=True)

    # 3. DetrendedBaseline and FixedThreshold zarr_region round-trip
    for tag, bl in (
        ("det", mx.DetrendedBaseline("linear", start="2000-01-01", end="2003-12-31")),
        ("fth", mx.FixedThreshold(threshold_high=24.0, climatology=18.0)),
    ):
        zp = init_zarr_output(da, tmp_path / f"zr_{tag}.zarr", shard_count=2, event="high", baseline=bl)
        for i in range(2):
            with mx.detect(da, event="high", baseline=bl, out=zp, shard=f"{i}/2", zarr_region=True):
                pass
        with mx.detect(da, event="high", baseline=bl) as ref_b, mx.open(zp) as got_b:
            np.testing.assert_array_equal(got_b.daily_category_ts.values, ref_b.daily_category_ts.values)
            if ref_b.trend is not None:
                np.testing.assert_array_equal(
                    got_b.trend["slope_per_step"].values, ref_b.trend["slope_per_step"].values
                )


def test_zarr_init_rejects_baseline_and_mask_path_collisions(tmp_path: Path) -> None:
    from marine_extremes.config import init_zarr_from_config

    da = _make_test_grid(n_lat=4, n_lon=2)
    collision = tmp_path / "baseline.zarr"
    da.to_dataset().to_zarr(collision)
    with pytest.raises((ValueError, FileExistsError)):
        init_zarr_output(
            da, collision, shard_count=2,
            baseline=mx.FixedBaseline("2000-01-01", "2003-12-31", clim_data=collision),
        )
    with xr.open_zarr(collision) as existing:
        assert "sst" in existing

    mask_store = tmp_path / "mask.zarr"
    da.isel(time=0, drop=True).rename("valid").to_dataset().to_zarr(mask_store)
    input_path = tmp_path / "input.nc"
    da.to_dataset().to_netcdf(input_path)
    cfg = tmp_path / "config.yaml"
    cfg.write_text(yaml.safe_dump({
        "data": str(input_path), "var": "sst", "out": str(mask_store),
        "event": "high", "baseline": {"kind": "fixed", "start": "2000-01-01", "end": "2003-12-31"},
        "mask": {"file": str(mask_store), "var": "valid"},
    }), encoding="utf-8")
    with pytest.raises((ValueError, FileExistsError)):
        init_zarr_from_config(cfg, shard_count=2)
    with xr.open_zarr(mask_store) as existing:
        assert "valid" in existing


def test_zarr_outputs_refuse_overwriting_threshold_source(tmp_path: Path) -> None:
    da = _make_test_grid(n_lat=4, n_lon=2)
    source = tmp_path / "threshold.zarr"
    (da.isel(time=0, drop=True) - 1).rename("limit").to_dataset().to_zarr(source)
    with xr.open_zarr(source) as ds:
        original = ds["limit"].values.copy()
        baseline = mx.FixedThreshold(threshold_high=ds["limit"], climatology=18.0)
        with pytest.raises((ValueError, FileExistsError)):
            with mx.detect(da, baseline=baseline, out=source):
                pass
    with xr.open_zarr(source) as ds:
        assert list(ds.data_vars) == ["limit"]
        np.testing.assert_array_equal(ds["limit"].values, original)


def test_zarr_reinit_rejects_stale_companion_shards(tmp_path: Path) -> None:
    da = _make_test_grid(n_lat=4, n_lon=2)
    base = mx.FixedBaseline("2000-01-01", "2003-12-31")
    zarr_path = init_zarr_output(da, tmp_path / "stale.zarr", shard_count=2, baseline=base)
    for i in range(2):
        with mx.detect(da, baseline=base, out=zarr_path, shard=f"{i}/2", zarr_region=True):
            pass
    with pytest.raises((ValueError, FileExistsError)):
        init_zarr_output(da, zarr_path, shard_count=2, baseline=base)


def test_zarr_region_rejects_different_baseline_and_shifted_time(tmp_path: Path) -> None:
    da = _make_test_grid(n_lat=4, n_lon=2)
    base = mx.FixedThreshold(threshold_high=24.0, climatology=18.0)
    zarr_path = init_zarr_output(da, tmp_path / "guards.zarr", shard_count=2, baseline=base)
    with pytest.raises(ValueError):
        mx.detect(da, baseline=mx.FixedThreshold(threshold_high=30.0, climatology=18.0),
                  out=zarr_path, shard="0/2", zarr_region=True)
    shifted = da.rename(time="valid_time").assign_coords(valid_time=pd.date_range("2010-01-01", periods=da.sizes["time"], freq="D"))
    with pytest.raises(ValueError):
        mx.detect(shifted, time_dim="valid_time", baseline=base, out=zarr_path, shard="0/2", zarr_region=True)


def test_zarr_init_and_workers_share_science_settings(tmp_path):
    from marine_extremes.config import init_zarr_from_config

    da = _make_test_grid(n_lat=4, n_lon=2)
    da.to_netcdf(tmp_path / "data.nc")
    (da.isel(time=0, drop=True) > 0).rename("keep").to_netcdf(tmp_path / "mask.nc")
    path = tmp_path / "config.yaml"
    cfg = {
        "data": str(tmp_path / "data.nc"), "out": str(tmp_path / "region.zarr"),
        "mask": {"file": str(tmp_path / "mask.nc"), "var": "keep"},
        "pctile_high": 95, "min_duration": 7, "working_dtype": "float32", "zarr_region": True,
    }
    path.write_text(yaml.safe_dump(cfg))
    init_zarr_from_config(path, shard_count=2)
    with mx.run_from_config(path, shard="0/2") as result:
        assert result.metadata["pctile_high"] == 0.95
    for change in ({"min_duration": 5}, {"pctile_high": 90}, {"mask": None}):
        path.write_text(yaml.safe_dump(cfg | change))
        with pytest.raises(ValueError, match="experiment mismatch"):
            mx.run_from_config(path, shard="1/2")
    assert not (tmp_path / "region.shard_0001_of_0002.parquet").exists()


def test_zarr_worker_precision_checked_before_writing(tmp_path):
    data = _make_test_grid(n_lat=4, n_lon=2).astype(np.float32)
    options = dict(working_dtype="float64", baseline=mx.FixedThreshold(threshold_high=24))
    out = init_zarr_output(data, tmp_path / "dtype.zarr", shard_count=2, events_dtype="float64", **options)
    with mx.open_spool(data, working_dtype="float32", cache_dir=tmp_path / "cache") as spool:
        with pytest.raises(ValueError, match="events_dtype"):
            mx.detect(spool, out=out, shard=(0, 2), zarr_region=True, events_dtype="float32", **options)
        assert not list(tmp_path.glob("*.parquet"))
        for rank in range(2):
            mx.detect(spool, out=out, shard=(rank, 2), zarr_region=True, **options).close()
    with mx.detect(data, **options) as expected, mx.open(out) as actual:
        xr.testing.assert_equal(actual.intensity_ts, expected.intensity_ts)


def test_zarr_workers_share_output_config_even_without_climatology(tmp_path):
    data = _make_test_grid(n_lat=4, n_lon=2)
    opts = dict(baseline=mx.FixedThreshold(threshold_high=24), zarr_region=True)
    out = init_zarr_output(data, tmp_path / "shared.zarr", shard_count=2, baseline=opts["baseline"])
    with pytest.raises(ValueError, match="clim_dtype"):
        mx.detect(data, **opts, out=out, shard=(0, 2), clim_dtype="float32")
    assert not list(tmp_path.glob("*.parquet"))
    for rank in range(2):
        mx.detect(data, **opts, out=out, shard=(rank, 2), return_clim=bool(rank)).close()
    with mx.detect(data, baseline=opts["baseline"]) as full:
        xr.testing.assert_equal(mx.open_shards(tmp_path).count_map(), full.events.count_map())


def test_region_workers_use_common_precision(tmp_path):
    x = _m2science_grid().astype('f4')
    ref = xr.full_like(x, 2.0 - 1e-08, dtype='f8')
    base = mx.FixedBaseline(clim_data=ref)
    out = mx.init_zarr_output(x, tmp_path / 'promoted.zarr', shard_count=2, baseline=base, working_dtype='auto')
    with pytest.raises(ValueError, match='experiment mismatch'):
        mx.detect(x, out=out, shard=(0, 2), zarr_region=True, baseline=base, working_dtype='float32')
    for i in range(2):
        with mx.detect(x, out=out, shard=(i, 2), zarr_region=True, baseline=base, working_dtype='auto') as result:
            assert result.metadata['working_dtype'] == 'float64'
            assert len(result.events) == 2


def test_f08_zarr_worker_hashes_only_own_shard(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    da = _daily_sst(n_lat=6, n_lon=2)
    base = mx.FixedBaseline('2000', '2002')
    store = tmp_path / 'sharded.zarr'
    mx.init_zarr_output(da, store, shard_count=3, baseline=base, return_clim=True)
    for idx in range(2):
        r = mx.detect(da, baseline=base, shard=f'{idx}/3', out=store, zarr_region=True, return_clim=True)
        r.close()
    hashed: list[Path] = []
    real_sha = zarr_mod.file_sha256

    def spy_sha(path: Path) -> str:
        hashed.append(Path(path))
        return real_sha(path)
    monkeypatch.setattr(zarr_mod, 'file_sha256', spy_sha)
    r2 = mx.detect(da, baseline=base, shard='2/3', out=store, zarr_region=True, return_clim=True)
    r2.close()
    assert hashed and all('shard_0002_of_0003' in p.name for p in hashed)
    hashed.clear()
    r1 = mx.detect(da, baseline=base, shard='1/3', out=store, zarr_region=True, return_clim=True, resume=True)
    assert r1.metadata.get('resumed') is True
    r1.close()
    assert len(hashed) == 1 and 'shard_0001_of_0003' in hashed[0].name


def test_f09_init_zarr_output_matches_detrended_replay_working_dtype(tmp_path: Path) -> None:
    da = _daily_sst(dtype=np.float32, trend=0.005)
    clim_path = tmp_path / 'detrended_clim.nc'
    ds_clim = mx.compute_climatology(da, baseline=mx.DetrendedBaseline(method='linear', start='2000', end='2002'), working_dtype='auto')
    assert ds_clim['seas'].dtype == np.float64
    assert ds_clim.attrs['trend_input_dtype'] == 'float32'
    ds_clim.to_netcdf(clim_path)
    ext = mx.ExternalClimatology(seas=clim_path, thresh_high=clim_path)
    store = tmp_path / 'replay.zarr'
    mx.init_zarr_output(da, store, shard_count=2, baseline=ext, return_intensity_ts=True, working_dtype='auto')
    root = zarr.open_group(str(store), mode='r')
    assert root.attrs['working_dtype'] == 'float32'
    r0 = mx.detect(da, baseline=ext, shard='0/2', out=store, zarr_region=True, return_intensity_ts=True, working_dtype='auto')
    r0.close()
    root_rw = zarr.open_group(str(store), mode='r+')
    root_rw.attrs['working_dtype'] = 'float64'
    meta = json.loads(root_rw.attrs['marine_extremes_metadata_json'])
    meta['working_dtype'] = 'float64'
    root_rw.attrs['marine_extremes_metadata_json'] = json.dumps(meta)
    with pytest.raises(ValueError, match='working_dtype'):
        mx.detect(da, baseline=ext, shard='1/2', out=store, zarr_region=True, return_intensity_ts=True, working_dtype='auto')
