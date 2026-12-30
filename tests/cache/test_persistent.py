from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import xarray as xr

import marine_extremes as mx
from marine_extremes import api as api_mod
from marine_extremes import runtime as runtime_mod
from marine_extremes import spool
from marine_extremes import streaming as streaming_mod
from marine_extremes.streaming import iter_spatial_tiles
from tests.support.synthetic import make_grid, make_sst_sic_grid


@pytest.fixture
def lazy_files(tmp_path):
    paths = [tmp_path / f"{i}.nc" for i in range(2)]
    data = make_grid(n_years=1, n_lat=4, n_lon=5)
    for i, path in enumerate(paths):
        data.isel(time=slice(i * 3, i * 3 + 3)).to_netcdf(path)
    return paths


def test_open_spool_reused_across_fixed_and_moving_baselines(tmp_path: Path, monkeypatch) -> None:
    """mx.open_spool reads once and serves both FixedBaseline and MovingBaseline with arbitrary tile sizes."""
    sst_da, _ = make_sst_sic_grid(start="2001-01-01", end="2005-12-31", n_lat=6, n_lon=4, seed=61)
    sic_vals = np.zeros(sst_da.shape, dtype=np.uint8)
    sic_vals[:, 0, :] = 80
    sic_da = xr.DataArray(sic_vals, dims=sst_da.dims, coords=sst_da.coords, name="sic")

    sst_nc = tmp_path / "sst_spool.nc"
    sic_nc = tmp_path / "sic_spool.nc"
    xr.Dataset({"sst": sst_da}).to_netcdf(sst_nc, encoding={"sst": {"zlib": True, "complevel": 2}})
    xr.Dataset({"sic": sic_da}).to_netcdf(sic_nc, encoding={"sic": {"dtype": "uint8", "_FillValue": 255}})

    with xr.open_dataset(sst_nc) as ds_s, xr.open_dataset(sic_nc, mask_and_scale=False) as ds_i:
        mask = mx.build_mask(
            data=ds_s["sst"],
            aux=ds_i["sic"],
            aux_max=15,
            aux_inclusive="left",
            aux_na_value=255,
            aux_nan_as_valid=True,
            valid_range=(-9.0, 60.0),
        )
        b_fixed = mx.FixedBaseline(start="2001-01-01", end="2004-12-31")
        b_mov = mx.MovingBaseline(window_years=3, center=True, boundary="clamp")

        with mx.detect(ds_s["sst"], event="both", baseline=b_fixed, mask=mask, working_dtype="float32") as ref_f:
            df_ref_f = ref_f.events.to_pandas()
        with mx.detect(ds_s["sst"], event="both", baseline=b_mov, mask=mask, working_dtype="float32") as ref_m:
            df_ref_m = ref_m.events.to_pandas()

        spool_root = tmp_path / "shared_spool"
        # Write spool with strip size 8, then read back with different tile sizes (5 and 10)
        monkeypatch.setattr("marine_extremes.api.estimate_max_tile_pixels", lambda *a, **k: 8)
        with mx.open_spool(
            ds_s["sst"], mask=mask, working_dtype="float32", spool_dir=spool_root
        ) as sp:
            assert not sp.closed
            assert len(list(spool_root.glob(".mx_spool_*"))) == 1

            # Passing mask/region again on SpoolHandle fails explicitly
            with pytest.raises(ValueError, match="already a SpoolHandle"):
                mx.detect(sp, mask=mask)


            with pytest.raises(ValueError, match="already a SpoolHandle"):
                mx.detect(sp, region={"lat": [-2.0, 2.0]})

            monkeypatch.setattr("marine_extremes.api.estimate_max_tile_pixels", lambda *a, **k: 5)
            clim_nc = tmp_path / "sp_clim.nc"
            with mx.detect(
                sp, event="both", baseline=b_fixed, working_dtype="float32",
                clim_out=clim_nc, return_valid_count=True, out=tmp_path / "sp_raw.parquet",
            ) as r_f:
                assert r_f.metadata["timing_breakdown"]["io_strategy"] == "transpose_spool"
                df_sp_f = r_f.events.to_pandas()

            monkeypatch.setattr("marine_extremes.api.estimate_max_tile_pixels", lambda *a, **k: 10)
            with mx.detect(
                sp, event="both", baseline=b_mov, working_dtype="float32",
                out=tmp_path / "sp_mov.parquet",
            ) as r_m:
                assert r_m.metadata["timing_breakdown"]["io_strategy"] == "transpose_spool"
                df_sp_m = r_m.events.to_pandas()

            # Spool stays alive until context exit
            assert len(list(spool_root.glob(".mx_spool_*"))) == 1

        monkeypatch.undo()
        assert sp.closed
        assert list(spool_root.glob(".mx_spool_*")) == []

        with pytest.raises(RuntimeError, match="already been closed"):
            mx.detect(sp)

        pd.testing.assert_frame_equal(df_sp_f, df_ref_f)
        pd.testing.assert_frame_equal(df_sp_m, df_ref_m)
        with xr.open_dataset(clim_nc) as ds_c:
            assert "seas" in ds_c and "n_valid" in ds_c


def test_open_spool_cache_key_includes_lazy_aux_mask_values(tmp_path: Path) -> None:
    """A cache created with one lazy auxiliary mask must not be reused for another."""
    from marine_extremes import FixedThreshold

    data = xr.DataArray(
        np.full((12, 4, 2), 3.0),
        dims=("time", "lat", "lon"),
        coords={"time": pd.date_range("2001-01-01", periods=12), "lat": np.arange(4.0), "lon": np.arange(2.0)},
        name="sst",
    )
    aux_path = tmp_path / "aux.nc"
    xr.Dataset({"qgood": xr.zeros_like(data), "qbad": xr.full_like(data, 10.0)}).to_netcdf(aux_path)
    cache_dir = tmp_path / "cache"

    counts = []
    cache_paths = []
    for field in ("qgood", "qbad"):
        with xr.open_dataset(aux_path) as ds:
            mask = mx.build_mask(aux=ds[field].rename("quality"), aux_max=5.0, aux_nan_as_valid=False)
            with mx.open_spool(data, mask=mask, cache_dir=cache_dir) as spool:
                cache_paths.append(spool.cache_path)
                with mx.detect(spool, baseline=FixedThreshold(threshold_high=2.0, climatology=0.0)) as result:
                    counts.append(len(result.events))

    assert counts[0] > 0
    assert counts[1] == 0
    assert cache_paths[0] != cache_paths[1]


@pytest.mark.l1
def test_persistent_cache_reopen_invalidation_and_corruption(tmp_path, monkeypatch):
    import subprocess
    import sys


    data = make_grid(n_years=5, n_lat=4, n_lon=4)
    path, cache = tmp_path / "data.nc", tmp_path / "cache"
    data.to_dataset(name="sst").to_netcdf(path)
    with mx.open_spool(path, cache_dir=cache, var="sst") as sp:
        assert not sp.cache_hit
        first = sp.cache_path
    assert first.is_dir()
    code = """import sys, marine_extremes as mx
with mx.open_spool(sys.argv[1], cache_dir=sys.argv[2], var="sst") as sp:
    assert sp.cache_hit
    with mx.detect(sp, event="both") as result:
        assert len(result.events)
"""
    subprocess.run([sys.executable, "-c", code, str(path), str(cache)], check=True)
    with monkeypatch.context() as m:
        m.setattr(spool, "_load_tile_2d", lambda *a, **kw: pytest.fail("hit read source"))
        m.setattr(spool, "check_spool_disk_space", lambda *a: pytest.fail("hit checked free space"))
        with mx.detect(path, cache_dir=cache, baseline=mx.MovingBaseline(window_years=3)) as r, mx.detect(
            data, baseline=mx.MovingBaseline(window_years=3)
        ) as ref:
            assert r.metadata["cache_hit"]
            pd.testing.assert_frame_equal(r.events.to_pandas(), ref.events.to_pandas(), check_exact=True)
    with mx.open_spool(path, cache_dir=cache, shard="1/2") as sp:
        assert sp.cache_path != first and not sp.cache_hit
    strip = next(first.glob("*.bin"))
    strip.write_bytes(b"bad")
    with pytest.raises(ValueError, match="strip"):
        mx.open_spool(path, cache_dir=cache)
    strip.unlink()
    with pytest.raises(ValueError, match="strip"):
        mx.open_spool(path, cache_dir=cache)
    (data + 2).to_dataset(name="sst").to_netcdf(path)
    with mx.open_spool(path, cache_dir=cache) as sp:
        assert sp.cache_path != first and not sp.cache_hit
    with pytest.raises(ValueError, match="cache_dir"):
        mx.detect(path, cache_dir=cache, io_strategy="tile")


def test_cache_mask_concurrent_build_and_abort(tmp_path, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier


    data = make_grid(n_years=4, n_lat=4, n_lon=4)
    mask = np.ones((4, 4), dtype=bool)
    def build():
        with mx.open_spool(data, cache_dir=tmp_path, mask=mask) as handle:
            return handle.cache_path

    with monkeypatch.context() as m:
        def fail(*args, **kwargs):
            raise RuntimeError("interrupted")
        m.setattr(spool, "_load_tile_2d", fail)
        with pytest.raises(RuntimeError, match="interrupted"):
            build()
    assert not list(tmp_path.iterdir())
    with monkeypatch.context() as m:
        barrier = Barrier(2)
        load = spool._load_tile_2d
        def concurrent(*args, **kwargs):
            barrier.wait(timeout=10)
            return load(*args, **kwargs)
        m.setattr(spool, "_load_tile_2d", concurrent)
        with ThreadPoolExecutor(2) as pool:
            first, second = pool.map(lambda _: build(), range(2))
    assert first == second and list(tmp_path.iterdir()) == [first]
    mask[0, 0] = False
    assert build() != first
    with mx.open_spool(data, mask=mask, cache_dir=tmp_path) as handle:
        assert handle.cache_hit
    data.values[20, 2, 1] += 1
    with mx.open_spool(data, mask=mask, cache_dir=tmp_path) as handle:
        assert not handle.cache_hit


def test_cache_identity_tracks_lazy_auxiliary_and_rules(tmp_path):
    data = make_grid(n_years=3, n_lat=4, n_lon=4)
    source = tmp_path / "aux.nc"
    data.to_dataset(name="quality").to_netcdf(source)

    def run(limit):
        with xr.open_dataset(source) as ds:
            mask = mx.build_mask(aux=ds.quality, aux_max=limit, aux_nan_as_valid=False)
            with mx.open_spool(data, mask=mask, cache_dir=tmp_path / "cache") as handle:
                return handle.cache_hit, handle.cache_path

    hit, first = run(20.0)
    assert not hit
    assert run(20.0) == (True, first)
    assert run(15.0)[1] != first
    (data + 1).to_dataset(name="quality").to_netcdf(source)
    assert run(20.0)[1] != first
    with xr.open_dataset(source) as ds, pytest.raises(ValueError, match="lazy input"):
        mx.open_spool(ds.quality, cache_dir=tmp_path / "cache")


def test_persistent_strips_fit_sequential_read_cache(tmp_path, monkeypatch):

    data = make_grid(n_years=3, n_lat=6, n_lon=8)
    cap = data.sizes["time"] * 4 * 16
    monkeypatch.setattr(spool, "_MAX_CACHED_STRIP_BYTES", cap)
    with mx.open_spool(data, cache_dir=tmp_path, working_dtype="float32") as sp:
        assert all(p.stat().st_size <= cap for _, _, p in sp.spool._strips)
        reads = []
        load = sp.spool._read_strip

        def read(path, *args):
            reads.append(path)
            return load(path, *args)

        monkeypatch.setattr(sp.spool, "_read_strip", read)
        pieces = [
            sp.spool.read_tile(tile, None, dtype=sp.tile_dtype)
            for tile in iter_spatial_tiles(sp.spatial_dims, sp.spatial_shape, 8)
        ]
        assert len(reads) == len(set(reads)) == 3
        np.testing.assert_array_equal(np.vstack(pieces), data.values.astype("float32").reshape(-1, 48).T)


def test_cache_read_only_hit_and_source_change_during_build(tmp_path, monkeypatch):

    data = make_grid(n_years=2, n_lat=4, n_lon=4)
    cache = tmp_path / "cache"
    with mx.open_spool(data, cache_dir=cache) as sp:
        first = sp.cache_path
    with monkeypatch.context() as m:
        m.setattr(spool.tempfile, "mkdtemp", lambda *a, **kw: pytest.fail("read-only cache hit tried to write"))
        with mx.open_spool(data, cache_dir=cache) as sp:
            assert sp.cache_hit
    with mx.open_spool(data, cache_dir=cache, working_dtype="float32") as sp:
        assert sp.cache_hit and sp.cache_path == first
    with mx.open_spool(data, cache_dir=cache, working_dtype="float64") as sp:
        assert sp.cache_path != first
    with mx.open_spool(data, cache_dir=cache, region={"lat": [float(data.lat[0]), float(data.lat[1])]}) as sp:
        assert sp.cache_path != first
    before = set(cache.iterdir())
    load = spool._load_tile_2d

    def mutate(*args, **kwargs):
        block = load(*args, **kwargs)
        data.values[0, 1, 1] += 1
        return block

    monkeypatch.setattr(spool, "_load_tile_2d", mutate)
    data.values[0, 1, 1] += 1
    with pytest.raises(ValueError, match="changed during"):
        mx.open_spool(data, cache_dir=cache)
    assert set(cache.iterdir()) == before


def test_loaded_dataarray_survives_source_removal_and_keeps_overwrite_guard(tmp_path):
    data = make_grid(n_years=3, n_lat=4, n_lon=4)
    source = tmp_path / "loaded.nc"
    data.rename("sst").to_netcdf(source)
    loaded = xr.load_dataarray(source)
    source.unlink()

    with mx.detect(loaded, out=tmp_path / "events.parquet") as result:
        assert result.out_path.exists()
    clim = mx.compute_climatology(loaded)
    assert "seas" in clim
    with mx.open_spool(loaded, cache_dir=tmp_path / "cache") as spool:
        spool_clim = mx.compute_climatology(spool)
        assert "seas" in spool_clim

    # When the original source path still exists, output must not overwrite it.
    data.rename("sst").to_netcdf(source)
    guarded = xr.load_dataarray(source)
    with pytest.raises(ValueError, match="overlaps input dataset"):
        mx.detect(guarded, out=source)


def test_multifile_spool_cache_identity_invalidation_and_overwrite_guard(tmp_path):

    data = make_grid(n_years=3, n_lat=4, n_lon=4)
    mid = data.sizes["time"] // 2
    p0, p1 = tmp_path / "part0.nc", tmp_path / "part1.nc"
    data.isel(time=slice(0, mid)).to_dataset(name="sst").to_netcdf(p0)
    data.isel(time=slice(mid, None)).to_dataset(name="sst").to_netcdf(p1)
    cache = tmp_path / "cache"
    streaming_mod._PROBE_CACHE.clear()

    with mx.open_spool([p0, p1], var="sst", cache_dir=cache) as sp:
        assert not sp.cache_hit
        first = sp.cache_path
    assert first.is_dir()
    with mx.open_spool([p0, p1], var="sst", cache_dir=cache) as sp:
        assert sp.cache_hit
        assert sp.cache_path == first

    changed = data.isel(time=slice(mid, None)).copy()
    changed.values[0, 1, 1] += 3.0
    changed.to_dataset(name="sst").to_netcdf(p1)
    with mx.open_spool([p0, p1], var="sst", cache_dir=cache) as sp:
        assert not sp.cache_hit
        assert sp.cache_path != first

    for target in (p0, p1):
        with pytest.raises(ValueError, match="overlaps input dataset"):
            mx.detect([p0, p1], var="sst", out=target)
    ds, _ = streaming_mod.open_path_dataset([p0, p1])
    try:
        for target in (p0, p1):
            with pytest.raises(ValueError, match="overlaps input dataset"):
                mx.detect(ds["sst"], out=target)
    finally:
        ds.close()

    # Distinct backend variable renamed to the same DataArray name must not collide in cache_dir.
    q0, q1 = tmp_path / "two0.nc", tmp_path / "two1.nc"
    xr.Dataset({"sst": data.isel(time=slice(0, mid)), "other": data.isel(time=slice(0, mid)) + 5.0}).to_netcdf(q0)
    xr.Dataset({"sst": data.isel(time=slice(mid, None)), "other": data.isel(time=slice(mid, None)) + 5.0}).to_netcdf(q1)
    ds2, _ = streaming_mod.open_path_dataset([q0, q1])
    try:
        with mx.open_spool(ds2["sst"], cache_dir=cache) as sp_sst:
            p_sst = sp_sst.cache_path
        with mx.open_spool(ds2["other"].rename("sst"), cache_dir=cache) as sp_other:
            assert not sp_other.cache_hit
            assert sp_other.cache_path != p_sst
    finally:
        ds2.close()


@pytest.mark.parametrize("load", [True, False])
def test_multifile_protects_all_sources_after_load_or_chunk(lazy_files, load):
    from marine_extremes.streaming import open_path_dataset

    with open_path_dataset(lazy_files)[0] as ds:
        da = ds.sst.load() if load else ds.sst.chunk(time=2)
        with pytest.raises(ValueError, match="overlaps input dataset"):
            mx.detect(da, out=lazy_files[1])


@pytest.mark.parametrize("first", [True, False])
def test_cache_distinguishes_mask_and_scale(tmp_path, lazy_files, first):
    from marine_extremes.streaming import open_path_dataset

    for path in lazy_files:
        with xr.open_dataset(path) as ds:
            data = ds.sst.load().fillna(0)
        data.attrs["scale_factor"] = np.float32(2)
        data.to_netcdf(path)
    for decode in (first, not first):
        with open_path_dataset(lazy_files, mask_and_scale=decode)[0] as ds:
            with mx.open_spool(ds.sst, cache_dir=tmp_path / "cache") as handle:
                assert not handle.cache_hit
                np.testing.assert_array_equal(np.fromfile(handle.spool._strips[0][2], handle.tile_dtype),
                                              ds.sst.values.ravel())


@pytest.mark.parametrize("transpose", [False, True])
def test_cropped_masked_cache_reuse(tmp_path, lazy_files, transpose):
    from marine_extremes.streaming import open_path_dataset

    with open_path_dataset(lazy_files)[0] as ds:
        data = ds.sst.isel(lat=slice(1, 4), lon=slice(1, 4))
        if transpose:
            data = data.transpose("lon", "lat", "time")
        mask = np.eye(3, dtype=bool)
        mask[0] = False
        for hit in (False, True):
            with mx.open_spool(data, mask=mask, cache_dir=tmp_path / "cache") as handle:
                assert handle.cache_hit == hit
                actual = np.fromfile(handle.spool._strips[0][2], handle.tile_dtype)
                np.testing.assert_array_equal(actual, np.where(mask, data.transpose("time", ...), np.nan).ravel())


@pytest.mark.parametrize("limit", ["handles", "cpus", "child"])
def test_serial_spool_limits(lazy_files, monkeypatch, limit):
    import multiprocessing


    monkeypatch.setenv("MX_SPOOL_WORKERS", "2")
    if limit == "handles":
        monkeypatch.setattr(runtime_mod, "_max_open_spool_handles", lambda: 1)
        monkeypatch.setattr(api_mod, "estimate_max_tile_pixels", lambda *args, **kwargs: 5)
    elif limit == "cpus":
        monkeypatch.setenv("SLURM_CPUS_PER_TASK", "1")
        monkeypatch.setenv("RAYON_NUM_THREADS", "4")
    else:
        monkeypatch.setattr(multiprocessing.current_process(), "name", "SpawnProcess-1")
    monkeypatch.setattr(spool, "ProcessPoolExecutor", lambda **kwargs: pytest.fail("expected batched reader"))
    with mx.open_spool(lazy_files) as handle:
        assert handle.spool._strips
