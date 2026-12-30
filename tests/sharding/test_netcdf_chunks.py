from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import marine_extremes as mx
from marine_extremes.sharding import (
    merge_shards,
)
from tests.support.shards import _make_test_grid


class _RecordingVarProxy:
    """Delegating proxy around a netCDF4/zarr variable recording reads/writes."""

    def __init__(self, var, reads: list, writes: list):
        self._var = var
        self._reads = reads
        self._writes = writes

    def __getattr__(self, name):
        return getattr(self._var, name)

    def __getitem__(self, key):
        self._reads.append(key)
        return self._var[key]

    def __setitem__(self, key, value):
        self._writes.append((key, np.array(value, copy=True)))
        self._var[key] = value


@pytest.mark.parametrize("backend", ["netcdf", "zarr"])
def test_me13_copy_grid_var_shard_aligns_to_c0_c1_chunks_with_subtiles(tmp_path: Path, monkeypatch, backend: str) -> None:
    """ME-13: when c0*bytes_per_row > slab budget, keep outer step=c0 and sub-tile along c1."""
    from marine_extremes.sharding import merge as merge_mod
    from marine_extremes.sharding.validation import _ShardInfo

    src = tmp_path / f"src.{backend}"
    dst = tmp_path / f"dst.{backend}"
    shape = (12, 24, 5)
    src_shape = (3, 24, 5)
    chunks = (4, 4, 5)
    src_chunks = (3, 4, 5)
    rng = np.random.default_rng(1313)
    vals = rng.normal(size=shape).astype(np.float32)
    vals[7, 9, 2] = np.nan
    shard_vals = vals[5:8]

    if backend == "netcdf":
        import netCDF4

        with netCDF4.Dataset(src, "w") as ds:
            ds.createDimension("lat", src_shape[0])
            ds.createDimension("lon", src_shape[1])
            ds.createDimension("doy", src_shape[2])
            v = ds.createVariable("v", "f4", ("lat", "lon", "doy"), chunksizes=src_chunks, zlib=True, complevel=1)
            v[:] = shard_vals
        ds_dst = netCDF4.Dataset(dst, "w")
        ds_dst.createDimension("lat", shape[0])
        ds_dst.createDimension("lon", shape[1])
        ds_dst.createDimension("doy", shape[2])
        dv = ds_dst.createVariable("v", "f4", ("lat", "lon", "doy"), chunksizes=chunks, zlib=True, complevel=1)
        dv[:] = 0
        sv = netCDF4.Dataset(src, "r")["v"]
        reads: list = []
        writes: list = []
        pv = _RecordingVarProxy(dv, reads, writes)
        sv_proxy = _RecordingVarProxy(sv, reads, writes)
        src_handle = sv
    else:
        import zarr

        zg = zarr.open_group(src, mode="w")
        zg.create_array("v", shape=src_shape, chunks=src_chunks, dtype="f4")
        zg["v"][...] = shard_vals
        zd = zarr.open_group(dst, mode="w")
        zd.create_array("v", shape=shape, chunks=chunks, dtype="f4")
        zd["v"][...] = 0
        sv = zarr.open_group(src, mode="r")["v"]
        dv = zarr.open_group(dst, mode="r+")["v"]
        reads = []
        writes = []
        pv = _RecordingVarProxy(dv, reads, writes)
        sv_proxy = _RecordingVarProxy(sv, reads, writes)
        src_handle = sv

    # One float32 row across lon*doy = 120 elems = 480 bytes; c0=4 rows = 1920 bytes.
    # slab_budget=1000 < c0*row_bytes=1920 triggers the essential sub-tiling branch.
    monkeypatch.setattr(merge_mod, "_MERGE_SLAB_BYTES", 1000)

    try:
        inf = _ShardInfo(
            path=src,
            index=0,
            count=3,
            flat_start=0,
            flat_end=5 * 24,
            total_pixels=shape[0] * shape[1],
            outer_start=5,
            outer_end=8,
            spatial_dims=("lat", "lon"),
            full_spatial_shape=(shape[0], shape[1]),
            shard_spatial_shape=(3, shape[1]),
            spatial_coords={},
            config_hash="h",
            metadata={},
        )
        merge_mod._copy_grid_var_shard(
            sv_proxy,
            pv,
            inf,
            ("lat", "lon"),
            (shape[0], shape[1]),
            is_outer=True,
        )
    finally:
        if backend == "netcdf":
            del src_handle
            ds_dst.close()
            sv_ds = netCDF4.Dataset(src, "r")
            sv_ds.close()

    assert writes, "expected at least one write"
    # Every column slice must be aligned to c1=4 and sub-tiled at 12 columns (24 / 2).
    for key, block in writes:
        assert isinstance(key, tuple) and len(key) == 3
        rs, cs, ts = key
        assert ts == slice(None)
        assert isinstance(rs, slice) and isinstance(cs, slice)
        assert cs.start % 4 == 0 and cs.stop % 4 == 0
        assert (cs.stop - cs.start) == 12
        assert block.shape == (rs.stop - rs.start, cs.stop - cs.start, shape[2])
    # Shard [5, 8) starts unaligned: one short leading alignment strip (5 -> 8),
    # never a shrink of the outer stride below c0=4 for the aligned remainder.
    row_slices = [(k[0].start, k[0].stop) for k, _ in writes]
    unaligned = {(a, b) for a, b in row_slices if a % 4 != 0}
    assert unaligned == {(5, 8)}
    # Total rows written equals shard rows * subtiles.
    assert sum(b - a for a, b in row_slices) == 3 * 2

    # Bit-exact assembled result.
    if backend == "netcdf":
        with netCDF4.Dataset(dst, "r") as ds:
            got = np.asarray(ds["v"][:])
    else:
        got = np.asarray(zarr.open_group(dst, mode="r")["v"][...])
    np.testing.assert_array_equal(got[5:8], shard_vals)
    np.testing.assert_array_equal(got[:5], 0)
    np.testing.assert_array_equal(got[8:], 0)


def test_me13_chunk_aligned_netcdf_merge_matches_single_node(tmp_path: Path, monkeypatch) -> None:
    """Chunk-aligned NetCDF4 shard copy (even with forced small slabs) is bit-exact vs full run."""
    from marine_extremes.sharding import merge as merge_mod

    # Force chunk-subtiling/alignment code paths even for the small test grid.
    monkeypatch.setattr(merge_mod, "_MERGE_SLAB_BYTES", 512)
    monkeypatch.setenv("MX_MERGE_LOCAL_STAGE", "0")

    da = _make_test_grid(start="2000-01-01", end="2002-12-31", n_lat=9, n_lon=7, seed=707)
    base = mx.DetrendedBaseline(method="linear", start="2000-01-01", end="2001-12-31")
    ref_nc = tmp_path / "ref.nc"
    with mx.detect(
        da,
        event="both",
        baseline=base,
        return_clim=True,
        return_valid_count=True,
        return_intensity_ts=True,
        out=ref_nc,
    ) as ref:
        ref_df = ref.events.to_pandas()
        ref_offsets = ref.events.grid_offsets.copy()

    shard_nc = tmp_path / "sharded.nc"
    shard_count = 3
    for rank in range(shard_count):
        with mx.detect(
            da,
            event="both",
            baseline=base,
            return_clim=True,
            return_valid_count=True,
            return_intensity_ts=True,
            out=shard_nc,
            shard=(rank, shard_count),
        ):
            pass

    merged_nc = tmp_path / "merged.nc"
    merge_shards(str(tmp_path / "sharded.shard_*_of_0003.nc"), merged_nc)
    assert len(list(tmp_path.glob(".*merge*.tmp*"))) == 0
    assert not any(".tmp." in p.name for p in tmp_path.iterdir())

    with mx.open(ref_nc) as r_ref, mx.open(merged_nc) as r_got:
        pd.testing.assert_frame_equal(r_got.events.to_pandas(), ref_df, check_exact=True)
        np.testing.assert_array_equal(r_got.events.grid_offsets, ref_offsets)
        for attr in ("clim", "thresh_high", "thresh_low", "n_valid", "intensity_ts"):
            va = getattr(r_ref, attr).values
            vb = getattr(r_got, attr).values
            assert va.dtype == vb.dtype and va.shape == vb.shape
            np.testing.assert_array_equal(va, vb)


def test_codex_m2b_staging_inside_tmpdir_4d_slab_budget_and_hdf5_async_guard(tmp_path, monkeypatch):
    import types

    from marine_extremes.execution import _writer_hdf5_safe
    from marine_extremes.sharding import merge as merge_mod
    from marine_extremes.sharding.validation import _ShardInfo

    # P0 #1: mat / mat_detectc / netcdf sinks and netcdf clim_writer must never run async.
    for fmt in ("mat", "mat_detectc", "netcdf"):
        assert not _writer_hdf5_safe(types.SimpleNamespace(fmt=fmt), None, types.SimpleNamespace(spool=object()))
    assert not _writer_hdf5_safe(
        types.SimpleNamespace(fmt="parquet"),
        types.SimpleNamespace(_fmt="netcdf"),
        types.SimpleNamespace(spool=object()),
    )
    assert _writer_hdf5_safe(
        types.SimpleNamespace(fmt="parquet"),
        types.SimpleNamespace(_fmt="zarr"),
        types.SimpleNamespace(spool=None),
    )

    # P1 #2: local staging path must live strictly inside tmpdir (never a sibling like /.tmp.tmp...).
    fake_tmp = tmp_path / "local_tmp"
    fake_out_dir = tmp_path / "nfs_out"
    fake_tmp.mkdir()
    fake_out_dir.mkdir()
    p_in = fake_out_dir / "s0.nc"
    p_in.write_bytes(b"x" * 16)
    monkeypatch.setenv("MX_MERGE_LOCAL_STAGE", "1")
    monkeypatch.setattr(merge_mod.tempfile, "gettempdir", lambda: str(fake_tmp))
    orig_stat = merge_mod.os.stat

    def _fake_stat(p, *args, **kwargs):
        st = orig_stat(p, *args, **kwargs)
        if Path(p) not in (fake_tmp, fake_out_dir):
            return st
        dev = 111 if Path(p) == fake_tmp else 222
        return types.SimpleNamespace(st_dev=dev, st_size=st.st_size, st_mode=st.st_mode, st_mtime=st.st_mtime)

    monkeypatch.setattr(merge_mod.os, "stat", _fake_stat)
    staged = merge_mod._select_netcdf_staging_path(fake_out_dir / "merged.nc", [p_in])
    assert staged.parent == fake_tmp

    # P1 #3: 4D merge slab stays strictly <= _MERGE_SLAB_BYTES (64 MiB) for (8, 3600, 7200, 366) chunks=(1, 16, 64, 366).
    max_bytes = 0

    class _Fake4D:
        shape = (8, 3600, 7200, 366)
        dtype = np.dtype(np.float64)
        ndim = 4

        def chunking(self):
            return (1, 16, 64, 366)

        def __getitem__(self, idx):
            nonlocal max_bytes
            n_elems = 1
            for s, sz in zip(idx, self.shape, strict=True):
                n_elems *= sz if s == slice(None) else (s.stop - s.start)
            max_bytes = max(max_bytes, n_elems * 8)
            return np.zeros((1,), dtype=np.float64)

        def __setitem__(self, idx, val):
            pass

    inf = _ShardInfo(
        path=p_in,
        index=0,
        count=1,
        flat_start=0,
        flat_end=8 * 3600 * 7200,
        total_pixels=8 * 3600 * 7200,
        outer_start=0,
        outer_end=1,
        spatial_dims=("depth", "lat", "lon"),
        full_spatial_shape=(8, 3600, 7200),
        shard_spatial_shape=(1, 3600, 7200),
        spatial_coords={},
        config_hash="h",
        metadata={},
    )
    fake = _Fake4D()
    merge_mod._copy_grid_var_shard(fake, fake, inf, ("depth", "lat", "lon"), (8, 3600, 7200), True)
    assert 0 < max_bytes <= merge_mod._MERGE_SLAB_BYTES
