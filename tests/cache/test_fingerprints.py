from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import xarray as xr

import marine_extremes as mx
from marine_extremes import spool_cache
from marine_extremes.spool_cache import _files


def _write_v3_array(path: Path, chunks: dict[str, bytes]) -> None:
    (path / 'sst').mkdir(parents=True)
    (path / 'zarr.json').write_text('{"zarr_format":3,"node_type":"group"}')
    (path / 'sst' / 'zarr.json').write_text('{"zarr_format":3,"node_type":"array"}')
    for name, content in chunks.items():
        chunk = path / 'sst' / name
        chunk.parent.mkdir(parents=True, exist_ok=True)
        chunk.write_bytes(content)


def _zarr_identity(path: Path) -> str:
    return spool_cache._files([path], include_zarr_chunks=True)[0][2]


def test_r1_m04_zarr_dir_fingerprint_skips_chunk_files(tmp_path: Path) -> None:
    store = tmp_path / 'big.zarr'
    (store / 'sst' / 'c' / '0').mkdir(parents=True)
    (store / 'zarr.json').write_text('{"zarr_format": 3, "node_type": "group"}', encoding='utf-8')
    (store / 'sst' / 'zarr.json').write_text('{"zarr_format": 3, "node_type": "array"}', encoding='utf-8')
    for i in range(200):
        (store / 'sst' / 'c' / '0' / str(i)).write_bytes(b'x')
    fp1 = _files([store])
    assert len(fp1) == 1 and fp1[0][1] == 'zarr_meta_sha256'
    (store / 'sst' / 'c' / '0' / '999').write_bytes(b'y')
    fp2 = _files([store])
    assert fp2 == fp1
    (store / 'sst' / 'zarr.json').write_text('{"zarr_format": 3, "node_type": "array", "v": 2}', encoding='utf-8')
    fp3 = _files([store])
    assert fp3 != fp1


def test_r1_m16_float32_spool_handle_hash_distinct_from_float64(tmp_path: Path) -> None:
    time = pd.date_range('2000-01-01', periods=365, freq='D')
    da_f64 = xr.DataArray(np.full((365, 2, 2), 20.0 + 1e-08, dtype=np.float64), dims=('time', 'lat', 'lon'), coords={'time': time, 'lat': [0.0, 1.0], 'lon': [10.0, 11.0]}, name='sst')
    ref_f64 = xr.full_like(da_f64, 19.0, dtype=np.float64)
    base = mx.FixedBaseline(clim_data=ref_f64)
    r_direct = mx.detect(da_f64, baseline=base, working_dtype='auto')
    with mx.open_spool(da_f64, working_dtype='float32', spool_dir=tmp_path) as sp:
        r_spool = mx.detect(sp, baseline=base, working_dtype='auto')
    assert r_spool.metadata['experiment_hash'] != r_direct.metadata['experiment_hash']
    r_direct.close()
    r_spool.close()


def test_r2_03_v3_slash_chunk_overwrite_invalidates_identity(tmp_path: Path) -> None:
    _write_v3_array(tmp_path / 'v3.zarr', {'c/0/0/0': b'before'})
    before = _zarr_identity(tmp_path / 'v3.zarr')
    (tmp_path / 'v3.zarr' / 'sst' / 'c' / '0' / '0' / '0').write_bytes(b'after!')
    assert _zarr_identity(tmp_path / 'v3.zarr') != before


def test_r2_03_v2_chunk_and_variable_named_c_are_hashed(tmp_path: Path) -> None:
    root = tmp_path / 'v2.zarr'
    for variable in ('sst', 'c'):
        (root / variable).mkdir(parents=True)
        (root / variable / '.zarray').write_text('{"zarr_format":2}')
        (root / variable / '0.0').write_bytes(b'before')
    (root / '.zgroup').write_text('{"zarr_format":2}')
    before = _zarr_identity(root)
    (root / 'sst' / '0.0').write_bytes(b'after!')
    assert _zarr_identity(root) != before
    before = _zarr_identity(root)
    (root / 'c' / '0.0').write_bytes(b'after!')
    assert _zarr_identity(root) != before


def test_r2_03_overwrite_after_16384_chunks_invalidates_identity(tmp_path: Path) -> None:
    root = tmp_path / 'large.zarr'
    _write_v3_array(root, {'c/0': b'a', 'c/99999': b'b'})
    chunks = root / 'sst' / 'c'
    for i in range(1, 16384):
        (chunks / str(i)).hardlink_to(chunks / '0')
    before = _zarr_identity(root)
    (chunks / '99999').write_bytes(b'c')
    assert _zarr_identity(root) != before


@pytest.mark.parametrize('lazy', [False, True])
def test_r2_04_external_threshold_validity_attrs_change_baseline_identity(lazy: bool) -> None:
    threshold = xr.DataArray(np.full((2, 3), 20.0), dims=('lat', 'lon'), name='threshold')
    if lazy:
        threshold = threshold.chunk({})
    base = mx.FixedThreshold(threshold_high=threshold, climatology=10.0)
    before = spool_cache.baseline_identity(base, None)
    threshold.attrs['valid_range'] = [2, 30]
    assert spool_cache.baseline_identity(base, None) != before


def test_zarr_fingerprint_streams_independent_of_directory_order(tmp_path, monkeypatch):
    from contextlib import contextmanager

    store = tmp_path / "source.zarr"
    _write_v3_array(store, {"0": b"a", "1": b"b"})
    before = _zarr_identity(store)
    scandir = os.scandir

    @contextmanager
    def reversed_scan(path):
        with scandir(path) as entries:
            yield reversed(list(entries))

    monkeypatch.setattr(os, "scandir", reversed_scan)
    monkeypatch.setattr(os, "walk", lambda *a, **kw: pytest.fail("directory list"))
    monkeypatch.setattr(spool_cache, "sorted", lambda *a: pytest.fail("sorted file list"), raising=False)
    assert _zarr_identity(store) == before
    chunk = store / "sst" / "2"
    chunk.write_bytes(b"added")
    added = _zarr_identity(store)
    assert added != before
    chunk.write_bytes(b"modified")
    assert _zarr_identity(store) != added
    chunk.unlink()
    assert _zarr_identity(store) == before


@pytest.mark.parametrize("cycle", [False, True])
def test_zarr_fingerprint_tracks_linked_chunk_directory(tmp_path, cycle):
    store = tmp_path / "source.zarr"
    _write_v3_array(store, {"c/0": b"before"})
    chunks = (store / "sst" / "c").rename(tmp_path / "chunks")
    (store / "sst" / "c").symlink_to(chunks, target_is_directory=True)
    if cycle:
        (chunks / "back").symlink_to(store, target_is_directory=True)

    try:
        before = _zarr_identity(store)
        assert _zarr_identity(store) == before
        (chunks / "0").write_bytes(b"after!")
        assert _zarr_identity(store) != before
    except ValueError as exc:
        assert any(word in str(exc).lower() for word in ("symlink", "symbolic link", "cycle", "loop"))
