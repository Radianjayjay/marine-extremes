from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

import marine_extremes as mx
from marine_extremes import runtime, spool
from marine_extremes import runtime as runtime_mod
from marine_extremes import streaming as streaming_mod

OPTIONS = dict(
    baseline=mx.FixedThreshold(0), return_clim=False, return_intensity_ts=True, return_daily_category_ts=False
)


def test_reader_uses_one_allowance(monkeypatch):
    mib = 1024 ** 2
    da = SimpleNamespace(_in_memory=False, encoding={'_mx_source_paths': [Path('a.nc')]}, sizes={'time': 128}, nbytes=128 * mib)
    opened = SimpleNamespace(da=da, source_file_count=128, time_dim='time')
    monkeypatch.setenv('MX_SPOOL_WORKERS', '8')
    monkeypatch.setattr(runtime, 'pool_cpu_count', lambda: 8)
    monkeypatch.setattr(spool, 'detect_compressed_fullframe_netcdf', lambda *_: False)
    monkeypatch.setattr(Path, 'read_text', lambda self: '0 0')
    resources = {'avail_bytes': 4096 * mib, 'hard_cap_bytes': 512 * mib}
    assert spool.direct_reader_limits(opened, 4096 * mib, da.nbytes, resources=resources)[:2] == (1, 0)
    resources['hard_cap_bytes'] = 4096 * mib
    assert spool.direct_reader_limits(opened, 512 * mib, da.nbytes, resources=resources)[:2] == (1, 0)
    workers, steps, _ = spool.direct_reader_limits(opened, 900 * mib, da.nbytes, resources=resources)
    assert workers == 2 and steps > 0
    assert 256 + workers * (256 + 8 * steps) <= 900


@pytest.mark.parametrize(("auto_limit", "expected"), [(10 * 2**30, 2**29), (64 * 2**20, 64 * 2**20)])
def test_save_tile_budget_skips_event_dirs_and_caps(tmp_path, grid, monkeypatch, auto_limit, expected):
    seen = {}

    def fake_estimate(mem_bytes, *args, **kwargs):
        seen.update(mem_bytes=mem_bytes, args=args)
        return 4

    monkeypatch.setattr(streaming_mod, "estimate_max_tile_pixels", fake_estimate)
    monkeypatch.setattr(runtime_mod, "parse_memory_limit", lambda spec: auto_limit if spec == "auto" else 2**29)
    with mx.detect(grid, **OPTIONS) as result:
        result.save(tmp_path / "copy.zarr")
    assert seen["args"][0] == 0  # n_event_dirs: save() streams events instead of detecting them
    assert seen["mem_bytes"] == expected
    assert (tmp_path / "copy.zarr").is_dir()
