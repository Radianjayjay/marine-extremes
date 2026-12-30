from __future__ import annotations

from concurrent.futures import Future

import numpy as np
import pytest
import xarray as xr

import marine_extremes as mx
from marine_extremes import runtime, spool


def _m4perfplan_grid():
    values = (np.arange(64 * 3 * 4) % 60).astype('i2').reshape(64, 3, 4)
    values[11:22] = 78
    values[25:27] = -1
    values[42:46] = -2
    return xr.DataArray(values, dims=('time', 'lat', 'lon'), name='sst', coords={'time': xr.date_range('2001', periods=64), 'lat': [1, 2, 3], 'lon': [101, 102, 103, 104]}, attrs={'valid_range': np.array([1, 80], 'i2'), '_Unsigned': 'true', '_FillValue': np.int16(-1), 'scale_factor': np.float32(0.25), 'add_offset': np.float32(5)})


@pytest.fixture(scope='module')
def inputs(tmp_path_factory):
    root = tmp_path_factory.mktemp('packed')
    result = {}
    for n in (1, 2, 64):
        paths = [root / f'set{n}-{n - i:02}.nc' for i in range(n)]
        for i, path in enumerate(paths):
            _m4perfplan_grid()[i * 64 // n:(i + 1) * 64 // n].to_netcdf(path, encoding={'sst': {'zlib': True, 'chunksizes': (1, 3, 4)}})
        result[n] = paths[0] if n == 1 else paths[::-1]
    return result


def test_serial_fallback_and_worker_error(inputs, tmp_path, monkeypatch):
    monkeypatch.setenv('MX_SPOOL_WORKERS', '2')
    monkeypatch.setattr(runtime, 'pool_cpu_count', lambda: 1)
    assert 'unguarded' in mx.plan(inputs[2]).io_reason
    monkeypatch.setattr(runtime, 'pool_cpu_count', lambda: 2)

    def unavailable(**kwargs):
        raise OSError('spawn unavailable')
    monkeypatch.setattr(spool, 'ProcessPoolExecutor', unavailable)
    with mx.detect(inputs[2]) as result:
        assert result.metadata['io_workers'] == 1 and 'spawn unavailable' in result.metadata['io_reason']

    class BrokenReader:

        def __init__(self, **kwargs):
            pass

        def submit(self, fn, task):
            future = Future()
            future.set_exception(OSError('corrupt first slab'))
            return future

        def shutdown(self, **kwargs):
            pass
    monkeypatch.setattr(spool, 'ProcessPoolExecutor', BrokenReader)
    for strategy in ('preread', 'transpose_spool'):
        with pytest.raises(OSError, match='corrupt first slab'):
            mx.detect(inputs[2], io_strategy=strategy, spool_dir=tmp_path)
    assert not list(tmp_path.iterdir())
