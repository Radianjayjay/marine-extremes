from __future__ import annotations

from pathlib import Path

import numpy as np

from marine_extremes import streaming as streaming_mod
from tests.support.multifile import _write_custom_mf_file, _write_mf_grid


def test_probe_cache_is_context_aware_and_bounded(tmp_path: Path) -> None:
    aux = np.ones((2, 2))
    p0 = _write_mf_grid(tmp_path / "a1.nc", [0], static_vars={"aux": (("lat", "lon"), aux)})
    p1 = _write_mf_grid(tmp_path / "a2.nc", [1], static_vars={"aux": (("lat", "lon"), aux)})
    p_subset = _write_mf_grid(tmp_path / "subset.nc", [2])
    streaming_mod._PROBE_CACHE.clear()
    ds, _ = streaming_mod.open_path_dataset([p0, p1])
    ds.close()
    assert p1.resolve() in {Path(k[0]).resolve() for k in streaming_mod._PROBE_CACHE}
    # Different template schema must not accept cached extra-variable probe as compatible.
    res = streaming_mod._open_time_concatenated([p_subset, p1], mask_and_scale=True)
    if res is not None:
        res.close()
        raise AssertionError("stale probe accepted extra variable")
    # mask_and_scale is part of the probe cache key and must not mix decoded/raw probes.
    raw_p = _write_custom_mf_file(
        tmp_path / "packed.nc",
        [0, 1],
        [[[3, 3], [3, 3]], [[5, 5], [5, 5]]],
        var_dtype="i2",
        var_attrs={"scale_factor": 0.5},
    )
    streaming_mod._PROBE_CACHE.clear()
    ds_scaled, _ = streaming_mod.open_path_dataset([raw_p], mask_and_scale=True)
    ds_raw, _ = streaming_mod.open_path_dataset([raw_p], mask_and_scale=False)
    try:
        np.testing.assert_array_equal(ds_scaled["sst"].values[:, 0, 0], [1.5, 2.5])
        np.testing.assert_array_equal(ds_raw["sst"].values[:, 0, 0], [3, 5])
    finally:
        ds_scaled.close()
        ds_raw.close()
    assert streaming_mod._PROBE_CACHE_MAX_ENTRIES == 65536


def test_probe_time_budget_evicts_lru_and_skips_oversized_entries(monkeypatch):
    from collections import OrderedDict

    from marine_extremes.inputs import probe

    monkeypatch.setattr(probe, "_PROBE_CACHE", OrderedDict())
    monkeypatch.setattr(probe, "_probe_time_bytes", 0)
    monkeypatch.setattr(probe, "_PROBE_TIME_LIMIT", 16)
    for key in "aba":
        probe._probe_cache_put((key,), probe._FileProbe(key, np.zeros(1)))
    probe._probe_cache_put(("c",), probe._FileProbe("c", np.zeros(1)))
    probe._probe_cache_put(("d",), probe._FileProbe("d", np.zeros(3)))
    assert list(probe._PROBE_CACHE) == [("a",), ("c",)]
    assert probe._probe_time_bytes == 16
