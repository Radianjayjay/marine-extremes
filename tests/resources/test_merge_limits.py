from __future__ import annotations

import numpy as np
import xarray as xr

import marine_extremes as mx
from marine_extremes.sharding import (
    merge_shards,
)
from tests.support.shards import _make_test_grid


def test_four_dimensional_subtiles_preserve_grids(tmp_path, monkeypatch):
    from marine_extremes.sharding import merge as sharding_mod

    da = _make_test_grid(n_lat=4, n_lon=4, seed=1201)
    b1 = mx.FixedBaseline("2000-01-01", "2002-12-31")
    # Bounded outer-aligned 4D copy (_MERGE_SLAB_BYTES tiny forces inner spatial sub-tiling)
    da_4d = xr.concat([da, da + 0.5], dim=xr.DataArray([0.0, 10.0], dims="depth", name="depth")).transpose(
        "time", "depth", "lat", "lon"
    )
    with mx.detect(da_4d, event="high", baseline=b1) as ref_4d:
        ref_4d_clim = ref_4d.clim.values.copy()
        ref_4d_int = ref_4d.intensity_ts.values.copy()
    nc4_base = tmp_path / "m4d.nc"
    shards_4d = []
    for i in range(2):
        with mx.detect(da_4d, event="high", baseline=b1, out=nc4_base, shard=f"{i}/2") as r4:
            shards_4d.append(r4.out_path)
    monkeypatch.setattr(sharding_mod, "_MERGE_SLAB_BYTES", 16 * 1024)
    merged_4d = merge_shards(shards_4d, tmp_path / "m4d_merged.nc")
    with mx.open(merged_4d) as got_4d:
        np.testing.assert_array_equal(got_4d.clim.values, ref_4d_clim)
        np.testing.assert_array_equal(got_4d.intensity_ts.values, ref_4d_int)


def test_csv_entries_bounded_fan_in_preserves_bytes(tmp_path, monkeypatch):
    from marine_extremes.sharding import merge as sharding_mod
    b1 = mx.FixedBaseline("2000-01-01", "2002-12-31")
    # Multi-pass bounded-fanin csv_entries merge (5 shards with fanin=2) matches single-process byte-exact
    da5 = _make_test_grid(n_lat=5, n_lon=4, seed=1205)
    ref_ce5 = tmp_path / "ref_ce5.csv"
    with mx.detect(da5, event="both", baseline=b1, out=ref_ce5, out_format="csv_entries"):
        pass
    ce5_base = tmp_path / "sh_ce5.csv"
    ce5_shards = []
    for i in range(5):
        with mx.detect(da5, event="both", baseline=b1, out=ce5_base, out_format="csv_entries", shard=f"{i}/5") as r_ce:
            ce5_shards.append(r_ce.out_path)
    monkeypatch.setattr(sharding_mod, "_CSV_MERGE_MAX_FANIN", 2)
    merged_ce5 = merge_shards(ce5_shards, tmp_path / "merged_ce5.csv")
    assert merged_ce5.read_bytes() == ref_ce5.read_bytes()
