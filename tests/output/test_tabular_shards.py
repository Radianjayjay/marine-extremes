from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import xarray as xr

import marine_extremes as mx
from marine_extremes.sharding import ShardSpec, merge_shards, shard_output_path
from tests.output.tabular_samples import TH, field
from tests.support.synthetic import make_grid


def test_detect_result_save_preserves_sharded_metadata_feather_and_parquet(tmp_path: Path) -> None:
    """DetectResult.save() to tabular formats preserves shard metadata so reopening keeps all events."""
    da = make_grid(n_years=4, n_lat=6, n_lon=4, seed=105).copy()
    da.values[180:195, 4, 1] += 6.0
    da.values[520:535, 5, 2] -= 6.0
    with mx.detect(da, event="both", shard=(1, 2)) as res:
        assert res.events is not None and len(res.events) > 0
        expected_n = len(res.events)
        assert res.metadata["shard_flat_start"] > 0

        for ext in ("feather", "parquet"):
            p = res.save(tmp_path / f"shard1.{ext}")
            with mx.open(p) as reopened:
                assert reopened.events is not None
                assert len(reopened.events) == expected_n
                assert reopened.metadata["shard_flat_start"] == res.metadata["shard_flat_start"]
                assert reopened.metadata["shard_outer_start"] == res.metadata["shard_outer_start"]
                assert reopened.metadata["shard_config_hash"] == res.metadata["shard_config_hash"]


@pytest.mark.parametrize(
    ("sources", "mask_ids", "should_reject"),
    [
        ((0, 0), (None, None), False),
        ((0, 0), (0, 0), False),
        ((0, 1), (None, None), True),
        ((0, 0), (0, 1), True),
    ],
)
def test_shards_require_matching_input_and_mask(
    tmp_path: Path, sources: tuple[int, int], mask_ids: tuple[int | None, int | None], should_reject: bool
) -> None:
    """Shard sets with matching shapes and dates still must share data and mask provenance."""
    from marine_extremes import FixedThreshold

    time = pd.date_range("2001-01-01", periods=8)
    data = xr.DataArray(
        np.full((8, 2, 2), 3.0),
        dims=("time", "lat", "lon"),
        coords={"time": time, "lat": [0.0, 1.0], "lon": [10.0, 11.0]},
        name="sst",
    )
    inputs = [tmp_path / f"input_{i}.nc" for i in range(2)]
    xr.Dataset({"sst": data}).to_netcdf(inputs[0])
    xr.Dataset({"sst": data * 0.0}).to_netcdf(inputs[1])
    masks = [
        xr.DataArray(np.ones(data.shape, dtype=bool), dims=data.dims, coords=data.coords),
        xr.DataArray(np.zeros(data.shape, dtype=bool), dims=data.dims, coords=data.coords),
    ]

    shard_paths = []
    for shard_idx, (source_idx, mask_idx) in enumerate(zip(sources, mask_ids, strict=True)):
        out_base = tmp_path / "set.parquet"
        kwargs = {"mask": masks[mask_idx]} if mask_idx is not None else {}
        with mx.detect(
            inputs[source_idx],
            baseline=FixedThreshold(threshold_high=2.0, climatology=0.0),
            shard=(shard_idx, 2),
            out=out_base,
            **kwargs,
        ) as result:
            shard_paths.append(result.out_path)

    if should_reject:
        with pytest.raises(ValueError):
            mx.open_shards(shard_paths)
        with pytest.raises(ValueError):
            mx.merge_shards(shard_paths, tmp_path / "merged.parquet")
    else:
        catalog = mx.open_shards(shard_paths)
        assert catalog is not None
        mx.merge_shards(shard_paths, tmp_path / "merged.parquet")


def test_g02_sharded_and_merged_catalogs(tmp_path):
    x = field("pixel", [7, 8]).expand_dims(depth=[0, 10], axis=1)
    base = tmp_path / "sharded.parquet"
    shards = []
    for i in range(2):
        with mx.detect(x, baseline=TH, out=base, shard=f"{i}/2"):
            pass
        shards.append(shard_output_path(base, ShardSpec(i, 2)))
    merged_path = tmp_path / "merged.parquet"
    merge_shards(shards, merged_path)

    for events in (mx.EventCatalog.open(merged_path), mx.open_shards(shards)):
        df = events.to_pandas()
        assert df.pixel_idx.tolist() == [0, 1, 2, 3]
        assert df.event_type.tolist() == ["high"] * 4
        assert events.spatial_columns["pixel"] == ("pixel", "coord_pixel_idx")
        np.testing.assert_array_equal(np.asarray(events.count_map()).ravel(), [1, 1, 1, 1])


def test_m42_shard_store_iter_chunks_protocol_and_spawn_env_refcount(tmp_path):
    import os
    from concurrent.futures import ThreadPoolExecutor

    from marine_extremes.streaming import _single_thread_spawn_env

    da = field("lat", [0.0, 1.0, 2.0, 3.0])
    out = tmp_path / "sharded.parquet"
    for i in range(2):
        with mx.detect(da, out=out, shard=(i, 2), baseline=TH):
            pass
    cat = mx.open_shards(sorted(tmp_path.glob("sharded.shard_*.parquet")))
    chunks = list(cat._store.iter_chunks(2, chunk_rows=1, columns=["duration"]))
    assert sum(c.num_rows for c in chunks) == 2
    assert all(c.column_names == ["duration"] for c in chunks)

    # Concurrent _single_thread_spawn_env must restore original env without clobbering.
    orig = os.environ.get("OPENBLAS_NUM_THREADS")
    os.environ["OPENBLAS_NUM_THREADS"] = "7"
    try:
        def enter_and_check(_: int) -> str:
            with _single_thread_spawn_env():
                return os.environ["OPENBLAS_NUM_THREADS"]

        with ThreadPoolExecutor(max_workers=4) as ex:
            seen = list(ex.map(enter_and_check, range(8)))
        assert seen == ["1"] * 8
        assert os.environ["OPENBLAS_NUM_THREADS"] == "7"
    finally:
        if orig is None:
            os.environ.pop("OPENBLAS_NUM_THREADS", None)
        else:
            os.environ["OPENBLAS_NUM_THREADS"] = orig
