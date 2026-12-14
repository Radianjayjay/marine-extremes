"""Check a full OISST run against two spatial shards, optionally across installations.

Use a fresh writable directory. Run 'single' with each installation, 'part0'
and 'part1' with the candidate, then 'direct' and 'verify'. To test Zarr,
run 'zinit' once, 'z0' and 'z1' concurrently, then 'zverify'. Supply the
same --cache-dir to reuse one full-grid cache. See README.
"""

from __future__ import annotations

import argparse
import json
import resource
import socket
import sys
import time
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import pyarrow as pa
import xarray as xr

import marine_extremes as mx


def compare(reference: Path, candidate: Path, *, shards: bool = False, zarr: bool = False) -> None:
    """Compare decoded columns, CSR offsets, and every grid variable in bounded chunks."""
    with ExitStack() as stack:
        left = stack.enter_context(mx.open(reference.with_suffix(".parquet"))).events
        if shards:
            start = time.perf_counter()
            right = mx.open_shards(str(candidate) + ".shard_*_of_0002.parquet")
            opened = time.perf_counter()
            point = {d: n // 2 for d, n in zip(right.spatial_dims, right.spatial_shape, strict=True)}
            frame = right.isel(**point)
            print(
                json.dumps(dict(open_sec=opened - start, point_sec=time.perf_counter() - opened, events=len(right))),
                flush=True,
            )
            assert frame.equals(left.isel(**point))
            assert right.summary() == left.summary()
            xr.testing.assert_equal(right.count_map(), left.count_map())
        else:
            right = stack.enter_context(mx.open(candidate.with_suffix(".parquet"))).events
        np.testing.assert_array_equal(left.grid_offsets, right.grid_offsets)
        for dim in left.spatial_dims:
            np.testing.assert_array_equal(left.spatial_coords[dim], right.spatial_coords[dim])
        compare_events(left, right)
        if not shards or zarr:
            compare_grids(reference, candidate, zarr)
        print(json.dumps(dict(reference=str(reference), events=len(left), parity=True)), flush=True)


def compare_events(left, right) -> None:
    batches = (batch for table in right.iter_chunks() for batch in table.to_batches())
    y = None
    rows = 0
    for x in (batch for table in left.iter_chunks() for batch in table.to_batches()):
        while x.num_rows:
            if y is None or not y.num_rows:
                y = next(batches)
            if not x.schema.equals(y.schema):
                raise ValueError("Event schema differs")
            n = min(x.num_rows, y.num_rows)
            for name, u, v in zip(x.schema.names, x.slice(0, n).columns, y.slice(0, n).columns, strict=True):
                if pa.types.is_floating(u.type) and not u.null_count and not v.null_count:
                    equal = u.to_numpy().tobytes() == v.to_numpy().tobytes()
                else:
                    equal = u.equals(v)
                if not equal:
                    raise ValueError(f"Event column {name} differs in block starting at {rows}")
            rows += n
            x, y = x.slice(n), y.slice(n)
    if rows != len(left) or rows != len(right) or rows == 0 or (y and y.num_rows) or next(batches, None) is not None:
        raise ValueError(f"Unexpected event count {rows}")


def compare_grids(reference: Path, candidate: Path, zarr: bool) -> None:
    with (
        xr.open_dataset(reference.with_suffix(".nc"), decode_cf=False) as ref,
        (
            xr.open_zarr(candidate.with_suffix(".zarr"), consolidated=False, decode_cf=False)
            if zarr
            else xr.open_dataset(candidate.with_suffix(".nc"), decode_cf=False)
        ) as got,
    ):
        if not {"seas", "thresh_high", "thresh_low", "n_valid"}.issubset(ref.variables):
            raise ValueError("Incomplete reference climatology")
        if zarr:
            got = got.rename({"clim": "seas"})  # NetCDF sidecar uses the legacy name.
        if ref.sizes != got.sizes or set(ref.variables) != set(got.variables):
            raise ValueError("Grid dimensions or variables differ")
        for name in ref.variables:
            x, y = ref[name], got[name]
            if x.dims != y.dims or x.shape != y.shape or x.dtype != y.dtype:
                raise ValueError(f"Grid schema differs for {name}")
            for start in range(0, x.shape[0], 8):
                if x[start : start + 8].values.tobytes() != y[start : start + 8].values.tobytes():
                    raise ValueError(f"Grid values differ for {name} at first-axis block {start}")
        print(json.dumps(dict(grids=list(ref.variables))), flush=True)


def io_counts() -> dict:
    file = Path("/proc/self/io")
    if not file.exists():
        return {}
    fields = dict(row.split(":") for row in file.read_text().splitlines())
    return {k: int(fields[k]) for k in ("read_bytes", "rchar", "write_bytes")}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "mode", choices=["single", "part0", "part1", "verify", "direct", "zinit", "z0", "z1", "zverify"]
    )
    parser.add_argument("data", type=Path)
    parser.add_argument("work", type=Path)
    parser.add_argument("--reference", type=Path, help="Directory of the previous release's single run")
    parser.add_argument("--memory", default="4GB")
    parser.add_argument("--spool-dir", type=Path)
    parser.add_argument("--cache-dir", type=Path, help="Full-grid persistent cache shared across runs")
    parser.add_argument("--require-hit", action="store_true")
    args = parser.parse_args()
    if args.cache_dir and args.spool_dir:
        parser.error("Choose either --cache-dir or --spool-dir")
    if args.require_hit and not args.cache_dir:
        parser.error("--require-hit needs --cache-dir")
    root = args.work.resolve()
    root.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    initial = io_counts()
    stats = dict(mode=args.mode, host=socket.gethostname(), package=mx.__file__, data=str(args.data))
    print(json.dumps(stats), flush=True)
    ref = (args.reference or root) / "single"
    source = dict(var="sst", squeeze_singleton="zlev")
    settings = dict(
        event="both",
        baseline=mx.FixedBaseline("1982-01-01", "2011-12-31"),
        return_intensity_ts=False,
        return_daily_category_ts=False,
        return_valid_count=True,
    )
    if args.mode == "zinit":
        mx.init_zarr_output(args.data, root / "regions.zarr", shard_count=2, **source, **settings)
    elif args.mode in ("direct", "zverify"):
        regions = args.mode == "zverify"
        compare(ref, root / ("regions" if regions else "part"), shards=True, zarr=regions)
    elif args.mode == "verify":
        merged = root / "merged"
        mx.merge_shards(
            str(root / "part.shard_*_of_0002.parquet"),
            merged.with_suffix(".parquet"),
            clim_out=merged.with_suffix(".nc"),
        )
        stats["merge_sec"] = time.perf_counter() - start
        compare(root / "single", merged)
        if args.reference:
            compare(ref, root / "single")
    else:
        single = args.mode == "single"
        base = root / ("single" if single else "part")
        kwargs = {} if single else {"shard": f"{args.mode[-1]}/2"}
        if args.mode.startswith("z"):
            kwargs.update(out=root / "regions.zarr", zarr_region=True)
        else:
            kwargs.update(out=base.with_suffix(".parquet"), clim_out=base.with_suffix(".nc"))
        with ExitStack() as stack:
            data = args.data
            if args.cache_dir:
                data = stack.enter_context(
                    mx.open_spool(data, cache_dir=args.cache_dir, memory_limit=args.memory, progress=True, **source)
                )
                stats.update(cache_sec=time.perf_counter() - start, cache_hit=data.cache_hit, cache_bytes=data.n_bytes)
                if args.require_hit and not data.cache_hit:
                    raise RuntimeError("Expected a warm cache")
            else:
                kwargs.update(**source, spool_dir=args.spool_dir, io_strategy="transpose_spool")
            with mx.detect(data, **settings, **kwargs, memory_limit=args.memory, progress=True) as result:
                stats.update(
                    events=len(result.events),
                    timing=result.metadata["timing_breakdown"],
                    io_reason=result.metadata.get("io_reason"),
                )
    stats.update({key: value - initial[key] for key, value in io_counts().items()})
    stats["wall_sec"] = time.perf_counter() - start
    stats["peak_rss_gib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024 ** (
        3 if sys.platform == "darwin" else 2
    )
    print(json.dumps(stats), flush=True)


if __name__ == "__main__":
    main()
