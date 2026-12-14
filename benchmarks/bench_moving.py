"""Measure moving windows on deterministic daily SST. Use the same host and thread count for both runs.

    RAYON_NUM_THREADS=4 python benchmarks/bench_moving.py > baseline.json
    RAYON_NUM_THREADS=4 python benchmarks/bench_moving.py --compare baseline.json

The optional regression check uses median end-to-end times. The Arrow digest
requires matching dependency versions. Data generation and hashing are untimed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from statistics import median

import numpy as np
import pandas as pd
import pyarrow as pa
import xarray as xr

import marine_extremes as mx

CASES = [(5, 3), (15, 5), (40, 11), (40, 31)]


def grid(years: int, rows: int) -> xr.DataArray:
    dates = pd.date_range("1982-01-01", f"{1981 + years}-12-31")
    rng = np.random.default_rng(42)
    seasonal = 18 + 4 * np.sin(2 * np.pi * dates.dayofyear.to_numpy() / 365.25)
    data = rng.standard_normal((len(dates), rows, rows * 2), dtype=np.float32)
    data *= 0.55
    for i in range(1, len(dates)):
        data[i] += np.float32(0.82) * data[i - 1]
    data += seasonal[:, None, None]
    return xr.DataArray(data, dims=("time", "lat", "lon"), coords={"time": dates}, name="sst")


def measure(data: xr.DataArray, window: int, event: str, repeats: int) -> dict:
    elapsed, compute = [], []
    for i in range(repeats + 1):
        start = time.perf_counter()
        with mx.detect(
            data,
            baseline=mx.MovingBaseline(window_years=window),
            event=event,
            return_clim=False,
            return_intensity_ts=False,
            return_daily_category_ts=False,
        ) as result:
            if i:  # Discard the warm-up.
                elapsed.append(time.perf_counter() - start)
                compute.append(result.metadata["timing_breakdown"]["compute_sec"])
            if i == repeats:
                table = result.events.to_arrow().combine_chunks().replace_schema_metadata(None)
                buf = pa.BufferOutputStream()
                with pa.ipc.new_stream(buf, table.schema) as stream:
                    stream.write_table(table)
                digest = hashlib.sha256(buf.getvalue()).hexdigest()
    return dict(seconds=median(elapsed), compute_sec=median(compute), events=len(table), sha256=digest)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, default=12, help="Grid has rows by 2*rows pixels")
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--compare", type=Path)
    parser.add_argument("--max-slowdown", type=float, default=0.05, help="Fraction over reference median")
    args = parser.parse_args()
    if min(args.rows, args.repeats) < 1 or not np.isfinite(args.max_slowdown) or args.max_slowdown < 0:
        parser.error("Provide positive rows and repeats and finite nonnegative slowdown")
    threads = os.environ.setdefault("RAYON_NUM_THREADS", "4")
    settings = dict(threads=threads, rows=args.rows, repeats=args.repeats)
    reference = json.loads(args.compare.read_text()) if args.compare else None
    if reference is not None and reference["settings"] != settings:
        parser.error("Reference and candidate require identical threads, grid size and repeats")
    results = {}
    failures = []
    for years, window in CASES:
        data = grid(years, args.rows)
        for event in ("high", "low", "both"):
            name = f"{years}y_w{window}_{event}"
            row = results[name] = measure(data, window, event, args.repeats)
            print(name, row, file=sys.stderr, flush=True)
            if reference is not None:
                old = reference["cases"][name]
                if row["events"] != old["events"] or row["sha256"] != old["sha256"]:
                    failures.append(f"{name} event table changed")
                if row["seconds"] > old["seconds"] * (1 + args.max_slowdown):
                    failures.append(f"{name} wall time increased by {row['seconds'] / old['seconds'] - 1:.1%}")
    print(json.dumps(dict(settings=settings, package=mx.__file__, version=mx.__version__, cases=results), indent=2))
    if failures:
        sys.exit("\n".join(failures))


if __name__ == "__main__":
    main()
