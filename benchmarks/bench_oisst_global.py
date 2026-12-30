"""Reproduce the marine-extremes rows of the full-global OISST benchmark in the README.

Usage:
    python benchmarks/bench_oisst_global.py OISST_1982_2025_r360x180.nc

Download NOAA OISST v2.1 daily sst (1982-2025, 0.25 deg, lon 0-360) and merge
into one NetCDF first, or pass any global SST NetCDF/Zarr path. Each workload
runs in its own subprocess (matching the README methodology), executing the
same mx.detect(...) call used for the README table, and prints wall time,
event counts, and that workload's peak RSS next to the reference values
measured with marine-extremes 0.1.7 on the reference server (Dual Xeon Gold 6132, 28C @ 2.60 GHz, 220 GiB RAM).
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

WORKLOADS = [
    # (name, kwargs, README reference)
    (
        "MHW events-only .nc (10GB)",
        dict(event="high", out_suffix=".nc", memory_limit="10GB",
             return_clim=False, return_intensity_ts=False, return_daily_category_ts=False),
        "35.57 s, 4,381,833 MHWs",
    ),
    (
        "MHW+MCS 1-pass events-only .parquet (4GB)",
        dict(event="both", out_suffix=".parquet", memory_limit="4GB",
             return_clim=False, return_intensity_ts=False, return_daily_category_ts=False),
        "46.99 s, 7,554,466 events",
    ),
    (
        "MHW+MCS full daily .nc (10GB, clim float32)",
        dict(event="both", out_suffix=".nc", memory_limit="10GB", clim_dtype="float32"),
        "224.38 s, 7,554,466 events",
    ),
    (
        "Detrended linear MHW+MCS .nc (10GB)",
        dict(event="both", out_suffix=".nc", memory_limit="10GB", baseline="detrended_linear",
             return_intensity_ts=False, return_daily_category_ts=False),
        "55.32 s, 7,271,958 events",
    ),
    (
        "Moving 31-yr MHW+MCS .nc (10GB)",
        dict(event="both", out_suffix=".nc", memory_limit="10GB", baseline="moving31",
             return_intensity_ts=False, return_daily_category_ts=False),
        "261.51 s, 7,063,567 events",
    ),
]


def _run_one(data: str, out: str, kw: dict) -> None:
    import resource
    import time

    import marine_extremes as mx

    baseline = kw.pop("baseline", None)
    if baseline == "detrended_linear":
        kw["baseline"] = mx.DetrendedBaseline(method="linear")
    elif baseline == "moving31":
        kw["baseline"] = mx.MovingBaseline(window_years=31, center=True, boundary="clamp")
    else:
        kw["baseline"] = mx.FixedBaseline("1982-01-01", "2011-12-31")
    t0 = time.perf_counter()
    with mx.detect(data, var="sst", squeeze_singleton="zlev", out=out, **kw) as res:
        dt = time.perf_counter() - t0
        maxrss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        peak_gb = maxrss / 1024**3 if sys.platform == "darwin" else maxrss / 1024**2
        print(json.dumps({"seconds": round(dt, 2), "n_events": len(res.events), "peak_rss_gb": round(peak_gb, 2)}))


def run_workloads(data: str) -> None:
    failures = 0
    with tempfile.TemporaryDirectory() as td:
        for name, kw, reference in WORKLOADS:
            kw = dict(kw)
            out = Path(td) / ("out" + kw.pop("out_suffix"))
            proc = subprocess.run(
                [sys.executable, str(Path(__file__).resolve()), "--one", data, str(out), json.dumps(kw)],
                capture_output=True, text=True, check=False,
            )
            if proc.returncode != 0:
                failures += 1
                print(f"{name}\n  FAILED:\n{proc.stderr.strip()[-2000:]}")
                continue
            stats = json.loads(proc.stdout.strip().splitlines()[-1])
            print(
                f"{name}\n  {stats['seconds']:.2f} s, {stats['n_events']:,} events, "
                f"peak RSS {stats['peak_rss_gb']:.2f} GB (README, 0.1.7: {reference})"
            )
            if out.is_dir():
                import shutil

                shutil.rmtree(out, ignore_errors=True)
            else:
                out.unlink(missing_ok=True)
    if failures:
        sys.exit(1)


if __name__ == "__main__":
    if len(sys.argv) == 5 and sys.argv[1] == "--one":
        _run_one(sys.argv[2], sys.argv[3], json.loads(sys.argv[4]))
    elif len(sys.argv) == 2:
        run_workloads(sys.argv[1])
    else:
        print(__doc__)
        sys.exit(1)
