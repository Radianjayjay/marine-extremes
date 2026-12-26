"""Throughput & memory benchmark for marine-extremes on realistic global-scale synthetic ocean grids."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import marine_extremes as mx
from common.runner import emit_json, measure, peak_rss_gb
from common.synth import date_range, synthetic_ar1_grid

CASES = {
    "FixedBaseline (MHW+MCS)": mx.FixedBaseline("1982-01-01", "2011-12-31"),
    "DetrendedBaseline (linear)": mx.DetrendedBaseline(method="linear"),
    "MovingBaseline (31-yr)": mx.MovingBaseline(window_years=31, center=True, boundary="clamp"),
}
DATES = date_range(40)
GRID = {"lat": 100, "lon": 100, "days": DATES.size}


def _run_case(name: str) -> None:
    da = synthetic_ar1_grid(DATES, GRID["lat"], GRID["lon"], seed=42, land_frac=0.25, with_coords=True)
    baseline = CASES[name]
    result, elapsed = measure(
        mx.detect, da, event="both", baseline=baseline,
        return_clim=not isinstance(baseline, mx.MovingBaseline),
        return_intensity_ts=False, return_daily_category_ts=False,
    )
    print(json.dumps({
        "seconds": round(elapsed, 3), "n_events": len(result.events), "peak_rss_gb": round(peak_rss_gb(), 3),
    }))


def run_benchmark(json_out: Path | None = None) -> None:
    """Run one fresh process per baseline so peak RSS belongs to that case alone."""
    print(f"Grid: {GRID['lat']}x{GRID['lon']} (7,500 active ocean pixels) x {GRID['days']:,} days (40 yr)")
    cases = {}
    for name in CASES:
        stats = json.loads(subprocess.check_output([sys.executable, __file__, "--case", name], text=True))
        cases[name] = stats
        print(f"  {name}: {stats['seconds']:.3f} s  ({stats['n_events']:,} events, {stats['peak_rss_gb']:.3f} GiB peak RSS)")
    if json_out is not None:
        emit_json({"grid": GRID, "cases": cases}, path=json_out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", type=Path, dest="json_out", help="Optional JSON stats output path")
    parser.add_argument("--case", choices=CASES, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.case:
        _run_case(args.case)
    else:
        run_benchmark(args.json_out)
