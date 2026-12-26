"""Throughput & memory benchmark for marine-extremes on realistic global-scale synthetic ocean grids."""

from __future__ import annotations

import argparse
from pathlib import Path

import marine_extremes as mx
from common.runner import emit_json, measure, peak_rss_gb
from common.synth import date_range, synthetic_ar1_grid


def run_benchmark(json_out: Path | None = None) -> None:
    """Benchmark Fixed, Detrended, and 31-yr Moving baselines on a 100x100x40yr synthetic grid."""
    dates = date_range(40)
    nt = dates.size
    n_lat, n_lon = 100, 100  # 10,000 grid cells (~1/70th of global OISST 0.25 deg ocean)
    da = synthetic_ar1_grid(
        dates, n_lat, n_lon, seed=42, land_frac=0.25, inplace_ar=False, with_coords=True
    )
    ret = dict(return_intensity_ts=False, return_daily_category_ts=False)

    res_fix, dt_fix = measure(
        mx.detect,
        da,
        event="both",
        baseline=mx.FixedBaseline("1982-01-01", "2011-12-31"),
        **ret,
    )
    res_det, dt_det = measure(
        mx.detect,
        da,
        event="both",
        baseline=mx.DetrendedBaseline(method="linear"),
        **ret,
    )
    res_mov, dt_mov = measure(
        mx.detect,
        da,
        event="both",
        baseline=mx.MovingBaseline(window_years=31, center=True, boundary="clamp"),
        return_clim=False,
        **ret,
    )

    rows = [
        ("FixedBaseline (MHW+MCS)", dt_fix, len(res_fix.events)),
        ("DetrendedBaseline (linear)", dt_det, len(res_det.events)),
        ("MovingBaseline (31-yr)", dt_mov, len(res_mov.events)),
    ]
    print(f"Grid: {n_lat}x{n_lon} (7,500 active ocean pixels) x {nt:,} days (40 yr)")
    labels = ("FixedBaseline (MHW+MCS):   ", "DetrendedBaseline (linear):", "MovingBaseline (31-yr):    ")
    for label, (_name, dt, n_events) in zip(labels, rows, strict=True):
        print(f"  {label} {dt:.3f} s  ({n_events:,} events)")
    if json_out is not None:
        payload = {
            "grid": {"lat": n_lat, "lon": n_lon, "days": nt},
            "cases": {name: {"seconds": round(dt, 3), "n_events": n} for name, dt, n in rows},
            "peak_rss_gb": round(peak_rss_gb(), 3),
        }
        emit_json(payload, path=json_out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", type=Path, dest="json_out", help="Optional JSON stats output path")
    run_benchmark(parser.parse_args().json_out)
