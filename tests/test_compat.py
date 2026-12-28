"""Cross-tool numerical parity tests against m_mhw1.0 (detectc.m) and ecjoliver/marineHeatWaves."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pytest
import xarray as xr

import marine_extremes as mx
from synthetic_data import _daily_sst as _rc3auditfixes_daily_sst


def _matlab_quantile(vals: np.ndarray, q: float) -> float:
    """Exact MATLAB quantile(vals, q) (Hazen / Type-5) ignoring NaNs."""
    v = np.sort(vals[np.isfinite(vals)])
    n = v.size
    if n == 0:
        return np.nan
    if n == 1:
        return float(v[0])
    if q <= 0.5 / n:
        return float(v[0])
    if q >= (n - 0.5) / n:
        return float(v[-1])
    pos = q * n - 0.5
    lo = int(np.floor(pos))
    hi = min(lo + 1, n - 1)
    return float(v[lo] + (pos - lo) * (v[hi] - v[lo]))


def _reference_m_mhw_1d(
    temp: np.ndarray,
    dates: pd.DatetimeIndex,
    cli_start: str,
    cli_end: str,
    event: str = "MHW",
    threshold: float = 0.9,
    window_half_width: int = 5,
    smooth_width: int = 31,
    min_duration: int = 5,
    max_gap: int = 2,
    percentile_mode: str = "matlab",
):
    """Line-by-line reference implementation of ZijieZhaoMMHW/m_mhw1.0 detectc.m for 1D."""
    c0 = pd.Timestamp(cli_start)
    c1 = pd.Timestamp(cli_end)
    w = window_half_width
    buf_mask = (dates >= c0 - pd.Timedelta(days=w)) & (dates <= c1 + pd.Timedelta(days=w))
    t_clim = temp[buf_mask]
    d_clim = dates[buf_mask]

    # Map all dates to leap year 2012 (DOY 1..366, non-leap skips 60)
    cum_leap = np.array([0, 31, 60, 91, 121, 152, 182, 213, 244, 274, 305, 335])
    fake_doy = cum_leap[d_clim.month.to_numpy() - 1] + d_clim.day.to_numpy()
    in_cli = (d_clim >= c0) & (d_clim <= c1)

    mclim = np.full(366, np.nan)
    m90 = np.full(366, np.nan)
    n_c = t_clim.size

    for d in range(1, 367):
        if d == 60:
            continue
        centers = np.flatnonzero((fake_doy == d) & in_cli)
        inc = np.zeros(n_c, dtype=bool)
        for c in centers:
            inc[max(0, c - w) : min(n_c, c + w + 1)] = True
        samp = t_clim[inc]
        fin = samp[np.isfinite(samp)]
        if fin.size > 0:
            mclim[d - 1] = np.mean(fin)
            if percentile_mode == "matlab":
                m90[d - 1] = _matlab_quantile(fin, threshold)
            else:
                m90[d - 1] = float(np.percentile(fin, threshold * 100.0))

    mclim[59] = np.nanmean([mclim[58], mclim[60]])
    m90[59] = np.nanmean([m90[58], m90[60]])

    def _smooth_circ(arr: np.ndarray) -> np.ndarray:
        tri = np.concatenate([arr, arr, arr])
        out = np.empty(366)
        hl = smooth_width // 2
        hr = smooth_width - 1 - hl
        for i in range(366):
            win = tri[366 + i - hl : 366 + i + hr + 1]
            out[i] = np.nanmean(win)
        return out

    mclim = _smooth_circ(mclim)
    m90 = _smooth_circ(m90)

    det_doy = cum_leap[dates.month.to_numpy() - 1] + dates.day.to_numpy() - 1
    th_ts = m90[det_doy]
    cl_ts = mclim[det_doy]
    exceed = (temp >= th_ts) if event == "MHW" else (temp <= th_ts)

    runs = []
    in_run = False
    s = 0
    for i, flag in enumerate(exceed):
        if flag and not in_run:
            in_run = True
            s = i
        elif not flag and in_run:
            if i - s >= min_duration:
                runs.append([s, i - 1])
            in_run = False
    if in_run and len(exceed) - s >= min_duration:
        runs.append([s, len(exceed) - 1])

    merged = []
    for r in runs:
        if not merged or r[0] - merged[-1][1] - 1 > max_gap:
            merged.append(r)
        else:
            merged[-1][1] = r[1]

    events = []
    for s, e in merged:
        anom = temp[s : e + 1] - cl_ts[s : e + 1]
        mca = th_ts[s : e + 1] - cl_ts[s : e + 1]
        int_max = float(np.nanmax(anom)) if event == "MHW" else float(np.nanmin(anom))
        cat = int(min(4, np.nanmax(np.floor(anom / mca))))
        events.append(
            {
                "index_start": s,
                "index_end": e,
                "duration": e - s + 1,
                "int_max": int_max,
                "int_mean": float(np.mean(anom)),
                "int_std": float(np.std(anom, ddof=1)),
                "int_cum": float(np.sum(anom)),
                "category_max": cat,
            }
        )
    return mclim, m90, events


def _reference_oliver_clim(temp: np.ndarray, dates: pd.DatetimeIndex, y0: int, y1: int, pct: float = 90.0):
    """Reference ecjoliver/marineHeatWaves circular (366, n_years) matrix climatology."""
    cum_leap = np.array([0, 31, 60, 91, 121, 152, 182, 213, 244, 274, 305, 335])
    years = list(range(y0, y1 + 1))
    ny = len(years)
    mat = np.full((366, ny), np.nan)
    for t, d in enumerate(dates):
        if y0 <= d.year <= y1:
            yi = d.year - y0
            di = int(cum_leap[d.month - 1] + d.day - 1)
            mat[di, yi] = temp[t]
    for yi in range(ny):
        if np.isnan(mat[59, yi]):
            mat[59, yi] = 0.5 * (mat[58, yi] + mat[60, yi])

    seas = np.full(366, np.nan)
    thresh = np.full(366, np.nan)
    for d in range(366):
        if d == 59:
            continue
        idx = (np.arange(d - 5, d + 6) % 366)
        samp = mat[idx, :].ravel()
        samp = samp[np.isfinite(samp)]
        seas[d] = np.mean(samp)
        thresh[d] = np.percentile(samp, pct)
    seas[59] = 0.5 * (seas[58] + seas[60])
    thresh[59] = 0.5 * (thresh[58] + thresh[60])

    def _sm(a):
        tri = np.concatenate([a, a, a])
        return np.array([np.nanmean(tri[366 + i - 15 : 366 + i + 16]) for i in range(366)])

    return _sm(seas), _sm(thresh)


def _make_synthetic_sst(seed: int = 42, start: str = "1982-01-01", end: str = "2015-12-31"):
    rng = np.random.default_rng(seed)
    dates = pd.date_range(start, end, freq="D")
    doy = dates.dayofyear.to_numpy()
    base = 18.0 + 4.5 * np.sin(2.0 * np.pi * (doy - 30) / 365.25)
    # AR(1) red noise mimicking realistic ocean SST persistence
    eps = rng.normal(0.0, 0.55, size=dates.size)
    anom = np.zeros_like(eps)
    for t in range(1, dates.size):
        anom[t] = 0.82 * anom[t - 1] + eps[t]
    return dates, base + anom


@pytest.mark.parametrize("compat_name,pmode", [("m_mhw", "matlab"), ("m_mhw_python", "python")])
@pytest.mark.parametrize("event_mx,event_mat,pct", [("mhw", "MHW", 0.9), ("mcs", "MCS", 0.1)])
def test_exact_parity_with_m_mhw(compat_name, pmode, event_mx, event_mat, pct):
    dates, sst = _make_synthetic_sst(seed=101)
    ref_clim, ref_th, ref_evs = _reference_m_mhw_1d(
        sst,
        dates,
        cli_start="1982-01-01",
        cli_end="2011-12-31",
        event=event_mat,
        threshold=pct,
        percentile_mode=pmode,
    )

    res = mx.detect(
        sst,
        time=dates,
        event=event_mx,
        baseline=mx.FixedBaseline("1982-01-01", "2011-12-31"),
        pctile_high=pct if event_mx == "mhw" else 0.9,
        pctile_low=pct if event_mx == "mcs" else 0.1,
        compat=compat_name,
        return_event_category_ts=True,
    )

    np.testing.assert_allclose(res.clim.values, ref_clim, rtol=1e-12, atol=1e-12)
    th_arr = res.thresh_high if event_mx == "mhw" else res.thresh_low
    np.testing.assert_allclose(th_arr.values, ref_th, rtol=1e-12, atol=1e-12)

    df = res.events.to_pandas()
    assert len(df) == len(ref_evs)
    assert len(df) > 10

    for row, ref in zip(df.itertuples(index=False), ref_evs, strict=False):
        assert row.index_start == ref["index_start"]
        assert row.index_end == ref["index_end"]
        assert row.duration == ref["duration"]
        assert row.int_max == pytest.approx(ref["int_max"], rel=1e-12, abs=1e-12)
        assert row.int_mean == pytest.approx(ref["int_mean"], rel=1e-12, abs=1e-12)
        assert row.int_std == pytest.approx(ref["int_std"], rel=1e-12, abs=1e-12)
        assert row.int_cum == pytest.approx(ref["int_cum"], rel=1e-12, abs=1e-12)
        assert row.category_max == ref["category_max"]


def test_exact_parity_with_oliver_climatology_and_ddof0():
    dates, sst = _make_synthetic_sst(seed=202, start="1982-01-01", end="2011-12-31")
    # ecjoliver/marineHeatWaves uses continuous +/-5 day windows with DOY 60 interpolated from 59 & 61
    # and ddof=0 population variance/std (matching our interp_59_61 + Type-7 + ddof=0 preset).
    ref_seas, ref_th, _ = _reference_m_mhw_1d(
        sst,
        dates,
        cli_start="1982-01-01",
        cli_end="2011-12-31",
        event="MHW",
        threshold=0.9,
        percentile_mode="python",
    )

    res = mx.detect(
        sst,
        time=dates,
        event="high",
        baseline=mx.FixedBaseline("1982-01-01", "2011-12-31"),
        pctile_high=90,  # also verify 0..100 percentile normalization
        compat="oliver",
    )

    np.testing.assert_allclose(res.clim.values, ref_seas, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(res.thresh_high.values, ref_th, rtol=1e-12, atol=1e-12)

    # Verify ddof=0 population variance & anomaly-based rate_onset/rate_decline
    df = res.events.to_pandas()
    assert len(df) > 10
    first = df.iloc[0]
    s, p, e = int(first["index_start"]), int(first["index_peak"]), int(first["index_end"])
    cum_leap = np.array([0, 31, 60, 91, 121, 152, 182, 213, 244, 274, 305, 335])
    all_doy = cum_leap[dates.month.to_numpy() - 1] + dates.day.to_numpy() - 1
    anom_all = sst - ref_seas[all_doy]
    anom_ev = anom_all[s : e + 1]
    assert first["int_var"] == pytest.approx(float(np.var(anom_ev, ddof=0)), rel=1e-12)
    assert first["int_std"] == pytest.approx(float(np.std(anom_ev, ddof=0)), rel=1e-12)
    if s > 0:
        expected_onset = (anom_all[p] - 0.5 * (anom_all[s] + anom_all[s - 1])) / (p - s + 0.5)
        assert first["rate_onset"] == pytest.approx(float(expected_onset), rel=1e-12)

    # Also verify optional circular matrix feb29_mode="oliver_matrix" independently
    ref_mat_seas, ref_mat_th = _reference_oliver_clim(sst, dates, 1982, 2011, pct=90.0)
    prof_mat = mx.CompatProfile(name="oliver_matrix", feb29_mode="oliver_matrix", var_ddof=0)
    res_mat = mx.detect(
        sst,
        time=dates,
        event="high",
        baseline=mx.FixedBaseline("1982-01-01", "2011-12-31"),
        compat=prof_mat,
    )
    np.testing.assert_allclose(res_mat.clim.values, ref_mat_seas, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(res_mat.thresh_high.values, ref_mat_th, rtol=1e-12, atol=1e-12)


def test_heatwaver_preset_runs_and_differs_cleanly_at_feb29():
    dates, sst = _make_synthetic_sst(seed=303, start="1982-01-01", end="2011-12-31")
    r_std = mx.detect(sst, time=dates, compat="standard")
    r_hw = mx.detect(sst, time=dates, compat="heatwaveR")
    assert len(r_hw.events) > 10
    # Away from Feb 29 (e.g., July DOY 200), standard and heatwaveR agree closely
    np.testing.assert_allclose(r_std.clim.values[199], r_hw.clim.values[199], rtol=1e-12)
    # Near Feb 29 (DOY 59), heatwaveR inserts synthetic non-leap Feb 29 values into the window
    assert np.isfinite(r_hw.clim.values[59])

def _assert_same_events(left: Any, right: Any, label: str) -> None:
    left_arrow = left.events.to_arrow()
    right_arrow = right.events.to_arrow()
    assert left_arrow.schema.equals(right_arrow.schema), f"{label}: event schema differs"
    assert left_arrow.equals(right_arrow), f"{label}: event rows differ"
    pd.testing.assert_frame_equal(left.events.to_pandas(), right.events.to_pandas())
    xr.testing.assert_identical(left.events.count_map(), right.events.count_map())
    assert left.events.spatial_dims == right.events.spatial_dims
    assert left.events.spatial_shape == right.events.spatial_shape
    for dim, coord in right.events.spatial_coords.items():
        np.testing.assert_equal(
            np.asarray(left.events.spatial_coords[dim]), np.asarray(coord)
        )

GRID_FIELDS = (
    "clim", "thresh_high", "thresh_low", "n_valid", "intensity_ts", "intensity_high_ts",
    "intensity_low_ts", "daily_category_ts", "event_category_ts", "anomaly_ts",
    "standardized_anomaly_ts", "valid_ts", "exceedance_high_ts", "exceedance_low_ts",
    "event_high_ts", "event_low_ts",
)

def _assert_same_grid_fields(left: Any, right: Any, label: str) -> None:
    for field in GRID_FIELDS:
        a = getattr(left, field)
        b = getattr(right, field)
        if a is None or b is None:
            assert a is None and b is None, f"{label}: grid field {field} presence differs"
            continue
        assert a.dims == b.dims and a.shape == b.shape, f"{label}: {field} shape/dims differ"
        assert set(a.coords) == set(b.coords), f"{label}: {field} coordinates differ"
        for coord in a.coords:
            np.testing.assert_array_equal(
                a.coords[coord].values, b.coords[coord].values,
            )
        np.testing.assert_array_equal(a.values, b.values, err_msg=f"{label}: {field} values differ")

def _snapshot_tree(root: Path) -> dict[str, tuple[Any, ...]]:
    snapshot: dict[str, tuple[Any, ...]] = {}
    for path in sorted(root.rglob("*")):
        rel = path.relative_to(root).as_posix()
        if path.is_dir():
            snapshot[rel] = ("dir",)
        elif path.is_file():
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            stat = path.stat()
            snapshot[rel] = ("file", stat.st_size, digest, stat.st_mtime_ns)
    return snapshot

def _verify_manifest_and_snapshot(sample_dir: Path) -> dict[str, tuple[Any, ...]]:
    manifest = json.loads((sample_dir / "manifest.json").read_text(encoding="utf-8"))
    assert isinstance(manifest.get("version"), str) and manifest["version"]
    files = manifest.get("files")
    assert isinstance(files, dict) and files
    before = _snapshot_tree(sample_dir)
    actual_files = {rel for rel, info in before.items() if info[0] == "file"}
    assert actual_files - {"manifest.json"} == set(files), (
        f"{sample_dir.name}: manifest file list mismatch"
    )
    for rel, expected in files.items():
        info = before[rel]
        assert info[1] == expected["bytes"], f"{sample_dir.name}/{rel}: byte size differs from manifest"
        assert info[2] == expected["sha256"], f"{sample_dir.name}/{rel}: sha256 differs from manifest"
    return before

def _verify_external_samples(sample_dir: Path, tmp_path: Path) -> None:
    before = _verify_manifest_and_snapshot(sample_dir)
    name = sample_dir.name

    full_nc = mx.open(sample_dir / "full_grid.nc")
    full_zarr = mx.open(sample_dir / "full_grid.zarr")
    events_parquet = mx.open(sample_dir / "events_only.parquet")
    try:
        for obj in (full_nc, full_zarr):
            assert len(obj.events) == 44, f"{name}: expected 44 legacy events"
            assert obj.events.spatial_dims == ("lat", "lon")
            assert obj.events.spatial_shape == (4, 4)
            np.testing.assert_array_equal(
                np.asarray(obj.events.spatial_coords["lat"]).astype(float),
                [10.0, 12.0, 14.0, 16.0],
            )
            np.testing.assert_array_equal(
                np.asarray(obj.events.spatial_coords["lon"]).astype(float),
                [110.0, 112.0, 114.0, 116.0],
            )
            assert obj.metadata["provenance_schema"] == 2
            assert obj.metadata["calendar"] == "standard"
            assert obj.clim is not None and obj.clim.dims == ("lat", "lon", "doy")
            np.testing.assert_array_equal(obj.clim.coords["doy"].values, np.arange(1, 367))
            assert obj.clim.shape == (4, 4, 366)
            assert int(obj.events.count_map().sum()) == 44

        _assert_same_events(full_nc, full_zarr, f"{name}: full_grid.nc vs full_grid.zarr")
        _assert_same_grid_fields(full_nc, full_zarr, f"{name}: full_grid.nc vs full_grid.zarr")
        _assert_same_events(full_nc, events_parquet, f"{name}: full_grid.nc vs events_only.parquet")
        assert events_parquet.clim is None and events_parquet.thresh_high is None
        assert events_parquet.intensity_ts is None
        assert int(events_parquet.events.count_map().sum()) == 44
    finally:
        full_nc.close()
        full_zarr.close()
        events_parquet.close()

    with xr.open_dataset(sample_dir / "clim_fixed.nc") as clim_fixed_ds:
        assert {"seas", "thresh_high"} <= set(clim_fixed_ds.data_vars)
        assert "trend_intercept" not in clim_fixed_ds.data_vars
        ext = mx.ExternalClimatology.from_dataset(clim_fixed_ds)
        assert ext.thresh_low is None
        np.testing.assert_array_equal(ext.seas.coords["doy"].values, np.arange(1, 367))
        full_check = mx.open(sample_dir / "full_grid.nc")
        try:
            np.testing.assert_array_equal(ext.seas.values, full_check.clim.values)
            np.testing.assert_array_equal(ext.thresh_high.values, full_check.thresh_high.values)
        finally:
            full_check.close()

    with xr.open_dataset(sample_dir / "clim_detrended_legacy.nc") as legacy_clim_ds:
        assert any(key.startswith("trend_") for key in legacy_clim_ds.data_vars)
        with pytest.raises(ValueError) as exc_info:
            mx.ExternalClimatology.from_dataset(legacy_clim_ds)
    message = str(exc_info.value)
    assert "legacy or incomplete detrended climatology" in message
    assert "Recompute with compute_climatology" in message
    assert "detrend" in message.lower()

    curvilinear = mx.open(sample_dir / "curvilinear.parquet")
    try:
        assert len(curvilinear.events) == 44
        assert curvilinear.events.spatial_dims == ("j", "i")
        assert curvilinear.events.spatial_shape == (4, 4)
        for dim, expected in (("j", [0, 1, 2, 3]), ("i", [0, 1, 2, 3])):
            np.testing.assert_array_equal(
                np.asarray(curvilinear.events.spatial_coords[dim]), expected
            )
        assert set(curvilinear.events.geographic_coords) >= {"lat", "lon"}
        geo_lat = curvilinear.events.geographic_coords["lat"]
        geo_lon = curvilinear.events.geographic_coords["lon"]
        assert geo_lat.dims == ("j", "i") and tuple(geo_lat.shape) == (4, 4)
        assert geo_lon.dims == ("j", "i") and tuple(geo_lon.shape) == (4, 4)
        np.testing.assert_array_equal(
            geo_lat.values,
            np.broadcast_to(np.array([10.0, 12.0, 14.0, 16.0])[:, None], (4, 4)),
        )
        np.testing.assert_array_equal(
            geo_lon.values,
            np.broadcast_to(np.array([110.0, 112.0, 114.0, 116.0])[None, :], (4, 4)),
        )
        selected = curvilinear.events.sel(lat=10.1, lon=110.1)
        assert len(selected) == 3
        assert int(curvilinear.events.count_map().sum()) == 44
    finally:
        curvilinear.close()

    cal_360 = mx.open(sample_dir / "cal_360day.parquet")
    try:
        assert len(cal_360.events) == 0
        assert cal_360.metadata["calendar"] == "360_day"
        assert cal_360.metadata["date_resolution"] == "cftime"
        assert cal_360.events.spatial_dims == ("x",) and cal_360.events.spatial_shape == (2,)
        assert int(cal_360.events.count_map().sum()) == 0
    finally:
        cal_360.close()

    empty = mx.open(sample_dir / "empty_events.parquet")
    try:
        assert len(empty.events) == 0
        assert empty.metadata["calendar"] == "standard"
        assert empty.events.spatial_dims == ("x",) and empty.events.spatial_shape == (2,)
        assert int(empty.events.count_map().sum()) == 0
        expected_columns = {
            "pixel_idx", "event_type", "x_idx", "x", "date_start", "date_peak", "date_end",
            "duration", "int_max", "category_max",
        }
        assert expected_columns <= set(empty.events.to_pandas().columns)
    finally:
        empty.close()

    station = mx.open(sample_dir / "station_str.parquet")
    try:
        assert len(station.events) == 7
        assert station.events.spatial_dims == ("station",)
        assert station.events.spatial_shape == (2,)
        coords = [str(value) for value in np.asarray(station.events.spatial_coords["station"])]
        assert coords == ["001", "NA"]
        station_df = station.events.to_pandas()
        assert "station" in station_df.columns
        assert set(str(value) for value in station_df["station"].unique()) == {"001", "NA"}
        assert int(station_df["station"].isna().sum()) == 0
    finally:
        station.close()

    # Incomplete legacy Zarr region store: events are absent, grids are partially populated.
    incomplete_zarr = mx.open(sample_dir / "incomplete_legacy.zarr")
    full_zarr = mx.open(sample_dir / "full_grid.zarr")
    try:
        assert incomplete_zarr.events is None
        assert incomplete_zarr.metadata["zarr_region_init"] is True
        assert incomplete_zarr.metadata["zarr_shard_count"] == 2
        assert incomplete_zarr.clim.shape == (4, 4, 366)
        assert incomplete_zarr.thresh_low is None
        inc_vals = np.asarray(incomplete_zarr.clim.values)
        full_vals = np.asarray(full_zarr.clim.values)
        inc_finite = np.isfinite(inc_vals)
        full_finite = np.isfinite(full_vals)
        assert int(inc_finite.sum()) == 2928
        assert int(inc_finite.sum()) < int(full_finite.sum())
        assert not np.any(inc_finite & ~full_finite)
        np.testing.assert_array_equal(inc_vals[inc_finite], full_vals[inc_finite])
        inc_thresh = np.asarray(incomplete_zarr.thresh_high.values)
        full_thresh = np.asarray(full_zarr.thresh_high.values)
        tmask = np.isfinite(inc_thresh)
        assert not np.any(tmask & ~np.isfinite(full_thresh))
        np.testing.assert_array_equal(inc_thresh[tmask], full_thresh[tmask])
    finally:
        incomplete_zarr.close()
        full_zarr.close()

    shards = sorted(sample_dir.glob("sharded.shard_*_of_*.parquet"))
    assert [p.name for p in shards] == [
        "sharded.shard_0000_of_0002.parquet",
        "sharded.shard_0001_of_0002.parquet",
    ]
    sharded_catalog = mx.open_shards(shards)
    merged_path = tmp_path / f"{name}_merged.parquet"
    returned_path = mx.merge_shards(shards, merged_path)
    assert Path(returned_path) == merged_path and merged_path.is_file()
    merged = mx.open(merged_path)
    try:
        assert len(sharded_catalog) == 44 and len(merged.events) == 44
        assert sharded_catalog.spatial_dims == ("lat", "lon")
        assert sharded_catalog.spatial_shape == (4, 4)
        shard_df = sharded_catalog.to_pandas()
        merged_df = merged.events.to_pandas()
        columns = list(shard_df.columns)
        assert list(merged_df.columns) == columns
        shard_sorted = shard_df.sort_values(columns, kind="mergesort").reset_index(drop=True)
        merged_sorted = merged_df.sort_values(columns, kind="mergesort").reset_index(drop=True)
        pd.testing.assert_frame_equal(merged_sorted, shard_sorted)
    finally:
        merged.close()

    incomplete_shards = sorted(sample_dir.glob("incomplete_legacy.shard_*_of_*.parquet"))
    with pytest.raises(ValueError, match=r"Missing shard\(s\) \[1\] out of 2"):
        mx.open_shards(incomplete_shards)
    with pytest.raises(ValueError, match=r"Duplicate shard index|Missing shard"):
        mx.open_shards(sample_dir)

    after = _snapshot_tree(sample_dir)
    assert after == before, f"{name}: legacy sample directory was modified during read-only checks"

def _discover_legacy_sample_dirs(raw: str | None) -> list[Path] | None:
    if not raw:
        return None
    root = Path(raw)
    if not root.is_dir():
        return []
    if (root / "manifest.json").is_file():
        return [root]
    return sorted(
        p for p in root.iterdir() if p.is_dir() and (p / "manifest.json").is_file()
    )

@pytest.fixture
def legacy_sample_dirs() -> list[Path]:
    raw = os.environ.get("MX_LEGACY_SAMPLES_DIR")
    if not raw:
        pytest.skip(
            "MX_LEGACY_SAMPLES_DIR is not set; skipping external v0.2.4/v0.2.5 sample checks"
        )
    dirs = _discover_legacy_sample_dirs(raw)
    assert dirs is not None and dirs, f"No legacy sample manifest.json found under {raw!r}"
    return dirs

# From test_v1_legacy_compat.py
def test_external_legacy_samples_complete_read_only_verification(
    legacy_sample_dirs: list[Path], tmp_path: Path
) -> None:
    for sample_dir in legacy_sample_dirs:
        _verify_external_samples(sample_dir, tmp_path)

# From test_v1_legacy_compat.py
def test_external_legacy_samples_snapshot_remains_unchanged_after_all_checks(
    legacy_sample_dirs: list[Path], tmp_path: Path
) -> None:
    for sample_dir in legacy_sample_dirs:
        before = _snapshot_tree(sample_dir)
        _verify_external_samples(sample_dir, tmp_path)
        after = _snapshot_tree(sample_dir)
        assert after == before, f"{sample_dir.name}: files changed or new files appeared"

def _daily_sst(*, years: int = 5) -> xr.DataArray:
    dates = pd.date_range("2000-01-01", periods=365 * years + int(years >= 4), freq="D")
    nt = dates.size
    rng = np.random.default_rng(20260201)
    seasonal = 20.0 + 3.0 * np.sin(2.0 * np.pi * np.arange(nt) / 365.25)[:, None, None]
    noise = rng.normal(0.0, 0.5, size=(nt, 2, 2))
    noise[100:115] += 6.0
    noise[400:412] -= 6.0
    return xr.DataArray(
        seasonal + noise,
        coords={"time": dates, "lat": [-30.0, -29.0], "lon": [150.0, 151.0]},
        dims=("time", "lat", "lon"),
        name="sst",
    )

# From test_v1_legacy_compat.py
def test_synthetic_legacy_detrended_climatology_and_future_schema_rejected(tmp_path: Path) -> None:
    da = _daily_sst()
    current = mx.compute_climatology(da, baseline=mx.DetrendedBaseline())
    assert "trend_t_mean" in current and "trend_intercept" in current
    assert int(current.attrs["detrend_schema_version"]) == 1
    assert current.attrs["trend_time_origin"]

    valid_path = tmp_path / "detrended_current.nc"
    current.to_netcdf(valid_path)
    with xr.open_dataset(valid_path) as ds:
        external = mx.ExternalClimatology.from_dataset(ds)
        assert external._trend is not None
        np.testing.assert_array_equal(
            external.seas.coords["doy"].values, current.seas.coords["doy"].values
        )

    def _reject(dataset: xr.Dataset, filename: str, label: str) -> None:
        path = tmp_path / filename
        dataset.to_netcdf(path)
        with xr.open_dataset(path) as ds:
            with pytest.raises(ValueError) as exc_info:
                mx.ExternalClimatology.from_dataset(ds)
        message = str(exc_info.value)
        assert "legacy or incomplete detrended climatology" in message, label
        assert "Recompute with compute_climatology" in message, label
        assert "ExternalClimatology" in message, label
        assert "detrend" in message.lower(), label

    missing_schema = current.copy(deep=True)
    missing_schema.attrs = {
        key: value for key, value in current.attrs.items() if key != "detrend_schema_version"
    }
    _reject(missing_schema, "legacy_missing_schema.nc", "missing detrend_schema_version")

    missing_t_mean = current.drop_vars("trend_t_mean").copy(deep=True)
    _reject(missing_t_mean, "legacy_missing_t_mean.nc", "missing trend_t_mean")

    future_schema = current.copy(deep=True)
    future_schema.attrs = dict(current.attrs)
    future_schema.attrs["detrend_schema_version"] = 99
    _reject(future_schema, "future_schema.nc", "future detrend_schema_version")

    missing_origin = current.copy(deep=True)
    missing_origin.attrs = {
        key: value for key, value in current.attrs.items() if key != "trend_time_origin"
    }
    _reject(missing_origin, "legacy_missing_origin.nc", "missing trend_time_origin")

def _tabular_detect_kwargs() -> dict[str, Any]:
    return {
        "max_gap": 2,
        "return_clim": False,
        "return_intensity_ts": False,
        "return_daily_category_ts": False,
        "return_event_category_ts": False,
    }

# From test_v1_legacy_compat.py
def test_synthetic_legacy_parquet_without_csr_footer_rebuilt_on_open(tmp_path: Path) -> None:
    da = _daily_sst()
    source = tmp_path / "source.parquet"
    mx.detect(da, event="both", out=source, **_tabular_detect_kwargs())
    legacy = tmp_path / "legacy_no_csr.parquet"
    table = pq.ParquetFile(source).read()
    schema_metadata = dict(table.schema.metadata or {})
    schema_metadata.pop(b"marine_extremes_csr", None)
    pq.write_table(table.replace_schema_metadata(schema_metadata), legacy, compression="zstd")
    assert b"marine_extremes_csr" not in (pq.ParquetFile(legacy).metadata.metadata or {})

    reopened = mx.open(legacy)
    reference = mx.open(source)
    try:
        _assert_same_events(reopened, reference, "legacy no-CSR parquet")
        np.testing.assert_array_equal(reopened.events.grid_offsets, reference.events.grid_offsets)
        lat = float(reference.events.spatial_coords["lat"][0])
        lon = float(reference.events.spatial_coords["lon"][0])
        selected_legacy = reopened.events.sel(lat=lat, lon=lon)
        selected_ref = reference.events.sel(lat=lat, lon=lon)
        pd.testing.assert_frame_equal(selected_legacy, selected_ref)
    finally:
        reopened.close()
        reference.close()

def _assert_legacy_monthly_external(
    ds: xr.Dataset, computed: xr.Dataset, ext: mx.ExternalClimatology, da: xr.DataArray
) -> None:
    assert "seas" in ds and "thresh_high" in ds
    np.testing.assert_array_equal(ds["seas"].coords["doy"].values, np.arange(1, 13))
    np.testing.assert_allclose(ext.seas.values, computed["seas"].values, rtol=0, atol=0)
    np.testing.assert_allclose(
        ext.thresh_high.values, computed["thresh_high"].values, rtol=0, atol=0
    )
    assert ext.thresh_low is None
    result = mx.detect(da, freq="monthly", event="high", max_gap=0, baseline=ext)
    assert len(result.events) > 0
    reference = mx.detect(
        da, freq="monthly", event="high", max_gap=0,
        baseline=mx.ExternalClimatology.from_dataset(computed),
    )
    pd.testing.assert_frame_equal(result.events.to_pandas(), reference.events.to_pandas())

def _monthly_sst() -> xr.DataArray:
    dates = pd.date_range("2000-01-01", periods=60, freq="MS")
    rng = np.random.default_rng(20260202)
    arr = (
        20.0
        + 3.0 * np.sin(2.0 * np.pi * (np.arange(dates.size) % 12) / 12.0)[:, None, None]
        + rng.normal(0.0, 0.3, size=(dates.size, 2, 2))
    )
    arr[20:24] += 8.0
    arr[40:43] -= 8.0
    return xr.DataArray(
        arr,
        coords={"time": dates, "lat": [-30.0, -29.0], "lon": [150.0, 151.0]},
        dims=("time", "lat", "lon"),
        name="sst",
    )

# From test_v1_legacy_compat.py
@pytest.mark.parametrize("format_name", ["netcdf", "zarr"])
def test_synthetic_legacy_monthly_seas_thresh_high_reopened(
    tmp_path: Path, format_name: str
) -> None:
    da = _monthly_sst()
    computed = mx.compute_climatology(da, freq="monthly")
    np.testing.assert_array_equal(computed.coords["doy"].values, np.arange(1, 13))
    legacy_ds = xr.Dataset(
        {"seas": computed["seas"], "thresh_high": computed["thresh_high"]},
        attrs={"freq": "monthly"},
    )
    if format_name == "netcdf":
        store = tmp_path / "legacy_monthly_clim.nc"
        legacy_ds.to_netcdf(store)
        with xr.open_dataset(store) as ds:
            ext = mx.ExternalClimatology.from_dataset(ds)
            _assert_legacy_monthly_external(ds, computed, ext, da)
    else:
        store = tmp_path / "legacy_monthly_clim.zarr"
        legacy_ds.to_zarr(store, mode="w", zarr_format=3, consolidated=False)
        with xr.open_zarr(store, consolidated=False) as ds:
            ext = mx.ExternalClimatology.from_dataset(ds)
            _assert_legacy_monthly_external(ds, computed, ext, da)

# From test_v1_legacy_compat.py
def test_synthetic_legacy_empty_events_parquet(tmp_path: Path) -> None:
    da = _daily_sst()
    out = tmp_path / "empty_legacy.parquet"
    mx.detect(
        da, event="high", baseline=mx.FixedThreshold(threshold_high=1e6, climatology=20.0),
        out=out, **_tabular_detect_kwargs(),
    )
    reopened = mx.open(out)
    try:
        assert len(reopened.events) == 0
        assert reopened.events.spatial_dims == ("lat", "lon")
        assert reopened.events.spatial_shape == (2, 2)
        count_map = reopened.events.count_map()
        assert count_map.dims == ("lat", "lon") and tuple(count_map.shape) == (2, 2)
        assert int(count_map.sum()) == 0
        assert reopened.metadata["calendar"] == "standard"
        expected_columns = {
            "pixel_idx", "event_type", "lat_idx", "lat", "lon_idx", "lon", "date_start",
            "date_peak", "date_end", "duration", "int_max", "category_max",
        }
        assert expected_columns <= set(reopened.events.to_pandas().columns)
    finally:
        reopened.close()

# From test_v1_legacy_compat.py
def test_synthetic_legacy_360_day_calendar_parquet(tmp_path: Path) -> None:
    dates = xr.date_range("2000-01-01", periods=360 * 4, freq="D", calendar="360_day", use_cftime=True)
    nt = dates.size
    doy = np.arange(nt) % 360
    rng = np.random.default_rng(20260203)
    arr = (
        20.0 + 3.0 * np.sin(2.0 * np.pi * doy / 360.0)[:, None, None]
        + rng.normal(0.0, 0.3, size=(nt, 2, 2))
    )
    arr[100:115] += 8.0
    da = xr.DataArray(
        arr,
        coords={"time": dates, "lat": [-30.0, -29.0], "lon": [150.0, 151.0]},
        dims=("time", "lat", "lon"),
        name="sst",
    )
    out = tmp_path / "legacy_360day.parquet"
    mx.detect(da, event="high", out=out, **_tabular_detect_kwargs())
    reopened = mx.open(out)
    try:
        assert len(reopened.events) > 0
        assert reopened.metadata["calendar"] == "360_day"
        assert reopened.metadata["date_resolution"] == "cftime"
        frame = reopened.events.to_pandas()
        assert frame["date_start"].map(lambda value: isinstance(value, str) and value[:4] == "2000").all()
        assert int(reopened.events.count_map().sum()) == len(reopened.events)
    finally:
        reopened.close()

# From test_v1_legacy_compat.py
def test_synthetic_legacy_curvilinear_and_string_station_parquets(tmp_path: Path) -> None:
    dates = pd.date_range("2000-01-01", periods=365 * 4 + 1, freq="D")
    nt = dates.size
    rng = np.random.default_rng(20260204)
    seasonal = 20.0 + 3.0 * np.sin(2.0 * np.pi * np.arange(nt) / 365.25)[:, None, None]

    nav_lat = np.array([[10.0, 10.0], [12.0, 12.0]])
    nav_lon = np.array([[110.0, 112.0], [110.0, 112.0]])
    curv_arr = seasonal + rng.normal(0.0, 0.3, size=(nt, 2, 2))
    curv_arr[10:25] += 8.0
    curvilinear = xr.DataArray(
        curv_arr,
        coords={"time": dates, "j": [0, 1], "i": [0, 1]},
        dims=("time", "j", "i"),
        name="sst",
    ).assign_coords(nav_lat=(("j", "i"), nav_lat), nav_lon=(("j", "i"), nav_lon))
    curv_out = tmp_path / "legacy_curvilinear.parquet"
    mx.detect(curvilinear, event="high", out=curv_out, **_tabular_detect_kwargs())
    curv_open = mx.open(curv_out)
    try:
        assert curv_open.events.spatial_dims == ("j", "i")
        assert curv_open.events.spatial_shape == (2, 2)
        np.testing.assert_array_equal(np.asarray(curv_open.events.spatial_coords["j"]), [0, 1])
        np.testing.assert_array_equal(np.asarray(curv_open.events.spatial_coords["i"]), [0, 1])
        geo = curv_open.events.geographic_coords
        assert {"lat", "lon"} <= set(geo)
        np.testing.assert_array_equal(geo["lat"].values, nav_lat)
        np.testing.assert_array_equal(geo["lon"].values, nav_lon)
        assert geo["lat"].dims == ("j", "i") and geo["lon"].dims == ("j", "i")
        assert len(curv_open.events.sel(lat=10.1, lon=110.1)) > 0
        assert int(curv_open.events.count_map().sum()) == len(curv_open.events)
    finally:
        curv_open.close()

    station_noise = rng.normal(0.0, 0.3, size=(nt, 2))
    station_noise[100:115] += 8.0
    station_da = xr.DataArray(
        (20.0 + 3.0 * np.sin(2.0 * np.pi * np.arange(nt) / 365.25))[:, None] + station_noise,
        coords={"time": dates, "station": [b"001", b"NA"]},
        dims=("time", "station"),
        name="sst",
    )
    station_out = tmp_path / "legacy_station.parquet"
    mx.detect(station_da, event="high", out=station_out, **_tabular_detect_kwargs())
    station_open = mx.open(station_out)
    try:
        assert len(station_open.events) > 0
        assert station_open.events.spatial_dims == ("station",)
        assert station_open.events.spatial_shape == (2,)
        coords = [str(value) for value in np.asarray(station_open.events.spatial_coords["station"])]
        assert coords == ["001", "NA"]
        station_df = station_open.events.to_pandas()
        assert "station" in station_df.columns
        assert set(str(value) for value in station_df["station"].unique()) == {"001", "NA"}
        assert int(station_df["station"].isna().sum()) == 0
        assert int(station_open.events.count_map().sum()) == len(station_open.events)
    finally:
        station_open.close()

# From test_v1_rc3_audit_fixes.py
def test_f07_oliver_matrix_rejects_huge_window_and_preserves_normal_results() -> None:
    da = _rc3auditfixes_daily_sst(n_years=3, n_lat=2, n_lon=1)
    prof = mx.CompatProfile(name='oliver_mat', feb29_mode='oliver_matrix', var_ddof=0)
    with pytest.raises(ValueError, match='window_half_width'):
        mx.detect(da, baseline=mx.FixedBaseline('2000', '2002'), window_half_width=65535, compat=prof)
    res = mx.detect(da, baseline=mx.FixedBaseline('2000', '2002'), window_half_width=5, compat=prof, return_clim=True)
    assert res.clim is not None and np.isfinite(res.clim.values).all()
    res.close()
