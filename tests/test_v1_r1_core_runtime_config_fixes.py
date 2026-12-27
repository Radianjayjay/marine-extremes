"""Regression tests for Track B-Coordinator Round-1 five-model audit fixes."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import xarray as xr
import yaml

import marine_extremes as mx
from marine_extremes import runtime
from marine_extremes.calendar import build_period_mask, date_to_ymd_key, encode_time_axis
from marine_extremes.config import _extract_unscaled_int_fill_values, init_zarr_from_config, run_from_config
from marine_extremes.spool_cache import _files
from marine_extremes.streaming import estimate_max_tile_pixels

REPO_ROOT = Path(__file__).resolve().parents[1]


# R1-M01: Constant float64 temperatures produce exact mean and std=0 (no spurious cold/heat spells)
def test_r1_m01_constant_float64_std_baseline_no_false_events() -> None:
    time = pd.date_range("1991-01-01", periods=30 * 12, freq="MS")
    da = xr.DataArray(
        np.full((time.size, 2, 1), 20.1, dtype=np.float64),
        dims=("time", "lat", "lon"),
        coords={"time": time, "lat": [0.0, 1.0], "lon": [10.0]},
        name="sst",
    )
    for ev in ("low", "high", "both"):
        res = mx.detect(
            da,
            baseline=mx.FixedBaseline("1991", "2020"),
            freq="monthly",
            event=ev,
            threshold_method="std",
            std_high=0.5,
            std_low=0.5,
            return_clim=True,
        )
        assert len(res.events) == 0, f"Unexpected events for constant series under event={ev}"
        assert np.all(res.clim.values == 20.1)
        if res.thresh_high is not None:
            assert np.all(res.thresh_high.values == 20.1)
        if res.thresh_low is not None:
            assert np.all(res.thresh_low.values == 20.1)
        res.close()


# R1-M02: Caller-supplied ExternalClimatology & FixedThreshold arrays apply _mask_decoded_range
def test_r1_m02_external_and_fixed_threshold_dataset_valid_range_masked(tmp_path: Path) -> None:
    time = pd.date_range("2000-01-01", periods=10, freq="D")
    da = xr.DataArray(
        np.full((10, 1), 3.0, dtype=np.float64),
        dims=("time", "lat"),
        coords={"time": time, "lat": [0.0]},
        name="sst",
    )
    # Seasonal threshold=1.0 is outside valid_range=[2, 30] -> must be masked as NaN -> 0 events.
    clim_nc = tmp_path / "ext_clim.nc"
    ds_clim = xr.Dataset(
        {
            "seas": xr.DataArray(np.full((1, 366), 2.5, dtype=np.float64), dims=("lat", "doy")),
            "thresh_high": xr.DataArray(
                np.full((1, 366), 1.0, dtype=np.float64),
                dims=("lat", "doy"),
                attrs={"valid_range": [2.0, 30.0]},
            ),
        },
        coords={"lat": [0.0], "doy": np.arange(1, 367, dtype=np.int32)},
    )
    ds_clim.to_netcdf(clim_nc)

    r_path = mx.detect(da, baseline=mx.ExternalClimatology(seas=clim_nc, thresh_high=clim_nc), min_duration=5)
    with xr.open_dataset(clim_nc) as opened_ds:
        r_ds = mx.detect(da, baseline=mx.ExternalClimatology.from_dataset(opened_ds), min_duration=5)
    assert len(r_path.events) == 0
    assert len(r_ds.events) == 0
    r_path.close()
    r_ds.close()

    # Same for FixedThreshold with a caller-supplied DataArray having valid_range.
    th_da = xr.DataArray(
        np.array([1.0], dtype=np.float64),
        dims=("lat",),
        coords={"lat": [0.0]},
        attrs={"valid_range": [2.0, 30.0]},
    )
    r_ft = mx.detect(da, baseline=mx.FixedThreshold(threshold_high=th_da), min_duration=5)
    assert len(r_ft.events) == 0
    r_ft.close()


# R1-M03: cgroup memory_limit="auto" uses memory.stat anon/rss, not page-cache-inflated memory.current
def test_r1_m03_cgroup_auto_budget_ignores_reclaimable_page_cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cg = tmp_path / "cg"
    cg.mkdir()
    gib = 1024**3
    (cg / "memory.max").write_text(str(64 * gib), encoding="ascii")
    (cg / "memory.current").write_text(str(63 * gib), encoding="ascii")
    (cg / "memory.stat").write_text(f"anon {3 * gib}\nfile {60 * gib}\n", encoding="ascii")

    monkeypatch.setattr(runtime, "_cgroup_memory_dirs", lambda: [(cg, "memory.max", "memory.current")])
    cap, avail = runtime._cgroup_memory_limits()
    assert cap == 64 * gib
    assert avail == 61 * gib
    budget = runtime._compute_auto_memory_budget(avail, cap)
    assert budget == int(61 * gib * 0.8)


# R1-M04: Zarr directory fingerprinting skips chunk subtrees (O(#arrays), not O(#chunks))
def test_r1_m04_zarr_dir_fingerprint_skips_chunk_files(tmp_path: Path) -> None:
    store = tmp_path / "big.zarr"
    (store / "sst" / "c" / "0").mkdir(parents=True)
    (store / "zarr.json").write_text('{"zarr_format": 3, "node_type": "group"}', encoding="utf-8")
    (store / "sst" / "zarr.json").write_text('{"zarr_format": 3, "node_type": "array"}', encoding="utf-8")
    # Simulate thousands of chunk files under `c/`
    for i in range(200):
        (store / "sst" / "c" / "0" / str(i)).write_bytes(b"x")

    fp1 = _files([store])
    assert len(fp1) == 1 and fp1[0][1] == "zarr_meta_sha256"

    # Adding more chunks under `c/` must NOT change metadata-only O(#arrays) fingerprint or blow up size.
    (store / "sst" / "c" / "0" / "999").write_bytes(b"y")
    fp2 = _files([store])
    assert fp2 == fp1

    # Modifying array metadata DOES change the fingerprint.
    (store / "sst" / "zarr.json").write_text('{"zarr_format": 3, "node_type": "array", "v": 2}', encoding="utf-8")
    fp3 = _files([store])
    assert fp3 != fp1


# R1-M12: Tile sizing accounts for worst-case packed event columns
def test_r1_m12_tile_sizing_accounts_for_high_frequency_events() -> None:
    cap_normal = estimate_max_tile_pixels(
        1024**3, 0, 1000,
        return_clim=False, return_intensity_ts=False, return_daily_category_ts=False, return_event_category_ts=False,
        extra_curves_count=3, n_input_time=1000, min_duration=5, n_event_dirs=1,
    )
    cap_dense = estimate_max_tile_pixels(
        1024**3, 0, 1000,
        return_clim=False, return_intensity_ts=False, return_daily_category_ts=False, return_event_category_ts=False,
        extra_curves_count=3, n_input_time=1000, min_duration=1, n_event_dirs=2,
    )
    assert cap_dense < 10_000
    assert cap_dense < cap_normal


# R1-M16: Lossy float32 SpoolHandle does not collide with unrounded float64 experiment_hash
def test_r1_m16_float32_spool_handle_hash_distinct_from_float64(tmp_path: Path) -> None:
    time = pd.date_range("2000-01-01", periods=365, freq="D")
    da_f64 = xr.DataArray(
        np.full((365, 2, 2), 20.0 + 1e-8, dtype=np.float64),
        dims=("time", "lat", "lon"),
        coords={"time": time, "lat": [0.0, 1.0], "lon": [10.0, 11.0]},
        name="sst",
    )
    ref_f64 = xr.full_like(da_f64, 19.0, dtype=np.float64)
    base = mx.FixedBaseline(clim_data=ref_f64)

    r_direct = mx.detect(da_f64, baseline=base, working_dtype="auto")
    with mx.open_spool(da_f64, working_dtype="float32", spool_dir=tmp_path) as sp:
        r_spool = mx.detect(sp, baseline=base, working_dtype="auto")
    assert r_spool.metadata["experiment_hash"] != r_direct.metadata["experiment_hash"]
    r_direct.close()
    r_spool.close()


# R1-M17 & R1-S07: CLI/YAML mask+region matches Python API experiment_hash; --init-zarr rejects provenance='off'
def test_r1_m17_and_s07_cli_mask_region_hash_parity_and_init_zarr_provenance_guard(tmp_path: Path) -> None:
    time = pd.date_range("2000-01-01", periods=40, freq="D")
    lat = np.array([0.0, 1.0, 2.0, 3.0])
    lon = np.array([10.0, 11.0])
    da = xr.DataArray(
        np.full((40, 4, 2), 20.0, dtype=np.float32),
        dims=("time", "lat", "lon"),
        coords={"time": time, "lat": lat, "lon": lon},
        name="sst",
    )
    mask_da = xr.DataArray(
        np.array([[0.1, 0.2], [0.3, 0.4], [0.4, 0.2], [0.9, 0.9]], dtype=np.float32),
        dims=("lat", "lon"),
        coords={"lat": lat, "lon": lon},
        name="siconc",
    )
    data_nc = tmp_path / "sst.nc"
    mask_nc = tmp_path / "mask.nc"
    da.to_netcdf(data_nc)
    mask_da.to_netcdf(mask_nc)

    store = tmp_path / "region.zarr"
    reg = {"lat": [0.0, 2.0], "lon": [10.0, 11.0]}
    with xr.open_dataarray(mask_nc) as m_open:
        py_mask = mx.build_mask(aux=m_open, aux_max=0.5, aux_nan_as_valid=True)
        mx.init_zarr_output(data_nc, store, shard_count=2, baseline=mx.FixedBaseline("2000", "2000"), mask=py_mask, region=reg)

    cfg = {
        "data": str(data_nc),
        "out": str(store),
        "baseline": {"kind": "fixed", "start": "2000", "end": "2000"},
        "region": reg,
        "mask": {"aux_file": str(mask_nc), "aux": "siconc", "aux_max": 0.5, "aux_nan_as_valid": True},
    }
    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")

    # Worker from YAML config must match Python init_zarr_output experiment_hash!
    r0 = run_from_config(cfg_path, shard="0/2", zarr_region=True)
    r0.close()

    # provenance: off must fail fast on --init-zarr.
    cfg_off = dict(cfg, out=str(tmp_path / "bad.zarr"), provenance="off")
    cfg_off_path = tmp_path / "cfg_off.yaml"
    cfg_off_path.write_text(yaml.safe_dump(cfg_off), encoding="utf-8")
    with pytest.raises(ValueError, match="provenance"):
        init_zarr_from_config(cfg_off_path, shard_count=2)


# R1-S01: release.yml emits manifest py_version for build-only dispatch and guards EXPECTED_PY_VERSION
def test_r1_s01_release_workflow_build_only_sdist_check() -> None:
    text = (REPO_ROOT / ".github" / "workflows" / "release.yml").read_text(encoding="utf-8")
    assert "manifest_versions" in text
    assert "steps.manifest_versions.outputs.py_version" in text
    assert 'os.environ.get("EXPECTED_PY_VERSION", "")' in text


# R1-S02 & R1-S04: Flat shard preread/spool stays bounded to shard rows & stale spools swept
def test_r1_s02_and_s04_flat_shard_bounded_preread_and_stale_spool_sweep(tmp_path: Path) -> None:
    time = pd.date_range("2000-01-01", periods=30, freq="D")
    da = xr.DataArray(
        np.arange(30 * 2 * 6, dtype=np.float32).reshape(30, 2, 6),
        dims=("time", "lat", "lon"),
        coords={"time": time, "lat": [0.0, 1.0], "lon": np.arange(6, dtype=float)},
        name="sst",
    )
    nc = tmp_path / "flat.nc"
    da.to_netcdf(nc)

    # 4 shards over 2 outer rows -> flat shards; shard 2/4 only covers row 1 (pixels 6..9).
    r_tile = mx.detect(nc, baseline=mx.FixedBaseline("2000", "2000"), shard="2/4", io_strategy="tile", return_clim=True)
    r_pre = mx.detect(nc, baseline=mx.FixedBaseline("2000", "2000"), shard="2/4", io_strategy="preread", return_clim=True)
    r_sp = mx.detect(nc, baseline=mx.FixedBaseline("2000", "2000"), shard="2/4", io_strategy="transpose_spool", spool_dir=tmp_path, return_clim=True)
    assert np.allclose(r_tile.clim.values, r_pre.clim.values, equal_nan=True)
    assert np.allclose(r_tile.clim.values, r_sp.clim.values, equal_nan=True)
    r_tile.close()
    r_pre.close()
    r_sp.close()

    # Stale .mx_spool_* older than 24h without manifest.json is swept; cached one with manifest is preserved.
    stale = tmp_path / ".mx_spool_old_crash"
    stale.mkdir()
    old_t = 1_000_000_000.0
    os.utime(stale, (old_t, old_t))
    cached = tmp_path / ".mx_spool_cached_keep"
    cached.mkdir()
    (cached / "manifest.json").write_text("{}", encoding="utf-8")
    os.utime(cached, (old_t, old_t))

    removed = runtime.sweep_stale_spools(tmp_path)
    assert removed == 1
    assert not stale.exists()
    assert cached.exists()


# R1-S03: _extract_unscaled_int_fill_values rejects variables with valid_range/valid_min/valid_max
def test_r1_s03_aux_raw_int_opt_disabled_when_valid_range_present() -> None:
    da = xr.DataArray(
        np.array([100.0, 200.0], dtype=np.float32),
        dims=("x",),
        attrs={"valid_max": 10000},
    )
    da.encoding = {"dtype": np.dtype("int16"), "_FillValue": np.int16(-32767)}
    assert _extract_unscaled_int_fill_values(da) is None


# R1-S05 & R1-S06: Non-Gregorian ISO date strings & negative-year datetime64 bounds
def test_r1_s05_and_s06_non_gregorian_iso_and_bce_datetime64() -> None:
    cal = encode_time_axis(["2001-02-28", "2001-02-29", "2001-02-30"], calendar="360_day")
    assert cal.calendar == "360_day"
    assert cal.days.tolist() == [28, 29, 30]

    cal_all = encode_time_axis(["2001-02-28", "2001-02-29", "2001-03-01"], calendar="all_leap")
    assert cal_all.days.tolist() == [28, 29, 1]

    cal_jul = encode_time_axis(["1900-02-28", "1900-02-29", "1900-03-01"], calendar="julian")
    assert cal_jul.days.tolist() == [28, 29, 1]

    key = date_to_ymd_key(np.datetime64("-0001-01-01", "D"))
    assert key == -10000 + 101
    cal_bce = encode_time_axis(np.array([np.datetime64("-0001-01-01", "D"), np.datetime64("-0001-01-02", "D")]))
    mask = build_period_mask(cal_bce, start=np.datetime64("-0001-01-01", "D"), end=np.datetime64("-0001-01-01", "D"))
    assert mask.tolist() == [1, 0]


# R1-S08: config-builder.html single-direction threshold, max 65535 window, and YAML import of valid keys
def test_r1_s08_config_builder_threshold_window_cap_and_import() -> None:
    html = (REPO_ROOT / "docs" / "config-builder.html").read_text(encoding="utf-8")
    assert 'max="65535"' in html
    assert "fld-b-thi" in html and "fld-b-tlo" in html

    # Execute builder JS directly in Node (same slice pattern as test_v1_html_and_config_builder.py).
    start = html.index("const $ = (id)")
    end = html.index("function syncVisibility()", start)
    js_slice = html[start:end]
    node_test = r"""
const fs = require("fs");
const html = fs.readFileSync(process.argv[1], "utf8");
const inputs = new Map();
function makeEl(id, val = "", checked = false, tagName = "INPUT", options = []) {
  return {
    id, value: val, checked, hidden: false, disabled: false, textContent: "", innerHTML: "", dataset: {}, style: {},
    tagName, type: checked ? "checkbox" : "text", options,
    classList: { toggle() {}, add() {}, remove() {}, contains() { return false; } },
    setAttribute() {}, addEventListener() {}, focus() {}, closest() { return null; }, appendChild() {}, replaceChildren() {}, querySelector() { return null; }, querySelectorAll() { return []; },
  };
}
for (const m of html.matchAll(/<(input|select|textarea)[^>]*\bid="([^"]+)"[^>]*>/g)) {
  const tag = m[0];
  const tagName = m[1].toUpperCase();
  const id = m[2];
  const vmMatch = tag.match(/\bvalue="([^"]*)"/);
  const checked = /\bchecked\b/.test(tag);
  const el = makeEl(id, vmMatch ? vmMatch[1] : "", checked, tagName);
  const typeMatch = tag.match(/\btype="([^"]*)"/);
  if (typeMatch) el.type = typeMatch[1];
  inputs.set(id, el);
}
for (const m of html.matchAll(/<select[^>]*\bid="([^"]+)"[^>]*>([\s\S]*?)<\/select>/g)) {
  const el = inputs.get(m[1]);
  const opts = [...m[2].matchAll(/<option[^>]*value="([^"]*)"[^>]*>/g)].map(o => ({ value: o[1] }));
  el.options = opts;
  const selOpt = m[2].match(/<option[^>]*selected[^>]*value="([^"]*)"|<option[^>]*value="([^"]*)"[^>]*selected/);
  el.value = selOpt ? (selOpt[1] ?? selOpt[2]) : (opts[0] ? opts[0].value : "");
}
function pythonReader() { return "python reader"; }
function applyPreset() {}
function render() {}
function syncVisibility() {}
function showToast() {}
const document = {
  documentElement: { lang: "en" },
  body: { classList: { toggle() {}, add() {}, remove() {}, contains() { return false; } } },
  getElementById(id) { if (!inputs.has(id)) inputs.set(id, makeEl(id)); return inputs.get(id); },
  createElement() { return makeEl(""); },
  querySelector() { return null; },
  querySelectorAll() { return [...inputs.values()]; },
};
const window = { addEventListener() {}, location: { search: "" } };
const localStorage = { getItem() { return null; }, setItem() {} };
const jsyaml = { JSON_SCHEMA: 0, load: (s) => JSON.parse(s) };
""" + js_slice + r"""
// 1. Single-direction high threshold (pH=8.2) must NOT be blocked by default b-tlo=15.0
document.getElementById("data").value = "ph.nc";
document.getElementById("out").value = "ph_out.nc";
document.getElementById("event").value = "high";
document.getElementById("bkind").value = "threshold";
document.getElementById("b-thi").value = "8.2";
document.getElementById("b-tlo").value = "15.0";
const r1 = buildConfig();
if (r1.blocked) throw new Error("Single-direction high threshold blocked: " + JSON.stringify(r1.warns));
if (r1.cfg.baseline.threshold_high !== 8.2 || "threshold_low" in r1.cfg.baseline) {
  throw new Error("Unexpected single-direction threshold config: " + JSON.stringify(r1.cfg.baseline));
}

// 2. smooth_width=65536 must be blocked
document.getElementById("bkind").value = "fixed";
document.getElementById("smooth_width").value = "65536";
const r2 = buildConfig();
if (!r2.blocked) throw new Error("Expected smooth_width=65536 to be blocked");
document.getElementById("smooth_width").value = "";

// 3. importYaml accepts explicit defaults & aux_min / atol / clim_data
const sampleObj = {
  data: "sst.nc",
  out: "out.nc",
  working_dtype: "auto",
  baseline: { kind: "fixed", start: "1982", end: "2011", clim_data: "ref.nc" },
  mask: { aux: "deptho", aux_file: "bathy.nc", aux_min: 100, atol: 0.001, aux_nan_as_valid: true, invert_mask: false },
};
importYaml(JSON.stringify(sampleObj));
"""
    proc = subprocess.run(
        ["node", "-e", node_test, str(REPO_ROOT / "docs" / "config-builder.html")],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Node test failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
