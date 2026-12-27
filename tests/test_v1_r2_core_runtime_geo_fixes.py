"""Regressions for the v1 R2 core, runtime, geography, and builder fixes."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import time
from html.parser import HTMLParser
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import xarray as xr

import marine_extremes as mx
from marine_extremes import calendar, runtime, spool_cache, streaming
from marine_extremes.spool import TileSpoolStore

ROOT = Path(__file__).resolve().parents[1]
NODE = shutil.which("node")


def _grid(*, n_time: int = 40, n_lat: int = 4, n_lon: int = 2, dtype=np.float64) -> xr.DataArray:
    values = np.arange(n_time * n_lat * n_lon, dtype=dtype).reshape(n_time, n_lat, n_lon)
    values = dtype(20) + np.sin(values / 17)
    return xr.DataArray(
        values,
        dims=("time", "lat", "lon"),
        coords={
            "time": pd.date_range("2000-01-01", periods=n_time),
            "lat": np.arange(n_lat, dtype=float),
            "lon": np.arange(n_lon, dtype=float) + 100,
        },
        name="sst",
    )


def _assert_same_result(actual, expected) -> None:
    pd.testing.assert_frame_equal(actual.events.to_pandas(), expected.events.to_pandas(), check_exact=True)
    for name in ("clim", "thresh_high", "n_valid"):
        left, right = getattr(actual, name), getattr(expected, name)
        if left is not None or right is not None:
            np.testing.assert_array_equal(left.values, right.values)


def test_r2_01_flat_shard_preread_uses_baked_absolute_mask_rows(tmp_path: Path) -> None:
    data = _grid(n_lat=2, n_lon=6)
    mask = np.ones((2, 6), dtype=bool)
    mask[1, 2] = False
    mask[0, 5] = False
    for shard in range(4):
        options = dict(
            baseline=mx.FixedThreshold(20.0),
            mask=mask,
            region={"lon": [100, 103]},
            shard=(shard, 4),
            return_clim=True,
            min_duration=1,
        )
        with mx.detect(data, io_strategy="tile", **options) as expected:
            with mx.detect(data, io_strategy="preread", **options) as actual:
                assert actual.metadata["timing_breakdown"]["io_strategy"] == "preread"
                _assert_same_result(actual, expected)
    assert not list(tmp_path.iterdir())


def test_r2_02_packed_auto_spool_matches_zarr_region_identity(tmp_path: Path) -> None:
    path = tmp_path / "packed.nc"
    _grid().to_netcdf(path, encoding={"sst": {"dtype": "int16", "scale_factor": 0.01, "add_offset": 20.0}})
    baseline = mx.FixedThreshold(20.0)
    store = mx.init_zarr_output(path, tmp_path / "packed.zarr", shard_count=2, baseline=baseline)
    for rank in range(2):
        with mx.open_spool(path, shard=(rank, 2), spool_dir=tmp_path / f"spool-{rank}") as spool:
            assert not spool.forced_float32
            with mx.detect(
                spool,
                baseline=baseline,
                shard=(rank, 2),
                out=store,
                zarr_region=True,
                return_clim=True,
            ):
                pass


def test_r2_02_f32_spool_with_f64_external_climatology_matches_zarr(tmp_path: Path) -> None:
    data = _grid()
    clim = mx.compute_climatology(data, baseline=mx.FixedBaseline("2000", "2000"))
    external = mx.ExternalClimatology.from_dataset(clim)
    with mx.open_spool(data, working_dtype="float32", spool_dir=tmp_path / "init-spool") as full_spool:
        store = mx.init_zarr_output(
            full_spool,
            tmp_path / "external.zarr",
            shard_count=2,
            baseline=external,
            working_dtype="auto",
        )
    for rank in range(2):
        with mx.open_spool(
            data, working_dtype="float32", shard=(rank, 2), spool_dir=tmp_path / f"worker-{rank}"
        ) as spool:
            with mx.detect(
                spool,
                baseline=external,
                working_dtype="auto",
                shard=(rank, 2),
                out=store,
                zarr_region=True,
                return_clim=True,
            ):
                pass


def _zarr_identity(path: Path) -> str:
    return spool_cache._files([path], include_zarr_chunks=True)[0][2]


def _write_v3_array(path: Path, chunks: dict[str, bytes]) -> None:
    (path / "sst").mkdir(parents=True)
    (path / "zarr.json").write_text('{"zarr_format":3,"node_type":"group"}')
    (path / "sst" / "zarr.json").write_text('{"zarr_format":3,"node_type":"array"}')
    for name, content in chunks.items():
        chunk = path / "sst" / name
        chunk.parent.mkdir(parents=True, exist_ok=True)
        chunk.write_bytes(content)


def test_r2_03_v3_slash_chunk_overwrite_invalidates_identity(tmp_path: Path) -> None:
    _write_v3_array(tmp_path / "v3.zarr", {"c/0/0/0": b"before"})
    before = _zarr_identity(tmp_path / "v3.zarr")
    (tmp_path / "v3.zarr" / "sst" / "c" / "0" / "0" / "0").write_bytes(b"after!")
    assert _zarr_identity(tmp_path / "v3.zarr") != before


def test_r2_03_v2_chunk_and_variable_named_c_are_hashed(tmp_path: Path) -> None:
    root = tmp_path / "v2.zarr"
    for variable in ("sst", "c"):
        (root / variable).mkdir(parents=True)
        (root / variable / ".zarray").write_text('{"zarr_format":2}')
        (root / variable / "0.0").write_bytes(b"before")
    (root / ".zgroup").write_text('{"zarr_format":2}')
    before = _zarr_identity(root)
    (root / "sst" / "0.0").write_bytes(b"after!")
    assert _zarr_identity(root) != before
    before = _zarr_identity(root)
    (root / "c" / "0.0").write_bytes(b"after!")
    assert _zarr_identity(root) != before


def test_r2_03_chunk_budget_stops_statting_later_arrays(tmp_path: Path, monkeypatch) -> None:
    root = tmp_path / "budget.zarr"
    _write_v3_array(root, {"c/0": b"a", "c/1": b"b"})
    _write_v3_array(tmp_path / "other.zarr", {"c/0": b"a"})
    other = tmp_path / "other.zarr" / "sst"
    other.rename(root / "z")
    monkeypatch.setattr(spool_cache, "_ZARR_CHUNK_STAT_BUDGET", 1)
    before = _zarr_identity(root)
    (root / "z" / "c" / "0").write_bytes(b"changed")
    assert _zarr_identity(root) == before


@pytest.mark.parametrize("lazy", [False, True])
def test_r2_04_external_threshold_validity_attrs_change_baseline_identity(lazy: bool) -> None:
    threshold = xr.DataArray(np.full((2, 3), 20.0), dims=("lat", "lon"), name="threshold")
    if lazy:
        threshold = threshold.chunk({})
    base = mx.FixedThreshold(threshold_high=threshold, climatology=10.0)
    before = spool_cache.baseline_identity(base, None)
    threshold.attrs["valid_range"] = [2, 30]
    assert spool_cache.baseline_identity(base, None) != before


def test_r2_05_cgroup_v2_counts_shmem_and_nonreclaimable_file(tmp_path: Path, monkeypatch) -> None:
    gib = 1024**3
    (tmp_path / "memory.max").write_text(str(8 * gib))
    (tmp_path / "memory.current").write_text(str(7 * gib))
    (tmp_path / "memory.stat").write_text(
        f"anon {gib}\nshmem {6 * gib}\nfile {6 * gib}\ninactive_file 0\nactive_file 0\n"
    )
    monkeypatch.setattr(runtime, "_cgroup_memory_dirs", lambda: [(tmp_path, "memory.max", "memory.current")])
    cap, available = runtime._cgroup_memory_limits()
    assert cap == 8 * gib
    assert available is not None and available <= gib


def test_r2_06_locked_live_spool_survives_stale_sweep(tmp_path: Path, monkeypatch) -> None:
    root = tmp_path / "spools"
    root.mkdir()
    with mx.open_spool(_grid(n_lat=2), spool_dir=root):
        live = next(root.glob(".mx_spool_*"))
        abandoned = root / ".mx_spool_abandoned"
        abandoned.mkdir()
        (abandoned / ".mx.lock").write_bytes(b"\0")
        (abandoned / "tile.bin").write_bytes(b"old")
        old = time.time() - 26 * 3600
        for directory in (live, abandoned):
            for path in (directory, *directory.iterdir()):
                os.utime(path, (old, old))
        monkeypatch.setattr(time, "time", lambda: old + 26 * 3600)
        runtime.resolve_spool_root(root, None, 1)
        assert live.is_dir()
        assert not abandoned.exists()


def test_r2_07_event_budget_allows_zero_directions_and_bounds_dense_events() -> None:
    common = dict(
        n_clim_time=400,
        n_det_time=400,
        return_clim=True,
        return_intensity_ts=True,
        return_daily_category_ts=True,
        return_event_category_ts=True,
        input_itemsize=8,
    )
    dense = streaming.estimate_max_tile_pixels(8 * 1024**2, n_event_dirs=2, **common)
    no_events = streaming.estimate_max_tile_pixels(8 * 1024**2, n_event_dirs=0, **common)
    assert dense >= 1
    assert no_events > dense


@pytest.mark.parametrize("fraction", [0.75, 0.80, 0.85])
def test_r2_07_explicit_preread_never_plans_over_budget(fraction: float, monkeypatch) -> None:
    data = _grid(n_time=120, n_lat=32, n_lon=16)
    array_bytes = data.size * np.dtype(np.float64).itemsize
    budget = int(array_bytes / fraction)
    budgets = []
    estimate = streaming.estimate_max_tile_pixels

    def record_budget(memory_limit_bytes, *args, **kwargs):
        budgets.append(memory_limit_bytes)
        return estimate(memory_limit_bytes, *args, **kwargs)

    monkeypatch.setattr(streaming, "estimate_max_tile_pixels", record_budget)
    plan = mx.plan(
        data,
        baseline=mx.FixedThreshold(20.0),
        io_strategy="preread",
        memory_limit=budget,
        return_clim=False,
        return_intensity=False,
        return_daily_category=False,
        return_event_category=False,
    )
    assert plan.feasible
    assert budgets[-1] == budget - array_bytes
    assert plan.estimated_peak_rss_bytes <= budget


def test_r2_07_flat_shard_preread_plan_is_feasible() -> None:
    plan = mx.plan(
        _grid(n_lat=2, n_lon=6),
        baseline=mx.FixedThreshold(20.0),
        io_strategy="preread",
        shard="3/4",
        memory_limit="8MiB",
    )
    assert plan.feasible


def test_r2_08_full_grid_threshold_slices_region_before_shard() -> None:
    data = _grid()
    threshold = xr.DataArray(
        np.full(data.shape[1:], 20.0), dims=("lat", "lon"),
        coords={"lat": data.lat, "lon": data.lon},
    )
    baseline = mx.FixedThreshold(threshold_high=threshold, climatology=10.0)
    region = {"lat": [1, 2]}
    with mx.detect(data, baseline=baseline, region=region, return_clim=True) as expected:
        parts = []
        for rank in range(2):
            part = mx.detect(data, baseline=baseline, region=region, shard=(rank, 2), return_clim=True)
            parts.append(part)
        actual_events = pd.concat([part.events.to_pandas() for part in parts], ignore_index=True)
        expected_events = expected.events.to_pandas()
        by = ["date_start", "lat", "lon"]
        pd.testing.assert_frame_equal(
            actual_events.sort_values(by).reset_index(drop=True),
            expected_events.sort_values(by).reset_index(drop=True),
            check_exact=True,
        )
        for part in parts:
            part.close()


def test_r2_09_curvilinear_cf_units_support_region_selection_and_roundtrip(tmp_path: Path) -> None:
    values = np.full((20, 2, 3), 25.0)
    data = xr.DataArray(
        values,
        dims=("time", "nlat", "nlon"),
        coords={
            "time": pd.date_range("2001-01-01", periods=20),
            "TLAT": (("nlat", "nlon"), [[10.0, 10.0, 10.0], [20.0, 20.0, 20.0]], {"units": "degrees_north"}),
            "TLONG": (("nlat", "nlon"), [[100.0, 110.0, 120.0], [100.0, 110.0, 120.0]], {"units": "degrees_east"}),
        },
        name="sst",
    )
    with mx.detect(
        data,
        baseline=mx.FixedThreshold(20.0),
        region={"lat": [15, 25], "lon": [105, 115]},
        min_duration=1,
    ) as result:
        assert len(result.events) > 0
        assert len(result.events.sel(lat=20.1, lon=110.1)) > 0
        assert result.events.geographic_coords["lat"].dims == ("nlat", "nlon")
        for suffix in ("nc", "zarr"):
            path = result.save(tmp_path / f"curvilinear.{suffix}")
            with mx.open(path) as reopened:
                assert reopened.events.geographic_coords["lat"].shape == (2, 3)
                assert len(reopened.events.sel(lat=20.1, lon=110.1)) > 0


def test_r2_10_360_day_iso_offset_preserves_microseconds_and_normalizes_utc() -> None:
    info = calendar.encode_time_axis(
        np.array(["2001-02-30T00:30:00.123456+01:00"]), calendar="360_day"
    )
    value = info.raw_time[0]
    assert (value.year, value.month, value.day) == (2001, 2, 29)
    assert (value.hour, value.minute, value.second, value.microsecond) == (23, 30, 0, 123456)


@pytest.mark.parametrize("offset", ["+00:00", "+00", "Z", "-00:00"])
def test_r2_10_noleap_iso_zero_offsets_are_accepted(offset: str) -> None:
    info = calendar.encode_time_axis(np.array([f"2001-01-01T00:00:00{offset}"]), calendar="noleap")
    value = info.raw_time[0]
    assert (value.year, value.month, value.day, value.hour, value.microsecond) == (2001, 1, 1, 0, 0)


def test_r2_11_large_heatwaver_moving_plan_is_bounded() -> None:
    data = _grid(n_time=45 * 365, n_lat=2, n_lon=2, dtype=np.float32)
    plan = mx.plan(
        data,
        baseline=mx.MovingBaseline(window_years=1),
        compat="heatwaveR",
        window_half_width=16500,
        memory_limit="64MiB",
        return_clim=False,
        return_intensity_ts=False,
    )
    assert plan.feasible


def test_r2_12_release_tile_is_indexed_not_quadratic(tmp_path: Path) -> None:
    store = TileSpoolStore.__new__(TileSpoolStore)
    store.cache_path = None
    store._cached_strip = None
    paths = []
    for index in range(128):
        path = tmp_path / f"{index}.bin"
        path.touch()
        paths.append(path)
    store._tile_paths = {i: (paths[i], 1) for i in range(128)}
    store._strips = [(i, i + 1, paths[i]) for i in range(128)]
    store._strip_indices = {i: i for i in range(128)}
    strips = store._strips
    for index in range(128):
        store.release_tile(index)
    assert store._strips is strips and len(store._strips) == 128
    assert not store._tile_paths and not store._strip_indices
    assert not any(path.exists() for path in paths)


class _BuilderControls(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.controls: list[dict[str, object]] = []
        self._select: dict[str, object] | None = None
        self._option_has_value = False

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        values = dict(attrs)
        if tag == "input" and values.get("id"):
            self.controls.append({
                "id": values["id"], "type": values.get("type", "text"),
                "value": values.get("value") or "", "checked": "checked" in values,
            })
        elif tag == "select" and values.get("id"):
            self._select = {"id": values["id"], "type": "select", "value": "", "checked": False}
            self.controls.append(self._select)
        elif tag == "option" and self._select is not None:
            self._option_has_value = "value" in values
            if "selected" in values or not self._select["value"]:
                self._select["value"] = values.get("value") or ""

    def handle_endtag(self, tag: str) -> None:
        if tag == "select":
            self._select = None

    def handle_data(self, data: str) -> None:
        if self._select is not None and not self._option_has_value and not self._select["value"]:
            self._select["value"] = data.strip()


def test_r2_13_config_builder_import_and_zarr_validation() -> None:
    if NODE is None:
        pytest.skip("Node.js is required to execute the config builder")
    text = (ROOT / "docs" / "config-builder.html").read_text(encoding="utf-8")
    parser = _BuilderControls()
    parser.feed(text)
    for control in parser.controls:
        if control["id"] == "mask-mode":
            control["value"] = "none"
    start = text.index("const $ = (id)")
    javascript = text[start:text.index("const presets =", start)]
    import_start = text.index("// Only import fields")
    javascript += text[import_start:text.index('$("yaml-file")', import_start)]
    prelude = f"""
const controlsSpec = {json.dumps(parser.controls)};
const elements = {{}};
const controlElements = controlsSpec.map(spec => {{
  const el = {{...spec, dataset: {{}}, classList: {{toggle() {{}}}}, focus() {{}},
    closest() {{ return null; }}, addEventListener() {{}}}};
  elements[spec.id] = el;
  return el;
}});
const document = {{
  documentElement: {{lang: "en"}}, body: {{classList: {{toggle() {{}}}}}},
  querySelectorAll() {{ return controlElements; }},
  getElementById(id) {{
    if (!elements[id]) elements[id] = {{id, value: "", checked: false, dataset: {{}},
      classList: {{toggle() {{}}}}, focus() {{}}, closest() {{return null;}}, addEventListener() {{}}}};
    return elements[id];
  }},
}};
const window = {{}};
const jsyaml = {{load: JSON.parse, JSON_SCHEMA: null}};
const userTouched = new Set();
function pythonReader() {{ return "python reader"; }}
"""
    finish = r"""
syncVisibility = () => {};
render = () => {};
setView = () => {};
const valid = {data: "in.nc", out: "out.nc",
  baseline: {kind: "fixed", start: "2000", end: "2001", clim_data: "ref.nc"}};
importYaml(JSON.stringify(valid));
const expectedPassthrough = JSON.stringify(importedPassthrough);
let importFailed = false;
try { importYaml(JSON.stringify({data: "in.nc", out: "out.nc", unknown: 1})); }
catch (_) { importFailed = true; }
const passthroughRestored = importFailed && JSON.stringify(importedPassthrough) === expectedPassthrough;
for (const event of ["high", "low"]) {
  const cfg = {data: "in.nc", out: "out.nc", event,
    pctile_high: event === "high" ? 0.9 : null,
    pctile_low: event === "low" ? 0.1 : null,
    baseline: {kind: "fixed", start: "2000", end: "2001"}};
  importYaml(JSON.stringify(cfg));
}
let zeroGridError = "";
try {
  importYaml(JSON.stringify({data: "in.nc", out: "out.zarr", out_format: "zarr",
    shard: "0/2", zarr_region: true, return_clim: false, return_intensity_ts: false,
    return_daily_category_ts: false, return_event_category_ts: false, return_diagnostics: false,
    baseline: {kind: "fixed", start: "2000", end: "2001"}}));
} catch (error) { zeroGridError = String(error.message); }
console.log(JSON.stringify({passthroughRestored, highLowImports: true, zeroGridError}));
"""
    completed = subprocess.run(
        [NODE], input=prelude + javascript + finish, text=True, capture_output=True, check=False
    )
    assert completed.returncode == 0, completed.stderr
    result = json.loads(completed.stdout)
    assert result["passthroughRestored"]
    assert result["highLowImports"]
    assert "at least one grid output variable" in result["zeroGridError"]


def test_r2_14_constant_series_ulp_migration_is_documented() -> None:
    for path in (ROOT / "CHANGELOG.md", ROOT / "docs" / "reference.md", ROOT / "docs" / "reference.zh-CN.md"):
        text = path.read_text(encoding="utf-8")
        assert "1 ULP" in text
        assert re.search(r"sd\s*=\s*0\.0", text)
