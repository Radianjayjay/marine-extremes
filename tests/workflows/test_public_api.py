import ast
import asyncio
import inspect
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
import xarray as xr

import marine_extremes as mx
from tests.support.synthetic import make_catalog_sst

EXPECTED_EXPORTS = {
    "__version__",
    "CATEGORY_MISSING",
    "COMPAT_PRESETS",
    "CompatProfile",
    "DetrendedBaseline",
    "DetectResult",
    "EventCatalog",
    "ExecutionPlan",
    "ExternalClimatology",
    "FixedBaseline",
    "FixedThreshold",
    "LazyMask",
    "MovingBaseline",
    "ShardBounds",
    "ShardSpec",
    "SpoolHandle",
    "build_mask",
    "compute_climatology",
    "fit_seasonal",
    "compound_events",
    "plot_diagnostics",
    "detect",
    "init_zarr_output",
    "merge_shards",
    "open_shards",
    "open",
    "open_spool",
    "parse_shard",
    "plan",
    "resolve_compat",
    "run_from_config",
}


EXPECTED_SIGNATURES: dict[str, tuple[tuple[str, ...], dict[str, Any], dict[str, Any]]] = {
    "detect": (
        (
            "data", "var", "time", "time_dim", "squeeze_singleton", "event", "baseline",
            "detect_period", "pctile_high", "pctile_low", "threshold_method", "std_high",
            "std_low", "freq", "window_half_width", "smooth_width", "min_duration", "max_gap",
            "max_pad_length", "min_valid_fraction", "min_valid_count", "lower_bound",
            "bound_policy", "mask", "align_time", "region", "compat", "calendar", "return_clim",
            "return_valid_count", "return_intensity_ts", "return_daily_category_ts",
            "return_event_category_ts", "return_diagnostics", "working_dtype", "clim_dtype",
            "intensity_dtype", "events_dtype", "memory_limit", "out", "out_format", "mat_layout",
            "clim_out", "progress", "io_strategy", "spool_dir", "cache_dir", "shard", "zarr_region",
            "provenance", "resume", "output_layout", "lat_chunk_size",
        ),
        {
            "var": None, "time": None, "time_dim": "auto", "squeeze_singleton": False,
            "event": "high", "baseline": None, "detect_period": None, "pctile_high": 0.9,
            "pctile_low": 0.1, "threshold_method": "percentile", "std_high": 1.0, "std_low": 1.0,
            "freq": "daily", "window_half_width": None, "smooth_width": None,
            "min_duration": None, "max_gap": None, "max_pad_length": 0,
            "min_valid_fraction": 0.0, "min_valid_count": 0, "lower_bound": None,
            "bound_policy": "flag", "mask": None, "align_time": "exact", "region": None,
            "compat": "standard", "calendar": None, "return_clim": True,
            "return_valid_count": False, "return_intensity_ts": True,
            "return_daily_category_ts": True, "return_event_category_ts": False,
            "return_diagnostics": False, "working_dtype": "float32", "clim_dtype": "float64",
            "intensity_dtype": "float64", "events_dtype": "float64", "memory_limit": "auto",
            "out": None, "out_format": None, "mat_layout": "v73", "clim_out": None,
            "progress": False, "io_strategy": "auto", "spool_dir": None, "cache_dir": None,
            "shard": None, "zarr_region": False, "provenance": "full", "resume": False,
            "output_layout": "single", "lat_chunk_size": None,
        },
        {},
    ),
    "compute_climatology": (
        (
            "data", "var", "time", "time_dim", "squeeze_singleton", "baseline", "pctile_high",
            "pctile_low", "threshold_method", "std_high", "std_low", "freq",
            "window_half_width", "smooth_width", "min_valid_fraction", "min_valid_count",
            "region", "return_valid_count", "mask", "align_time", "compat", "calendar",
            "working_dtype", "memory_limit", "shard",
        ),
        {
            "var": None, "time": None, "time_dim": "auto", "squeeze_singleton": False,
            "baseline": None, "pctile_high": 0.9, "pctile_low": 0.1,
            "threshold_method": "percentile", "std_high": 1.0, "std_low": 1.0,
            "freq": "daily", "window_half_width": None, "smooth_width": None,
            "min_valid_fraction": 0.0, "min_valid_count": 0, "region": None,
            "return_valid_count": False, "mask": None, "align_time": "exact",
            "compat": "standard", "calendar": None, "working_dtype": "float32",
            "memory_limit": "auto", "shard": None,
        },
        {},
    ),
    "open_spool": (
        (
            "data", "var", "time", "time_dim", "squeeze_singleton", "mask", "align_time",
            "region", "working_dtype", "memory_limit", "spool_dir", "cache_dir", "progress",
            "shard",
        ),
        {
            "var": None, "time": None, "time_dim": "auto", "squeeze_singleton": False,
            "mask": None, "align_time": "exact", "region": None, "working_dtype": "float32",
            "memory_limit": "auto", "spool_dir": None, "cache_dir": None, "progress": False,
            "shard": None,
        },
        {},
    ),
    "open": (
        ("path", "events_in_memory", "allow_incomplete", "dtype", "keep_default_na"),
        {"events_in_memory": False, "allow_incomplete": False, "dtype": None, "keep_default_na": None},
        {},
    ),
    "open_shards": (("inputs",), {}, {}),
    "merge_shards": (
        ("inputs", "out", "clim_out", "delete_shards"),
        {"clim_out": None, "delete_shards": False},
        {},
    ),
    "init_zarr_output": (
        (
            "data", "out", "shard_count", "var", "time", "time_dim", "squeeze_singleton",
            "event", "baseline", "detect_period", "freq", "region", "calendar",
            "return_clim", "return_valid_count", "return_intensity_ts",
            "return_daily_category_ts", "return_event_category_ts", "return_diagnostics",
            "clim_dtype", "intensity_dtype", "events_dtype", "mask", "align_time",
            "working_dtype", "resume", "reinitialize", "detection_options",
        ),
        {
            "var": None, "time": None, "time_dim": "auto", "squeeze_singleton": False,
            "event": "high", "baseline": None, "detect_period": None, "freq": "daily",
            "region": None, "calendar": None, "return_clim": True, "return_valid_count": False,
            "return_intensity_ts": True, "return_daily_category_ts": True,
            "return_event_category_ts": False, "return_diagnostics": False,
            "clim_dtype": "float64", "intensity_dtype": "float64", "events_dtype": "float64",
            "mask": None, "align_time": "exact", "working_dtype": "float32",
            "resume": False, "reinitialize": False,
        },
        {
            "shard_count": inspect.Parameter.empty,
            "detection_options": inspect.Parameter.VAR_KEYWORD,
        },
    ),
    "build_mask": (
        (
            "data", "mask", "invert_mask", "aux", "aux_max", "aux_min", "aux_inclusive",
            "aux_exclude_value", "aux_na_value", "aux_nan_as_valid", "exclude_value", "atol",
            "exclude_range", "valid_range", "scope", "max_excluded_fraction", "time_dim",
            "align_time",
        ),
        {
            "data": None, "mask": None, "invert_mask": False, "aux": None, "aux_max": None,
            "aux_min": None, "aux_inclusive": True, "aux_exclude_value": None,
            "aux_na_value": None, "aux_nan_as_valid": None, "exclude_value": None,
            "atol": 1e-6, "exclude_range": None, "valid_range": None, "scope": "step",
            "max_excluded_fraction": 0.0, "time_dim": "auto", "align_time": "exact",
        },
        {},
    ),
    "run_from_config": (
        ("path", "shard", "zarr_region", "resume"),
        {"shard": None, "zarr_region": None, "resume": False},
        {},
    ),
    "fit_seasonal": (
        (
            "data", "period", "time_dim", "freq", "harmonics", "pctile_high", "pctile_low",
            "pool_radius", "min_valid_count",
        ),
        {
            "period": None, "time_dim": "time", "freq": "daily", "harmonics": 2,
            "pctile_high": 0.9, "pctile_low": 0.1, "pool_radius": 0, "min_valid_count": 1,
        },
        {},
    ),
    "compound_events": (
        ("left", "right", "left_event", "right_event", "basis", "lag"),
        {"left_event": "high", "right_event": "low", "basis": "event", "lag": 0},
        {},
    ),
    "plot_diagnostics": (("result", "indices"), {}, {"indices": inspect.Parameter.VAR_KEYWORD}),
}


POSITIONAL_ARGS: dict[str, tuple[str, ...]] = {
    "detect": ("data",),
    "compute_climatology": ("data",),
    "open_spool": ("data",),
    "open": ("path", "events_in_memory"),
    "open_shards": ("inputs",),
    "merge_shards": ("inputs", "out"),
    "init_zarr_output": ("data", "out"),
    "build_mask": ("data",),
    "run_from_config": ("path",),
    "fit_seasonal": ("data",),
    "compound_events": ("left", "right"),
    "plot_diagnostics": ("result",),
}


def _assert_positive_int(value: Any, label: str) -> int:
    assert isinstance(value, (int, np.integer)) and not isinstance(value, (bool, np.bool_)), (
        f"{label} must be an integer, got {value!r}"
    )
    assert int(value) > 0, f"{label} must be positive, got {value!r}"
    return int(value)


def _run_cli_callable(module: str, attr: str, *args: str) -> subprocess.CompletedProcess[str]:
    python_dir = Path(mx.__file__).resolve().parent.parent
    env = os.environ.copy()
    env["PYTHONPATH"] = str(python_dir) + os.pathsep + env.get("PYTHONPATH", "")
    return subprocess.run(
        [sys.executable, "-c", f"from {module} import {attr}; {attr}()", *args],
        capture_output=True, text=True, env=env, check=False,
    )


def _extract_tool_text(call_res: object) -> str:
    content = getattr(call_res, "content", None)
    if content is None:
        content = call_res[0] if isinstance(call_res, tuple) and len(call_res) == 2 else call_res
    return content[0].text


def _is_error(res: object) -> bool:
    return bool(getattr(res, "is_error", getattr(res, "isError", False)))


def _call_mcp_tool(server: Any, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    res = asyncio.run(server.call_tool(name, arguments))
    assert not _is_error(res), f"MCP tool {name} returned an error: {res!r}"
    payload = json.loads(_extract_tool_text(res))
    assert isinstance(payload, dict)
    return payload


def _assert_da_values_equal(left: xr.DataArray, right: xr.DataArray) -> None:
    assert left.dims == right.dims and left.shape == right.shape
    assert left.dtype == right.dtype
    assert set(left.coords) == set(right.coords)
    for coord in left.coords:
        np.testing.assert_array_equal(left.coords[coord].values, right.coords[coord].values)
    np.testing.assert_array_equal(left.values, right.values)


def _monthly_sst() -> xr.DataArray:
    dates = pd.date_range("2000-01-01", periods=60, freq="MS")
    rng = np.random.default_rng(20260102)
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


def test_public_all_exports_are_locked_and_documented() -> None:
    assert isinstance(mx.__all__, (list, tuple))
    assert len(mx.__all__) == len(set(mx.__all__)), "duplicate names in marine_extremes.__all__"
    assert set(mx.__all__) == EXPECTED_EXPORTS
    for name in mx.__all__:
        obj = getattr(mx, name)
        assert getattr(obj, "__doc__", None), f"exported symbol {name!r} lacks a docstring"
    assert re.match(r"^\d+\.\d+\.\d+(?:(?:a|b|rc)\d+|(?:\.post\d+)|(?:\.dev\d+)|[.\-+][A-Za-z0-9.\-+]+)?$", mx.__version__)


@pytest.mark.parametrize("name", sorted(EXPECTED_SIGNATURES))
def test_public_callable_signature_and_defaults(name: str) -> None:
    params, defaults, kinds = EXPECTED_SIGNATURES[name]
    sig = inspect.signature(getattr(mx, name))
    assert tuple(sig.parameters) == params, f"parameter surface changed for {name}"
    first = sig.parameters[params[0]]
    assert first.default == defaults.get(params[0], inspect.Parameter.empty)
    positional = set(POSITIONAL_ARGS[name])
    for pname, param in sig.parameters.items():
        if pname in kinds:
            expected_kind = kinds[pname]
            if expected_kind is inspect.Parameter.empty:
                assert param.default is inspect.Parameter.empty, f"{name}.{pname} must be required"
            else:
                assert param.kind == expected_kind, f"{name}.{pname} parameter kind changed"
        elif pname in positional:
            assert param.kind == inspect.Parameter.POSITIONAL_OR_KEYWORD, (
                f"{name}.{pname} must remain positional-or-keyword"
            )
        else:
            assert param.kind == inspect.Parameter.KEYWORD_ONLY, (
                f"{name}.{pname} must remain keyword-only"
            )
    for pname, expected in defaults.items():
        param = sig.parameters[pname]
        if pname in kinds and kinds[pname] is inspect.Parameter.empty:
            continue
        if pname not in kinds or kinds[pname] is not inspect.Parameter.VAR_KEYWORD:
            assert param.default == expected, f"{name}.{pname} default changed"


def test_schema_version_metadata_exists_and_is_positive() -> None:
    import marine_extremes.baselines as baselines_mod
    import marine_extremes.parameters as parameters_mod
    import marine_extremes.spool_cache as spool_cache_mod

    da = make_catalog_sst()
    result = mx.detect(da, event="high", return_clim=False, return_intensity_ts=False,
                       return_daily_category_ts=False, max_gap=2)
    provenance_version = _assert_positive_int(
        result.metadata["provenance_schema"], "result.metadata['provenance_schema']"
    )
    for candidate in ("PROVENANCE_SCHEMA_VERSION", "PROVENANCE_SCHEMA"):
        if hasattr(parameters_mod, candidate):
            assert _assert_positive_int(getattr(parameters_mod, candidate), candidate) == provenance_version

    detrended = mx.compute_climatology(da, baseline=mx.DetrendedBaseline())
    detrend_version = _assert_positive_int(
        detrended.attrs["detrend_schema_version"], "detrended.attrs['detrend_schema_version']"
    )
    for candidate in ("DETREND_SCHEMA_VERSION", "DETRENDED_SCHEMA_VERSION"):
        if hasattr(baselines_mod, candidate):
            assert _assert_positive_int(getattr(baselines_mod, candidate), candidate) == detrend_version

    # Spool cache layout format is part of the cache identity and must stay a positive integer.
    spool_format_values: list[int] = []
    for candidate in (
        "SPOOL_CACHE_VERSION", "SPOOL_CACHE_FORMAT", "CACHE_VERSION", "CACHE_FORMAT",
        "SPOOL_FORMAT_VERSION",
    ):
        if hasattr(spool_cache_mod, candidate):
            value = _assert_positive_int(getattr(spool_cache_mod, candidate), candidate)
            spool_format_values.append(value)
    source = Path(inspect.getfile(spool_cache_mod)).read_text(encoding="utf-8")
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node, ast.Dict):
            for key, value in zip(node.keys, node.values, strict=False):
                if (
                    isinstance(key, ast.Constant)
                    and key.value == "format"
                    and isinstance(value, ast.Constant)
                    and isinstance(value.value, int)
                ):
                    spool_format_values.append(_assert_positive_int(value.value, "spool cache format"))
    assert spool_format_values, "spool cache format version must exist as a positive integer"
    assert len(set(spool_format_values)) == 1


def test_cli_help_surfaces_and_invalid_config_exit_code(tmp_path: Path) -> None:
    run_help = _run_cli_callable("marine_extremes.config", "main", "--help")
    assert run_help.returncode == 0, run_help.stderr
    assert "marine-extremes-run" in run_help.stdout
    for flag in ("--shard", "--zarr-region", "--init-zarr", "--shards"):
        assert flag in run_help.stdout

    merge_help = _run_cli_callable("marine_extremes.sharding", "main_merge", "--help")
    assert merge_help.returncode == 0, merge_help.stderr
    assert "marine-extremes-merge" in merge_help.stdout
    for flag in ("--out", "--clim-out", "--delete-shards"):
        assert flag in merge_help.stdout

    invalid = tmp_path / "invalid.yaml"
    invalid.write_text("data: missing.nc\nout: out.nc\nnot_a_supported_option: true\n", encoding="utf-8")
    bad_run = _run_cli_callable("marine_extremes.config", "main", str(invalid))
    assert bad_run.returncode != 0
    assert (bad_run.stderr + bad_run.stdout).strip()

    missing = tmp_path / "missing.yaml"
    missing_run = _run_cli_callable("marine_extremes.config", "main", str(missing))
    assert missing_run.returncode != 0

    bad_init = _run_cli_callable("marine_extremes.config", "main", str(invalid), "--init-zarr")
    assert bad_init.returncode != 0


def test_mcp_five_tools_schemas_and_payload_structures(tmp_path: Path) -> None:
    pytest.importorskip("mcp")
    from marine_extremes import mcp_server

    da = make_catalog_sst()
    input_nc = tmp_path / "input.nc"
    da.to_netcdf(input_nc)
    server = mcp_server.create_mcp_server()
    tools = {tool.name: tool for tool in asyncio.run(server.list_tools())}
    expected_tools = {"inspect_dataset", "detect_extremes", "run_config", "query_events", "summarize_result"}
    assert set(tools) == expected_tools

    expected_schema: dict[str, tuple[set[str], set[str]]] = {
        "inspect_dataset": ({"path", "var", "time_dim"}, {"path"}),
        "detect_extremes": (
            {"path", "out", "var", "event", "baseline_type", "freq", "max_gap", "region", "sample_limit"},
            {"path", "out"},
        ),
        "run_config": ({"config_path", "shard", "zarr_region", "sample_limit"}, {"config_path"}),
        "query_events": (
            {"result_path", "coords", "indices", "event_type", "sort_by", "limit"},
            {"result_path"},
        ),
        "summarize_result": ({"result_path", "by", "region"}, {"result_path"}),
    }
    for name, (props, required) in expected_schema.items():
        tool = tools[name]
        schema = getattr(tool, "input_schema", None) or tool.inputSchema
        if name == "detect_extremes":
            assert schema["properties"]["working_dtype"]["default"] == "float32"
        assert props <= set(schema["properties"]), f"{name} schema missing properties"
        assert required <= set(schema.get("required", [])), f"{name} schema missing required fields"
        assert schema.get("properties")

    inspected = _call_mcp_tool(server, "inspect_dataset", {"path": str(input_nc)})
    assert {"path", "n_files", "dims", "data_vars", "recommended_var", "recommended_freq",
            "time_dim", "time_range", "spatial_coords", "notes"} <= set(inspected)
    assert inspected["recommended_var"] in {None, "sst"}
    assert inspected["recommended_freq"] in {"daily", None}

    out_nc = tmp_path / "mcp_out.nc"
    detected = _call_mcp_tool(
        server, "detect_extremes",
        {"path": str(input_nc), "out": str(out_nc), "var": "sst", "event": "both", "sample_limit": 2},
    )
    assert {"out_path", "n_events", "spatial_dims", "spatial_shape", "metadata", "warnings",
            "sample_events"} <= set(detected)
    assert Path(detected["out_path"]) == out_nc and out_nc.is_file()
    assert detected["n_events"] > 0
    assert detected["spatial_dims"] == ["lat", "lon"] and detected["spatial_shape"] == [2, 2]
    assert len(detected["sample_events"]) <= 2

    config_path = tmp_path / "config.json"
    config_out = tmp_path / "config_out.nc"
    config_path.write_text(
        json.dumps({"data": str(input_nc), "out": str(config_out), "event": "both"}), encoding="utf-8"
    )
    configured = _call_mcp_tool(server, "run_config", {"config_path": str(config_path), "sample_limit": 1})
    assert {"out_path", "n_events", "spatial_dims", "spatial_shape", "metadata", "warnings",
            "sample_events"} <= set(configured)
    assert Path(configured["out_path"]) == config_out and config_out.is_file()
    assert configured["n_events"] == detected["n_events"]
    for response in (detected, configured):
        assert response["metadata"]["working_dtype"] == "float32"
    assert len(configured["sample_events"]) <= 1

    queried = _call_mcp_tool(
        server, "query_events",
        {"result_path": str(out_nc), "coords": {"lat": -30.0, "lon": 150.0},
         "event_type": "mhw", "sort_by": "int_max", "descending": True, "limit": 2},
    )
    assert {"result_path", "spatial_dims", "total_matched", "returned", "truncated", "events"} <= set(queried)
    assert queried["total_matched"] >= 1
    assert queried["returned"] == len(queried["events"]) <= 2
    assert queried["truncated"] == (queried["total_matched"] > queried["returned"])
    assert all(ev["event_type"] == "high" for ev in queried["events"])

    summarized = _call_mcp_tool(server, "summarize_result", {"result_path": str(out_nc)})
    assert {"result_path", "metadata", "spatial_dims", "spatial_shape", "n_events",
            "spatial_counts", "by_event_type", "by_category_max", "by_start_year", "duration",
            "max_abs_intensity"} <= set(summarized)
    assert summarized["n_events"] == detected["n_events"]
    assert "high" in summarized["by_event_type"] and "low" in summarized["by_event_type"]
    assert summarized["spatial_counts"]["n_pixels"] == 4

    grouped = _call_mcp_tool(
        server, "summarize_result", {"result_path": str(out_nc), "by": "year"}
    )
    assert {"result_path", "by", "region", "groups"} <= set(grouped)
    assert grouped["by"] == "year" and isinstance(grouped["groups"], list)


def test_monthly_doy_compat_and_clim_vs_companion_seas(tmp_path: Path) -> None:
    da = _monthly_sst()
    out_nc = tmp_path / "monthly.nc"
    clim_nc = tmp_path / "monthly_clim.nc"
    result = mx.detect(da, freq="monthly", event="both", max_gap=0, out=out_nc, clim_out=clim_nc)

    assert result.clim is not None and result.clim.dims == ("lat", "lon", "doy")
    np.testing.assert_array_equal(result.clim.coords["doy"].values, np.arange(1, 13))
    assert len(result.events) > 0
    assert result.clim.name == "clim"
    expected = mx.compute_climatology(da, freq="monthly")
    assert expected["seas"].name == "seas"
    _assert_da_values_equal(result.clim, expected["seas"])
    _assert_da_values_equal(result.thresh_high, expected["thresh_high"])
    _assert_da_values_equal(result.thresh_low, expected["thresh_low"])

    reopened = mx.open(out_nc)
    try:
        _assert_da_values_equal(reopened.clim, result.clim)
        np.testing.assert_array_equal(reopened.clim.coords["doy"].values, np.arange(1, 13))
        count_map = reopened.events.count_map()
        assert count_map.dims == ("lat", "lon")
        assert int(count_map.sum()) == len(reopened.events)
    finally:
        reopened.close()

    with xr.open_dataset(out_nc) as ds:
        assert "clim" in ds.data_vars and "seas" not in ds.data_vars
        np.testing.assert_array_equal(ds["clim"].coords["doy"].values, np.arange(1, 13))
        _assert_da_values_equal(ds["clim"], result.clim)

    with xr.open_dataset(clim_nc) as clim_ds:
        assert {"seas", "thresh_high"} <= set(clim_ds.data_vars)
        np.testing.assert_array_equal(clim_ds["seas"].coords["doy"].values, np.arange(1, 13))
        _assert_da_values_equal(clim_ds["seas"], result.clim)
        external = mx.ExternalClimatology.from_dataset(clim_ds)
        _assert_da_values_equal(external.seas, result.clim)
        _assert_da_values_equal(external.thresh_high, result.thresh_high)

    replayed = mx.detect(da, freq="monthly", event="both", max_gap=0, baseline=external)
    pd.testing.assert_frame_equal(replayed.events.to_pandas(), result.events.to_pandas())
