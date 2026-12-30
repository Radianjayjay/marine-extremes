from __future__ import annotations

from pathlib import Path

import pytest
import xarray as xr

import marine_extremes as mx
from marine_extremes import api as api_mod
from marine_extremes import runtime
from marine_extremes import runtime as runtime_mod
from tests.support.synthetic import make_grid, make_sst_sic_grid


def test_resolve_spool_root_prefers_local_temp_and_warns_on_network_fs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    local_tmp = tmp_path / "local_tmp"
    nfs_out_dir = tmp_path / "nfs_out"
    local_tmp.mkdir()
    nfs_out_dir.mkdir()
    nfs_out = nfs_out_dir / "events.parquet"

    monkeypatch.setattr(runtime_mod.tempfile, "gettempdir", lambda: str(local_tmp))

    def fake_is_net(p: Path) -> tuple[bool, str | None]:
        if str(p).startswith(str(nfs_out_dir)):
            return True, "nfs4"
        return False, "ext4"

    monkeypatch.setattr(runtime_mod, "is_network_filesystem", fake_is_net)
    monkeypatch.setattr(runtime_mod, "check_spool_disk_space", lambda p, n: (True, n, n * 10))

    # 1. Local temp with space wins over NFS out_path.parent
    root, is_net, fs = runtime_mod.resolve_spool_root(None, nfs_out, 1024)
    assert root == local_tmp
    assert is_net is False
    assert fs == "ext4"

    # 2. If local temp lacks space, falls back to out_path.parent and flags network FS
    monkeypatch.setattr(
        runtime_mod,
        "check_spool_disk_space",
        lambda p, n: (str(p).startswith(str(nfs_out_dir)), n, n * 10 if str(p).startswith(str(nfs_out_dir)) else 0),
    )
    root2, is_net2, fs2 = runtime_mod.resolve_spool_root(None, nfs_out, 1024)
    assert root2 == nfs_out_dir
    assert is_net2 is True
    assert fs2 == "nfs4"

    # 3. Explicit spool_dir on NFS is honored and emits UserWarning in open_spool
    da = make_grid(n_years=2, n_lat=3, n_lon=4)
    with pytest.warns(UserWarning, match="network filesystem"):
        with mx.open_spool(da, spool_dir=nfs_out_dir) as sp:
            assert sp.n_bytes > 0


def test_filesystem_type_for_path_handles_stacked_overmounts_and_oserror(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mnt = tmp_path / "mnt" / "nas"
    sub = mnt / "sub"
    sub.mkdir(parents=True)
    mounts = tmp_path / "proc_mounts"
    mounts.write_text(
        f"rootfs / rootfs rw 0 0\n"
        f"/dev/sda1 / ext4 rw 0 0\n"
        f"systemd-1 {mnt} autofs rw 0 0\n"
        f"192.168.1.10:/export {mnt} nfs4 rw 0 0\n",
        encoding="utf-8",
    )
    assert runtime_mod.filesystem_type_for_path(sub, mounts_file=mounts) == "nfs4"
    assert runtime_mod.filesystem_type_for_path(tmp_path, mounts_file=mounts) == "ext4"

    # resolve_spool_root falls back cleanly when disk_usage raises OSError on temp dir.
    bad_tmp = tmp_path / "bad_tmp"
    good_out = tmp_path / "good_out"
    bad_tmp.mkdir()
    good_out.mkdir()
    monkeypatch.setattr(runtime_mod.tempfile, "gettempdir", lambda: str(bad_tmp))
    monkeypatch.setattr(runtime_mod, "is_network_filesystem", lambda p: (False, "ext4"))

    def flaky_disk_usage(p: Path, n: int) -> tuple[bool, int, int]:
        if str(p).startswith(str(bad_tmp)):
            raise PermissionError("inaccessible TMPDIR")
        return True, n, n * 10

    monkeypatch.setattr(runtime_mod, "check_spool_disk_space", flaky_disk_usage)
    root, is_net, fs = runtime_mod.resolve_spool_root(None, good_out / "ev.parquet", 1024)
    assert root == good_out
    assert is_net is False
    assert fs == "ext4"


@pytest.mark.parametrize("packed", [False, True])
def test_severe_spool_space_shortage_raises_and_plan_matches(tmp_path: Path, monkeypatch, packed) -> None:
    from marine_extremes import execution, planning

    sst_da, _ = make_sst_sic_grid(start="2001-01-01", end="2002-12-31", n_lat=8, n_lon=4)
    sst_path = tmp_path / "sst.nc"
    encoding = {"zlib": True, "complevel": 1, "chunksizes": (1, 8, 4)}
    if packed:
        encoding.update(dtype="int16", scale_factor=.01, _FillValue=-32768)
    xr.Dataset({"sst": sst_da.astype("float32")}).to_netcdf(sst_path, encoding={"sst": encoding})
    hint = "rounding near thresholds" if packed else "without losing input precision"
    small_spool = tmp_path / "tiny_spool"
    small_spool.mkdir()

    # Force transpose_spool selection and severe fallback condition with insufficient space.
    monkeypatch.setattr(execution, "_is_severe_spool_fallback", lambda size, n_tiles, n_files: True)
    monkeypatch.setattr(planning, "_is_severe_spool_fallback", lambda size, n_tiles, n_files: True)
    monkeypatch.setattr(
        execution,
        "choose_io_strategy",
        lambda *a, **kw: ("transpose_spool", "forced severe spool"),
    )
    monkeypatch.setattr(
        planning,
        "choose_io_strategy",
        lambda *a, **kw: ("transpose_spool", "forced severe spool"),
    )
    monkeypatch.setattr(api_mod, "choose_io_strategy", lambda *a, **kw: ("transpose_spool", "forced severe spool"))
    monkeypatch.setattr(execution, "check_spool_disk_space", lambda root, size: (False, int(1.15 * size), 1024))
    monkeypatch.setattr(runtime, "check_spool_disk_space", lambda root, size: (False, int(1.15 * size), 1024))
    monkeypatch.setattr(runtime, "_safe_spool_space_ok", lambda root, size: False)

    # auto raises OSError instead of silently falling back to slow tile mode; float64 on float32 adds hint.
    with pytest.raises(OSError, match=f"working_dtype='float32'.*{hint}"):
        mx.detect(
            sst_path, var="sst", io_strategy="auto", spool_dir=small_spool, working_dtype="float64",
            baseline=mx.FixedThreshold(threshold_high=25.0),
        )

    # mx.plan() matches: keeps transpose_spool & non-zero spool_disk_bytes, feasible=False, reports spool_root.
    p = mx.plan(
        sst_path, var="sst", io_strategy="auto", spool_dir=small_spool, working_dtype="float64",
        baseline=mx.FixedThreshold(threshold_high=25.0),
    )
    assert not p.feasible
    assert p.io_strategy == "transpose_spool"
    assert p.spool_disk_bytes > 0
    assert str(small_spool) in p.io_reason
    assert any("login node" in w for w in p.warnings)
    assert any("working_dtype='float32'" in r and hint in r for r in p.recommendations)

    # Explicit io_strategy='tile' still runs cleanly.
    monkeypatch.setattr(
        api_mod, "choose_io_strategy", lambda opened, req, *a, **kw: ("tile", "explicit tile")
    )
    with mx.detect(
        sst_path, var="sst", io_strategy="tile", spool_dir=small_spool,
        baseline=mx.FixedThreshold(threshold_high=25.0),
    ) as res:
        assert res.metadata["io_strategy"] == "tile"


def test_plan_scratch_path_does_not_pick_cwd(tmp_path: Path, monkeypatch) -> None:
    from marine_extremes import planning

    cwd_dir = tmp_path / "cwd_space"
    cwd_dir.mkdir()
    monkeypatch.chdir(cwd_dir)
    for env_var in (*runtime._SCHEDULER_SCRATCH_VARS, "TMPDIR", "TEMP", "TMP"):
        monkeypatch.delenv(env_var, raising=False)
    monkeypatch.setattr(runtime.tempfile, "tempdir", None)
    # Only cwd would pass space check if it were in the candidate list.
    monkeypatch.setattr(runtime, "_safe_spool_space_ok", lambda p, sz: p.resolve() == cwd_dir.resolve())
    chosen = planning._scratch_path(None, None, 1024**3)
    assert chosen.resolve() != cwd_dir.resolve()


def test_planning_and_runtime_prefer_cached_tempdir(tmp_path, monkeypatch):
    from marine_extremes import planning

    for key in runtime._SCHEDULER_SCRATCH_VARS:
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("TMPDIR", str(tmp_path / "missing"))
    monkeypatch.setenv("TEMP", str(tmp_path))
    monkeypatch.setattr(runtime.tempfile, "tempdir", "/tmp")
    monkeypatch.setattr(runtime, "sweep_stale_spools", lambda root: pytest.fail("planning performed cleanup"))
    assert planning._scratch_path(None, None, 1) == runtime.resolve_spool_root(None, None, 1)[0] == Path("/tmp")
