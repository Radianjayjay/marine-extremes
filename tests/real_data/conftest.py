"""Read the local OISST archive without downloading or modifying it."""

import pytest


@pytest.fixture(scope="session")
def oisst_path(repo_root):
    path = repo_root / "OISST_1982_2025_r360x180.nc"
    if not path.exists():
        pytest.skip(f"Local OISST archive is missing: {path}")
    return path
