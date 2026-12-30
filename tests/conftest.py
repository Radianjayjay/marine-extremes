"""Test selection, shared fixtures, and the default Hypothesis budget."""

from __future__ import annotations

from pathlib import Path

import pytest
from hypothesis import HealthCheck, Verbosity, settings

settings.register_profile(
    "default",
    max_examples=25,
    deadline=None,
    verbosity=Verbosity.normal,
    suppress_health_check=[HealthCheck.too_slow],
    print_blob=True,
)
settings.register_profile("pure", parent=settings.get_profile("default"), max_examples=50)
settings.load_profile("default")


@pytest.fixture(scope="session")
def repo_root(request):
    """Repository root independent of the caller's working directory."""
    return Path(request.config.rootpath)


def pytest_configure(config):
    for tag, description in [
        ("l1", "Fast deterministic subset of the local regression suite"),
        ("l2", "Local regression suite including L1, excluding real data and HPC jobs"),
        ("l3", "Small windows from local observational datasets"),
    ]:
        config.addinivalue_line("markers", f"{tag}: {description}")


def pytest_itemcollected(item):
    """Let new local tests join L2 automatically, before pytest applies -m."""
    if not item.get_closest_marker("l3") and not item.get_closest_marker("hpc"):
        item.add_marker("l2")


@pytest.fixture
def grid():
    """A fresh 12-day field for small save, open, and shard tests."""
    import numpy as np

    from tests.support.synthetic import make_grid_da

    return make_grid_da(shape=(4, 3)).isel(time=slice(12)).assign_coords(lat=np.arange(4))
