"""Shared path fixtures for the domain-organized test suite."""

from __future__ import annotations

from pathlib import Path

import pytest


@pytest.fixture(scope="session")
def repo_root(request):
    """Repository root independent of the caller's working directory."""
    return Path(request.config.rootpath)
