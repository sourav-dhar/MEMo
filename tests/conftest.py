"""Tier markers are derived from the directory, so `pytest -m unit` etc. just work."""

import pytest

TIERS = ("unit", "integration", "e2e", "regression")


def pytest_collection_modifyitems(items):
    for item in items:
        for tier in TIERS:
            if f"/tests/{tier}/" in str(item.fspath):
                item.add_marker(getattr(pytest.mark, tier))
