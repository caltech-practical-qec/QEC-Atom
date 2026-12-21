"""
The `throughput` marker: timing checks of the host, which run only when `-m` names
the marker.
"""

from __future__ import annotations

import pytest


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line(
        "markers",
        "throughput: a shots-per-second floor of this host; runs only with "
        "-m throughput",
    )


def pytest_collection_modifyitems(
    config: pytest.Config, items: list[pytest.Item]
) -> None:
    if "throughput" in config.getoption("markexpr"):
        return
    skip = pytest.mark.skip(
        reason="a timing check of this host: run with -m throughput"
    )
    for item in items:
        if item.get_closest_marker("throughput") is not None:
            item.add_marker(skip)
