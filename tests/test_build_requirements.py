"""
The dev extra admits the same Cython and setuptools as `[build-system]`, so the
in-place build of a checkout and the isolated build use the same versions.
"""

from __future__ import annotations

import tomllib
from pathlib import Path

import pytest
from packaging.requirements import Requirement

PYPROJECT = Path(__file__).resolve().parents[1] / "pyproject.toml"


def _specifiers(requirements: list[str]) -> dict[str, str]:
    """
    Normalized package name to its sorted specifier set.
    """
    parsed = (Requirement(r) for r in requirements)
    return {
        r.name.lower(): ",".join(sorted(str(s) for s in r.specifier)) for r in parsed
    }


@pytest.mark.parametrize("package", ["cython", "setuptools"])
def test_dev_extra_bounds_the_build_tools_as_build_system(package: str) -> None:
    pyproject = tomllib.loads(PYPROJECT.read_text())
    build = _specifiers(pyproject["build-system"]["requires"])
    dev = _specifiers(pyproject["project"]["optional-dependencies"]["dev"])
    assert dev[package] == build[package]
