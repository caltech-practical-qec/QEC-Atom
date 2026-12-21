"""
A wheel holds every file the installed package needs.

Built from a copy of the tracked files without build isolation, the wheel holds
every package file except READMEs and extension sources, one extension module per
`.pyx`, and no `.npz` (code files and group dumps belong to the repository).
"""

from __future__ import annotations

import shutil
import subprocess
import sys
import sysconfig
import tomllib
import zipfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
#: what the extensions are built from; the installed package imports the modules
EXTENSION_SOURCES = {".pyx", ".cpp", ".h"}
#: `python -c HOOK <directory>` builds a wheel of the project in the current
#: directory into `<directory>` with setuptools' backend
HOOK = (
    "import sys; from setuptools import build_meta; build_meta.build_wheel(sys.argv[1])"
)


def _tracked() -> list[str]:
    """The repository's tracked paths and new ones git does not ignore."""
    cmd = ["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard"]
    out = subprocess.run(cmd, cwd=ROOT, capture_output=True, check=True).stdout
    return [name for name in out.decode().split("\0") if name]


def _expected(tracked: list[str]) -> set[str]:
    """The wheel paths the package needs: its files and its extension modules."""
    project = tomllib.loads((ROOT / "pyproject.toml").read_text())
    find = project["tool"]["setuptools"]["packages"]["find"]
    suffix = sysconfig.get_config_var("EXT_SUFFIX")
    files: set[str] = set()
    for where in find["where"]:
        for name in (pattern.rstrip("*") for pattern in find["include"]):
            package = Path(where, name)
            for f in (Path(t) for t in tracked if Path(t).is_relative_to(package)):
                wheel_path = f.relative_to(where)
                if f.suffix == ".pyx":
                    files.add(wheel_path.with_suffix(suffix).as_posix())
                elif f.suffix not in EXTENSION_SOURCES and f.name != "README.md":
                    files.add(wheel_path.as_posix())
    return files


@pytest.mark.slow
def test_the_wheel_holds_every_file_the_package_needs(tmp_path: Path) -> None:
    # Arrange
    tracked = _tracked()
    tree = tmp_path / "tree"
    for name in tracked:
        if (ROOT / name).is_file():
            (tree / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(ROOT / name, tree / name)
    expected = _expected(tracked)
    out = tmp_path / "wheel"
    # Act
    cmd = [sys.executable, "-c", HOOK, str(out)]
    done = subprocess.run(cmd, cwd=tree, capture_output=True, text=True)
    assert done.returncode == 0, done.stdout[-3000:] + done.stderr[-3000:]
    (wheel,) = out.glob("*.whl")
    with zipfile.ZipFile(wheel) as archive:
        held = set(archive.namelist())
    # Assert
    missing = sorted(expected - held)
    assert not missing, f"{wheel.name} lacks {missing}"
    assert not [f for f in held if f.endswith(".npz")], "the wheel holds a data file"
