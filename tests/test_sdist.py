"""
The source distribution holds every source the extensions are built from, and the
group dumps of `data/groups/` exactly when it holds the code files of `data/codes/`:
both are part of the repository, not of the package.
"""

from __future__ import annotations

import shutil
import subprocess
import sys
import tarfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
EXTENSION_SOURCES = {".pyx", ".pxd", ".pyi", ".cpp", ".h"}


def _tracked_files() -> list[str]:
    """
    The files git tracks in this checkout; skips the test outside a checkout.
    """
    if shutil.which("git") is None or not (ROOT / ".git").exists():
        pytest.skip("needs a git checkout")
    out = subprocess.run(
        ["git", "-C", str(ROOT), "ls-files"],
        capture_output=True,
        text=True,
        check=True,
    )
    return out.stdout.splitlines()


def test_sdist_holds_every_extension_source(tmp_path: Path) -> None:
    tracked = _tracked_files()
    tree = tmp_path / "tree"
    for name in tracked:
        source = ROOT / name
        if source.is_file():
            target = tree / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)
    subprocess.run(
        [sys.executable, "setup.py", "-q", "sdist", "-d", str(tmp_path / "dist")],
        cwd=tree,
        capture_output=True,
        check=True,
    )
    (archive,) = (tmp_path / "dist").glob("*.tar.gz")
    with tarfile.open(archive) as tar:
        shipped = {name.split("/", 1)[1] for name in tar.getnames() if "/" in name}
    wanted = {
        name
        for name in tracked
        if name.startswith("src/") and Path(name).suffix in EXTENSION_SOURCES
    }
    assert sorted(wanted - shipped) == []
    codes = {n for n in shipped if n.startswith("data/codes/") and n.endswith(".npz")}
    groups = {n for n in shipped if n.startswith("data/groups/") and n.endswith(".npz")}
    assert bool(groups) == bool(codes), sorted(groups | codes)
