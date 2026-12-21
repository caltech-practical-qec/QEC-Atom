"""
Tests for `scripts/group_dump.g`, run through `gap` and packed by
`scripts/pack_group_dump.py`. Skipped when `gap` is not on PATH.
"""

from __future__ import annotations

import json
import shutil
import subprocess
from collections.abc import Callable
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest

from qec_atom.codes import gf2
from qec_atom.codes.group_algebra import GROUP_DUMP_DIR, GroupAlgebra
from qec_atom.codes.lifted_product import LiftedProductCode

GAP_SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "group_dump.g"

pytestmark = [
    pytest.mark.gap,
    pytest.mark.skipif(shutil.which("gap") is None, reason="gap is not on PATH"),
]


@pytest.fixture(scope="module")
def script(load_script: Callable[[str], ModuleType]) -> ModuleType:
    """
    The packer module, loaded by file path.
    """
    return load_script("pack_group_dump")


def _run_gap(expression: str, ordering: str) -> subprocess.CompletedProcess[str]:
    """
    Run `group_dump.g` for one group and ordering.
    """
    assignments = f'expression := "{expression}";; ordering := "{ordering}";;'
    return subprocess.run(
        ["gap", "-q", "-c", assignments, str(GAP_SCRIPT)],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=600,
        check=False,
    )


@pytest.mark.parametrize("name", sorted(p.name for p in GROUP_DUMP_DIR.glob("*.npz")))
def test_gap_and_the_packer_rebuild_the_shipped_dump(
    script: ModuleType, tmp_path: Path, name: str
) -> None:
    shipped_path = GROUP_DUMP_DIR / name
    shipped = GroupAlgebra.load(shipped_path)
    result = _run_gap(shipped.expression, shipped.ordering)
    assert result.returncode == 0, result.stderr
    source = tmp_path / "dump.json"
    source.write_text(result.stdout)
    rebuilt_path = script.main([str(source), "--output", str(tmp_path)])
    assert rebuilt_path.name == name
    with (
        np.load(shipped_path, allow_pickle=False) as expected,
        np.load(rebuilt_path, allow_pickle=False) as rebuilt,
    ):
        assert sorted(rebuilt.files) == sorted(expected.files)
        for key in expected.files:
            assert rebuilt[key].dtype == expected[key].dtype, key
            assert rebuilt[key].shape == expected[key].shape, key
            assert rebuilt[key].tobytes() == expected[key].tobytes(), key


@pytest.mark.parametrize(
    ("expression", "ordering", "message"),
    [
        ("CyclicGroup(6)", "monomial", "two cyclic groups"),
        ("SymmetricGroup(3)", "monomial", "two cyclic groups"),
    ],
)
def test_gap_script_refuses(expression: str, ordering: str, message: str) -> None:
    result = _run_gap(expression, ordering)
    assert result.returncode == 1
    assert message in result.stderr
    assert result.stdout.strip() == ""


def _dump(expression: str, ordering: str) -> dict:
    """
    The parsed JSON `group_dump.g` writes for one group and ordering.
    """
    result = _run_gap(expression, ordering)
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout)


@pytest.fixture(scope="module")
def s3_dump() -> dict:
    """
    The `group_dump.g` output of `SymmetricGroup(3)` in the sorted ordering.
    """
    return _dump("SymmetricGroup(3)", "sorted")


def _assert_homomorphisms(algebra: GroupAlgebra) -> None:
    """
    Every irrep satisfies `rho[table[g, h]] == rho[g] @ rho[h]` within 1e-12.
    """
    assert algebra.irreps is not None
    table = algebra.multiplication_table.astype(np.int64)
    for rho in algebra.irreps:
        np.testing.assert_allclose(rho[table], np.einsum("gab,hbc->ghac", rho, rho), atol=1e-12)


def test_gap_dumps_the_non_abelian_s3(script: ModuleType, s3_dump: dict) -> None:
    algebra = script.algebra_from_json(s3_dump)
    assert (algebra.ordering, algebra.order, algebra.structure_description) == ("sorted", 6, "S3")
    assert not algebra.is_abelian
    assert algebra.irreps is not None
    assert [rho.shape[1] for rho in algebra.irreps] == [1, 1, 2]
    _assert_homomorphisms(algebra)
    assert algebra.minimal_generating_set is not None
    assert len(algebra.minimal_generating_set) == 2


def test_gap_dumps_a_non_solvable_group_without_a_minimal_generating_set(
    script: ModuleType,
) -> None:
    dump = _dump("AlternatingGroup(5)", "sorted")
    assert "minimal_generating_set" not in dump
    algebra = script.algebra_from_json(dump)
    assert algebra.order == 60 and algebra.minimal_generating_set is None
    assert algebra.irreps is not None
    assert [rho.shape[1] for rho in algebra.irreps] == [1, 3, 3, 4, 5]
    _assert_homomorphisms(algebra)


def test_a_non_abelian_dump_builds_a_lifted_product_code(
    script: ModuleType, s3_dump: dict, tmp_path: Path
) -> None:
    source = tmp_path / "s3.json"
    source.write_text(json.dumps(s3_dump))
    path = script.main([str(source), "--output", str(tmp_path / "groups")])
    algebra = GroupAlgebra.load(path)
    found = GroupAlgebra.from_expression("SymmetricGroup(3)", directory=tmp_path / "groups")
    np.testing.assert_array_equal(found.multiplication_table, algebra.multiplication_table)
    code = LiftedProductCode.from_base_matrices(
        algebra, [[[0, 1, 2], [0, 1, 3]]], [[[0, 1, 4], [0, 2, 5]]], name="lp_s3_gap"
    )
    assert not gf2.matmul(code.hx, code.hz.T).any()
    loaded = LiftedProductCode.load(code.save(tmp_path / "lp_s3_gap.npz"))
    np.testing.assert_array_equal(loaded.hx, code.hx)
    np.testing.assert_array_equal(loaded.hz, code.hz)
    np.testing.assert_array_equal(loaded.algebra.multiplication_table, algebra.multiplication_table)
