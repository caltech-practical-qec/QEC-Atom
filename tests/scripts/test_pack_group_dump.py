"""
Tests for `scripts/pack_group_dump.py`.
"""

from __future__ import annotations

import cmath
import json
import math
from collections.abc import Callable
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest

from qec_atom.codes.group_algebra import GROUP_DUMP_DIR, GroupAlgebra

#: `group_dump.g` output for the cyclic group of order 3 in the sorted ordering; each
#: irrep is a list over elements of 1-by-1 matrices.
C3_JSON = {
    "format_version": 1,
    "expression": "CyclicGroup(3)",
    "ordering": "sorted",
    "structure_description": "C3",
    "multiplication_table": [[0, 1, 2], [1, 2, 0], [2, 0, 1]],
    "generators": [1],
    "minimal_generating_set": [1],
    "irreps": [
        [[[[1, [1]]]], [[[1, [1]]]], [[[1, [1]]]]],
        [[[[1, [1]]]], [[[3, [0, 1, 0]]]], [[[3, [0, 0, 1]]]]],
        [[[[1, [1]]]], [[[3, [0, 0, 1]]]], [[[3, [0, 1, 0]]]]],
    ],
}
#: Entries of the 2-dimensional irrep of S3 as `group_dump.g` writes them.
_ZERO, _ONE = [1, [0]], [1, [1]]
_W, _W2 = [3, [0, 1, 0]], [3, [0, 0, 1]]
#: `group_dump.g` output for `SymmetricGroup(3)` in the sorted ordering, without the
#: optional minimal generating set; the third irrep is 2-dimensional.
S3_JSON = {
    "format_version": 1,
    "expression": "SymmetricGroup(3)",
    "ordering": "sorted",
    "structure_description": "S3",
    "multiplication_table": [
        [0, 1, 2, 3, 4, 5],
        [1, 0, 3, 2, 5, 4],
        [2, 4, 0, 5, 1, 3],
        [3, 5, 1, 4, 0, 2],
        [4, 2, 5, 0, 3, 1],
        [5, 3, 4, 1, 2, 0],
    ],
    "generators": [3, 2],
    "irreps": [
        [[[_ONE]]] * 6,
        [[[_ONE]], [[[1, [-1]]]], [[[1, [-1]]]], [[_ONE]], [[_ONE]], [[[1, [-1]]]]],
        [
            [[_ONE, _ZERO], [_ZERO, _ONE]],
            [[_ZERO, _ONE], [_ONE, _ZERO]],
            [[_ZERO, _W2], [_W, _ZERO]],
            [[_W, _ZERO], [_ZERO, _W2]],
            [[_W2, _ZERO], [_ZERO, _W]],
            [[_ZERO, _W], [_W2, _ZERO]],
        ],
    ],
}


@pytest.fixture(scope="module")
def script(load_script: Callable[[str], ModuleType]) -> ModuleType:
    """
    The script module, loaded by file path.
    """
    return load_script("pack_group_dump")


def test_cyclotomic_values_follow_the_legacy_summation(script: ModuleType) -> None:
    assert script._cyclotomic_to_complex(1, [-2]) == complex(-2.0, 0.0)
    third = complex(math.cos(2 * math.pi / 3), math.sin(2 * math.pi / 3))
    assert script._cyclotomic_to_complex(3, [0, 1, 0]) == third
    # E(4) + E(4)^3 sums two unit vectors; the result is not snapped to zero.
    value = script._cyclotomic_to_complex(4, [0, 1, 0, 1])
    angles = (2 * math.pi * 1 / 4, 2 * math.pi * 3 / 4)
    expected = 0j
    for angle in angles:
        expected += complex(math.cos(angle), math.sin(angle))
    assert value == expected
    assert cmath.isclose(value, 0j, abs_tol=1e-15)


def test_main_writes_a_named_group_dump(script: ModuleType, tmp_path: Path) -> None:
    source = tmp_path / "c3.json"
    source.write_text(json.dumps(C3_JSON))
    path = script.main([str(source), "--output", str(tmp_path / "out")])
    assert path == tmp_path / "out" / "cyclicgroup_3__sorted.npz"
    algebra = GroupAlgebra.load(path)
    assert (algebra.expression, algebra.ordering, algebra.structure_description) == (
        "CyclicGroup(3)",
        "sorted",
        "C3",
    )
    np.testing.assert_array_equal(algebra.multiplication_table, C3_JSON["multiplication_table"])
    assert algebra.generators.tolist() == [1]
    assert algebra.minimal_generating_set is not None
    assert algebra.minimal_generating_set.tolist() == [1]
    assert algebra.irreps is not None
    assert [rho.shape for rho in algebra.irreps] == [(3, 1, 1)] * 3
    assert algebra.irreps[1][1, 0, 0] == script._cyclotomic_to_complex(3, [0, 1, 0])
    np.testing.assert_array_equal(algebra.irreps[0], np.ones((3, 1, 1), dtype=np.complex128))


def test_matrix_irreps_without_a_minimal_generating_set(script: ModuleType) -> None:
    algebra = script.algebra_from_json(S3_JSON)
    assert algebra.minimal_generating_set is None
    assert not algebra.is_abelian
    assert algebra.irreps is not None
    assert [rho.shape for rho in algebra.irreps] == [(6, 1, 1), (6, 1, 1), (6, 2, 2)]
    rho = algebra.irreps[2]
    w = script._cyclotomic_to_complex(3, [0, 1, 0])
    w2 = script._cyclotomic_to_complex(3, [0, 0, 1])
    assert rho[3].tolist() == [[w, 0], [0, w2]]
    table = algebra.multiplication_table.astype(np.int64)
    for rho in algebra.irreps:
        np.testing.assert_allclose(rho[table], np.einsum("gab,hbc->ghac", rho, rho), atol=1e-12)


def test_rational_coefficients_are_divided_by_their_common_denominator(
    script: ModuleType,
) -> None:
    # -1/2 * E(5) - 1/2 * E(5)^4 is the real number -cos(2 pi / 5).
    value = script._entry_to_complex(5, [0, "-1/2", 0, 0, "-1/2"])
    assert value == script._cyclotomic_to_complex(5, [0, -1, 0, 0, -1]) / 2
    assert cmath.isclose(value, -math.cos(2 * math.pi / 5), abs_tol=1e-15)
    assert script._entry_to_complex(1, ["3/4"]) == 0.75
    # Integer coefficients go through `_cyclotomic_to_complex` unchanged.
    assert script._entry_to_complex(3, [0, 1, 0]) == script._cyclotomic_to_complex(3, [0, 1, 0])


def test_refuses_another_format_version(script: ModuleType) -> None:
    with pytest.raises(ValueError, match="format version"):
        script.algebra_from_json({**C3_JSON, "format_version": 2})


def test_refuses_a_table_that_is_not_a_group(script: ModuleType) -> None:
    bad = {**C3_JSON, "multiplication_table": [[0, 1, 2], [1, 2, 0], [2, 1, 0]]}
    with pytest.raises(ValueError):
        script.algebra_from_json(bad)


def test_the_default_output_is_the_checkout_data_groups(script: ModuleType) -> None:
    args = script._parse_args(["dump.json"])
    assert args.output == GROUP_DUMP_DIR
    assert GROUP_DUMP_DIR.parts[-2:] == ("data", "groups")
