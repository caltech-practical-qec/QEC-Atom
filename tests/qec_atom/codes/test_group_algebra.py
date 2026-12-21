"""
Tests for `GroupAlgebra`: table validation, F_2[G] arithmetic, group dumps, and the
lookup of group dumps in `data/groups/` or a given directory.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pytest

from qec_atom.codes import gf2
from qec_atom.codes.group_algebra import (
    GROUP_DUMP_DIR,
    ORDERING_MONOMIAL,
    ORDERING_SORTED,
    GroupAlgebra,
    group_dump_name,
)
from tests.qec_atom.codes.conftest import S3_TABLE

GROSS_GROUP = "DirectProduct(CyclicGroup(12), CyclicGroup(6))"


def _unit(order: int, position: int) -> np.ndarray:
    """
    Coefficient vector of the single element at `position`.
    """
    vec = np.zeros(order, dtype=bool)
    vec[position] = True
    return vec


def _cyclic_table(n: int) -> np.ndarray:
    """
    Multiplication table of the cyclic group of order `n`, element `i` the `i`-th
    power of a generator.
    """
    i = np.arange(n)
    return ((i[:, None] + i[None, :]) % n).astype(np.uint32)


def _cyclic_irreps(n: int) -> list[np.ndarray]:
    """
    The `n` irreps of the cyclic group of order `n`, each a complex128 `[n, 1, 1]`.
    """
    k = np.arange(n)
    values = np.exp(2j * np.pi * np.outer(k, k) / n)
    return [row.reshape(n, 1, 1) for row in values]


def _s3_irreps() -> list[np.ndarray]:
    """
    The trivial, sign and 2-dimensional irreps of S3 on `S3_TABLE`, each extended
    from its images of an element `r` of order 3 and an element `s` of order 2 by
    `rho(g s) = rho(g) rho(s)` and `rho(g r) = rho(g) rho(r)`.
    """
    table = S3_TABLE.astype(np.int64)
    r = next(g for g in range(6) if g != 0 and table[g, table[g, g]] == 0)
    s = next(g for g in range(6) if g != 0 and table[g, g] == 0)
    c, d = np.cos(2 * np.pi / 3), np.sin(2 * np.pi / 3)
    images = [
        (np.ones((1, 1)), np.ones((1, 1))),
        (np.ones((1, 1)), -np.ones((1, 1))),
        (np.array([[c, -d], [d, c]]), np.array([[1.0, 0.0], [0.0, -1.0]])),
    ]
    irreps = []
    for rho_r, rho_s in images:
        rho = np.full((6, *rho_r.shape), np.nan, dtype=np.complex128)
        rho[0] = np.eye(rho_r.shape[0])
        frontier = [0]
        while frontier:
            g = frontier.pop()
            for h, image in ((r, rho_r), (s, rho_s)):
                if np.isnan(rho[table[g, h]]).any():
                    rho[table[g, h]] = rho[g] @ image
                    frontier.append(int(table[g, h]))
        irreps.append(rho)
    return irreps


def test_order_identity_and_labels(s3: GroupAlgebra) -> None:
    assert s3.order == 6
    assert s3.identity_index == 0
    assert s3.expression == "SmallGroup(6, 1)"
    assert s3.structure_description == "S3"
    assert s3.ordering == ORDERING_SORTED
    assert s3.generators.dtype == np.int64 and s3.generators.shape == (0,)
    assert s3.irreps is None and s3.minimal_generating_set is None


def test_multiplication_table_is_a_uint32_copy(s3: GroupAlgebra) -> None:
    table = s3.multiplication_table
    assert table.dtype == np.uint32 and table.shape == (6, 6)
    np.testing.assert_array_equal(table, S3_TABLE)
    assert not np.shares_memory(table, S3_TABLE)


def test_inverse_map_gives_identity(s3: GroupAlgebra) -> None:
    table = s3.multiplication_table
    assert s3.inverse_map.dtype == np.int64
    for g in range(6):
        assert int(table[g, s3.inverse_map[g]]) == s3.identity_index
        assert int(table[s3.inverse_map[g], g]) == s3.identity_index


def test_regular_representations_are_permutations_and_homomorphisms(
    s3: GroupAlgebra,
) -> None:
    table = s3.multiplication_table
    for g in range(6):
        for h in range(6):
            left = gf2.matmul(s3.left_regular(_unit(6, g)), s3.left_regular(_unit(6, h)))
            right = gf2.matmul(s3.right_regular(_unit(6, g)), s3.right_regular(_unit(6, h)))
            np.testing.assert_array_equal(left, s3.left_regular(_unit(6, int(table[g, h]))))
            np.testing.assert_array_equal(right, s3.right_regular(_unit(6, int(table[g, h]))))
            commuted = gf2.matmul(s3.right_regular(_unit(6, h)), s3.left_regular(_unit(6, g)))
            np.testing.assert_array_equal(
                gf2.matmul(s3.left_regular(_unit(6, g)), s3.right_regular(_unit(6, h))),
                commuted,
            )
    identity = s3.left_regular(_unit(6, s3.identity_index))
    np.testing.assert_array_equal(identity, np.eye(6, dtype=bool))


def test_left_and_right_conventions_on_a_non_abelian_table(s3: GroupAlgebra) -> None:
    # L(g) maps k to g k; R(g) maps k to k inv(g). Elements 2 and 3 do not commute.
    g, k = 2, 3
    assert int(S3_TABLE[g, k]) != int(S3_TABLE[k, g])
    left = s3.left_regular(_unit(6, g))
    np.testing.assert_array_equal(left[:, k], _unit(6, int(S3_TABLE[g, k])))
    right = s3.right_regular(_unit(6, g))
    np.testing.assert_array_equal(
        right[:, k], _unit(6, int(S3_TABLE[k, s3.inverse_map[g]]))
    )


def test_involution_transposes_regular_representation(s3: GroupAlgebra) -> None:
    rng = np.random.default_rng(0)
    a = rng.random(6) < 0.5
    np.testing.assert_array_equal(s3.left_regular(s3.involution(a)), s3.left_regular(a).T)
    np.testing.assert_array_equal(s3.right_regular(s3.involution(a)), s3.right_regular(a).T)
    np.testing.assert_array_equal(s3.involution(s3.involution(a)), a)


def test_ring_elements_of_another_shape_are_refused(s3: GroupAlgebra) -> None:
    with pytest.raises(ValueError, match="shape"):
        s3.left_regular(np.zeros(5, dtype=bool))


def test_parse_base_matrix_accepts_positions_and_tensors(s3: GroupAlgebra) -> None:
    spec = [[[0, 1], [np.int64(2)]], [[], [3, 3]]]
    base = s3.parse_base_matrix(spec)
    assert base.shape == (2, 2, 6) and base.dtype == np.bool_
    assert base[0, 0].tolist() == [True, True, False, False, False, False]
    assert base[0, 1].tolist() == [False, False, True, False, False, False]
    assert not base[1, 0].any()
    assert not base[1, 1].any()
    copied = s3.parse_base_matrix(base)
    np.testing.assert_array_equal(copied, base)
    assert not np.shares_memory(copied, base)


@pytest.mark.parametrize(
    ("spec", "match"),
    [
        (np.zeros((1, 1, 5), dtype=bool), "order"),
        ([[[6]]], "out of range"),
        ([[[-1]]], "out of range"),
        ([[["x"]]], "integer"),
        ([[[0], [1]], [[2]]], "equal length"),
    ],
)
def test_parse_base_matrix_refusals(s3: GroupAlgebra, spec: object, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        s3.parse_base_matrix(spec)  # type: ignore[arg-type]


def test_validate_table_detects_mismatch(s3: GroupAlgebra) -> None:
    s3.validate_table(s3.multiplication_table)
    tampered = s3.multiplication_table.copy()
    tampered[0, 1], tampered[0, 2] = tampered[0, 2], tampered[0, 1]
    with pytest.raises(ValueError, match="multiplication table"):
        s3.validate_table(tampered)
    with pytest.raises(ValueError, match="multiplication table"):
        s3.validate_table(np.zeros((2, 2), dtype=np.uint32))


def _non_associative_latin_square() -> np.ndarray:
    """
    A loop of order 5 with identity 0 that is not a group: a Latin square whose
    product is not associative.
    """
    return np.array(
        [
            [0, 1, 2, 3, 4],
            [1, 0, 3, 4, 2],
            [2, 4, 0, 1, 3],
            [3, 2, 4, 0, 1],
            [4, 3, 1, 2, 0],
        ]
    )


@pytest.mark.parametrize(
    ("table", "match"),
    [
        (np.zeros((2, 3), dtype=np.uint32), "square"),
        (np.zeros((0, 0), dtype=np.uint32), "square"),
        (np.array([[0.0, 1.0], [1.0, 0.0]]), "integer"),
        (np.array([[0, 1], [1, 2]]), "range"),
        (np.array([[0, 0], [1, 1]]), "row"),
        (np.array([[0, 1], [0, 1]]), "column"),
        (np.array([[0, 2, 1], [2, 1, 0], [1, 0, 2]]), "identity"),
        (_non_associative_latin_square(), "associative"),
    ],
)
def test_constructor_refuses_a_table_that_is_not_a_group(
    table: np.ndarray, match: str
) -> None:
    with pytest.raises(ValueError, match=match):
        GroupAlgebra(table, "bad")


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"generators": [0, 6]}, "generators"),
        ({"minimal_generating_set": [7]}, "minimal_generating_set"),
        ({"irreps": np.ones((3, 6), dtype=np.complex128)}, "irrep 0"),
        ({"irreps": [np.ones((5, 1, 1), dtype=np.complex128)]}, "irrep 0"),
        ({"irreps": [np.ones((6, 1, 1)), np.ones((6, 2, 3))]}, "irrep 1"),
        ({"irreps": [np.ones((6, 0, 0))]}, "irrep 0"),
        ({"irreps": []}, "at least one"),
        ({"ordering": "lexicographic"}, "ordering"),
    ],
)
def test_constructor_refuses_bad_optional_arrays(kwargs: dict, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        GroupAlgebra(_cyclic_table(6), "CyclicGroup(6)", **kwargs)


def test_a_cyclic_table_is_accepted_with_its_irreps() -> None:
    n = 6
    algebra = GroupAlgebra(
        _cyclic_table(n),
        "CyclicGroup(6)",
        structure_description="C6",
        generators=[1],
        irreps=_cyclic_irreps(n),
        minimal_generating_set=[1],
    )
    assert algebra.identity_index == 0
    assert algebra.inverse_map.tolist() == [0, 5, 4, 3, 2, 1]
    assert algebra.irreps is not None and len(algebra.irreps) == n
    assert all(rho.dtype == np.complex128 and rho.shape == (n, 1, 1) for rho in algebra.irreps)
    assert algebra.minimal_generating_set is not None
    assert algebra.minimal_generating_set.tolist() == [1]


def test_group_dump_round_trip(tmp_path: Path) -> None:
    n = 4
    irreps = _cyclic_irreps(n)
    algebra = GroupAlgebra(
        _cyclic_table(n),
        "CyclicGroup(4)",
        structure_description="C4",
        generators=[1],
        irreps=irreps,
        minimal_generating_set=[3],
        ordering=ORDERING_SORTED,
    )
    path = algebra.save(tmp_path / "c4.npz")
    with np.load(path, allow_pickle=False) as data:
        assert sorted(data.files) == sorted(
            [
                "format_version",
                "expression",
                "ordering",
                "structure_description",
                "multiplication_table",
                "generators",
                "irrep_dims",
                "irreps",
                "minimal_generating_set",
            ]
        )
        # An abelian group stores one row per irrep and one column per element.
        assert data["irrep_dims"].dtype == np.int64
        assert data["irrep_dims"].tolist() == [1] * n
        assert data["irreps"].dtype == np.complex128
        assert data["irreps"].tobytes() == np.stack([rho[:, 0, 0] for rho in irreps]).tobytes()
    loaded = GroupAlgebra.load(path)
    assert (loaded.expression, loaded.structure_description, loaded.ordering) == (
        "CyclicGroup(4)",
        "C4",
        ORDERING_SORTED,
    )
    np.testing.assert_array_equal(loaded.multiplication_table, algebra.multiplication_table)
    assert loaded.multiplication_table.dtype == np.uint32
    assert loaded.generators.tolist() == [1]
    assert loaded.minimal_generating_set is not None
    assert loaded.minimal_generating_set.tolist() == [3]
    assert loaded.irreps is not None
    assert [rho.tobytes() for rho in loaded.irreps] == [rho.tobytes() for rho in irreps]


def test_s3_irreps_are_homomorphisms_of_the_table() -> None:
    table = S3_TABLE.astype(np.int64)
    irreps = _s3_irreps()
    assert [rho.shape for rho in irreps] == [(6, 1, 1), (6, 1, 1), (6, 2, 2)]
    for rho in irreps:
        np.testing.assert_allclose(rho[table], np.einsum("gab,hbc->ghac", rho, rho), atol=1e-12)


def test_irreps_of_mixed_dimension_round_trip(tmp_path: Path) -> None:
    irreps = _s3_irreps()
    algebra = GroupAlgebra(S3_TABLE, "SmallGroup(6, 1)", irreps=irreps)
    path = algebra.save(tmp_path / "s3.npz")
    with np.load(path, allow_pickle=False) as data:
        assert data["irrep_dims"].tolist() == [1, 1, 2]
        stacked = data["irreps"]
    # 1 + 1 + 4 rows; the four rows of the 2-dimensional irrep are its entries in
    # row-major order.
    assert stacked.shape == (6, 6)
    np.testing.assert_array_equal(stacked[2:], irreps[2].reshape(6, 4).T)
    loaded = GroupAlgebra.load(path)
    assert loaded.irreps is not None
    assert [rho.shape for rho in loaded.irreps] == [(6, 1, 1), (6, 1, 1), (6, 2, 2)]
    assert [rho.tobytes() for rho in loaded.irreps] == [rho.tobytes() for rho in irreps]


@pytest.mark.parametrize(
    ("change", "match"),
    [
        ({"irrep_dims": np.array([1, 1, 1], dtype=np.int64)}, "irrep_dims"),
        ({"irrep_dims": np.array([1, 1, 2, 0], dtype=np.int64)}, "irrep_dims"),
        ({"irrep_dims": np.array([[1, 1, 2]], dtype=np.int64)}, "irrep_dims"),
        ({"irrep_dims": np.array([1.0, 1.0, 2.0])}, "irrep_dims"),
        ({"irrep_dims": None}, "irrep_dims"),
        ({"irreps": None}, "irrep_dims"),
    ],
)
def test_load_refuses_inconsistent_irreps(tmp_path: Path, change: dict, match: str) -> None:
    path = GroupAlgebra(S3_TABLE, "SmallGroup(6, 1)", irreps=_s3_irreps()).save(
        tmp_path / "s3.npz"
    )
    arrays = dict(np.load(path, allow_pickle=False))
    for key, value in change.items():
        if value is None:
            del arrays[key]
        else:
            arrays[key] = value
    np.savez(path, **arrays)
    with pytest.raises(ValueError, match=match):
        GroupAlgebra.load(path)


def test_is_abelian_compares_the_table_with_its_transpose(s3: GroupAlgebra) -> None:
    assert not s3.is_abelian
    assert GroupAlgebra(_cyclic_table(6), "CyclicGroup(6)").is_abelian


def test_a_dump_without_irreps_round_trips(tmp_path: Path, s3: GroupAlgebra) -> None:
    loaded = GroupAlgebra.load(s3.save(tmp_path / "s3.npz"))
    np.testing.assert_array_equal(loaded.multiplication_table, S3_TABLE)
    assert loaded.irreps is None and loaded.minimal_generating_set is None


def test_load_refuses_another_format_version(tmp_path: Path, s3: GroupAlgebra) -> None:
    path = s3.save(tmp_path / "s3.npz")
    arrays = dict(np.load(path, allow_pickle=False))
    arrays["format_version"] = np.array(2, dtype=np.int64)
    np.savez(path, **arrays)
    with pytest.raises(ValueError, match="format version"):
        GroupAlgebra.load(path)


def test_group_dump_name_is_a_slug_of_the_expression() -> None:
    assert (
        group_dump_name(GROSS_GROUP, ORDERING_MONOMIAL)
        == "directproduct_cyclicgroup_12_cyclicgroup_6__monomial.npz"
    )
    assert group_dump_name("SmallGroup(6, 1)", ORDERING_SORTED) == "smallgroup_6_1__sorted.npz"


@pytest.mark.parametrize("ordering", [ORDERING_SORTED, ORDERING_MONOMIAL])
def test_from_expression_loads_the_shipped_dump(ordering: str) -> None:
    algebra = GroupAlgebra.from_expression(GROSS_GROUP, ordering)
    assert algebra.expression == GROSS_GROUP
    assert algebra.ordering == ordering
    assert algebra.order == 72
    assert algebra.structure_description == "C12 x C6"
    assert algebra.irreps is not None and len(algebra.irreps) == 72
    assert all(rho.shape == (72, 1, 1) for rho in algebra.irreps)
    assert algebra.is_abelian
    assert algebra.minimal_generating_set is not None
    x, y = (int(g) for g in algebra.generators)
    table = algebra.multiplication_table
    assert int(table[x, y]) == int(table[y, x])
    if ordering == ORDERING_MONOMIAL:
        assert (x, y) == (6, 1)
        assert algebra.identity_index == 0


def test_from_expression_defaults_to_the_sorted_ordering() -> None:
    assert GroupAlgebra.from_expression(GROSS_GROUP).ordering == ORDERING_SORTED


def test_shipped_irreps_are_characters_of_the_table() -> None:
    algebra = GroupAlgebra.from_expression(GROSS_GROUP, ORDERING_MONOMIAL)
    assert algebra.irreps is not None
    table = algebra.multiplication_table.astype(np.int64)
    for rho in algebra.irreps:
        chi = rho[:, 0, 0]
        np.testing.assert_allclose(chi[table], np.outer(chi, chi), atol=1e-12)


def test_from_expression_refuses_a_group_without_a_dump() -> None:
    with pytest.raises(ValueError, match=r"scripts/group_dump\.g"):
        GroupAlgebra.from_expression("SmallGroup(6, 1)")
    with pytest.raises(ValueError, match="ordering"):
        GroupAlgebra.from_expression(GROSS_GROUP, "lexicographic")


@pytest.mark.parametrize("ordering", [ORDERING_SORTED, ORDERING_MONOMIAL])
def test_from_table_finds_the_shipped_dump_in_either_ordering(ordering: str) -> None:
    shipped = GroupAlgebra.load(GROUP_DUMP_DIR / group_dump_name(GROSS_GROUP, ordering))
    found = GroupAlgebra.from_table(shipped.multiplication_table.astype(np.int64))
    assert found.ordering == ordering
    assert found.expression == GROSS_GROUP
    assert found.irreps is not None and shipped.irreps is not None
    assert [rho.tobytes() for rho in found.irreps] == [rho.tobytes() for rho in shipped.irreps]


def test_from_table_refuses_a_table_without_a_dump() -> None:
    with pytest.raises(ValueError, match="no group dump in"):
        GroupAlgebra.from_table(S3_TABLE)
    with pytest.raises(ValueError, match="no group dump in"):
        GroupAlgebra.from_table(_cyclic_table(72))


def test_group_dump_dir_is_the_checkout_data_groups() -> None:
    root = Path(__file__).resolve().parents[3]
    assert GROUP_DUMP_DIR == root / "data" / "groups"
    assert sorted(GROUP_DUMP_DIR.glob("*.npz"))


@pytest.mark.parametrize("as_str", [False, True])
def test_from_expression_and_from_table_search_the_given_directory(
    tmp_path: Path, s3: GroupAlgebra, as_str: bool
) -> None:
    s3.save(tmp_path / group_dump_name(s3.expression, ORDERING_SORTED))
    directory = str(tmp_path) if as_str else tmp_path
    by_expression = GroupAlgebra.from_expression(s3.expression, directory=directory)
    by_table = GroupAlgebra.from_table(S3_TABLE, directory=directory)
    np.testing.assert_array_equal(by_expression.multiplication_table, S3_TABLE)
    np.testing.assert_array_equal(by_table.multiplication_table, S3_TABLE)
    assert by_table.expression == s3.expression


def test_lookups_in_another_directory_name_it(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match=re.escape(str(tmp_path))):
        GroupAlgebra.from_expression(GROSS_GROUP, directory=tmp_path)
    with pytest.raises(ValueError, match=re.escape(str(tmp_path))):
        GroupAlgebra.from_table(S3_TABLE, directory=tmp_path)
