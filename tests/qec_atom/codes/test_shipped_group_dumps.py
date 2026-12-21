"""
Content pins of the shipped group dumps in `data/groups/`. The irreps and minimal
generating sets feed trained models, so every array is pinned by the sha256 of its
bytes.
"""

from __future__ import annotations

import hashlib

import numpy as np
import pytest

from qec_atom.codes.group_algebra import (
    GROUP_DUMP_DIR,
    GROUP_DUMP_FORMAT_VERSION,
    GroupAlgebra,
    group_dump_name,
)

C12_C6 = "DirectProduct(CyclicGroup(12), CyclicGroup(6))"
C12_C12 = "DirectProduct(CyclicGroup(12), CyclicGroup(12))"

#: File name to (expression, ordering, structure description, generators, minimal
#: generating set).
LABELS = {
    "directproduct_cyclicgroup_12_cyclicgroup_6__sorted.npz": (C12_C6, "sorted", "C12 x C6", [1, 4], [1, 35]),
    "directproduct_cyclicgroup_12_cyclicgroup_6__monomial.npz": (C12_C6, "monomial", "C12 x C6", [6, 1], [6, 5]),
    "directproduct_cyclicgroup_12_cyclicgroup_12__sorted.npz": (C12_C12, "sorted", "C12 x C12", [1, 4], [4, 1]),
    "directproduct_cyclicgroup_12_cyclicgroup_12__monomial.npz": (C12_C12, "monomial", "C12 x C12", [12, 1], [12, 1]),
}

#: File name to the sha256 of the bytes of each array.
SHA256 = {
    "directproduct_cyclicgroup_12_cyclicgroup_6__sorted.npz": {
        "multiplication_table": "18248b7509b37d098d6602fd02d15d848defaef092a2fcd633f2b5af19f152d0",
        "generators": "0fb84472ffe2b1591c692c9d25d94d8c28050b69e42dfc3823eb373446684311",
        "irrep_dims": "1912991bd16efcb3a0584bba78ff914b1d5e563ab71d3ae9748ea31780465bb1",
        "irreps": "4e52a3076a84959500797661e28644eb2b2acdb1c02b65e8eadfb16a8c596885",
        "minimal_generating_set": "ad18db11d198f8b79537805c787eeae9a898d28b90a0b11f19afa7618f6e8014",
    },
    "directproduct_cyclicgroup_12_cyclicgroup_6__monomial.npz": {
        "multiplication_table": "7153c83e2c7f8a32630414d4a597d2482d89f83f241e1b6cd32fb623459f2087",
        "generators": "000367f9a7226af1f7d0403e18cc78b03b0909100524f9cdc4246b9495e637c8",
        "irrep_dims": "1912991bd16efcb3a0584bba78ff914b1d5e563ab71d3ae9748ea31780465bb1",
        "irreps": "27e3d13886868cb09f014d2cd04c00cfe6c0bb9f43d263bb8048c10c43c58ca2",
        "minimal_generating_set": "d9c0a65b5aa2d86f56f284314944176e8025caf72bc38af9b7cedd3c282a0a3c",
    },
    "directproduct_cyclicgroup_12_cyclicgroup_12__sorted.npz": {
        "multiplication_table": "ba447a080496254cade9f2108d873d9f34dcd0b316688fb3b1e4b96b53780005",
        "generators": "0fb84472ffe2b1591c692c9d25d94d8c28050b69e42dfc3823eb373446684311",
        "irrep_dims": "54ae65b793d59a133ee123d0d8d1581445549fe01d3ff2a4a62fdb5d9a74e1e4",
        "irreps": "63a9e96e90d9e53f85a3c20129c6bc0b07fcecf30b3e1d28b0b7dd622bfa2b62",
        "minimal_generating_set": "181d9408cee887a97d4c8d97f2f846ab0edc8d9f2c803793daaa119a16fbd824",
    },
    "directproduct_cyclicgroup_12_cyclicgroup_12__monomial.npz": {
        "multiplication_table": "f3b287a67ca9a99d82142851f1b33116dea7adeb179a71a02ef0ce88c0618011",
        "generators": "b35fc3c5bece9e58b68ae68a3c9b3225dbf821e33dcc3fa7ee4b879ca0578348",
        "irrep_dims": "54ae65b793d59a133ee123d0d8d1581445549fe01d3ff2a4a62fdb5d9a74e1e4",
        "irreps": "e438991d5b4516c05d641b9a4c1978813356987fbb3a6d5e867e9cbc3a5b3afd",
        "minimal_generating_set": "b35fc3c5bece9e58b68ae68a3c9b3225dbf821e33dcc3fa7ee4b879ca0578348",
    },
}
#: dtype of each pinned array.
DTYPES = {
    "multiplication_table": np.uint32,
    "generators": np.int64,
    "irrep_dims": np.int64,
    "irreps": np.complex128,
    "minimal_generating_set": np.int64,
}


def test_exactly_the_pinned_dumps_are_shipped() -> None:
    assert sorted(p.name for p in GROUP_DUMP_DIR.glob("*")) == sorted(
        [*SHA256, "README.md"]
    )


@pytest.mark.parametrize("name", sorted(SHA256))
def test_shipped_dump_arrays_match_their_pins(name: str) -> None:
    with np.load(GROUP_DUMP_DIR / name, allow_pickle=False) as data:
        assert int(data["format_version"]) == GROUP_DUMP_FORMAT_VERSION
        for key, digest in SHA256[name].items():
            array = data[key]
            assert array.dtype == DTYPES[key]
            assert hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest() == digest


@pytest.mark.parametrize("name", sorted(LABELS))
def test_shipped_dump_labels(name: str) -> None:
    expression, ordering, description, generators, minimal = LABELS[name]
    algebra = GroupAlgebra.load(GROUP_DUMP_DIR / name)
    assert group_dump_name(expression, ordering) == name
    assert (algebra.expression, algebra.ordering, algebra.structure_description) == (
        expression,
        ordering,
        description,
    )
    assert algebra.generators.tolist() == generators
    assert algebra.minimal_generating_set is not None
    assert algebra.minimal_generating_set.tolist() == minimal
    assert algebra.is_abelian
    assert algebra.irreps is not None and len(algebra.irreps) == algebra.order
    assert all(rho.shape == (algebra.order, 1, 1) for rho in algebra.irreps)


@pytest.mark.parametrize("expression", [C12_C6, C12_C12])
def test_the_monomial_dump_is_the_sorted_dump_relabeled(expression: str) -> None:
    sorted_ = GroupAlgebra.from_expression(expression, "sorted")
    monomial = GroupAlgebra.from_expression(expression, "monomial")
    x, y = (int(g) for g in sorted_.generators)
    order_y = len(
        {int(p) for p in _powers(sorted_.multiplication_table, y, sorted_.identity_index)}
    )
    table = sorted_.multiplication_table.astype(np.int64)
    # relabeling[p] is the monomial position of sorted position p.
    relabeling = np.empty(sorted_.order, dtype=np.int64)
    x_power = sorted_.identity_index
    for i in range(sorted_.order // order_y):
        element = x_power
        for j in range(order_y):
            relabeling[element] = i * order_y + j
            element = int(table[element, y])
        x_power = int(table[x_power, x])
    expected = np.empty_like(table)
    expected[np.ix_(relabeling, relabeling)] = relabeling[table]
    np.testing.assert_array_equal(monomial.multiplication_table, expected)
    assert monomial.generators.tolist() == relabeling[sorted_.generators].tolist()


def _powers(table: np.ndarray, g: int, identity: int) -> list[int]:
    """
    The powers of element `g` up to the identity.
    """
    out = [identity]
    element = int(table[identity, g])
    while element != identity:
        out.append(element)
        element = int(table[element, g])
    return out
