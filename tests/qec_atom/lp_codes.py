"""
Small lifted-product codes over group tables made in numpy. The cyclic codes cover
base matrices of several blocks, a 1-by-2 code with the canonical logical basis, and
an interleaved CNOT schedule; the first two have checks without redundancy and no
qubit relabeling. `s3_lp_code` is a code over the non-abelian group S3.
"""

from __future__ import annotations

import functools

import numpy as np

from qec_atom.codes.block_schedule import BlockSchedule
from qec_atom.codes.group_algebra import GroupAlgebra
from qec_atom.codes.lifted_product import LiftedProductCode
from tests.qec_atom.codes.conftest import S3_TABLE

#: Names accepted by `small_lp_code`.
SMALL_LP_CODES = ("lp_multi_block", "lp_one_by_two", "lp_interleaved")

#: Group order and base matrices (element positions of the cyclic group) of each code.
# lp_multi_block: [[65, 5]] from 2-by-3 base matrices over C5, full-rank checks.
# lp_one_by_two: [[35, 7]] over C7, full-rank checks, canonical logical basis.
# lp_interleaved: [[18, 4]] over C9, a bivariate-bicycle-like 1-by-1 code.
_BASES = {
    "lp_multi_block": (
        5,
        [[[1, 2], [1], [4]], [[2], [4], [4]]],
        [[[1, 3], [3], [2]], [[2], [2], [4]]],
    ),
    "lp_one_by_two": (7, [[[2, 4, 5], [1, 2, 5]]], [[[1, 4, 5], [0, 1, 4]]]),
    "lp_interleaved": (9, [[[0, 4, 8]]], [[[6, 7, 8]]]),
}
#: Base matrices of `s3_lp_code`, element positions of `S3_TABLE`: a [[30, 6]] code
#: from 1-by-2 base matrices of weight-3 entries.
S3_BASES = ([[[0, 1, 2], [0, 1, 3]]], [[[0, 1, 4], [0, 2, 5]]])


def cyclic_algebra(n: int) -> GroupAlgebra:
    """
    Group algebra of the cyclic group of order `n`, element `i` the `i`-th power of a
    generator, so the table is `(i + j) % n`.
    """
    i = np.arange(n)
    return GroupAlgebra(
        (i[:, None] + i[None, :]) % n,
        f"CyclicGroup({n})",
        structure_description=f"C{n}",
        generators=[1],
    )


def overlapping_block_schedules(
    algebra: GroupAlgebra, base_a: np.ndarray, base_b: np.ndarray
) -> tuple[BlockSchedule, BlockSchedule]:
    """
    Interleaved block schedules of a 1-by-1 lifted product on one shared slot axis.
    X checks apply the terms of `A` on the first sector, then those of `B` on the
    second; Z checks apply the terms of `B` on the first sector while the X checks
    work on the second, then the terms of `A` on the second. In each sector every X
    CNOT precedes every Z CNOT on a shared qubit, so the X and Z measurements commute.
    """
    a_terms = [int(t) for t in np.flatnonzero(base_a[0, 0])]
    b_terms = [int(t) for t in np.flatnonzero(base_b[0, 0])]
    inverse = algebra.inverse_map
    x_blocks = tuple(((0, 0, t),) for t in a_terms) + tuple(
        ((0, 1, int(inverse[t])),) for t in b_terms
    )
    z_blocks = (
        ((),) * len(a_terms)
        + tuple(((0, 0, t),) for t in b_terms)
        + tuple(((0, 1, int(inverse[t])),) for t in a_terms)
    )
    return x_blocks, z_blocks


@functools.lru_cache(maxsize=None)
def small_lp_code(name: str) -> LiftedProductCode:
    """
    The small lifted-product code `name`, one of `SMALL_LP_CODES`.
    """
    order, spec_a, spec_b = _BASES[name]
    algebra = cyclic_algebra(order)
    if name != "lp_interleaved":
        return LiftedProductCode.from_base_matrices(algebra, spec_a, spec_b, name=name)
    base_a = algebra.parse_base_matrix(spec_a)
    base_b = algebra.parse_base_matrix(spec_b)
    x_blocks, z_blocks = overlapping_block_schedules(algebra, base_a, base_b)
    return LiftedProductCode.from_base_matrices(
        algebra,
        base_a,
        base_b,
        name=name,
        qubit_relabeling=np.arange(order)[::-1],
        x_block_schedule=x_blocks,
        z_block_schedule=z_blocks,
        interleaved=True,
    )


@functools.lru_cache(maxsize=None)
def s3_lp_code() -> LiftedProductCode:
    """
    The [[30, 6]] lifted-product code `lp_s3` over the symmetric group S3 of
    `S3_TABLE`, with the default logical basis and schedules.
    """
    algebra = GroupAlgebra(S3_TABLE, "SmallGroup(6, 1)", structure_description="S3")
    return LiftedProductCode.from_base_matrices(algebra, *S3_BASES, name="lp_s3")
