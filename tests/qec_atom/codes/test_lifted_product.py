"""
Tests for `LiftedProductCode` and the lifted-product matrix functions.
"""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import numpy as np
import pytest

from qec_atom.codes import CSSCode, gf2, steane
from qec_atom.codes.block_schedule import blockwise_schedule
from qec_atom.codes.group_algebra import GroupAlgebra
from qec_atom.codes.lifted_product import (
    SCHEDULE_DEFAULT_BLOCKWISE,
    SCHEDULE_SUPPLIED,
    LiftedProductCode,
    base_matrices_from_check_matrices,
    canonical_logicals,
    lifted_product_check_matrices,
)
from tests.qec_atom.codes.helpers import random_base
from tests.qec_atom.lp_codes import cyclic_algebra, s3_lp_code, small_lp_code

CODES = Path(__file__).resolve().parents[3] / "data" / "codes"
SHIPPED = ("gross_144_12_12", "two_gross_288_12_18")
#: Base matrices of `lp_one_by_two` as element positions of the cyclic group of order 7.
ONE_BY_TWO_BASES = ([[[2, 4, 5], [1, 2, 5]]], [[[1, 4, 5], [0, 1, 4]]])


def test_check_matrices_shapes_and_css_condition_for_2x4(s3: GroupAlgebra) -> None:
    rng = np.random.default_rng(0)
    base_a, base_b = random_base(rng, 2, 4, 6, 2), random_base(rng, 2, 4, 6, 2)
    hx, hz = lifted_product_check_matrices(s3, base_a, base_b)
    assert hx.shape == (2 * 4 * 6, (16 + 4) * 6)
    assert hz.shape == (4 * 2 * 6, (16 + 4) * 6)
    assert hx.dtype == np.bool_ and hz.dtype == np.bool_
    assert not gf2.matmul(hx, hz.T).any()


def test_canonical_logicals_for_one_by_two_bases() -> None:
    algebra = cyclic_algebra(7)
    base_a = algebra.parse_base_matrix(ONE_BY_TWO_BASES[0])
    base_b = algebra.parse_base_matrix(ONE_BY_TWO_BASES[1])
    hx, hz = lifted_product_check_matrices(algebra, base_a, base_b)
    logicals = canonical_logicals(algebra, base_a, base_b)
    assert logicals is not None
    lx, lz = logicals
    assert lx.shape == (7, 35) and lz.shape == (7, 35)
    assert not gf2.matmul(hz, lx.T).any()
    assert not gf2.matmul(hx, lz.T).any()
    np.testing.assert_array_equal(gf2.matmul(lx, lz.T), np.eye(7, dtype=bool))


def test_canonical_logicals_is_none_for_other_shapes(s3: GroupAlgebra) -> None:
    rng = np.random.default_rng(1)
    assert canonical_logicals(s3, random_base(rng, 2, 4, 6, 2), random_base(rng, 2, 4, 6, 2)) is None


def test_from_base_matrices_builds_the_one_by_two_code_with_the_canonical_basis() -> None:
    code = small_lp_code("lp_one_by_two")
    assert (code.n, code.k, code.mx, code.mz) == (35, 7, 14, 14)
    assert gf2.rank(code.hx) == code.mx and gf2.rank(code.hz) == code.mz
    assert code.metadata["lp"]["logical_basis"] == "canonical"
    assert code.qubit_relabeling is None
    assert isinstance(code, CSSCode)
    code.validate()


def test_from_base_matrices_reproduces_shipped_gross_with_relabeling() -> None:
    shipped = CSSCode.load(CODES / "gross_144_12_12.npz")
    algebra = GroupAlgebra.from_expression("DirectProduct(CyclicGroup(12), CyclicGroup(6))")
    table = algebra.multiplication_table.astype(np.int64)
    x, y = (int(g) for g in algebra.generators)

    def monomial(i: int, j: int) -> int:
        element = algebra.identity_index
        for _ in range(i):
            element = int(table[element, x])
        for _ in range(j):
            element = int(table[element, y])
        return element

    relabeling = np.zeros(72, dtype=np.int64)
    for i in range(12):
        for j in range(6):
            relabeling[monomial(i, j)] = i * 6 + j
    base_a = [[[monomial(3, 0), monomial(0, 1), monomial(0, 2)]]]
    base_b = [[[monomial(0, 3), monomial(1, 0), monomial(2, 0)]]]
    code = LiftedProductCode.from_base_matrices(
        algebra, base_a, base_b, name="gross_144_12_12", qubit_relabeling=relabeling
    )
    np.testing.assert_array_equal(code.hx, shipped.hx)
    np.testing.assert_array_equal(code.hz, shipped.hz)
    assert code.k == 12
    assert code.metadata["lp"]["logical_basis"] == "generic"
    assert code.metadata["lp"]["structure_description"] == "C12 x C6"
    stacked = np.concatenate([code.hx, shipped.lx])
    assert gf2.rank(np.concatenate([stacked, code.lx])) == gf2.rank(stacked)


def test_from_base_matrices_builds_multi_block_bases_without_relabeling() -> None:
    code = small_lp_code("lp_multi_block")
    assert (code.n, code.k, code.mx, code.mz) == (65, 5, 30, 30)
    assert gf2.rank(code.hx) == code.mx and gf2.rank(code.hz) == code.mz
    assert code.metadata["lp"]["base_shape_a"] == [2, 3]
    assert code.qubit_relabeling is None


@pytest.mark.parametrize("family", SHIPPED)
def test_shipped_code_files_load_as_lifted_product_codes(family: str) -> None:
    code = LiftedProductCode.load(CODES / f"{family}.npz")
    assert code.name == family
    assert code.metadata["source"]
    assert code.algebra.expression == code.group_expression
    assert code.algebra.structure_description == code.metadata["lp"]["structure_description"]
    sorted_dump = GroupAlgebra.from_expression(code.group_expression, "sorted")
    np.testing.assert_array_equal(
        code.algebra.multiplication_table, sorted_dump.multiplication_table
    )
    assert GroupAlgebra.from_table(code.algebra.multiplication_table).ordering == "sorted"


def test_schedules_are_blockwise_with_expected_layer_count(s3: GroupAlgebra) -> None:
    rng = np.random.default_rng(2)
    code = LiftedProductCode.from_base_matrices(
        s3, random_base(rng, 1, 2, 6, 3), random_base(rng, 1, 2, 6, 3)
    )
    assert max(slot for entries in code.x_schedule for slot, _ in entries) + 1 == 12
    assert max(slot for entries in code.z_schedule for slot, _ in entries) + 1 == 12
    assert not code.interleaved


def test_from_base_matrices_refuses_bad_relabeling(s3: GroupAlgebra) -> None:
    rng = np.random.default_rng(4)
    with pytest.raises(ValueError, match="permutation"):
        LiftedProductCode.from_base_matrices(
            s3, random_base(rng, 1, 2, 6, 3), random_base(rng, 1, 2, 6, 3),
            qubit_relabeling=np.array([0, 0, 1, 2, 3, 4]),
        )


def test_base_matrices_round_trip_through_check_matrices(s3: GroupAlgebra) -> None:
    rng = np.random.default_rng(5)
    base_a, base_b = random_base(rng, 2, 4, 6, 2), random_base(rng, 2, 4, 6, 2)
    relabeling = rng.permutation(6)
    code = LiftedProductCode.from_base_matrices(s3, base_a, base_b, qubit_relabeling=relabeling)
    got_a, got_b = base_matrices_from_check_matrices(s3, code.hx, code.hz, (2, 4, 2, 4), relabeling)
    np.testing.assert_array_equal(got_a, base_a)
    np.testing.assert_array_equal(got_b, base_b)


def test_validate_detects_inconsistent_bases(s3: GroupAlgebra) -> None:
    rng = np.random.default_rng(6)
    code = LiftedProductCode.from_base_matrices(
        s3, random_base(rng, 1, 2, 6, 3), random_base(rng, 1, 2, 6, 3)
    )
    other = random_base(rng, 1, 2, 6, 3)
    with pytest.raises(ValueError, match="base matrices"):
        dataclasses.replace(code, base_a=other).validate()


def test_save_load_round_trip(tmp_path: Path, s3: GroupAlgebra) -> None:
    rng = np.random.default_rng(7)
    code = LiftedProductCode.from_base_matrices(
        s3, random_base(rng, 1, 2, 6, 3), random_base(rng, 1, 2, 6, 3),
        name="lp_s3", qubit_relabeling=rng.permutation(6), metadata={"tag": 1},
    )
    code.save(tmp_path / "lp_s3")
    loaded = LiftedProductCode.load(tmp_path / "lp_s3.npz")
    assert isinstance(loaded, LiftedProductCode)
    for name in ("hx", "hz", "lx", "lz", "base_a", "base_b", "qubit_relabeling"):
        np.testing.assert_array_equal(getattr(loaded, name), getattr(code, name))
    assert loaded.x_schedule == code.x_schedule
    assert loaded.group_expression == "SmallGroup(6, 1)"
    assert loaded.metadata["tag"] == 1
    np.testing.assert_array_equal(loaded.algebra.multiplication_table, s3.multiplication_table)
    assert loaded.algebra.structure_description == "S3"
    base_view = CSSCode.load(tmp_path / "lp_s3.npz")
    assert type(base_view) is CSSCode
    np.testing.assert_array_equal(base_view.hx, code.hx)


def _resave_with(path: Path, **replacements: np.ndarray) -> None:
    """
    Overwrite arrays of a saved code file.
    """
    arrays = dict(np.load(path, allow_pickle=False))
    arrays.update(replacements)
    np.savez(path, **arrays)


def test_load_refuses_a_table_that_is_not_a_group(tmp_path: Path, s3: GroupAlgebra) -> None:
    rng = np.random.default_rng(8)
    code = LiftedProductCode.from_base_matrices(
        s3, random_base(rng, 1, 2, 6, 3), random_base(rng, 1, 2, 6, 3)
    )
    path = code.save(tmp_path / "lp.npz")
    table = s3.multiplication_table.copy()
    table[0, 1], table[0, 2] = table[0, 2], table[0, 1]
    _resave_with(path, lp_multiplication_table=table)
    with pytest.raises(ValueError, match="multiplication table"):
        LiftedProductCode.load(path)


def test_load_refuses_the_table_of_another_element_ordering(
    tmp_path: Path, s3: GroupAlgebra
) -> None:
    rng = np.random.default_rng(9)
    code = LiftedProductCode.from_base_matrices(
        s3, random_base(rng, 1, 2, 6, 3), random_base(rng, 1, 2, 6, 3)
    )
    path = code.save(tmp_path / "lp.npz")
    # The same group with elements 1 and 2 swapped: a valid table the base matrices
    # were not built over.
    perm = np.array([0, 2, 1, 3, 4, 5])
    table = s3.multiplication_table.astype(np.int64)
    relabeled = np.empty_like(table)
    relabeled[np.ix_(perm, perm)] = perm[table]
    GroupAlgebra(relabeled, "relabeled")
    _resave_with(path, lp_multiplication_table=relabeled.astype(np.uint32))
    with pytest.raises(ValueError, match="lifted product"):
        LiftedProductCode.load(path)


def test_load_takes_the_structure_description_from_the_metadata(
    tmp_path: Path, s3: GroupAlgebra
) -> None:
    rng = np.random.default_rng(10)
    code = LiftedProductCode.from_base_matrices(
        s3, random_base(rng, 1, 2, 6, 3), random_base(rng, 1, 2, 6, 3)
    )
    path = code.save(tmp_path / "lp.npz")
    assert LiftedProductCode.load(path).algebra.structure_description == "S3"
    metadata = {**code.metadata, "lp": {**code.metadata["lp"]}}
    del metadata["lp"]["structure_description"]
    _resave_with(
        path,
        metadata=np.frombuffer(json.dumps(metadata).encode(), dtype=np.uint8),
    )
    assert LiftedProductCode.load(path).algebra.structure_description == ""


def test_load_refuses_plain_css_file(tmp_path: Path) -> None:
    path = steane().save(tmp_path / "steane.npz")
    with pytest.raises(ValueError, match="LiftedProductCode"):
        LiftedProductCode.load(path)


def test_from_base_matrices_accepts_supplied_logicals(s3: GroupAlgebra) -> None:
    rng = np.random.default_rng(11)
    code = LiftedProductCode.from_base_matrices(
        s3, random_base(rng, 1, 2, 6, 3), random_base(rng, 1, 2, 6, 3)
    )
    supplied = LiftedProductCode.from_base_matrices(
        s3, code.base_a, code.base_b, lx=code.lx, lz=code.lz, logical_basis="external"
    )
    np.testing.assert_array_equal(supplied.lx, code.lx)
    np.testing.assert_array_equal(supplied.lz, code.lz)
    assert supplied.metadata["lp"]["logical_basis"] == "external"


def test_from_base_matrices_records_supplied_schedules_truthfully(s3: GroupAlgebra) -> None:
    rng = np.random.default_rng(12)
    base_a, base_b = random_base(rng, 1, 2, 6, 3), random_base(rng, 1, 2, 6, 3)
    code = LiftedProductCode.from_base_matrices(s3, base_a, base_b)
    assert code.metadata["schedule"]["kind"] == SCHEDULE_DEFAULT_BLOCKWISE
    x_blocks = blockwise_schedule(code.base_a, code.base_b, s3, "X")
    z_blocks = blockwise_schedule(code.base_a, code.base_b, s3, "Z")
    both = LiftedProductCode.from_base_matrices(
        s3, base_a, base_b, x_block_schedule=x_blocks, z_block_schedule=z_blocks
    )
    assert both.metadata["schedule"]["kind"] == SCHEDULE_SUPPLIED
    with pytest.raises(ValueError, match="both x_block_schedule and z_block_schedule"):
        LiftedProductCode.from_base_matrices(s3, base_a, base_b, x_block_schedule=x_blocks)
    with pytest.raises(ValueError):
        LiftedProductCode.from_base_matrices(
            s3, base_a, base_b, x_block_schedule=(), z_block_schedule=()
        )


def test_from_base_matrices_refuses_incomplete_or_invalid_logicals(
    s3: GroupAlgebra,
) -> None:
    rng = np.random.default_rng(11)
    code = LiftedProductCode.from_base_matrices(
        s3, random_base(rng, 1, 2, 6, 3), random_base(rng, 1, 2, 6, 3)
    )
    with pytest.raises(ValueError, match="both lx and lz"):
        LiftedProductCode.from_base_matrices(
            s3, code.base_a, code.base_b, lx=code.lx, logical_basis="x"
        )
    with pytest.raises(ValueError, match="logical_basis"):
        LiftedProductCode.from_base_matrices(
            s3, code.base_a, code.base_b, lx=code.lx, lz=code.lz
        )
    with pytest.raises(ValueError, match="logical_basis"):
        LiftedProductCode.from_base_matrices(
            s3, code.base_a, code.base_b, logical_basis="x"
        )
    with pytest.raises(ValueError, match="reserved"):
        LiftedProductCode.from_base_matrices(
            s3, code.base_a, code.base_b, lx=code.lx, lz=code.lz, logical_basis="canonical"
        )
    with pytest.raises(ValueError):
        LiftedProductCode.from_base_matrices(
            s3,
            code.base_a,
            code.base_b,
            lx=np.zeros_like(code.lx),
            lz=code.lz,
            logical_basis="zero",
        )


def test_from_base_matrices_refuses_schedule_metadata_without_schedules(
    s3: GroupAlgebra,
) -> None:
    rng = np.random.default_rng(12)
    base_a, base_b = random_base(rng, 1, 2, 6, 3), random_base(rng, 1, 2, 6, 3)
    metadata = {"schedule": {"kind": "yarn_hook_free", "hook_aware": True}}
    with pytest.raises(ValueError, match="schedule"):
        LiftedProductCode.from_base_matrices(s3, base_a, base_b, metadata=metadata)
    x_blocks = blockwise_schedule(base_a, base_b, s3, "X")
    z_blocks = blockwise_schedule(base_a, base_b, s3, "Z")
    code = LiftedProductCode.from_base_matrices(
        s3, base_a, base_b, x_block_schedule=x_blocks, z_block_schedule=z_blocks, metadata=metadata
    )
    assert code.metadata["schedule"]["hook_aware"] is True


def test_from_base_matrices_interleaved_shares_one_slot_axis(
    tmp_path: Path, s3: GroupAlgebra
) -> None:
    rng = np.random.default_rng(13)
    base_a, base_b = random_base(rng, 1, 2, 6, 3), random_base(rng, 1, 2, 6, 3)
    x_blocks = blockwise_schedule(base_a, base_b, s3, "X")
    z_blocks = blockwise_schedule(base_a, base_b, s3, "Z")
    # Every Z layer after every X layer on the shared axis: always commuting.
    z_after = ((),) * len(x_blocks) + z_blocks
    code = LiftedProductCode.from_base_matrices(
        s3, base_a, base_b, x_block_schedule=x_blocks, z_block_schedule=z_after, interleaved=True
    )
    assert code.interleaved
    last_x = max(slot for entries in code.x_schedule for slot, _ in entries)
    assert last_x < min(slot for entries in code.z_schedule for slot, _ in entries)
    loaded = LiftedProductCode.load(code.save(tmp_path / "c"))
    assert loaded.interleaved
    assert (loaded.x_schedule, loaded.z_schedule) == (code.x_schedule, code.z_schedule)
    with pytest.raises(ValueError, match="interleaved needs"):
        LiftedProductCode.from_base_matrices(s3, base_a, base_b, interleaved=True)


def test_overlapping_interleaved_schedules_share_slots(tmp_path: Path) -> None:
    code = small_lp_code("lp_interleaved")
    assert code.interleaved and (code.n, code.k) == (18, 4)
    x_slots = {slot for entries in code.x_schedule for slot, _ in entries}
    z_slots = {slot for entries in code.z_schedule for slot, _ in entries}
    assert x_slots & z_slots
    loaded = LiftedProductCode.load(code.save(tmp_path / "interleaved"))
    assert loaded.interleaved
    assert (loaded.x_schedule, loaded.z_schedule) == (code.x_schedule, code.z_schedule)
    np.testing.assert_array_equal(loaded.qubit_relabeling, code.qubit_relabeling)


def test_a_code_over_the_non_abelian_s3_commutes_validates_and_round_trips(
    tmp_path: Path,
) -> None:
    code = s3_lp_code()
    assert not code.algebra.is_abelian
    assert (code.n, code.k, code.group_order) == (30, 6, 6)
    assert not gf2.matmul(code.hx, code.hz.T).any()
    code.validate()
    loaded = LiftedProductCode.load(code.save(tmp_path / "lp_s3"))
    for name in ("hx", "hz", "lx", "lz", "base_a", "base_b"):
        np.testing.assert_array_equal(getattr(loaded, name), getattr(code, name))
    assert (loaded.x_schedule, loaded.z_schedule) == (code.x_schedule, code.z_schedule)
    np.testing.assert_array_equal(
        loaded.algebra.multiplication_table, code.algebra.multiplication_table
    )
    assert loaded.metadata == code.metadata
