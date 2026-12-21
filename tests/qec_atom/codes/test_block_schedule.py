"""
Tests for `qec_atom.codes.block_schedule`.
"""

from __future__ import annotations

import numpy as np
import pytest

from qec_atom.codes.block_schedule import (
    block_schedule_from_cz_layers,
    block_schedule_from_layers,
    blockwise_schedule,
    expand_block_schedule,
    random_blockwise_schedule,
)
from qec_atom.codes.group_algebra import GroupAlgebra
from qec_atom.codes.lifted_product import lifted_product_check_matrices
from tests.qec_atom.codes.helpers import random_base


def _expected_triples(algebra: GroupAlgebra, base_a: np.ndarray, base_b: np.ndarray, check_type: str) -> list[tuple[int, int, int]]:
    """
    Reference implementation of the block-wise triples of one check type.
    """
    m_a, n_a, _ = base_a.shape
    m_b, n_b, _ = base_b.shape
    inv = algebra.inverse_map
    triples: list[tuple[int, int, int]] = []
    if check_type == "X":
        for i_a in range(m_a):
            for j_b in range(n_b):
                r = i_a * n_b + j_b
                for j_a in range(n_a):
                    triples += [(r, j_a * n_b + j_b, int(t)) for t in np.flatnonzero(base_a[i_a, j_a])]
                for i_b in range(m_b):
                    c = n_a * n_b + i_a * m_b + i_b
                    triples += [(r, c, int(inv[t])) for t in np.flatnonzero(base_b[i_b, j_b])]
    else:
        for j_a in range(n_a):
            for i_b in range(m_b):
                r = j_a * m_b + i_b
                for j_b in range(n_b):
                    triples += [(r, j_a * n_b + j_b, int(t)) for t in np.flatnonzero(base_b[i_b, j_b])]
                for i_a in range(m_a):
                    c = n_a * n_b + i_a * m_b + i_b
                    triples += [(r, c, int(inv[t])) for t in np.flatnonzero(base_a[i_a, j_a])]
    return triples


@pytest.mark.parametrize("check_type", ["X", "Z"])
def test_blockwise_schedule_covers_every_triple_once(s3: GroupAlgebra, check_type: str) -> None:
    rng = np.random.default_rng(1)
    base_a, base_b = random_base(rng, 1, 2, 6, 3), random_base(rng, 1, 2, 6, 3)
    schedule = blockwise_schedule(base_a, base_b, s3, check_type)
    flat = [triple for layer in schedule for triple in layer]
    assert sorted(flat) == sorted(_expected_triples(s3, base_a, base_b, check_type))
    assert len(flat) == len(set(flat))


@pytest.mark.parametrize("check_type", ["X", "Z"])
def test_blockwise_schedule_layers_use_each_block_once(s3: GroupAlgebra, check_type: str) -> None:
    rng = np.random.default_rng(2)
    base_a, base_b = random_base(rng, 2, 4, 6, 2), random_base(rng, 2, 4, 6, 2)
    for layer in blockwise_schedule(base_a, base_b, s3, check_type):
        checks = [r for r, _, _ in layer]
        datas = [c for _, c, _ in layer]
        assert len(checks) == len(set(checks))
        assert len(datas) == len(set(datas))


def test_blockwise_schedule_layer_count_per_base_shape(s3: GroupAlgebra) -> None:
    """
    Layers per half-round: 12 for 1-by-2 base matrices, 6 for 1-by-1.
    """
    rng = np.random.default_rng(3)
    one_by_two_a, one_by_two_b = random_base(rng, 1, 2, 6, 3), random_base(rng, 1, 2, 6, 3)
    assert len(blockwise_schedule(one_by_two_a, one_by_two_b, s3, "X")) == 12
    assert len(blockwise_schedule(one_by_two_a, one_by_two_b, s3, "Z")) == 12
    bb_a, bb_b = random_base(rng, 1, 1, 6, 3), random_base(rng, 1, 1, 6, 3)
    assert len(blockwise_schedule(bb_a, bb_b, s3, "X")) == 6


@pytest.mark.parametrize("relabel", [False, True])
def test_expand_block_schedule_matches_check_matrix_supports(s3: GroupAlgebra, relabel: bool) -> None:
    rng = np.random.default_rng(4)
    base_a, base_b = random_base(rng, 1, 2, 6, 3), random_base(rng, 1, 2, 6, 3)
    relabeling = rng.permutation(6) if relabel else None
    hx, hz = lifted_product_check_matrices(s3, base_a, base_b)
    for check_type, h in (("X", hx), ("Z", hz)):
        block_schedule = blockwise_schedule(base_a, base_b, s3, check_type)
        schedule = expand_block_schedule(block_schedule, s3, base_a, base_b, check_type, relabeling)
        assert len(schedule) == h.shape[0]
        phys = np.arange(h.shape[1]) if relabeling is None else np.concatenate(
            [b * 6 + relabeling for b in range(h.shape[1] // 6)]
        )
        row_phys = np.arange(h.shape[0]) if relabeling is None else np.concatenate(
            [b * 6 + relabeling for b in range(h.shape[0] // 6)]
        )
        for j, entries in enumerate(schedule):
            row = int(np.flatnonzero(row_phys == j)[0])
            expected = sorted(int(phys[q]) for q in np.flatnonzero(h[row]))
            assert sorted(q for _, q in entries) == expected
            slots = [slot for slot, _ in entries]
            assert len(slots) == len(set(slots))


def test_block_schedule_from_layers_round_trip(s3: GroupAlgebra) -> None:
    rng = np.random.default_rng(5)
    base_a, base_b = random_base(rng, 1, 2, 6, 3), random_base(rng, 1, 2, 6, 3)
    block_schedule = blockwise_schedule(base_a, base_b, s3, "X")
    schedule = expand_block_schedule(block_schedule, s3, base_a, base_b, "X", None)
    n_data = 5 * 6
    layers: list[list[tuple[int, int]]] = [[] for _ in block_schedule]
    for j, entries in enumerate(schedule):
        for slot, q in entries:
            layers[slot].append((n_data + j, q))
    qubit_block = np.concatenate([np.arange(n_data) // 6, np.arange(2 * 6) // 6])
    qubit_element = np.concatenate([np.arange(n_data) % 6, np.arange(2 * 6) % 6])
    is_check = np.concatenate([np.zeros(n_data, dtype=bool), np.ones(2 * 6, dtype=bool)])
    recovered = block_schedule_from_layers(
        layers, s3, qubit_block, qubit_element, is_check, check_type="X", n_first_blocks=4
    )
    assert [sorted(layer) for layer in recovered] == [sorted(layer) for layer in block_schedule]


def test_block_schedule_from_layers_refuses_non_blockwise_layer(s3: GroupAlgebra) -> None:
    layers = [[(6, 0), (7, 5)]]
    qubit_block = np.zeros(8, dtype=np.int64)
    qubit_element = np.array([0, 1, 2, 3, 4, 5, 0, 1])
    is_check = np.array([False] * 6 + [True] * 2)
    with pytest.raises(ValueError, match="block-wise"):
        block_schedule_from_layers(
            layers, s3, qubit_block, qubit_element, is_check, check_type="X", n_first_blocks=1
        )


@pytest.mark.parametrize("check_type", ["X", "Z"])
def test_random_blockwise_schedule_is_a_valid_recoloring(s3: GroupAlgebra, check_type: str) -> None:
    rng = np.random.default_rng(6)
    base_a, base_b = random_base(rng, 1, 2, 6, 3), random_base(rng, 1, 2, 6, 3)
    default = blockwise_schedule(base_a, base_b, s3, check_type)
    randomized = random_blockwise_schedule(base_a, base_b, s3, check_type, seed=7)
    flat = sorted(triple for layer in randomized for triple in layer)
    assert flat == sorted(triple for layer in default for triple in layer)
    for layer in randomized:
        assert len({r for r, _, _ in layer}) == len(layer)
        assert len({c for _, c, _ in layer}) == len(layer)
    assert randomized == random_blockwise_schedule(base_a, base_b, s3, check_type, seed=7)
    assert any(
        random_blockwise_schedule(base_a, base_b, s3, check_type, seed=seed) != default
        for seed in range(5)
    )
    hx, hz = lifted_product_check_matrices(s3, base_a, base_b)
    schedule = expand_block_schedule(randomized, s3, base_a, base_b, check_type, None)
    h = hx if check_type == "X" else hz
    for j, entries in enumerate(schedule):
        assert sorted(q for _, q in entries) == [int(q) for q in np.flatnonzero(h[j])]


def test_block_schedule_from_cz_layers_refuses_bad_arguments(s3: GroupAlgebra) -> None:
    with pytest.raises(ValueError, match="out of range"):
        block_schedule_from_cz_layers(
            [[(0, 99)]], s3, 30, 12, check_type="X", n_first_blocks=4
        )
    with pytest.raises(ValueError, match="n_first_blocks"):
        block_schedule_from_cz_layers(
            [[(0, 1)]], s3, 30, 12, check_type="X", n_first_blocks=6
        )
