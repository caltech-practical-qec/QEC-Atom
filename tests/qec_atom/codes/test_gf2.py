"""
Tests for `qec_atom.codes.gf2`.
"""

from __future__ import annotations

import numpy as np
import pytest
import stim
from scipy.sparse import csr_matrix

from qec_atom.codes import gf2

HAMMING = np.array(
    [[0, 0, 0, 1, 1, 1, 1], [0, 1, 1, 0, 0, 1, 1], [1, 0, 1, 0, 1, 0, 1]],
    dtype=bool,
)


def test_as_bool_matrix_reduces_integer_entries_mod_2() -> None:
    m = gf2.as_bool_matrix([[0, 1, 2, 3], [4, 5, -1, -2]])
    np.testing.assert_array_equal(m, [[0, 1, 0, 1], [0, 1, 1, 0]])
    assert m.dtype == np.bool_


def test_matmul_uses_parity_not_boolean_or() -> None:
    ones = np.ones((1, 3), dtype=bool)
    assert gf2.matmul(ones, ones.T)[0, 0]
    ones = np.ones((1, 2), dtype=bool)
    assert not gf2.matmul(ones, ones.T)[0, 0]


def test_matmul_handles_weight_above_255() -> None:
    even = np.ones((1, 300), dtype=bool)
    odd = np.ones((1, 301), dtype=bool)
    assert not gf2.matmul(even, even.T)[0, 0]
    assert gf2.matmul(odd, odd.T)[0, 0]


def test_rref_of_identity_is_identity_with_all_pivots() -> None:
    reduced, pivots = gf2.rref(np.eye(3, dtype=bool))
    np.testing.assert_array_equal(reduced, np.eye(3, dtype=bool))
    assert pivots == (0, 1, 2)


def test_rank_of_hamming_is_three() -> None:
    assert gf2.rank(HAMMING) == 3


def test_rank_of_empty_matrix_is_zero() -> None:
    assert gf2.rank(np.zeros((0, 5), dtype=bool)) == 0


def test_kernel_basis_is_annihilated_and_has_right_dimension() -> None:
    kernel = gf2.kernel_basis(HAMMING)
    assert kernel.shape == (4, 7)
    assert not gf2.matmul(HAMMING, kernel.T).any()
    assert gf2.rank(kernel) == 4


def test_kernel_basis_of_empty_matrix_is_identity() -> None:
    np.testing.assert_array_equal(
        gf2.kernel_basis(np.zeros((0, 4), dtype=bool)), np.eye(4, dtype=bool)
    )


def test_inverse_round_trip() -> None:
    a = np.array([[1, 1, 0], [0, 1, 1], [0, 0, 1]], dtype=bool)
    inv = gf2.inverse(a)
    np.testing.assert_array_equal(gf2.matmul(inv, a), np.eye(3, dtype=bool))


def test_inverse_refuses_singular_and_non_square() -> None:
    with pytest.raises(ValueError, match="singular"):
        gf2.inverse(np.zeros((2, 2), dtype=bool))
    with pytest.raises(ValueError, match="square"):
        gf2.inverse(np.zeros((2, 3), dtype=bool))


def test_quotient_basis_dimension_on_hamming() -> None:
    quotient = gf2.quotient_basis(HAMMING, gf2.kernel_basis(HAMMING))
    assert quotient.shape == (1, 7)
    assert gf2.rank(np.concatenate([HAMMING, quotient])) == 4


def test_quotient_basis_returns_empty_when_space_is_contained() -> None:
    quotient = gf2.quotient_basis(HAMMING, HAMMING)
    assert quotient.shape == (0, 7)


def test_logical_basis_on_steane_is_symplectic() -> None:
    lx, lz = gf2.logical_basis(HAMMING, HAMMING)
    assert lx.shape == (1, 7) and lz.shape == (1, 7)
    assert not gf2.matmul(HAMMING, lx.T).any()
    assert not gf2.matmul(HAMMING, lz.T).any()
    np.testing.assert_array_equal(gf2.matmul(lx, lz.T), np.eye(1, dtype=bool))


def test_logical_basis_pairs_multiple_logicals() -> None:
    hx = np.zeros((0, 4), dtype=bool)
    hz = np.zeros((0, 4), dtype=bool)
    lx, lz = gf2.logical_basis(hx, hz)
    assert lx.shape == (4, 4)
    np.testing.assert_array_equal(gf2.matmul(lx, lz.T), np.eye(4, dtype=bool))


def _row_of_ones(width: int) -> csr_matrix:
    return csr_matrix(np.ones((1, width), dtype=np.uint8))


def test_parity_product_reproduces_stim_observables() -> None:
    circuit = stim.Circuit.generated(
        "surface_code:rotated_memory_z",
        distance=5,
        rounds=5,
        after_clifford_depolarization=0.01,
        before_measure_flip_probability=0.01,
    )
    from qec_atom.circuit_maps import build_obs_supp_matrix

    obs_supp = build_obs_supp_matrix(circuit)
    records = circuit.compile_sampler(seed=3).sample(shots=8)
    expected = circuit.compile_m2d_converter().convert(
        measurements=records, separate_observables=True
    )[1]
    got = gf2.parity_product(obs_supp, records.T.astype(np.uint8)).T
    np.testing.assert_array_equal(got, expected)


def test_parity_product_takes_a_vector_or_a_matrix_of_bits() -> None:
    matrix = csr_matrix(np.array([[1, 1, 0], [0, 1, 1]], dtype=np.uint8))
    bits = np.array([1, 1, 1], dtype=np.uint8)
    assert gf2.parity_product(matrix, bits).tolist() == [False, False]
    columns = np.array([[1, 0], [0, 0], [0, 1]], dtype=np.uint8)
    got = gf2.parity_product(matrix, columns)
    assert got.dtype == np.bool_
    assert got.tolist() == [[True, False], [False, True]]


def test_parity_product_does_not_depend_on_the_bit_dtype() -> None:
    matrix = _row_of_ones(257)
    ones = np.ones(257, dtype=np.uint8)
    assert gf2.parity_product(matrix, ones).tolist() == [True]
    assert gf2.parity_product(matrix, ones.astype(bool)).tolist() == [True]


def test_or_product_is_true_where_any_supported_bit_is_set() -> None:
    matrix = csr_matrix(np.array([[1, 1, 0], [0, 0, 1], [0, 0, 0]], dtype=np.uint8))
    bits = np.array([[1, 0], [1, 0], [0, 0]], dtype=bool)
    got = gf2.or_product(matrix, bits)
    assert got.dtype == np.bool_
    assert got.tolist() == [[True, False], [False, False], [False, False]]


def test_or_product_does_not_wrap_at_256() -> None:
    matrix = _row_of_ones(256)
    ones = np.ones(256, dtype=np.uint8)
    assert gf2.or_product(matrix, ones).tolist() == [True]
    assert gf2.or_product(matrix, ones.astype(bool)).tolist() == [True]


def test_gf2_csr_cancels_repeated_entries_and_drops_zeros() -> None:
    matrix = gf2.gf2_csr([0, 0, 1, 1, 1], [0, 0, 2, 2, 2], (2, 3))
    assert matrix.dtype == np.uint8
    assert matrix.nnz == 1
    assert matrix.toarray().tolist() == [[0, 0, 0], [0, 0, 1]]
