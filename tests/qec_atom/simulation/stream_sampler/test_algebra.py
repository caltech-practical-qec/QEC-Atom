"""Tests of the Pauli-layer unit algebra against dense reference implementations."""

from __future__ import annotations

import numpy as np
import numpy.typing as npt
import pytest
from scipy.sparse import csr_matrix

from qec_atom.simulation.stream_sampler.algebra import (
    contributions_onto,
    imprint_det,
    observables,
    own_det,
    window_det,
)
from qec_atom.unit_structure import UnitStructure


@pytest.fixture(params=["flat_structure", "tele_structure"], scope="module")
def structure(request: pytest.FixtureRequest) -> UnitStructure:
    """Run each test on the standard and on the teleportation memory."""
    return request.getfixturevalue(request.param)


def dense(matrix: csr_matrix, errors: npt.NDArray[np.bool_]) -> npt.NDArray[np.bool_]:
    """Reference implementation of one block map on dense arrays."""
    return ((matrix.toarray() @ errors.T.astype(np.uint8)) % 2).astype(bool).T


def random_errors(
    structure: UnitStructure, batch: int, units: int, seed: int
) -> npt.NDArray[np.bool_]:
    """Return bool `[batch, units, n_mech]` indicators, True with probability 0.3."""
    rng = np.random.default_rng(seed)
    return rng.random((batch, units, structure.body.num_mech)) < 0.3


def banded_reference(
    structure: UnitStructure, errors: npt.NDArray[np.bool_]
) -> npt.NDArray[np.bool_]:
    """Reference implementation of `window_det` as an explicit per-unit sum."""
    body = structure.body
    batch, units, _ = errors.shape
    out = np.zeros((batch, units, body.num_detectors), dtype=bool)
    for unit in range(units):
        value = dense(body.h_diag, errors[:, unit])
        for index, matrix in enumerate(body.h_sub):
            source = unit - 1 - index
            if source >= 0:
                value = value ^ dense(matrix, errors[:, source])
        out[:, unit] = value
    return out


def contributions_reference(
    structure: UnitStructure, errors_before: npt.NDArray[np.bool_]
) -> npt.NDArray[np.bool_]:
    """Reference implementation of `contributions_onto` over every source unit."""
    body = structure.body
    span = structure.imprint_span
    batch = errors_before.shape[0]
    out = np.zeros((batch, span, body.num_detectors), dtype=bool)
    for target in range(span):
        value = np.zeros((batch, body.num_detectors), dtype=bool)
        for index in range(span):
            source = span - 1 - index + target
            if 0 <= source < span:
                value = value ^ dense(body.h_sub[index], errors_before[:, source])
        out[:, target] = value
    return out


def test_own_detectors_matches_the_dense_product(structure: UnitStructure) -> None:
    errors = random_errors(structure, 7, 1, seed=1)[:, 0]
    assert np.array_equal(
        own_det(structure.body, errors), dense(structure.body.h_diag, errors)
    )


def test_imprint_detectors_matches_the_dense_product(
    structure: UnitStructure,
) -> None:
    errors = random_errors(structure, 7, 1, seed=2)[:, 0]
    for distance in range(1, structure.imprint_span + 1):
        assert np.array_equal(
            imprint_det(structure.body, errors, distance),
            dense(structure.body.h_sub[distance - 1], errors),
        )


def test_imprint_detectors_refuses_a_distance_outside_the_span(
    structure: UnitStructure,
) -> None:
    errors = random_errors(structure, 2, 1, seed=3)[:, 0]
    with pytest.raises(ValueError, match="distance"):
        imprint_det(structure.body, errors, 0)
    with pytest.raises(ValueError, match="distance"):
        imprint_det(structure.body, errors, structure.imprint_span + 1)


def test_observables_matches_the_dense_product(structure: UnitStructure) -> None:
    errors = random_errors(structure, 7, 1, seed=4)[:, 0]
    assert np.array_equal(
        observables(structure.body, errors), dense(structure.body.l_seg, errors)
    )


def test_observables_has_one_column_per_logical(structure: UnitStructure) -> None:
    errors = random_errors(structure, 3, 1, seed=5)[:, 0]
    assert observables(structure.body, errors).shape == (3, structure.num_observables)


@pytest.mark.parametrize("units", [1, 2, 5])
def test_window_detectors_matches_the_banded_dense_product(
    structure: UnitStructure, units: int
) -> None:
    errors = random_errors(structure, 6, units, seed=10 + units)
    result = window_det(structure, errors)
    assert result.shape == (6, units, structure.body.num_detectors)
    assert result.dtype == np.bool_
    assert np.array_equal(result, banded_reference(structure, errors))


def test_window_detectors_omits_contributions_from_before_the_array(
    structure: UnitStructure,
) -> None:
    errors = random_errors(structure, 4, 3, seed=11)
    result = window_det(structure, errors)
    assert np.array_equal(result[:, 0], own_det(structure.body, errors[:, 0]))


def test_window_detectors_is_linear_over_the_units(structure: UnitStructure) -> None:
    errors = random_errors(structure, 4, 4, seed=12)
    units = np.arange(4)
    accumulated = np.zeros((4, 4, structure.body.num_detectors), dtype=bool)
    for unit in range(4):
        keep = (units == unit)[None, :, None]
        accumulated = accumulated ^ window_det(structure, np.where(keep, errors, False))
    assert np.array_equal(accumulated, window_det(structure, errors))


def test_window_detectors_refuses_a_wrong_mechanism_count(
    structure: UnitStructure,
) -> None:
    errors = np.zeros((2, 3, structure.body.num_mech + 1), dtype=bool)
    with pytest.raises(ValueError, match="mechanism"):
        window_det(structure, errors)


def test_contributions_onto_matches_the_explicit_per_distance_sum(
    structure: UnitStructure,
) -> None:
    span = structure.imprint_span
    errors = random_errors(structure, 6, span, seed=20)
    result = contributions_onto(structure, errors)
    assert result.shape == (6, span, structure.body.num_detectors)
    assert result.dtype == np.bool_
    assert np.array_equal(result, contributions_reference(structure, errors))


def test_contributions_onto_is_the_boundary_part_of_window_detectors(
    structure: UnitStructure,
) -> None:
    span = structure.imprint_span
    errors = random_errors(structure, 5, span + 3, seed=21)
    joined = window_det(structure, errors)[:, span : 2 * span]
    alone = window_det(structure, errors[:, span:])[:, :span]
    assert np.array_equal(joined ^ alone, contributions_onto(structure, errors[:, :span]))


def test_contributions_onto_refuses_a_wrong_number_of_preceding_units(
    structure: UnitStructure,
) -> None:
    errors = random_errors(structure, 2, structure.imprint_span + 1, seed=22)
    with pytest.raises(ValueError, match="imprint_span"):
        contributions_onto(structure, errors)
