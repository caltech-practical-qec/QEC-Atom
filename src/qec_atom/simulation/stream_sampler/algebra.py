"""
Unit-block algebra of the Pauli layer: the GF(2) block maps that turn mechanism
indicators into detector values, observable values and imprints, vectorized over shots.
The stream samplers do not import it; it is a reference implementation.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt
from scipy.sparse import csr_matrix

from qec_atom.codes.gf2 import parity_product
from qec_atom.unit_structure import UnitBlock, UnitStructure


def _apply(matrix: csr_matrix, errors: npt.NDArray[np.bool_]) -> npt.NDArray[np.bool_]:
    """
    Apply one block map to a batch of mechanism indicators, `matrix @ e` per shot.

    Args:
        matrix: uint8 CSR `[n_rows, n_mech]` block map.
        errors: bool `[n_shots, n_mech]` mechanism indicators.

    Returns:
        C-contiguous bool `[n_shots, n_rows]`.

    Raises:
        ValueError: when `errors` is not 2-D or its width is not `n_mech`.

    """
    if errors.ndim != 2 or errors.shape[1] != matrix.shape[1]:
        raise ValueError(
            f"expected errors of shape [n_shots, {matrix.shape[1]}], got "
            f"{tuple(errors.shape)}; the mechanism count must match the block map."
        )
    bits = np.ascontiguousarray(errors.T, dtype=np.uint8)
    return np.ascontiguousarray(parity_product(matrix, bits).T)


def own_det(block: UnitBlock, errors: npt.NDArray[np.bool_]) -> npt.NDArray[np.bool_]:
    """
    Return the detector values a block's mechanisms leave on the block's own
    detectors, `H_diag @ e` per shot.

    Args:
        block: block whose `h_diag` is applied.
        errors: bool `[n_shots, n_mech]` mechanism indicators of the block.

    Returns:
        bool `[n_shots, n_det_block]`.

    Raises:
        ValueError: when `errors` is not 2-D or its width is not `block.num_mech`.

    """
    return _apply(block.h_diag, errors)


def imprint_det(
    block: UnitBlock, errors: npt.NDArray[np.bool_], distance: int
) -> npt.NDArray[np.bool_]:
    """
    Return the detector values a block's mechanisms leave on the unit `distance`
    units later, `H_sub[distance - 1] @ e` per shot.

    Args:
        block: block whose `h_sub[distance - 1]` is applied.
        errors: bool `[n_shots, n_mech]` mechanism indicators of the block.
        distance: how many units after the block the detectors lie, 1 for the next
            unit.

    Returns:
        bool `[n_shots, n_det_unit]`.

    Raises:
        ValueError: when `distance < 1` or `distance > len(block.h_sub)`, or when
            `errors` is not 2-D or its width is not `block.num_mech`.

    """
    if not 1 <= distance <= len(block.h_sub):
        raise ValueError(
            f"distance {distance} is outside the block's imprint span; it must "
            f"be between 1 and {len(block.h_sub)}."
        )
    return _apply(block.h_sub[distance - 1], errors)


def observables(
    block: UnitBlock, errors: npt.NDArray[np.bool_]
) -> npt.NDArray[np.bool_]:
    """
    Return the observable values of a block's mechanisms, `L @ e` per shot.

    Args:
        block: block whose `l_seg` is applied.
        errors: bool `[n_shots, n_mech]` mechanism indicators of the block.

    Returns:
        bool `[n_shots, n_obs]`.

    Raises:
        ValueError: when `errors` is not 2-D or its width is not `block.num_mech`.

    """
    return _apply(block.l_seg, errors)


def window_det(
    structure: UnitStructure, errors: npt.NDArray[np.bool_]
) -> npt.NDArray[np.bool_]:
    """
    Return the detector values of a run of consecutive body units.

    Unit `k` of the run receives `H_diag @ e_k` XOR `H_sub[i] @ e_(k-1-i)` for every
    `i` whose source unit lies inside the run. Terms from units before the run are
    dropped; `contributions_onto` returns them.

    Args:
        structure: parsed structure whose body block is applied.
        errors: bool `[n_shots, units, n_mech]` mechanism indicators, one row per
            unit of the run in order.

    Returns:
        bool `[n_shots, units, n_det_unit]`.

    Raises:
        ValueError: when the last axis of `errors` is not `n_mech`.

    """
    body = structure.body
    batch, units = errors.shape[0], errors.shape[1]
    flat = errors.reshape(batch * units, -1)
    result = own_det(body, flat).reshape(batch, units, body.num_detectors)
    for index, matrix in enumerate(body.h_sub):
        shift = index + 1
        if shift >= units:
            break
        source = errors[:, : units - shift].reshape(batch * (units - shift), -1)
        shifted = _apply(matrix, source).reshape(
            batch, units - shift, body.num_detectors
        )
        pad = np.zeros((batch, shift, body.num_detectors), dtype=bool)
        result = result ^ np.concatenate((pad, shifted), axis=1)
    return result


def contributions_onto(
    structure: UnitStructure, errors_before: npt.NDArray[np.bool_]
) -> npt.NDArray[np.bool_]:
    """
    Return the imprint of the `s = imprint_span` units before a boundary on the `s`
    units after it.

    With the units before the boundary numbered `-s` to `-1`, unit `t` in `[0, s)`
    after it receives the XOR of `H_sub[i] @ e_(t-1-i)` over `i` in `[t, s)`.

    Args:
        structure: parsed structure whose body block is applied.
        errors_before: bool `[n_shots, imprint_span, n_mech]` mechanism indicators
            of the units just before the boundary, oldest first.

    Returns:
        bool `[n_shots, imprint_span, n_det_unit]`, one slice per unit after the
        boundary.

    Raises:
        ValueError: when `errors_before` does not hold `imprint_span` units, or its
            last axis is not `n_mech`.

    """
    body = structure.body
    span = structure.imprint_span
    if errors_before.shape[1] != span:
        raise ValueError(
            f"expected errors_before to hold imprint_span = {span} units, got "
            f"{errors_before.shape[1]}."
        )
    batch = errors_before.shape[0]
    imprints: list[npt.NDArray[np.bool_]] = []
    for target in range(span):
        value = np.zeros((batch, body.num_detectors), dtype=bool)
        for index in range(target, span):
            value = value ^ _apply(
                body.h_sub[index], errors_before[:, span - 1 - index + target]
            )
        imprints.append(value)
    return np.stack(imprints, axis=1)
