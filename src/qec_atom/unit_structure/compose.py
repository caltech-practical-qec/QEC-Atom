"""
Compose a `UnitStructure` back into the DEM check matrix, the DEM observable matrix and
the probabilities of a memory at any admissible round count.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt
from scipy.sparse import csr_matrix

from qec_atom.codes.gf2 import gf2_csr
from qec_atom.unit_structure.types import UnitBlock, UnitStructure


def _epilogue_unit_rows(
    structure: UnitStructure, offset: int
) -> tuple[npt.NDArray[np.int64], ...]:
    """
    Split the epilogue's rows into `unit_rounds`-round slices for the imprints of
    the last body units.

    Args:
        structure: The structure whose epilogue is split.
        offset: Row of the epilogue's first detector in the composed matrix.

    Returns:
        Per epilogue slice in round order, int64 row indices of the composed matrix;
        empty when the epilogue has no detectors.

    """
    relative = structure.epilogue.det_coords[:, 2].astype(np.int64)
    if relative.size == 0:
        return ()
    unit_of_row = relative // structure.unit_rounds
    return tuple(
        np.flatnonzero(unit_of_row == unit).astype(np.int64) + offset
        for unit in range(int(unit_of_row.max()) + 1)
    )


def _check_imprinted_slices(structure: UnitStructure) -> None:
    """
    Check that each of the first `imprint_span` epilogue slices holds a body unit's
    detectors, rounds shifted by the slice.

    These slices are what the imprints of the last body unit (or of the prologue,
    with no body units) reach.

    Raises:
        ValueError: When a slice is missing or holds other detectors.

    """
    body = structure.body.det_coords
    coords = structure.epilogue.det_coords
    unit_of_row = coords[:, 2].astype(np.int64) // structure.unit_rounds
    for trailing in range(structure.imprint_span):
        shifted = coords[unit_of_row == trailing].copy()
        shifted[:, 2] -= trailing * structure.unit_rounds
        if not np.array_equal(shifted, body):
            raise ValueError(
                f"the epilogue is too short for the body's imprints: its unit slice "
                f"{trailing} holds {shifted.shape[0]} detectors where a body unit "
                f"holds {body.shape[0]}, or other ones. parse_unit_structure refuses "
                "such a template; build it with unit_rounds more rounds."
            )


def _place(
    matrix: csr_matrix,
    row_map: npt.NDArray[np.int64],
    column_offset: int,
    rows: list[npt.NDArray[np.int64]],
    cols: list[npt.NDArray[np.int64]],
) -> None:
    """
    Append the entries of one block map to the coordinate lists `rows` and `cols`,
    its rows mapped through `row_map` and its columns shifted by `column_offset`.

    Raises:
        ValueError: When the block map's row count differs from `row_map.size`.

    """
    if matrix.shape[0] != row_map.size:
        raise ValueError(
            f"a block with {matrix.shape[0]} rows cannot be placed on "
            f"{row_map.size} rows; the units do not line up."
        )
    block = matrix.tocoo()
    rows.append(row_map[block.row])
    cols.append(block.col.astype(np.int64) + column_offset)


def compose_unit_structure(
    structure: UnitStructure, rounds: int
) -> tuple[csr_matrix, csr_matrix, npt.NDArray[np.float64]]:
    """
    Compose the DEM of a memory with `rounds` rounds from its `UnitStructure`.

    The result equals the circuit's own DEM up to the order of the mechanisms, whose
    columns run prologue, body units in order, epilogue.

    Args:
        structure: Structure parsed from a template circuit of the same memory.
        rounds: Rounds `R` of the memory to compose.

    Returns:
        `(H, L, p)`: the DEM check matrix, uint8 CSR `[n_det, n_mech]` with rows in
        `(round, detector id)` order; the DEM observable matrix, uint8 CSR
        `[num_observables, n_mech]`; and the probabilities, float64 `[n_mech]`.

    Raises:
        ValueError: When `structure` does not admit `rounds`, or the epilogue is too
            short for the body's imprints.

    """
    units = structure.body_units_for(rounds)
    _check_imprinted_slices(structure)
    prologue, body, epilogue = structure.prologue, structure.body, structure.epilogue
    body_offset = prologue.num_detectors
    epilogue_offset = body_offset + units * body.num_detectors
    total_detectors = epilogue_offset + epilogue.num_detectors
    epilogue_rows = _epilogue_unit_rows(structure, epilogue_offset)

    def unit_rows(unit: int) -> npt.NDArray[np.int64]:
        """
        Return the composed rows of unit `unit`: body unit `unit` when it is below
        `units`, otherwise the matching epilogue slice.
        """
        if unit < units:
            return (
                np.arange(body.num_detectors, dtype=np.int64)
                + body_offset
                + unit * body.num_detectors
            )
        trailing = unit - units
        if trailing >= len(epilogue_rows):
            raise ValueError(
                f"an imprint reaches unit {unit}, past the {units} body units "
                f"and the {len(epilogue_rows)} epilogue units of a "
                f"{rounds}-round circuit."
            )
        return epilogue_rows[trailing]

    det_rows: list[npt.NDArray[np.int64]] = []
    det_cols: list[npt.NDArray[np.int64]] = []
    obs_rows: list[npt.NDArray[np.int64]] = []
    obs_cols: list[npt.NDArray[np.int64]] = []
    observable_map = np.arange(structure.num_observables, dtype=np.int64)
    probs: list[npt.NDArray[np.float64]] = []

    def add(block: UnitBlock, own: npt.NDArray[np.int64], first_unit: int) -> None:
        """
        Place one block on the rows `own`, its `h_sub[i]` on unit `first_unit + i`,
        with its columns after those of the blocks placed so far.
        """
        column_offset = sum(part.size for part in probs)
        _place(block.h_diag, own, column_offset, det_rows, det_cols)
        for imprint, matrix in enumerate(block.h_sub):
            _place(
                matrix,
                unit_rows(first_unit + imprint),
                column_offset,
                det_rows,
                det_cols,
            )
        _place(block.l_seg, observable_map, column_offset, obs_rows, obs_cols)
        probs.append(block.p)

    # The prologue's imprints start at body unit 0, body unit `u`'s at unit `u + 1`;
    # the epilogue has none.
    add(prologue, np.arange(prologue.num_detectors, dtype=np.int64), 0)
    for unit in range(units):
        add(body, unit_rows(unit), unit + 1)
    add(
        epilogue,
        np.arange(epilogue.num_detectors, dtype=np.int64) + epilogue_offset,
        units,
    )

    num_mech = sum(part.size for part in probs)
    matrix_h = gf2_csr(
        np.concatenate(det_rows),
        np.concatenate(det_cols),
        (total_detectors, num_mech),
    )
    matrix_l = gf2_csr(
        np.concatenate(obs_rows),
        np.concatenate(obs_cols),
        (structure.num_observables, num_mech),
    )
    return matrix_h, matrix_l, np.concatenate(probs)
