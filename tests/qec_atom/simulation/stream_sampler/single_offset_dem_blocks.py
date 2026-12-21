"""
Reference single-offset `block_dem_lines` and the chunk, prologue and epilogue DEMs
built from it; the general builder must reproduce them byte for byte.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import stim
from scipy.sparse import coo_matrix, csc_matrix, csr_matrix

from qec_atom.unit_structure import UnitBlock, UnitStructure


def _placed_rows(
    maps: Sequence[csr_matrix], row_offsets: Sequence[int], num_mech: int
) -> csc_matrix:
    """
    Stack block maps with map `i` shifted down by `row_offsets[i]`, keeping the
    entries that occur an odd number of times, so each column holds the GF(2)
    support of a mechanism.

    Returns:
        int64 CSC `[max row + 1, num_mech]` with sorted row indices per column.

    """
    parts = [coo_matrix(matrix) for matrix in maps]
    rows = np.concatenate(
        [np.zeros(0, dtype=np.int64)]
        + [
            part.row.astype(np.int64) + offset
            for part, offset in zip(parts, row_offsets)
        ]
    )
    cols = np.concatenate(
        [np.zeros(0, dtype=np.int64)] + [part.col.astype(np.int64) for part in parts]
    )
    weights = np.concatenate(
        [np.zeros(0, dtype=np.int64)] + [part.data.astype(np.int64) for part in parts]
    )
    height = int(rows.max(initial=-1)) + 1
    placed = csc_matrix((weights, (rows, cols)), shape=(height, num_mech))
    placed.sum_duplicates()
    odd = csc_matrix(
        (placed.data % 2, placed.indices, placed.indptr), shape=placed.shape
    )
    odd.eliminate_zeros()
    odd.sort_indices()
    return odd


def _column_targets(matrix: csc_matrix, prefix: str) -> list[str]:
    """
    Return, per column of a CSC matrix, its row indices as stim targets such as
    `"D3 D7"`, each preceded by a space; an empty column gives an empty string.
    """
    return [
        "".join(
            f" {prefix}{row}"
            for row in matrix.indices[matrix.indptr[col] : matrix.indptr[col + 1]]
        )
        for col in range(matrix.shape[1])
    ]


def block_dem_lines(block: UnitBlock, row_offsets: Sequence[int]) -> list[str]:
    """
    Return one stim `error` line per mechanism of a block, in the block's mechanism
    order. Map `h_diag` places its detector rows at `row_offsets[0]` and map
    `h_sub[i]` at `row_offsets[i + 1]`; the maps past the last offset are left out.
    `l_seg` gives the observable targets. The probability is written as the shortest
    decimal that round-trips, so stim reads back `block.p` unchanged.

    Args:
        block: Block whose mechanisms are written.
        row_offsets: Detector row of the first row of `h_diag`, then of each kept
            `h_sub[i]`.

    Returns:
        Lines `"error(p) D.. L.."`, detector and observable targets each sorted.

    Raises:
        ValueError: If `row_offsets` is empty or longer than `1 + len(block.h_sub)`.

    """
    if not 1 <= len(row_offsets) <= 1 + len(block.h_sub):
        raise ValueError(
            f"row_offsets must hold between 1 and {1 + len(block.h_sub)} entries, "
            f"one for h_diag and one per kept h_sub map; got {len(row_offsets)}."
        )
    maps = [block.h_diag, *block.h_sub][: len(row_offsets)]
    detectors = _column_targets(_placed_rows(maps, row_offsets, block.num_mech), "D")
    observables = _column_targets(_placed_rows([block.l_seg], [0], block.num_mech), "L")
    return [
        f"error({float(p)!r}){dets}{obs}"
        for p, dets, obs in zip(block.p, detectors, observables, strict=True)
    ]


def _declare_widths(num_detectors: int, num_observables: int) -> list[str]:
    """
    Return the lines that fix a DEM's widths when no mechanism flips its last
    detector or observable.
    """
    lines = [f"detector D{num_detectors - 1}"] if num_detectors > 0 else []
    if num_observables > 0:
        lines.append(f"logical_observable L{num_observables - 1}")
    return lines


def chunk_dem(structure: UnitStructure, units: int) -> stim.DetectorErrorModel:
    """
    Return the DEM of a unit chunk of `units` consecutive body units. Its mechanisms
    are the body block's, unit by unit; its detectors cover `units + imprint_span`
    units, so the last `imprint_span` units hold the unit chunk's imprint on the units
    after it.

    Args:
        structure: Structure whose body block is written.
        units: Number of body units in the unit chunk, at least 1.

    Returns:
        A DEM with `units * body.num_mech` errors in unit-major order,
        `(units + imprint_span) * n_det_unit` detectors and `num_observables`
        observables.

    Raises:
        ValueError: If `units < 1`.

    """
    if units < 1:
        raise ValueError(f"a unit chunk holds at least one body unit, got {units}.")
    body, span = structure.body, structure.imprint_span
    width = body.num_detectors
    unit_text = "\n".join(
        block_dem_lines(body, [index * width for index in range(1 + len(body.h_sub))])
    )
    shifted = f"\nshift_detectors {width}\n".join([unit_text] * units)
    # After units - 1 shifts, the unit chunk's last detector is relative row
    # (1 + span) * width - 1 of the last unit.
    tail = _declare_widths((1 + span) * width, structure.num_observables)
    return stim.DetectorErrorModel("\n".join([shifted, *tail]))


def prologue_dem(structure: UnitStructure) -> stim.DetectorErrorModel:
    """
    Return the DEM of the prologue block: its own detectors, then its imprint on
    each of the first `len(prologue.h_sub)` body units.

    Returns:
        A DEM with `prologue.num_mech` errors,
        `prologue.num_detectors + len(prologue.h_sub) * n_det_unit` detectors and
        `num_observables` observables.

    """
    prologue, width = structure.prologue, structure.body.num_detectors
    own = prologue.num_detectors
    offsets = [0] + [own + index * width for index in range(len(prologue.h_sub))]
    lines = block_dem_lines(prologue, offsets)
    tail = _declare_widths(own + len(prologue.h_sub) * width, structure.num_observables)
    return stim.DetectorErrorModel("\n".join([*lines, *tail]))


def epilogue_dem(structure: UnitStructure) -> stim.DetectorErrorModel:
    """
    Return the DEM of the epilogue block on its own detectors.

    Returns:
        A DEM with `epilogue.num_mech` errors, `epilogue.num_detectors` detectors
        and `num_observables` observables.

    """
    epilogue = structure.epilogue
    lines = block_dem_lines(epilogue, [0])
    tail = _declare_widths(epilogue.num_detectors, structure.num_observables)
    return stim.DetectorErrorModel("\n".join([*lines, *tail]))
