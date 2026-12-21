"""
Stim detector error models of the unit blocks of a `UnitStructure`: the prologue, a
chunk of body units, and the epilogue, as `StreamDEMSampler` samples them.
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
    Compose block maps with map `i` shifted down by `row_offsets[i]`, keeping the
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


def block_dem_lines(
    block: UnitBlock,
    row_offsets: Sequence[Sequence[int]],
    observables: bool = True,
) -> list[str]:
    """
    Return one stim `error` line per mechanism of a block, in mechanism order.

    Map `h_diag` is placed at every offset of `row_offsets[0]` and `h_sub[i]` at
    every offset of `row_offsets[i + 1]`; a map with no offsets is left out. Entries
    landing on one row are reduced mod 2. Probabilities are written as the shortest
    decimal that round-trips, so stim reads back `block.p` unchanged.

    Args:
        block: Block whose mechanisms are written.
        row_offsets: Per map, `h_diag` first, then each `h_sub[i]`, the detector rows
            at which its first row is placed.
        observables: Whether the lines list the observables of `l_seg`.

    Returns:
        Lines `"error(p) D.. L.."`, detector and observable targets each sorted; a
        mechanism that flips nothing keeps its line as `"error(p)"`.

    Raises:
        ValueError: If `row_offsets` holds more than `1 + len(block.h_sub)` lists.

    """
    if len(row_offsets) > 1 + len(block.h_sub):
        raise ValueError(
            f"row_offsets must hold at most {1 + len(block.h_sub)} lists, one for "
            f"h_diag and one per h_sub map; got {len(row_offsets)}."
        )
    maps = [block.h_diag, *block.h_sub]
    placed = [
        (maps[index], offset)
        for index, offsets in enumerate(row_offsets)
        for offset in offsets
    ]
    detectors = _column_targets(
        _placed_rows(
            [matrix for matrix, _ in placed],
            [offset for _, offset in placed],
            block.num_mech,
        ),
        "D",
    )
    observable_targets = (
        _column_targets(_placed_rows([block.l_seg], [0], block.num_mech), "L")
        if observables
        else [""] * block.num_mech
    )
    return [
        f"error({float(p)!r}){dets}{obs}"
        for p, dets, obs in zip(block.p, detectors, observable_targets, strict=True)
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
    Return the DEM of a unit chunk of `units` consecutive body units.

    Its detectors cover `units + imprint_span` units; the last `imprint_span` hold
    the chunk's imprint on the units after it.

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
        block_dem_lines(body, [[index * width] for index in range(1 + len(body.h_sub))])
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

    Args:
        structure: The unit structure whose prologue block is written.

    Returns:
        A DEM with `prologue.num_mech` errors,
        `prologue.num_detectors + len(prologue.h_sub) * n_det_unit` detectors and
        `num_observables` observables.

    """
    prologue, width = structure.prologue, structure.body.num_detectors
    own = prologue.num_detectors
    offsets = [[0]] + [[own + index * width] for index in range(len(prologue.h_sub))]
    lines = block_dem_lines(prologue, offsets)
    tail = _declare_widths(own + len(prologue.h_sub) * width, structure.num_observables)
    return stim.DetectorErrorModel("\n".join([*lines, *tail]))


def epilogue_dem(structure: UnitStructure) -> stim.DetectorErrorModel:
    """
    Return the DEM of the epilogue block on its own detectors.

    Args:
        structure: The unit structure whose epilogue block is written.

    Returns:
        A DEM with `epilogue.num_mech` errors, `epilogue.num_detectors` detectors
        and `num_observables` observables.

    """
    epilogue = structure.epilogue
    lines = block_dem_lines(epilogue, [[0]])
    tail = _declare_widths(epilogue.num_detectors, structure.num_observables)
    return stim.DetectorErrorModel("\n".join([*lines, *tail]))
