"""
Circuit tiling: `tile` cuts a template memory circuit, lossy or lossless, into
prologue, body unit and epilogue circuits with per-block slices of its
measurement-to-detector and observable support matrices, so a tableau simulator runs
any admissible round count one block at a time.
"""

from __future__ import annotations

import dataclasses
import logging

import numpy as np
import numpy.typing as npt
import stim
from scipy.sparse import csr_matrix

from qec_atom.circuit_maps import (
    build_m2d_matrix,
    build_obs_supp_matrix,
    detector_rounds,
    position_rounds,
)
from qec_atom.unit_structure._parse.boundary import MIN_BODY_UNITS
from qec_atom.unit_structure.types import (
    CircuitBlock,
    CircuitTiling,
    TemplateTooShortError,
    _Layers,
)

logger = logging.getLogger(__name__)

#: Instructions stripped from block circuits; per-block matrices replace them.
ANNOTATIONS = frozenset(
    {"DETECTOR", "OBSERVABLE_INCLUDE", "QUBIT_COORDS", "SHIFT_COORDS"}
)
#: Block index of the prologue; body units are `[0, k)` and the epilogue is `k`.
PROLOGUE = -1

LongArray = npt.NDArray[np.int64]


def _gates(circuit: stim.Circuit) -> stim.Circuit:
    """
    Return a flat circuit with its `ANNOTATIONS` instructions stripped.
    """
    out = stim.Circuit()
    for instruction in circuit:
        if instruction.name not in ANNOTATIONS:
            out.append(instruction)
    return out


def _refuse(detail: str) -> ValueError:
    """
    Build the `ValueError` for body units that are not copies of one another.
    """
    return ValueError(
        f"the body units are not copies of one another: {detail}; the circuit "
        "cannot be tiled to other round counts (a teleportation memory must swap the "
        "teleported state back into the live code, as build_memory_circuit does)."
    )


def _check_copies(units: list[stim.Circuit]) -> None:
    """
    Check that every body unit circuit equals body unit 0.

    Raises:
        ValueError: If a body unit differs from body unit 0.

    """
    for index, unit in enumerate(units):
        if unit != units[0]:
            raise _refuse(f"body unit {index} differs from body unit 0")


def _cut(flat: stim.Circuit, structure: _Layers) -> tuple[LongArray, LongArray, int]:
    """
    Assign every flat instruction position and every detector to its block.

    Args:
        flat: The flattened template circuit.
        structure: The circuit's Pauli layer.

    Returns:
        `(position_block, detector_block, units)`: int64 `[len(flat)]` and int64
        `[num_detectors]` block indices, and the number of body units `k`.

    Raises:
        ValueError: If the structure does not tile the circuit.
        TemplateTooShortError: If it tiles it into fewer than `MIN_BODY_UNITS` body
            units.

    """
    det_round = detector_rounds(flat)
    position_round = position_rounds(flat, det_round)[: len(flat)]
    first = int(det_round.min()) + structure.prologue_rounds
    units = structure.body_units_for(int(np.unique(det_round).size) - 1)
    if units < MIN_BODY_UNITS:
        raise TemplateTooShortError(
            f"the circuit has {units} body unit(s); the tiling needs at least two "
            "body units to check that they repeat."
        )

    def block_of(rounds: LongArray) -> LongArray:
        """
        Map rounds to block indices; rounds past the last body unit fall in the
        epilogue.
        """
        unit = np.minimum((rounds - first) // structure.unit_rounds, units)
        return np.where(rounds < first, PROLOGUE, unit).astype(np.int64)

    return block_of(position_round), block_of(det_round), units


def _meas_blocks(flat: stim.Circuit, position_block: LongArray) -> LongArray:
    """
    Return int64 `[num_measurements]`, the block of each measurement's instruction.
    """
    counts = np.array([inst.num_measurements for inst in flat], dtype=np.int64)
    return np.repeat(position_block, counts)


def _block_m2d(
    m2d: csr_matrix, detectors: LongArray, start: int, stop: int, lookback: int
) -> csr_matrix:
    """
    Slice a block's rows out of the template's measurement-to-detector matrix.

    Args:
        m2d: The template's measurement-to-detector matrix, CSR.
        detectors: The block's detector ids, in row order.
        start: Index of the block's first measurement.
        stop: One past the index of the block's last measurement.
        lookback: Number of measurements before `start` the columns keep.

    Returns:
        uint8 CSR `[detectors.size, lookback + stop - start]`, column `lookback` being
        measurement `start`.

    """
    rows = m2d[detectors].tocoo()
    columns = rows.col.astype(np.int64) - start + lookback
    matrix = csr_matrix(
        (rows.data, (rows.row, columns)),
        shape=(detectors.size, lookback + stop - start),
        dtype=np.uint8,
    )
    matrix.sort_indices()
    return matrix


def _same_matrix(left: csr_matrix, right: csr_matrix) -> bool:
    """
    Return True if two sparse matrices have the same shape and entries.
    """
    return bool(left.shape == right.shape and (left != right).nnz == 0)


def _lead_units(
    built: dict[int, CircuitBlock], units: int, on_prologue: tuple[bool, ...]
) -> int:
    """
    Count the leading body units that keep their own `m2d`: the units up to the last
    one whose `m2d` differs from the last unit's.

    Args:
        built: The blocks of the template circuit, keyed by block index.
        units: Number of body units of the template circuit.
        on_prologue: Per body unit, True if a detector of the unit depends on a
            prologue measurement.

    Returns:
        The number of leading units that keep their own `m2d` in `body_lead`.

    Raises:
        ValueError: If a unit that depends on no prologue measurement differs from
            the last.
        TemplateTooShortError: If no two body units share one `m2d`.

    """
    lead = units - 1
    while lead > 0 and _same_matrix(built[lead - 1].m2d, built[units - 1].m2d):
        lead -= 1
    for unit in range(lead):
        if not on_prologue[unit] and not _same_matrix(
            built[unit].m2d, built[units - 1].m2d
        ):
            raise _refuse(f"body unit {unit} has a different m2d")
    if (
        lead >= units - 1
        and units > 1
        and not _same_matrix(built[units - 2].m2d, built[units - 1].m2d)
    ):
        raise TemplateTooShortError(
            "no two body units of the template circuit share one "
            "measurement-to-detector matrix, so the steady one cannot be told from "
            "a boundary one; build the template circuit with more rounds."
        )
    return lead


def _epilogue_reach(
    m2d: csr_matrix, detectors: LongArray, meas_block: LongArray, units: int
) -> int:
    """
    Return how many body units back the epilogue's earliest dependency lies.

    Args:
        m2d: The template's measurement-to-detector matrix, CSR.
        detectors: The epilogue's detector ids.
        meas_block: int64 `[num_measurements]`, the block of each measurement.
        units: Number of body units of the template circuit.

    Returns:
        `units` minus the block of the earliest measurement the epilogue depends on,
        0 when it depends on none before itself.

    Raises:
        TemplateTooShortError: If the epilogue depends on a prologue measurement.

    """
    rows = m2d[detectors]
    earliest = int(meas_block[int(rows.indices.min())]) if rows.nnz else units
    if earliest == PROLOGUE:
        raise TemplateTooShortError(
            "the template circuit's epilogue depends on prologue measurements, so "
            "its measurement-to-detector matrix is a boundary one; build the "
            "template circuit with more rounds."
        )
    return units - earliest


def tile(circuit: stim.Circuit, structure: _Layers) -> CircuitTiling:
    """
    Tile a template memory circuit at the block boundaries of its Pauli layer.

    Args:
        circuit: The template memory circuit, lossy or lossless, with at least
            `MIN_BODY_UNITS` body units.
        structure: The Pauli layer parsed from `circuit` with its loss instructions
            stripped.

    Returns:
        The circuit's `CircuitTiling`.

    Raises:
        TypeError: If `circuit` is not a `stim.Circuit`.
        TemplateTooShortError: If the template holds too few body units.
        ValueError: If the structure belongs to another circuit, or the body units
            are not copies of one another.

    """
    if not isinstance(circuit, stim.Circuit):
        raise TypeError(f"expected a stim.Circuit, got {type(circuit).__name__}")
    flat = circuit.flattened()
    position_block, detector_block, units = _cut(flat, structure)
    blocks = (PROLOGUE, *range(units), units)
    meas_block = _meas_blocks(flat, position_block)
    expected = {
        PROLOGUE: structure.prologue.num_detectors,
        units: structure.epilogue.num_detectors,
    }
    order = np.lexsort((np.arange(detector_block.size), detector_rounds(flat)))

    detectors = {b: order[detector_block[order] == b] for b in blocks}
    for block in blocks:
        want = expected.get(block, structure.body.num_detectors)
        if detectors[block].size != want:
            raise ValueError(
                f"block {block} of the circuit holds {detectors[block].size} "
                f"detectors but the unit structure declares {want}; the structure "
                "was parsed from another circuit."
            )

    positions = {b: np.flatnonzero(position_block == b) for b in blocks}
    circuits = {
        b: _gates(flat[int(p[0]) : int(p[-1]) + 1]) if p.size else stim.Circuit()
        for b, p in positions.items()
    }
    starts = {b: int(np.searchsorted(meas_block, b, side="left")) for b in blocks}
    stops = {b: int(np.searchsorted(meas_block, b, side="right")) for b in blocks}

    m2d = build_m2d_matrix(flat).tocsr()
    obs_supp = build_obs_supp_matrix(flat).tocsc()
    reference = np.asarray(flat.reference_sample(), dtype=np.uint8)
    lookback = 0
    for block in blocks:
        rows = m2d[detectors[block]]
        if rows.nnz:
            lookback = max(lookback, starts[block] - int(rows.indices.min()))

    def assemble(block: int) -> CircuitBlock:
        start, stop = starts[block], stops[block]
        return CircuitBlock(
            circuit=circuits[block],
            num_measurements=stop - start,
            m2d=_block_m2d(m2d, detectors[block], start, stop, lookback),
            obs_supp=csr_matrix(obs_supp[:, start:stop], dtype=np.uint8),
            reference=reference[start:stop].copy(),
        )

    built = {block: assemble(block) for block in blocks}
    body_units = [circuits[u] for u in range(units)]
    _check_copies(body_units)
    on_prologue = tuple(
        bool(m2d[detectors[u]].nnz) and int(m2d[detectors[u]].indices.min()) < starts[0]
        for u in range(units)
    )
    lead = _lead_units(built, units, on_prologue)
    for unit in range(units):
        if not _same_matrix(built[unit].obs_supp, built[0].obs_supp):
            raise _refuse(f"body unit {unit} has a different obs_supp")
    reach = _epilogue_reach(m2d, detectors[units], meas_block, units)
    body = dataclasses.replace(built[lead], circuit=circuits[0])
    tiling = CircuitTiling(
        prologue=built[PROLOGUE],
        body=body,
        epilogue=built[units],
        body_lead=tuple(built[u].m2d for u in range(lead)),
        min_body_units=reach,
        lookback=lookback,
        num_qubits=flat.num_qubits,
        num_observables=flat.num_observables,
        template_body_units=units,
        body_reference_periodic=all(
            np.array_equal(built[u].reference, built[0].reference) for u in range(units)
        ),
    )
    logger.info(
        "circuit tiling: body_units=%d lookback=%d measurements=%d/%d/%d",
        units,
        lookback,
        tiling.prologue.num_measurements,
        body.num_measurements,
        tiling.epilogue.num_measurements,
    )
    return tiling
