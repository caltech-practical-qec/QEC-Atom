"""
Tests for the tiling `parse_unit_structure` attaches (`UnitStructure.tiling`, cut by the
private `tile`) against circuits built at other round counts.
"""

from __future__ import annotations

import dataclasses
import functools

import numpy as np
import pytest
import stim
from scipy.sparse import coo_matrix, csr_matrix

from qec_atom.circuit_maps import (
    relabel_swaps,
    build_m2d_matrix,
    build_obs_supp_matrix,
    strip_loss_instructions,
)
from qec_atom.experiment import WindowContext
from qec_atom.unit_structure import (
    CircuitBlock,
    CircuitTiling,
    UnitStructure,
    parse_unit_structure,
)
from qec_atom.unit_structure._parse.tiling import (
    ANNOTATIONS,
    PROLOGUE,
    _cut,
    _meas_blocks,
    tile,
)

from ..lossy_fixtures import (
    lossy_circuit,
    lossy_window,
    period_four_circuit,
    period_four_window,
    unit_spec,
)

#: `(template rounds, tele_period, round counts to tile)`.
CASES = (
    (12, 2, (10, 12, 14, 16, 18, 20)),
    (6, 1, (5, 6, 7, 8, 9, 10)),
    (8, None, (4, 5, 8, 11)),
)


def memory_circuit(rounds: int, tele_period: int | None) -> stim.Circuit:
    """
    Return the lossy teleportation memory, or the standard memory without its loss
    instructions: a lossy standard memory never reloads a data atom and is refused.
    """
    circuit = lossy_circuit(rounds, tele_period)
    return strip_loss_instructions(circuit) if tele_period is None else circuit


@functools.lru_cache(maxsize=None)
def structure_of(rounds: int, tele_period: int | None) -> UnitStructure:
    return parse_unit_structure(
        memory_circuit(rounds, tele_period), **unit_spec(tele_period)
    )


@functools.lru_cache(maxsize=None)
def tiling_of(rounds: int, tele_period: int | None) -> CircuitTiling:
    return structure_of(rounds, tele_period).tiling


def signature(circuit: stim.Circuit) -> list[tuple[object, ...]]:
    """
    Return the non-annotation instructions of a circuit, up to target order.
    Measurement targets keep their order, since it fixes the measurement record.
    """
    out = []
    for inst in circuit.flattened():
        if inst.name in ANNOTATIONS:
            continue
        values = [t.value for t in inst.targets_copy()]
        data = stim.gate_data(inst.name)
        if data.produces_measurements:
            targets: tuple[object, ...] = tuple(values)
        elif data.is_two_qubit_gate:
            targets = tuple(sorted(zip(values[::2], values[1::2], strict=True)))
        else:
            targets = tuple(sorted(values))
        out.append((inst.name, tuple(inst.gate_args_copy()), targets))
    return out


def blocks_at(tiling: CircuitTiling, units: int) -> list[tuple[CircuitBlock, stim.Circuit]]:
    """
    Return the blocks of an experiment of `units` body units, in circuit order.
    """
    out = [(tiling.prologue, tiling.prologue.circuit)]
    out += [(tiling.body, tiling.body.circuit) for _ in range(units)]
    out.append((tiling.epilogue, tiling.epilogue.circuit))
    return out


def assembled(
    tiling: CircuitTiling, units: int, name: str
) -> csr_matrix:
    """
    Assemble the full `m2d` or `obs_supp` of `units` body units from the blocks, mod 2.
    """
    rows: list[int] = []
    cols: list[int] = []
    start = 0
    row = 0
    width = 0
    for index, (block, _) in enumerate(blocks_at(tiling, units)):
        body_unit = index - 1
        matrix = (
            tiling.body_m2d(body_unit)
            if name == "m2d" and 0 <= body_unit < units
            else getattr(block, name)
        ).tocoo()
        offset = start - (tiling.lookback if name == "m2d" else 0)
        rows.extend((matrix.row + row).tolist())
        cols.extend((matrix.col + offset).tolist())
        row += matrix.shape[0] if name == "m2d" else 0
        start += block.num_measurements
        width = start
    n_rows = row if name == "m2d" else tiling.num_observables
    data = np.ones(len(rows), dtype=np.int64)
    out = coo_matrix((data, (rows, cols)), shape=(n_rows, width)).tocsr()
    out.data %= 2
    out.eliminate_zeros()
    return out


def mod2(matrix: csr_matrix) -> csr_matrix:
    """
    Return a copy of a sparse matrix with its entries reduced mod 2.
    """
    out = csr_matrix(matrix, dtype=np.int64, copy=True)
    out.data %= 2
    out.eliminate_zeros()
    return out


def row_order(circuit: stim.Circuit) -> np.ndarray:
    """
    Return the detector ids of a circuit ordered by (round, detector id).
    """
    coords = circuit.get_detector_coordinates()
    return np.array(
        sorted(range(circuit.num_detectors), key=lambda d: (int(coords[d][2]), d)),
        dtype=np.int64,
    )


@pytest.mark.parametrize(("rounds", "tele_period", "_"), CASES)
def test_block_detector_counts_match_the_unit_structure(
    rounds: int, tele_period: int | None, _: tuple[int, ...]
) -> None:
    tiling = tiling_of(rounds, tele_period)
    structure = structure_of(rounds, tele_period)
    assert tiling.prologue.num_detectors == structure.prologue.num_detectors
    assert tiling.body.num_detectors == structure.body.num_detectors
    assert tiling.epilogue.num_detectors == structure.epilogue.num_detectors
    assert tiling.template_body_units == structure.body_units_for(rounds)
    assert tiling.num_qubits == memory_circuit(rounds, tele_period).num_qubits


@pytest.mark.parametrize(("rounds", "tele_period", "_"), CASES)
def test_blocks_hold_consistent_maps(
    rounds: int, tele_period: int | None, _: tuple[int, ...]
) -> None:
    tiling = tiling_of(rounds, tele_period)
    for block in (tiling.prologue, tiling.body, tiling.epilogue):
        assert block.m2d.shape == (
            block.num_detectors,
            tiling.lookback + block.num_measurements,
        )
        assert block.obs_supp.shape == (tiling.num_observables, block.num_measurements)
        assert block.reference.shape == (block.num_measurements,)
        assert block.reference.dtype == np.uint8
        assert block.num_measurements == block.circuit.num_measurements
    assert tiling.prologue.m2d[:, : tiling.lookback].nnz == 0


@pytest.mark.parametrize("tele_period", [1, 2])
def test_a_teleportation_body_unit_swaps_the_state_back_to_instance_zero(tele_period: int) -> None:
    rounds = 6 if tele_period == 1 else 12
    names = [inst.name for inst in tiling_of(rounds, tele_period).body.circuit]
    assert names.count("SWAP") == 1


@pytest.mark.parametrize(("rounds", "tele_period", "rounds_list"), CASES)
def test_the_tiled_circuit_is_the_circuit_built_at_that_round_count(
    rounds: int, tele_period: int | None, rounds_list: tuple[int, ...]
) -> None:
    tiling = tiling_of(rounds, tele_period)
    structure = structure_of(rounds, tele_period)
    for rounds_at in rounds_list:
        units = structure.body_units_for(rounds_at)
        tiled = stim.Circuit()
        for _, circuit in blocks_at(tiling, units):
            tiled += circuit
        assert signature(tiled) == signature(memory_circuit(rounds_at, tele_period)), rounds_at


@pytest.mark.parametrize(("rounds", "tele_period", "rounds_list"), CASES)
def test_the_tiled_record_maps_are_those_of_that_round_count(
    rounds: int, tele_period: int | None, rounds_list: tuple[int, ...]
) -> None:
    tiling = tiling_of(rounds, tele_period)
    structure = structure_of(rounds, tele_period)
    for rounds_at in rounds_list:
        truth = memory_circuit(rounds_at, tele_period)
        units = structure.body_units_for(rounds_at)
        detectors = build_m2d_matrix(truth)[row_order(truth)]
        observables = build_obs_supp_matrix(truth)
        got_det = assembled(tiling, units, "m2d")
        got_obs = assembled(tiling, units, "obs_supp")
        assert (got_det != mod2(detectors)).nnz == 0, rounds_at
        assert (got_obs != mod2(observables)).nnz == 0, rounds_at


@pytest.mark.parametrize(
    ("rounds", "tele_period", "rounds_list"), [c for c in CASES if c[1] is not None]
)
def test_a_knill_gadget_memory_tiles_to_the_circuit_built_at_that_round_count(
    rounds: int, tele_period: int, rounds_list: tuple[int, ...]
) -> None:
    """
    Every Knill round is a verbatim copy of the last, so the tiling rebuilds the
    circuit and its record maps at every round count.
    """
    template = lossy_circuit(rounds, tele_period, "knill")
    structure = parse_unit_structure(template, **unit_spec(tele_period))
    tiling = structure.tiling
    for rounds_at in rounds_list:
        truth = lossy_circuit(rounds_at, tele_period, "knill")
        units = structure.body_units_for(rounds_at)
        tiled = stim.Circuit()
        for _, circuit in blocks_at(tiling, units):
            tiled += circuit
        assert signature(tiled) == signature(truth), rounds_at
        detectors = build_m2d_matrix(truth)[row_order(truth)]
        observables = build_obs_supp_matrix(truth)
        assert (assembled(tiling, units, "m2d") != mod2(detectors)).nnz == 0, rounds_at
        assert (assembled(tiling, units, "obs_supp") != mod2(observables)).nnz == 0, rounds_at


@pytest.mark.parametrize(
    ("code_name", "basis", "rounds"),
    [
        *[("steane", basis, 24 + r) for basis in ("X", "Z") for r in range(4)],
        pytest.param("gross", "X", 24, marks=pytest.mark.slow),
        pytest.param("gross", "Z", 24, marks=pytest.mark.slow),
    ],
)
def test_a_lossy_period_four_memory_tiles_to_the_circuit_built_at_its_round_count(
    code_name: str, basis: str, rounds: int
) -> None:
    """
    The lossy one-bit memory at teleportation period 4 has a two-unit prologue; its
    tiling rebuilds the circuit and its record maps at the stream's round count.
    """
    structure = period_four_window(code_name, basis, rounds).structure
    tiling = structure.tiling
    truth = period_four_circuit(code_name, basis, rounds)
    units = structure.body_units_for(rounds)
    assert structure.prologue_rounds == 2 * structure.unit_rounds == 8
    assert units > tiling.template_body_units
    tiled = stim.Circuit()
    for _, circuit in blocks_at(tiling, units):
        tiled += circuit
    assert signature(tiled) == signature(truth)
    detectors = build_m2d_matrix(truth)[row_order(truth)]
    observables = build_obs_supp_matrix(truth)
    assert (assembled(tiling, units, "m2d") != mod2(detectors)).nnz == 0
    assert (assembled(tiling, units, "obs_supp") != mod2(observables)).nnz == 0


def test_every_memory_tiles_from_its_first_body_unit() -> None:
    # The detector after a teleportation round reads no earlier projection, so the
    # first body unit's m2d is already the steady one.
    for rounds, tele_period in ((12, 2), (6, 1), (8, None)):
        tiling = tiling_of(rounds, tele_period)
        assert tiling.body_lead == ()
        assert tiling.min_body_units == 1



def test_a_round_count_below_the_minimum_is_refused() -> None:
    tiling = tiling_of(12, 2)
    with pytest.raises(ValueError, match="TableauSampler"):
        tiling.validate_rounds(0)
    tiling.validate_rounds(2)


def test_block_circuits_hold_no_annotations() -> None:
    tiling = tiling_of(12, 2)
    for circuit in (
        tiling.prologue.circuit,
        tiling.body.circuit,
        tiling.epilogue.circuit,
    ):
        assert not {inst.name for inst in circuit} & ANNOTATIONS


def test_the_reference_record_is_periodic_on_builder_circuits() -> None:
    tiling = tiling_of(12, 2)
    assert tiling.body_reference_periodic
    assert not tiling.body.reference.any()


def test_a_non_circuit_is_refused() -> None:
    with pytest.raises(TypeError, match="stim.Circuit"):
        tile("M 0", structure_of(12, 2))  # type: ignore[arg-type]


def test_a_structure_of_another_circuit_is_refused() -> None:
    with pytest.raises(ValueError, match="another circuit|copies"):
        tile(lossy_circuit(12, 2), structure_of(6, 1))


def test_body_units_that_are_not_copies_are_refused() -> None:
    circuit = lossy_circuit(12, 2).flattened()
    structure = structure_of(12, 2)
    tiling = tiling_of(12, 2)
    start = len(tiling.prologue.circuit) + 2 * len(tiling.body.circuit) + 5
    broken = circuit[:start] + stim.Circuit("X_ERROR(0.25) 0") + circuit[start:]
    with pytest.raises(ValueError, match="copies"):
        tile(broken, structure)



def with_extra_dependency(
    circuit: stim.Circuit, structure: UnitStructure, unit: int, on_block: int
) -> stim.Circuit:
    """
    Return the flattened circuit with one more measurement of block `on_block` in the
    first detector of body unit `unit`, which changes that unit's `m2d` and no gate.
    """
    flat = circuit.flattened()
    position_block, _, _ = _cut(flat, structure)
    meas_block = _meas_blocks(flat, position_block)
    counts = np.cumsum([inst.num_measurements for inst in flat])
    index = next(
        i
        for i, inst in enumerate(flat)
        if inst.name == "DETECTOR" and position_block[i] == unit
    )
    detector = flat[index]
    before = int(counts[index])
    held = {before + target.value for target in detector.targets_copy()}
    extra = next(
        int(m) for m in np.flatnonzero(meas_block == on_block)[::-1] if int(m) not in held
    )
    edited = stim.CircuitInstruction(
        "DETECTOR",
        [*detector.targets_copy(), stim.target_rec(extra - before)],
        detector.gate_args_copy(),
    )
    out = flat[:index]
    out.append(edited)
    return out + flat[index + 1 :]


def test_a_middle_body_unit_with_its_own_m2d_is_refused() -> None:
    structure = structure_of(10, None)
    assert tiling_of(10, None).template_body_units >= 5
    broken = with_extra_dependency(memory_circuit(10, None), structure, 2, 2)
    with pytest.raises(ValueError, match="body unit 2 has a different m2d"):
        tile(broken, structure)


def test_a_leading_body_unit_that_depends_on_the_prologue_keeps_its_m2d() -> None:
    structure = structure_of(10, None)
    steady = tiling_of(10, None)
    edited = with_extra_dependency(memory_circuit(10, None), structure, 0, PROLOGUE)
    tiling = tile(edited, structure)
    assert len(tiling.body_lead) == 1
    assert (tiling.body_lead[0] != tiling.body.m2d).nnz > 0
    assert tiling.body.m2d.shape[0] == steady.body.m2d.shape[0]


def lead_unit_circuit(rounds: int) -> stim.Circuit:
    """
    Return `lossy_circuit(rounds, 2)` with one more prologue measurement in the first
    detector of body unit 0, so that unit has its own `m2d`.
    """
    structure = lossy_window(12, 2).structure
    return with_extra_dependency(lossy_circuit(rounds, 2), structure, 0, PROLOGUE)


def lead_unit_window() -> WindowContext:
    """
    Return `lossy_window(12, 2)` with the tiling of `lead_unit_circuit(12)`, which holds
    one leading body unit; `with_rounds` streams it at another round count.
    """
    template = lossy_window(12, 2)
    tiling = tile(lead_unit_circuit(12), template.structure)
    structure = dataclasses.replace(template.structure, tiling=tiling)
    return dataclasses.replace(template, structure=structure)


def test_a_leading_body_unit_tiles_with_its_own_m2d() -> None:
    structure = lead_unit_window().structure
    tiling = structure.tiling
    assert len(tiling.body_lead) == 1
    for rounds_at in (10, 12, 16):
        truth = lead_unit_circuit(rounds_at)
        units = structure.body_units_for(rounds_at)
        detectors = build_m2d_matrix(truth)[row_order(truth)]
        assert (assembled(tiling, units, "m2d") != mod2(detectors)).nnz == 0, rounds_at


def test_a_measurement_order_that_changes_is_refused() -> None:
    circuit = lossy_circuit(12, 2).flattened()
    tiling = tiling_of(12, 2)
    body = len(tiling.prologue.circuit)
    positions = [
        i for i, inst in enumerate(circuit) if inst.name == "M" and len(inst.targets_copy()) > 3
    ]
    target = next(p for p in positions if p > body * 2)
    swapped = circuit[target]
    values = [t.value for t in swapped.targets_copy()]
    values[0], values[1] = values[1], values[0]
    broken = (
        circuit[:target]
        + stim.Circuit(f"M {' '.join(map(str, values))}")
        + circuit[target + 1 :]
    )
    with pytest.raises(ValueError, match="copies"):
        tile(broken, structure_of(12, 2))


def test_a_circuit_with_one_body_unit_is_refused() -> None:
    circuit = lossy_circuit(6, 2)
    structure = structure_of(12, 2)
    with pytest.raises(ValueError, match="two body units"):
        tile(circuit, structure)


def test_the_tiling_is_frozen() -> None:
    tiling = tiling_of(12, 2)
    with pytest.raises(dataclasses.FrozenInstanceError):
        tiling.lookback = 0  # type: ignore[misc]


def test_a_rotating_knill_circuit_is_refused() -> None:
    rotating = relabel_swaps(lossy_circuit(12, 2))
    with pytest.raises(ValueError, match="copies"):
        tile(rotating, structure_of(12, 2))
