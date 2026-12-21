"""Tests for `parse_unit_structure` and `compose_unit_structure`."""

from __future__ import annotations

import functools
import importlib

import numpy as np
import pytest
import stim
from scipy.sparse import csr_matrix

from qec_atom.codes import steane
from qec_atom.experiment import build_memory_circuit
from qec_atom.experiment.noise_model import AtomicNoiseParams, inject_noise_atomic
from qec_atom.circuit_maps import (
    detector_rounds,
    position_rounds,
    strip_loss_instructions,
)
from qec_atom.unit_structure import compose_unit_structure
from qec_atom.unit_structure import UnitStructure, parse_unit_structure
from qec_atom.unit_structure._parse.boundary import boundary_units

from ..lossy_fixtures import lossy_circuit, unit_spec
from ..memory_params import memory_params, period_unit_spec

NOISE = AtomicNoiseParams(
    p_reset=1e-3, p_meas=1e-3, p_dep_single=1e-3, p_dep_two=1e-3, p_dep_idle=1e-4
)

#: name -> (tele_period, template rounds, expected (unit_rounds, imprint_span,
#: prologue_rounds, epilogue_rounds), round counts to compose). Every imprint span is
#: one: the detector after a teleportation round compares with the projection alone,
#: so a teleportation epilogue is one body-shaped unit plus the readout round.
CASES = {
    "flat": (None, 8, (1, 1, 2, 2), (4, 8, 12)),
    "period1": (1, 8, (1, 1, 2, 2), (4, 8, 12)),
    "period2": (2, 12, (2, 1, 2, 3), (6, 8, 12)),
    "period4": (4, 20, (4, 1, 4, 5), (12, 16, 20)),
}

COMPOSE_CASES = [(name, rounds) for name, case in CASES.items() for rounds in case[3]]


@functools.lru_cache(maxsize=None)
def noisy_circuit(rounds: int, tele_period: int | None) -> stim.Circuit:
    circuit = build_memory_circuit(steane(), memory_params("Z", rounds, tele_period=tele_period))
    return inject_noise_atomic(circuit, NOISE)


def parse_memory(rounds: int, tele_period: int | None) -> UnitStructure:
    unit_rounds, unit_offset = period_unit_spec(tele_period)
    return parse_unit_structure(
        noisy_circuit(rounds, tele_period),
        unit_rounds=unit_rounds,
        unit_offset=unit_offset,
    )


@functools.lru_cache(maxsize=None)
def parsed(name: str) -> UnitStructure:
    tele_period, rounds = CASES[name][0], CASES[name][1]
    return parse_memory(rounds, tele_period)


@functools.lru_cache(maxsize=None)
def direct_dem_matrices(
    rounds: int, tele_period: int | None
) -> tuple[csr_matrix, csr_matrix, np.ndarray]:
    """
    Build `(H, L, p)` from the circuit's own DEM, rows in `(round, detector id)`
    order: the reference implementation `compose_unit_structure` must match.
    """
    circuit = noisy_circuit(rounds, tele_period)
    dem = circuit.detector_error_model(decompose_errors=False, flatten_loops=True)
    coords = dem.get_detector_coordinates()
    order = sorted(range(dem.num_detectors), key=lambda d: (coords[d][2], d))
    row_of = {d: i for i, d in enumerate(order)}
    det_rows: list[int] = []
    det_cols: list[int] = []
    obs_rows: list[int] = []
    obs_cols: list[int] = []
    probs: list[float] = []
    for instruction in dem.flattened():
        if instruction.type != "error":
            continue
        column = len(probs)
        probs.append(instruction.args_copy()[0])
        for target in instruction.targets_copy():
            if target.is_relative_detector_id():
                det_rows.append(row_of[target.val])
                det_cols.append(column)
            elif target.is_logical_observable_id():
                obs_rows.append(target.val)
                obs_cols.append(column)
    shape_h = (dem.num_detectors, len(probs))
    shape_l = (dem.num_observables, len(probs))
    matrix_h = csr_matrix(
        (np.ones(len(det_rows), dtype=np.uint8), (det_rows, det_cols)),
        shape=shape_h,
        dtype=np.uint8,
    )
    matrix_l = csr_matrix(
        (np.ones(len(obs_rows), dtype=np.uint8), (obs_rows, obs_cols)),
        shape=shape_l,
        dtype=np.uint8,
    )
    return matrix_h, matrix_l, np.asarray(probs, dtype=np.float64)


def column_keys(
    matrix_h: csr_matrix, matrix_l: csr_matrix, probs: np.ndarray
) -> list[tuple[tuple[int, ...], tuple[int, ...], float]]:
    """
    Return the sorted `(detectors, observables, probability)` key of every column,
    which compares `(H, L, p)` independently of the column order.
    """
    csc_h = matrix_h.tocsc()
    csc_l = matrix_l.tocsc()
    csc_h.eliminate_zeros()
    csc_l.eliminate_zeros()
    keys = []
    for column in range(matrix_h.shape[1]):
        dets = tuple(
            sorted(
                int(row)
                for row in csc_h.indices[csc_h.indptr[column] : csc_h.indptr[column + 1]]
            )
        )
        obs = tuple(
            sorted(
                int(row)
                for row in csc_l.indices[csc_l.indptr[column] : csc_l.indptr[column + 1]]
            )
        )
        keys.append((dets, obs, round(float(probs[column]), 12)))
    return sorted(keys)


@pytest.mark.parametrize("name", list(CASES))
def test_parse_reports_the_measured_unit_structure(name: str) -> None:
    structure = parsed(name)
    expected = CASES[name][2]
    assert (
        structure.unit_rounds,
        structure.imprint_span,
        structure.prologue_rounds,
        structure.epilogue_rounds,
    ) == expected


@pytest.mark.parametrize("name", list(CASES))
def test_blocks_hold_one_imprint_per_span(name: str) -> None:
    structure = parsed(name)
    span = structure.imprint_span
    body_rows = structure.body.num_detectors
    assert len(structure.prologue.h_sub) == span
    assert len(structure.body.h_sub) == span
    assert structure.epilogue.h_sub == ()
    for imprint in structure.prologue.h_sub + structure.body.h_sub:
        assert imprint.shape[0] == body_rows


@pytest.mark.parametrize("name", list(CASES))
def test_block_shapes_agree_across_matrices(name: str) -> None:
    structure = parsed(name)
    for block in (structure.prologue, structure.body, structure.epilogue):
        mechanisms = block.num_mech
        assert block.h_diag.shape == (block.num_detectors, mechanisms)
        assert block.l_seg.shape == (structure.num_observables, mechanisms)
        assert block.p.shape == (mechanisms,)
        assert block.det_baseline.shape == (block.num_detectors,)
        assert block.det_coords.shape == (block.num_detectors, 4)
        for imprint in block.h_sub:
            assert imprint.shape[1] == mechanisms


@pytest.mark.parametrize("name", list(CASES))
def test_relative_rounds_stay_inside_their_block(name: str) -> None:
    structure = parsed(name)
    spans = {
        "prologue": (structure.prologue, structure.prologue_rounds),
        "body": (structure.body, structure.unit_rounds),
        "epilogue": (structure.epilogue, structure.epilogue_rounds),
    }
    for block, block_rounds in spans.values():
        relative = block.det_coords[:, 2]
        assert relative.min() == 0.0
        assert relative.max() < block_rounds


@pytest.mark.parametrize("name", list(CASES))
def test_baselines_are_all_false_for_a_noiseless_reference(name: str) -> None:
    structure = parsed(name)
    for block in (structure.prologue, structure.body, structure.epilogue):
        assert not block.det_baseline.any()
        assert not block.obs_baseline.any()


@pytest.mark.parametrize("name", list(CASES))
def test_every_body_unit_shares_the_first_units_baseline(name: str) -> None:
    structure = parsed(name)
    assert structure.body_baseline_periodic


@pytest.mark.parametrize(("name", "rounds"), COMPOSE_CASES)
def test_compose_reproduces_the_direct_dem(name: str, rounds: int) -> None:
    structure = parsed(name)
    matrix_h, matrix_l, probs = compose_unit_structure(structure, rounds)
    ref_h, ref_l, ref_p = direct_dem_matrices(rounds, CASES[name][0])
    assert matrix_h.shape == ref_h.shape
    assert matrix_l.shape == ref_l.shape
    assert probs.shape == ref_p.shape
    assert column_keys(matrix_h, matrix_l, probs) == column_keys(ref_h, ref_l, ref_p)


def test_compose_refuses_a_round_count_the_units_cannot_tile() -> None:
    structure = parsed("period2")
    with pytest.raises(ValueError, match="admissible"):
        compose_unit_structure(structure, 5)


def test_compose_refuses_a_round_count_below_the_prologue_and_epilogue() -> None:
    structure = parsed("period2")
    with pytest.raises(ValueError, match="admissible"):
        compose_unit_structure(structure, 2)


def test_parse_refuses_a_circuit_too_shallow_for_a_repeated_unit() -> None:
    with pytest.raises(ValueError, match="too shallow"):
        parse_memory(8, 4)


def test_parse_refuses_a_unit_length_that_is_not_the_circuits_period() -> None:
    with pytest.raises(ValueError, match="unit"):
        parse_unit_structure(noisy_circuit(12, 2), unit_rounds=3, unit_offset=1)


@pytest.mark.parametrize("unit_rounds", [0, -1])
def test_parse_refuses_a_non_positive_unit_length(unit_rounds: int) -> None:
    with pytest.raises(ValueError, match="unit_rounds"):
        parse_unit_structure(
            noisy_circuit(8, None), unit_rounds=unit_rounds, unit_offset=1
        )


def test_the_unit_offset_moves_the_cutoff_between_units() -> None:
    aligned = parse_unit_structure(noisy_circuit(12, 2), unit_rounds=2, unit_offset=1)
    shifted = parse_unit_structure(noisy_circuit(12, 2), unit_rounds=2, unit_offset=2)
    assert shifted.unit_rounds == 2
    assert shifted.prologue_rounds % 2 == 1
    assert shifted.prologue_rounds != aligned.prologue_rounds


@pytest.mark.parametrize("rounds", [12, 16])
def test_a_shifted_decomposition_still_composes_the_direct_dem(rounds: int) -> None:
    structure = parse_unit_structure(
        noisy_circuit(12, 2), unit_rounds=2, unit_offset=2
    )
    matrix_h, matrix_l, probs = compose_unit_structure(structure, rounds)
    ref_h, ref_l, ref_p = direct_dem_matrices(rounds, 2)
    assert column_keys(matrix_h, matrix_l, probs) == column_keys(ref_h, ref_l, ref_p)


def test_the_units_the_body_imprints_hold_body_unit_detectors() -> None:
    # The shifted cut puts the final readout, which has only basis-type detectors, in
    # the unit right after the last teleportation round; the body's imprints must land
    # on body-shaped epilogue units, not on that one.
    structure = parse_unit_structure(
        noisy_circuit(12, 2), unit_rounds=2, unit_offset=2
    )
    reached = structure.epilogue.det_coords[:, 2] < (
        structure.unit_rounds * structure.imprint_span
    )
    assert np.array_equal(
        structure.epilogue.det_coords[reached][:, [0, 1, 3]],
        np.tile(structure.body.det_coords[:, [0, 1, 3]], (structure.imprint_span, 1)),
    )


#: `(tele_period, rounds)` of Knill templates whose epilogue holds `unit_rounds` or
#: fewer check rounds before the readout, so the last body unit's imprints reach a
#: unit that does not hold a body unit's detectors.
SHORT_EPILOGUE = [(2, 7), (3, 10), (3, 11), (4, 13), (4, 14), (4, 15)]


@pytest.mark.parametrize(("tele_period", "rounds"), SHORT_EPILOGUE)
def test_parse_refuses_an_epilogue_too_short_for_the_body_imprints(
    tele_period: int, rounds: int
) -> None:
    with pytest.raises(ValueError, match="epilogue is too short"):
        parse_memory(rounds, tele_period)


@pytest.mark.parametrize(("tele_period", "rounds"), SHORT_EPILOGUE)
def test_a_template_one_unit_longer_composes_the_direct_dem(
    tele_period: int, rounds: int
) -> None:
    longer = rounds + tele_period
    matrix_h, matrix_l, probs = compose_unit_structure(
        parse_memory(longer, tele_period), longer
    )
    ref_h, ref_l, ref_p = direct_dem_matrices(longer, tele_period)
    assert column_keys(matrix_h, matrix_l, probs) == column_keys(ref_h, ref_l, ref_p)


@pytest.mark.parametrize(("tele_period", "rounds"), SHORT_EPILOGUE)
def test_compose_refuses_a_structure_whose_epilogue_is_too_short(
    monkeypatch: pytest.MonkeyPatch, tele_period: int, rounds: int
) -> None:
    # Size the blocks by the boundary walk alone, without the epilogue growth and
    # its refusal, to build the structure parse refuses.
    parse_module = importlib.import_module("qec_atom.unit_structure.parse")
    monkeypatch.setattr(
        parse_module,
        "unit_boundaries",
        lambda partition, loss_forms=(): boundary_units(partition.unit_forms),
    )
    structure = parse_memory(rounds, tele_period)
    with pytest.raises(ValueError, match="epilogue is too short"):
        compose_unit_structure(structure, rounds)


def independent_rounds(probabilities: list[float]) -> stim.Circuit:
    """
    One detector per round whose only mechanism is a flip of that round's fresh
    measurement, so no mechanism reaches past its own round.
    """
    circuit = stim.Circuit()
    for r, p in enumerate(probabilities, start=1):
        circuit.append("R", [0])
        circuit.append("X_ERROR", [0], p)
        circuit.append("M", [0])
        circuit.append("DETECTOR", [stim.target_rec(-1)], [0, 0, r, 1])
    return circuit


def test_parse_refuses_a_circuit_whose_last_unit_repeats_the_body() -> None:
    with pytest.raises(ValueError, match="no epilogue"):
        parse_unit_structure(
            independent_rounds([0.1] * 6), unit_rounds=1, unit_offset=1
        )


def test_parse_refuses_units_no_mechanism_reaches_past() -> None:
    with pytest.raises(ValueError, match="reaches past its owner unit"):
        parse_unit_structure(
            independent_rounds([0.1] * 6 + [0.2]), unit_rounds=1, unit_offset=1
        )


#: The `UnitStructure` fields of the Pauli layer: every field but `tiling`.
PAULI_FIELDS = (
    "unit_rounds",
    "imprint_span",
    "prologue_rounds",
    "epilogue_rounds",
    "num_observables",
    "body_baseline_periodic",
    "num_dem_mechanisms",
)
BLOCK_ARRAYS = ("p", "det_baseline", "obs_baseline", "det_coords", "dem_columns")


def assert_same_pauli_layer(left: UnitStructure, right: UnitStructure) -> None:
    for name in PAULI_FIELDS:
        assert getattr(left, name) == getattr(right, name), name
    for block in ("prologue", "body", "epilogue"):
        a, b = getattr(left, block), getattr(right, block)
        for name in BLOCK_ARRAYS:
            assert np.array_equal(getattr(a, name), getattr(b, name)), (block, name)
        assert (a.h_diag != b.h_diag).nnz == 0
        assert (a.l_seg != b.l_seg).nnz == 0
        assert len(a.h_sub) == len(b.h_sub)
        assert all((x != y).nnz == 0 for x, y in zip(a.h_sub, b.h_sub, strict=True))


@pytest.mark.parametrize(
    ("rounds", "tele_period", "gadget"), [(8, 1, "onebit"), (12, 2, "knill")]
)
def test_a_lossy_and_a_lossless_parse_of_one_template_agree_on_the_pauli_layer(
    rounds: int, tele_period: int | None, gadget: str
) -> None:
    """
    The loss form adds nothing to the Pauli sizing of a one-bit memory that teleports
    every round or of a Knill memory, whose boundary losses stop at their teleportation.
    """
    lossy = lossy_circuit(rounds, tele_period, gadget)
    lossy_structure = parse_unit_structure(lossy, **unit_spec(tele_period))
    lossless_structure = parse_unit_structure(
        strip_loss_instructions(lossy), **unit_spec(tele_period)
    )
    assert_same_pauli_layer(lossy_structure, lossless_structure)


@pytest.mark.parametrize("rounds", [12, 16])
def test_a_wider_lossy_prologue_composes_to_the_same_pauli_dem(rounds: int) -> None:
    """
    The lossy one-bit template has one more prologue unit than its Pauli layer
    needs. Its blocks still compose to the DEM the lossless parse composes to.
    """
    lossy = lossy_circuit(12, 2)
    lossy_structure = parse_unit_structure(lossy, **unit_spec(2))
    lossless_structure = parse_unit_structure(
        strip_loss_instructions(lossy), **unit_spec(2)
    )
    assert lossy_structure.prologue_rounds == lossless_structure.prologue_rounds + 2
    assert column_keys(
        *compose_unit_structure(lossy_structure, rounds)
    ) == column_keys(*compose_unit_structure(lossless_structure, rounds))


def test_the_structure_carries_the_tiling_of_the_circuit_as_given() -> None:
    lossy = lossy_circuit(12, 2)
    structure = parse_unit_structure(lossy, **unit_spec(2))
    names = {inst.name for inst in structure.tiling.body.circuit}
    assert {"I_ERROR", "II_ERROR"} <= names
    lossless = parse_unit_structure(strip_loss_instructions(lossy), **unit_spec(2))
    assert not ({"I_ERROR", "II_ERROR"} & {i.name for i in lossless.tiling.body.circuit})
    # The lossy prologue holds the first unit of the lossless body.
    assert (
        structure.tiling.template_body_units
        == lossless.tiling.template_body_units - 1
    )


def with_loss_in_one_body_round(circuit: stim.Circuit, round_: int) -> stim.Circuit:
    """Insert `I_ERROR(0.001) 0` after the first `TICK` of detector round `round_`."""
    flat = circuit.flattened()
    rounds = position_rounds(flat, detector_rounds(flat))
    out = stim.Circuit()
    inserted = False
    for position, inst in enumerate(flat):
        out.append(inst)
        if not inserted and rounds[position] == round_ and inst.name == "TICK":
            out.append("I_ERROR", [0], [0.001])
            inserted = True
    assert inserted
    return out


def test_body_units_that_differ_only_in_a_loss_instruction_are_refused() -> None:
    circuit = with_loss_in_one_body_round(noisy_circuit(8, None), 4)
    with pytest.raises(ValueError, match="copies"):
        parse_unit_structure(circuit, **unit_spec(None))


def test_parse_refuses_detectors_without_round_coordinates() -> None:
    circuit = stim.Circuit("""
        X_ERROR(0.1) 0
        M 0
        DETECTOR rec[-1]
    """)
    with pytest.raises(ValueError, match="coordinate"):
        parse_unit_structure(circuit, unit_rounds=1, unit_offset=1)


def test_parse_refuses_detectors_with_three_coordinates() -> None:
    circuit = stim.Circuit("""
        X_ERROR(0.1) 0
        M 0
        DETECTOR(0, 0, 1) rec[-1]
    """)
    with pytest.raises(ValueError, match="coordinate"):
        parse_unit_structure(circuit, unit_rounds=1, unit_offset=1)


def test_parse_refuses_a_non_circuit_argument() -> None:
    with pytest.raises(TypeError, match="stim.Circuit"):
        parse_unit_structure(
            "not a circuit",  # type: ignore[arg-type]
            unit_rounds=1,
            unit_offset=1,
        )
