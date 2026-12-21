"""
Tests of `FullShotContext`: the builder's context, its validation, the bootstrap of a
context from a circuit, and the JSON round trip.
"""

from __future__ import annotations

import dataclasses
import functools
from pathlib import Path

import numpy as np
import pytest
import stim

from qec_atom.circuit_maps import build_m2d_matrix
from qec_atom.codes import CSSCode, repetition_code, rotated_surface_code, steane
from qec_atom.experiment import (
    NO_CHECK,
    AtomicNoiseParams,
    FullShotContext,
    MemoryCircuitParams,
    QubitRole,
    build_full_shot_context,
    build_memory_circuit,
    inject_noise_atomic,
)

from ..lp_codes import SMALL_LP_CODES, small_lp_code
from ..memory_params import memory_params
from ..round_insertions import measured_flip

NOISE = AtomicNoiseParams(
    p_reset=1e-3, p_meas=1e-3, p_dep_single=1e-3, p_dep_two=1e-3, p_dep_idle=1e-4
)
CODES_DIR = Path(__file__).resolve().parents[3] / "data" / "codes"
#: The shipped gross code and small lifted-product codes with several base-matrix
#: blocks, a 1-by-2 base, and an interleaved schedule.
LP_CODES = ("gross_144_12_12", *SMALL_LP_CODES)


@functools.lru_cache(maxsize=None)
def code(name: str) -> CSSCode:
    builtin = {
        "steane": steane,
        "repetition": lambda: repetition_code(3),
        "surface": lambda: rotated_surface_code(3),
    }
    if name in builtin:
        return builtin[name]()
    if name in SMALL_LP_CODES:
        return small_lp_code(name)
    return CSSCode.load(CODES_DIR / f"{name}.npz")


@functools.lru_cache(maxsize=None)
def context(name: str, basis: str, rounds: int, tele_period: int | None) -> FullShotContext:
    return build_full_shot_context(code(name), memory_params(basis, rounds, tele_period), NOISE)


@pytest.mark.parametrize("name", ["steane", "repetition", "surface", *LP_CODES])
@pytest.mark.parametrize(("basis", "rounds", "tele_period"), [("Z", 4, None), ("X", 6, 2)])
def test_every_builder_code_gives_a_valid_context(
    name: str, basis: str, rounds: int, tele_period: int | None
) -> None:
    built = context(name, basis, rounds, tele_period)
    built.validate()
    assert len(built.detectors) == built.circuit.num_detectors
    assert len(built.qubit_roles) == built.circuit.num_qubits
    assert all(d.check != NO_CHECK for d in built.detectors)


def test_the_context_holds_the_noisy_circuit() -> None:
    params = memory_params("Z", 4, 2)
    built = build_full_shot_context(steane(), params, NOISE)
    assert built.circuit == inject_noise_atomic(build_memory_circuit(steane(), params), NOISE)
    assert built.params == params
    assert built.code is steane() or built.code.n == 7


@pytest.mark.parametrize(("tele_gadget", "instances"), [("onebit", 2), ("knill", 3)])
def test_the_qubit_roles_of_a_teleportation_memory_name_every_code_instance(
    tele_gadget: str, instances: int
) -> None:
    params = memory_params("Z", 6, 2, tele_gadget=tele_gadget)
    built = build_full_shot_context(steane(), params, NOISE)
    data = [role for role in built.qubit_roles if role.kind == "data"]
    assert sorted({role.code_index for role in data}) == list(range(instances))
    assert len(data) == instances * steane().n
    assert sum(role.kind == "x_ancilla" for role in built.qubit_roles) == steane().mx
    assert sum(role.kind == "z_ancilla" for role in built.qubit_roles) == steane().mz


@pytest.mark.parametrize("name", ["steane", "surface", "gross_144_12_12"])
@pytest.mark.parametrize("tele_gadget", ["onebit", "knill"])
def test_a_qubit_role_index_is_the_qubits_column_or_its_check(
    name: str, tele_gadget: str
) -> None:
    """
    The role index of a data qubit is its column of the code, and that of an ancilla is
    its check. Checked through coordinates (each instance is the code's layout shifted
    along x) and through each ancilla's two-qubit gate partners.
    """
    built = build_full_shot_context(
        code(name), memory_params("Z", 4, 2, tele_gadget=tele_gadget), NOISE
    )
    css = built.code
    layouts = {
        "data": css.qubit_coords,
        "x_ancilla": css.x_ancilla_coords,
        "z_ancilla": css.z_ancilla_coords,
    }
    coords = built.circuit.get_final_qubit_coordinates()
    shifts: dict[tuple[str, int], set[tuple[float, float]]] = {}
    for q, role in enumerate(built.qubit_roles):
        dx, dy = np.asarray(coords[q]) - layouts[role.kind][role.index]
        shifts.setdefault((role.kind, role.code_index), set()).add(
            (round(dx, 9), round(dy, 9))
        )
    assert all(len(group) == 1 for group in shifts.values())
    assert all(dy == 0 for group in shifts.values() for _, dy in group)

    partners: dict[int, set[int]] = {}
    for instruction in built.circuit.flattened():
        if instruction.name not in ("CX", "CZ"):
            continue
        targets = [t.value for t in instruction.targets_copy()]
        for a, b in zip(targets[::2], targets[1::2]):
            partners.setdefault(a, set()).add(b)
            partners.setdefault(b, set()).add(a)
    checks = {"x_ancilla": css.hx, "z_ancilla": css.hz}
    for q, role in enumerate(built.qubit_roles):
        if role.kind not in checks:
            continue
        columns = {
            built.qubit_roles[p].index
            for p in partners[q]
            if built.qubit_roles[p].kind == "data"
        }
        assert columns == set(np.flatnonzero(checks[role.kind][role.index]).tolist())


def test_detector_measurements_are_the_rows_of_the_measurement_to_detector_matrix() -> None:
    built = context("steane", "X", 6, 2)
    m2d = build_m2d_matrix(built.circuit).tocsr()
    for i, detector in enumerate(built.detectors):
        row = m2d.indices[m2d.indptr[i] : m2d.indptr[i + 1]]
        assert detector.meas == tuple(sorted(int(m) for m in row))


def test_from_circuit_on_a_builder_circuit_gives_the_builder_context() -> None:
    built = context("steane", "Z", 6, 2)
    rebuilt = FullShotContext.from_circuit(
        built.circuit,
        built.code,
        built.params,
        qubit_roles=built.qubit_roles,
        ancillas=built.ancillas,
        readouts=built.readouts,
    )
    assert rebuilt == built


def test_a_measured_flip_circuit_bootstraps_with_an_other_qubit() -> None:
    built = context("steane", "Z", 4, None)
    circuit = measured_flip(built.circuit)
    roles = (*built.qubit_roles, QubitRole(kind="other", index=0, code_index=-1))
    bootstrapped = FullShotContext.from_circuit(
        circuit, built.code, built.params, qubit_roles=roles
    )
    others = [d for d in bootstrapped.detectors if d.check == NO_CHECK]
    # One per detector batch, the final readout's included (its observables follow it).
    assert len(others) == built.params.num_rounds + 1
    assert all(d.check_type == "Z" for d in others)
    assert [r.kind for r in bootstrapped.qubit_roles].count("other") == 1
    assert bootstrapped.ancillas == () and bootstrapped.readouts == ()


def test_the_json_round_trip_restores_every_field(tmp_path: Path) -> None:
    built = context("steane", "X", 6, 2)
    built.to_json(tmp_path)
    assert {p.name for p in tmp_path.iterdir()} == {"context.json", "circuit.stim", "code.npz"}
    loaded = FullShotContext.from_json(tmp_path)
    for field in dataclasses.fields(FullShotContext):
        if field.name != "code":
            assert getattr(loaded, field.name) == getattr(built, field.name), field.name
    assert np.array_equal(loaded.code.hx, built.code.hx)
    assert np.array_equal(loaded.code.lz, built.code.lz)


def _broken(**changes: object) -> FullShotContext:
    return dataclasses.replace(context("steane", "Z", 4, None), **changes)


def test_validate_refuses_a_detector_count_other_than_the_circuits() -> None:
    built = context("steane", "Z", 4, None)
    with pytest.raises(ValueError, match="detectors"):
        _broken(detectors=built.detectors[:-1]).validate()


def test_validate_refuses_a_detector_in_another_order() -> None:
    built = context("steane", "Z", 4, None)
    swapped = (built.detectors[1], built.detectors[0], *built.detectors[2:])
    with pytest.raises(ValueError, match="detector 0"):
        _broken(detectors=swapped).validate()


def test_validate_refuses_a_detector_measurement_set_other_than_its_row() -> None:
    built = context("steane", "Z", 4, None)
    wrong = dataclasses.replace(built.detectors[5], meas=(0,))
    detectors = (*built.detectors[:5], wrong, *built.detectors[6:])
    with pytest.raises(ValueError, match="detector 5"):
        _broken(detectors=detectors).validate()


def test_validate_refuses_an_observable_other_than_its_row() -> None:
    with pytest.raises(ValueError, match="observable 0"):
        _broken(observables=((0, 1),)).validate()


def test_validate_refuses_detector_coordinates_other_than_x_y_round_type() -> None:
    built = context("steane", "Z", 4, None)
    text = str(built.circuit).replace("DETECTOR(", "DETECTOR(9, ", 1)
    with pytest.raises(ValueError, match="coordinates"):
        _broken(circuit=stim.Circuit(text)).validate()


def test_validate_refuses_a_round_count_other_than_the_detector_rounds() -> None:
    params = MemoryCircuitParams(memory_basis="Z", num_rounds=6)
    with pytest.raises(ValueError, match="num_rounds"):
        _broken(params=params).validate()


def test_validate_refuses_rounds_that_decrease_along_the_circuit() -> None:
    built = context("steane", "Z", 4, None)
    reversed_rounds = stim.Circuit(
        "M 0\nDETECTOR(0, 0, 2, 1) rec[-1]\nM 0\nDETECTOR(0, 0, 1, 1) rec[-1]"
    )
    with pytest.raises(ValueError, match="monotonically"):
        FullShotContext.from_circuit(
            reversed_rounds,
            built.code,
            MemoryCircuitParams(memory_basis="Z", num_rounds=1),
            qubit_roles=(QubitRole(kind="other", index=0, code_index=-1),),
        )


def test_validate_refuses_measurement_indices_out_of_range() -> None:
    built = context("steane", "Z", 4, None)
    far = dataclasses.replace(built.ancillas[0], meas=built.circuit.num_measurements)
    with pytest.raises(ValueError, match="out of range"):
        _broken(ancillas=(far, *built.ancillas[1:])).validate()


def test_validate_refuses_a_measurement_claimed_twice() -> None:
    built = context("steane", "Z", 4, None)
    twice = dataclasses.replace(built.ancillas[1], meas=built.ancillas[0].meas)
    with pytest.raises(ValueError, match="more than once"):
        _broken(ancillas=(built.ancillas[0], twice, *built.ancillas[2:])).validate()


def test_validate_refuses_qubit_roles_that_miss_a_qubit() -> None:
    built = context("steane", "Z", 4, None)
    with pytest.raises(ValueError, match="qubit_roles"):
        _broken(qubit_roles=built.qubit_roles[:-1]).validate()


def test_the_json_round_trip_keeps_every_digit_of_the_noise(tmp_path: Path) -> None:
    noise = AtomicNoiseParams(p_dep_single=0.0012345678912345, p_meas=1 / 3000)
    built = build_full_shot_context(steane(), memory_params("Z", 4, 2), noise)
    assert stim.Circuit(str(built.circuit)) != built.circuit
    built.to_json(tmp_path)
    assert FullShotContext.from_json(tmp_path).circuit == built.circuit


#: A tag holding every character stim escapes and the ones the line format uses.
_TAG = "a ] b) \\ c\n(0.5"


def _tagged(circuit: stim.Circuit) -> stim.Circuit:
    """Return the circuit with `_TAG` on every instruction and repeat block."""
    out = stim.Circuit()
    for inst in circuit:
        if isinstance(inst, stim.CircuitRepeatBlock):
            out.append(
                stim.CircuitRepeatBlock(
                    inst.repeat_count, _tagged(inst.body_copy()), tag=_TAG
                )
            )
        else:
            out.append(
                stim.CircuitInstruction(
                    inst.name, inst.targets_copy(), inst.gate_args_copy(), tag=_TAG
                )
            )
    return out


def test_the_json_round_trip_keeps_instruction_tags(tmp_path: Path) -> None:
    noise = AtomicNoiseParams(p_dep_single=0.0012345678912345, p_meas=1 / 3000)
    built = build_full_shot_context(steane(), memory_params("Z", 4, 2), noise)
    tagged = _tagged(built.circuit)
    assert tagged != built.circuit
    dataclasses.replace(built, circuit=tagged).to_json(tmp_path)
    assert FullShotContext.from_json(tmp_path).circuit == tagged


def test_the_json_round_trip_keeps_a_tagged_repeat_block(tmp_path: Path) -> None:
    built = context("steane", "Z", 4, None)
    block = stim.Circuit("X_ERROR(0.1234567891234567) 0\nTICK")
    tagged = built.circuit.copy()
    tagged.append(stim.CircuitRepeatBlock(2, _tagged(block), tag=_TAG))
    dataclasses.replace(built, circuit=tagged).to_json(tmp_path)
    loaded = FullShotContext.from_json(tmp_path).circuit
    assert loaded == tagged
    assert stim.Circuit(str(tagged)) != tagged
