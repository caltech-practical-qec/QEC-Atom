"""
Tests of the builder's `FullShotContext` tables against an independent circuit walk.
"""

from __future__ import annotations

import dataclasses
import pathlib

import pytest
import stim

from qec_atom.codes import CSSCode, repetition_code, rotated_surface_code, steane
from qec_atom.experiment import (
    AncillaInfo,
    AtomicNoiseParams,
    FullShotContext,
    MemoryCircuitParams,
    build_full_shot_context,
    build_memory_circuit,
)

from ..memory_params import memory_params


def _noiseless_context(code: CSSCode, params: MemoryCircuitParams) -> FullShotContext:
    """The builder's context with no noise injected."""
    return build_full_shot_context(code, params, AtomicNoiseParams())

CODES: dict[str, CSSCode] = {
    "repetition": repetition_code(3),
    "steane": steane(),
    "surface": rotated_surface_code(3),
}
ROUNDS = 4

_NAME_BASIS = {"M": "Z", "MZ": "Z", "MX": "X"}
_FLIP = {"X": "Z", "Z": "X"}


@dataclasses.dataclass(frozen=True)
class _MeasLayer:
    """
    One measurement instruction of a circuit, with its absolute measurement indices
    and the qubits an `H` rotated in the previous time step.
    """

    name: str
    qubits: tuple[int, ...]
    records: tuple[int, ...]
    rotated: frozenset[int]


def _qubits(inst: stim.CircuitInstruction) -> list[int]:
    return [t.value for t in inst.targets_copy() if t.is_qubit_target]


def _segments(circuit: stim.Circuit) -> list[list[stim.CircuitInstruction]]:
    """
    Split the flattened circuit into time steps.
    """
    out: list[list[stim.CircuitInstruction]] = []
    current: list[stim.CircuitInstruction] = []
    for inst in circuit.flattened():
        if inst.name == "TICK":
            out.append(current)
            current = []
        else:
            current.append(inst)
    out.append(current)
    return out


def _measurement_layers(circuit: stim.Circuit) -> list[_MeasLayer]:
    """
    Walk the circuit and return every measurement instruction as a `_MeasLayer`.
    """
    layers: list[_MeasLayer] = []
    record = 0
    previous_h: frozenset[int] = frozenset()
    for segment in _segments(circuit):
        h_here: set[int] = set()
        for inst in segment:
            if inst.name == "H":
                h_here.update(_qubits(inst))
                continue
            if not stim.gate_data(inst.name).produces_measurements:
                continue
            qubits = _qubits(inst)
            layers.append(
                _MeasLayer(
                    name=inst.name,
                    qubits=tuple(qubits),
                    records=tuple(range(record, record + len(qubits))),
                    rotated=previous_h,
                )
            )
            record += len(qubits)
        previous_h = frozenset(h_here)
    return layers


def _roles(
    code: CSSCode, tele_period: int | None, tele_gadget: str
) -> dict[int, tuple[str, int, int]]:
    """
    Map each qubit to `(kind, index, code instance)`, the instance -1 for an ancilla.
    """
    n_blocks = 1 if tele_period is None else 2 if tele_gadget == "onebit" else 3
    roles: dict[int, tuple[str, int, int]] = {}
    for block in range(n_blocks):
        for i in range(code.n):
            roles[block * code.n + i] = ("data", i, block)
    base = n_blocks * code.n
    for j in range(code.mx):
        roles[base + j] = ("x_check", j, -1)
    for j in range(code.mz):
        roles[base + code.mx + j] = ("z_check", j, -1)
    return roles


def _split_into_blocks(
    layer: _MeasLayer, roles: dict[int, tuple[str, int, int]]
) -> list[tuple[int, list[tuple[int, int]]]]:
    """
    Group a layer's `(qubit, measurement index)` pairs by code instance.
    """
    groups: dict[int, list[tuple[int, int]]] = {}
    for qubit, record in zip(layer.qubits, layer.records):
        groups.setdefault(roles[qubit][2], []).append((qubit, record))
    return list(groups.items())


def _params() -> list[tuple[str, str, int | None, str, str]]:
    return [
        (name, basis, tele_period, tele_gadget, native_basis)
        for name in sorted(CODES)
        for basis in ("X", "Z")
        for tele_period in (None, 2)
        for tele_gadget in (("onebit",) if tele_period is None else ("onebit", "knill"))
        for native_basis in ("both", "Z", "X")
    ]


PARAMS = _params()
IDS = [f"{n}-{b}-tele{k}-{g}-comp{c}" for n, b, k, g, c in PARAMS]


@pytest.fixture(params=PARAMS, ids=IDS)
def case(request):
    name, basis, tele_period, tele_gadget, native_basis = request.param
    code = CODES[name]
    records = _noiseless_context(
        code,
        memory_params(basis,
        ROUNDS,
        tele_period,
        native_basis=native_basis,
        tele_gadget=tele_gadget)
    )
    return code, basis, tele_period, tele_gadget, records


@pytest.mark.parametrize(
    ("name", "basis", "tele_period", "tele_gadget", "native_basis"), PARAMS, ids=IDS
)
def test_the_circuit_is_the_one_build_memory_circuit_returns(
    name: str, basis: str, tele_period: int | None, tele_gadget: str, native_basis: str
) -> None:
    params = memory_params(
        basis, ROUNDS, tele_period, native_basis=native_basis, tele_gadget=tele_gadget
    )
    records = _noiseless_context(CODES[name], params)
    assert records.params == params
    assert str(records.circuit) == str(build_memory_circuit(CODES[name], params))
    assert records.circuit.num_detectors == len(records.detectors)


def test_detectors_match_the_emitted_coordinates(case) -> None:
    _, _, _, _, records = case
    seen: dict[tuple[int, str], int] = {}
    expected: list[tuple[int, str, int]] = []
    for inst in records.circuit.flattened():
        if inst.name != "DETECTOR":
            continue
        args = inst.gate_args_copy()
        round_index = int(args[-2])
        check_type = "X" if args[-1] == 0.0 else "Z"
        key = (round_index, check_type)
        check = seen.get(key, 0)
        seen[key] = check + 1
        expected.append((round_index, check_type, check))
    assert [(d.round, d.check_type, d.check) for d in records.detectors] == expected


def test_ancillas_match_a_measurement_walk(case) -> None:
    code, _, tele_period, tele_gadget, records = case
    roles = _roles(code, tele_period, tele_gadget)
    occurrence: dict[int, int] = {}
    expected: list[AncillaInfo] = []
    for layer in _measurement_layers(records.circuit):
        for qubit, record in zip(layer.qubits, layer.records):
            kind, index, _ = roles[qubit]
            if kind == "data":
                continue
            check_type = "X" if kind == "x_check" else "Z"
            count = occurrence.get(qubit, 0)
            occurrence[qubit] = count + 1
            expected.append(
                AncillaInfo(
                    meas=record,
                    round=1 + count,
                    check_type=check_type,
                    check=index,
                )
            )
    assert list(records.ancillas) == expected


def test_readouts_cover_whole_code_instances_in_the_basis_the_gates_realize(case) -> None:
    """
    Each readout covers one whole code instance, in the basis its gates realize.
    """
    code, _, tele_period, tele_gadget, records = case
    roles = _roles(code, tele_period, tele_gadget)
    expected: list[tuple[tuple[int, ...], tuple[int, ...], str]] = []
    for layer in _measurement_layers(records.circuit):
        if {roles[q][0] for q in layer.qubits} != {"data"}:
            continue
        for _, pairs in _split_into_blocks(layer, roles):
            assert len(pairs) == code.n
            group = {qubit for qubit, _ in pairs}
            rotated = group <= layer.rotated
            assert rotated or not group & layer.rotated, (
                "a readout group must be rotated as a whole or not at all"
            )
            name_basis = _NAME_BASIS[layer.name]
            expected.append(
                (
                    tuple(qubit for qubit, _ in pairs),
                    tuple(record for _, record in pairs),
                    _FLIP[name_basis] if rotated else name_basis,
                )
            )
    assert [(s.qubits, s.meas, s.basis) for s in records.readouts] == expected


def test_readout_roles_follow_the_teleportation_rounds(case) -> None:
    """
    The live code's teleportation readout is `"teleport"`, spare 1's `"partner"`. The
    Knill gadget reads them in Z and X; the one-bit gadget reads the live code alone, in
    Z.
    """
    _, basis, tele_period, tele_gadget, records = case
    per_round = {
        "onebit": [("teleport", "Z")],
        "knill": [("teleport", "Z"), ("partner", "X")],
    }[tele_gadget]
    readouts = records.readouts
    n_tele = (
        0
        if tele_period is None
        else sum(1 for r in range(1, ROUNDS + 1) if r % tele_period == 0)
    )
    assert len(readouts) == len(per_round) * n_tele + 1
    assert readouts[-1].role == "final"
    assert readouts[-1].basis == basis
    assert readouts[-1].round == ROUNDS + 1
    for index, readout in enumerate(readouts[:-1]):
        assert (readout.role, readout.basis) == per_round[index % len(per_round)]


def test_observables_match_the_emitted_meas_sets(case) -> None:
    _, _, _, _, records = case
    circuit = records.circuit
    seen = 0
    found: dict[int, frozenset[int]] = {}
    for inst in circuit.flattened():
        if stim.gate_data(inst.name).produces_measurements:
            seen += len(_qubits(inst))
            continue
        if inst.name != "OBSERVABLE_INCLUDE":
            continue
        index = int(inst.gate_args_copy()[0])
        found[index] = frozenset(
            seen + target.value
            for target in inst.targets_copy()
            if target.is_measurement_record_target
        )
    assert list(records.observables) == [
        tuple(sorted(found[i])) for i in range(circuit.num_observables)
    ]


#: The shipped gross code, serial like every shipped code.
GROSS = (
    pathlib.Path(__file__).resolve().parents[3] / "data" / "codes" / "gross_144_12_12.npz"
)


@pytest.mark.parametrize("name", ["steane", "gross"])
def test_a_serial_round_measures_every_x_check_before_any_z_check(name: str) -> None:
    """
    Pins the half-round order the teleportation gadgets are oriented for; a Z-first
    order needs both gadgets re-oriented (X and Z exchanged).
    """
    code = CSSCode.load(GROSS) if name == "gross" else CODES[name]
    assert not code.interleaved
    records = _noiseless_context(code, memory_params("Z", 3))
    for r in (1, 2, 3):
        meas = {
            check_type: [
                a.meas
                for a in records.ancillas
                if a.round == r and a.check_type == check_type
            ]
            for check_type in ("X", "Z")
        }
        assert max(meas["X"]) < min(meas["Z"]), (
            f"round {r} of a serial {name} memory measures a Z check before an X check; "
            "the teleportation gadgets are oriented for X checks first (see 'Gadget "
            "orientation' in src/qec_atom/experiment/README.md)"
        )
