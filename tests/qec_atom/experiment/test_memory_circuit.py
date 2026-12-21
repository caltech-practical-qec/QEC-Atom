"""
Tests of `build_memory_circuit`: layout, time steps, teleportation rounds, final data
readout.
"""

from __future__ import annotations

import numpy as np
import pytest
import stim

from qec_atom.codes import CSSCode, repetition_code, rotated_surface_code, steane
from qec_atom.experiment.memory_circuit import build_memory_circuit
from qec_atom.circuit_maps import (
    build_m2d_matrix,
    build_obs_supp_matrix,
)
from ..memory_params import memory_params

CODES: dict[str, CSSCode] = {
    "repetition": repetition_code(3),
    "steane": steane(),
    "surface": rotated_surface_code(3),
}
ROUNDS = 5
NATIVE_BASES = ["both", "Z", "X"]
TELE_GADGETS = ["onebit", "knill"]
#: `(tele_period, tele_gadget)`: the standard memory once, each teleportation memory
#: per gadget.
TELE_CASES = [(None, "onebit")] + [(p, g) for p in (1, 2, 3) for g in TELE_GADGETS]


def _gate_instructions(circuit: stim.Circuit) -> list[stim.CircuitInstruction]:
    return [
        inst
        for inst in circuit
        if isinstance(inst, stim.CircuitInstruction)
        and inst.name not in ("TICK", "QUBIT_COORDS", "DETECTOR", "OBSERVABLE_INCLUDE")
    ]


def _touched(inst: stim.CircuitInstruction) -> set[int]:
    return {t.value for t in inst.targets_copy() if t.is_qubit_target}


def _n_codes(tele_period: int | None, tele_gadget: str) -> int:
    if tele_period is None:
        return 1
    return 2 if tele_gadget == "onebit" else 3


def _n_tele(rounds: int, tele_period: int | None) -> int:
    if tele_period is None:
        return 0
    return sum(1 for r in range(1, rounds + 1) if r % tele_period == 0)


def _insert_before_final_readout(
    circuit: stim.Circuit, name: str, targets: list[int]
) -> stim.Circuit:
    """
    Return a copy of `circuit` with the channel `name(1.0)` just before the last
    top-level measurement instruction.
    """
    positions = [
        pos
        for pos, inst in enumerate(circuit)
        if isinstance(inst, stim.CircuitInstruction)
        and stim.gate_data(inst.name).produces_measurements
    ]
    out = stim.Circuit()
    for pos, inst in enumerate(circuit):
        if pos == positions[-1]:
            out.append(name, targets, [1.0])
        out.append(inst)
    return out


@pytest.mark.parametrize("native_basis", NATIVE_BASES)
@pytest.mark.parametrize(("tele_period", "tele_gadget"), TELE_CASES)
@pytest.mark.parametrize("basis", ["X", "Z"])
@pytest.mark.parametrize("name", sorted(CODES))
def test_counts_and_determinism(
    name: str, basis: str, tele_period: int | None, tele_gadget: str, native_basis: str
) -> None:
    """
    Qubit, detector, observable and measurement counts match the layout, and the
    noiseless circuit has no detection events or logical flips.
    """
    code = CODES[name]
    circuit = build_memory_circuit(code, memory_params(basis, ROUNDS, tele_period, native_basis=native_basis, tele_gadget=tele_gadget))  # type: ignore[arg-type]
    n_blocks = _n_codes(tele_period, tele_gadget)
    m_basis = code.mz if basis == "Z" else code.mx
    n_tele = _n_tele(ROUNDS, tele_period)
    assert circuit.num_qubits == n_blocks * code.n + code.mx + code.mz
    assert circuit.num_detectors == 2 * m_basis + (ROUNDS - 1) * (code.mx + code.mz)
    assert circuit.num_observables == code.k
    assert circuit.num_measurements == (
        ROUNDS * (code.mx + code.mz) + (n_blocks - 1) * code.n * n_tele + code.n
    )
    circuit.detector_error_model()
    det, obs = circuit.compile_detector_sampler(seed=1).sample(32, separate_observables=True)
    assert not det.any()
    assert not obs.any()


@pytest.mark.parametrize("native_basis", NATIVE_BASES)
@pytest.mark.parametrize(("tele_period", "tele_gadget"), TELE_CASES)
@pytest.mark.parametrize("basis", ["X", "Z"])
@pytest.mark.parametrize("name", sorted(CODES))
def test_observable_tracks_logical_flip_on_initial_instance(
    name: str, basis: str, tele_period: int | None, tele_gadget: str, native_basis: str
) -> None:
    """
    A probability-1 Pauli on the live code before the first CX layer flips observable 0
    if and only if the qubit is in its logical operator.
    """
    code = CODES[name]
    circuit = build_memory_circuit(code, memory_params(basis, ROUNDS, tele_period, native_basis=native_basis, tele_gadget=tele_gadget))  # type: ignore[arg-type]
    support = code.lz_support(0) if basis == "Z" else code.lx_support(0)
    flip = "X_ERROR" if basis == "Z" else "Z_ERROR"
    off_support = [q for q in range(code.n) if q not in support]
    cases = [(support[0], True)] + ([(off_support[0], False)] if off_support else [])
    for qubit, expected in cases:
        flipped = stim.Circuit()
        inserted = False
        for inst in circuit:
            if (
                not inserted
                and isinstance(inst, stim.CircuitInstruction)
                and inst.name == "CX"
            ):
                flipped.append(flip, [qubit], [1.0])
                inserted = True
            flipped.append(inst)
        _, obs = flipped.compile_detector_sampler(seed=2).sample(16, separate_observables=True)
        assert bool(obs.all()) is expected and bool(obs.any()) is expected


@pytest.mark.parametrize("tele_gadget", TELE_GADGETS)
def test_tele_period_one_teleports_on_every_round(tele_gadget: str) -> None:
    """
    Every round resets each spare code and reads out one code instance per spare (the
    live code, and spare 1 in the Knill gadget); the final data readout adds one.
    """
    code = steane()
    rounds = 3
    circuit = build_memory_circuit(code, memory_params("Z", rounds, tele_period=1, tele_gadget=tele_gadget))  # type: ignore[arg-type]
    n_spares = _n_codes(1, tele_gadget) - 1
    data = set(range((n_spares + 1) * code.n))
    resets = [inst for inst in _gate_instructions(circuit) if inst.name in ("R", "RX")]
    data_resets = sum(len(_touched(inst) & data) for inst in resets)
    assert data_resets == code.n * (1 + n_spares * rounds)
    measures = [inst for inst in _gate_instructions(circuit) if inst.name in ("M", "MX")]
    blocks_measured = sum(len(_touched(inst) & data) // code.n for inst in measures)
    assert blocks_measured == n_spares * rounds + 1


@pytest.mark.parametrize("tele_period, tele_gadget", TELE_CASES)
@pytest.mark.parametrize("basis", ["X", "Z"])
def test_round_one_has_only_memory_basis_detectors(
    basis: str, tele_period: int | None, tele_gadget: str
) -> None:
    params = memory_params(basis, rounds=3, tele_period=tele_period, tele_gadget=tele_gadget)
    circuit = build_memory_circuit(steane(), params)
    first_round = {c[3] for c in circuit.get_detector_coordinates().values() if c[2] == 1.0}
    assert first_round == {0.0 if basis == "X" else 1.0}


@pytest.mark.parametrize("tele_gadget", TELE_GADGETS)
def test_spare_codes_receive_no_gates_before_the_first_teleportation_round(
    tele_gadget: str,
) -> None:
    """
    The spare codes receive no gate before the first teleportation round resets them.
    """
    code = steane()
    circuit = build_memory_circuit(code, memory_params("Z", rounds=3, tele_period=3, tele_gadget=tele_gadget))  # type: ignore[arg-type]
    n_codes = _n_codes(3, tele_gadget)
    spare = set(range(code.n, n_codes * code.n))
    ancz = set(range(n_codes * code.n + code.mx, n_codes * code.n + code.mx + code.mz))
    gates = _gate_instructions(circuit)
    first = next(i for i, inst in enumerate(gates) if _touched(inst) & spare)
    assert gates[first].name in ("R", "RX")
    z_rounds_before = sum(
        1 for inst in gates[:first] if inst.name == "M" and _touched(inst) <= ancz
    )
    assert z_rounds_before == 2


@pytest.mark.parametrize("native_basis", NATIVE_BASES)
@pytest.mark.parametrize("rounds", [2, 3, 4, 5, 6])
def test_final_readout_is_on_instance_zero(rounds: int, native_basis: str) -> None:
    """
    The final data readout measures code instance 0, the live code.
    """
    code = steane()
    circuit = build_memory_circuit(code, memory_params("Z", rounds, tele_period=2, native_basis=native_basis))  # type: ignore[arg-type]
    last_meas = [inst for inst in _gate_instructions(circuit) if inst.name in ("M", "MX")][-1]
    assert last_meas.name == ("MX" if native_basis == "X" else "M")
    assert _touched(last_meas) == set(range(code.n))


@pytest.mark.parametrize(
    ("tele_gadget", "tele_readouts", "target"),
    [
        ("onebit", [("M", 0)], 1),
        ("knill", [("M", 0), ("MX", 1)], 2),
    ],
)
@pytest.mark.parametrize("tele_period", [1, 2, 3])
def test_each_teleportation_round_swaps_the_teleported_code_back_to_instance_zero(
    tele_period: int,
    tele_gadget: str,
    tele_readouts: list[tuple[str, int]],
    target: int,
) -> None:
    """
    Each teleportation round relabels its target code (spare 1 for one-bit, spare 2
    for Knill) as instance 0 right after its teleportation readouts.
    """
    code = steane()
    rounds = 6
    circuit = build_memory_circuit(
        code, memory_params("Z", rounds, tele_period, native_basis="both", tele_gadget=tele_gadget)  # type: ignore[arg-type]
    )
    gates = _gate_instructions(circuit)
    swaps = [i for i, inst in enumerate(gates) if inst.name == "SWAP"]
    assert len(swaps) == _n_tele(rounds, tele_period)
    for i in swaps:
        targets = [t.value for t in gates[i].targets_copy()]
        pairs = set(zip(targets[::2], targets[1::2]))
        assert pairs == {(q, target * code.n + q) for q in range(code.n)}
        readouts = gates[i - len(tele_readouts) : i]
        assert [g.name for g in readouts] == [name for name, _ in tele_readouts]
        for gate, (_, instance) in zip(readouts, tele_readouts):
            assert _touched(gate) == set(range(instance * code.n, (instance + 1) * code.n))


@pytest.mark.parametrize(
    ("tele_gadget", "spare_resets"),
    [("onebit", ("RX",)), ("knill", ("R", "RX"))],
)
@pytest.mark.parametrize("tele_period", [1, 2])
def test_spare_codes_are_prepared_in_fixed_roles(
    tele_period: int, tele_gadget: str, spare_resets: tuple[str, ...]
) -> None:
    """
    The one-bit gadget always resets its one spare in X; the Knill gadget always
    resets spare 1 in Z and spare 2 in X.
    """
    code = steane()
    circuit = build_memory_circuit(
        code, memory_params("Z", 6, tele_period, native_basis="both", tele_gadget=tele_gadget)  # type: ignore[arg-type]
    )
    resets = [inst for inst in _gate_instructions(circuit) if inst.name in ("R", "RX")]
    for spare, name in enumerate(spare_resets, start=1):
        block = set(range(spare * code.n, (spare + 1) * code.n))
        assert all(inst.name == name for inst in resets if _touched(inst) & block)
        assert any(_touched(inst) & block for inst in resets)


@pytest.mark.parametrize("tele_gadget", TELE_GADGETS)
def test_qubits_are_reset_only_when_needed(tele_gadget: str) -> None:
    code = steane()
    rounds = 4
    circuit = build_memory_circuit(code, memory_params("Z", rounds, tele_period=2, tele_gadget=tele_gadget))  # type: ignore[arg-type]
    n_tele = _n_tele(rounds, 2)
    n_codes = _n_codes(2, tele_gadget)
    resets = [inst for inst in _gate_instructions(circuit) if inst.name in ("R", "RX")]
    data_resets = sum(len(_touched(inst) & set(range(n_codes * code.n))) for inst in resets)
    assert data_resets == code.n * (1 + (n_codes - 1) * n_tele)
    ancilla = set(range(n_codes * code.n, n_codes * code.n + code.mx + code.mz))
    ancilla_resets = sum(len(_touched(inst) & ancilla) for inst in resets)
    assert ancilla_resets == rounds * (code.mx + code.mz)
    measures = [inst for inst in _gate_instructions(circuit) if inst.name in ("M", "MX")]
    assert not any(inst.name in ("MR", "MRX") for inst in measures)


def _time_steps(circuit: stim.Circuit) -> list[list[stim.CircuitInstruction]]:
    """
    Split the circuit into time steps, keeping gates only.
    """
    steps: list[list[stim.CircuitInstruction]] = [[]]
    for inst in circuit:
        assert isinstance(inst, stim.CircuitInstruction)
        if inst.name == "TICK":
            steps.append([])
        elif inst.name not in ("QUBIT_COORDS", "DETECTOR", "OBSERVABLE_INCLUDE"):
            steps[-1].append(inst)
    return steps


@pytest.mark.parametrize("tele_period", [None, 1, 2, 3])
@pytest.mark.parametrize("basis", ["X", "Z"])
@pytest.mark.parametrize("name", sorted(CODES))
def test_measurement_layers_begin_a_time_step_and_measured_qubits_rest(
    name: str, basis: str, tele_period: int | None
) -> None:
    circuit = build_memory_circuit(CODES[name], memory_params(basis, ROUNDS, tele_period))
    for step in _time_steps(circuit):
        measured: set[int] = set()
        for inst in step:
            if inst.name == "SWAP":
                values = [t.value for t in inst.targets_copy()]
                partner = dict(zip(values[::2], values[1::2]))
                partner |= {b: a for a, b in partner.items()}
                measured = {partner.get(q, q) for q in measured}
            elif stim.gate_data(inst.name).produces_measurements:
                assert step.index(inst) == 0 or measured, inst
                measured |= _touched(inst)
            elif measured:
                assert stim.gate_data(inst.name).is_reset, inst
                assert not (_touched(inst) & measured), inst


@pytest.mark.parametrize("tele_period", [None, 1, 2, 3])
@pytest.mark.parametrize("basis", ["X", "Z"])
@pytest.mark.parametrize("name", sorted(CODES))
def test_no_time_step_is_empty(name: str, basis: str, tele_period: int | None) -> None:
    circuit = build_memory_circuit(CODES[name], memory_params(basis, ROUNDS, tele_period))
    assert all(step for step in _time_steps(circuit))


def _round_count(schedule: tuple[tuple[tuple[int, int], ...], ...]) -> int:
    """
    Return the number of slots of a CNOT schedule.
    """
    return max((slot for entries in schedule for slot, _ in entries), default=-1) + 1


@pytest.mark.parametrize("native_basis", NATIVE_BASES)
@pytest.mark.parametrize("name", ["steane", "surface"])
def test_tick_count_follows_the_deferred_layout(name: str, native_basis: str) -> None:
    """
    The `TICK` count is the schedule's slots plus two per round, plus two `H` time
    steps per round in a non-native basis.
    """
    code = CODES[name]
    rounds = 3
    circuit = build_memory_circuit(code, memory_params("Z", rounds, native_basis=native_basis))  # type: ignore[arg-type]
    if code.interleaved:
        expected = rounds * (_round_count(code.x_schedule) + 2)
    else:
        expected = 1 + rounds * (_round_count(code.x_schedule) + _round_count(code.z_schedule) + 2)
    if native_basis != "both":
        expected += 2 * rounds
    if native_basis == "X":
        expected += 1 + (0 if code.interleaved else 1)
    assert circuit.num_ticks == expected


def test_round_boundaries_share_a_time_step_between_ancilla_types() -> None:
    code = steane()
    circuit = build_memory_circuit(code, memory_params("Z", rounds=3, native_basis="both"))
    ancx = set(range(code.n, code.n + code.mx))
    ancz = set(range(code.n + code.mx, code.n + code.mx + code.mz))
    shapes = set()
    for step in _time_steps(circuit):
        by_name = {inst.name: _touched(inst) for inst in step}
        if {"MX", "R"} <= set(by_name) and by_name["MX"] == ancx and by_name["R"] == ancz:
            shapes.add("x-readout-with-z-reset")
        if {"M", "RX"} <= set(by_name) and by_name["M"] == ancz and by_name["RX"] == ancx:
            shapes.add("z-readout-with-x-reset")
    assert shapes == {"x-readout-with-z-reset", "z-readout-with-x-reset"}


@pytest.mark.parametrize("native_basis", NATIVE_BASES)
def test_ancillas_idle_only_before_their_first_reset(native_basis: str) -> None:
    from qec_atom.experiment.noise_model import AtomicNoiseParams, inject_noise_atomic

    code = steane()
    circuit = build_memory_circuit(code, memory_params("Z", rounds=3, native_basis=native_basis))  # type: ignore[arg-type]
    noisy = inject_noise_atomic(circuit, AtomicNoiseParams(p_dep_idle=0.01))
    ancilla = set(range(code.n, code.n + code.mx + code.mz))
    ancz = set(range(code.n + code.mx, code.n + code.mx + code.mz))
    reset_seen = False
    for inst in noisy:
        if stim.gate_data(inst.name).is_reset and _touched(inst) & ancz:
            reset_seen = True
        if reset_seen and inst.name == "DEPOLARIZE1":
            assert not (_touched(inst) & ancilla), inst


def test_detector_coordinates_follow_convention() -> None:
    code = rotated_surface_code(3)
    circuit = build_memory_circuit(code, memory_params("Z", rounds=3, tele_period=2))
    coords = circuit.get_detector_coordinates()
    assert len(coords) == circuit.num_detectors
    types = {c[3] for c in coords.values()}
    assert types == {0.0, 1.0}
    rounds_seen = {c[2] for c in coords.values()}
    assert rounds_seen == {1.0, 2.0, 3.0, 4.0}
    positions = {(c[0], c[1]) for c in coords.values() if c[3] == 1.0}
    assert positions == {tuple(map(float, xy)) for xy in code.z_ancilla_coords}


@pytest.mark.parametrize("tele_period", [None, 1, 2])
@pytest.mark.parametrize("basis", ["X", "Z"])
def test_detectors_and_observables_share_the_final_readout(
    basis: str, tele_period: int | None
) -> None:
    code = steane()
    circuit = build_memory_circuit(code, memory_params(basis, rounds=3, tele_period=tele_period))
    final = circuit.num_measurements - code.n
    m2d = build_m2d_matrix(circuit)
    obs_supp = build_obs_supp_matrix(circuit)
    supports = code.lz_supports if basis == "Z" else code.lx_supports
    assert m2d[:, final:].nnz > 0
    assert obs_supp[:, final:].nnz == sum(len(s) for s in supports)


@pytest.mark.parametrize("tele_period", [None, 1, 2, 3])
@pytest.mark.parametrize("basis", ["X", "Z"])
def test_the_final_readout_is_the_last_top_level_measurement(
    basis: str, tele_period: int | None
) -> None:
    code = steane()
    circuit = build_memory_circuit(code, memory_params(basis, rounds=3, tele_period=tele_period))
    meas = [
        inst
        for inst in circuit
        if isinstance(inst, stim.CircuitInstruction)
        and stim.gate_data(inst.name).produces_measurements
    ]
    assert len(_touched(meas[-1])) == code.n


@pytest.mark.parametrize("native_basis", NATIVE_BASES)
@pytest.mark.parametrize("basis", ["X", "Z"])
def test_a_pauli_before_the_final_readout_fires_only_the_last_detectors(
    basis: str, native_basis: str
) -> None:
    """
    A Pauli just before the final data readout flips only readout-round detectors, one
    per check containing the qubit, and the observable if and only if the qubit is in
    the logical operator.
    """
    code = steane()
    rounds = 2
    circuit = build_memory_circuit(code, memory_params(basis, rounds=rounds, native_basis=native_basis))  # type: ignore[arg-type]
    coords = circuit.get_detector_coordinates()
    supports = code.z_supports if basis == "Z" else code.x_supports
    logical = list(code.lz_support(0) if basis == "Z" else code.lx_support(0))
    readout = [inst for inst in _gate_instructions(circuit) if inst.name in ("M", "MX")][-1]
    flip = "X_ERROR" if readout.name == "M" else "Z_ERROR"
    outside = next(q for q in range(code.n) if q not in logical)
    for qubit in (logical[0], outside):
        flipped = _insert_before_final_readout(circuit, flip, [qubit])
        det, obs = flipped.compile_detector_sampler(seed=4).sample(
            4, separate_observables=True
        )
        fired = np.nonzero(det[0])[0]
        assert {coords[int(d)][2] for d in fired} == {float(rounds + 1)}
        assert len(fired) == sum(1 for s in supports if qubit in s)
        assert bool(obs[0, 0]) is (qubit in logical)


def test_refuses_bad_arguments() -> None:
    code = steane()
    with pytest.raises(ValueError):
        build_memory_circuit(code, memory_params("Z", rounds=0))
    with pytest.raises(ValueError):
        build_memory_circuit(code, memory_params("Z", rounds=2, tele_period=0))
    with pytest.raises(ValueError):
        build_memory_circuit(code, memory_params("Y", rounds=2))  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        build_memory_circuit(code, memory_params("Z", rounds=2, native_basis="Y"))  # type: ignore[arg-type]


@pytest.mark.parametrize(("rounds", "tele_period"), [(4, 5), (4, 6), (1, 2)])
def test_refuses_tele_period_that_never_fires(rounds: int, tele_period: int) -> None:
    """
    A `tele_period` larger than `rounds` (no teleportation round) raises.
    """
    with pytest.raises(ValueError, match="circuit_type='standard'"):
        build_memory_circuit(steane(), memory_params("Z", rounds=rounds, tele_period=tele_period))


def test_accepts_tele_period_that_fires_exactly_once() -> None:
    """
    `tele_period == rounds` (only the last round teleports) is accepted.
    """
    circuit = build_memory_circuit(steane(), memory_params("Z", rounds=4, tele_period=4))
    # The one-bit gadget: the live code and spare 1, then the X and the Z ancillas.
    assert circuit.num_qubits == 2 * 7 + 3 + 3


@pytest.mark.slow
def test_pymatching_decodes_surface_code_circuit() -> None:
    pymatching = pytest.importorskip("pymatching")
    from qec_atom.experiment.noise_model import AtomicNoiseParams, inject_noise_atomic

    p = 2e-3
    circuit = inject_noise_atomic(
        build_memory_circuit(rotated_surface_code(3), memory_params("Z", rounds=3)),
        AtomicNoiseParams(p_dep_two=p, p_dep_single=p, p_meas=p, p_reset=p),
    )
    dem = circuit.detector_error_model(decompose_errors=True)
    matcher = pymatching.Matching.from_detector_error_model(dem)
    det, obs = circuit.compile_detector_sampler(seed=3).sample(4000, separate_observables=True)
    predictions = matcher.decode_batch(det)
    errors = int(np.any(predictions != obs, axis=1).sum())
    undecoded = int(obs.any(axis=1).sum())
    assert errors / 4000 < 1e-2
    assert errors * 4 < undecoded


_ALLOWED_GATES = {
    "both": {"R", "RX", "M", "MX", "CX", "SWAP"},
    "Z": {"R", "M", "H", "CX", "SWAP"},
    "X": {"RX", "MX", "H", "CX", "SWAP"},
}


@pytest.mark.parametrize("native_basis", NATIVE_BASES)
@pytest.mark.parametrize("tele_period", [None, 1, 2])
@pytest.mark.parametrize("basis", ["X", "Z"])
@pytest.mark.parametrize("name", sorted(CODES))
def test_gate_set_follows_native_basis(
    name: str, basis: str, tele_period: int | None, native_basis: str
) -> None:
    """
    The circuit uses only the gates of its native basis, and `H` if and only if a
    non-native reset or measurement occurs.
    """
    code = CODES[name]
    circuit = build_memory_circuit(code, memory_params(basis, 3, tele_period, native_basis=native_basis))  # type: ignore[arg-type]
    names = {inst.name for inst in _gate_instructions(circuit)}
    assert names <= _ALLOWED_GATES[native_basis]
    needs_h = native_basis != "both" and (
        tele_period is not None
        or (native_basis == "Z" and (basis == "X" or code.mx > 0))
        or (native_basis == "X" and (basis == "Z" or code.mz > 0))
    )
    assert ("H" in names) is needs_h


@pytest.mark.parametrize("native_basis", ["Z", "X"])
@pytest.mark.parametrize("tele_period", [None, 1, 2])
@pytest.mark.parametrize("basis", ["X", "Z"])
@pytest.mark.parametrize("name", sorted(CODES))
def test_h_layers_occupy_their_own_time_step(
    name: str, basis: str, tele_period: int | None, native_basis: str
) -> None:
    circuit = build_memory_circuit(CODES[name], memory_params(basis, 3, tele_period, native_basis=native_basis))  # type: ignore[arg-type]
    for step in _time_steps(circuit):
        names = {inst.name for inst in step}
        assert "H" not in names or names == {"H"}, step


@pytest.mark.parametrize("tele_period", [None, 1, 2])
@pytest.mark.parametrize("basis", ["X", "Z"])
@pytest.mark.parametrize("name", sorted(CODES))
def test_native_basis_changes_neither_detectors_nor_two_qubit_error_mechanisms(
    name: str, basis: str, tele_period: int | None
) -> None:
    """
    The native basis changes neither the detectors nor the DEM of two-qubit gate noise.
    """
    from qec_atom.experiment.noise_model import AtomicNoiseParams, inject_noise_atomic

    def mechanisms(circuit: stim.Circuit) -> set[tuple[frozenset[int], frozenset[int], float]]:
        noisy = inject_noise_atomic(circuit, AtomicNoiseParams(p_dep_two=1e-3))
        out = set()
        for inst in noisy.detector_error_model(flatten_loops=True):
            if inst.type == "error":
                targets = inst.targets_copy()
                dets = frozenset(t.val for t in targets if t.is_relative_detector_id())
                obs = frozenset(t.val for t in targets if t.is_logical_observable_id())
                out.add((dets, obs, round(inst.args_copy()[0], 12)))
        return out

    reference = build_memory_circuit(CODES[name], memory_params(basis, 3, tele_period, native_basis="both"))
    for native_basis in ("Z", "X"):
        circuit = build_memory_circuit(CODES[name], memory_params(basis, 3, tele_period, native_basis=native_basis))  # type: ignore[arg-type]
        assert circuit.num_measurements == reference.num_measurements
        assert circuit.num_detectors == reference.num_detectors
        assert circuit.get_detector_coordinates() == reference.get_detector_coordinates()
        assert mechanisms(circuit) == mechanisms(reference)


def _insert_before_readout_layer(
    circuit: stim.Circuit, name: str, targets: list[int]
) -> stim.Circuit:
    """
    Return a copy of `circuit` with the channel `name(1.0)` before the final data
    readout and any `H` rotation of it.
    """
    instructions = list(circuit)
    pos = max(
        i
        for i, inst in enumerate(instructions)
        if isinstance(inst, stim.CircuitInstruction)
        and stim.gate_data(inst.name).produces_measurements
    )
    while pos > 0 and instructions[pos - 1].name in ("TICK", "H"):
        pos -= 1
    out = stim.Circuit()
    for i, inst in enumerate(instructions):
        if i == pos:
            out.append(name, targets, [1.0])
        out.append(inst)
    return out


@pytest.mark.parametrize("tele_period", [None, 2])
@pytest.mark.parametrize("basis", ["X", "Z"])
def test_a_pauli_before_the_readout_layer_reads_the_same_in_every_native_basis(
    basis: str, tele_period: int | None
) -> None:
    """
    A Pauli before the final data readout leads to the same detector and observable
    values in every native basis.
    """
    code = steane()
    flip = "X_ERROR" if basis == "Z" else "Z_ERROR"
    qubit = code.lz_support(0)[0]
    samples = []
    for native_basis in NATIVE_BASES:
        circuit = build_memory_circuit(code, memory_params(basis, 2, tele_period, native_basis=native_basis))  # type: ignore[arg-type]
        flipped = _insert_before_readout_layer(circuit, flip, [qubit])
        det, obs = flipped.compile_detector_sampler(seed=7).sample(2, separate_observables=True)
        samples.append((det.tolist(), obs.tolist()))
    assert samples[0] == samples[1] == samples[2]
    assert any(samples[0][0][0])
