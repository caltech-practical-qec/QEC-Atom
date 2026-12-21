"""
Memory-experiment builder: standard rounds, a teleportation round every `tele_period`
rounds, and one final data readout, emitted together with the `FullShotContext`
tables. `build_memory_circuit` returns the noiseless circuit,
`build_full_shot_context` the context of the noisy one.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Sequence
from typing import Literal

import numpy as np
import stim

from qec_atom.codes.css_code import CSSCode
from qec_atom.experiment.circuit_builder import (
    Basis,
    CircuitBuilder,
    Group,
    MeasSet,
    xor,
)
from qec_atom.experiment.circuit_params import MemoryCircuitParams
from qec_atom.experiment.full_shot_context import (
    NO_CODE,
    AncillaInfo,
    DetectorInfo,
    FullShotContext,
    QubitRole,
    ReadoutInfo,
    ReadoutRole,
)
from qec_atom.experiment.noise_model import AtomicNoiseParams, inject_noise_atomic

CheckType = Literal["X", "Z"]
#: One half-round of syndrome extraction: check type, first qubit of the code instance
#: the checks act on, and the ancillas in check order.
Job = tuple[CheckType, int, list[int]]
#: Detector coordinate `type`: 0 for X checks, 1 for Z checks.
_TYPE_INDEX = {"X": 0.0, "Z": 1.0}
#: Horizontal gap between the coordinate copies of consecutive code instances.
_CODE_GAP = 6.0


@dataclasses.dataclass
class _State:
    """
    Mutable bookkeeping of one `_build_noiseless` call.

    Attributes:
        sign: Per check type, per check, the measurement set whose parity is the
            expected check outcome; `None` until the sign of that type is established.
        prev: Per check type, the absolute syndrome the next detectors are compared
            with; `None` when they are absolute syndromes themselves, as after a
            teleportation round that restarts the type.
        frame: Per observable, the teleportation readout measurements whose XOR is
            the Pauli frame of all teleportations so far.
        detectors: `DetectorInfo` entries, in circuit order.
        ancillas: `AncillaInfo` entries, in measurement order.
        readouts: `ReadoutInfo` entries, in circuit order.
        observables: Measurement set of each observable, filled by the final data
            readout.

    """

    sign: dict[str, list[MeasSet] | None]
    prev: dict[str, list[MeasSet] | None]
    frame: list[MeasSet]
    detectors: list[DetectorInfo] = dataclasses.field(default_factory=list)
    ancillas: list[AncillaInfo] = dataclasses.field(default_factory=list)
    readouts: list[ReadoutInfo] = dataclasses.field(default_factory=list)
    observables: list[MeasSet] = dataclasses.field(default_factory=list)


def build_memory_circuit(code: CSSCode, params: MemoryCircuitParams) -> stim.Circuit:
    """
    Build the noiseless memory-experiment circuit of `code`. The live block occupies
    qubits `[0, n)`; a `"onebit"` memory adds spare 1 at `[n, 2n)`, a `"knill"` memory
    spares 1 and 2 at `[n, 3n)`; the X and then the Z ancillas follow and are shared
    by all code instances.

    Args:
        code: The code; its CNOT schedules define the CX layers of each round.
        params: The experiment.

    """
    return _build_noiseless(code, params).circuit


def build_full_shot_context(
    code: CSSCode, params: MemoryCircuitParams, noise: AtomicNoiseParams
) -> FullShotContext:
    """
    Build the validated context of the memory experiment with `noise` injected. The
    tables come from the noiseless circuit, since injection changes no measurement or
    detector; another noise level needs another call.
    """
    noiseless = _build_noiseless(code, params)
    context = dataclasses.replace(
        noiseless, circuit=inject_noise_atomic(noiseless.circuit, noise)
    )
    context.validate()
    return context


def _build_noiseless(code: CSSCode, params: MemoryCircuitParams) -> FullShotContext:
    """
    Build the noiseless memory-experiment circuit of `code` and the tables emitted
    with it, as a context; see `build_memory_circuit` for the qubit layout.
    """
    basis, rounds, native_basis = (
        params.memory_basis,
        params.num_rounds,
        params.native_basis,
    )
    circuit_type = params.circuit_type
    tele_period = None if circuit_type == "standard" else params.tele_period
    n_codes = 1 if tele_period is None else 2 if circuit_type == "onebit" else 3
    n = code.n
    codes = [list(range(b * n, (b + 1) * n)) for b in range(n_codes)]
    ancx = list(range(n_codes * n, n_codes * n + code.mx))
    ancz = list(range(n_codes * n + code.mx, n_codes * n + code.mx + code.mz))
    builder = CircuitBuilder(native_basis)
    _emit_coordinates(builder, code, codes, ancx, ancz)
    other: CheckType = "X" if basis == "Z" else "Z"
    m_basis = code.mz if basis == "Z" else code.mx
    state = _State(
        sign={basis: [frozenset()] * m_basis, other: None},
        prev={"X": None, "Z": None},
        frame=[frozenset()] * code.k,
    )
    prologue: list[Group] = [(codes[0], basis)]
    for r in range(1, rounds + 1):
        if tele_period is not None and r % tele_period == 0:
            gadget = _one_bit_round if circuit_type == "onebit" else _knill_round
            gadget(builder, code, codes, ancx, ancz, state, r, basis, prologue)
        else:
            _standard_round(builder, code, codes, ancx, ancz, state, r, prologue)
        prologue = []
    _final_readout(builder, code, codes, state, basis, rounds)
    roles = [
        QubitRole(kind="data", index=i, code_index=b)
        for b in range(n_codes)
        for i in range(n)
    ]
    roles += [
        QubitRole(kind="x_ancilla", index=j, code_index=NO_CODE) for j in range(code.mx)
    ]
    roles += [
        QubitRole(kind="z_ancilla", index=j, code_index=NO_CODE) for j in range(code.mz)
    ]
    return FullShotContext(
        code=code,
        params=params,
        circuit=builder.circuit,
        qubit_roles=tuple(roles),
        detectors=tuple(state.detectors),
        ancillas=tuple(state.ancillas),
        readouts=tuple(state.readouts),
        observables=tuple(tuple(sorted(o)) for o in state.observables),
    )


def _emit_coordinates(
    builder: CircuitBuilder,
    code: CSSCode,
    codes: list[list[int]],
    ancx: list[int],
    ancz: list[int],
) -> None:
    """
    Emit `QUBIT_COORDS` for every qubit: each code instance is a copy of the code's
    layout shifted right by one layout width plus `_CODE_GAP`, and the ancillas form
    one further copy.
    """
    xs = np.concatenate(
        [
            code.qubit_coords[:, 0],
            code.x_ancilla_coords[:, 0],
            code.z_ancilla_coords[:, 0],
        ]
    )
    width = float(xs.max() - xs.min()) + _CODE_GAP if xs.size else _CODE_GAP
    for index, instance in enumerate(codes):
        for q, (x, y) in zip(instance, code.qubit_coords):
            builder.qubit_coords(q, (x + width * index, y))
    for q, (x, y) in zip(ancx, code.x_ancilla_coords):
        builder.qubit_coords(q, (x + width * len(codes), y))
    for q, (x, y) in zip(ancz, code.z_ancilla_coords):
        builder.qubit_coords(q, (x + width * len(codes), y))


def _extraction_layers(
    builder: CircuitBuilder,
    code: CSSCode,
    state: _State,
    r: int,
    jobs: list[Job],
    parallel: bool,
    code_resets: Sequence[Group] = (),
) -> dict[str, list[MeasSet]]:
    """
    Emit the reset, CX and measurement layers that extract the checks of `jobs`.
    With `parallel`, all jobs share one batch (CNOTs merged slot by slot); otherwise
    each job is its own batch, in order. `code_resets` join the first batch's reset
    layer, even when no job has ancillas. Records each ancilla measurement.

    Returns:
        Per check type of `jobs`, per check, the one-element measurement set of its
        ancilla measurement; an empty list for a job with no ancillas.

    """
    live = [job for job in jobs if job[2]]
    batches = [live] if parallel else [[job] for job in live]
    if not batches and code_resets:
        batches = [[]]
    out: dict[str, list[MeasSet]] = {check_type: [] for check_type, _, _ in jobs}
    for i, batch in enumerate(batches):
        resets: list[Group] = list(code_resets) if i == 0 else []
        resets += [(ancillas, check_type) for check_type, _, ancillas in batch]
        builder.reset_layer(resets)
        builder.tick()
        slot_ops: dict[int, list[tuple[int, int]]] = {}
        for check_type, offset, ancillas in batch:
            schedule = code.x_schedule if check_type == "X" else code.z_schedule
            for j, entries in enumerate(schedule):
                for slot, q in entries:
                    pair = (
                        (ancillas[j], offset + q)
                        if check_type == "X"
                        else (offset + q, ancillas[j])
                    )
                    slot_ops.setdefault(slot, []).append(pair)
        for slot in sorted(slot_ops):
            builder.cx(slot_ops[slot])
            builder.tick()
        meas = builder.measure_layer(
            [(ancillas, check_type) for check_type, _, ancillas in batch]
        )
        for check_type, _, ancillas in batch:
            out[check_type] = [frozenset([meas[a]]) for a in ancillas]
            state.ancillas.extend(
                AncillaInfo(
                    meas=meas[ancilla],
                    round=r,
                    check_type=check_type,
                    check=j,
                )
                for j, ancilla in enumerate(ancillas)
            )
    return out


def _emit_check_detectors(
    builder: CircuitBuilder,
    code: CSSCode,
    state: _State,
    check_type: CheckType,
    measured: list[MeasSet],
    projection: list[MeasSet] | None,
    r: int,
) -> None:
    """
    Emit the detectors of one check type from the parities `measured`. While the
    type's sign is unknown, `measured` becomes the sign and nothing is emitted.
    Otherwise the absolute syndrome is `measured ^ sign ^ projection`, and each
    detector is the absolute syndrome XOR the one `state.prev` holds (or the
    absolute syndrome alone when `state.prev` holds none).

    Args:
        measured: Per check, the measurement set of its measured parity.
        projection: Per check, the projection measurement to XOR in, or `None`.
        r: Round coordinate of the detectors.

    """
    sign = state.sign[check_type]
    if sign is None:
        state.sign[check_type] = measured
        state.prev[check_type] = [frozenset()] * len(measured)
        return
    absolute = [
        xor(measured[j], sign[j], projection[j] if projection is not None else ())
        for j in range(len(measured))
    ]
    prev = state.prev[check_type]
    coords = code.x_ancilla_coords if check_type == "X" else code.z_ancilla_coords
    for j, value in enumerate(absolute):
        detector = value if prev is None else xor(value, prev[j])
        builder.detector(detector, (*coords[j], float(r), _TYPE_INDEX[check_type]))
        state.detectors.append(
            DetectorInfo(
                round=r, check_type=check_type, check=j, meas=tuple(sorted(detector))
            )
        )
    state.prev[check_type] = absolute


def _record_readout(
    state: _State,
    role: ReadoutRole,
    r: int,
    basis: Basis,
    qubits: list[int],
    meas: dict[int, int],
) -> None:
    """
    Append a `ReadoutInfo` for `qubits`, looking up their indices in `meas`.
    """
    state.readouts.append(
        ReadoutInfo(
            role=role,
            round=r,
            basis=basis,
            qubits=tuple(qubits),
            meas=tuple(meas[qubit] for qubit in qubits),
        )
    )


def _standard_round(
    builder: CircuitBuilder,
    code: CSSCode,
    codes: list[list[int]],
    ancx: list[int],
    ancz: list[int],
    state: _State,
    r: int,
    code_resets: Sequence[Group] = (),
) -> None:
    """
    Emit one standard round on the live block: the X then the Z half-round (one
    shared batch when `code.interleaved`) and the detectors of both check types.
    `code_resets`, the live block's reset in round 1, join the first reset layer.
    """
    offset = codes[0][0]
    meas = _extraction_layers(
        builder,
        code,
        state,
        r,
        # X checks before Z checks: both teleportation gadgets are oriented for this
        # order; changing it requires exchanging X and Z in both gadgets.
        [("X", offset, ancx), ("Z", offset, ancz)],
        code.interleaved,
        code_resets,
    )
    _emit_check_detectors(builder, code, state, "X", meas["X"], None, r)
    _emit_check_detectors(builder, code, state, "Z", meas["Z"], None, r)


def _knill_round(
    builder: CircuitBuilder,
    code: CSSCode,
    codes: list[list[int]],
    ancx: list[int],
    ancz: list[int],
    state: _State,
    r: int,
    basis: Basis,
    code_resets: Sequence[Group] = (),
) -> None:
    """
    Emit one teleportation round of the Knill gadget: reset spare 1 in Z and spare 2
    in X and project their X and Z checks in one batch; CX spare 2 -> spare 1 (Bell
    pair), CX spare 1 -> live block; read the live block in Z and spare 1 in X; `SWAP`
    spare 2 into instance 0; emit the detectors and update the Pauli frame. The next
    detectors of both types compare the new live block's syndrome with its projection
    outcomes alone.

    The orientation suits rounds that measure the X checks first: spare 2 carries its
    unchecked Pauli Z errors to the next round's X checks, and spare 1's unchecked
    Pauli X errors reach the live block's Z readout with no X checks in between.
    `code_resets`, the live block's reset in round 1, join the batch's reset layer.
    """
    live, a1, a2 = codes
    meas = _extraction_layers(
        builder,
        code,
        state,
        r,
        # A spare reset in one basis has its checks of the other type projected.
        [("X", a1[0], ancx), ("Z", a2[0], ancz)],
        parallel=True,
        code_resets=[(a1, "Z"), (a2, "X"), *code_resets],
    )
    builder.tick()
    builder.cx(list(zip(a2, a1)))
    builder.tick()
    builder.cx(list(zip(a1, live)))
    builder.tick()
    bell = builder.measure_layer([(live, "Z"), (a1, "X")])
    # Fixed code roles make every teleportation round a verbatim copy of the last,
    # which the tiling of qec_atom.unit_structure requires.
    builder.swap(list(zip(live, a2)))
    _record_readout(state, "teleport", r, "Z", live, bell)
    _record_readout(state, "partner", r, "X", a1, bell)
    x_parity = [
        frozenset(bell[a1[i]] for i in code.x_support(j)) for j in range(code.mx)
    ]
    z_parity = [
        frozenset(bell[live[i]] for i in code.z_support(j)) for j in range(code.mz)
    ]
    _emit_check_detectors(builder, code, state, "X", x_parity, meas["X"], r)
    _emit_check_detectors(builder, code, state, "Z", z_parity, meas["Z"], r)
    state.sign["X"] = meas["X"]
    state.sign["Z"] = meas["Z"]
    # Restarting here keeps every fault's detectors within one unit.
    state.prev["X"] = None
    state.prev["Z"] = None
    for ell in range(code.k):
        if basis == "Z":
            bits = frozenset(bell[live[i]] for i in code.lz_support(ell))
        else:
            bits = frozenset(bell[a1[i]] for i in code.lx_support(ell))
        state.frame[ell] = xor(state.frame[ell], bits)


def _one_bit_round(
    builder: CircuitBuilder,
    code: CSSCode,
    codes: list[list[int]],
    ancx: list[int],
    ancz: list[int],
    state: _State,
    r: int,
    basis: Basis,
    code_resets: Sequence[Group] = (),
) -> None:
    """
    Emit one teleportation round of the one-bit gadget: reset spare 1 in X and
    project its Z checks while measuring the live block's X checks, in one batch;
    CX spare 1 -> live block; read the live block in Z; `SWAP` spare 1 into instance 0;
    emit the detectors and, in a Z memory, update the Pauli frame. The CX carries the
    live block's X checks onto spare 1, so the X detectors run on as in a standard
    round; the Z detectors restart from the projection outcomes.

    The orientation suits rounds that measure the X checks first: spare 1 carries its
    unchecked Pauli Z errors to the next round's X checks, and none reach the readout.
    `code_resets`, the live block's reset in round 1, join the batch's reset layer.
    """
    live, spare = codes
    meas = _extraction_layers(
        builder,
        code,
        state,
        r,
        [("Z", spare[0], ancz), ("X", live[0], ancx)],
        parallel=True,
        code_resets=[(spare, "X"), *code_resets],
    )
    _emit_check_detectors(builder, code, state, "X", meas["X"], None, r)
    builder.tick()
    builder.cx(list(zip(spare, live)))
    builder.tick()
    readout = builder.measure_layer([(live, "Z")])
    builder.swap(list(zip(live, spare)))
    _record_readout(state, "teleport", r, "Z", live, readout)
    z_parity = [
        frozenset(readout[live[i]] for i in code.z_support(j)) for j in range(code.mz)
    ]
    _emit_check_detectors(builder, code, state, "Z", z_parity, meas["Z"], r)
    state.sign["Z"] = meas["Z"]
    state.prev["Z"] = None
    if basis == "Z":
        for ell in range(code.k):
            bits = frozenset(readout[live[i]] for i in code.lz_support(ell))
            state.frame[ell] = xor(state.frame[ell], bits)


def _final_readout(
    builder: CircuitBuilder,
    code: CSSCode,
    codes: list[list[int]],
    state: _State,
    basis: Basis,
    rounds: int,
) -> None:
    """
    Emit the final data readout of the live block in `basis`, opening a new time step,
    then the readout-round detectors and the observables, each the readout of its
    logical operator XOR the Pauli frame.
    """
    live = codes[0]
    builder.tick()
    final = builder.measure_layer([(live, basis)])
    _record_readout(state, "final", rounds + 1, basis, live, final)
    supports = code.z_supports if basis == "Z" else code.x_supports
    parity = [frozenset(final[live[i]] for i in support) for support in supports]
    _emit_check_detectors(builder, code, state, basis, parity, None, rounds + 1)
    logical_supports = code.lz_supports if basis == "Z" else code.lx_supports
    for ell, support in enumerate(logical_supports):
        observable = xor((final[live[i]] for i in support), state.frame[ell])
        builder.observable(observable, ell)
        state.observables.append(observable)


def memory_unit_spec(params: MemoryCircuitParams) -> tuple[int, int]:
    """
    Return the unit length and origin of the memory `build_memory_circuit` emits:
    detector round `r` lies in unit `(r - unit_offset) // unit_rounds`. A standard
    memory has one-round units; a teleportation memory's unit is `tele_period` rounds
    ending with its teleportation round.

    Returns:
        `(unit_rounds, unit_offset)`.

    """
    if params.circuit_type == "standard" or params.tele_period is None:
        return 1, 1
    return params.tele_period, 1
