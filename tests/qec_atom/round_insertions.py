"""
Insertions after every detector round of a circuit, for the constructions that give a
template a nonzero or round-dependent baseline: a measured flip (construction B), a
logical X (construction A) and a three-qubit permutation of period 6.
"""

from __future__ import annotations

from collections.abc import Callable

import stim

Insertion = Callable[[stim.Circuit, float], None]


def insert_per_round(circuit: stim.Circuit, extra: Insertion) -> stim.Circuit:
    """
    Return the flattened circuit with `extra(out, round)` called after every batch of
    `DETECTOR`s that does not end the circuit: on a builder circuit, after every batch
    of a round (a teleportation round has several) and after the final readout's, whose
    observables follow it. Every `rec[-k]` lookback is remapped, so the inserted
    measurements do not shift the existing ones.
    """
    flat = circuit.flattened()
    ends = {
        position
        for position in range(len(flat) - 1)
        if flat[position].name == "DETECTOR" and flat[position + 1].name != "DETECTOR"
    }
    out = stim.Circuit()
    new_of_old: list[int] = []
    last_round = 0.0
    for position, inst in enumerate(flat):
        if inst.name in ("DETECTOR", "OBSERVABLE_INCLUDE"):
            targets = [
                stim.target_rec(new_of_old[len(new_of_old) + t.value] - out.num_measurements)
                for t in inst.targets_copy()
            ]
            out.append(inst.name, targets, inst.gate_args_copy())
            if inst.name == "DETECTOR":
                last_round = inst.gate_args_copy()[2]
        else:
            before = out.num_measurements
            out.append(inst)
            new_of_old.extend(range(before, out.num_measurements))
        if position in ends:
            extra(out, last_round)
    return out


def measured_flip(circuit: stim.Circuit) -> stim.Circuit:
    """
    Construction B: a noiseless spare qubit is reset, flipped to 1 and measured after
    every batch of `DETECTOR`s that `insert_per_round` marks, and the outcome alone
    forms one detector and joins observable 0.
    """
    spare = circuit.num_qubits

    def extra(out: stim.Circuit, round_: float) -> None:
        out.append("R", [spare])
        out.append("X", [spare])
        out.append("M", [spare])
        out.append("DETECTOR", [stim.target_rec(-1)], [-1.0, -1.0, round_, 1.0])
        out.append("OBSERVABLE_INCLUDE", [stim.target_rec(-1)], 0)

    return insert_per_round(circuit, extra)


def logical_flip(circuit: stim.Circuit, support: list[int]) -> stim.Circuit:
    """
    Construction A: `X` on the data qubits `support` of a logical X after every round,
    so the noiseless value of the final readout alternates with the round count while
    no body measurement changes.
    """

    def extra(out: stim.Circuit, round_: float) -> None:
        out.append("X", support)

    return insert_per_round(circuit, extra)


def period_six(circuit: stim.Circuit) -> stim.Circuit:
    """
    Three bare qubits `q1, q2, q3` get `X q1; SWAP q1 q2; SWAP q1 q3` after every round,
    and the final Z readout of `q2` forms a new observable. Every body unit is the same
    circuit, but the reference record has period 6 in the round count.
    """
    q1, q2, q3 = (circuit.num_qubits + i for i in range(3))

    def extra(out: stim.Circuit, round_: float) -> None:
        out.append("X", [q1])
        out.append("SWAP", [q1, q2])
        out.append("SWAP", [q1, q3])

    out = insert_per_round(circuit, extra)
    out.append("M", [q2])
    out.append("OBSERVABLE_INCLUDE", [stim.target_rec(-1)], circuit.num_observables)
    return out
