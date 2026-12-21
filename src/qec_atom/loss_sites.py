"""
Enumeration of the loss sites of a lossy circuit and the wires they lie on.
"""

from __future__ import annotations

import dataclasses

import numpy as np
import numpy.typing as npt
import stim

from qec_atom.circuit_maps import relabel_swaps

_INT = np.int32


@dataclasses.dataclass(frozen=True)
class LossSiteTable:
    """
    The loss sites of a circuit in circuit order, and the wires they lie on.

    A wire is the lifetime of one atom between reloads. Instruction indices are
    0-based positions in the flattened circuit after `relabel_swaps`.

    Attributes:
        instr_idx: int32 `[n_sites]`, flat index of the site's `I_ERROR` or
            `II_ERROR` instruction.
        q0: int32 `[n_sites]`, the first (or only) atom of the site.
        q1: int32 `[n_sites]`, the second atom of a pair site, -1 for a single site.
        prob: float64 `[n_sites]`, the site probability read from the circuit.
        wire0: int32 `[n_sites]`, the wire of `q0` at the site.
        wire1: int32 `[n_sites]`, the wire of `q1`, -1 for a single site.
        wire_qubit: int32 `[n_wires]`, the atom a wire belongs to.
        wire_end: int32 `[n_wires]`, flat index of the reset that reloads the atom
            and ends the wire, or the flat circuit length when no reload follows.
        n_qubits: `circuit.num_qubits`.

    """

    instr_idx: npt.NDArray[np.int32]
    q0: npt.NDArray[np.int32]
    q1: npt.NDArray[np.int32]
    prob: npt.NDArray[np.float64]
    wire0: npt.NDArray[np.int32]
    wire1: npt.NDArray[np.int32]
    wire_qubit: npt.NDArray[np.int32]
    wire_end: npt.NDArray[np.int32]
    n_qubits: int

    def __len__(self) -> int:
        return int(self.instr_idx.shape[0])

    @property
    def num_wires(self) -> int:
        """
        Number of wires that hold at least one loss site.
        """
        return int(self.wire_qubit.shape[0])

    @property
    def is_pair(self) -> npt.NDArray[np.bool_]:
        """
        Pair-site mask: bool `[n_sites]`, True where the site is an `II_ERROR` pair.
        """
        return self.q1 >= 0


def _resets_qubit(name: str) -> bool:
    """
    Return whether the gate reloads its targets (reset or measure-reset).
    """
    return bool(stim.gate_data(name).is_reset)


def enumerate_loss_sites(circuit: stim.Circuit) -> LossSiteTable:
    """
    Enumerate the loss sites of `circuit` and assign each to the wire of its atom.

    The circuit is read through `relabel_swaps`, so a qubit label names one atom
    throughout. Each `I_ERROR` target is a single site and each `II_ERROR` pair a
    pair site; a reset or measure-reset ends the wire of each target. A wire id is
    allocated at its first loss site, so wires without one get no id.

    Returns:
        The site table; empty for a lossless circuit.

    """
    flat = relabel_swaps(circuit)
    n_qubits = circuit.num_qubits
    current_wire = [-1] * n_qubits
    wire_qubit: list[int] = []
    wire_end: list[int] = []

    instr_idx: list[int] = []
    q0: list[int] = []
    q1: list[int] = []
    prob: list[float] = []
    wire0: list[int] = []
    wire1: list[int] = []

    def wire_of(q: int) -> int:
        if current_wire[q] < 0:
            current_wire[q] = len(wire_qubit)
            wire_qubit.append(q)
            wire_end.append(len(flat))
        return current_wire[q]

    for k, inst in enumerate(flat):
        name = inst.name
        if name == "I_ERROR":
            p = float(inst.gate_args_copy()[0])
            for t in inst.targets_copy():
                q = t.value
                instr_idx.append(k)
                q0.append(q)
                q1.append(-1)
                prob.append(p)
                wire0.append(wire_of(q))
                wire1.append(-1)
        elif name == "II_ERROR":
            p = float(inst.gate_args_copy()[0])
            targets = [t.value for t in inst.targets_copy()]
            for a, b in zip(targets[::2], targets[1::2], strict=True):
                instr_idx.append(k)
                q0.append(a)
                q1.append(b)
                prob.append(p)
                wire0.append(wire_of(a))
                wire1.append(wire_of(b))
        elif _resets_qubit(name):
            for t in inst.targets_copy():
                if current_wire[t.value] >= 0:
                    wire_end[current_wire[t.value]] = k
                current_wire[t.value] = -1

    return LossSiteTable(
        instr_idx=np.asarray(instr_idx, dtype=_INT),
        q0=np.asarray(q0, dtype=_INT),
        q1=np.asarray(q1, dtype=_INT),
        prob=np.asarray(prob, dtype=np.float64),
        wire0=np.asarray(wire0, dtype=_INT),
        wire1=np.asarray(wire1, dtype=_INT),
        wire_qubit=np.asarray(wire_qubit, dtype=_INT),
        wire_end=np.asarray(wire_end, dtype=_INT),
        n_qubits=n_qubits,
    )
