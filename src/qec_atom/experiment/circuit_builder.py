"""
`CircuitBuilder`, the `stim.Circuit` writer behind the memory-experiment builder: it
numbers measurements as it emits them, realizes resets and measurements in the native
basis, and turns sets of absolute measurement indices into `rec[-k]` targets.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import Literal

import stim

#: Set of absolute measurement indices (0-based, in stim order) whose XOR is one parity.
MeasSet = frozenset[int]
Basis = Literal["X", "Z"]
NativeBasis = Literal["X", "Z", "both"]
#: Qubits reset or measured in one basis; a layer is a list of groups.
Group = tuple[Sequence[int], Basis]

_NATIVE_BASES: tuple[NativeBasis, ...] = ("X", "Z", "both")
_RESET = {"X": "RX", "Z": "R"}
_MEASURE = {"X": "MX", "Z": "M"}


def xor(*sets: Iterable[int]) -> MeasSet:
    """
    Return the symmetric difference of measurement index sets, the index set of the XOR
    of their parities.
    """
    out: MeasSet = frozenset()
    for s in sets:
        out = out ^ frozenset(s)
    return out


class CircuitBuilder:
    """
    Append-only writer of a `stim.Circuit` that tracks time steps and measurement
    indices. A reset or measurement outside the native basis gets an `H` layer in a
    time step of its own. Invariants: a measurement layer begins a time step, and a
    qubit measured in the current time step is never reset in it.

    Args:
        native_basis: Reset and measurement basis the hardware provides.

    Attributes:
        circuit: The circuit emitted so far.
        num_measurements: Number of measurements emitted so far, which is also the
            absolute index of the next one.

    Raises:
        ValueError: When `native_basis` is not "X", "Z" or "both".

    """

    def __init__(self, native_basis: NativeBasis = "Z") -> None:
        if native_basis not in _NATIVE_BASES:
            raise ValueError(
                f"native_basis must be 'X', 'Z' or 'both', got {native_basis!r}"
            )
        self.circuit = stim.Circuit()
        self.num_measurements = 0
        self.native_basis = native_basis
        self._step_has_gates = False
        self._measured_in_step: set[int] = set()

    def qubit_coords(self, qubit: int, xy: tuple[float, float]) -> None:
        """
        Emit `QUBIT_COORDS(x, y)` for one qubit.
        """
        self.circuit.append("QUBIT_COORDS", [qubit], [float(xy[0]), float(xy[1])])

    def tick(self) -> None:
        """
        Emit a `TICK`, which closes the current time step.
        """
        self.circuit.append("TICK")
        self._step_has_gates = False
        self._measured_in_step = set()

    def cx(self, pairs: Sequence[tuple[int, int]]) -> None:
        """
        Emit one `CX` instruction over `(control, target)` pairs; empty `pairs` emit
        nothing.
        """
        if pairs:
            self._gate("CX", [q for pair in pairs for q in pair])

    def swap(self, pairs: Sequence[tuple[int, int]]) -> None:
        """
        Emit a `SWAP` as a relabeling, not a gate in time: it opens no time step,
        counts as no gate, and moves the measured-in-this-step marks with the states.
        Empty `pairs` emit nothing.
        """
        if not pairs:
            return
        self.circuit.append("SWAP", [q for pair in pairs for q in pair])
        partner = {a: b for a, b in pairs} | {b: a for a, b in pairs}
        self._measured_in_step = {partner.get(q, q) for q in self._measured_in_step}

    def reset_layer(self, groups: Iterable[Group]) -> None:
        """
        Emit one reset layer, each group in its own basis. When a target was measured
        in the current time step, a `TICK` is emitted first. Groups outside the native
        basis are reset in the native basis and then rotated by an `H` layer in a new
        time step, which the caller closes. Empty groups are ignored.
        """
        live = [(list(qubits), basis) for qubits, basis in groups if len(qubits) > 0]
        if not live:
            return
        if any(q in self._measured_in_step for qubits, _ in live for q in qubits):
            self.tick()
        for qubits, basis in live:
            self._gate(_RESET[self._emitted_basis(basis)], qubits)
        rotated = [
            q for qubits, basis in live if not self._is_native(basis) for q in qubits
        ]
        if rotated:
            self.tick()
            self._gate("H", rotated)

    def measure_layer(self, groups: Iterable[Group]) -> dict[int, int]:
        """
        Emit one measurement layer, each group in its own basis. Groups outside the
        native basis are first rotated by an `H` layer in a time step of its own, then
        measured in the native basis. Measurements are numbered in group order, and
        within a group in qubit order. Empty groups are ignored.

        Returns:
            The absolute measurement index of each measured qubit; empty when every
            group is empty.

        Raises:
            ValueError: When the current time step already holds a gate.

        """
        live = [(list(qubits), basis) for qubits, basis in groups if len(qubits) > 0]
        if not live:
            return {}
        if self._step_has_gates:
            raise ValueError(
                "a measurement layer must begin a time step; emit TICK first"
            )
        rotated = [
            q for qubits, basis in live if not self._is_native(basis) for q in qubits
        ]
        if rotated:
            self._gate("H", rotated)
            self.tick()
        meas: dict[int, int] = {}
        for qubits, basis in live:
            self._gate(_MEASURE[self._emitted_basis(basis)], qubits)
            self._measured_in_step.update(qubits)
            for q in qubits:
                meas[q] = self.num_measurements
                self.num_measurements += 1
        return meas

    def detector(self, meas: Iterable[int], coords: Sequence[float]) -> None:
        """
        Emit a `DETECTOR` over absolute measurement indices, converted to `rec[-k]`.
        """
        self.circuit.append("DETECTOR", self._meas_targets(meas), list(coords))

    def observable(self, meas: Iterable[int], index: int) -> None:
        """
        Emit `OBSERVABLE_INCLUDE(index)` over absolute measurement indices.
        """
        self.circuit.append("OBSERVABLE_INCLUDE", self._meas_targets(meas), [index])

    def _is_native(self, basis: Basis) -> bool:
        return self.native_basis == "both" or self.native_basis == basis

    def _emitted_basis(self, basis: Basis) -> Basis:
        """
        Return the basis of the reset or measurement gate emitted for `basis`.
        """
        if self._is_native(basis):
            return basis
        return "X" if self.native_basis == "X" else "Z"

    def _gate(self, name: str, qubits: Sequence[int]) -> None:
        self.circuit.append(name, list(qubits))
        self._step_has_gates = True

    def _meas_targets(self, meas: Iterable[int]) -> list[stim.GateTarget]:
        """
        Convert absolute measurement indices to `rec[-k]` targets relative to the
        measurements emitted so far.
        """
        return [stim.target_rec(m - self.num_measurements) for m in sorted(meas)]
