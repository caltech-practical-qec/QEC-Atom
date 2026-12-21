"""
Tests of `CircuitBuilder`: native basis, time-step invariants, measurement indices.
"""

from __future__ import annotations

import numpy as np
import pytest
import stim

from qec_atom.experiment.circuit_builder import CircuitBuilder

NATIVE_BASES = ["both", "Z", "X"]


def _segments(circuit: stim.Circuit) -> list[dict[str, set[int]]]:
    """
    Return, per time step, the qubits each gate name acts on.
    """
    out: list[dict[str, set[int]]] = [{}]
    for inst in circuit:
        assert isinstance(inst, stim.CircuitInstruction)
        if inst.name == "TICK":
            out.append({})
            continue
        qubits = {t.value for t in inst.targets_copy() if t.is_qubit_target}
        out[-1].setdefault(inst.name, set()).update(qubits)
    return out


@pytest.mark.parametrize("native_basis", NATIVE_BASES)
def test_reset_layer_emits_the_native_gates_and_one_h_time_step(native_basis: str) -> None:
    builder = CircuitBuilder(native_basis)  # type: ignore[arg-type]
    builder.reset_layer([([0, 1], "X"), ([2], "Z")])
    expected = {
        "both": [{"RX": {0, 1}, "R": {2}}],
        "Z": [{"R": {0, 1, 2}}, {"H": {0, 1}}],
        "X": [{"RX": {0, 1, 2}}, {"H": {2}}],
    }[native_basis]
    assert _segments(builder.circuit) == expected


@pytest.mark.parametrize("native_basis", NATIVE_BASES)
def test_measure_layer_emits_the_h_time_step_before_the_native_gates(
    native_basis: str,
) -> None:
    builder = CircuitBuilder(native_basis)  # type: ignore[arg-type]
    records = builder.measure_layer([([0, 1], "X"), ([2], "Z")])
    expected = {
        "both": [{"MX": {0, 1}, "M": {2}}],
        "Z": [{"H": {0, 1}}, {"M": {0, 1, 2}}],
        "X": [{"H": {2}}, {"MX": {0, 1, 2}}],
    }[native_basis]
    assert _segments(builder.circuit) == expected
    assert records == {0: 0, 1: 1, 2: 2}
    assert builder.num_measurements == 3


def test_measure_layer_numbers_measurements_in_group_order() -> None:
    builder = CircuitBuilder("both")
    first = builder.measure_layer([([5], "Z"), ([3], "Z")])
    builder.tick()
    second = builder.measure_layer([([7], "X")])
    assert first == {5: 0, 3: 1}
    assert second == {7: 2}
    builder.detector([0, 2], (1.0, 2.0))
    builder.observable([1], 0)
    text = str(builder.circuit)
    assert "DETECTOR(1, 2) rec[-3] rec[-1]" in text
    assert "OBSERVABLE_INCLUDE(0) rec[-2]" in text


def test_measure_layer_requires_a_fresh_time_step() -> None:
    builder = CircuitBuilder("both")
    builder.cx([(0, 1)])
    with pytest.raises(ValueError):
        builder.measure_layer([([0], "Z")])
    builder.tick()
    builder.reset_layer([([2], "Z")])
    with pytest.raises(ValueError):
        builder.measure_layer([([0], "Z")])
    builder.tick()
    builder.measure_layer([([0], "Z")])
    with pytest.raises(ValueError):
        builder.measure_layer([([1], "Z")])


def test_reset_layer_opens_a_new_time_step_only_for_a_measured_qubit() -> None:
    builder = CircuitBuilder("both")
    builder.measure_layer([([0], "Z")])
    builder.reset_layer([([1], "X")])
    assert _segments(builder.circuit) == [{"M": {0}, "RX": {1}}]
    builder.reset_layer([([0], "Z")])
    assert _segments(builder.circuit) == [{"M": {0}, "RX": {1}}, {"R": {0}}]


def test_h_time_step_closes_with_the_callers_tick() -> None:
    """
    The `H` time steps of a non-native reset and measurement stay separate from the CX
    time step between them.
    """
    builder = CircuitBuilder("Z")
    builder.reset_layer([([0], "X")])
    builder.tick()
    builder.cx([(0, 1)])
    builder.tick()
    builder.measure_layer([([0], "X")])
    assert _segments(builder.circuit) == [
        {"R": {0}},
        {"H": {0}},
        {"CX": {0, 1}},
        {"H": {0}},
        {"M": {0}},
    ]


def test_empty_groups_emit_nothing() -> None:
    builder = CircuitBuilder("Z")
    builder.reset_layer([([], "X")])
    assert builder.measure_layer([([], "X")]) == {}
    assert len(builder.circuit) == 0
    assert builder.num_measurements == 0


def test_refuses_bad_native_basis() -> None:
    """
    An unknown native basis raises `ValueError`.
    """
    with pytest.raises(ValueError):
        CircuitBuilder("Y")  # type: ignore[arg-type]


def test_layers_accept_numpy_qubit_arrays() -> None:
    builder = CircuitBuilder("both")
    builder.reset_layer([(np.array([0]), "Z"), (np.array([1, 2]), "X")])
    builder.tick()
    records = builder.measure_layer([(np.array([0]), "Z")])
    assert _segments(builder.circuit)[0] == {"R": {0}, "RX": {1, 2}}
    assert records == {0: 0}


def test_swap_carries_the_measured_mark_to_the_new_label() -> None:
    builder = CircuitBuilder("both")
    builder.reset_layer([([0, 1], "Z")])
    builder.tick()
    builder.measure_layer([([0], "Z")])
    builder.swap([(0, 1)])
    builder.reset_layer([([0], "Z")])
    assert "TICK" not in str(builder.circuit).split("SWAP")[1]
    builder.reset_layer([([1], "Z")])
    assert str(builder.circuit).endswith("SWAP 0 1\nR 0\nTICK\nR 1")


def test_an_empty_swap_emits_nothing() -> None:
    builder = CircuitBuilder("both")
    builder.swap([])
    assert len(builder.circuit) == 0
