"""Tests for `infer_unit_rounds`: the unit length of a circuit that declares none."""

from __future__ import annotations

import pytest
import stim

import qec_atom.unit_structure.infer as infer
from qec_atom.codes import steane
from qec_atom.experiment import build_memory_circuit
from qec_atom.experiment.noise_model import AtomicNoiseParams, inject_noise_atomic
from qec_atom.unit_structure import infer_unit_rounds, parse_unit_structure

from ..memory_params import memory_params

NOISE = AtomicNoiseParams(
    p_reset=1e-3, p_meas=1e-3, p_dep_single=1e-3, p_dep_two=1e-3, p_dep_idle=1e-4
)


def steane_memory(rounds: int, tele_period: int | None) -> stim.Circuit:
    """Return a noisy Steane Z memory, standard or Knill."""
    circuit = build_memory_circuit(
        steane(), memory_params("Z", rounds, tele_period=tele_period)
    )
    return inject_noise_atomic(circuit, NOISE)


def with_detector_type(circuit: stim.Circuit, kind: float) -> stim.Circuit:
    """
    Return `circuit` with `kind` appended to every detector's `(x, y, round)`
    coordinates, recursing into `REPEAT` bodies, so it has the `(x, y, round, type)`
    coordinates the parse requires.
    """
    out = stim.Circuit()
    for instruction in circuit:
        if isinstance(instruction, stim.CircuitRepeatBlock):
            body = with_detector_type(instruction.body_copy(), kind)
            out.append(stim.CircuitRepeatBlock(instruction.repeat_count, body))
        elif instruction.name == "DETECTOR":
            args = [*instruction.gate_args_copy(), kind]
            out.append("DETECTOR", instruction.targets_copy(), args)
        else:
            out.append(instruction)
    return out


def surface_memory(rounds: int) -> stim.Circuit:
    """Return stim's rotated surface code Z memory, a circuit with a `REPEAT` body."""
    circuit = stim.Circuit.generated(
        "surface_code:rotated_memory_z",
        distance=3,
        rounds=rounds,
        after_clifford_depolarization=1e-3,
        before_measure_flip_probability=1e-3,
    )
    return with_detector_type(circuit, 1.0)


@pytest.mark.parametrize(
    ("rounds", "tele_period", "expected"),
    [(6, None, 1), (12, 2, 2), (18, 3, 3)],
)
def test_returns_the_unit_length_of_the_builder_circuits(
    rounds: int, tele_period: int | None, expected: int
) -> None:
    circuit = steane_memory(rounds, tele_period)

    assert infer_unit_rounds(circuit, unit_offset=1) == expected


def test_the_result_is_the_smallest_length_the_parse_accepts() -> None:
    circuit = steane_memory(12, 2)

    with pytest.raises(ValueError):
        parse_unit_structure(circuit, unit_rounds=1, unit_offset=1)
    assert infer_unit_rounds(circuit, unit_offset=1) == 2


def test_a_repeat_body_gives_the_unit_length() -> None:
    circuit = surface_memory(6)

    assert infer_unit_rounds(circuit, unit_offset=0) == 1


def test_a_repeat_body_bounds_the_search(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[int] = []

    def refuse(circuit: stim.Circuit, *, unit_rounds: int, unit_offset: int) -> None:
        calls.append(unit_rounds)
        raise ValueError("refused")

    monkeypatch.setattr(infer, "parse_unit_structure", refuse)

    with pytest.raises(ValueError, match="unit length from 1 to 1"):
        infer_unit_rounds(surface_memory(6), unit_offset=0)
    assert calls == [1]


def test_refuses_a_circuit_the_parse_accepts_at_no_length() -> None:
    circuit = steane_memory(2, None)

    with pytest.raises(ValueError, match="accepts the circuit at no unit length"):
        infer_unit_rounds(circuit, unit_offset=1)


def test_the_refusal_chains_the_last_parse_error() -> None:
    circuit = steane_memory(2, None)

    with pytest.raises(ValueError) as caught:
        infer_unit_rounds(circuit, unit_offset=1)
    assert isinstance(caught.value.__cause__, ValueError)


def test_refuses_a_non_circuit() -> None:
    with pytest.raises(TypeError, match="stim.Circuit"):
        infer_unit_rounds("M 0", unit_offset=1)  # type: ignore[arg-type]
