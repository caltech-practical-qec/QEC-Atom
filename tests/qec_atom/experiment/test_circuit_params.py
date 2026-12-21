"""Tests for `MemoryCircuitParams`: the experiment a memory circuit runs."""

from __future__ import annotations

import dataclasses

import pytest

from qec_atom.experiment import MemoryCircuitParams, memory_unit_spec


def test_the_defaults_describe_a_standard_memory_in_the_native_z_basis() -> None:
    params = MemoryCircuitParams(memory_basis="Z", num_rounds=4)
    assert params.circuit_type == "standard"
    assert params.tele_period is None
    assert params.native_basis == "Z"


def test_the_parameters_are_frozen() -> None:
    params = MemoryCircuitParams(memory_basis="X", num_rounds=4)
    with pytest.raises(dataclasses.FrozenInstanceError):
        params.num_rounds = 5  # type: ignore[misc]


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"memory_basis": "Y"}, "memory_basis"),
        ({"num_rounds": 0}, "num_rounds"),
        ({"circuit_type": "one_bit"}, "circuit_type"),
        # An unknown circuit type.
        ({"circuit_type": "mirrored", "tele_period": 2}, "circuit_type"),
        ({"circuit_type": "knill"}, "tele_period"),
        ({"circuit_type": "onebit"}, "tele_period"),
        ({"tele_period": 2}, "tele_period"),
        ({"circuit_type": "knill", "tele_period": 0}, "tele_period"),
        ({"circuit_type": "knill", "tele_period": 7}, "tele_period"),
        ({"native_basis": "Y"}, "native_basis"),
    ],
)
def test_refuses_parameters_the_builder_cannot_build(
    kwargs: dict[str, object], match: str
) -> None:
    base: dict[str, object] = {"memory_basis": "Z", "num_rounds": 6}
    with pytest.raises(ValueError, match=match):
        MemoryCircuitParams(**{**base, **kwargs})  # type: ignore[arg-type]


@pytest.mark.parametrize("native_basis", ["X", "Z", "both"])
def test_accepts_every_native_basis(native_basis: str) -> None:
    params = MemoryCircuitParams(
        memory_basis="Z", num_rounds=2, native_basis=native_basis  # type: ignore[arg-type]
    )
    assert params.native_basis == native_basis


@pytest.mark.parametrize(
    ("circuit_type", "tele_period", "want"),
    [
        ("standard", None, (1, 1)),
        ("knill", 1, (1, 1)),
        ("knill", 4, (4, 1)),
        ("onebit", 1, (1, 1)),
        ("onebit", 4, (4, 1)),
    ],
)
def test_the_unit_spec_follows_the_circuit_type(
    circuit_type: str, tele_period: int | None, want: tuple[int, int]
) -> None:
    params = MemoryCircuitParams(
        memory_basis="Z",
        num_rounds=8,
        circuit_type=circuit_type,  # type: ignore[arg-type]
        tele_period=tele_period,
    )
    assert memory_unit_spec(params) == want
