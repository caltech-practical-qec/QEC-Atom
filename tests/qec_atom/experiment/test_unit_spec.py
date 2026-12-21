"""
Tests of `memory_unit_spec`: the unit length and origin of the memory circuits.
"""

from __future__ import annotations

import pytest

from qec_atom.experiment import MemoryCircuitParams, memory_unit_spec


def test_a_standard_memory_has_one_round_units_from_round_one() -> None:
    params = MemoryCircuitParams(memory_basis="Z", num_rounds=5)
    assert memory_unit_spec(params) == (1, 1)


@pytest.mark.parametrize("tele_gadget", ["onebit", "knill"])
@pytest.mark.parametrize("tele_period", [1, 2, 4, 7])
def test_a_teleportation_memory_has_units_of_its_period_from_round_one(
    tele_period: int, tele_gadget: str
) -> None:
    params = MemoryCircuitParams(
        memory_basis="Z", num_rounds=7, circuit_type=tele_gadget, tele_period=tele_period  # type: ignore[arg-type]
    )
    assert memory_unit_spec(params) == (tele_period, 1)
